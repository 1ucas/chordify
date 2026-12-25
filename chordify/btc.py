"""BTC chord recognition network, vendored for inference.

BTC ("A Bi-Directional Transformer for Musical Chord Recognition", Park et al.,
ISMIR 2019) labels every ~93 ms of audio with one of 170 chords. The weights are
the 2026 ChordMini retraining (Phan et al., arXiv:2602.19778), which adds
pseudo-labelled audio to the original training set.

Architecture adapted from https://github.com/jayg996/BTC-ISMIR19 and
https://github.com/ptnghia-j/ChordMini. Training code, dropout and attention-map
outputs were removed; module names are unchanged so the checkpoint loads with
``strict=True``.

MIT License

Copyright (c) 2019 Jonggwon Park
Copyright (c) 2026 ChordMini contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import math
from functools import lru_cache

import librosa
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .weights import PinnedWeights, ensure_weights

SAMPLE_RATE = 22050
HOP_LENGTH = 2048
BINS_PER_OCTAVE = 24
N_BINS = 144
WINDOW_FRAMES = 108  # the network's fixed input length (~10 s)
HIDDEN = 128
HEADS = 4
LAYERS = 8

# Output layout: 12 roots x 14 qualities, then "X" (unknown) and "N" (no chord).
QUALITIES = (
    "min", "maj", "dim", "aug", "min6", "maj6", "min7",
    "minmaj7", "maj7", "7", "dim7", "hdim7", "sus2", "sus4",
)
UNKNOWN_CLASS = 168
NO_CHORD_CLASS = 169
N_CLASSES = 170


def _extract(checkpoint: dict) -> dict[str, torch.Tensor]:
    state = dict(checkpoint["model_state_dict"])
    for name in ("mean", "std"):
        value = torch.as_tensor(checkpoint["normalization"][name], dtype=torch.float32)
        state[f"feature_{name}"] = value.reshape(1)
    return state


WEIGHTS = PinnedWeights(
    label="BTC chord model",
    url=(
        "https://raw.githubusercontent.com/ptnghia-j/ChordMini/"
        "aa6e3a8d7b017f082fd2aaff9329d5c26af49c03/checkpoints/btc_model_best.pth"
    ),
    sha256="e0a12ca6d881f81e01dfb459b4836ec7dac8d8f87b0170a412b5807256b3a1fc",
    filename="btc_chordmini.safetensors",
    size_mb=36,
    extract=_extract,
)


class _LayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        mean, std = x.mean(-1, keepdim=True), x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + 1e-6) + self.beta


class _MaskedAttention(nn.Module):
    """Self-attention that only looks backwards (or, mirrored, only forwards)."""

    def __init__(self, dim: int, heads: int, mask: torch.Tensor):
        super().__init__()
        self.heads = heads
        self.register_buffer("mask", mask, persistent=False)
        self.query_linear = nn.Linear(dim, dim, bias=False)
        self.key_linear = nn.Linear(dim, dim, bias=False)
        self.value_linear = nn.Linear(dim, dim, bias=False)
        self.output_linear = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        batch, length, dim = x.shape

        def split(t):
            return t.view(batch, length, self.heads, dim // self.heads).transpose(1, 2)

        q, k, v = (split(f(x)) for f in (self.query_linear, self.key_linear, self.value_linear))
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=self.mask)
        return self.output_linear(out.transpose(1, 2).reshape(batch, length, dim))


class _Conv(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=3)

    def forward(self, x):
        return self.conv(F.pad(x.transpose(1, 2), (1, 1))).transpose(1, 2)


class _ConvFeedForward(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.layers = nn.ModuleList([_Conv(dim), _Conv(dim)])

    def forward(self, x):
        for layer in self.layers:
            x = F.relu(layer(x))
        return x


class _AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mask: torch.Tensor):
        super().__init__()
        self.multi_head_attention = _MaskedAttention(dim, heads, mask)
        self.positionwise_convolution = _ConvFeedForward(dim)
        self.layer_norm_mha = _LayerNorm(dim)
        self.layer_norm_ffn = _LayerNorm(dim)

    def forward(self, x):
        x = x + self.multi_head_attention(self.layer_norm_mha(x))
        return x + self.positionwise_convolution(self.layer_norm_ffn(x))


class _BidirectionalLayer(nn.Module):
    def __init__(self, dim: int, heads: int, length: int):
        super().__init__()
        past = torch.triu(torch.full((length, length), float("-inf")), 1)
        self.attn_block = _AttentionBlock(dim, heads, past)
        self.backward_attn_block = _AttentionBlock(dim, heads, past.T.clone())
        self.linear = nn.Linear(dim * 2, dim)

    def forward(self, x):
        return self.linear(torch.cat((self.attn_block(x), self.backward_attn_block(x)), dim=2))


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        scales = HIDDEN // 2
        rates = torch.exp(torch.arange(scales) * -(math.log(1.0e4) / (scales - 1)))
        angles = torch.arange(WINDOW_FRAMES)[:, None] * rates[None]
        signal = torch.cat((angles.sin(), angles.cos()), dim=1).float()
        self.register_buffer("timing_signal", signal[None], persistent=False)
        self.embedding_proj = nn.Linear(N_BINS, HIDDEN, bias=False)
        self.self_attn_layers = nn.Sequential(
            *[_BidirectionalLayer(HIDDEN, HEADS, WINDOW_FRAMES) for _ in range(LAYERS)]
        )
        self.layer_norm = _LayerNorm(HIDDEN)

    def forward(self, x):
        return self.layer_norm(self.self_attn_layers(self.embedding_proj(x) + self.timing_signal))


class _OutputLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_projection = nn.Linear(HIDDEN, N_CLASSES)
        # Unused by BTC's forward pass, but part of the published checkpoint.
        self.lstm = nn.LSTM(HIDDEN, HIDDEN // 2, batch_first=True, bidirectional=True)

    def forward(self, x):
        return self.output_projection(x)


class BTC(nn.Module):
    """``[batch, 108, 144]`` log-CQT frames to ``[batch, 108, 170]`` chord logits."""

    def __init__(self):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(1))
        self.register_buffer("feature_std", torch.ones(1))
        self.self_attn_layers = _Encoder()
        self.output_layer = _OutputLayer()

    def forward(self, x):
        x = (x - self.feature_mean) / self.feature_std
        return self.output_layer(self.self_attn_layers(x))


@lru_cache(maxsize=1)
def _get_model() -> BTC:
    from safetensors.torch import load_file

    model = BTC()
    model.load_state_dict(load_file(str(ensure_weights(WEIGHTS, verbose=True))), strict=True)
    return model.eval()


def _features(y: np.ndarray, tuning: float) -> np.ndarray:
    """Log-CQT frames ``[time, bins]``; ``tuning`` is in semitones."""
    cqt = librosa.cqt(
        y,
        sr=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
        fmin=librosa.note_to_hz("C1"),
        n_bins=N_BINS,
        bins_per_octave=BINS_PER_OCTAVE,
        tuning=tuning * BINS_PER_OCTAVE / 12,
    )
    return np.log(np.abs(cqt) + 1e-6).T.astype(np.float32)


def chord_log_posteriors(y: np.ndarray, tuning: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(frame_times, log_posteriors[time, 170])`` for a mono 22.05 kHz signal.

    The network sees fixed ~10 s windows and is least certain at their edges, so
    windows overlap by half and are blended with a Hann weight.
    """
    features = _features(y, tuning)
    frames = len(features)
    if frames < WINDOW_FRAMES:
        pad = ((0, WINDOW_FRAMES - frames), (0, 0))
        features = np.pad(features, pad, constant_values=float(np.log(1e-6)))

    last = len(features) - WINDOW_FRAMES
    starts = sorted({*range(0, last + 1, WINDOW_FRAMES // 2), last})
    windows = torch.from_numpy(np.stack([features[s : s + WINDOW_FRAMES] for s in starts]))
    model = _get_model()
    with torch.inference_mode():
        scores = torch.cat([model(batch).log_softmax(-1) for batch in windows.split(16)]).numpy()

    blended = np.zeros((len(features), N_CLASSES))
    weight = np.zeros((len(features), 1))
    fade = np.hanning(WINDOW_FRAMES + 2)[1:-1, None] + 0.05
    for start, score in zip(starts, scores):
        blended[start : start + WINDOW_FRAMES] += score * fade
        weight[start : start + WINDOW_FRAMES] += fade
    times = np.arange(frames) * HOP_LENGTH / SAMPLE_RATE
    return times, (blended / weight)[:frames]
