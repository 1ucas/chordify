"""Beat and bar tracking with Beat This!, with librosa as the fallback.

Beat This! ("Accurate beat tracking without DBN postprocessing", Foscarin et
al., ISMIR 2024) finds beats *and* downbeats. The 2.1M-parameter ``small0``
checkpoint is used: on the reference songs it matched the 20M one. Compared
with librosa's tracker it gives bar lines, does not lock onto double time, and
lands on the drum hits instead of ~36 ms after them.

Architecture adapted from https://github.com/CPJKU/beat_this, whose transformer
blocks are the same lucidrains RoFormer blocks already vendored in
``mel_band_roformer.py``. Module names are unchanged so the checkpoint loads
with ``strict=True``.

MIT License

Copyright (c) 2024 Institute of Computational Perception, JKU Linz, Austria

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

from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache

import librosa
import numpy as np

SAMPLE_RATE = 22050
FRAMES_PER_SECOND = 50
CHUNK_FRAMES = 1500  # 30 s, the training length
CHUNK_BORDER = 6  # predictions this close to a chunk edge are discarded
# librosa reports beats this long after the drum onset (median over three songs).
LIBROSA_LATENCY_SECONDS = 0.036


@dataclass(frozen=True)
class BeatGrid:
    """Beat times in seconds; ``downbeats`` (bar starts) is a subset of ``beats``."""

    beats: np.ndarray
    downbeats: np.ndarray = field(default_factory=lambda: np.array([]))


def _build_model():
    import torch
    from einops import rearrange
    from torch import nn

    from .mel_band_roformer import Attention, FeedForward, RotaryEmbedding, Transformer

    n_mels, stem_dim, dim, depth, head_dim = 128, 32, 128, 6, 32

    class Lambda(nn.Module):
        def __init__(self, fn):
            super().__init__()
            self.fn = fn

        def forward(self, x):
            return self.fn(x)

    class FrequencyTimeTransformer(nn.Module):
        """One attention + feed-forward pass across frequency, then across time."""

        def __init__(self, channels, rotary):
            super().__init__()
            heads = channels // head_dim
            self.attnF = Attention(channels, heads, head_dim, rotary)
            self.ffF = FeedForward(channels)
            self.attnT = Attention(channels, heads, head_dim, rotary)
            self.ffT = FeedForward(channels)

        def forward(self, x):
            batch = len(x)
            x = rearrange(x, "b c f t -> (b t) f c")
            x = x + self.attnF(x)
            x = x + self.ffF(x)
            x = rearrange(x, "(b t) f c -> (b f) t c", b=batch)
            x = x + self.attnT(x)
            x = x + self.ffT(x)
            return rearrange(x, "(b f) t c -> b c f t", b=batch)

    class SumHead(nn.Module):
        """Beat and downbeat logits; every downbeat is also a beat."""

        def __init__(self):
            super().__init__()
            self.beat_downbeat_lin = nn.Linear(dim, 2)

        def forward(self, x):
            beat, downbeat = self.beat_downbeat_lin(x).unbind(-1)
            return torch.stack((beat + downbeat, downbeat))

    class BeatThis(nn.Module):
        """``[batch, time, 128]`` log-mel frames to ``[2, batch, time]`` logits."""

        def __init__(self):
            super().__init__()
            rotary = RotaryEmbedding(head_dim)
            stem = OrderedDict(
                rearrange_tf=Lambda(lambda x: x.transpose(1, 2)),
                bn1d=nn.BatchNorm1d(n_mels),
                add_channel=Lambda(lambda x: x[:, None]),
                conv2d=nn.Conv2d(1, stem_dim, (4, 3), (4, 1), (0, 1), bias=False),
                bn2d=nn.BatchNorm2d(stem_dim),
                activation=nn.GELU(),
            )
            blocks, channels, bands = [], stem_dim, n_mels // 4
            for _ in range(3):
                block = OrderedDict(
                    partial=FrequencyTimeTransformer(channels, rotary),
                    conv2d=nn.Conv2d(
                        channels, channels * 2, (2, 3), (2, 1), (0, 1), bias=False
                    ),
                    norm=nn.BatchNorm2d(channels * 2),
                    activation=nn.GELU(),
                )
                blocks.append(nn.Sequential(block))
                channels, bands = channels * 2, bands // 2
            self.frontend = nn.Sequential(
                OrderedDict(
                    stem=nn.Sequential(stem),
                    blocks=nn.Sequential(*blocks),
                    concat=Lambda(lambda x: rearrange(x, "b c f t -> b t (c f)")),
                    linear=nn.Linear(channels * bands, dim),
                )
            )
            self.transformer_blocks = Transformer(
                dim=dim,
                depth=depth,
                dim_head=head_dim,
                heads=dim // head_dim,
                rotary_embed=rotary,
            )
            self.task_heads = SumHead()

        def forward(self, x):
            return self.task_heads(self.transformer_blocks(self.frontend(x)))

    return BeatThis()


def _extract(checkpoint: dict) -> dict:
    return {
        key.removeprefix("model.").replace("_orig_mod.", ""): value
        for key, value in checkpoint["state_dict"].items()
    }


@lru_cache(maxsize=1)
def _get_model():
    from safetensors.torch import load_file

    from .weights import PinnedWeights, ensure_weights

    spec = PinnedWeights(
        label="Beat This! beat tracker",
        url="https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/small0.ckpt",
        sha256="6074be2c4d490c5f6101fcc374a1ec72ae93456e23bb6019783b849f5dc7d47b",
        filename="beat_this_small0.safetensors",
        size_mb=8,
        extract=_extract,
    )
    model = _build_model()
    model.load_state_dict(load_file(str(ensure_weights(spec, verbose=True))), strict=True)
    return model.eval()


def _log_mel(y: np.ndarray) -> np.ndarray:
    n_fft = 1024
    hop = SAMPLE_RATE // FRAMES_PER_SECOND
    magnitude = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, pad_mode="reflect"))
    mel = librosa.filters.mel(
        sr=SAMPLE_RATE, n_fft=n_fft, n_mels=128, fmin=30, fmax=11000, norm=None
    )
    return np.log1p(1000 * (mel @ (magnitude / np.sqrt(n_fft)))).T.astype(np.float32)


def _predict_logits(y: np.ndarray) -> np.ndarray:
    """Framewise ``[2, time]`` beat/downbeat logits over 30 s chunks."""
    import torch
    import torch.nn.functional as F

    model = _get_model()
    mel = torch.from_numpy(_log_mel(y))
    total, border = len(mel), CHUNK_BORDER
    logits = np.full((2, total), -1000.0, dtype=np.float32)

    starts = list(range(-border, max(total - border, 1), CHUNK_FRAMES - 2 * border))
    if total > CHUNK_FRAMES - 2 * border:
        starts[-1] = total - (CHUNK_FRAMES - border)
    with torch.inference_mode():
        for start in reversed(starts):  # earlier chunks win where they overlap
            end = start + CHUNK_FRAMES
            pad = (0, 0, max(0, -start), min(border, max(0, end - total)))
            chunk = F.pad(mel[max(start, 0) : min(end, total)], pad)
            out = model(chunk[None])[:, 0].numpy()[:, border:-border]
            logits[:, start + border : start + border + out.shape[1]] = out
    return logits


def _pick_peaks(logits: np.ndarray) -> np.ndarray:
    """Times of local maxima (+/-70 ms) with probability above one half."""
    from scipy.ndimage import maximum_filter1d

    peaks = np.flatnonzero((logits == maximum_filter1d(logits, 7)) & (logits > 0))
    if not len(peaks):
        return np.array([])
    groups = np.split(peaks, np.flatnonzero(np.diff(peaks) > 1) + 1)
    return np.array([group.mean() for group in groups]) / FRAMES_PER_SECOND


def _track_with_beat_this(y: np.ndarray) -> BeatGrid:
    beat_logits, downbeat_logits = _predict_logits(np.asarray(y, dtype=np.float32))
    beats, downbeats = _pick_peaks(beat_logits), _pick_peaks(downbeat_logits)
    if len(beats) and len(downbeats):
        nearest = np.abs(beats[:, None] - downbeats[None]).argmin(axis=0)
        downbeats = np.unique(beats[nearest])
    return BeatGrid(beats=beats, downbeats=downbeats)


def _track_with_librosa(y: np.ndarray) -> BeatGrid:
    _tempo, frames = librosa.beat.beat_track(y=y, sr=SAMPLE_RATE, hop_length=512, trim=False)
    times = librosa.frames_to_time(frames, sr=SAMPLE_RATE, hop_length=512)
    return BeatGrid(beats=np.clip(times - LIBROSA_LATENCY_SECONDS, 0.0, None))


def fill_beat_gaps(beats: np.ndarray, duration: float) -> np.ndarray:
    """Extend a beat grid at the local tempo across passages with no tracked beats."""
    beats = np.unique(beats[(beats >= 0.0) & (beats < duration)])
    if len(beats) < 4:
        return np.arange(0.0, duration, 0.5)

    intervals = np.diff(beats)
    period = float(np.median(intervals))
    filled = [beats]
    for i in np.flatnonzero(intervals > 1.5 * period):
        steps = int(round(intervals[i] / period))
        filled.append(np.linspace(beats[i], beats[i + 1], steps + 1)[1:-1])
    filled.append(np.arange(beats[0] - period, 0.0, -period))
    filled.append(np.arange(beats[-1] + period, duration, period))
    return np.unique(np.concatenate(filled))


def track_beats(y: np.ndarray, verbose: bool = False) -> BeatGrid:
    """Track beats in a mono 22.05 kHz signal, ideally the full mix with drums."""
    try:
        grid = _track_with_beat_this(y)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(f"Beat This! is unavailable ({exc}); using librosa's beat tracker.")
        grid = _track_with_librosa(y)
    if verbose and len(grid.beats) > 1:
        tempo = 60.0 / float(np.median(np.diff(grid.beats)))
        print(f"Tempo: {tempo:.0f} BPM, {len(grid.beats)} beats, {len(grid.downbeats)} bars")
    return grid
