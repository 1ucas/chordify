"""Chord detection: a neural recognizer decoded on the song's own beat grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

from .beats import BeatGrid, fill_beat_gaps, track_beats
from .chords import Chord, KeyContext, absorb_short_chords, estimate_key, merge_repeated_chords
from .notation import NOTE_NAMES_SHARP, chord_root, respell_chord_name

SAMPLE_RATE = 22050
CHORD_MODELS = ("btc", "template")
DEFAULT_CHORD_MODEL = "btc"

# Viterbi cost of changing chord at each metrical position. Harmony mostly moves
# on bar lines, then on beats; half-beats are allowed for pushed changes.
DOWNBEAT_CHANGE_COST = 3.0
BEAT_CHANGE_COST = 6.0
OFFBEAT_CHANGE_COST = 10.0
MIN_HALF_BEAT_SECONDS = 0.2  # do not split beats finer than the network can see
MIN_CHORD_SECONDS = 0.3
FRAME_SECONDS = 2048 / SAMPLE_RATE
# Both networks were trained on mastered music and lose accuracy on quiet
# recordings, so every signal is brought to a typical loudness first.
TARGET_RMS = 10 ** (-16 / 20)
# An extension is shown only when it holds this share of its triad's probability.
EXTENSION_MIN_SHARE = 0.6
QUALITY_SUFFIXES = {
    "maj": "", "min": "m", "dim": "dim", "aug": "aug", "min6": "m6", "maj6": "6",
    "min7": "m7", "minmaj7": "m(maj7)", "maj7": "maj7", "7": "7", "dim7": "dim7",
    "hdim7": "m7b5", "sus2": "sus2", "sus4": "sus4",
}
# A slash chord needs a third or fifth in the bass that clearly beats the root.
SLASH_BASS_MARGIN = 0.3
BASS_HOP_LENGTH = 512


@dataclass(frozen=True)
class ChordAnalysis:
    """Everything the chart needs to know about a song's harmony."""

    chords: list[Chord]
    key: KeyContext | None
    grid: BeatGrid


def _normalize_loudness(y: np.ndarray) -> np.ndarray:
    rms = float(np.sqrt(np.mean(np.square(y)))) if len(y) else 0.0
    return y if rms < 1e-6 else y * (TARGET_RMS / rms)


def _decoding_grid(grid: BeatGrid, duration: float) -> tuple[np.ndarray, np.ndarray]:
    """Return segment edges and the cost of a chord change at each segment start."""
    beats = fill_beat_gaps(grid.beats, duration)
    split = len(beats) > 1 and np.median(np.diff(beats)) / 2 >= MIN_HALF_BEAT_SECONDS
    times = np.unique(np.concatenate((beats, (beats[:-1] + beats[1:]) / 2))) if split else beats

    costs = np.where(np.isin(times, beats), BEAT_CHANGE_COST, OFFBEAT_CHANGE_COST)
    if len(grid.downbeats):
        costs[np.isin(times, grid.downbeats)] = DOWNBEAT_CHANGE_COST
    inside = (times > 0.05) & (times < duration - 0.05)
    edges = np.concatenate(([0.0], times[inside], [duration]))
    return edges, np.concatenate(([0.0], costs[inside]))


def _segment_scores(
    frame_times: np.ndarray, log_probs: np.ndarray, edges: np.ndarray
) -> np.ndarray:
    """Sum frame log-probabilities over each segment, interpolating at the edges."""
    centers = (edges[:-1] + edges[1:]) / 2
    fine = np.concatenate([np.linspace(a, b, 9)[1::2] for a, b in zip(edges[:-1], edges[1:])])
    sampled = np.stack([np.interp(fine, frame_times, column) for column in log_probs.T], axis=1)
    means = sampled.reshape(len(centers), 4, -1).mean(axis=1)
    return means * (np.diff(edges) / FRAME_SECONDS)[:, None]


def _best_path(scores: np.ndarray, change_costs: np.ndarray) -> np.ndarray:
    """Viterbi decoding where only the position of a change matters, not its type."""
    segments, states = scores.shape
    best = scores[0].copy()
    back = np.zeros((segments, states), dtype=np.int32)
    for i in range(1, segments):
        source = int(best.argmax())
        switched = best[source] - change_costs[i]
        stay = best >= switched
        back[i] = np.where(stay, np.arange(states), source)
        best = np.where(stay, best, switched) + scores[i]

    path = np.zeros(segments, dtype=np.int32)
    path[-1] = int(best.argmax())
    for i in range(segments - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def _middle(times: np.ndarray, chord: Chord) -> slice:
    """Frames inside a chord, leaving out the edges where neighbours bleed in."""
    margin = 0.15 * chord.duration
    start, end = np.searchsorted(times, (chord.start_time + margin, chord.end_time - margin))
    start = min(int(start), len(times) - 1)
    return slice(start, max(int(end), start + 1))


def _bass_chroma(y: np.ndarray, tuning: float) -> tuple[np.ndarray, np.ndarray]:
    """Pitch-class energy of the bass register (C1-C3) as ``[12, time]``."""
    cqt = np.abs(
        librosa.cqt(
            y,
            sr=SAMPLE_RATE,
            hop_length=BASS_HOP_LENGTH,
            fmin=librosa.note_to_hz("C1"),
            n_bins=72,
            bins_per_octave=36,
            tuning=tuning * 3,
        )
    )
    chroma = cqt.reshape(2, 12, 3, -1).max(axis=2).sum(axis=0)
    return librosa.frames_to_time(
        np.arange(chroma.shape[1]), sr=SAMPLE_RATE, hop_length=BASS_HOP_LENGTH
    ), chroma


def _slash_bass(root: int, minor: bool, bass: np.ndarray) -> int | None:
    """Return the bass pitch class of an inversion, or None for root position."""
    norm = float(np.linalg.norm(bass))
    if norm <= 0.0:
        return None
    third, fifth = (root + (3 if minor else 4)) % 12, (root + 7) % 12
    lowest = max((third, fifth), key=lambda pc: bass[pc])
    return lowest if (bass[lowest] - bass[root]) / norm > SLASH_BASS_MARGIN else None


def _detect_with_btc(harmony: np.ndarray, grid: BeatGrid) -> list[Chord]:
    from .btc import NO_CHORD_CLASS, QUALITIES, chord_log_posteriors

    duration = len(harmony) / SAMPLE_RATE
    tuning = float(librosa.estimate_tuning(y=harmony, sr=SAMPLE_RATE))
    frame_times, log_probs = chord_log_posteriors(harmony, tuning)
    qualities = np.array(QUALITIES)
    minor = np.array([q.startswith(("min", "dim", "hdim")) for q in QUALITIES])
    probs = np.exp(log_probs[:, : 12 * len(QUALITIES)]).reshape(-1, 12, len(QUALITIES))

    # Decode the path over 12 major + 12 minor triads + no-chord. Letting every
    # extension compete as its own state makes the path hop between C and C7.
    no_chord = np.exp(log_probs[:, [NO_CHORD_CLASS]])
    states = (probs[:, :, ~minor].sum(axis=2), probs[:, :, minor].sum(axis=2), no_chord)
    triads = np.concatenate(states, axis=1)
    triads /= triads.sum(axis=1, keepdims=True)
    edges, costs = _decoding_grid(grid, duration)
    path = _best_path(_segment_scores(frame_times, np.log(triads + 1e-9), edges), costs)

    chords: list[Chord] = []
    starts = np.flatnonzero(np.diff(path, prepend=-1))
    for start, end in zip(starts, [*starts[1:], len(path)]):
        state = int(path[start])
        if state < 24:
            name = f"{NOTE_NAMES_SHARP[state % 12]}{'m' if state >= 12 else ''}"
            chords.append(Chord(float(edges[start]), float(edges[end]), name))
    chords = absorb_short_chords(chords, MIN_CHORD_SECONDS)

    bass_times, bass = _bass_chroma(harmony, tuning)
    for chord in chords:
        root, is_minor = chord_root(chord.name), chord.name.endswith("m")
        family = minor if is_minor else ~minor
        shares = probs[_middle(frame_times, chord), root].mean(axis=0) * family
        best = int(shares.argmax())
        quality = "min" if is_minor else "maj"
        if shares[best] >= EXTENSION_MIN_SHARE * shares.sum():
            quality = str(qualities[best])
        inversion = _slash_bass(
            root, is_minor, np.median(bass[:, _middle(bass_times, chord)], axis=1)
        )
        slash = "" if inversion is None else f"/{NOTE_NAMES_SHARP[inversion]}"
        chord.name = f"{NOTE_NAMES_SHARP[root]}{QUALITY_SUFFIXES[quality]}{slash}"
    return chords


def analyze_signal(
    mix: np.ndarray,
    harmony: np.ndarray | None = None,
    model: str = DEFAULT_CHORD_MODEL,
    verbose: bool = False,
) -> ChordAnalysis:
    """Analyze a mono 22.05 kHz signal.

    ``harmony`` is an optional vocal-free version of ``mix`` for reading chords.
    Beats always come from the full mix: trackers rely on the drums, and tracking
    a drumless stem can lock onto the wrong tempo and ruin every chord boundary.
    """
    if model not in CHORD_MODELS:
        raise ValueError(f"Unknown chord model `{model}`. Choose one of: {', '.join(CHORD_MODELS)}")
    harmony = _normalize_loudness(mix if harmony is None else harmony)
    grid = track_beats(_normalize_loudness(mix), verbose=verbose)

    chords: list[Chord] | None = None
    if model == "btc":
        try:
            chords = _detect_with_btc(harmony, grid)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            print(f"The BTC chord model is unavailable ({exc}); using chroma templates instead.")
    if chords is None:
        from .chroma_detector import detect_chords_from_chroma

        beats = fill_beat_gaps(grid.beats, len(mix) / SAMPLE_RATE)
        chords = detect_chords_from_chroma(harmony, SAMPLE_RATE, beats, verbose=verbose)

    key = estimate_key(chords)
    if key is not None:
        for chord in chords:
            chord.name = respell_chord_name(chord.name, key.prefer_flats)
    if verbose:
        print(f"Estimated key: {key.name if key else 'unknown'}")
    return ChordAnalysis(chords=merge_repeated_chords(chords), key=key, grid=grid)


def analyze_chords(
    audio_path: Path,
    verbose: bool = False,
    isolate_instrumental: bool = False,
    separator: str = "roformer",
    model: str = DEFAULT_CHORD_MODEL,
) -> ChordAnalysis:
    """Analyze the harmony of an audio file.

    Args:
        audio_path: Path to the audio file
        verbose: Whether to show progress information
        isolate_instrumental: Remove the vocals before reading chords. Requires
            the optional ``separation`` extra and is much slower.
        separator: ``"roformer"`` or ``"demucs"``, used with ``isolate_instrumental``.
        model: ``"btc"`` (neural, default) or ``"template"`` (chroma matching).
    """
    if verbose:
        print(f"Analyzing chords in: {audio_path.name}")
    mix, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE)
    harmony = None
    if isolate_instrumental:
        from .separation import load_instrumental

        harmony = load_instrumental(audio_path, verbose=verbose, separator=separator)
        harmony = librosa.util.fix_length(harmony, size=len(mix))
    return analyze_signal(mix, harmony, model=model, verbose=verbose)


def detect_chords(audio_path: Path, **options) -> list[Chord]:
    """Return just the chords from :func:`analyze_chords` (same options)."""
    return analyze_chords(audio_path, **options).chords


def format_timestamp(seconds: float) -> str:
    """Format seconds as MM:SS or HH:MM:SS."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)

    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_chords_only(chords: list[Chord]) -> str:
    """Format chords as timestamped list."""
    lines = []
    for chord in chords:
        timestamp = format_timestamp(chord.start_time)
        lines.append(f"{timestamp}\t{chord.name}")
    return "\n".join(lines)
