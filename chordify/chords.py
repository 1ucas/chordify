"""Chord and key data types shared by the detectors, the formatter and the CLI."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .notation import chord_root, note_name, parse_note, prefer_flats_for_key


@dataclass
class Chord:
    """A detected chord with timing information."""

    start_time: float
    end_time: float
    name: str

    @property
    def duration(self) -> float:
        """Duration of the chord in seconds."""
        return self.end_time - self.start_time


@dataclass(frozen=True)
class KeyContext:
    """An estimated song key."""

    tonic: int
    mode: str  # "major" or "minor"
    confidence: float = 0.0

    @property
    def signature(self) -> int:
        """Pitch class of the relative major: A minor and C major share one."""
        return (self.tonic + 3) % 12 if self.mode == "minor" else self.tonic

    @property
    def prefer_flats(self) -> bool:
        return prefer_flats_for_key(self.tonic, self.mode)

    @property
    def name(self) -> str:
        return f"{note_name(self.tonic, self.prefer_flats)}{'m' if self.mode == 'minor' else ''}"


def parse_key(name: str) -> KeyContext:
    """Parse a key name such as ``D``, ``Bb``, ``f#m`` or ``A minor``."""
    match = re.fullmatch(r"([A-Ga-g])([#b]?)\s*(m|min|minor|maj|major)?", name.strip())
    if not match:
        raise ValueError(f"Unsupported key `{name}` (use names like D, Bb, F#m)")
    letter, accidental, mode = match.groups()
    tonic = parse_note(letter.upper() + accidental)
    return KeyContext(tonic, "minor" if mode in ("m", "min", "minor") else "major")


def semitones_between_keys(source: KeyContext, target: KeyContext) -> int:
    """Shortest transposition (-6..6) from one key to another.

    Compares key signatures, so asking for A minor on a song in A minor moves
    nothing even if the detector labelled it C major.
    """
    return (target.signature - source.signature + 6) % 12 - 6


# How strongly a chord on each scale degree (semitones above the relative-major
# tonic) suggests that key signature. Chords not listed count for nothing.
_MAJOR_CHORD_FIT = {0: 1.0, 5: 0.9, 7: 0.9, 4: 0.4, 10: 0.2, 2: 0.1}
_MINOR_CHORD_FIT = {9: 1.0, 2: 0.8, 4: 0.7, 5: 0.2}
# Songs tend to start and, more so, end on their tonic.
_FIRST_CHORD_BONUS = 0.03
_LAST_CHORD_BONUS = 0.05


def is_minor_chord(name: str) -> bool:
    """Whether a chord symbol is built on a minor (or diminished) third."""
    suffix = name.split("/")[0].lstrip("ABCDEFG").lstrip("#b")
    return suffix.startswith("dim") or (suffix.startswith("m") and not suffix.startswith("maj"))


def estimate_key(chords: Sequence[Chord]) -> KeyContext | None:
    """Estimate the key from how long each chord is held.

    Picks the best-fitting key signature first, then major or its relative minor
    from which of the two tonic chords carries more of the song.
    """
    shares: dict[tuple[int, bool], float] = {}
    for chord in chords:
        root = chord_root(chord.name)
        if root is not None:
            label = (root, is_minor_chord(chord.name))
            shares[label] = shares.get(label, 0.0) + max(chord.duration, 0.0)
    total = sum(shares.values())
    if total <= 0.0:
        return None
    shares = {label: seconds / total for label, seconds in shares.items()}

    named = [c for c in chords if chord_root(c.name) is not None]
    for chord, bonus in ((named[0], _FIRST_CHORD_BONUS), (named[-1], _LAST_CHORD_BONUS)):
        shares[(chord_root(chord.name), is_minor_chord(chord.name))] += bonus

    def fit(signature: int) -> float:
        total_fit = 0.0
        for (root, minor), share in shares.items():
            weights = _MINOR_CHORD_FIT if minor else _MAJOR_CHORD_FIT
            total_fit += share * weights.get((root - signature) % 12, 0.0)
        return total_fit

    ranked = sorted(range(12), key=fit, reverse=True)
    signature = ranked[0]
    major_weight = shares.get((signature, False), 0.0)
    minor_weight = shares.get(((signature + 9) % 12, True), 0.0)
    confidence = fit(signature) - fit(ranked[1])
    if minor_weight > major_weight:
        return KeyContext((signature + 9) % 12, "minor", confidence)
    return KeyContext(signature, "major", confidence)


def merge_repeated_chords(chords: Sequence[Chord], max_gap: float = 0.05) -> list[Chord]:
    """Join back-to-back spans that carry the same chord name."""
    merged: list[Chord] = []
    for chord in chords:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous.name == chord.name
            and chord.start_time - previous.end_time <= max_gap
        ):
            merged[-1] = replace(previous, end_time=chord.end_time)
        else:
            merged.append(replace(chord))
    return merged


def absorb_short_chords(chords: Sequence[Chord], min_duration: float) -> list[Chord]:
    """Fold chords shorter than ``min_duration`` into a neighbour.

    Dropping them instead would leave holes in the timeline, and lyrics sung
    over a hole would get no chord at all.
    """
    result = merge_repeated_chords(chords)
    while len(result) > 1:
        index = min(range(len(result)), key=lambda i: result[i].duration)
        chord = result[index]
        if chord.duration >= min_duration:
            break
        before = result[index - 1] if index > 0 else None
        after = result[index + 1] if index + 1 < len(result) else None
        if before is not None and chord.start_time - before.end_time > 0.05:
            before = None
        if after is not None and after.start_time - chord.end_time > 0.05:
            after = None
        if before is None and after is None:
            result.pop(index)  # isolated blip surrounded by no-chord
            continue
        if after is None or (before is not None and before.duration >= after.duration):
            before.end_time = chord.end_time
        else:
            after.start_time = chord.start_time
        result.pop(index)
        result = merge_repeated_chords(result)
    return result
