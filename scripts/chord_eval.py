"""Ground-truth chord-detection benchmark on synthesized pop-style songs.

Since real recordings with verified charts can't ship with the repo, this
script renders small "songs" from known chord progressions and scores the
detector frame-by-frame against the ground truth. Extensions and slash basses
are stripped before comparison, so scoring is on root + major/minor only.

Two suites:

* ``clean`` - piano comping, root/fifth bass, a quiet melody, drums. Every
  chord tone is always sounding, so this mostly tests timing. A detector can
  ace it by following every beat, which over-segments real recordings.
* ``dense`` - what makes real mixes hard: a loud sung melody with vibrato that
  leans on non-chord tones and holds notes across changes, strummed guitar,
  arpeggios, distorted power chords with no third, colour tones
  (7/add9/sus), pushed changes and double-time beat tracking.

Two numbers per song, both 0..1, higher is better:

* ``accuracy`` - share of time with the right chord (weighted chord symbol
  recall).
* ``segmentation`` - 1 minus the larger of the over- and under-segmentation
  rates (directional Hamming distance, as in MIREX). Spurious flicker lowers
  this even when the time-weighted accuracy barely moves.

Usage:
    python scripts/chord_eval.py                 # both suites
    python scripts/chord_eval.py --suite dense --model template
    python scripts/chord_eval.py --song axis-g --dump   # detected vs truth
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SR = 22050

NOTE_TO_PC = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
    "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}

CHORD_RE = re.compile(r"^([A-G][#b]?)(m(?!aj))?(.*)$")
# Tones added on top of (or, for sus, instead of) the triad.
COLOURS = {"": (), "7": (10,), "maj7": (11,), "add9": (2,), "sus4": (5,), "sus2": (2,)}

Label = tuple[int, bool]


def parse_chord(name: str) -> Label:
    """Return (root pitch class, is_minor), ignoring extensions and slash bass."""
    match = CHORD_RE.match(name.split("/")[0])
    if not match:
        raise ValueError(f"Unparseable chord: {name}")
    return NOTE_TO_PC[match.group(1)], match.group(2) is not None


def normalize_detected(name: str) -> Label | None:
    """Reduce a detected label (may carry sus/7/9//bass) to (root, is_minor)."""
    return None if name == "N" else parse_chord(name)


def label_name(label: Label | None) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    return "N" if label is None else f"{names[label[0]]}{'m' if label[1] else ''}"


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


def _directional_hamming(
    reference: list[tuple[float, float]], other: list[tuple[float, float]]
) -> float:
    """Share of reference time not covered by its best-overlapping segment."""
    total = sum(end - start for start, end in reference)
    if total <= 0:
        return 0.0
    missed = 0.0
    for start, end in reference:
        overlaps = [min(end, e) - max(start, s) for s, e in other if s < end and e > start]
        missed += (end - start) - max(overlaps, default=0.0)
    return missed / total


def _clip_and_merge(
    segments: list[tuple[float, float, Label | None]], start: float, end: float
) -> list[tuple[float, float]]:
    """Clip to [start, end], fill holes as no-chord, and merge equal neighbours."""
    filled: list[tuple[float, float, Label | None]] = []
    cursor = start
    for s, e, label in sorted(segments, key=lambda item: item[0]):
        s, e = max(s, cursor), min(e, end)
        if e <= s:
            continue
        if s > cursor + 1e-6:
            filled.append((cursor, s, None))
        filled.append((s, e, label))
        cursor = e
    if cursor < end - 1e-6:
        filled.append((cursor, end, None))

    merged: list[tuple[float, float, Label | None]] = []
    for s, e, label in filled:
        if merged and merged[-1][2] == label:
            merged[-1] = (merged[-1][0], e, label)
        else:
            merged.append((s, e, label))
    return [(s, e) for s, e, _ in merged]


def score_segments(
    truth: list[tuple[float, float, Label]],
    detected: list[tuple[float, float, Label | None]],
    start: float,
    end: float,
) -> dict[str, float]:
    """Score detected segments against truth over [start, end]."""
    grid = np.arange(start, end, 0.05)

    def sample(segments):
        labels: list[Label | None] = [None] * len(grid)
        for s, e, label in segments:
            for i in range(*np.searchsorted(grid, [s, e])):
                labels[i] = label
        return labels

    want, got = sample(truth), sample(detected)
    judged = [(w, g) for w, g in zip(want, got) if w is not None]
    count = max(len(judged), 1)
    ref, est = _clip_and_merge(truth, start, end), _clip_and_merge(detected, start, end)
    return {
        "accuracy": sum(w == g for w, g in judged) / count,
        "root_accuracy": sum(g is not None and w[0] == g[0] for w, g in judged) / count,
        "no_chord_rate": sum(g is None for _, g in judged) / count,
        "segmentation": 1.0
        - max(_directional_hamming(ref, est), _directional_hamming(est, ref)),
        "changes": len(est),
        "true_changes": len(ref),
    }


# --------------------------------------------------------------------------
# Synthesis
# --------------------------------------------------------------------------


def midi_to_hz(midi: float) -> float:
    return 440.0 * 2 ** ((midi - 69) / 12)


def _add(track: np.ndarray, start: int, tone: np.ndarray) -> None:
    end = min(start + len(tone), len(track))
    if 0 <= start < end:
        track[start:end] += tone[: end - start]


def piano_note(freq: float, dur: float, sr: int = SR, amp: float = 1.0) -> np.ndarray:
    """Decaying harmonic tone, roughly piano/guitar-like."""
    t = np.arange(int(dur * sr)) / sr
    out = np.zeros(len(t))
    for k, gain in enumerate([1.0, 0.55, 0.33, 0.2, 0.12, 0.08], start=1):
        out += gain * np.sin(2 * np.pi * freq * k * t)
    return amp * out * np.exp(-t * 2.2) * np.minimum(t * 200, 1.0)


def bass_note(freq: float, dur: float, sr: int = SR, amp: float = 1.0) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    out = np.sin(2 * np.pi * freq * t) + 0.4 * np.sin(2 * np.pi * freq * 2 * t)
    return amp * out * np.exp(-t * 3.0) * np.minimum(t * 150, 1.0)


def sung_note(freq: float, dur: float, rng: np.random.Generator, amp: float = 1.0) -> np.ndarray:
    """Sustained voice-like tone: scooped onset, vibrato, strong upper harmonics."""
    t = np.arange(int(dur * SR)) / SR
    cents = 35 * np.sin(2 * np.pi * 5.5 * t + rng.uniform(0, 6.28)) * np.minimum(t * 3, 1.0)
    cents -= 120 * np.exp(-t * 28)
    phase = 2 * np.pi * np.cumsum(freq * 2 ** (cents / 1200)) / SR
    out = np.zeros(len(t))
    for k, gain in enumerate([1.0, 0.8, 0.6, 0.42, 0.3, 0.2, 0.12], start=1):
        out += gain * np.sin(k * phase)
    env = np.minimum(t * 25, 1.0) * np.minimum((t[-1] - t) * 18, 1.0) if len(t) else t
    return amp * out * env


def strummed_chord(
    midis: list[float], dur: float, up: bool, rng: np.random.Generator, amp: float = 1.0
) -> np.ndarray:
    """Six-string style strum: staggered plucks with bright, uneven strings."""
    out = np.zeros(int((dur + 0.1) * SR))
    for i, midi in enumerate(reversed(midis) if up else midis):
        level = amp * rng.uniform(0.6, 1.0) * (0.7 if up else 1.0)
        _add(out, int(i * 0.009 * SR), piano_note(midi_to_hz(midi), dur, amp=level))
    return out


def power_chord(root_midi: float, dur: float, amp: float = 1.0) -> np.ndarray:
    """Distorted root+fifth+octave: no third, plenty of intermodulation."""
    t = np.arange(int(dur * SR)) / SR
    raw = sum(np.sin(2 * np.pi * midi_to_hz(root_midi + i) * t) for i in (0, 7, 12))
    return amp * np.tanh(4.0 * raw) * np.exp(-t * 0.7) * np.minimum(t * 200, 1.0)


def drum_hits(total_len: int, beat_samples: int, sr: int = SR) -> np.ndarray:
    """Kick on every beat, hat on every half beat, snare on 2 and 4."""
    rng = np.random.default_rng(1234)
    out = np.zeros(total_len)
    n_beats = total_len // beat_samples
    for b in range(n_beats):
        start = b * beat_samples
        # Kick: low decaying sine sweep
        n = min(int(0.09 * sr), total_len - start)
        t = np.arange(n) / sr
        out[start:start + n] += 0.9 * np.sin(2 * np.pi * (55 + 30 * np.exp(-t * 40)) * t) * np.exp(-t * 28)
        if b % 2 == 1:  # snare
            n = min(int(0.08 * sr), total_len - start)
            out[start:start + n] += 0.45 * rng.standard_normal(n) * np.exp(-np.arange(n) / sr * 45)
        for half in (0, 1):  # hats
            hs = start + half * beat_samples // 2
            n = min(int(0.03 * sr), total_len - hs)
            if n > 0:
                out[hs:hs + n] += 0.18 * rng.standard_normal(n) * np.exp(-np.arange(n) / sr * 130)
    return out


@dataclass
class Song:
    name: str
    # Sequence of (chord_name, beats)
    progression: list[tuple[str, int]]
    bpm: float
    repeats: int = 4
    melody_octave: int = 5
    detune_cents: float = 0.0
    seed: int = 42
    truth: list[tuple[float, float, str]] = field(default_factory=list)

    def _events(self) -> list[tuple[str, int]]:
        return [event for _ in range(self.repeats) for event in self.progression]

    def render(self) -> np.ndarray:
        beat = 60.0 / self.bpm
        beat_samples = int(beat * SR)
        rng = np.random.default_rng(self.seed)
        detune = 2 ** (self.detune_cents / 1200)

        events = self._events()
        total_beats = sum(b for _, b in events)
        total_len = total_beats * beat_samples + int(1.5 * SR)
        mix = np.zeros(total_len)

        self.truth = []
        cursor_beats = 0
        for chord_name, beats in events:
            root, minor = parse_chord(chord_name)
            start = cursor_beats * beat_samples
            t0 = cursor_beats * beat
            self.truth.append((t0, t0 + beats * beat, chord_name))

            chord_tones = [root, (root + (3 if minor else 4)) % 12, (root + 7) % 12]
            base = 48 + root
            voicing = [base, base + (3 if minor else 4), base + 7]
            for b in range(beats):
                s = start + b * beat_samples
                # Comping: restrike the closed triad every beat
                for midi in voicing:
                    _add(mix, s, piano_note(midi_to_hz(midi) * detune, beat * 1.1, amp=0.5))
                # Bass: root on 1/3, fifth on 2/4
                midi = 36 + root if b % 2 == 0 else 36 + (root + 7) % 12
                _add(mix, s, bass_note(midi_to_hz(midi) * detune, beat * 0.95, amp=0.8))
            # Melody: chord tones + occasional stepwise passing notes
            for b in range(beats * 2):  # eighth-note-ish melody at half-beat grid
                if rng.random() < 0.25:
                    continue  # rest
                if rng.random() < 0.25:
                    pc = (rng.choice(chord_tones) + rng.choice([-1, 1, 2])) % 12
                else:
                    pc = rng.choice(chord_tones)
                midi = 12 * (self.melody_octave + 1) + int(pc)
                tone = piano_note(midi_to_hz(midi) * detune, beat * 0.6, amp=0.35)
                _add(mix, start + b * beat_samples // 2, tone)
            cursor_beats += beats

        drums = drum_hits(total_beats * beat_samples, beat_samples)
        mix[: len(drums)] += 0.7 * drums
        mix += 0.004 * rng.standard_normal(total_len)
        return _normalize_peak(mix)


@dataclass
class DenseSong(Song):
    """A mix closer to a real record. ``texture`` picks the harmony instrument."""

    key: str = "C"
    texture: str = "strum"  # strum | arpeggio | power | pad
    vocal_level: float = 0.55
    chord_tone_bias: float = 0.4  # how often the singer lands on a chord tone
    push_beats: float = 0.0  # harmony changes this many beats before the bar line

    def render(self) -> np.ndarray:
        beat = 60.0 / self.bpm
        rng = np.random.default_rng(self.seed)
        events = self._events()
        total_beats = sum(b for _, b in events)
        total_len = int((total_beats * beat + 1.5) * SR)
        harmony, bass, vocal = (np.zeros(total_len) for _ in range(3))

        def at(beats: float) -> int:
            return int(max(beats, 0.0) * beat * SR)

        self.truth = []
        cursor = 0
        for chord_name, beats in events:
            root, minor = parse_chord(chord_name)
            colour = COLOURS[CHORD_RE.match(chord_name).group(3)]
            on = cursor - (self.push_beats if cursor else 0.0)
            off = cursor + beats - self.push_beats
            if cursor + beats == total_beats:
                off = cursor + beats
            self.truth.append((on * beat, off * beat, chord_name))
            self._render_harmony(harmony, at, beat, on, off, root, minor, chord_name, colour, rng)
            for b in range(beats):
                # Root on the downbeat, then root/fifth/octave movement.
                step = 0 if b == 0 else int(rng.choice([0, 0, 7, 12]))
                where = on if b == 0 else cursor + b
                tone = bass_note(midi_to_hz(28 + (root - 4) % 12 + step), beat * 0.95, amp=0.7)
                _add(bass, at(where), tone)
            cursor += beats

        self._render_vocal(vocal, at, beat, total_beats, rng)
        drums = drum_hits(int(total_beats * beat * SR), int(beat * SR))
        mix = harmony + bass + self.vocal_level * vocal
        mix[: len(drums)] += 0.9 * drums
        mix = _reverb(mix, rng)
        mix += 0.006 * rng.standard_normal(total_len)
        return _normalize_peak(mix)

    def _render_harmony(self, out, at, beat, on, off, root, minor, name, colour, rng) -> None:
        third = 3 if minor else 4
        tones = [0, 7] if "sus" in name else [0, third, 7]
        tones = sorted({*tones, *(c for c in colour)})
        low = 40 + (root - 4) % 12
        voicing = [low, low + 7, *(low + 12 + i for i in tones)]
        if self.texture == "power":
            for b in np.arange(on, off, 1.0):
                _add(out, at(b), power_chord(low, min(1.0, off - b) * beat, amp=0.3))
        elif self.texture == "arpeggio":
            pattern = [0, 2, 3, 4 % len(voicing), 3, 2]
            for i, b in enumerate(np.arange(on, off, 0.5)):
                midi = voicing[pattern[i % len(pattern)] % len(voicing)]
                _add(out, at(b), piano_note(midi_to_hz(midi), beat * 1.6, amp=0.55))
        elif self.texture == "pad":
            t = np.arange(int((off - on) * beat * SR)) / SR
            env = np.minimum(t * 6, 1.0) * np.minimum((t[-1] - t) * 6 + 0.02, 1.0)
            for midi in voicing[1:]:
                f = midi_to_hz(midi)
                tone = sum(np.sin(2 * np.pi * f * k * t) / k for k in (1, 2, 3, 4))
                _add(out, at(on), 0.22 * tone * env)
        else:
            for i, b in enumerate(np.arange(on, off, 0.5)):
                if i % 4 == 2 and rng.random() < 0.5:
                    continue
                _add(out, at(b), strummed_chord(voicing, beat * 0.9, i % 2 == 1, rng, amp=0.28))

    def _render_vocal(self, out, at, beat, total_beats, rng) -> None:
        """Sing diatonic phrases that ignore bar lines and favour non-chord tones."""
        tonic, minor_key = parse_chord(self.key)
        scale = [0, 2, 3, 5, 7, 8, 10] if minor_key else [0, 2, 4, 5, 7, 9, 11]
        position = 0.0
        while position < total_beats - 1:
            if rng.random() < 0.18:
                position += float(rng.choice([0.5, 1.0, 2.0]))
                continue
            length = float(rng.choice([0.5, 0.5, 1.0, 1.0, 1.5, 2.0]))
            now = position * beat
            sounding = (parse_chord(n) for s, e, n in self.truth if s <= now < e)
            label = next(sounding, (tonic, minor_key))
            if rng.random() < self.chord_tone_bias:
                pc = (label[0] + int(rng.choice([0, 3 if label[1] else 4, 7]))) % 12
            else:
                pc = (tonic + int(rng.choice(scale))) % 12
            midi = 60 + pc
            _add(out, at(position), sung_note(midi_to_hz(midi), length * beat, rng, amp=0.55))
            position += length


def _reverb(signal: np.ndarray, rng: np.random.Generator, seconds: float = 0.35) -> np.ndarray:
    """Small room: exponentially decaying noise tail mixed in at -14 dB."""
    n = int(seconds * SR)
    tail = rng.standard_normal(n) * np.exp(-np.arange(n) / SR * 14)
    tail /= np.sqrt(np.sum(tail**2))
    size = len(signal) + n - 1
    wet = np.fft.irfft(np.fft.rfft(signal, size) * np.fft.rfft(tail, size), size)
    return signal + 0.2 * wet[: len(signal)]


def _normalize_peak(mix: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(mix))
    return (0.9 * mix / peak if peak > 0 else mix).astype(np.float32)


CLEAN_SONGS = [
    # Classic I-V-vi-IV pop in G ("axis of awesome" progression)
    Song("axis-g", [("G", 4), ("D", 4), ("Em", 4), ("C", 4)], bpm=120),
    # Let It Be-style verse in C
    Song("ballad-c", [("C", 4), ("G", 4), ("Am", 4), ("F", 4),
                      ("C", 4), ("G", 4), ("F", 2), ("C", 2)], bpm=74),
    # vi-IV-I-V minor-feel pop in A minor (Save Tonight / Zombie shape)
    Song("minor-am", [("Am", 4), ("F", 4), ("C", 4), ("G", 4)], bpm=126),
    # 50s doo-wop I-vi-IV-V in Eb (flat key + slight detune)
    Song("doowop-eb", [("Eb", 4), ("Cm", 4), ("Ab", 4), ("Bb", 4)], bpm=100,
         detune_cents=12.0),
    # Faster two-beat changes in D (tests temporal resolution)
    Song("fast-d", [("D", 2), ("A", 2), ("Bm", 2), ("G", 2),
                    ("D", 2), ("G", 2), ("A", 2), ("D", 2)], bpm=132, repeats=6),
    # E major with borrowed bVII (tests non-diatonic handling)
    Song("borrowed-e", [("E", 4), ("B", 4), ("C#m", 4), ("A", 4),
                        ("E", 4), ("D", 4), ("A", 4), ("E", 4)], bpm=112),
]

DENSE_SONGS = [
    # Two-beat acoustic loop under a loud lead vocal
    DenseSong("loop-am", [("Am", 2), ("F", 2), ("C", 2), ("G", 2)], bpm=120, repeats=8,
              key="C", texture="strum"),
    # Slow worship-style arpeggios with an add9 and uneven chord lengths
    DenseSong("arp-g", [("G", 8), ("Cadd9", 8), ("Em", 4), ("D", 4), ("Cadd9", 8)], bpm=131,
              repeats=2, key="G", texture="arpeggio"),
    # Pop-punk: thirdless distorted guitars, tracked at double time
    DenseSong("power-db", [("Db", 8), ("Bbm", 8), ("Gb", 8), ("Ab", 8)], bpm=173, repeats=2,
              key="Db", texture="power"),
    # Colour tones on every chord
    DenseSong("colour-c", [("Cmaj7", 4), ("Am7", 4), ("Fadd9", 4), ("Gsus4", 2), ("G7", 2)],
              bpm=92, repeats=3, key="C", texture="strum"),
    # Changes anticipated by half a beat
    DenseSong("pushed-e", [("E", 4), ("C#m", 4), ("A", 4), ("B", 4)], bpm=104, repeats=3,
              key="E", texture="strum", push_beats=0.5),
    # Minor key with a major V, sustained pads, very loud vocal
    DenseSong("pads-dm", [("Dm", 4), ("Bb", 4), ("F", 4), ("C", 4),
                          ("Gm", 4), ("Dm", 4), ("A", 4), ("Dm", 4)], bpm=84, repeats=1,
              key="Dm", texture="pad", vocal_level=0.8),
    # Eight-bar verse with a borrowed iv
    DenseSong("verse-a", [("A", 4), ("E", 4), ("F#m", 4), ("D", 4),
                          ("A", 4), ("E", 4), ("D", 4), ("Dm", 4)], bpm=116, repeats=2,
              key="A", texture="strum"),
]

SUITES = {"clean": CLEAN_SONGS, "dense": DENSE_SONGS}


def evaluate_song(song: Song, dump: bool = False, model: str = "btc") -> dict:
    from chordify.detector import analyze_signal

    detected = [
        (chord.start_time, chord.end_time, normalize_detected(chord.name))
        for chord in analyze_signal(song.render(), model=model).chords
    ]
    truth = [(start, end, parse_chord(name)) for start, end, name in song.truth]
    # Skip the first second (beat tracker warm-up) and the decaying tail.
    start, end = 1.0, truth[-1][1] - 0.5
    result = {"song": song.name, **score_segments(truth, detected, start, end)}
    if dump:
        result["dump"] = _timeline(truth, detected, start, end)
    return result


def _timeline(truth, detected, start: float, end: float) -> str:
    def at(segments, t):
        return next((label for s, e, label in segments if s <= t < e), None)

    rows, last = [], None
    for t in np.arange(start, end, 0.05):
        row = (at(truth, t), at(detected, t))
        if row != last:
            mark = "  " if row[0] == row[1] else "XX"
            rows.append(f"  {mark} {t:7.2f}s truth={label_name(row[0])}  got={label_name(row[1])}")
            last = row
    return "\n".join(rows)


def _evaluate_job(job: tuple[Song, bool, str]) -> dict:
    import torch

    torch.set_num_threads(1)  # one core per worker process
    return evaluate_song(*job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=[*SUITES, "all"], default="all")
    parser.add_argument("--model", choices=("btc", "template"), default="btc")
    parser.add_argument("--song", help="run only the named song")
    parser.add_argument("--dump", action="store_true", help="print detected-vs-truth timeline")
    parser.add_argument("--jobs", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()

    suites = {
        suite: [s for s in songs if args.song is None or s.name == args.song]
        for suite, songs in SUITES.items()
        if args.suite in (suite, "all")
    }
    jobs = [(song, args.dump, args.model) for songs in suites.values() for song in songs]
    if not jobs:
        choices = [s.name for songs in SUITES.values() for s in songs]
        raise SystemExit(f"Unknown song {args.song!r}; choices: {choices}")

    with ProcessPoolExecutor(max_workers=max(1, min(args.jobs, len(jobs)))) as pool:
        results = {r["song"]: r for r in pool.map(_evaluate_job, jobs)}

    for suite, songs in suites.items():
        rows = [results[s.name] for s in songs]
        if not rows:
            continue
        print(f"[{suite}]")
        for r in rows:
            print(
                f"{r['song']:<12} accuracy={r['accuracy']:.3f} root={r['root_accuracy']:.3f} "
                f"segmentation={r['segmentation']:.3f} no-chord={r['no_chord_rate']:.3f} "
                f"changes={r['changes']}/{r['true_changes']}"
            )
            if "dump" in r:
                print(r["dump"])
        print(
            f"{'MEAN':<12} accuracy={np.mean([r['accuracy'] for r in rows]):.3f} "
            f"root={np.mean([r['root_accuracy'] for r in rows]):.3f} "
            f"segmentation={np.mean([r['segmentation'] for r in rows]):.3f}"
        )


if __name__ == "__main__":
    main()
