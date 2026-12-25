"""Format and align chords with lyrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .chords import Chord
from .transcriber import LyricLine, attaches_to_previous

# A chord this close to a word's onset is written over the start of that word:
# singers and word timings both wander around the beat by about this much.
SNAP_SECONDS = 0.35
# A change this far ahead of a line can still lead into it.
LEAD_IN_SECONDS = 2.0
# A chord held into a new section is restated only if it lasts this much longer.
HELD_CHORD_SECONDS = 1.0
# Instrumental passages at least this long get their own chord-only block.
INSTRUMENTAL_SECONDS = 6.0
SECTION_PAUSE_SECONDS = 3.0
BARS_PER_ROW = 4


@dataclass
class ChordPosition:
    """A chord attached to a lyric line.

    ``word_index`` -1 means "leading into the line" and the number of words
    means "after the last word". ``char_offset`` is the position inside the word.
    """

    chord_name: str
    word_index: int
    char_offset: int = 0


@dataclass
class _Row:
    """One lyric line plus the chords written above it."""

    line: LyricLine
    positions: list[ChordPosition] = field(default_factory=list)


def locate_chord(line: LyricLine, time: float) -> tuple[int, int]:
    """Return ``(word_index, char_offset)`` for a chord change at ``time``."""
    words = line.words
    if time < words[0].start_time - SNAP_SECONDS:
        return -1, 0
    nearest = min(range(len(words)), key=lambda i: abs(words[i].start_time - time))
    if abs(words[nearest].start_time - time) <= SNAP_SECONDS:
        return nearest, 0

    current = max(i for i, word in enumerate(words) if word.start_time <= time)
    word = words[current]
    if time >= word.end_time:
        return current + 1, 0
    # The change falls inside a held word: place it proportionally.
    progress = (time - word.start_time) / max(word.end_time - word.start_time, 0.001)
    return current, min(round(progress * len(word.text)), len(word.text) - 1)


def _owning_line(lines: Sequence[LyricLine], time: float) -> int:
    """Index of the line a chord change belongs to; -1 means before the first."""
    index = -1
    for i, line in enumerate(lines):
        ahead = line.start_time - time
        # Between two lines, a change belongs to the nearer one.
        after_previous = time - lines[i - 1].end_time if i else float("inf")
        if ahead <= SNAP_SECONDS or ahead <= min(LEAD_IN_SECONDS, after_previous):
            index = i
    return index


def _layout_row(row: _Row) -> tuple[str, str]:
    """Render a row, widening the lyrics where chord symbols need the room."""
    by_word: dict[int, list[ChordPosition]] = {}
    for position in row.positions:
        by_word.setdefault(position.word_index, []).append(position)

    chords = " ".join(position.chord_name for position in by_word.get(-1, []))
    lyrics = " " * (len(chords) + 1) if chords else ""
    for index, word in enumerate(row.line.words):
        if index and not attaches_to_previous(word.text):
            lyrics += " "
        attached = by_word.get(index, [])
        glued = index > 0 and not lyrics.endswith(" ")  # e.g. "-te": never split off
        if attached and chords and not glued:
            lyrics = lyrics.ljust(len(chords) + 1 - attached[0].char_offset)
        start = len(lyrics)
        for position in attached:
            column = max(start + position.char_offset, len(chords) + 1 if chords else 0)
            chords = chords.ljust(column) + position.chord_name
        lyrics += word.text

    for position in by_word.get(len(row.line.words), []):
        column = max(len(lyrics) + 2, len(chords) + 2)
        chords = chords.ljust(column) + position.chord_name
    return chords.rstrip(), lyrics.rstrip()


def _bars(chords: Sequence[Chord], downbeats: np.ndarray, start: float, end: float):
    """Split ``[start, end]`` into bars, each a tuple of the chords sounding in it."""
    slack = 0.15 * float(np.median(np.diff(downbeats)))
    edges = [t for t in downbeats if start - slack <= t < end - slack]
    if len(edges) < 2:
        return []
    bars = []
    last_bar_end = min(2 * edges[-1] - edges[-2], end)
    for left, right in zip(edges, [*edges[1:], last_bar_end]):
        names = [
            chord.name
            for chord in chords
            if min(chord.end_time, right) - max(chord.start_time, left) > slack
        ]
        if names:
            bars.append(tuple(names))
    return bars


def _shortest_loop(items: Sequence) -> int:
    """Length of the shortest prefix that repeats through all of ``items``."""
    for size in range(1, len(items) // 2 + 1):
        if all(items[i] == items[i % size] for i in range(len(items))):
            return size
    return len(items)


def format_instrumental(
    chords: Sequence[Chord], start: float, end: float, downbeats: np.ndarray | None = None
) -> list[str]:
    """Render a passage without lyrics, in bars when the bar lines are known."""
    chords = [c for c in chords if min(c.end_time, end) - max(c.start_time, start) > 0.2]
    if not chords:
        return []
    bars = []
    if downbeats is not None and len(downbeats) > 2:
        bars = _bars(chords, downbeats, start, end)
    units = ["  ".join(bar) for bar in bars] or [chord.name for chord in chords]

    loop = _shortest_loop(units)
    repeats, remainder = divmod(len(units), loop)
    blocks = [(units[:loop], repeats)]
    if remainder and repeats > 1:
        blocks.append((units[-remainder:], 1))
    rows = []
    for block, count in blocks:
        per_row = BARS_PER_ROW if bars else 2 * BARS_PER_ROW
        for i in range(0, len(block), per_row):
            chunk = block[i : i + per_row]
            rows.append(f"| {' | '.join(chunk)} |" if bars else "    ".join(chunk))
        if count > 1:
            rows[-1] += f"  (x{count})"
    return rows


def format_aligned_output(
    lines: list[LyricLine],
    chords: list[Chord],
    title: str | None = None,
    downbeats: np.ndarray | None = None,
) -> str:
    """
    Format complete output with chords aligned above lyrics.

    Every chord change is written: over the word it lands on, after the last
    word if it falls between two lines, or in a chord-only block when the
    passage has no lyrics. A chord that is merely held is not repeated, except
    to open a new section or a chord-only block.

    Args:
        lines: List of lyric lines with timing
        chords: List of detected chords
        title: Optional song title
        downbeats: Optional bar start times, used to lay out instrumentals

    Returns:
        Formatted string with chords above lyrics
    """
    output: list[str] = []
    if title:
        output += [title, "=" * len(title), ""]
    if not lines:
        if chords:
            span = chords[0].start_time, chords[-1].end_time
            output += format_instrumental(chords, *span, downbeats)
        return "\n".join(output)

    rows = [_Row(line) for line in lines]
    song_end = max([lines[-1].end_time, *(chord.end_time for chord in chords)])
    gaps = [(-1, 0.0, lines[0].start_time)]
    gaps += [(i, a.end_time, b.start_time) for i, (a, b) in enumerate(zip(lines, lines[1:]))]
    gaps.append((len(lines) - 1, lines[-1].end_time, song_end))
    instrumentals = {
        index: (start + (SNAP_SECONDS if index >= 0 else 0.0), end - SNAP_SECONDS)
        for index, start, end in gaps
        if end - start >= INSTRUMENTAL_SECONDS
    }

    for chord in chords:
        owner = _owning_line(lines, chord.start_time)
        if owner in instrumentals:
            start, end = instrumentals[owner]
            if start <= chord.start_time < end:
                continue  # written in the chord-only block
        if owner >= 0:
            word_index, offset = locate_chord(lines[owner], chord.start_time)
            rows[owner].positions.append(ChordPosition(chord.name, word_index, offset))

    def sounding_at(time: float) -> str | None:
        return next((c.name for c in chords if c.start_time <= time < c.end_time), None)

    def add_instrumental(index: int, label: str) -> None:
        if index not in instrumentals:
            return
        block = format_instrumental(chords, *instrumentals[index], downbeats)
        if block:
            if output and output[-1]:
                output.append("")
            output.extend([f"[{label}]", *block, ""])

    add_instrumental(-1, "Intro")
    previous_end = lines[0].start_time
    for i, row in enumerate(rows):
        new_section = i == 0 or row.line.start_time - previous_end > SECTION_PAUSE_SECONDS
        if new_section:
            if output and output[-1]:
                output.append("")
            # Remind the reader which chord is being held into the section.
            held = sounding_at(row.line.start_time)
            if (
                held
                and held == sounding_at(row.line.start_time + HELD_CHORD_SECONDS)
                and not any(p.word_index <= 0 for p in row.positions)
            ):
                row.positions.insert(0, ChordPosition(held, 0))
        chord_line, lyric_line = _layout_row(row)
        if chord_line:
            output.append(chord_line)
        output.append(lyric_line)
        previous_end = row.line.end_time
        if i < len(rows) - 1:
            add_instrumental(i, "Instrumental")
    add_instrumental(len(rows) - 1, "Outro")
    while output and not output[-1]:
        output.pop()
    return "\n".join(output)
