"""Score chord detection on real recordings with time-aligned references.

``scripts/reference_chords/<video id>.json`` holds chord names and times only.
The names come from human-made charts; the change times were placed on the
isolated bass and harmony stems and aligned to the drum onsets, independently
of the detector. Passages the charts do not cover are left out and not scored.

The recordings themselves cannot ship with the repo. Run ``chordify`` once on
each video to cache its audio; songs without cached audio are skipped.

Usage:
    python scripts/real_song_eval.py
    python scripts/real_song_eval.py --model template
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "scripts")]

from chord_eval import normalize_detected, parse_chord, score_segments  # noqa: E402

REFERENCES = REPO_ROOT / "scripts" / "reference_chords"
AUDIO = REPO_ROOT / ".cache" / "audio"


def annotated_spans(truth: list) -> list[list]:
    """Split the reference into runs of back-to-back chords."""
    spans: list[list] = []
    for segment in truth:
        if spans and segment[0] - spans[-1][-1][1] < 0.05:
            spans[-1].append(segment)
        else:
            spans.append([segment])
    return spans


def evaluate(job: tuple[str, str]) -> dict:
    video_id, model = job
    import torch

    from chordify.detector import analyze_chords

    torch.set_num_threads(2)
    reference = json.loads((REFERENCES / f"{video_id}.json").read_text(encoding="utf-8"))
    truth = [(start, end, parse_chord(name)) for start, end, name in reference["chords"]]
    detected = [
        (chord.start_time, chord.end_time, normalize_detected(chord.name))
        for chord in analyze_chords(AUDIO / f"{video_id}.wav", model=model).chords
    ]

    totals: dict[str, float] = {}
    scored = 0.0
    for span in annotated_spans(truth):
        start, end = span[0][0], span[-1][1]
        for name, value in score_segments(span, detected, start, end).items():
            totals[name] = totals.get(name, 0.0) + value * (end - start)
        scored += end - start
    return {
        "title": reference["title"],
        "seconds": scored,
        **{name: value / scored for name, value in totals.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("btc", "template"), default="btc")
    args = parser.parse_args()

    songs = sorted(path.stem for path in REFERENCES.glob("*.json"))
    cached = [video_id for video_id in songs if (AUDIO / f"{video_id}.wav").exists()]
    for video_id in sorted(set(songs) - set(cached)):
        print(f"skipping {video_id}: no cached audio (run chordify on the video first)")
    if not cached:
        raise SystemExit(1)

    with ProcessPoolExecutor(max_workers=min(3, len(cached))) as pool:
        results = list(pool.map(evaluate, [(video_id, args.model) for video_id in cached]))
    for r in results:
        print(
            f"{r['title'][:40]:<40} accuracy={r['accuracy']:.3f} "
            f"segmentation={r['segmentation']:.3f} ({r['seconds']:.0f}s scored)"
        )
    print(
        f"{'MEAN':<40} accuracy={np.mean([r['accuracy'] for r in results]):.3f} "
        f"segmentation={np.mean([r['segmentation'] for r in results]):.3f}"
    )


if __name__ == "__main__":
    main()
