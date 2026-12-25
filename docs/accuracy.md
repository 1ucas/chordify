# Accuracy

All numbers come from three commercial recordings: a two-chords-per-bar pop loop
(Save Tonight), a Portuguese worship ballad (Senhor Te Quero) and dense pop-punk
(Welcome To My Life). That is a small sample. It is enough to tell a large
improvement from a small one, not to promise a figure for the next song.

## Chords

Share of time with the right root and major/minor quality:

| Song | Previous detector | BTC (default) | `--chord-model template` |
|------|---:|---:|---:|
| Save Tonight | 82.0% | **97.0%** | 85.6% |
| Senhor Te Quero | 77.4% | **99.0%** | 80.2% |
| Welcome To My Life | 76.5% | **89.3%** | 73.3% |
| **Mean** | 78.6% | **95.1%** | 79.7% |

Most of what is left is *when* a chord changes, not *which* chord it is: in the
middle 60% of each chord the default is right 97% of the time.

On the synthesized suites in `scripts/chord_eval.py` (previous / BTC / template):
clean 98.0% / 99.4% / 99.4%, dense 89.1% / 93.9% / 91.8%. The known weak spot is
distorted power chords with nothing else playing a third: the root is right, but
the network may guess major where the key implies minor.

### Method

The references are in `scripts/reference_chords/` (chord names and times only).
Names come from human-made charts. Times were placed on the isolated bass and
harmony stems, not by the detector, then shifted onto the drum onsets.
Passages the charts do not cover, such as solos and bridges, are not scored.

```bash
python scripts/real_song_eval.py [--model template]
```

## Charts

How often a chord in the human chart appears over the same word, give or take
one, in the finished output (F1, so extra chords count against it):

| Song | Previous | Now, Whisper | Now, Cohere |
|------|---:|---:|---:|
| Save Tonight | 0.76 | 0.91 | **0.95** |
| Senhor Te Quero | 0.66 | **0.98** | 0.96 |
| Welcome To My Life | 0.49 | 0.87 | **0.91** |
| **Mean** | 0.63 | 0.92 | **0.94** |

This one cannot be re-run from the repo, because the charts contain copyrighted
lyrics.

## Lyrics

See [Transcription Benchmark](transcription-benchmark.md).

## Tried and rejected

Worth knowing before trying them again:

- **Separating vocals before reading chords.** Helped the old detector; makes no
  useful difference to BTC (mean 95.1% without, 93.9% with Demucs).
- **Feeding isolated vocals to Whisper.** Word error rate went *up* on two of the
  three songs, and on all three when only the sung regions or a vocals-forward
  blend were used. Whole phrases were skipped after long silences.
- **Combining BTC with a second chord network** (the ACE conformer, or
  ChordMini's 2E1D). No gain once chords are decoded on the beat.
- **Averaging predictions over transposed copies of the song.** Worse by almost
  two points.
- **Nudging chords towards the song's key.** By the time it is strong enough to
  fix power chords, it also erases genuinely borrowed chords.
- **The full-size Beat This! model** (20M parameters). Same result as the 2M one.
