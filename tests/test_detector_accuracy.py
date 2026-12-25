"""End-to-end chord detection regression tests on synthesized audio.

Renders short progressions with known chords and asserts the detector recovers
them. The full benchmark lives in scripts/chord_eval.py.
"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from chord_eval import SR, DenseSong, Song, evaluate_song, midi_to_hz, piano_note  # noqa: E402

from chordify import detector  # noqa: E402
from chordify.beats import BeatGrid, fill_beat_gaps  # noqa: E402
from chordify.weights import get_model_cache_dir  # noqa: E402

MINI = dict(progression=[("C", 4), ("G", 4), ("Am", 4), ("F", 4)], bpm=110, repeats=2)
MODELS_CACHED = all(
    (get_model_cache_dir() / name).exists()
    for name in ("btc_chordmini.safetensors", "beat_this_small0.safetensors")
)


def _true_grid(song: Song, seconds: float) -> BeatGrid:
    beats = np.arange(0.0, seconds, 60.0 / song.bpm)
    return BeatGrid(beats=beats, downbeats=beats[::4])


class TemplateDetectorTests(unittest.TestCase):
    """The offline fallback: no model weights involved."""

    def setUp(self) -> None:
        self.song = Song("mini", **MINI)
        self.audio = self.song.render()
        grid = _true_grid(self.song, len(self.audio) / SR)
        patcher = mock.patch.object(detector, "track_beats", return_value=grid)
        self.track_beats = patcher.start()
        self.addCleanup(patcher.stop)

    def test_pop_progression_is_recovered_exactly(self) -> None:
        analysis = detector.analyze_signal(self.audio, model="template")

        self.assertEqual(
            [chord.name for chord in analysis.chords],
            ["C", "G", "Am", "F", "C", "G", "Am", "F"],
        )
        self.assertEqual(analysis.key.signature, 0)
        bar = 4 * 60.0 / self.song.bpm
        for index, chord in enumerate(analysis.chords):
            self.assertLess(abs(chord.start_time - index * bar), 0.3)

    def test_detuned_recording_is_read_in_the_right_key(self) -> None:
        # 40 cents sharp: the tuning estimate is in semitones, the chroma in
        # thirds of a semitone. Mixing them up corrected only a third of it.
        song = Song("sharp", detune_cents=40.0, **MINI)
        analysis = detector.analyze_signal(song.render(), model="template")
        self.assertEqual([c.name for c in analysis.chords][:4], ["C", "G", "Am", "F"])

    def test_beats_come_from_the_full_mix_not_the_isolated_harmony(self) -> None:
        # Without drums the tracker can lock onto the wrong tempo, which wrecks
        # every chord boundary, so isolation must not change what it hears.
        harmony = self.audio * 0.5
        detector.analyze_signal(self.audio, harmony, model="template")
        heard = self.track_beats.call_args.args[0]
        reference = detector._normalize_loudness(self.audio)
        np.testing.assert_allclose(heard, reference, rtol=1e-5)

    def test_missing_model_falls_back_to_templates(self) -> None:
        with mock.patch("chordify.btc.ensure_weights", side_effect=OSError("offline")):
            from chordify import btc

            btc._get_model.cache_clear()
            self.addCleanup(btc._get_model.cache_clear)
            with mock.patch("builtins.print") as printed:
                analysis = detector.analyze_signal(self.audio, model="btc")
        self.assertEqual([c.name for c in analysis.chords][:4], ["C", "G", "Am", "F"])
        self.assertIn("using chroma templates", printed.call_args_list[0].args[0])


@unittest.skipUnless(MODELS_CACHED, "chord/beat model weights are not cached")
class NeuralDetectorTests(unittest.TestCase):
    def test_clean_progression(self) -> None:
        result = evaluate_song(Song("mini", **MINI))
        self.assertGreater(result["accuracy"], 0.95)
        self.assertEqual(result["changes"], result["true_changes"])

    def test_loud_vocals_do_not_derail_two_beat_changes(self) -> None:
        song = DenseSong(
            "loop", [("Am", 2), ("F", 2), ("C", 2), ("G", 2)], bpm=120, repeats=4, key="C"
        )
        self.assertGreater(evaluate_song(song)["accuracy"], 0.85)

    def test_quiet_recordings_give_the_same_chords(self) -> None:
        audio = Song("mini", **MINI).render()
        loud = detector.analyze_signal(audio).chords
        quiet = detector.analyze_signal(audio * 0.01).chords
        self.assertEqual([c.name for c in loud], [c.name for c in quiet])

    def test_inversions_are_read_from_the_bass(self) -> None:
        seconds = 2.0
        track = np.zeros(int(8 * seconds * SR))
        # C, G/B, Am, F/C twice over: plain triads above, a stepwise bass below.
        shapes = [((48, 52, 55), 36), ((55, 59, 62), 35), ((57, 60, 64), 33), ((53, 57, 60), 36)]
        for bar in range(8):
            chord, bass = shapes[bar % 4]
            for beat in range(4):
                start = int((bar * seconds + beat * seconds / 4) * SR)
                for midi, level in [*((m + 12, 0.35) for m in chord), (bass, 1.0)]:
                    tone = piano_note(midi_to_hz(midi), seconds / 4, amp=level)
                    track[start : start + len(tone)] += tone[: len(track) - start]
        beats = np.arange(0.0, 16.0, 0.5)
        grid = BeatGrid(beats=beats, downbeats=beats[::4])
        with mock.patch.object(detector, "track_beats", return_value=grid):
            names = [c.name for c in detector.analyze_signal(track.astype(np.float32)).chords]
        self.assertEqual(names[:4], ["C", "G/B", "Am", "F/C"])


class BeatGridTests(unittest.TestCase):
    def test_gaps_are_filled_at_the_local_tempo(self) -> None:
        beats = np.array([4.0, 4.5, 5.0, 5.5, 8.0, 8.5, 9.0])
        filled = fill_beat_gaps(beats, duration=11.0)
        self.assertLessEqual(filled[0], 0.5)
        self.assertGreaterEqual(filled[-1], 10.5)
        np.testing.assert_allclose(np.diff(filled), 0.5, atol=1e-6)

    def test_no_beats_still_gives_a_grid(self) -> None:
        self.assertGreater(len(fill_beat_gaps(np.array([]), duration=5.0)), 5)


if __name__ == "__main__":
    unittest.main()
