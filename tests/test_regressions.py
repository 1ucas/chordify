import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from chordify import downloader, transcriber
from chordify.chords import Chord, absorb_short_chords, estimate_key, parse_key
from chordify.cli import clean_video_title, display_transposition, transform_chords_for_display
from chordify.formatter import format_aligned_output, format_instrumental, locate_chord
from chordify.notation import prefer_flats_for_key
from chordify.transcriber import (
    LyricLine,
    Word,
    _align_qwen3_words,
    _is_hallucination,
    _qwen3_language_code,
    cohere_unavailable_reason,
    group_words_into_lines,
    transcribe_audio,
)


def _line(*words: tuple[float, float, str]) -> LyricLine:
    return LyricLine([Word(*w) for w in words], words[0][0], words[-1][1])


def _loop(names: list[str], count: int, seconds: float = 2.0) -> list[Chord]:
    return [
        Chord(i * seconds, (i + 1) * seconds, names[i % len(names)]) for i in range(count)
    ]


class CliRegressionTests(unittest.TestCase):
    def test_clean_video_title_strips_lyrics_boilerplate(self) -> None:
        self.assertEqual(
            clean_video_title("Simple Plan - Welcome To My Life (Lyrics)"),
            "Simple Plan - Welcome To My Life",
        )

    def test_transform_chords_for_display_transposes_extensions_and_slash(self) -> None:
        chords = [
            Chord(start_time=0.0, end_time=2.0, name="C#"),
            Chord(start_time=2.0, end_time=4.0, name="A#m/F"),
        ]

        transformed = transform_chords_for_display(chords, transpose=1)

        self.assertEqual([chord.name for chord in transformed], ["D", "Bm/F#"])

    def test_display_key_compares_key_signatures(self) -> None:
        # Asking for the key a minor song is already in used to transpose it.
        for source in ("Am", "C"):
            for target, semitones in (("Am", 0), ("C", 0), ("Em", -5), ("D", 2)):
                with self.subTest(source=source, target=target):
                    self.assertEqual(
                        display_transposition(parse_key(source), target, 0)[0], semitones
                    )

    def test_display_key_keeps_the_typed_accidental(self) -> None:
        self.assertEqual(display_transposition(parse_key("C"), "Gb", 0), (-6, True))
        self.assertEqual(display_transposition(parse_key("C"), "F#", 0), (-6, False))

    def test_unknown_key_names_are_rejected(self) -> None:
        for name in ("H", "", "Cm7", "do"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                parse_key(name)


class KeyTests(unittest.TestCase):
    def test_key_from_chords(self) -> None:
        cases = [
            (["Am", "F", "C", "G"], "Am", 0),
            (["G", "D", "Em", "C"], "G", 7),
            (["Db", "Bbm", "Gb", "Ab"], "Db", 1),
            (["E", "B", "C#m", "A", "E", "D", "A", "E"], "E", 4),
        ]
        for names, name, signature in cases:
            with self.subTest(names=names):
                key = estimate_key(_loop(names, 4 * len(names)))
                self.assertEqual((key.name, key.signature), (name, signature))

    def test_no_chords_has_no_key(self) -> None:
        self.assertIsNone(estimate_key([]))

    def test_sharp_keys_are_not_spelled_with_flats(self) -> None:
        # B major has five sharps; it used to be written with Gb and Abm.
        flat_keys = [tonic for tonic in range(12) if prefer_flats_for_key(tonic)]
        self.assertEqual(flat_keys, [1, 3, 5, 8, 10])


class ChordTimelineTests(unittest.TestCase):
    def test_short_chords_are_absorbed_without_leaving_holes(self) -> None:
        chords = [Chord(0.0, 2.0, "C"), Chord(2.0, 2.2, "Am"), Chord(2.2, 4.0, "C")]
        self.assertEqual(absorb_short_chords(chords, 0.5), [Chord(0.0, 4.0, "C")])

    def test_silence_between_chords_is_preserved(self) -> None:
        chords = [Chord(0.0, 2.0, "C"), Chord(6.0, 8.0, "C")]
        self.assertEqual(absorb_short_chords(chords, 0.5), chords)


class DownloaderTests(unittest.TestCase):
    VIDEO = "Nntd2fgMUYw"

    def setUp(self) -> None:
        self.cache = Path(tempfile.mkdtemp())
        self.workdir = Path(tempfile.mkdtemp())
        patcher = mock.patch.object(downloader, "get_cache_dir", return_value=self.cache)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _fake_ytdl(self, requested: list, options: list):
        test = self

        class FakeYoutubeDL:
            def __init__(self, opts):
                options.append(opts)
                self.folder = Path(opts["outtmpl"]).parent

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def extract_info(self, url, download):
                requested.append(url)
                (self.folder / f"{test.VIDEO}.wav").write_bytes(b"the right song")
                return {"id": test.VIDEO, "title": "Song", "duration": 3}

        return mock.patch.object(downloader.yt_dlp, "YoutubeDL", FakeYoutubeDL)

    def test_url_shapes(self) -> None:
        for url in (
            f"https://www.youtube.com/watch?v={self.VIDEO}&list=RD{self.VIDEO}",
            f"https://www.youtube.com/watch?list=RD{self.VIDEO}&v={self.VIDEO}",
            f"https://www.youtube.com/watch?app=desktop&v={self.VIDEO}",
            f"https://music.youtube.com/watch?v={self.VIDEO}&si=x",
            f"https://youtu.be/{self.VIDEO}?si=x",
            f"https://www.youtube.com/live/{self.VIDEO}?feature=share",
            f"https://www.youtube.com/shorts/{self.VIDEO}",
            f"youtube.com/watch?v={self.VIDEO}",
        ):
            with self.subTest(url=url):
                self.assertEqual(downloader.extract_video_id(url), self.VIDEO)

    def test_other_hosts_and_playlists_are_rejected(self) -> None:
        for url in (
            f"https://notyoutube.com/watch?v={self.VIDEO}",
            f"https://example.com/?u=youtube.com/watch?v={self.VIDEO}",
            "https://www.youtube.com/playlist?list=PL123",
        ):
            with self.subTest(url=url):
                self.assertFalse(downloader.is_valid_youtube_url(url))

    def test_playlist_links_download_only_the_video(self) -> None:
        requested, options = [], []
        with self._fake_ytdl(requested, options):
            result = downloader.download_audio(
                f"https://www.youtube.com/watch?v={self.VIDEO}&list=RD{self.VIDEO}"
            )
        self.assertEqual(requested, [f"https://www.youtube.com/watch?v={self.VIDEO}"])
        self.assertTrue(options[0]["noplaylist"])
        # Once cached, no temporary copy is left behind.
        self.assertEqual(result.audio_path, self.cache / f"{self.VIDEO}.wav")
        self.assertFalse(Path(options[0]["outtmpl"]).parent.exists())

    def test_failed_downloads_explain_the_usual_cause_and_clean_up(self) -> None:
        folders = []

        def fail(opts):
            folders.append(Path(opts["outtmpl"]).parent)
            raise downloader.yt_dlp.utils.DownloadError("HTTP Error 403: Forbidden")

        with mock.patch.object(downloader.yt_dlp, "YoutubeDL", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "pip install -U 'yt-dlp"):
                downloader.download_audio(f"https://youtu.be/{self.VIDEO}")
        self.assertFalse(folders[0].exists())

    def test_other_wavs_in_the_folder_are_not_mistaken_for_the_download(self) -> None:
        (self.workdir / "0_another_song.wav").write_bytes(b"the wrong song")
        with self._fake_ytdl([], []):
            result = downloader.download_audio(
                f"https://youtu.be/{self.VIDEO}", output_dir=self.workdir
            )
        self.assertEqual(result.audio_path.read_bytes(), b"the right song")
        self.assertEqual((self.cache / f"{self.VIDEO}.wav").read_bytes(), b"the right song")
        self.assertEqual(
            json.loads((self.cache / f"{self.VIDEO}.json").read_text())["title"], "Song"
        )


class TranscriberRegressionTests(unittest.TestCase):
    def test_group_words_uses_segments_and_cleans_hyphen_spacing(self) -> None:
        words = [
            Word(0.0, 0.2, "Escrever", segment_id=0),
            Word(0.2, 0.3, "-te", segment_id=0),
            Word(0.4, 0.6, "uma", segment_id=0),
            Word(0.7, 0.9, "carta", segment_id=0),
            Word(3.0, 3.2, "longa", segment_id=1),
            Word(3.3, 3.5, "e", segment_id=1),
            Word(3.6, 3.9, "clara", segment_id=1),
        ]

        lines = group_words_into_lines(words)

        self.assertEqual(
            [line.text for line in lines], ["Escrever-te uma carta", "longa e clara"]
        )

    def test_long_phrases_split_at_the_comma_not_at_the_limit(self) -> None:
        text = "walking down the empty road tonight, looking for a place to rest my head"
        words = [Word(i * 0.4, i * 0.4 + 0.35, w) for i, w in enumerate(text.split())]
        self.assertEqual(
            [line.text for line in group_words_into_lines(words)],
            ["walking down the empty road tonight,", "looking for a place to rest my head"],
        )

    def test_a_held_back_last_word_stays_on_its_line(self) -> None:
        words = [Word(0.0, 0.5, "a"), Word(0.6, 1.0, "carta"), Word(1.1, 2.0, "chegou")]
        lines = group_words_into_lines([*words, Word(5.0, 6.0, "tarde.")])
        self.assertEqual([line.text for line in lines], ["a carta chegou tarde."])
        # A new sentence after the same pause is a new line
        lines = group_words_into_lines([*words, Word(5.0, 6.0, "Tarde")])
        self.assertEqual(len(lines), 2)

    def test_capitals_start_lines_only_when_they_are_rare(self) -> None:
        english = "we go down to the river Then we come back home again".split()
        german = "der Mann und die Frau sehen den Hund und das Haus am See".split()

        def texts(tokens):
            words = [Word(i * 0.4, i * 0.4 + 0.38, w) for i, w in enumerate(tokens)]
            return [line.text for line in group_words_into_lines(words)]

        self.assertEqual(texts(english)[1].split()[0], "Then")
        self.assertLessEqual(len(texts(german)), 2)

    def test_whisper_hallucinations_are_told_apart_from_lyrics(self) -> None:
        def segment(probability, repetition, text="la la", no_speech=0.7):
            return {
                "text": text,
                "words": [{"probability": probability}] * 3,
                "compression_ratio": repetition,
                "no_speech_prob": no_speech,
            }

        self.assertTrue(_is_hallucination(segment(0.30, 1.0)))  # barely believed
        self.assertTrue(_is_hallucination(segment(0.90, 14.0)))  # endless loop
        self.assertTrue(_is_hallucination(segment(0.95, 1.0, "Legendas pela comunidade")))
        # A repeated chorus, and a real opening line that Whisper flags as music
        self.assertFalse(_is_hallucination(segment(0.85, 3.2)))
        self.assertFalse(_is_hallucination(segment(0.55, 1.8)))

    def test_auto_uses_cohere_only_where_it_can_run(self) -> None:
        def chosen(reason=None, failure=None, **options):
            backends = {
                "cohere": mock.Mock(return_value="cohere", side_effect=failure),
                "whisper": mock.Mock(return_value="whisper"),
            }
            with (
                mock.patch.object(transcriber, "cohere_unavailable_reason", return_value=reason),
                mock.patch.object(transcriber, "_transcribe_with_cohere", backends["cohere"]),
                mock.patch.object(transcriber, "_transcribe_with_whisper", backends["whisper"]),
            ):
                return transcribe_audio(Path("song.wav"), **options)

        self.assertEqual(chosen(), "cohere")
        self.assertEqual(chosen(reason="not installed"), "whisper")
        self.assertEqual(chosen(model_name="large-v3-turbo"), "whisper")
        with mock.patch("builtins.print"):
            self.assertEqual(chosen(failure=RuntimeError("out of memory")), "whisper")
        self.assertIn("language `sv`", cohere_unavailable_reason("sv"))

    def test_regional_language_codes_are_accepted(self) -> None:
        for given, passed in (("pt-BR", "pt"), ("en_US", "en"), ("pt", "pt"), ("French", "French")):
            with (
                self.subTest(given=given),
                mock.patch.object(transcriber, "_transcribe_with_whisper") as whisper,
            ):
                transcribe_audio(Path("song.wav"), language=given, backend="whisper")
                self.assertEqual(whisper.call_args.kwargs["language"], passed)

    def test_unknown_backend_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unsupported transcriber"):
            transcribe_audio(Path("song.wav"), backend="nope")

    def test_qwen3_words_keep_transcript_punctuation(self) -> None:
        # The aligner strips punctuation/hyphens; the transcript keeps them.
        text = "Quero tocar-te, Senhor. Eu te amo"
        starts = [0.0, 0.3, 0.6, 1.1, 1.4, 1.7]
        items = [
            SimpleNamespace(text=t, start_time=start, end_time=start + 0.25)
            for t, start in zip(["Quero", "tocarte", "Senhor", "Eu", "te", "amo"], starts)
        ]

        words = _align_qwen3_words(text, items)

        self.assertEqual(
            [w.text for w in words], ["Quero", "tocar-te,", "Senhor.", "Eu", "te", "amo"]
        )
        self.assertEqual(words[2].start_time, 0.6)
        lines = group_words_into_lines(words)
        self.assertEqual([line.text for line in lines], ["Quero tocar-te, Senhor.", "Eu te amo"])

    def test_qwen3_words_resync_after_chunk_boundary_glue(self) -> None:
        # Chunk texts are concatenated without a separator upstream.
        text = "the end of oneStart of two"
        items = [
            SimpleNamespace(text=t, start_time=float(i), end_time=i + 0.5)
            for i, t in enumerate(["the", "end", "of", "one", "Start", "of", "two"])
        ]

        words = _align_qwen3_words(text, items)

        self.assertEqual(
            [w.text for w in words], ["the", "end", "of", "one", "Start", "of", "two"]
        )

    def test_qwen3_language_names_map_to_codes(self) -> None:
        self.assertEqual(_qwen3_language_code("Portuguese"), "pt")
        self.assertEqual(_qwen3_language_code("English,Portuguese"), "en")
        self.assertEqual(_qwen3_language_code("Klingon"), "klingon")

    def test_parakeet_requests_word_timestamps(self) -> None:
        output = SimpleNamespace(
            text="hello world",
            timestamp={
                "word": [
                    {"word": "hello", "start": 0.0, "end": 0.4},
                    {"word": "world", "start": 0.5, "end": 0.9},
                ]
            },
        )
        model = mock.Mock()
        model.transcribe.return_value = [output]
        asr = types.ModuleType("nemo.collections.asr")
        asr.models = SimpleNamespace(
            ASRModel=SimpleNamespace(from_pretrained=mock.Mock(return_value=model))
        )
        collections = types.ModuleType("nemo.collections")
        collections.asr = asr
        nemo = types.ModuleType("nemo")
        nemo.collections = collections
        fake_modules = {
            "nemo": nemo,
            "nemo.collections": collections,
            "nemo.collections.asr": asr,
        }

        with mock.patch.dict(sys.modules, fake_modules):
            result = transcribe_audio(Path("song.wav"), backend="parakeet")

        model.transcribe.assert_called_once_with(["song.wav"], timestamps=True)
        self.assertEqual([w.text for w in result.words], ["hello", "world"])


class FormatterRegressionTests(unittest.TestCase):
    LINES = [
        _line((10.0, 10.3, "aaaa"), (10.3, 10.8, "bbbb"), (10.9, 11.4, "cccc")),
        _line((18.0, 18.4, "dddd"), (18.5, 19.0, "eeee")),
    ]

    def test_chords_between_and_after_lines_are_not_dropped(self) -> None:
        chords = [
            Chord(8.0, 10.1, "Am"),
            Chord(10.1, 12.0, "F"),
            Chord(12.0, 14.0, "C"),
            Chord(14.0, 18.2, "G"),
            Chord(18.2, 20.0, "D"),
            Chord(20.0, 24.0, "Em"),
            Chord(24.0, 28.0, "Bm"),
        ]
        chart = format_aligned_output(self.LINES, chords)
        symbols = [token for row in chart.splitlines() for token in row.split()]
        # F and D are held into an instrumental block, which restates them.
        for name, times in {"F": 2, "C": 1, "G": 1, "D": 2, "Em": 1, "Bm": 1}.items():
            self.assertEqual(symbols.count(name), times, f"{name} in:\n{chart}")

    def test_held_chords_are_not_repeated_on_every_line(self) -> None:
        lines = [_line((i * 2.0, i * 2.0 + 1.5, f"word{i}")) for i in range(4)]
        chart = format_aligned_output(lines, [Chord(0.0, 8.0, "G")])
        self.assertEqual(chart, "G\nword0\nword1\nword2\nword3")

    def test_chords_sit_on_their_words_even_when_crowded(self) -> None:
        line = _line((0.0, 0.4, "a"), (0.5, 0.9, "b"), (1.0, 1.4, "c"))
        chords = [Chord(0.0, 0.5, "F#m7"), Chord(0.5, 1.0, "Bbm"), Chord(1.0, 2.0, "Db")]
        chord_row, lyric_row = format_aligned_output([line], chords).splitlines()
        for name, word in (("F#m7", "a"), ("Bbm", "b"), ("Db", "c")):
            self.assertEqual(chord_row.index(name), lyric_row.index(word))

    def test_columns_do_not_drift_after_a_hyphenated_pronoun(self) -> None:
        line = _line((0.0, 0.5, "chamar"), (0.5, 0.7, "-te"), (1.5, 2.0, "cedo"))
        chart = format_aligned_output([line], [Chord(0.0, 1.5, "G"), Chord(1.5, 3.0, "D")])
        chord_row, lyric_row = chart.splitlines()
        self.assertEqual(lyric_row, "chamar-te cedo")
        self.assertEqual(chord_row.index("D"), lyric_row.index("cedo"))

    def test_change_shortly_before_a_line_leads_into_it(self) -> None:
        lines = [_line((0.0, 1.0, "first")), _line((3.0, 3.5, "second"), (3.6, 4.0, "line"))]
        chords = [Chord(0.0, 1.3, "G"), Chord(1.3, 2.4, "D"), Chord(2.4, 6.0, "Em")]
        self.assertEqual(
            format_aligned_output(lines, chords), "G      D\nfirst\nEm\n   second line"
        )

    def test_change_near_a_word_onset_snaps_to_it(self) -> None:
        line = _line((10.0, 10.5, "hold"), (10.6, 11.2, "tonight"))
        self.assertEqual(locate_chord(line, 10.45), (1, 0))

    def test_chord_change_inside_word_gets_interpolated_position(self) -> None:
        line = _line((10.0, 12.0, "fighting"), (12.1, 12.4, "dawn"))
        word_index, offset = locate_chord(line, 11.0)
        self.assertEqual(word_index, 0)
        self.assertEqual(offset, len("fighting") // 2)

    def test_instrumentals_are_laid_out_in_bars_with_repeats(self) -> None:
        chords = _loop(["Am", "F", "C", "G"], 16, seconds=1.0)
        rows = format_instrumental(chords, 0.0, 16.0, np.arange(0.0, 18.0, 2.0))
        self.assertEqual(rows, ["| Am  F | C  G |  (x4)"])

    def test_songs_without_lyrics_still_get_a_chart(self) -> None:
        self.assertIn("Am", format_aligned_output([], _loop(["Am", "F"], 4), title="T"))


if __name__ == "__main__":
    unittest.main()
