"""Lyrics transcription backends for lyrics alignment."""

import importlib.metadata
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_COHERE_MODEL = "CohereLabs/cohere-transcribe-2.0"
# Pinned so an upstream change cannot silently alter transcripts or timings.
COHERE_REVISION = "e7a14c47621a0b2f905fe22e42f601ac0e218201"
COHERE_MIN_TRANSFORMERS = (5, 27)
COHERE_LANGUAGES = frozenset(
    ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
)
DEFAULT_WHISPER_MODEL = "large-v3"
DEFAULT_PARAKEET_MODEL = "nvidia/parakeet-tdt-0.6b-v3"
DEFAULT_QWEN3_MODEL = "Qwen/Qwen3-ASR-1.7B"
QWEN3_ALIGNER_MODEL = "Qwen/Qwen3-ForcedAligner-0.6B"
DEFAULT_TRANSCRIBER = "auto"
SUPPORTED_TRANSCRIBERS = ("auto", "cohere", "whisper", "parakeet", "qwen3")
NON_LYRIC_WORDS = {"music", "[music]", "(music)"}
# Text Whisper tends to invent over instrumental passages (it learned from
# video captions, whose credits often sit on top of music).
CAPTION_CREDITS = re.compile(
    r"amara\.org|subtitles? by|captions? by|legendas? (?:pela|por)|subt[ií]tulos (?:por|realizados)"
    r"|(?:thanks|thank you) for watching|obrigad[oa] por assistir|gracias por ver",
    re.IGNORECASE,
)
# Qwen3-ASR takes/returns language names, not ISO codes. The forced aligner
# (which produces the word timings) covers the first eleven; the ASR model
# alone recognizes the rest.
QWEN3_LANGUAGES = {
    "en": "English",
    "pt": "Portuguese",
    "es": "Spanish",
    "fr": "French",
    "de": "German",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "ru": "Russian",
    "zh": "Chinese",
    "yue": "Cantonese",
    "ar": "Arabic",
    "cs": "Czech",
    "da": "Danish",
    "el": "Greek",
    "fa": "Persian",
    "fi": "Finnish",
    "fil": "Filipino",
    "hi": "Hindi",
    "hu": "Hungarian",
    "id": "Indonesian",
    "mk": "Macedonian",
    "ms": "Malay",
    "nl": "Dutch",
    "pl": "Polish",
    "ro": "Romanian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
}


@dataclass
class Word:
    """A transcribed word with timing information."""

    start_time: float
    end_time: float
    text: str
    segment_id: int | None = None


@dataclass
class TranscriptionResult:
    """Result of audio transcription."""

    words: list[Word]
    full_text: str
    language: str


def is_lyric_word(text: str) -> bool:
    """Filter caption-style non-lyric markers from ASR output."""
    normalized = text.strip().lower()
    return bool(normalized) and normalized not in NON_LYRIC_WORDS


def attaches_to_previous(text: str) -> bool:
    """Whether a token is glued to the word before it (``-te``, ``,``)."""
    return bool(re.match(r"-\w|[,.;:?!]+$", text))


def cleanup_lyric_text(text: str) -> str:
    """Clean ASR spacing artifacts that are common in lyric output."""
    text = re.sub(r"\s+-(?=\w)", "-", text)
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    return text


def _is_hallucination(segment: dict[str, Any]) -> bool:
    """Spot text Whisper invented where nobody is singing.

    Invented lines are either barely trusted by the model itself or looped
    endlessly. Neither sign is enough alone at a mild level: a repeated chorus
    also compresses well, and a mumbled line also scores low. ``no_speech_prob``
    is deliberately not used, as it is routinely high for real singing.
    """
    if CAPTION_CREDITS.search(segment.get("text", "")):
        return True
    scores = [word["probability"] for word in segment.get("words", []) if "probability" in word]
    confidence = sum(scores) / len(scores) if scores else 1.0
    repetition = segment.get("compression_ratio", 1.0)
    return confidence < 0.4 or repetition > 8.0 or (repetition > 2.4 and confidence < 0.6)


def cohere_unavailable_reason(language: str | None = None) -> str | None:
    """Return why Cohere Transcribe can't be used here, or None if it can."""
    if language and language.strip().lower() not in COHERE_LANGUAGES:
        return f"it does not support the language `{language}`"
    if sys.version_info < (3, 11):
        return "it needs Python 3.11 or newer"
    try:
        installed = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        return "the `cohere` extra is not installed"
    if tuple(int(part) for part in installed.split(".")[:2]) < COHERE_MIN_TRANSFORMERS:
        wanted = ".".join(map(str, COHERE_MIN_TRANSFORMERS))
        return f"it needs transformers >= {wanted} (found {installed})"
    return None


def _transcribe_with_cohere(
    audio_path: Path,
    language: str | None = None,
    model_name: str = DEFAULT_COHERE_MODEL,
    verbose: bool = False,
) -> TranscriptionResult:
    """Transcribe audio using Cohere Transcribe 2 and its own word timings."""
    reason = cohere_unavailable_reason(language)
    if reason:
        raise RuntimeError(
            f"Cohere Transcribe is unavailable: {reason}. "
            "Install it on Python 3.11+ with `pip install -e '.[cohere]'`."
        )

    import librosa
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    if verbose:
        print(f"Loading Cohere Transcribe model: {model_name} on {device}")

    # Load from the local snapshot, not by name: resolved by name while offline,
    # transformers cannot find the alignment tokenizer's subfolder and silently
    # substitutes the main one, which scrambles every word timing.
    folder = model_name
    if not Path(model_name).is_dir():
        folder = snapshot_download(
            model_name,
            revision=COHERE_REVISION if model_name == DEFAULT_COHERE_MODEL else None,
            allow_patterns=["*.json", "*.safetensors", "*.jinja"],
            ignore_patterns=["tests/*"],
        )
    processor = AutoProcessor.from_pretrained(folder)
    if len(processor.alignment_tokenizer) == len(processor.tokenizer):
        raise RuntimeError(
            f"The word-timing tokenizer of `{model_name}` did not load, so lyrics "
            "could not be aligned with chords."
        )
    model = AutoModelForSpeechSeq2Seq.from_pretrained(folder, dtype=dtype).to(device).eval()

    if verbose:
        print(f"Transcribing: {audio_path.name}")
    code = language.strip().lower() if language else None
    audio, _ = librosa.load(str(audio_path), sr=16000)
    inputs = processor.apply_transcription_request(audio, language=code).to(device, dtype=dtype)
    chunk_index = inputs["audio_chunk_index"]
    with torch.inference_mode():
        outputs = model.generate(**inputs, return_alignment_logits=True)
    timed = processor.align_word_timestamps(
        processor.decode(outputs.sequences, skip_special_tokens=True),
        outputs.alignment_logits,
        inputs["attention_mask"],
        language=code,
        audio_chunk_index=chunk_index,
    )[0]["chunks"]

    words = [
        Word(float(item["timestamp"][0]), float(item["timestamp"][1]), item["text"].strip())
        for item in timed
        if is_lyric_word(item["text"])
    ]
    text = processor.decode(
        outputs.sequences, skip_special_tokens=True, audio_chunk_index=chunk_index
    )[0]
    return TranscriptionResult(words=words, full_text=text.strip(), language=code or "auto")


def _transcribe_with_whisper(
    audio_path: Path,
    language: str | None = None,
    model_name: str = DEFAULT_WHISPER_MODEL,
    verbose: bool = False,
) -> TranscriptionResult:
    """Transcribe audio using OpenAI Whisper."""
    # Imported lazily so chord detection works without the whisper/torch stack.
    import whisper

    if verbose:
        print(f"Loading Whisper model: {model_name}")

    model = whisper.load_model(model_name)

    if verbose:
        print(f"Transcribing: {audio_path.name}")

    # Transcribe with word-level timestamps
    result = model.transcribe(
        str(audio_path),
        language=language,
        temperature=0.0,
        condition_on_previous_text=False,
        no_speech_threshold=0.2,
        hallucination_silence_threshold=2.0,
        word_timestamps=True,
        verbose=verbose,
    )

    words = [
        Word(
            start_time=word_info["start"],
            end_time=word_info["end"],
            text=word_info["word"].strip(),
            segment_id=segment_id,
        )
        for segment_id, segment in enumerate(result.get("segments", []))
        if not _is_hallucination(segment)
        for word_info in segment.get("words", [])
        if is_lyric_word(word_info["word"])
    ]

    detected_language = result.get("language", language or "en")

    return TranscriptionResult(
        words=words,
        full_text=result.get("text", "").strip(),
        language=detected_language,
    )


def _get_parakeet_text(output: Any) -> str:
    """Extract transcript text from a NeMo transcription object."""
    text = getattr(output, "text", None)
    if text is not None:
        return str(text).strip()
    if isinstance(output, dict):
        for key in ("text", "pred_text"):
            if key in output and output[key] is not None:
                return str(output[key]).strip()
    return str(output).strip()


def _get_parakeet_timestamps(output: Any) -> dict[str, Any]:
    """Extract timestamp metadata from common NeMo transcription shapes."""
    timestamps = getattr(output, "timestamp", None)
    if timestamps is None:
        timestamps = getattr(output, "timestamps", None)
    if timestamps is None and isinstance(output, dict):
        timestamps = output.get("timestamp") or output.get("timestamps")
    return timestamps if isinstance(timestamps, dict) else {}


def _timestamp_value(timestamp: Any, *keys: str) -> float | None:
    """Read a numeric timestamp value from dict-like or object-like metadata."""
    for key in keys:
        value = timestamp.get(key) if isinstance(timestamp, dict) else getattr(timestamp, key, None)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return None


def _timestamp_text(timestamp: Any) -> str:
    """Read word text from dict-like or object-like timestamp metadata."""
    for key in ("word", "text", "token", "segment"):
        value = timestamp.get(key) if isinstance(timestamp, dict) else getattr(timestamp, key, None)
        if value:
            return str(value).strip()
    return ""


def _extract_parakeet_words(output: Any) -> list[Word]:
    """Convert NeMo word timestamp metadata to Chordify Word instances."""
    timestamps = _get_parakeet_timestamps(output)
    raw_words = timestamps.get("word") or timestamps.get("words") or []

    words: list[Word] = []
    for raw_word in raw_words:
        text = _timestamp_text(raw_word)
        if not is_lyric_word(text):
            continue

        start_time = _timestamp_value(raw_word, "start", "start_time")
        end_time = _timestamp_value(raw_word, "end", "end_time")
        if start_time is None or end_time is None:
            continue

        words.append(
            Word(
                start_time=start_time,
                end_time=end_time,
                text=text,
            )
        )

    return words


def _transcribe_with_parakeet(
    audio_path: Path,
    language: str | None = None,
    model_name: str = DEFAULT_PARAKEET_MODEL,
    verbose: bool = False,
) -> TranscriptionResult:
    """Transcribe audio using NVIDIA NeMo Parakeet."""
    try:
        import nemo.collections.asr as nemo_asr
    except ImportError as exc:
        raise RuntimeError(
            "NVIDIA Parakeet transcription requires NeMo. "
            "Install it with `pip install -e '.[parakeet]'`."
        ) from exc

    if language and verbose:
        print(
            "Parakeet handles language detection internally; "
            f"received language hint: {language}"
        )

    if verbose:
        print(f"Loading Parakeet model: {model_name}")

    model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_name)

    if verbose:
        print(f"Transcribing: {audio_path.name}")

    outputs = model.transcribe([str(audio_path)], timestamps=True)
    if not outputs:
        return TranscriptionResult(words=[], full_text="", language=language or "auto")

    output = outputs[0]
    words = _extract_parakeet_words(output)
    if not words:
        raise RuntimeError(
            f"Parakeet model `{model_name}` did not return word-level timestamps. "
            "Chordify needs word timings to align lyrics with chords; use a "
            "timestamp-capable model such as nvidia/parakeet-tdt-0.6b-v3."
        )

    detected_language = (
        getattr(output, "lang", None)
        or getattr(output, "language", None)
        or (output.get("lang") if isinstance(output, dict) else None)
        or (output.get("language") if isinstance(output, dict) else None)
        or language
        or "auto"
    )

    return TranscriptionResult(
        words=words,
        full_text=_get_parakeet_text(output),
        language=str(detected_language),
    )


def _qwen3_clean(token: str) -> str:
    """Mirror the forced aligner's token cleanup (keeps letters, digits, apostrophes)."""
    return "".join(ch for ch in token if ch.isalnum() or ch == "'")


def _align_qwen3_words(text: str, items: list[Any], lookahead: int = 3) -> list[Word]:
    """Map Qwen3 aligner items back onto the transcript's punctuated words.

    The aligner strips punctuation (``tocar-te,`` -> ``tocarte``), but the line
    grouper relies on it for phrase breaks and enclitic hyphens. Walk the
    whitespace-split transcript alongside the aligned items and reuse the
    original spelling when the cleaned forms match; resync over a short
    lookahead because chunked transcripts can glue words at chunk boundaries.
    """
    display = [w for w in text.split() if _qwen3_clean(w)]
    words: list[Word] = []
    j = 0
    for item in items:
        aligned = str(item.text).strip()
        word_text = aligned
        for k in range(j, min(j + lookahead + 1, len(display))):
            if _qwen3_clean(display[k]) == aligned:
                word_text = display[k]
                j = k + 1
                break
        if not is_lyric_word(word_text):
            continue
        words.append(
            Word(
                start_time=float(item.start_time),
                end_time=float(item.end_time),
                text=word_text,
            )
        )
    return words


def _qwen3_language_code(language: str) -> str:
    """Convert Qwen3's detected language name(s) to an ISO-style code."""
    first = language.split(",")[0].strip()
    for code, name in QWEN3_LANGUAGES.items():
        if name == first:
            return code
    return first.lower() or "auto"


def _transcribe_with_qwen3(
    audio_path: Path,
    language: str | None = None,
    model_name: str = DEFAULT_QWEN3_MODEL,
    verbose: bool = False,
) -> TranscriptionResult:
    """Transcribe audio using Qwen3-ASR with Qwen3-ForcedAligner word timings."""
    try:
        import torch
        from qwen_asr import Qwen3ASRModel
    except ImportError as exc:
        raise RuntimeError(
            "Qwen3-ASR transcription requires the qwen-asr package. "
            "Install it with `pip install -e '.[qwen3]'`."
        ) from exc

    if torch.cuda.is_available():
        device, dtype = "cuda:0", torch.bfloat16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32

    if verbose:
        print(f"Loading Qwen3-ASR model: {model_name} + {QWEN3_ALIGNER_MODEL} on {device}")

    model = Qwen3ASRModel.from_pretrained(
        model_name,
        dtype=dtype,
        device_map=device,
        max_inference_batch_size=8,
        # Timestamped audio is chunked to <=3 min; leave room for dense lyrics.
        max_new_tokens=2048,
        forced_aligner=QWEN3_ALIGNER_MODEL,
        forced_aligner_kwargs=dict(dtype=dtype, device_map=device),
    )

    if verbose:
        print(f"Transcribing: {audio_path.name}")

    qwen_language = None
    if language:
        qwen_language = QWEN3_LANGUAGES.get(language.strip().lower(), language)

    results = model.transcribe(
        audio=str(audio_path),
        language=qwen_language,
        return_time_stamps=True,
    )
    if not results or not results[0].text.strip():
        return TranscriptionResult(words=[], full_text="", language=language or "auto")

    result = results[0]
    items = list(result.time_stamps.items) if result.time_stamps is not None else []
    if not items:
        raise RuntimeError(
            f"Qwen3-ASR model `{model_name}` returned no word-level timestamps. "
            f"Chordify needs word timings from {QWEN3_ALIGNER_MODEL} to align "
            "lyrics with chords."
        )

    return TranscriptionResult(
        words=_align_qwen3_words(result.text, items),
        full_text=result.text.strip(),
        language=_qwen3_language_code(result.language) if result.language else language or "auto",
    )


def transcribe_audio(
    audio_path: Path,
    language: str | None = None,
    model_name: str | None = None,
    verbose: bool = False,
    backend: str = DEFAULT_TRANSCRIBER,
) -> TranscriptionResult:
    """
    Transcribe audio with word-level timestamps.

    Args:
        audio_path: Path to the audio file
        language: Language code (e.g., "en", "pt"). If None, auto-detect.
        model_name: Backend-specific model name. Defaults to Cohere Transcribe 2,
            Whisper large-v3, Parakeet TDT 0.6B v3, or Qwen3-ASR 1.7B.
        verbose: Whether to show progress information
        backend: "cohere", "whisper", "parakeet", "qwen3", or "auto", which uses
            Cohere Transcribe when it is installed and supports the language, and
            Whisper otherwise.

    Returns:
        TranscriptionResult with word-level timestamps
    """
    normalized_backend = backend.strip().lower()
    if normalized_backend not in SUPPORTED_TRANSCRIBERS:
        supported = ", ".join(SUPPORTED_TRANSCRIBERS)
        raise ValueError(f"Unsupported transcriber `{backend}`. Choose one of: {supported}")
    if language:
        # The backends take plain language codes: pt-BR -> pt
        language = re.sub(r"^([A-Za-z]{2,3})[-_]\w+$", r"\1", language.strip())

    if normalized_backend == "auto":
        reason = cohere_unavailable_reason(language)
        if model_name:
            reason = "a Whisper model was requested"
        if reason is None:
            try:
                return _transcribe_with_cohere(audio_path, language, verbose=verbose)
            except (OSError, RuntimeError) as exc:  # e.g. offline, out of memory
                print(f"Cohere Transcribe failed ({exc}); using Whisper instead.")
        elif verbose:
            print(f"Using Whisper instead of Cohere Transcribe: {reason}")
        normalized_backend = "whisper"

    if normalized_backend == "cohere":
        return _transcribe_with_cohere(
            audio_path=audio_path,
            language=language,
            model_name=model_name or DEFAULT_COHERE_MODEL,
            verbose=verbose,
        )

    if normalized_backend == "whisper":
        return _transcribe_with_whisper(
            audio_path=audio_path,
            language=language,
            model_name=model_name or DEFAULT_WHISPER_MODEL,
            verbose=verbose,
        )

    if normalized_backend == "qwen3":
        return _transcribe_with_qwen3(
            audio_path=audio_path,
            language=language,
            model_name=model_name or DEFAULT_QWEN3_MODEL,
            verbose=verbose,
        )

    return _transcribe_with_parakeet(
        audio_path=audio_path,
        language=language,
        model_name=model_name or DEFAULT_PARAKEET_MODEL,
        verbose=verbose,
    )


@dataclass
class LyricLine:
    """A line of lyrics with its words and timing."""

    words: list[Word]
    start_time: float
    end_time: float

    @property
    def text(self) -> str:
        """Get the full text of the line."""
        return cleanup_lyric_text(" ".join(w.text for w in self.words))


# Line breaking: every possible break earns a reward and every line pays a cost
# for its length; the best-scoring layout of the whole passage wins.
TARGET_LINE_CHARS = 30
MAX_LINE_CHARS = 58
MAX_LINE_WORDS = 14
LINE_COST = 2.2  # every extra line has to be earned
SHORT_LINE_COST = 2.0  # added for one- and two-word lines
CROWDED_LINE_COST = 4.0  # added, quadratically, towards MAX_LINE_CHARS
MAX_HELD_BACK_SECONDS = 5.0  # see _completes_line
SENTENCE_END = (".", "?", "!", ";", ":")
# Above this share, capitals are grammar (German nouns), not phrase starts.
MAX_CAPITALIZED_SHARE = 0.35


def _starts_with_capital(word: Word) -> bool:
    return word.text[:1].isupper() and word.text.split("'")[0] != "I"


def _break_reward(previous: Word, current: Word, capitals_mark_phrases: bool) -> float:
    """How natural it is to start a new line between two words."""
    gap = max(current.start_time - previous.end_time, 0.0)
    reward = 2.0 * min(gap, 1.0) + (2.0 if gap > 1.0 else 0.0)
    ending = previous.text.rstrip("\"')\u201d")[-1:]
    if ending in SENTENCE_END:
        reward += 2.0
    elif ending == ",":
        reward += 1.0
    if (
        previous.segment_id is not None
        and current.segment_id is not None
        and previous.segment_id != current.segment_id
    ):
        reward += 1.5
    # Speech models capitalize the start of a phrase even without punctuation.
    if capitals_mark_phrases and _starts_with_capital(current):
        reward += 2.0
    return reward


def _line_cost(chars: int, words: int) -> float:
    """Penalty for a line's length; fragments and crowded lines read badly."""
    if chars > MAX_LINE_CHARS or words > MAX_LINE_WORDS:
        return 1000.0 + chars
    crowding = max(0.0, (chars - TARGET_LINE_CHARS) / (MAX_LINE_CHARS - TARGET_LINE_CHARS))
    fragment = SHORT_LINE_COST if words <= 2 else 0.0
    return LINE_COST + fragment + CROWDED_LINE_COST * crowding**2


def group_words_into_lines(words: list[Word], max_pause: float = 2.0) -> list[LyricLine]:
    """
    Group words into lyric lines at the most natural phrase boundaries.

    Looks at the whole passage instead of breaking when a limit is hit, so a long
    phrase splits at its best pause, comma or segment boundary rather than before
    whichever word happened to overflow.

    Args:
        words: List of transcribed words
        max_pause: A silence at least this long (seconds) always starts a new line

    Returns:
        List of LyricLine objects
    """
    capitalized = sum(_starts_with_capital(word) for word in words)
    capitals_mark_phrases = capitalized <= MAX_CAPITALIZED_SHARE * len(words)
    lines: list[LyricLine] = []
    start = 0
    for i in range(1, len(words) + 1):
        if i < len(words) and words[i].start_time - words[i - 1].end_time < max_pause:
            continue
        for chunk in _break_passage(words[start:i], capitals_mark_phrases):
            if lines and _completes_line(lines[-1], chunk):
                chunk = [*lines.pop().words, *chunk]
            lines.append(LyricLine(chunk, chunk[0].start_time, chunk[-1].end_time))
        start = i
    return lines


def _completes_line(line: LyricLine, words: list[Word]) -> bool:
    """Whether a stray word or two is the held-back end of the previous line.

    Singers often stretch a phrase and drop its last word seconds later.
    """
    return (
        len(words) <= 2
        and not _starts_with_capital(words[0])
        and line.text[-1:].isalnum()
        and words[0].start_time - line.end_time <= MAX_HELD_BACK_SECONDS
        and len(line.text) + 1 + sum(len(word.text) + 1 for word in words) <= MAX_LINE_CHARS
    )


def _break_passage(words: list[Word], capitals_mark_phrases: bool) -> list[list[Word]]:
    """Split one unbroken passage into lines with minimal total badness."""
    count = len(words)
    best = [0.0] + [float("inf")] * count
    previous = [0] * (count + 1)
    for end in range(1, count + 1):
        chars = 0
        for start in range(end - 1, -1, -1):
            chars += len(words[start].text) + 1
            cost = best[start] + _line_cost(chars - 1, end - start)
            if start > 0:
                if attaches_to_previous(words[start].text):
                    cost += 100.0
                cost -= _break_reward(words[start - 1], words[start], capitals_mark_phrases)
            if cost < best[end]:
                best[end], previous[end] = cost, start
            if chars > 2 * MAX_LINE_CHARS:
                break
    lines = []
    end = count
    while end > 0:
        lines.append(words[previous[end] : end])
        end = previous[end]
    return lines[::-1]
