# Chordify

![Chordify banner](chordify.png)

A CLI tool that extracts audio from YouTube videos, transcribes lyrics, and generates chord progressions aligned with the lyrics.

## Why

Mainstream chord-sheet sites cover hit songs well but tend to miss niche material — kids' songs, regional music, older deep cuts, indie releases. The project started from trying to play songs a toddler wanted to sing along with that simply weren't on any cifra site; the only source was YouTube. Chordify closes that gap by deriving the chart directly from the audio.

## Features

- **YouTube Audio Extraction** - Download audio from any YouTube video (with a local cache so each video is fetched only once)
- **Neural Chord Detection** - A small pretrained network (BTC) reads the harmony and Beat This! finds the beats and bar lines, so chord changes land on the beat. Runs on CPU in seconds, straight from the full mix. Shows sevenths, sus chords and inversions when the audio clearly supports them
- **Lyrics Transcription** - Cohere Transcribe 2, OpenAI Whisper, NVIDIA Parakeet or Qwen3-ASR, all with word-level timestamps
- **Aligned Charts** - Chords sit over the word where they change, lines break at phrases, and passages without singing are laid out in bars. Optional `--display-key` / `--transpose` transposition and `--capo` annotation
- **Optional Vocal Isolation** - Opt-in stem separation before chord detection (Mel-Band RoFormer or Demucs). Rarely needed with the default chord model
- **Offline Processing** - All processing happens locally, no API keys required

## Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌──────────────────────┐
│  YouTube URL    │───▶│  Audio Extractor │───▶│  Chord Detector      │
│  (user input)   │    │  yt-dlp + cache  │    │  Beat This! beats +  │
└─────────────────┘    └────────┬─────────┘    │  BTC chord network   │
                                │              └──────────┬───────────┘
                                ▼                         │
                       ┌──────────────────┐               │
                       │ Lyrics Extractor │               │
                       │ Cohere / Whisper │               │
                       │ / Parakeet /     │               │
                       │ Qwen3-ASR        │               │
                       └────────┬─────────┘               │
                                ▼                         ▼
                       ┌─────────────────────────────────────────┐
                       │  Lyrics + chords, aligned word by word  │
                       └─────────────────────────────────────────┘
```

Audio downloads are cached at `<repo>/.cache/audio/{video_id}.wav` so the same
video is downloaded only once. Pass `--no-cache` to bypass the cache.
Formatted results are printed to stdout or written to `--output-file`; pass
`--repo-copy` to also write a generated copy under `<repo>/outputs/`.

## Accuracy

Measured on three commercial recordings (341 chords, 9 minutes) against
human-made charts, before and after the current chord, lyrics and layout
pipeline:

| | Before | Now |
|---|---:|---:|
| Time with the right chord | 78.6% | **95.1%** |
| Right chord over the right word (F1) | 0.63 | **0.94** |
| Lyrics word error rate | 7.8% | **4.9%** |

"Now" uses the default setup with the `cohere` extra installed; with Whisper the
last two rows are 0.92 and 7.8%. Three songs is a small sample, so read these as
a direction rather than a guarantee. [Accuracy](docs/accuracy.md) has the
per-song numbers, the method, and what was tried and rejected.

```bash
python scripts/real_song_eval.py   # chord accuracy on the reference songs
python scripts/chord_eval.py       # synthesized songs, no audio needed
```

If a song comes out wrong, add a progression like it to `scripts/chord_eval.py`,
run it with `--dump` to see detected vs true chords, and iterate.

## Optional: vocal & drum isolation

`--isolate-instrumental` removes the vocals before chords are read, using
[Mel-Band RoFormer](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model)
by default or Demucs `htdemucs_ft` with `--separator demucs`. It needs the
`separation` extra for Demucs, downloads the separator's weights once (913 MB or
320 MB), and takes minutes per song.

**It is no longer worth it for most songs.** The default chord model copes with
vocals on its own: on the reference songs isolation left two unchanged and made
the third slightly worse. It is kept for recordings where a very loud voice
still confuses the result. Beats are always tracked on the full mix, because
trackers rely on the drums.

## Model weights

The chord, beat and RoFormer models are published only as PyTorch pickles, a
format that can run code when loaded, so Chordify never loads those files
directly:

- Each checkpoint is pinned to one exact file and rejected unless its SHA-256
  matches.
- It is opened once with `torch.load(weights_only=True)` (PyTorch >= 2.6, as
  older versions had a bypass, CVE-2025-32434), converted to `safetensors`, and
  deleted. Later runs load only the safetensors file in `.cache/models/`.
- The network code is vendored and inference-only, and the weights are loaded
  strictly, so a mismatch is an error rather than a silent accuracy loss.

If the chord or beat model cannot be downloaded, Chordify says so and falls back
to librosa-based detection, which is less accurate but needs no weights.

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/chordify.git
cd chordify

# Create a virtual environment (Python 3.11 or 3.12 recommended)
python3.12 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install the package
pip install -e .
```

For the most accurate and fastest lyrics, install Cohere Transcribe 2. It needs
**Python 3.11 or 3.12** and is then used automatically:

```bash
pip install -e '.[cohere]'
```

Without it, lyrics are transcribed with Whisper `large-v3`, which also covers
languages Cohere does not (see [Usage](docs/usage.md#lyrics)).

Other optional extras:

```bash
pip install -e '.[parakeet]'     # --transcriber parakeet
pip install -e '.[qwen3]'        # --transcriber qwen3
pip install -e '.[separation]'   # --separator demucs
```

`qwen3` needs an older `transformers` than `cohere`, so those two cannot share a
virtual environment.

### System Dependencies

On macOS, you may need to install FFmpeg:
```bash
brew install ffmpeg
```

On Ubuntu/Debian:
```bash
sudo apt install ffmpeg
```

yt-dlp needs a JavaScript runtime for full YouTube support; install
[Deno](https://deno.com/) (`brew install deno`, or
`curl -fsSL https://deno.land/install.sh | sh`). Without it, yt-dlp falls back
to a reduced mode with limited formats.

## Documentation

| Doc | Description |
|-----|-------------|
| [Usage](docs/usage.md) | Common commands and option examples |
| [CLI Reference](docs/cli-reference.md) | Full flag reference table |
| [Output Formats](docs/output-formats.md) | Lyrics+chords and chords-only output |
| [Accuracy](docs/accuracy.md) | Measurements, method, and rejected ideas |
| [Transcription Benchmark](docs/transcription-benchmark.md) | Comparing the lyrics backends |
| [How It Works](docs/how-it-works.md) | Pipeline internals |
| [Technology Stack](docs/technology-stack.md) | Libraries, models, and licenses |

## Notes

- First-run downloads: chord and beat models (~45 MB, 20 MB once converted),
  plus the lyrics model: Cohere Transcribe 2 (~4.3 GB) or Whisper `large-v3`
  (~3 GB).
- Cohere Transcribe 2 supports Arabic, Chinese, Dutch, English, French, German,
  Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish and Vietnamese.
  For any other language pass `-l` with its code and Whisper is used instead.
- Use Python 3.11 or 3.12. Python 3.10 still installs and runs, but yt-dlp has
  dropped it, so YouTube downloads there will stop working at some point, and
  Cohere Transcribe is not available.
- If downloads fail with `HTTP Error 403`, update yt-dlp:
  `pip install -U 'yt-dlp[default]'`.
- Parakeet needs a model that returns word-level timestamps; the default is
  `nvidia/parakeet-tdt-0.6b-v3`.
- Qwen3-ASR downloads `Qwen/Qwen3-ASR-1.7B` plus `Qwen/Qwen3-ForcedAligner-0.6B`
  (~6.5 GB together) and a GPU is strongly recommended. On the reference songs it
  was less accurate than both Cohere Transcribe 2 and Whisper.
- CUDA and Apple Silicon GPUs are used automatically by Cohere Transcribe,
  Qwen3-ASR and the vocal separators. Whisper uses CUDA, or the CPU on a Mac.
- The `outputs/` directory is git-ignored; pass `--repo-copy` if you want
  generated charts persisted there.

## Contributing

Contributions of any size are very welcome — bug reports, feature ideas, doc
fixes, typos, or full pull requests. If you hit a song where the detector
struggles, an issue with the YouTube link is especially helpful since it
gives a concrete failure case to work from.