# Technology Stack

| Component | Library / Model | Version | License |
|-----------|-----------------|---------|---------|
| CLI Framework | [Typer](https://typer.tiangolo.com/) | `>=0.9` | MIT |
| Console UI | [Rich](https://github.com/Textualize/rich) | `>=13.0` | MIT |
| YouTube Download | [yt-dlp](https://github.com/yt-dlp/yt-dlp) (`default` extra, incl. `yt-dlp-ejs`) + [Deno](https://deno.com/) JS runtime | `>=2026.10.21` | Unlicense / MIT |
| Audio I/O + CQT | [librosa](https://librosa.org/) | `>=0.10` (tested with 0.11.0) | ISC |
| Numerics | [NumPy](https://numpy.org/), [SciPy](https://scipy.org/), [PyTorch](https://pytorch.org/) | `>=1.23` / `>=1.9` / `>=2.6` | BSD |
| Chord Recognition | [BTC](https://github.com/jayg996/BTC-ISMIR19) (3M parameters), retrained weights from [ChordMini](https://github.com/ptnghia-j/ChordMini) (2026); architecture vendored in `btc.py` | pinned commit | MIT / MIT |
| Beat + Bar Tracking | [Beat This!](https://github.com/CPJKU/beat_this) `small0` (2M parameters); architecture vendored in `beats.py` | pinned file hash | MIT |
| Chord Recognition (fallback) | Custom: CQT+CENS chroma, HPSS, bass-aware Viterbi with key and song-palette priors (`chroma_detector.py`) | - | MIT |
| Speech Recognition (default with the `cohere` extra) | [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2B parameters, 14 languages) | `transformers >=5.27`, Python 3.11+, pinned revision | Apache 2.0 |
| Speech Recognition (default otherwise) | [OpenAI Whisper](https://github.com/openai/whisper), model `large-v3` | `>=20250625` | MIT |
| Speech Recognition (alt) | [NVIDIA NeMo Parakeet](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3), model `parakeet-tdt-0.6b-v3` | `nemo_toolkit[asr] >=2.4` | Apache 2.0 / CC BY 4.0 model weights |
| Speech Recognition (alt) | [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR): `Qwen3-ASR-1.7B` + `Qwen3-ForcedAligner-0.6B` for word timings | `qwen-asr >=0.0.6` | Apache 2.0 |
| Vocal Removal (optional, default separator) | Mel-Band RoFormer: architecture vendored from [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) v0.3.10, weights by [Kimberley Jensen](https://huggingface.co/KimberleyJSN/melbandroformer) | pinned revision | MIT / MIT |
| Stem Separation (optional, `--separator demucs`) | [Demucs](https://github.com/adefossez/demucs), model `htdemucs_ft` | `>=4.1.0` | MIT |
| Weight Storage | [safetensors](https://github.com/huggingface/safetensors) | `>=0.4` | Apache 2.0 |
| Audio post-processing | [FFmpeg](https://ffmpeg.org/) (via yt-dlp) | system package | LGPL/GPL |

All components are **open-source and free**. Processing happens entirely on your local machine.
