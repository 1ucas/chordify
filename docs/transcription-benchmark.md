# Transcription Benchmark

Word error rate on the charted part of the three reference songs, from the full
mix, on an Apple M1 Pro:

| Model | Save Tonight | Senhor Te Quero (PT) | Welcome To My Life | Mean | Time per song |
|-------|---:|---:|---:|---:|---:|
| **Cohere Transcribe 2** (2B) | 8.0% | 5.1% | 1.6% | **4.9%** | ~7 s (GPU) |
| Whisper `large-v3` | 14.8% | 6.1% | 2.4% | 7.8% | 2-4 min (CPU) |
| Qwen3-ASR 1.7B | 19.8% | 7.1% | 3.2% | 10.0% | not timed in full |
| Cohere Transcribe 2 Nano (450M) | 14.2% | 13.3% | 3.2% | 10.2% | ~3 s (GPU) |

Cohere's times exclude about 7 s of loading the model. Whisper has no Apple GPU
support, so on a Mac it runs on the CPU. Part of each error rate is the human
chart itself, which paraphrases a word here and there. Qwen3-ASR was given only
the charted part of each song; Parakeet was not tested.

## Comparing backends on your own audio

```bash
./venv/bin/python scripts/benchmark_transcribers.py \
  .cache/audio/Nntd2fgMUYw.wav \
  --backend cohere \
  --backend whisper \
  --language en
```

The benchmark reports elapsed seconds, real-time factor, word count, character
count, detected language, and errors. If you have reference lyrics, add
`--reference-text lyrics.txt` to include word error rate. Backends that are not
installed in the current environment are listed with the reason and skipped.
