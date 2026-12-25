# CLI Reference

| Option | Short | Description |
|--------|-------|-------------|
| `--output-file` | `-o` | Save output to a file |
| `--repo-copy` / `--no-repo-copy` | | Also write a generated copy under the repo output directory |
| `--output-dir` | | Directory for the optional generated repo copy |
| `--language` | `-l` | Language of the lyrics as an ISO code, e.g. `en`, `pt` (detected if omitted) |
| `--chords-only` | | Skip lyrics, show timestamped chords only |
| `--keep-audio` | `-k` | Copy the audio file into the current directory |
| `--chord-model` | | Chord recognizer: `btc` (default) or `template` (chroma matching, no chord model download) |
| `--isolate-instrumental` | | Remove vocals before chord detection; slow and rarely needed |
| `--separator` | | Separator for isolation: `roformer` (default) or `demucs` (`separation` extra); implies `--isolate-instrumental` |
| `--no-cache` | | Bypass the local audio cache (force re-download) |
| `--transcriber` | | Lyrics backend: `auto` (default: `cohere` if installed, else `whisper`), `cohere`, `whisper`, `parakeet`, or `qwen3` |
| `--transcription-model` | | Override the backend's model; with `auto`, the name of a Whisper model |
| `--display-key` | | Transpose the displayed chart to a target key, e.g. `D`, `Bb`, `F#m`, `A minor` |
| `--transpose` | | Transpose displayed chords by semitones |
| `--capo` | | Add a capo annotation to the chart title |
| `--verbose` | `-v` | Show detailed progress |
| `--help` | | Show help message |
