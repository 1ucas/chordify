# Usage

## Basic Usage

```bash
# Extract chords and lyrics from a YouTube video
chordify "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
```

## Options

```bash
# Specify the language instead of detecting it
chordify "https://www.youtube.com/watch?v=..." -l pt

# Save output to a file
chordify "https://www.youtube.com/watch?v=..." -o song_chords.txt

# Also save a generated copy under the repo outputs folder
chordify "https://www.youtube.com/watch?v=..." --repo-copy

# Choose a different folder for generated copies
chordify "https://www.youtube.com/watch?v=..." --output-dir /tmp/chordify-runs

# Transpose the displayed chart
chordify "https://www.youtube.com/watch?v=..." --display-key D --capo 1
chordify "https://www.youtube.com/watch?v=..." --transpose 1

# Show only chords with timestamps (no lyrics)
chordify "https://www.youtube.com/watch?v=..." --chords-only

# Force a lyrics backend (default: Cohere Transcribe if installed, else Whisper)
chordify "https://www.youtube.com/watch?v=..." --transcriber whisper
chordify "https://www.youtube.com/watch?v=..." --transcriber parakeet
chordify "https://www.youtube.com/watch?v=..." --transcriber qwen3 -l pt

# Override the transcription model
chordify "https://www.youtube.com/watch?v=..." \
  --transcriber parakeet \
  --transcription-model nvidia/parakeet-tdt-0.6b-v3

# Detect chords without the neural network
chordify "https://www.youtube.com/watch?v=..." --chord-model template

# Remove vocals before chord detection (slow, rarely needed)
chordify "https://www.youtube.com/watch?v=..." --isolate-instrumental
chordify "https://www.youtube.com/watch?v=..." --separator demucs  # 'separation' extra

# Keep the downloaded audio file in the current directory
chordify "https://www.youtube.com/watch?v=..." -k

# Bypass the audio cache and force a fresh download
chordify "https://www.youtube.com/watch?v=..." --no-cache

# Verbose output (show progress details)
chordify "https://www.youtube.com/watch?v=..." -v
```

## Lyrics

By default the lyrics come from Cohere Transcribe 2 when the `cohere` extra is
installed (Python 3.11+), and from Whisper `large-v3` otherwise. Run with `-v` to
see which one is used and why.

Cohere Transcribe 2 knows 14 languages: `ar`, `de`, `el`, `en`, `es`, `fr`, `it`,
`ja`, `ko`, `nl`, `pl`, `pt`, `vi` and `zh`. It cannot tell you that a song is in
another one, so **for any other language pass `-l`** (for example `-l sv`), which
switches to Whisper.
