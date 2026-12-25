# How It Works

1. **Download** (`chordify/downloader.py`): yt-dlp extracts the audio of the one
   video the link points to, even when it is shared from a playlist or mix, and
   FFmpeg converts it to WAV. Files are cached at `.cache/audio/{video_id}.wav`,
   so later runs on the same video skip this step.
2. **Detect chords** (`chordify/detector.py`):
   - The signal is brought to a typical loudness first. Both networks were
     trained on mastered music and lose accuracy on quiet recordings.
   - **Beats** (`beats.py`): Beat This! finds beats and bar lines in the full mix.
     Passages without a clear beat are filled in at the local tempo.
   - **Chord probabilities** (`btc.py`): the BTC network labels every 93 ms with
     one of 170 chords. Its input is corrected for recordings that are not tuned
     to A440.
   - **Decoding**: a Viterbi pass picks the best sequence of major and minor
     triads on a half-beat grid. Changing chord costs least on a bar line, more on
     a beat and most between beats, which removes flicker and keeps real pushes.
   - **Names**: sevenths, sus and other qualities appear only when they hold at
     least 60% of their triad's probability. Inversions (`D/F#`) come from the
     bass register (C1-C3) and need the third or fifth to clearly beat the root.
   - **Key**: estimated from how long each chord is held; used for sharp/flat
     spelling and `--display-key`.
   - *(optional)* `--isolate-instrumental` removes vocals before the chord network
     (`separation.py`). Beats still come from the full mix.
   - *(fallback)* `--chord-model template` matches CQT/CENS chroma against triad
     templates (`chroma_detector.py`). It is also used if the networks cannot be
     loaded, and librosa then tracks the beats.
3. **Transcribe** (`chordify/transcriber.py`): Cohere Transcribe 2 when it is
   installed and supports the language, otherwise Whisper `large-v3`. Both return
   word-level timestamps. Lines that Whisper invents over instrumental passages
   are dropped when the model barely believes them or loops them. Parakeet and
   Qwen3-ASR are available with `--transcriber`.
4. **Break into lines**: each unbroken passage is split at its most natural
   points as a whole (pauses, punctuation, capitals, Whisper's segments), rather
   than wherever a length limit happens to be reached. PT pronouns such as
   `tocar-te` are re-joined.
5. **Align** (`chordify/formatter.py`): each chord change goes over the word it
   lands on. Changes close to a word's onset snap to it; changes inside a held
   word are placed proportionally; changes between two lines follow the last
   word. Passages of six seconds or more without lyrics become `[Intro]`,
   `[Instrumental]` and `[Outro]` blocks in bars. Lyrics are spaced out where
   chord names need the room. `--display-key`, `--transpose` and `--capo` change
   how the chart is written, not what is detected.

Model weights are pinned, hash-checked and stored as safetensors; see
`chordify/weights.py`.
