"""CLI entry point for Chordify."""

import re
import shutil
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn

from . import __version__
from .chords import Chord, KeyContext, parse_key, semitones_between_keys
from .detector import CHORD_MODELS, DEFAULT_CHORD_MODEL, analyze_chords, format_chords_only
from .downloader import download_audio, extract_video_id, is_valid_youtube_url
from .formatter import format_aligned_output
from .notation import transpose_chord_name
from .separation import DEFAULT_SEPARATOR, SEPARATORS
from .transcriber import (
    DEFAULT_COHERE_MODEL,
    DEFAULT_PARAKEET_MODEL,
    DEFAULT_QWEN3_MODEL,
    DEFAULT_TRANSCRIBER,
    DEFAULT_WHISPER_MODEL,
    SUPPORTED_TRANSCRIBERS,
    group_words_into_lines,
    transcribe_audio,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = REPO_ROOT / "outputs"

app = typer.Typer(
    name="chordify",
    help="Extract chords and lyrics from YouTube videos.",
    add_completion=False,
)
console = Console()


TITLE_BOILERPLATE_PATTERNS = [
    re.compile(
        r"\s*[\[(]\s*(?:official\s+)?(?:music\s+)?"
        r"(?:lyric[s]?|lyric\s+video|video|audio|hd|4k)\s*[\])]\s*",
        re.IGNORECASE,
    ),
    re.compile(r"\s+\|\s+.*$"),
]


def clean_video_title(title: str) -> str:
    """Strip common YouTube boilerplate from chart titles."""
    cleaned = title.strip()
    for pattern in TITLE_BOILERPLATE_PATTERNS:
        cleaned = pattern.sub(" ", cleaned).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned or title.strip() or "Unknown"


def build_output_filename(title: str, url: str, chords_only: bool) -> str:
    """Build a stable filename for the repo-local output copy."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("._-").lower()
    video_id = extract_video_id(url)
    parts = [part for part in (slug, video_id) if part]
    suffix = "_chords" if chords_only else ""
    return f"{'_'.join(parts) or 'chordify_output'}{suffix}.txt"


def save_repo_output(
    output: str,
    title: str,
    url: str,
    chords_only: bool,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Path:
    """Save a formatted output copy in the requested output folder."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / build_output_filename(title, url, chords_only)
    output_path.write_text(output, encoding="utf-8")
    return output_path


def display_transposition(
    key: KeyContext | None, display_key: str | None, transpose: int
) -> tuple[int, bool]:
    """Return ``(semitones, prefer_flats)`` for the requested display options."""
    semitones = transpose
    if display_key and key is not None:
        semitones += semitones_between_keys(key, parse_key(display_key))
    if display_key and not transpose:
        # Follow the accidental the user typed (Gb or F#), else the key's own.
        accidental = display_key.strip()[1:2]
        if accidental in ("#", "b"):
            return semitones, accidental == "b"
        return semitones, parse_key(display_key).prefer_flats
    if key is None:
        return semitones, False
    return semitones, KeyContext((key.tonic + semitones) % 12, key.mode).prefer_flats


def transform_chords_for_display(
    chords: list[Chord],
    transpose: int = 0,
    prefer_flats: bool = False,
) -> list[Chord]:
    """Return a chord sequence transposed/respelled for display."""
    return [
        Chord(
            start_time=chord.start_time,
            end_time=chord.end_time,
            name=transpose_chord_name(chord.name, transpose, prefer_flats),
        )
        for chord in chords
    ]


def normalize_choice(value: str, choices: tuple[str, ...], label: str) -> str:
    """Validate an option against its choices, exiting with a clear message."""
    choice = value.strip().lower()
    if choice not in choices:
        console.print(
            f"[red]Error:[/red] Unknown {label} `{choice}` (choose one of: {', '.join(choices)})"
        )
        raise typer.Exit(1)
    return choice


def version_callback(value: bool) -> None:
    """Print version and exit."""
    if value:
        console.print(f"chordify version {__version__}")
        raise typer.Exit()


@app.command()
def main(
    url: Annotated[
        str,
        typer.Argument(help="YouTube video URL"),
    ],
    output_file: Annotated[
        Optional[Path],
        typer.Option(
            "--output-file",
            "-o",
            help="Save output to a file",
        ),
    ] = None,
    language: Annotated[
        Optional[str],
        typer.Option(
            "--language",
            "-l",
            help="Language hint for transcription (e.g., 'en', 'pt')",
        ),
    ] = None,
    chords_only: Annotated[
        bool,
        typer.Option(
            "--chords-only",
            help="Show only chords with timestamps (no lyrics)",
        ),
    ] = False,
    keep_audio: Annotated[
        bool,
        typer.Option(
            "--keep-audio",
            "-k",
            help="Keep the downloaded audio file",
        ),
    ] = False,
    no_cache: Annotated[
        bool,
        typer.Option(
            "--no-cache",
            help="Skip the local audio cache (force re-download)",
        ),
    ] = False,
    isolate_instrumental: Annotated[
        bool,
        typer.Option(
            "--isolate-instrumental",
            help=(
                "Remove vocals before chord detection (see --separator). "
                "Requires the 'separation' extra and is much slower; rarely "
                "needed with the default chord model"
            ),
        ),
    ] = False,
    separator: Annotated[
        Optional[str],
        typer.Option(
            "--separator",
            help=(
                "Stem separator for instrumental isolation: roformer (default; "
                "Mel-Band RoFormer, cleanest vocal removal, drums left to HPSS) "
                "or demucs (htdemucs_ft; drops vocals+drums). Implies "
                "--isolate-instrumental"
            ),
        ),
    ] = None,
    chord_model: Annotated[
        str,
        typer.Option(
            "--chord-model",
            help=(
                "Chord recognizer: btc (default; neural network) or template "
                "(chroma matching, no model download)"
            ),
        ),
    ] = DEFAULT_CHORD_MODEL,
    transcriber: Annotated[
        str,
        typer.Option(
            "--transcriber",
            help=(
                "Lyrics transcription backend: auto (default; Cohere Transcribe "
                "when installed, otherwise Whisper), cohere, whisper, parakeet, "
                "or qwen3"
            ),
        ),
    ] = DEFAULT_TRANSCRIBER,
    transcription_model: Annotated[
        Optional[str],
        typer.Option(
            "--transcription-model",
            help=(
                "Override the backend model "
                f"(defaults: {DEFAULT_COHERE_MODEL}, {DEFAULT_WHISPER_MODEL}, "
                f"{DEFAULT_PARAKEET_MODEL}, or {DEFAULT_QWEN3_MODEL})"
            ),
        ),
    ] = None,
    display_key: Annotated[
        Optional[str],
        typer.Option(
            "--display-key",
            help="Transpose the displayed chart to this key (for example: D, Bb, Am)",
        ),
    ] = None,
    transpose: Annotated[
        int,
        typer.Option(
            "--transpose",
            help="Transpose displayed chords by this many semitones",
        ),
    ] = 0,
    capo: Annotated[
        Optional[int],
        typer.Option(
            "--capo",
            help="Annotate the output with a capo number",
        ),
    ] = None,
    repo_copy: Annotated[
        bool,
        typer.Option(
            "--repo-copy/--no-repo-copy",
            help="Also save a generated copy under the repo output directory",
        ),
    ] = False,
    repo_output_dir: Annotated[
        Optional[Path],
        typer.Option(
            "--output-dir",
            help="Directory for the optional generated repo copy",
        ),
    ] = None,
    verbose: Annotated[
        bool,
        typer.Option(
            "--verbose",
            "-v",
            help="Show detailed progress",
        ),
    ] = False,
    version: Annotated[
        Optional[bool],
        typer.Option(
            "--version",
            callback=version_callback,
            is_eager=True,
            help="Show version and exit",
        ),
    ] = None,
) -> None:
    """
    Extract chords and lyrics from a YouTube video.

    Example:
        chordify "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    """
    # Validate URL
    if not is_valid_youtube_url(url):
        console.print("[red]Error:[/red] Invalid YouTube URL")
        raise typer.Exit(1)

    # Check every option before the slow work starts
    transcriber = normalize_choice(transcriber, SUPPORTED_TRANSCRIBERS, "transcriber")
    chord_model = normalize_choice(chord_model, CHORD_MODELS, "chord model")
    if separator is not None:
        separator = normalize_choice(separator, SEPARATORS, "separator")
        isolate_instrumental = True
    if display_key:
        try:
            parse_key(display_key)
        except ValueError as e:
            console.print(f"[red]Error:[/red] {e}")
            raise typer.Exit(1)

    temp_dir = None

    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
            disable=verbose,  # Disable progress bar in verbose mode
        ) as progress:
            # Step 1: Download audio
            task = progress.add_task("Downloading audio...", total=None)

            output_dir = Path.cwd() if keep_audio else None

            download_result = download_audio(
                url=url,
                output_dir=output_dir,
                verbose=verbose,
                use_cache=not no_cache,
            )

            # Track temp dir for cleanup (only set if downloader created one for us)
            if (
                not keep_audio
                and not download_result.from_cache
                and download_result.audio_path.parent.name.startswith("chordify_")
            ):
                temp_dir = download_result.audio_path.parent
            progress.update(task, completed=True)

            if verbose:
                source = "Cache" if download_result.from_cache else "Downloaded"
                console.print(f"[green]{source}:[/green] {download_result.title}")
                console.print(f"[dim]Audio file: {download_result.audio_path}[/dim]")

            display_title = clean_video_title(download_result.title)

            # Step 2: Detect chords
            progress.update(task, description="Detecting chords...")
            analysis = analyze_chords(
                audio_path=download_result.audio_path,
                verbose=verbose,
                isolate_instrumental=isolate_instrumental,
                separator=separator or DEFAULT_SEPARATOR,
                model=chord_model,
            )
            chords = analysis.chords
            progress.update(task, completed=True)

            if transpose or display_key:
                semitones, prefer_flats = display_transposition(
                    analysis.key, display_key, transpose
                )
                chords = transform_chords_for_display(
                    chords=chords,
                    transpose=semitones,
                    prefer_flats=prefer_flats,
                )

            if verbose:
                console.print(f"[green]Detected {len(chords)} chord changes[/green]")

            # Step 3: Transcribe lyrics (unless chords-only mode)
            if chords_only:
                output = format_chords_only(chords)
            else:
                progress.update(task, description="Transcribing lyrics...")
                transcription = transcribe_audio(
                    audio_path=download_result.audio_path,
                    language=language,
                    model_name=transcription_model,
                    verbose=verbose,
                    backend=transcriber,
                )
                progress.update(task, completed=True)

                if verbose:
                    console.print(
                        f"[green]Transcribed {len(transcription.words)} words[/green]"
                    )
                    console.print(f"[dim]Detected language: {transcription.language}[/dim]")

                # Step 4: Group words into lines
                lines = group_words_into_lines(transcription.words)

                # Step 5: Format output
                chart_title = display_title
                if capo is not None:
                    chart_title = f"{chart_title} (capo {capo})"
                output = format_aligned_output(
                    lines=lines,
                    chords=chords,
                    title=chart_title,
                    downbeats=analysis.grid.downbeats,
                )

        # Output results
        repo_output_file: Path | None = None
        if repo_copy or repo_output_dir is not None:
            repo_output_file = save_repo_output(
                output=output,
                title=display_title,
                url=url,
                chords_only=chords_only,
                output_dir=repo_output_dir or DEFAULT_OUTPUT_DIR,
            )

        if output_file:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text(output, encoding="utf-8")
            console.print(f"[green]Saved to:[/green] {output_file}")
        else:
            console.print()
            # Print verbatim: wrapping or markup would shift chords off their words
            console.print(output, markup=False, highlight=False, soft_wrap=True)

        if repo_output_file and (
            not output_file or output_file.resolve() != repo_output_file.resolve()
        ):
            console.print(f"[green]Saved repo copy to:[/green] {repo_output_file}")

        if keep_audio:
            console.print(f"\n[dim]Audio saved to: {download_result.audio_path}[/dim]")

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        if verbose:
            console.print_exception()
        raise typer.Exit(1)

    finally:
        # Clean up temp directory
        if temp_dir and temp_dir.exists() and not keep_audio:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    app()
