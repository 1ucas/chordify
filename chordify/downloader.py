"""YouTube audio extraction using yt-dlp."""

import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import yt_dlp


@dataclass
class DownloadResult:
    """Result of a YouTube audio download."""

    audio_path: Path
    title: str
    duration: float
    from_cache: bool = False


YOUTUBE_HOSTS = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com"}
VIDEO_PATH_PREFIXES = {"shorts", "live", "embed", "v"}


def extract_video_id(url: str) -> str | None:
    """Extract the 11-character video ID from any common YouTube URL shape."""
    parts = urlsplit(url.strip() if "://" in url else f"https://{url.strip()}")
    host = (parts.hostname or "").removeprefix("www.")
    segments = [segment for segment in parts.path.split("/") if segment]

    candidate = ""
    if host == "youtu.be" and segments:
        candidate = segments[0]
    elif host in YOUTUBE_HOSTS and segments:
        if segments[0] == "watch":
            candidate = parse_qs(parts.query).get("v", [""])[0]
        elif segments[0] in VIDEO_PATH_PREFIXES and len(segments) > 1:
            candidate = segments[1]
    return candidate if re.fullmatch(r"[\w-]{11}", candidate) else None


def is_valid_youtube_url(url: str) -> bool:
    """Check if the given URL points at a YouTube video."""
    return extract_video_id(url) is not None


_REPO_ROOT = Path(__file__).resolve().parent.parent


def get_cache_dir() -> Path:
    """Return the in-repo audio cache directory, creating it if needed."""
    cache_dir = _REPO_ROOT / ".cache" / "audio"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def download_audio(
    url: str,
    output_dir: Path | None = None,
    verbose: bool = False,
    use_cache: bool = True,
) -> DownloadResult:
    """
    Download audio from a YouTube video, with an optional local cache keyed by video ID.

    When the cache is enabled (default) and contains an entry for this video,
    the cached file is returned immediately and no network request is made.

    Args:
        url: YouTube video URL
        output_dir: Directory to save a copy of the audio file. If None, uses a
            temp directory (or the cache dir when caching is enabled).
        verbose: Whether to show download progress
        use_cache: If True, read from / write to ``<repo>/.cache/audio``

    Returns:
        DownloadResult with path to the audio file and metadata.

    Raises:
        ValueError: If the URL is not a valid YouTube URL
        RuntimeError: If the download fails
    """
    video_id = extract_video_id(url)
    if video_id is None:
        raise ValueError(f"Invalid YouTube URL: {url}")

    cache_dir = get_cache_dir() if use_cache else None
    cached_audio = cache_dir / f"{video_id}.wav" if cache_dir else None
    cached_meta = cache_dir / f"{video_id}.json" if cache_dir else None

    if cached_audio and cached_audio.exists() and cached_meta and cached_meta.exists():
        try:
            meta = json.loads(cached_meta.read_text())
        except (OSError, json.JSONDecodeError):
            meta = {}
        if verbose:
            print(f"Cache hit: {cached_audio}")
        audio_path = cached_audio
        if output_dir is not None and output_dir.resolve() != cached_audio.parent.resolve():
            output_dir.mkdir(parents=True, exist_ok=True)
            audio_path = output_dir / cached_audio.name
            shutil.copy2(cached_audio, audio_path)
        return DownloadResult(
            audio_path=audio_path,
            title=meta.get("title", "Unknown"),
            duration=float(meta.get("duration", 0.0)),
            from_cache=True,
        )

    download_dir = output_dir or Path(tempfile.mkdtemp(prefix="chordify_"))
    ydl_opts = {
        "format": "bestaudio/best",
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        "outtmpl": str(download_dir / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": not verbose,
        "no_warnings": not verbose,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            # Ask for the video itself: a link shared from a playlist or an
            # auto-generated mix would otherwise download the whole list.
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
        # The exact file, not "the first .wav here": output_dir can hold others.
        audio_path = download_dir / f"{video_id}.wav"
        if not audio_path.exists():
            raise RuntimeError("Failed to find downloaded audio file")
    except BaseException as exc:
        if output_dir is None:
            shutil.rmtree(download_dir, ignore_errors=True)
        if isinstance(exc, yt_dlp.utils.DownloadError):
            raise RuntimeError(
                f"{exc}\nYouTube changes often and breaks older yt-dlp versions. If this "
                "keeps happening, run: pip install -U 'yt-dlp[default]' (current releases "
                "need Python 3.11 or newer)"
            ) from exc
        raise
    title = info.get("title") or "Unknown"
    duration = float(info.get("duration") or 0.0)

    if cached_audio and cached_meta:
        partial = cached_audio.with_suffix(f".{os.getpid()}.part")
        try:
            if audio_path.resolve() != cached_audio.resolve():
                shutil.copy2(audio_path, partial)
                os.replace(partial, cached_audio)
            cached_meta.write_text(json.dumps({"title": title, "duration": duration}))
            if output_dir is None:
                # The cache now holds the only copy anyone needs.
                shutil.rmtree(download_dir, ignore_errors=True)
                audio_path = cached_audio
        except OSError as exc:
            partial.unlink(missing_ok=True)
            if verbose:
                print(f"Warning: failed to populate cache: {exc}")

    return DownloadResult(
        audio_path=audio_path,
        title=title,
        duration=duration,
        from_cache=False,
    )
