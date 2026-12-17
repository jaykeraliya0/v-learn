"""Parse YouTube URLs, download transcripts with timestamps, and format times."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import urlopen

from youtube_transcript_api import (
    NoTranscriptFound,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
    YouTubeTranscriptApiException,
)

from v_learn.errors import InvalidVideoUrlError, TranscriptUnavailableError

_VIDEO_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{11}")
_LONG_HOSTS = frozenset(
    {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
)
_SHORT_HOSTS = frozenset({"youtu.be", "www.youtu.be"})
_ID_PATH_PREFIXES = ("/shorts/", "/embed/", "/live/", "/v/")
_OEMBED_URL = "https://www.youtube.com/oembed"
_TIMESTAMP_PATTERN = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})")


@dataclass(frozen=True, slots=True)
class Segment:
    """One caption line: what is said, starting `start` seconds into the video."""

    start: float
    text: str


@dataclass(frozen=True, slots=True)
class Transcript:
    """One video's transcript, with the time each caption line starts."""

    video_id: str
    language_code: str
    segments: tuple[Segment, ...]

    @property
    def text(self) -> str:
        return " ".join(segment.text for segment in self.segments)

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def duration(self) -> float:
        """Seconds from the start of the video to the start of the last line."""
        return self.segments[-1].start if self.segments else 0.0


def format_timestamp(seconds: float) -> str:
    """Format seconds as `mm:ss`, or `h:mm:ss` from one hour on."""
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def parse_timestamp(timestamp: str) -> int | None:
    """Return the seconds in a `mm:ss` or `h:mm:ss` timestamp, or None."""
    match = _TIMESTAMP_PATTERN.fullmatch(timestamp.strip().strip("[]"))
    if match is None:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours or 0) * 3600 + int(minutes) * 60 + int(seconds)


def video_url(video_id: str, seconds: float | None = None) -> str:
    """Link to a video, optionally starting at `seconds`."""
    url = f"https://youtu.be/{video_id}"
    return url if seconds is None else f"{url}?t={int(seconds)}"


def extract_video_id(url_or_id: str) -> str:
    """Return the 11-character video ID from a YouTube URL or a bare ID.

    Supports watch, youtu.be, shorts, embed, live and /v/ links.

    Raises:
        InvalidVideoUrlError: if no video ID can be found.
    """
    candidate = url_or_id.strip()
    if _VIDEO_ID_PATTERN.fullmatch(candidate):
        return candidate

    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()

    video_id: str | None = None
    if host in _SHORT_HOSTS:
        video_id = parsed.path.lstrip("/").split("/")[0]
    elif host in _LONG_HOSTS:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            for prefix in _ID_PATH_PREFIXES:
                if parsed.path.startswith(prefix):
                    video_id = parsed.path.removeprefix(prefix).split("/")[0]
                    break

    if video_id is None or not _VIDEO_ID_PATTERN.fullmatch(video_id):
        raise InvalidVideoUrlError(url_or_id)
    return video_id


def fetch_transcript(video_id: str, languages: Sequence[str] = ("en",)) -> Transcript:
    """Download a video's transcript in the first available preferred language.

    Raises:
        TranscriptUnavailableError: if YouTube has no usable transcript.
    """
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=list(languages))
    except TranscriptsDisabled as exc:
        raise TranscriptUnavailableError(
            f"Transcripts are disabled for video {video_id}."
        ) from exc
    except NoTranscriptFound as exc:
        raise TranscriptUnavailableError(
            f"Video {video_id} has no transcript in: {', '.join(languages)}. "
            f"Try another language with --language."
        ) from exc
    except VideoUnavailable as exc:
        raise TranscriptUnavailableError(f"Video {video_id} is unavailable.") from exc
    except RequestBlocked as exc:
        raise TranscriptUnavailableError(
            "YouTube blocked the transcript request (common on cloud servers). "
            "Try again from another network."
        ) from exc
    except YouTubeTranscriptApiException as exc:
        raise TranscriptUnavailableError(
            f"Could not fetch the transcript for video {video_id}."
        ) from exc

    segments = tuple(
        Segment(start=snippet.start, text=" ".join(snippet.text.split()))
        for snippet in fetched
        if snippet.text.strip()
    )
    if not segments:
        raise TranscriptUnavailableError(f"The transcript of {video_id} is empty.")
    return Transcript(
        video_id=video_id, language_code=fetched.language_code, segments=segments
    )


def fetch_title(video_id: str) -> str | None:
    """Return the video's title, or None if it can't be fetched.

    Uses YouTube's public oEmbed endpoint, which needs no API key. The title is
    only cosmetic, so any failure is ignored.
    """
    query = urlencode({"url": f"https://www.youtube.com/watch?v={video_id}"})
    try:
        with urlopen(f"{_OEMBED_URL}?{query}&format=json", timeout=10) as response:
            title = json.load(response).get("title")
    except (OSError, ValueError):  # network errors, HTTP errors and bad JSON
        return None
    if not isinstance(title, str) or not title.strip():
        return None
    return title.strip()
