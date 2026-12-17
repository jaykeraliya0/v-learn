import pytest

from v_learn import youtube
from v_learn.errors import InvalidVideoUrlError
from v_learn.youtube import (
    Segment,
    Transcript,
    extract_video_id,
    fetch_title,
    format_timestamp,
    parse_timestamp,
    video_url,
)

VIDEO_ID = "o-wv_szZ0V0"


@pytest.mark.parametrize(
    "url",
    [
        VIDEO_ID,
        f"https://www.youtube.com/watch?v={VIDEO_ID}",
        f"https://www.youtube.com/watch?v={VIDEO_ID}&pp=ygUMdGVjaCBwb2RjYXN0",
        f"https://m.youtube.com/watch?feature=share&v={VIDEO_ID}",
        f"youtube.com/watch?v={VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}",
        f"https://youtu.be/{VIDEO_ID}?t=42",
        f"https://www.youtube.com/shorts/{VIDEO_ID}",
        f"https://www.youtube.com/embed/{VIDEO_ID}",
        f"https://www.youtube.com/live/{VIDEO_ID}?si=abc",
        f"  {VIDEO_ID}  ",
    ],
)
def test_extract_video_id_accepts_common_url_formats(url: str) -> None:
    assert extract_video_id(url) == VIDEO_ID


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not a url",
        "https://example.com/watch?v=o-wv_szZ0V0",
        "https://www.youtube.com/watch",
        "https://www.youtube.com/watch?v=tooshort",
        "https://www.youtube.com/channel/UC123",
    ],
)
def test_extract_video_id_rejects_invalid_input(url: str) -> None:
    with pytest.raises(InvalidVideoUrlError):
        extract_video_id(url)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0, "00:00"), (65.9, "01:05"), (3599, "59:59"), (3725, "1:02:05")],
)
def test_format_timestamp(seconds: float, expected: str) -> None:
    assert format_timestamp(seconds) == expected


@pytest.mark.parametrize(
    ("timestamp", "expected"),
    [("00:00", 0), ("3:30", 210), ("[03:30]", 210), ("1:02:05", 3725), ("soon", None)],
)
def test_parse_timestamp(timestamp: str, expected: int | None) -> None:
    assert parse_timestamp(timestamp) == expected


def test_video_url() -> None:
    assert video_url(VIDEO_ID) == f"https://youtu.be/{VIDEO_ID}"
    assert video_url(VIDEO_ID, 90.7) == f"https://youtu.be/{VIDEO_ID}?t=90"


def test_transcript_text_and_duration() -> None:
    transcript = Transcript(
        video_id=VIDEO_ID,
        language_code="en",
        segments=(Segment(0.0, "hello there"), Segment(4.5, "general")),
    )

    assert transcript.text == "hello there general"
    assert transcript.word_count == 3
    assert transcript.duration == 4.5


def test_fetch_title_returns_none_when_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise OSError("no network")

    monkeypatch.setattr(youtube, "urlopen", fail)

    assert fetch_title(VIDEO_ID) is None
