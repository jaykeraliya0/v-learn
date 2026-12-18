from tests.fakes import make_transcript
from v_learn.documents import split_into_windows


def test_windows_cover_the_transcript_in_order() -> None:
    # 100 lines, one every 4 seconds: 0s to 396s.
    documents = split_into_windows(make_transcript(), window_seconds=180)

    assert [(d.metadata["start"], d.metadata["end"]) for d in documents] == [
        (0.0, 180.0),
        (180.0, 360.0),
        (360.0, 396.0),
    ]
    assert all(d.metadata["video_id"] == "o-wv_szZ0V0" for d in documents)
    assert documents[1].page_content.startswith("[03:00] line 45")


def test_markers_appear_every_marker_seconds() -> None:
    documents = split_into_windows(
        make_transcript(lines=20), window_seconds=180, marker_seconds=30
    )

    # Lines at 0s, 4s, ... 76s: markers at 0s, 32s and 64s.
    text = documents[0].page_content
    assert text.count("[") == 3
    assert "[00:32] line 8" in text
    assert "[01:04] line 16" in text


def test_short_transcript_is_one_window() -> None:
    documents = split_into_windows(make_transcript(lines=3), window_seconds=60)

    assert len(documents) == 1
    assert documents[0].page_content == "[00:00] line 0 line 1 line 2"
