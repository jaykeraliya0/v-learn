"""Split a transcript into time windows, as LangChain `Document`s.

Chunking by time instead of by characters means every chunk maps to a moment in
the video, so notes and answers can link back to it. Inside each chunk, `[mm:ss]`
markers every `marker_seconds` let the model cite more precise timestamps.
"""

from langchain_core.documents import Document

from v_learn.youtube import Segment, Transcript, format_timestamp

NOTES_WINDOW_SECONDS = 180  # big windows: fewer, cheaper calls when taking notes
QA_WINDOW_SECONDS = 60  # small windows: more precise retrieval for questions
MARKER_SECONDS = 30


def split_into_windows(
    transcript: Transcript,
    window_seconds: int,
    marker_seconds: int = MARKER_SECONDS,
) -> list[Document]:
    """Group caption lines into windows about `window_seconds` long.

    Each document's metadata holds `video_id`, `start` and `end` in seconds.
    """
    windows: list[list[Segment]] = []
    for segment in transcript.segments:
        if not windows or segment.start >= windows[-1][0].start + window_seconds:
            windows.append([])
        windows[-1].append(segment)

    documents = []
    for index, window in enumerate(windows):
        is_last = index == len(windows) - 1
        end = window[-1].start if is_last else windows[index + 1][0].start
        documents.append(
            Document(
                page_content=_with_markers(window, marker_seconds),
                metadata={
                    "video_id": transcript.video_id,
                    "start": window[0].start,
                    "end": end,
                },
            )
        )
    return documents


def _with_markers(segments: list[Segment], marker_seconds: int) -> str:
    """Join caption lines, putting a `[mm:ss]` marker every `marker_seconds`."""
    parts: list[str] = []
    last_marker: float | None = None
    for segment in segments:
        if last_marker is None or segment.start >= last_marker + marker_seconds:
            parts.append(f"[{format_timestamp(segment.start)}]")
            last_marker = segment.start
        parts.append(segment.text)
    return " ".join(parts)
