from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel

from tests.fakes import make_transcript
from v_learn.config import Settings
from v_learn.documents import split_into_windows
from v_learn.qa import VideoQA, format_excerpts


def make_video_qa(*answers: str) -> tuple[VideoQA, FakeListChatModel]:
    llm = FakeListChatModel(responses=list(answers))
    video_qa = VideoQA.from_transcript(
        make_transcript(),
        "All About RAG",
        Settings(),
        embeddings=DeterministicFakeEmbedding(size=16),
        llm=llm,
    )
    return video_qa, llm


def test_ask_returns_model_answer() -> None:
    video_qa, _ = make_video_qa("They discussed RAG [01:30].")

    assert video_qa.ask("What did they discuss?") == "They discussed RAG [01:30]."


def test_stream_answer_yields_full_answer() -> None:
    video_qa, _ = make_video_qa("Streaming works.")

    assert "".join(video_qa.stream_answer("Does streaming work?")) == "Streaming works."


def test_follow_up_is_rewritten_and_sees_history() -> None:
    # The model is called for: the first answer, then (because there is now
    # history) the rewritten follow-up, then the second answer.
    video_qa, _ = make_video_qa("First answer.", "What is line 42?", "Second answer.")

    video_qa.ask("What is line 4?")
    assert video_qa.ask("And line 42?") == "Second answer."


def test_format_excerpts_shows_time_ranges() -> None:
    documents = split_into_windows(make_transcript(lines=20), window_seconds=60)

    text = format_excerpts(documents[:1])

    assert text.startswith("(00:00 to 01:00)\n[00:00] line 0")
