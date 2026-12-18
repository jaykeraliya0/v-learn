from pathlib import Path

from tests.fakes import (
    BROKEN_QUESTION,
    FakeStructuredChatModel,
    make_pack,
    make_transcript,
    pack_responses,
)
from v_learn.pack import (
    NOTES_STEP,
    SECTIONS_STEP,
    build_pack,
    format_notes,
    load_pack,
    save_pack,
    transcript_parts,
)


def test_build_pack_assembles_every_section() -> None:
    llm = FakeStructuredChatModel(responses=pack_responses())

    pack = build_pack(make_transcript(), "All About RAG", llm, model_name="fake")

    assert pack.title == "All About RAG"
    assert pack.video_id == "o-wv_szZ0V0"
    assert pack.duration == 396.0
    assert pack.chapters[0].title == "Intro"
    assert pack.takeaways[0].point == "Use RAG."
    assert pack.terms[0].term == "RAG"
    assert pack.flashcards[0].answer == "Yes."
    # The malformed multiple-choice question is dropped.
    assert [q.question for q in pack.quiz] == ["What is RAG?", "Why chunk by time?"]


def test_build_pack_takes_notes_per_part_then_writes_five_sections() -> None:
    llm = FakeStructuredChatModel(responses=pack_responses())

    build_pack(make_transcript(), "All About RAG", llm, model_name="fake")

    # 3 parts (map step) + chapters, overview, glossary, flashcards, quiz (reduce).
    assert len(llm.prompts) == 3 + 5
    first_part = llm.prompts[0].to_string()
    assert "Part 1 of 3 (00:00 to 03:00)" in first_part
    assert "[00:00] line 0" in first_part
    # The reduce step sees the notes, not the raw transcript.
    sections = llm.prompts[-1].to_string()
    assert "[00:30] RAG grounds answers." in sections
    assert "line 0" not in sections


def test_build_pack_reports_progress_steps() -> None:
    llm = FakeStructuredChatModel(responses=pack_responses())
    steps: list[str] = []

    build_pack(make_transcript(), "Title", llm, model_name="fake", on_step=steps.append)

    assert steps == [NOTES_STEP, SECTIONS_STEP]


def test_transcript_parts() -> None:
    parts = transcript_parts(make_transcript(), "Title")

    assert [(p["part"], p["parts"], p["start"], p["end"]) for p in parts] == [
        (1, 3, "00:00", "03:00"),
        (2, 3, "03:00", "06:00"),
        (3, 3, "06:00", "06:36"),
    ]


def test_format_notes() -> None:
    parts = transcript_parts(make_transcript(lines=10), "Title")
    notes = [pack_responses()["PartNotes"]]

    assert format_notes(parts, notes) == (
        "## 00:00 to 00:36\nThey explain RAG.\n"
        "- [00:30] RAG grounds answers.\nTerms: RAG"
    )


def test_quiz_question_validity() -> None:
    pack = make_pack()

    assert all(q.is_valid for q in pack.quiz)
    assert not BROKEN_QUESTION.is_valid


def test_save_and_load_pack(tmp_path: Path) -> None:
    pack = make_pack()

    save_pack(pack, tmp_path)

    assert load_pack(tmp_path, pack.video_id) == pack
    assert load_pack(tmp_path, "missing0000") is None


def test_load_pack_ignores_unreadable_file(tmp_path: Path) -> None:
    (tmp_path / "packs").mkdir()
    (tmp_path / "packs" / "o-wv_szZ0V0.json").write_text("{not json")

    assert load_pack(tmp_path, "o-wv_szZ0V0") is None
