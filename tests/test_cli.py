from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.fakes import (
    VIDEO_ID,
    FakeStructuredChatModel,
    make_pack,
    make_transcript,
    pack_responses,
)
from v_learn import __version__, cli
from v_learn.config import Settings
from v_learn.errors import TranscriptUnavailableError
from v_learn.pack import load_pack, save_pack
from v_learn.quiz import Grade
from v_learn.youtube import Segment, Transcript

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run each test in an empty folder, with no API key and a private cache."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("V_LEARN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(cli, "fetch_title", lambda video_id: "All About RAG")


@pytest.fixture
def fake_openai(monkeypatch: pytest.MonkeyPatch) -> FakeStructuredChatModel:
    """Pretend an API key is set and replace the model with a fake one."""
    llm = FakeStructuredChatModel(responses=pack_responses())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(cli, "make_chat_model", lambda settings: llm)
    monkeypatch.setattr(
        cli, "fetch_transcript", lambda video_id, languages: make_transcript()
    )
    return llm


def fake_fetch_transcript(video_id: str, languages: tuple[str, ...]) -> Transcript:
    return Transcript(
        video_id=video_id,
        language_code="en",
        segments=(Segment(0.0, "hello"), Segment(65.0, "world")),
    )


def test_version() -> None:
    result = runner.invoke(cli.app, ["--version"])

    assert result.exit_code == 0
    assert __version__ in result.output


def test_help_lists_commands() -> None:
    result = runner.invoke(cli.app, ["--help"])

    assert result.exit_code == 0
    for command in ("notes", "quiz", "ask", "chat", "transcript"):
        assert command in result.output


def test_transcript_prints_text(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "fetch_transcript", fake_fetch_transcript)

    result = runner.invoke(cli.app, ["transcript", VIDEO_ID])

    assert result.exit_code == 0
    assert "hello world" in result.output


def test_transcript_with_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "fetch_transcript", fake_fetch_transcript)

    result = runner.invoke(cli.app, ["transcript", VIDEO_ID, "--timestamps"])

    assert "[00:00] hello\n[01:05] world" in result.output


def test_transcript_writes_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(cli, "fetch_transcript", fake_fetch_transcript)
    output = tmp_path / "out.txt"

    result = runner.invoke(cli.app, ["transcript", VIDEO_ID, "-o", str(output)])

    assert result.exit_code == 0
    assert output.read_text(encoding="utf-8") == "hello world\n"


def test_invalid_url_exits_with_error() -> None:
    result = runner.invoke(cli.app, ["transcript", "https://example.com"])

    assert result.exit_code == 1
    assert "Could not find a YouTube video ID" in result.output


def test_unavailable_transcript_exits_with_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_unavailable(video_id: str, languages: tuple[str, ...]) -> Transcript:
        raise TranscriptUnavailableError("Transcripts are disabled.")

    monkeypatch.setattr(cli, "fetch_transcript", raise_unavailable)

    result = runner.invoke(cli.app, ["transcript", VIDEO_ID])

    assert result.exit_code == 1
    assert "Transcripts are disabled." in result.output


@pytest.mark.parametrize("command", ["notes", "quiz", "ask", "chat"])
def test_commands_need_api_key(command: str) -> None:
    args = [command, VIDEO_ID] + (["What is this about?"] if command == "ask" else [])

    result = runner.invoke(cli.app, args)

    assert result.exit_code == 1
    assert "OPENAI_API_KEY is not set" in result.output


def test_notes_writes_markdown_and_saves_pack(
    fake_openai: FakeStructuredChatModel, tmp_path: Path
) -> None:
    result = runner.invoke(cli.app, ["notes", VIDEO_ID])

    assert result.exit_code == 0, result.output
    notes = (tmp_path / "notes" / "all-about-rag.md").read_text(encoding="utf-8")
    assert notes.startswith("# All About RAG\n")
    assert "2 quiz questions" in result.output
    assert load_pack(tmp_path / "cache", VIDEO_ID) is not None


def test_url_alone_runs_notes(
    fake_openai: FakeStructuredChatModel, tmp_path: Path
) -> None:
    result = runner.invoke(
        cli.app, [f"https://youtu.be/{VIDEO_ID}", "--output-dir", "out", "--no-cache"]
    )

    assert result.exit_code == 0, result.output
    assert (tmp_path / "out" / "all-about-rag.md").exists()
    # --no-cache: nothing saved.
    assert not (tmp_path / "cache").exists()


def test_quiz_uses_saved_pack_and_reports_score(
    fake_openai: FakeStructuredChatModel, tmp_path: Path
) -> None:
    save_pack(make_pack(), Settings.from_env().cache_dir or tmp_path)
    fake_openai.responses["Grade"] = Grade(verdict="incorrect", feedback="Think time.")

    # Q1 multiple choice: right ("b"). Q2 short answer: graded wrong by the model.
    result = runner.invoke(cli.app, ["quiz", VIDEO_ID], input="b\nno idea\n")

    assert result.exit_code == 0, result.output
    assert "Correct." in result.output
    assert "Not quite. Think time." in result.output
    assert "Score: 1 / 2 (50%)" in result.output
    assert "Rewatch these parts:" in result.output
    assert "02:00  Why chunk by time?" in result.output
    # Only the short answer needed the model; the pack wasn't rebuilt.
    assert len(fake_openai.prompts) == 1


def test_quiz_can_stop_early(
    fake_openai: FakeStructuredChatModel, tmp_path: Path
) -> None:
    save_pack(make_pack(), Settings.from_env().cache_dir or tmp_path)

    result = runner.invoke(cli.app, ["quiz", VIDEO_ID], input="b\nexit\n")

    assert result.exit_code == 0, result.output
    assert "Score: 1 / 1 (100%)" in result.output
    assert "Perfect score!" in result.output
