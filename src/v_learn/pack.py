"""Build a learning pack from a video: chapters, summary, glossary, cards and quiz.

The pipeline is map-reduce, written with LCEL:

1. Map: the transcript is split into ~3-minute parts, and the model takes
   structured notes on each part. The parts run in parallel with `.map()`.
2. Reduce: the notes are joined, and five chains (chapters, overview, glossary,
   flashcards, quiz) run on them in parallel with `RunnableParallel`.

Working from notes instead of the raw transcript keeps every prompt small, so
even a three-hour video fits, and each step returns a Pydantic object through
`with_structured_output` instead of free text.
"""

from collections.abc import Callable
from operator import itemgetter
from pathlib import Path
from typing import Any, Literal, Self
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import (
    Runnable,
    RunnableConfig,
    RunnableParallel,
    RunnablePassthrough,
)
from pydantic import BaseModel, Field

from v_learn import prompts
from v_learn.documents import NOTES_WINDOW_SECONDS, split_into_windows
from v_learn.llm import openai_errors, with_parse_retry
from v_learn.youtube import Transcript, format_timestamp

_TIMESTAMP = Field(description="Timestamp from a [mm:ss] marker, e.g. 03:30.")

# --- What the model returns ----------------------------------------------------


class KeyPoint(BaseModel):
    timestamp: str = _TIMESTAMP
    point: str = Field(description="One clear sentence.")


class PartNotes(BaseModel):
    """Notes on one part of the video (the map step)."""

    summary: str = Field(description="Two to four sentences.")
    key_points: list[KeyPoint]
    terms: list[str] = Field(description="Terms, tools, names or concepts introduced.")


class Chapter(BaseModel):
    timestamp: str = _TIMESTAMP
    title: str
    summary: str = Field(description="One sentence.")


class Chapters(BaseModel):
    chapters: list[Chapter]


class Overview(BaseModel):
    summary: str = Field(description="Two to four short Markdown paragraphs.")
    takeaways: list[KeyPoint]


class Term(BaseModel):
    term: str
    definition: str
    timestamp: str = _TIMESTAMP


class Glossary(BaseModel):
    terms: list[Term]


class Flashcard(BaseModel):
    question: str
    answer: str


class Flashcards(BaseModel):
    cards: list[Flashcard]


class QuizQuestion(BaseModel):
    question: str
    kind: Literal["multiple_choice", "short_answer"]
    options: list[str] = Field(description="4 options; empty for short answer.")
    correct_option: int | None = Field(
        description="0-based index of the correct option; null for short answer."
    )
    answer: str = Field(description="The model answer.")
    explanation: str = Field(description="One sentence on why it's the answer.")
    timestamp: str = _TIMESTAMP

    @property
    def is_valid(self) -> bool:
        """Short answers always are; multiple choice needs a real correct option."""
        if self.kind == "short_answer":
            return True
        return (
            len(self.options) >= 2
            and self.correct_option is not None
            and 0 <= self.correct_option < len(self.options)
        )


class Quiz(BaseModel):
    questions: list[QuizQuestion]


# --- The finished pack -----------------------------------------------------------


class LearningPack(BaseModel):
    """Everything v-learn produces for one video. Saved as JSON for `quiz`."""

    video_id: str
    title: str
    language_code: str
    duration: float
    model: str
    summary: str
    takeaways: list[KeyPoint]
    chapters: list[Chapter]
    terms: list[Term]
    flashcards: list[Flashcard]
    quiz: list[QuizQuestion]

    @classmethod
    def from_sections(
        cls, sections: dict[str, Any], transcript: Transcript, title: str, model: str
    ) -> Self:
        overview: Overview = sections["overview"]
        return cls(
            video_id=transcript.video_id,
            title=title,
            language_code=transcript.language_code,
            duration=transcript.duration,
            model=model,
            summary=overview.summary,
            takeaways=overview.takeaways,
            chapters=sections["chapters"].chapters,
            terms=sections["glossary"].terms,
            flashcards=sections["flashcards"].cards,
            # Drop the odd malformed question rather than fail the whole pack.
            quiz=[q for q in sections["quiz"].questions if q.is_valid],
        )


# --- The chains --------------------------------------------------------------------

# Run names: shown in LangSmith traces and used for progress messages.
NOTES_STEP = "take_notes"
SECTIONS_STEP = "write_sections"


def _structured(
    prompt: ChatPromptTemplate, llm: BaseChatModel, schema: type[BaseModel]
) -> Runnable:
    """prompt → model → validated `schema` instance, retried on invalid output."""
    return with_parse_retry(prompt | llm.with_structured_output(schema))


def build_pack_chain(llm: BaseChatModel) -> Runnable[dict[str, Any], dict[str, Any]]:
    """The whole pipeline, from `{"title", "parts"}` to the five sections.

    `parts` is a list of inputs for the notes prompt, one per part of the video.
    """
    take_notes = (
        itemgetter("parts") | _structured(prompts.NOTES_PROMPT, llm, PartNotes).map()
    ).with_config(run_name=NOTES_STEP)

    write_sections = RunnableParallel(
        chapters=_structured(prompts.CHAPTERS_PROMPT, llm, Chapters),
        overview=_structured(prompts.OVERVIEW_PROMPT, llm, Overview),
        glossary=_structured(prompts.GLOSSARY_PROMPT, llm, Glossary),
        flashcards=_structured(prompts.FLASHCARDS_PROMPT, llm, Flashcards),
        quiz=_structured(prompts.QUIZ_PROMPT, llm, Quiz),
    ).with_config(run_name=SECTIONS_STEP)

    return (
        RunnablePassthrough.assign(notes=take_notes)
        | RunnablePassthrough.assign(notes=_join_notes)
        | write_sections
    )


def build_pack(
    transcript: Transcript,
    title: str,
    llm: BaseChatModel,
    *,
    model_name: str,
    max_concurrency: int = 5,
    on_step: Callable[[str], None] | None = None,
) -> LearningPack:
    """Run the pipeline on a transcript and return the finished pack.

    `on_step` is called with a step name (`NOTES_STEP`, `SECTIONS_STEP`) as each
    step starts, so the CLI can show progress.
    """
    parts = transcript_parts(transcript, title)
    config: RunnableConfig = {"max_concurrency": max_concurrency}
    if on_step is not None:
        config["callbacks"] = [StepCallback(on_step)]

    with openai_errors():
        sections = build_pack_chain(llm).invoke(
            {"title": title, "parts": parts}, config=config
        )
    return LearningPack.from_sections(sections, transcript, title, model_name)


def transcript_parts(transcript: Transcript, title: str) -> list[dict[str, Any]]:
    """Inputs for the notes prompt: one per ~3-minute part of the video."""
    windows = split_into_windows(transcript, NOTES_WINDOW_SECONDS)
    return [
        {
            "title": title,
            "part": number,
            "parts": len(windows),
            "start": format_timestamp(window.metadata["start"]),
            "end": format_timestamp(window.metadata["end"]),
            "text": window.page_content,
        }
        for number, window in enumerate(windows, start=1)
    ]


def format_notes(parts: list[dict[str, Any]], notes: list[PartNotes]) -> str:
    """Join the notes on every part into one text for the reduce step."""
    blocks = []
    for part, part_notes in zip(parts, notes, strict=True):
        lines = [f"## {part['start']} to {part['end']}", part_notes.summary]
        lines += [f"- [{kp.timestamp}] {kp.point}" for kp in part_notes.key_points]
        if part_notes.terms:
            lines.append(f"Terms: {', '.join(part_notes.terms)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _join_notes(inputs: dict[str, Any]) -> str:
    return format_notes(inputs["parts"], inputs["notes"])


class StepCallback(BaseCallbackHandler):
    """Calls `on_step` when one of the pipeline's named steps starts."""

    def __init__(self, on_step: Callable[[str], None]) -> None:
        self._on_step = on_step

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        name = kwargs.get("name")
        if name in (NOTES_STEP, SECTIONS_STEP):
            self._on_step(name)


# --- Saving packs so `quiz` can reuse them -------------------------------------

PACKS_DIR = "packs"


def save_pack(pack: LearningPack, cache_dir: Path) -> Path:
    path = _pack_path(cache_dir, pack.video_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(pack.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_pack(cache_dir: Path, video_id: str) -> LearningPack | None:
    """The saved pack for a video, or None if there is none or it's unreadable."""
    path = _pack_path(cache_dir, video_id)
    try:
        return LearningPack.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):  # missing file, or written by an older version
        return None


def _pack_path(cache_dir: Path, video_id: str) -> Path:
    return cache_dir / PACKS_DIR / f"{video_id}.json"
