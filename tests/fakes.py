"""Test doubles: a fake chat model and sample data, so tests never call OpenAI."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, Field

from v_learn.pack import (
    Chapter,
    Chapters,
    Flashcard,
    Flashcards,
    Glossary,
    KeyPoint,
    LearningPack,
    Overview,
    PartNotes,
    Quiz,
    QuizQuestion,
    Term,
)
from v_learn.youtube import Segment, Transcript

VIDEO_ID = "o-wv_szZ0V0"


class FakeStructuredChatModel(BaseChatModel):
    """Returns canned objects from `with_structured_output`, keyed by schema name.

    `prompts` records every prompt sent to the structured chains.
    """

    responses: dict[str, Any]
    text: str = "fake answer"
    prompts: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-structured"

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, **kwargs: Any
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(self.text))])

    def with_structured_output(  # type: ignore[override]
        self, schema: type[BaseModel], **kwargs: Any
    ) -> Runnable:
        def respond(prompt: Any) -> Any:
            self.prompts.append(prompt)
            return self.responses[schema.__name__]

        return RunnableLambda(respond)


def make_transcript(lines: int = 100, seconds_per_line: float = 4.0) -> Transcript:
    segments = tuple(
        Segment(start=i * seconds_per_line, text=f"line {i}") for i in range(lines)
    )
    return Transcript(video_id=VIDEO_ID, language_code="en", segments=segments)


MULTIPLE_CHOICE = QuizQuestion(
    question="What is RAG?",
    kind="multiple_choice",
    options=["A database", "Retrieval-augmented generation", "A model", "A GPU"],
    correct_option=1,
    answer="Retrieval-augmented generation",
    explanation="RAG feeds retrieved text to the model.",
    timestamp="01:30",
)
SHORT_ANSWER = QuizQuestion(
    question="Why chunk by time?",
    kind="short_answer",
    options=[],
    correct_option=None,
    answer="So every chunk maps to a moment in the video.",
    explanation="Timestamps let notes link back to the video.",
    timestamp="02:00",
)
BROKEN_QUESTION = QuizQuestion(
    question="Broken?",
    kind="multiple_choice",
    options=["Only one"],
    correct_option=3,
    answer="?",
    explanation="?",
    timestamp="00:10",
)


def pack_responses() -> dict[str, Any]:
    """Canned model output for every step of the learning pack pipeline."""
    return {
        "PartNotes": PartNotes(
            summary="They explain RAG.",
            key_points=[KeyPoint(timestamp="00:30", point="RAG grounds answers.")],
            terms=["RAG"],
        ),
        "Chapters": Chapters(
            chapters=[Chapter(timestamp="00:00", title="Intro", summary="Hello.")]
        ),
        "Overview": Overview(
            summary="A talk about RAG [01:30].",
            takeaways=[KeyPoint(timestamp="01:30", point="Use RAG.")],
        ),
        "Glossary": Glossary(
            terms=[Term(term="RAG", definition="Retrieval first.", timestamp="00:30")]
        ),
        "Flashcards": Flashcards(cards=[Flashcard(question="RAG?", answer="Yes.")]),
        "Quiz": Quiz(questions=[MULTIPLE_CHOICE, SHORT_ANSWER, BROKEN_QUESTION]),
    }


def make_pack() -> LearningPack:
    responses = pack_responses()
    return LearningPack(
        video_id=VIDEO_ID,
        title="All About RAG",
        language_code="en",
        duration=396.0,
        model="fake-model",
        summary=responses["Overview"].summary,
        takeaways=responses["Overview"].takeaways,
        chapters=responses["Chapters"].chapters,
        terms=responses["Glossary"].terms,
        flashcards=responses["Flashcards"].cards,
        quiz=[MULTIPLE_CHOICE, SHORT_ANSWER],
    )
