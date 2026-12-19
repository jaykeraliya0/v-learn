"""Check quiz answers: multiple choice locally, short answers with the model."""

from dataclasses import dataclass
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from v_learn import prompts
from v_learn.llm import openai_errors, with_parse_retry
from v_learn.pack import QuizQuestion
from v_learn.render import option_letter

Verdict = Literal["correct", "partly_correct", "incorrect"]
POINTS: dict[Verdict, float] = {"correct": 1.0, "partly_correct": 0.5, "incorrect": 0.0}


class Grade(BaseModel):
    verdict: Verdict
    feedback: str = Field(description="One or two encouraging sentences.")


@dataclass(frozen=True, slots=True)
class Result:
    question: QuizQuestion
    grade: Grade

    @property
    def points(self) -> float:
        return POINTS[self.grade.verdict]


class Grader:
    """Grades answers to quiz questions."""

    def __init__(self, llm: BaseChatModel) -> None:
        self._chain: Runnable[dict[str, str], Grade] = with_parse_retry(
            prompts.GRADE_PROMPT | llm.with_structured_output(Grade)
        )

    def grade(self, question: QuizQuestion, response: str) -> Result:
        if question.kind == "multiple_choice":
            return Result(question, grade_choice(question, response))
        with openai_errors():
            grade = self._chain.invoke(
                {
                    "question": question.question,
                    "answer": question.answer,
                    "explanation": question.explanation,
                    "response": response,
                }
            )
        return Result(question, grade)


def grade_choice(question: QuizQuestion, response: str) -> Grade:
    """Grade a multiple-choice answer given as a letter (`b`) or number (`2`)."""
    assert question.correct_option is not None  # guaranteed by QuizQuestion.is_valid
    correct = option_letter(question.correct_option)
    answer = f"{correct}) {question.options[question.correct_option]}"
    if choice_index(response, len(question.options)) == question.correct_option:
        return Grade(verdict="correct", feedback=question.explanation)
    return Grade(
        verdict="incorrect", feedback=f"The answer is {answer}. {question.explanation}"
    )


def choice_index(response: str, option_count: int) -> int | None:
    """The 0-based option a response picks, or None if it isn't a valid choice."""
    text = response.strip().rstrip(").").lower()
    if len(text) == 1 and text.isalpha():
        index = ord(text) - ord("a")
    elif text.isdigit():
        index = int(text) - 1
    else:
        return None
    return index if 0 <= index < option_count else None
