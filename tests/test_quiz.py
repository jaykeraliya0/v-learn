import pytest

from tests.fakes import MULTIPLE_CHOICE, SHORT_ANSWER, FakeStructuredChatModel
from v_learn.quiz import Grade, Grader, choice_index, grade_choice


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        ("b", 1),
        ("B", 1),
        ("b)", 1),
        (" 2 ", 1),
        ("a", 0),
        ("e", None),
        ("0", None),
        ("retrieval", None),
        ("", None),
    ],
)
def test_choice_index(response: str, expected: int | None) -> None:
    assert choice_index(response, option_count=4) == expected


def test_grade_choice() -> None:
    assert grade_choice(MULTIPLE_CHOICE, "b").verdict == "correct"

    wrong = grade_choice(MULTIPLE_CHOICE, "a")
    assert wrong.verdict == "incorrect"
    assert "The answer is B) Retrieval-augmented generation." in wrong.feedback


def test_multiple_choice_is_graded_without_the_model() -> None:
    llm = FakeStructuredChatModel(responses={})
    result = Grader(llm).grade(MULTIPLE_CHOICE, "B")

    assert result.points == 1.0
    assert llm.prompts == []


def test_short_answer_is_graded_by_the_model() -> None:
    grade = Grade(verdict="partly_correct", feedback="Mention timestamps.")
    llm = FakeStructuredChatModel(responses={"Grade": grade})

    result = Grader(llm).grade(SHORT_ANSWER, "smaller pieces")

    assert result.grade == grade
    assert result.points == 0.5
    prompt = llm.prompts[0].to_string()
    assert "Learner's answer: smaller pieces" in prompt
    assert "Reference answer: So every chunk maps to a moment" in prompt
