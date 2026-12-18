"""Every prompt v-learn sends to the model, in one place to read and tune."""

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

_TIMESTAMP_RULE = (
    "Timestamps must be copied from the [mm:ss] markers in the text you are given, "
    "written without brackets, e.g. 03:30. Pick the marker closest to where the "
    "idea is said. Never invent a timestamp."
)

# --- Learning pack: map step (one call per ~3-minute part of the video) -------

NOTES_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You take precise notes on one part of a YouTube video so that someone "
            "can learn from it without watching it.\n\n"
            "Write a short summary of the part, list its key points, and list the "
            "technical terms, tools, names or concepts it introduces. Use only what "
            "is said in the transcript. Captions are auto-generated, so fix obvious "
            f"transcription mistakes in names and terms.\n\n{_TIMESTAMP_RULE}",
        ),
        (
            "human",
            "Video: {title}\nPart {part} of {parts} ({start} to {end})\n\n"
            "Transcript:\n{text}",
        ),
    ]
)

# --- Learning pack: reduce step (these run in parallel over all the notes) ----

_SECTION_SYSTEM = (
    "You turn notes on a YouTube video into learning material. The notes cover "
    "the whole video in order; each part starts with its time range and each key "
    "point with its timestamp. Use only information from the notes.\n\n"
    f"{_TIMESTAMP_RULE}\n\n{{task}}"
)
_SECTION_HUMAN = "Video: {title}\n\nNotes:\n{notes}"


def _section_prompt(task: str) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [("system", _SECTION_SYSTEM), ("human", _SECTION_HUMAN)]
    ).partial(task=task)


CHAPTERS_PROMPT = _section_prompt(
    "Split the video into chapters, like YouTube chapters: 3 to 12 depending on "
    "its length, in order, the first one starting at the beginning of the video. "
    "Give each a short, specific title and a one-sentence summary."
)

OVERVIEW_PROMPT = _section_prompt(
    "Write a summary of the whole video in 2 to 4 short paragraphs of Markdown, "
    "then list the 5 to 10 most important takeaways: insights, conclusions or "
    "advice someone should remember, each as one clear sentence."
)

GLOSSARY_PROMPT = _section_prompt(
    "Build a glossary of the 5 to 20 terms, tools and concepts someone needs to "
    "understand this video. Define each in one or two plain sentences, in the "
    "sense the video uses it, and give the timestamp where it first comes up."
)

FLASHCARDS_PROMPT = _section_prompt(
    "Write 8 to 15 flashcards that test understanding of the video's main ideas, "
    "not trivia. Each has a question on the front and a short answer on the back."
)

QUIZ_PROMPT = _section_prompt(
    "Write a quiz of 6 to 10 questions that checks whether someone understood the "
    "video. About two thirds are multiple choice with exactly 4 plausible options "
    "and one correct answer; the rest are short-answer questions with an empty "
    "options list and no correct option. For every question give the model "
    "answer, a one-sentence explanation, and the timestamp where the video covers "
    "it."
)

# --- Quiz grading --------------------------------------------------------------

GRADE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade a learner's answer to a quiz question about a video. Compare "
            "it with the reference answer: judge the meaning, not the wording, and "
            "ignore spelling mistakes. Answer 'correct' if it covers the key idea, "
            "'partly_correct' if it is on the right track but misses something "
            "important, and 'incorrect' otherwise. Then give one or two sentences "
            "of encouraging feedback that say what was missing, if anything.",
        ),
        (
            "human",
            "Question: {question}\nReference answer: {answer}\n"
            "Explanation: {explanation}\n\nLearner's answer: {response}",
        ),
    ]
)

# --- Questions and answers -----------------------------------------------------

CONDENSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's latest question about a video as a standalone "
            "question that can be understood without the conversation, so it can "
            "be used to search the transcript. Reply with the question only.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            'You answer questions about the YouTube video "{title}" using '
            "excerpts from its transcript.\n\n"
            "Only use information from the excerpts. If they don't contain enough "
            'to answer, say "I don\'t know" and suggest what the user could ask '
            "instead. Cite where things are said with single timestamps in square "
            "brackets copied from the [mm:ss] markers, e.g. [03:30], not ranges. "
            "Give detailed answers formatted as Markdown.\n\n"
            "Transcript excerpts:\n{context}",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)
