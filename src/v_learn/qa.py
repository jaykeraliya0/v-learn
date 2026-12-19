"""Answer questions about a video, citing timestamps (retrieval-augmented generation).

The chain, in LCEL:

    question ─┬─ (follow-up? rewrite it as a standalone question) ─ hybrid search
              │                                                       │
              └──────────── prompt (question + history + excerpts) ◄──┘
                                        │
                                  model → text

The conversation is remembered, so follow-ups like "why does that matter?" work:
they are rewritten into a full question before searching the transcript.
"""

from collections.abc import Iterator
from operator import itemgetter
from typing import Any, Self

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableBranch, RunnablePassthrough

from v_learn import prompts
from v_learn.config import Settings
from v_learn.documents import QA_WINDOW_SECONDS, split_into_windows
from v_learn.llm import make_chat_model, make_embeddings, openai_errors
from v_learn.retrieval import HybridRetriever
from v_learn.youtube import Transcript, format_timestamp

# Earlier questions and answers kept for follow-ups (each turn is two messages).
MAX_HISTORY_TURNS = 6


def build_qa_chain(
    retriever: BaseRetriever, llm: BaseChatModel, title: str
) -> Runnable[dict[str, Any], str]:
    """From `{"question", "history"}` to the answer text."""
    standalone_question = RunnableBranch(
        (
            lambda x: bool(x["history"]),
            prompts.CONDENSE_PROMPT | llm | StrOutputParser(),
        ),
        itemgetter("question"),
    ).with_config(run_name="standalone_question")

    return (
        RunnablePassthrough.assign(
            context=standalone_question | retriever | format_excerpts
        )
        | prompts.ANSWER_PROMPT.partial(title=title)
        | llm
        | StrOutputParser()
    )


def format_excerpts(documents: list[Document]) -> str:
    return "\n\n".join(
        f"({format_timestamp(doc.metadata['start'])} to "
        f"{format_timestamp(doc.metadata['end'])})\n{doc.page_content}"
        for doc in documents
    )


class VideoQA:
    """Answers questions about one video, remembering the conversation."""

    def __init__(self, chain: Runnable[dict[str, Any], str]) -> None:
        self._chain = chain
        self._history: list[BaseMessage] = []

    @classmethod
    def from_transcript(
        cls,
        transcript: Transcript,
        title: str,
        settings: Settings,
        *,
        embeddings: Embeddings | None = None,
        llm: BaseChatModel | None = None,
    ) -> Self:
        """Index a transcript, ready for questions.

        `embeddings` and `llm` default to OpenAI models from `settings`; pass
        your own to use another provider or a fake one in tests.
        """
        documents = split_into_windows(transcript, QA_WINDOW_SECONDS)
        with openai_errors():
            retriever = HybridRetriever.from_documents(
                documents, embeddings or make_embeddings(settings), k=settings.top_k
            )
        return cls(build_qa_chain(retriever, llm or make_chat_model(settings), title))

    def ask(self, question: str) -> str:
        """Return the full answer to `question`."""
        return "".join(self.stream_answer(question))

    def stream_answer(self, question: str) -> Iterator[str]:
        """Yield the answer piece by piece as the model writes it."""
        answer = ""
        with openai_errors():
            for chunk in self._chain.stream(
                {"question": question, "history": list(self._history)}
            ):
                answer += chunk
                yield chunk
        self._history += [HumanMessage(question), AIMessage(answer)]
        self._history = self._history[-2 * MAX_HISTORY_TURNS :]
