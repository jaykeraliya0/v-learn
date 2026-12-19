"""Hybrid search over a transcript: keyword (BM25) plus meaning (embeddings).

Vector search finds passages that mean the same as the question even with
different words; BM25 finds exact names and terms that embeddings often miss.
The two rankings are merged with reciprocal rank fusion (RRF).

Implemented as a LangChain `BaseRetriever`, so it is a Runnable that composes
with `|` in a chain and appears in traces like any built-in retriever.
"""

import re
from typing import Self

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import ConfigDict, Field
from rank_bm25 import BM25Okapi

# The usual RRF constant: damps the advantage of the very top ranks.
RRF_K = 60
_WORD = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


class HybridRetriever(BaseRetriever):
    """Returns the `k` documents ranked best by BM25 and vector search together."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: list[Document]
    vector_store: InMemoryVectorStore
    bm25: BM25Okapi
    k: int = Field(default=4, ge=1)

    @classmethod
    def from_documents(
        cls, documents: list[Document], embeddings: Embeddings, *, k: int = 4
    ) -> Self:
        """Embed and index `documents` for both kinds of search."""
        vector_store = InMemoryVectorStore(embeddings)
        vector_store.add_documents(
            documents, ids=[str(i) for i in range(len(documents))]
        )
        bm25 = BM25Okapi([tokenize(doc.page_content) for doc in documents])
        return cls(documents=documents, vector_store=vector_store, bm25=bm25, k=k)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        # Look further down each list than k, so fusion has more to work with.
        depth = min(self.k * 3, len(self.documents))

        semantic = [
            int(doc.id)
            for doc in self.vector_store.similarity_search(query, k=depth)
            if doc.id is not None
        ]
        scores = self.bm25.get_scores(tokenize(query))
        keyword = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        keyword = [i for i in keyword[:depth] if scores[i] > 0]

        best = reciprocal_rank_fusion([semantic, keyword])[: self.k]
        # Hand the passages to the model in video order, so it reads them in context.
        return [self.documents[i] for i in sorted(best)]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Merge rankings of document indexes: each ranking adds 1 / (k + rank)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            fused[index] = fused.get(index, 0.0) + 1 / (k + rank)
    return sorted(fused, key=lambda index: fused[index], reverse=True)
