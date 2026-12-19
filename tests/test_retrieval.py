from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from v_learn.retrieval import HybridRetriever, reciprocal_rank_fusion, tokenize


def test_tokenize() -> None:
    assert tokenize("LangChain's LCEL, v1!") == ["langchain", "s", "lcel", "v1"]


def test_reciprocal_rank_fusion_rewards_agreement() -> None:
    # 2 is near the top of both lists, so it beats 0 and 5, each first in one.
    assert reciprocal_rank_fusion([[0, 2, 3], [5, 2, 4]])[0] == 2


def test_hybrid_retriever_finds_exact_terms() -> None:
    documents = [
        Document(
            f"[0{i}:00] filler talk about nothing in particular", metadata={"start": i}
        )
        for i in range(10)
    ]
    documents[7] = Document(
        "[07:00] we use the Pinecone vector database", metadata={"start": 7}
    )
    retriever = HybridRetriever.from_documents(
        documents, DeterministicFakeEmbedding(size=16), k=3
    )

    results = retriever.invoke("What does Pinecone do?")

    assert len(results) == 3
    assert documents[7] in results
    # Returned in video order.
    starts = [doc.metadata["start"] for doc in results]
    assert starts == sorted(starts)
