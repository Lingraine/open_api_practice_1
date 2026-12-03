import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

DOCUMENTS = [
    {
        "id": "doc_001",
        "text": (
            "Customers can open a bank account online "
            "using a valid passport and proof of address."
        )
    },
    {
        "id": "doc_002",
        "text": (
            "International transfers to Germany "
            "have a fee of 1200 JPY."
        )
    },
    {
        "id": "doc_003",
        "text": (
            "Customers can reset their card PIN "
            "through the mobile banking application."
        )
    },
    {
        "id": "doc_004",
        "text": (
            "The annual interest rate for standard "
            "savings accounts is 2.5 percent."
        )
    },
    {
        "id": "doc_005",
        "text": (
            "Lost or stolen bank cards must be "
            "blocked immediately through customer support."
        )
    }
]

load_dotenv()

EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

client = OpenAI(
    max_retries=2,
    timeout=15.0
)

# Document embeddings cache: computed once, then reused.
_document_embeddings: dict[str, list[float]] = {}


def get_embedding(text: str) -> list[float]:
    if not text.strip():
        raise ValueError("Text must not be empty")

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text,
    )
    return response.data[0].embedding


def get_document_embeddings() -> dict[str, list[float]]:
    """Creates embeddings for all documents once (in a single request) and caches them."""
    if not _document_embeddings:
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[doc["text"] for doc in DOCUMENTS],
        )
        for item in response.data:
            doc = DOCUMENTS[item.index]

            _document_embeddings[doc["id"]] = item.embedding

    return _document_embeddings


def cosine_similarity(
        a: list[float],
        b: list[float]
) -> float:
    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


def search_documents(
        question: str,
        top_k: int = 3
) -> list[dict]:
    if not question.strip():
        raise ValueError("Question must not be empty")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    document_embeddings = get_document_embeddings()
    question_embedding = get_embedding(question)

    results = [
        {
            "id": doc["id"],
            "text": doc["text"],
            "score": cosine_similarity(
                question_embedding,
                document_embeddings[doc["id"]]
            ),
        }
        for doc in DOCUMENTS
    ]
    results.sort(key=lambda item: item["score"], reverse=True)

    return results[:top_k]


if __name__ == "__main__":
    test_cases = [
        ("How can I become a customer?", "doc_001"),
        ("How much does it cost to send money to Germany?", "doc_002"),
        ("I forgot my PIN code.", "doc_003"),
        ("How much will I earn on my savings?", "doc_004"),
        ("Someone stole my credit card.", "doc_005"),
        ("How can I cook a pizza?", None),
    ]

    for question, expected in test_cases:
        results = search_documents(question, top_k=3)
        top = results[0]

        if expected is None:
            status = "NO RELEVANT DOC (check the score)"
        else:
            status = "OK" if top["id"] == expected else f"FAIL (expected {expected})"

        print(f"Q: {question}")
        print(f"Expected top-1: {expected or '-'} -> {status}")
        for item in results:
            print(f"  {item['id']}  score={item['score']:.4f}  {item['text'][:60]}...")
        print("-" * 60)
