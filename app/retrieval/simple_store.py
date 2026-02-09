from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievedDoc:
    id: str
    content: str


class SimpleInMemoryRetriever:
    """Tiny keyword retriever used as a placeholder for real DB/vector search."""

    def __init__(self, docs: list[RetrievedDoc] | None = None) -> None:
        self._docs = docs or [
            RetrievedDoc(
                id="billing-refund",
                content="Refund requests usually require an order id and are processed in 3-7 business days.",
            ),
            RetrievedDoc(
                id="shipping-policy",
                content="Standard shipping takes 2-5 days. Express shipping is available in selected regions.",
            ),
            RetrievedDoc(
                id="account-security",
                content="For account security issues, users should reset password and enable MFA immediately.",
            ),
        ]

    def search(self, query: str, top_k: int = 3) -> list[RetrievedDoc]:
        tokens = {token for token in query.lower().split() if token}
        if not tokens:
            return []

        ranked: list[tuple[int, RetrievedDoc]] = []
        for doc in self._docs:
            hay = doc.content.lower()
            score = sum(1 for token in tokens if token in hay)
            if score > 0:
                ranked.append((score, doc))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return [doc for _, doc in ranked[:top_k]]
