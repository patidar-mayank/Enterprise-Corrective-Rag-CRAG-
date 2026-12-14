from typing import Literal, TypedDict

from langchain_core.documents import Document


class CRAGState(TypedDict, total=False):
    question: str
    docs: list[Document]
    good_docs: list[Document]
    verdict: Literal["CORRECT", "INCORRECT", "AMBIGUOUS"]
    reason: str
    strips: list[str]
    kept_strips: list[str]
    refined_context: str
    web_query: str
    web_docs: list[Document]
    answer: str
