import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from tavily import TavilyClient

from crag.config import Settings
from crag.indexing import build_retriever
from crag.logic import (
    classify_scores,
    decompose_to_sentences,
    filter_sentences_in_batches,
)
from crag.state import CRAGState

logger = logging.getLogger(__name__)


def _emit_event(event_type: str, **details: Any) -> None:
    get_stream_writer()({"type": event_type, **details})


class DocEvalScore(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class KeepOrDrop(BaseModel):
    keep: list[bool]


class WebQuery(BaseModel):
    query: str


def build_crag_graph(settings: Settings) -> Any:
    retriever = build_retriever(
        settings.pdf_paths,
        settings.embedding_model,
        settings.retrieval_k,
        settings.index_path,
    )
    llm = ChatGroq(
        model=settings.chat_model,
        temperature=0,
        timeout=45,
        max_retries=0,
    )
    tavily = TavilyClient()

    doc_eval_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict retrieval evaluator for RAG.\n"
                "You will be given ONE retrieved chunk and a question.\n"
                "Return a relevance score in [0.0, 1.0].\n"
                "- 1.0: chunk alone is sufficient to answer fully/mostly\n"
                "- 0.0: chunk is irrelevant\n"
                "Be conservative with high scores.\n"
                "Also return a short reason.\n"
                "Output JSON only.",
            ),
            ("human", "Question: {question}\n\nChunk:\n{chunk}"),
        ]
    )
    doc_eval_chain = doc_eval_prompt | llm.with_structured_output(
        DocEvalScore, method="json_mode"
    )

    filter_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict relevance filter.\n"
                "For each sentence, return true only if it directly helps "
                "answer the question. Judge sentences independently.\n"
                "Return JSON with one key named 'keep', containing exactly "
                "one boolean per input sentence in the same order.\n"
                "Use ONLY the question and provided sentences.",
            ),
            ("human", "Question: {question}\n\nSentences:\n{sentences}"),
        ]
    )
    filter_chain = filter_prompt | llm.with_structured_output(
        KeepOrDrop, method="json_mode"
    )

    rewrite_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the user question into a web search query composed "
                "of keywords.\n"
                "Rules:\n"
                "- Keep it short (6–14 words).\n"
                "- If the question implies recency (e.g., recent/latest/last "
                "week/last month), add a constraint like (last 30 days).\n"
                "- Do NOT answer the question.\n"
                "- Return JSON with a single key: query",
            ),
            ("human", "Question: {question}"),
        ]
    )
    rewrite_chain = rewrite_prompt | llm.with_structured_output(
        WebQuery, method="json_mode"
    )

    answer_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful ML tutor. Answer ONLY using the provided "
                "context.\n"
                "If the context is empty or insufficient, say: 'I don't know.'",
            ),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )
    answer_chain = answer_prompt | llm

    def retrieve_node(state: CRAGState) -> dict[str, list[Document]]:
        logger.info("Retrieving relevant chunks from the local index...")
        _emit_event(
            "progress",
            stage="retrieval",
            message="Searching the local document index...",
        )
        documents = retriever.invoke(state["question"])
        logger.info("Retrieved %d chunks.", len(documents))
        _emit_event(
            "progress",
            stage="retrieval",
            message=f"Retrieved {len(documents)} local chunks.",
        )
        return {"docs": documents}

    def evaluate_documents_node(state: CRAGState) -> CRAGState:
        logger.info("Scoring %d retrieved chunks with Groq...", len(state["docs"]))
        _emit_event(
            "progress",
            stage="evaluation",
            message=f"Evaluating {len(state['docs'])} local chunks...",
        )
        evaluations = doc_eval_chain.batch(
            [
                {"question": state["question"], "chunk": document.page_content}
                for document in state["docs"]
            ],
            config={"max_concurrency": 4},
        )
        scores: list[float] = []
        good_docs: list[Document] = []
        for document, evaluation in zip(
            state["docs"], evaluations, strict=True
        ):
            scores.append(evaluation.score)
            if evaluation.score > settings.lower_threshold:
                good_docs.append(document)

        verdict, reason = classify_scores(
            scores, settings.upper_threshold, settings.lower_threshold
        )
        logger.info("Local document evaluation: %s.", verdict)
        _emit_event(
            "progress",
            stage="evaluation",
            message=f"Local evaluation: {verdict}.",
            verdict=verdict,
            reason=reason,
        )
        return {
            "good_docs": good_docs if verdict != "INCORRECT" else [],
            "verdict": verdict,
            "reason": reason,
        }

    def rewrite_query_node(state: CRAGState) -> dict[str, str]:
        logger.info("Rewriting the search query with Groq...")
        _emit_event(
            "progress",
            stage="rewrite",
            message="Preparing a web search query...",
        )
        result = rewrite_chain.invoke({"question": state["question"]})
        logger.info("Search query ready.")
        _emit_event(
            "progress",
            stage="rewrite",
            message=f"Search query: {result.query}",
        )
        return {"web_query": result.query}

    def web_search_node(state: CRAGState) -> dict[str, list[Document]]:
        query = state.get("web_query") or state["question"]
        logger.info("Searching the web with Tavily...")
        _emit_event(
            "progress",
            stage="web_search",
            message="Searching the web with Tavily...",
        )
        response = tavily.search(
            query=query,
            max_results=settings.web_max_results,
            timeout=30,
        )

        web_docs: list[Document] = []
        for result in response.get("results", []):
            title = result.get("title", "")
            url = result.get("url", "")
            content = result.get("content", "") or result.get("snippet", "")
            text = f"TITLE: {title}\nURL: {url}\nCONTENT:\n{content}"
            web_docs.append(
                Document(
                    page_content=text,
                    metadata={"url": url, "title": title},
                )
            )
        logger.info("Tavily returned %d results.", len(web_docs))
        _emit_event(
            "progress",
            stage="web_search",
            message=f"Web search returned {len(web_docs)} results.",
        )
        return {"web_docs": web_docs}

    def refine_node(state: CRAGState) -> CRAGState:
        verdict = state["verdict"]
        if verdict == "CORRECT":
            documents_to_use = state["good_docs"]
        elif verdict == "INCORRECT":
            documents_to_use = state.get("web_docs", [])
        else:
            documents_to_use = state["good_docs"] + state.get("web_docs", [])

        context = "\n\n".join(
            document.page_content for document in documents_to_use
        ).strip()
        strips = decompose_to_sentences(context)
        _emit_event(
            "progress",
            stage="refinement",
            message=f"Refining {len(strips)} context sentences...",
        )

        batch_number = 0
        def judge_sentence_batch(sentences: list[str]) -> list[bool]:
            nonlocal batch_number
            batch_number += 1
            logger.info("Filtering a batch of %d context sentences...", len(sentences))
            _emit_event(
                "progress",
                stage="refinement",
                message=(
                    f"Filtering sentence batch {batch_number} "
                    f"({len(sentences)} sentences)..."
                ),
            )
            result = filter_chain.invoke(
                {
                    "question": state["question"],
                    "sentences": "\n".join(
                        f"{index}. {sentence}"
                        for index, sentence in enumerate(sentences, start=1)
                    ),
                }
            )
            return result.keep

        kept_strips = filter_sentences_in_batches(strips, judge_sentence_batch)
        logger.info(
            "Kept %d of %d context sentences.", len(kept_strips), len(strips)
        )
        _emit_event(
            "progress",
            stage="refinement",
            message=f"Kept {len(kept_strips)} of {len(strips)} sentences.",
        )
        return {
            "strips": strips,
            "kept_strips": kept_strips,
            "refined_context": "\n".join(kept_strips).strip(),
        }

    def generate_node(state: CRAGState) -> dict[str, str]:
        logger.info("Generating the final answer with Groq...")
        _emit_event(
            "progress",
            stage="generation",
            message="Generating the answer...",
        )
        answer_parts: list[str] = []
        for chunk in answer_chain.stream(
            {
                "question": state["question"],
                "context": state["refined_context"],
            }
        ):
            content = chunk.content
            if isinstance(content, str):
                token = content
            else:
                token = "".join(
                    block["text"]
                    for block in content
                    if isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                )
            if token:
                answer_parts.append(token)
                _emit_event(
                    "answer_token",
                    content=token,
                )
        answer = "".join(answer_parts)
        logger.info("Answer generated.")
        _emit_event(
            "progress",
            stage="generation",
            message="Answer generated.",
        )
        return {"answer": answer}

    def route_after_evaluation(state: CRAGState) -> str:
        return "refine" if state["verdict"] == "CORRECT" else "rewrite_query"

    graph = StateGraph(CRAGState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("evaluate_documents", evaluate_documents_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("refine", refine_node)
    graph.add_node("generate", generate_node)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "evaluate_documents")
    graph.add_conditional_edges(
        "evaluate_documents",
        route_after_evaluation,
        {"refine": "refine", "rewrite_query": "rewrite_query"},
    )
    graph.add_edge("rewrite_query", "web_search")
    graph.add_edge("web_search", "refine")
    graph.add_edge("refine", "generate")
    graph.add_edge("generate", END)
    return graph.compile()
