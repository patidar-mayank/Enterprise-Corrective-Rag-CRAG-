import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import faiss
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
CACHE_VERSION = 1
logger = logging.getLogger(__name__)


def _cache_metadata(
    pdf_paths: tuple[Path, ...],
    embedding_model: str,
) -> dict[str, Any]:
    return {
        "version": CACHE_VERSION,
        "embedding_model": embedding_model,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "pdfs": [
            {
                "path": str(path.resolve()),
                "size": path.stat().st_size,
                "modified_ns": path.stat().st_mtime_ns,
            }
            for path in pdf_paths
        ],
    }


def _load_cached_vector_store(
    cache_path: Path,
    metadata: dict[str, Any],
    embeddings: HuggingFaceEmbeddings,
) -> FAISS | None:
    manifest_path = cache_path / "manifest.json"
    index_path = cache_path / "index.faiss"
    documents_path = cache_path / "documents.json"
    if not all(path.is_file() for path in (manifest_path, index_path, documents_path)):
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest != metadata:
        return None

    payload = json.loads(documents_path.read_text(encoding="utf-8"))
    documents = {
        document_id: Document(**document_data)
        for document_id, document_data in payload["documents"].items()
    }
    index_to_docstore_id = {
        int(index_id): document_id
        for index_id, document_id in payload["index_to_docstore_id"].items()
    }
    return FAISS(
        embeddings,
        faiss.read_index(str(index_path)),
        InMemoryDocstore(documents),
        index_to_docstore_id,
    )


def _save_vector_store(
    vector_store: FAISS,
    cache_path: Path,
    metadata: dict[str, Any],
) -> None:
    cache_path.mkdir(parents=True, exist_ok=True)

    documents: dict[str, dict[str, Any]] = {}
    for document_id in vector_store.index_to_docstore_id.values():
        document = vector_store.docstore.search(document_id)
        if not isinstance(document, Document):
            raise TypeError(f"FAISS docstore entry {document_id!r} is not a Document.")
        documents[document_id] = {
            "id": document.id,
            "page_content": document.page_content,
            "metadata": document.metadata,
        }

    payload = {
        "documents": documents,
        "index_to_docstore_id": {
            str(index_id): document_id
            for index_id, document_id in vector_store.index_to_docstore_id.items()
        },
    }
    index_tmp = cache_path / "index.faiss.tmp"
    documents_tmp = cache_path / "documents.json.tmp"
    manifest_tmp = cache_path / "manifest.json.tmp"

    faiss.write_index(vector_store.index, str(index_tmp))
    documents_tmp.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    manifest_tmp.write_text(
        json.dumps(metadata, sort_keys=True),
        encoding="utf-8",
    )

    os.replace(index_tmp, cache_path / "index.faiss")
    os.replace(documents_tmp, cache_path / "documents.json")
    os.replace(manifest_tmp, cache_path / "manifest.json")


def build_retriever(
    pdf_paths: tuple[Path, ...],
    embedding_model: str,
    retrieval_k: int,
    cache_dir: Path = Path(".crag/faiss_index"),
) -> BaseRetriever:
    missing_paths = [path for path in pdf_paths if not path.is_file()]
    if missing_paths:
        missing = ", ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(f"PDF file(s) not found: {missing}")

    metadata = _cache_metadata(pdf_paths, embedding_model)
    cache_key = hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode("utf-8")
    ).hexdigest()
    cache_path = cache_dir / cache_key
    logger.info("Loading Hugging Face embedding model %s...", embedding_model)
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    vector_store = _load_cached_vector_store(cache_path, metadata, embeddings)

    if vector_store is None:
        logger.info("No matching FAISS cache found; indexing configured PDFs...")
        vector_store = _build_vector_store(pdf_paths, embeddings)
        _save_vector_store(vector_store, cache_path, metadata)
        logger.info("Saved FAISS index to %s.", cache_path)
    else:
        logger.info("Loaded cached FAISS index from %s.", cache_path)

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": retrieval_k},
    )


def _build_vector_store(
    pdf_paths: tuple[Path, ...],
    embeddings: HuggingFaceEmbeddings,
) -> FAISS:
    documents = [
        document
        for path in pdf_paths
        for document in PyPDFLoader(str(path)).load()
    ]
    if not documents:
        raise ValueError("The configured PDFs did not contain any readable pages.")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    ).split_documents(documents)
    if not chunks:
        raise ValueError("No text chunks were created from the configured PDFs.")

    for chunk in chunks:
        chunk.page_content = chunk.page_content.encode(
            "utf-8", "ignore"
        ).decode("utf-8", "ignore")

    return FAISS.from_documents(chunks, embeddings)
