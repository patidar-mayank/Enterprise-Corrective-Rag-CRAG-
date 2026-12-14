from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from crag import indexing


class FakeEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.document_embedding_calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_embedding_calls += 1
        return [[float(len(text)), 1.0] for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return [float(len(text)), 1.0]


def test_reuses_index_and_rebuilds_after_pdf_changes(
    tmp_path: Path,
    monkeypatch,
) -> None:
    pdf_path = tmp_path / "book.pdf"
    pdf_path.write_bytes(b"first PDF version")
    cache_dir = tmp_path / "faiss-cache"
    loader_calls = 0
    embeddings_instances: list[FakeEmbeddings] = []

    class FakePDFLoader:
        def __init__(self, path: str) -> None:
            assert path == str(pdf_path)

        def load(self) -> list[Document]:
            nonlocal loader_calls
            loader_calls += 1
            return [
                Document(
                    page_content=(
                        "A sufficiently long sentence used for the indexing "
                        "cache test."
                    ),
                    metadata={"source": str(pdf_path), "page": 0},
                )
            ]

    def fake_embeddings(model_name: str) -> FakeEmbeddings:
        assert model_name == "test-model"
        embeddings = FakeEmbeddings()
        embeddings_instances.append(embeddings)
        return embeddings

    monkeypatch.setattr(indexing, "PyPDFLoader", FakePDFLoader)
    monkeypatch.setattr(indexing, "HuggingFaceEmbeddings", fake_embeddings)

    def build() -> None:
        indexing.build_retriever(
            (pdf_path,),
            embedding_model="test-model",
            retrieval_k=1,
            cache_dir=cache_dir,
        )

    build()
    build()

    assert loader_calls == 1
    assert embeddings_instances[0].document_embedding_calls == 1
    assert embeddings_instances[1].document_embedding_calls == 0

    pdf_path.write_bytes(b"changed PDF version with new content")
    build()

    assert loader_calls == 2
    assert embeddings_instances[2].document_embedding_calls == 1
