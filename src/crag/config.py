from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    pdf_paths: tuple[Path, ...]
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chat_model: str = "openai/gpt-oss-20b"
    index_path: Path = Path(".crag/faiss_index")
    upper_threshold: float = 0.7
    lower_threshold: float = 0.3
    retrieval_k: int = 4
    web_max_results: int = 5

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        configured_paths = os.getenv(
            "CRAG_PDF_PATHS",
            "documents/book1.pdf,documents/book2.pdf,documents/book3.pdf",
        )
        pdf_paths = tuple(
            Path(path.strip())
            for path in configured_paths.split(",")
            if path.strip()
        )
        if not pdf_paths:
            raise ValueError("CRAG_PDF_PATHS must contain at least one PDF path.")

        return cls(
            pdf_paths=pdf_paths,
            embedding_model=os.getenv(
                "CRAG_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            chat_model=os.getenv("CRAG_CHAT_MODEL", "openai/gpt-oss-20b"),
            index_path=Path(os.getenv("CRAG_INDEX_PATH", ".crag/faiss_index")),
        )
