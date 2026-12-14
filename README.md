# Corrective Retrieval-Augmented Generation (CRAG)

A Python application that answers questions using a collection of local PDF
documents. It evaluates retrieved passages, supplements weak or ambiguous
retrieval with Tavily web search, filters the context, and generates a
grounded answer with Groq. Use it from either a command-line interface or a
Streamlit UI with progress updates and streamed answer text.

## Features

- Loads and chunks local PDF documents for retrieval.
- Embeds documents locally with Hugging Face Sentence Transformers.
- Stores a FAISS index on disk and reuses it on subsequent runs.
- Grades retrieved passages and routes the question based on confidence.
- Uses Tavily search when local retrieval is weak or ambiguous.
- Refines the context before generating a context-grounded answer.
- Offers both a CLI and a Streamlit interface with progress and token
  streaming.

## How the CRAG workflow works

```mermaid
flowchart TD
    S([START]) --> R[Retrieve relevant chunks<br/>from local FAISS index]
    R --> E[Evaluate each chunk<br/>with Groq]
    E -->|CORRECT| F[Refine local context]
    E -->|INCORRECT or AMBIGUOUS| Q[Rewrite question<br/>as a search query]
    Q --> W[Search the web<br/>with Tavily]
    W --> F
    F --> G[Generate grounded answer<br/>with Groq]
    G --> X([END])
```

### Routing and context selection

The evaluator scores each retrieved chunk from `0.0` to `1.0`. With the
default thresholds:

- **CORRECT:** At least one chunk scores above `0.7`. Refine local passages
  only.
- **INCORRECT:** At least one chunk was retrieved and all scores are below
  `0.3`. Search the web and refine web results only.
- **AMBIGUOUS:** Any other result, including no retrieved chunks. Search the
  web and refine both weakly relevant local passages and web results.

Context refinement splits source text into sentences and asks Groq to keep
sentences that directly help answer the question. Sentences are filtered in
batches to reduce model round trips. The answer model is instructed to use
only the refined context and to respond with “I don't know.” if it is
insufficient.

## Technology

| Area | Technology |
| --- | --- |
| Orchestration | LangGraph |
| Chat and structured responses | LangChain `ChatGroq`, model `openai/gpt-oss-20b` |
| PDF loading and text splitting | LangChain Community `PyPDFLoader`, `RecursiveCharacterTextSplitter` |
| Embeddings | LangChain `HuggingFaceEmbeddings`, default model `sentence-transformers/all-MiniLM-L6-v2` |
| Vector index | FAISS |
| Web search | Tavily Python client |
| UI | Streamlit |
| Configuration | `python-dotenv` and environment variables |

The embedding model runs locally on CPU by default. Its model files are
downloaded from Hugging Face the first time they are needed. Chat generation
and document evaluation use Groq; web-search fallback uses Tavily.

## Requirements

- Python 3.10 or newer
- A Groq API key
- A Tavily API key
- PDF files to index

## Setup

Run these commands from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
CRAG_PDF_PATHS=documents/book1.pdf,documents/book2.pdf,documents/book3.pdf
```

Keep `.env` private; it is excluded from Git. Do not paste API keys into source
files or commit them.

Place the PDFs in a `documents/` directory at the project root:

```text
project-root/
├── documents/
│   ├── book1.pdf
│   ├── book2.pdf
│   └── book3.pdf
├── src/
├── tests/
├── .env
└── pyproject.toml
```

`CRAG_PDF_PATHS` is a comma-separated list. Paths may be relative to the
directory from which the app is launched, or absolute. If the variable is
omitted, the three default PDF paths above are used.

## Run from the CLI

```bash
python -m crag "What is machine learning?"
```

The CLI reports progress through indexing, retrieval, evaluation, web search,
context refinement, and answer generation. It prints the final verdict and
answer when the workflow completes.

## Run the Streamlit UI

```bash
streamlit run src/crag/streamlit_app.py
```

The UI shows the active CRAG stage, displays the evaluation verdict and search
query when applicable, and streams answer text as Groq generates it.

If Streamlit's development file watcher logs repeated `torchvision` import
warnings while inspecting Transformers modules, the app does not require
`torchvision`. You can disable file watching with:

```bash
streamlit run src/crag/streamlit_app.py --server.fileWatcherType none
```

Disabling the watcher turns off automatic reload when source files change;
restart Streamlit after editing code.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `GROQ_API_KEY` | — | Required API key for chat generation and evaluation. |
| `TAVILY_API_KEY` | — | Required API key for web search. |
| `CRAG_PDF_PATHS` | `documents/book1.pdf,documents/book2.pdf,documents/book3.pdf` | Comma-separated PDF paths. |
| `CRAG_CHAT_MODEL` | `openai/gpt-oss-20b` | Groq chat model ID. |
| `CRAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Hugging Face Sentence Transformers model ID. |
| `CRAG_INDEX_PATH` | `.crag/faiss_index` | Directory where the local FAISS cache is stored. |

Groq requests have a 45-second timeout with automatic retries disabled. Tavily
search requests have a 30-second timeout. Retrieved document grading runs with
up to four concurrent calls.

## Local index and caching

The first run reads the configured PDFs, splits their text into chunks of 900
characters with 150-character overlap, computes embeddings, and saves the FAISS
index under `.crag/faiss_index/`. Later runs load the saved index instead of
re-embedding all document chunks. The index is stored as a FAISS file with
document data in JSON; loading it does not use Python pickle.

The cache key includes each PDF's resolved path, file size, and modification
time, along with the embedding model and chunking settings. A new cache is
built when those values change. The embedding model itself is still initialized
at application startup so it can embed the user's query.

The `.crag/` cache is local and excluded from Git. To force a fresh index,
remove the configured cache directory and restart the app.

## Project layout

```text
src/crag/
├── __init__.py
├── __main__.py          # `python -m crag` entry point
├── cli.py               # Command-line runner
├── config.py            # Environment and application settings
├── graph.py             # LangGraph nodes, routing, and streamed events
├── indexing.py          # PDF loading, embeddings, FAISS persistence
├── logic.py             # Verdict logic and sentence utilities
├── state.py             # Graph state type
└── streamlit_app.py     # Streamlit UI

tests/
├── test_indexing.py
└── test_logic.py
```

## Tests

Install the development extra and run the test suite:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

The tests cover verdict thresholds, sentence handling, index reuse, and cache
invalidation when PDF files change.

## Data and privacy notes

PDFs and the FAISS cache remain on the local machine. Retrieved passages are
sent to Groq for relevance evaluation and answer generation. When the workflow
uses web fallback, the rewritten search query is sent to Tavily and returned
web content may be sent to Groq for refinement and answer generation. Review
the providers' terms and data policies before using confidential documents.
