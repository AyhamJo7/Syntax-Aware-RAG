<div align="center">

<img src=".github/assets/banner.png" alt="Syntax-Aware-RAG" width="800" />

# Syntax-Aware-RAG

**Retrieval that follows the structure of your documents instead of cutting them every N tokens.**

Split documents at their own sentence, paragraph and layout boundaries, embed every node of a
document tree, and search coarse-to-fine: find the right paragraphs first, then rank the
sentences inside them. The retrieval core runs today; the sentence level of the tree is still
being wired in (see [Status](#status)).

[![CI](https://github.com/AyhamJo7/Syntax-Aware-RAG/actions/workflows/ci.yml/badge.svg)](https://github.com/AyhamJo7/Syntax-Aware-RAG/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Typed](https://img.shields.io/badge/typing-py.typed-2a6db2.svg)](src/syntax_aware_rag/py.typed)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)](#status)

[Why](#why-structure-matters) · [How it works](#how-it-works) · [Quickstart](#quickstart) · [CLI](#command-line) · [Components](#components) · [Status](#status)

</div>

---

## Why structure matters

Fixed-size chunking treats a paragraph break like any other character. A 512-token window can
start mid-sentence, split an argument in half, and return a fragment with no sign of where it
came from. Syntax-Aware-RAG keeps the document's own boundaries:

| Fixed-size chunking | Syntax-Aware-RAG |
| --- | --- |
| Cuts at a token count | Cuts at sentence, paragraph and layout boundaries |
| One flat list of vectors | A tree with an embedding on every node |
| One search at one granularity | Two-stage search: broad, then fine |
| Hit is an isolated fragment | Hit can carry its parent paragraph as context |

## How it works

```mermaid
flowchart LR
    T["Document<br/>(text, or PDF/HTML via<br/>layout-aware chunker)"] --> C["Chunker<br/>sentence · recursive · layout-aware"]
    C --> H["HierarchicalEmbedder<br/>document tree with an<br/>embedding on every node"]
    H --> I[("FAISS index<br/>one vector per node")]
    Q([Query]) --> A["Stage A<br/>search paragraphs<br/>(top 10)"]
    I --> A
    A --> B["Stage B<br/>rank the children of<br/>those paragraphs"]
    B --> X["ContextBuilder<br/>token budget +<br/>diversity selection"]
    X --> L([Context for your LLM])
```

1. **Chunk** ([`chunking/`](src/syntax_aware_rag/chunking)): three interchangeable chunkers share
   one interface: sentence-aware (spaCy, with an NLTK fallback), recursive character splitting
   (paragraph, then sentence, then word), and layout-aware parsing of files and HTML through
   [`unstructured`](https://github.com/Unstructured-IO/unstructured).
2. **Embed as a tree** ([`embedding/`](src/syntax_aware_rag/embedding)):
   `HierarchicalEmbedder.build_hierarchy` builds a `DocumentTree` with a `DOCUMENT` root and
   one node per chunk, each carrying a sentence-transformers embedding. The node model has
   `DOCUMENT`, `SECTION`, `PARAGRAPH` and `SENTENCE` levels, but the builder currently
   attaches every chunk directly to the root, and `SentenceChunker` emits paragraph-sized
   chunks (sentences packed up to `max_tokens`). In practice the tree is two levels deep.
3. **Index** ([`index/faiss_index.py`](src/syntax_aware_rag/index/faiss_index.py)): a FAISS index
   with a metadata store, filterable by level and persistable to disk.
4. **Retrieve in two stages**
   ([`retrieve/`](src/syntax_aware_rag/retrieve/multi_granular_retriever.py)): stage A searches
   at paragraph level (`stage_a_top_k`, default 10); stage B scores the *children* of those
   paragraphs against the query and returns the best `top_k`. A paragraph with no children is
   returned as is, which is what happens today because the builder creates no sentence
   children; the stage-B reranking engages once they exist. Pass `level_filter` for a plain
   single-level search.
5. **Build context** ([`context/`](src/syntax_aware_rag/context/context_builder.py)): pack
   results into a token budget, with a diversity-aware variant, ready to put in a prompt.

## Quickstart

Requires Python 3.11+. The package is **not on PyPI yet**; install from source:

```bash
git clone https://github.com/AyhamJo7/Syntax-Aware-RAG.git
cd Syntax-Aware-RAG
pip install -e ".[dev]"
python -m spacy download en_core_web_sm
```

Index three small documents and query them (the full script is
[`examples/quickstart.py`](examples/quickstart.py)):

```python
from syntax_aware_rag.chunking import ChunkerConfig, DocumentMetadata, SentenceChunker
from syntax_aware_rag.context import ContextBuilder
from syntax_aware_rag.embedding import HierarchicalEmbedder
from syntax_aware_rag.index import FAISSIndex
from syntax_aware_rag.retrieve import MultiGranularityRetriever

chunker = SentenceChunker(ChunkerConfig(max_tokens=100, overlap=20))
embedder = HierarchicalEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
index = FAISSIndex()

for doc_id, text in {"doc1": "Machine learning ...", "doc2": "Retrieval-Augmented ..."}.items():
    chunks = chunker.chunk(text, DocumentMetadata(doc_id=doc_id, source="example"))
    index.add_documents([embedder.build_hierarchy(chunks, doc_id=doc_id)])

retriever = MultiGranularityRetriever(index=index, embedder=embedder, stage_b_top_k=3)
results = retriever.retrieve_with_context("What is deep learning?", top_k=2, include_parent=True)

for r in results:
    print(f"{r['score']:.3f}  {r['doc_id']}  {r['level']}  {r['text'][:80]}")

context = ContextBuilder().build_context_with_diversity(results, query="What is deep learning?")
```

## Command line

`synrag` ([`cli/main.py`](src/syntax_aware_rag/cli/main.py)) wraps the same pipeline:

| Command | What it does |
| --- | --- |
| `synrag ingest -i FILE` | Preview how a file is chunked (`-c sentence\|recursive`, `-m MAX_TOKENS`) |
| `synrag index -i PATH -o DIR` | Chunk, embed and save an index (`-c`, `-m`, `--model`) |
| `synrag retrieve -i DIR -q QUERY` | Two-stage retrieval, print the top `-k` passages |
| `synrag query -i DIR -q QUERY` | Retrieve and build a token-budgeted context (`-m MAX_CONTEXT_TOKENS`) |

```bash
synrag index    -i ./data/documents -o ./indexes/my_index
synrag retrieve -i ./indexes/my_index -q "What are the key findings?" -k 5
synrag query    -i ./indexes/my_index -q "What are the key findings?"
```

`query` produces the context you hand to a language model; it does not call one.

## Components

| Piece | Choices |
| --- | --- |
| Chunkers | `SentenceChunker`, `RecursiveCharacterChunker`, `LayoutAwareChunker` (needs `unstructured`) |
| Embeddings | Any sentence-transformers model; default `all-MiniLM-L6-v2` |
| Index | FAISS (CPU by default), per-level filtering, save and load |
| Retrieval | Two-stage (paragraph, then children; see [Status](#status)) or single-level |
| Context | Token-budgeted, with an optional diversity-aware selection |

## Status

Alpha (`Development Status :: 3 - Alpha`). What exists today and what does not:

| Area | State |
| --- | --- |
| Chunkers, embedder, FAISS index, retriever, context builder | Implemented and working end to end (`examples/quickstart.py` runs and returns relevant passages) |
| Multi-level tree (sections, sentence children under paragraphs) | **Not yet**: chunks hang directly off the document root, so stage B has nothing to rerank and retrieval behaves like paragraph-level search |
| `synrag` CLI: `ingest`, `index`, `retrieve`, `query` | Implemented |
| Unit tests | 15 pass; they cover chunking only. Retrieval, indexing and the embedder have no tests |
| REST service (FastAPI) | Not implemented: `syntax_aware_rag/api` is an empty package |
| Evaluation harness (needle-in-a-haystack, MRR, nDCG) | Not implemented: `syntax_aware_rag/eval` is an empty package |
| Benchmark results | **None published.** An earlier version of this README listed a results table; no code or data in the repository produces it, so it has been removed |
| Elasticsearch and Qdrant backends | Not implemented (only optional dependency extras exist) |
| Hybrid BM25 retrieval, YAML configuration, GPU Docker image | Not implemented |

Until the tree builder nests sentences under paragraphs and the evaluation harness lands, the
claim that hierarchical retrieval beats flat chunking is a design hypothesis, not a measured
result.

## Repository layout

```text
src/syntax_aware_rag/
├── chunking/     base interface, sentence / recursive / layout-aware chunkers, types
├── embedding/    HierarchicalEmbedder, DocumentTree and node types
├── index/        FAISS index with metadata and persistence
├── retrieve/     MultiGranularityRetriever
├── context/      ContextBuilder (token budget, diversity)
├── cli/          the `synrag` command
├── api/          placeholder (empty)
└── eval/         placeholder (empty)
examples/         quickstart.py
docker/           Dockerfile (CPU)
tests/            unit tests
```

## Development

```bash
pytest tests/unit          # unit tests
ruff check src/ tests/     # lint
mypy src/                  # type check
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and
[CHANGELOG.md](CHANGELOG.md).

## License

Apache License 2.0. See [LICENSE](LICENSE).

Copyright 2025 Mhd Ayham Jourman

## Citation

```bibtex
@software{syntax_aware_rag2025,
  author = {Jourman, Mhd Ayham},
  title = {Syntax-Aware-RAG: Advanced Retrieval-Augmented Generation with Hierarchical Indexing},
  year = {2025},
  url = {https://github.com/AyhamJo7/Syntax-Aware-RAG}
}
```
