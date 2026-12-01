"""Unit tests for MultiGranularityRetriever with a stub embedder (no model download)."""

import numpy as np

from syntax_aware_rag.embedding.types import DocumentNode, DocumentTree, NodeLevel
from syntax_aware_rag.index import FAISSIndex
from syntax_aware_rag.retrieve import MultiGranularityRetriever


class StubEmbedder:
    """Maps every query to the same vector, so scores depend only on the node vectors."""

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)


def node(node_id, level, vector, parent_id=None, children=None, text=None):
    return DocumentNode(
        node_id=node_id,
        text=text or f"text of {node_id}",
        level=level,
        embedding=np.array(vector, dtype=np.float32),
        parent_id=parent_id,
        children=children or [],
    )


def build_index() -> FAISSIndex:
    """doc d: p1 (children s1a close, s1b far), p2 (no children)."""
    tree = DocumentTree(doc_id="d", root_id="root", metadata={})
    for n in [
        node("root", NodeLevel.DOCUMENT, [0.5, 0.5]),
        node("p1", NodeLevel.PARAGRAPH, [1.0, 0.2], "root", ["s1a", "s1b"], "paragraph one"),
        node("p2", NodeLevel.PARAGRAPH, [0.8, 0.6], "root", [], "paragraph two"),
        node("s1a", NodeLevel.SENTENCE, [1.0, 0.0], "p1"),
        node("s1b", NodeLevel.SENTENCE, [0.0, 1.0], "p1"),
    ]:
        tree.add_node(n)
    index = FAISSIndex()
    index.add_documents([tree])
    return index


def make_retriever() -> MultiGranularityRetriever:
    return MultiGranularityRetriever(index=build_index(), embedder=StubEmbedder(), stage_b_top_k=5)


def test_two_stage_ranks_children_of_the_matching_paragraphs():
    results = make_retriever().retrieve("anything", top_k=5)

    ids = [r.node_id for r in results]
    assert ids[0] == "s1a"  # best child beats everything else
    assert "p2" in ids  # a paragraph with no children is returned as is
    assert ids.index("s1a") < ids.index("s1b")


def test_level_filter_runs_a_single_stage_search():
    results = make_retriever().retrieve("anything", top_k=5, level_filter=NodeLevel.SENTENCE)

    assert {r.level for r in results} == {"sentence"}
    assert results[0].node_id == "s1a"


def test_include_parent_attaches_the_parent_text():
    # Regression: retrieve_with_context looked for parent_id inside the result's
    # metadata dict, but parent_id is a node attribute, so parent_text was never added.
    results = make_retriever().retrieve_with_context("anything", top_k=5, include_parent=True)

    best = next(r for r in results if r["node_id"] == "s1a")
    assert best["parent_text"] == "paragraph one"
    assert best["parent_level"] == "paragraph"


def test_include_parent_false_adds_no_parent_text():
    results = make_retriever().retrieve_with_context("anything", top_k=5, include_parent=False)

    assert all("parent_text" not in r for r in results)
