"""Unit tests for FAISSIndex (no embedding model needed: vectors are hand-made)."""

import numpy as np
import pytest

from syntax_aware_rag.embedding.types import DocumentNode, DocumentTree, NodeLevel
from syntax_aware_rag.index import FAISSIndex


def make_tree(doc_id: str, nodes: list[tuple[str, NodeLevel, list[float]]]) -> DocumentTree:
    """Build a tree whose nodes carry the given 2-d embeddings."""
    tree = DocumentTree(doc_id=doc_id, root_id=nodes[0][0], metadata={})
    for node_id, level, vector in nodes:
        tree.add_node(
            DocumentNode(
                node_id=node_id,
                text=f"text of {node_id}",
                level=level,
                embedding=np.array(vector, dtype=np.float32),
            )
        )
    return tree


QUERY = np.array([1.0, 0.0], dtype=np.float32)


def test_search_returns_nearest_first():
    index = FAISSIndex()
    index.add_documents(
        [
            make_tree(
                "d",
                [
                    ("far", NodeLevel.PARAGRAPH, [0.0, 1.0]),
                    ("near", NodeLevel.PARAGRAPH, [1.0, 0.1]),
                ],
            )
        ]
    )

    results = index.search(QUERY, top_k=2)

    assert [meta["node_id"] for _, meta in results] == ["near", "far"]
    assert results[0][0] > results[1][0]


def test_level_filter_returns_only_that_level():
    index = FAISSIndex()
    index.add_documents(
        [
            make_tree(
                "d",
                [
                    ("para", NodeLevel.PARAGRAPH, [1.0, 0.0]),
                    ("sent", NodeLevel.SENTENCE, [1.0, 0.05]),
                ],
            )
        ]
    )

    results = index.search(QUERY, top_k=5, level_filter=NodeLevel.PARAGRAPH)

    assert [meta["node_id"] for _, meta in results] == ["para"]


def test_level_filter_finds_a_level_ranked_below_many_closer_nodes():
    # Regression: search() fetched only top_k * 5 nearest nodes of any level and
    # filtered afterwards, so a paragraph ranked below 5 closer sentences was lost.
    nodes = [("para", NodeLevel.PARAGRAPH, [0.0, 1.0])]
    nodes += [(f"s{i}", NodeLevel.SENTENCE, [1.0, 0.01 * i]) for i in range(20)]
    index = FAISSIndex()
    index.add_documents([make_tree("d", nodes)])

    results = index.search(QUERY, top_k=1, level_filter=NodeLevel.PARAGRAPH)

    assert [meta["node_id"] for _, meta in results] == ["para"]


def test_search_on_empty_index_returns_nothing():
    assert FAISSIndex(dimension=2).search(QUERY) == []


def test_add_documents_without_embeddings_raises():
    tree = DocumentTree(doc_id="d", root_id="r", metadata={})
    tree.add_node(DocumentNode(node_id="r", text="no vector", level=NodeLevel.DOCUMENT))

    with pytest.raises(ValueError, match="No embeddings"):
        FAISSIndex().add_documents([tree])


def test_size_counts_indexed_nodes():
    index = FAISSIndex()
    index.add_documents(
        [
            make_tree(
                "d",
                [
                    ("a", NodeLevel.PARAGRAPH, [1.0, 0.0]),
                    ("b", NodeLevel.PARAGRAPH, [0.0, 1.0]),
                ],
            )
        ]
    )

    assert index.size == 2


def test_save_and_load_round_trip(tmp_path):
    original = FAISSIndex()
    original.add_documents(
        [
            make_tree(
                "d",
                [
                    ("near", NodeLevel.PARAGRAPH, [1.0, 0.1]),
                    ("far", NodeLevel.PARAGRAPH, [0.0, 1.0]),
                ],
            )
        ]
    )
    original.save(tmp_path)

    restored = FAISSIndex()
    restored.load(tmp_path)

    assert restored.size == 2
    assert restored.get_node("d", "near") is not None
    best = restored.search(QUERY, top_k=1)[0][1]
    assert best["node_id"] == "near"
