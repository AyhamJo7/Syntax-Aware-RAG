"""Unit tests for HierarchicalEmbedder.build_tree_from_chunks (no embedding model is loaded)."""

from syntax_aware_rag.chunking.types import Chunk, ChunkType
from syntax_aware_rag.embedding import HierarchicalEmbedder


def chunk(text: str, start: int, end: int, kind: ChunkType, **extra) -> Chunk:
    return Chunk(text=text, start=start, end=end, chunk_type=kind, **extra)


def build(chunks):
    return HierarchicalEmbedder(model_name="unused").build_tree_from_chunks(chunks, doc_id="d")


def node_for(tree, text):
    return next(n for n in tree.nodes.values() if n.text == text)


def test_sentences_are_nested_under_their_enclosing_paragraph():
    # Regression: every chunk used to be attached directly to the document root, so a
    # paragraph never had sentence children and the retriever's second stage had
    # nothing to rank.
    tree = build(
        [
            chunk("para", 0, 100, ChunkType.PARAGRAPH),
            chunk("sent a", 0, 40, ChunkType.SENTENCE),
            chunk("sent b", 41, 100, ChunkType.SENTENCE),
        ]
    )

    para = node_for(tree, "para")
    assert [tree.nodes[c].text for c in para.children] == ["sent a", "sent b"]
    assert node_for(tree, "sent a").parent_id == para.node_id
    assert para.parent_id == tree.root_id


def test_three_levels_nest_section_paragraph_sentence():
    tree = build(
        [
            chunk("section", 0, 300, ChunkType.SECTION),
            chunk("para one", 0, 100, ChunkType.PARAGRAPH),
            chunk("para two", 101, 300, ChunkType.PARAGRAPH),
            chunk("sentence in two", 120, 200, ChunkType.SENTENCE),
        ]
    )

    section = node_for(tree, "section")
    para_two = node_for(tree, "para two")
    assert node_for(tree, "para one").parent_id == section.node_id
    assert para_two.parent_id == section.node_id
    assert node_for(tree, "sentence in two").parent_id == para_two.node_id
    assert section.parent_id == tree.root_id


def test_only_top_level_nodes_hang_off_the_root():
    tree = build(
        [
            chunk("para", 0, 100, ChunkType.PARAGRAPH),
            chunk("sent", 0, 50, ChunkType.SENTENCE),
        ]
    )

    root = tree.nodes[tree.root_id]
    assert [tree.nodes[c].text for c in root.children] == ["para"]


def test_chunks_of_one_level_stay_flat_under_the_root():
    tree = build(
        [
            chunk("one", 0, 50, ChunkType.PARAGRAPH),
            chunk("two", 51, 100, ChunkType.PARAGRAPH),
        ]
    )

    root = tree.nodes[tree.root_id]
    assert sorted(tree.nodes[c].text for c in root.children) == ["one", "two"]


def test_explicit_parent_id_is_honoured():
    section = chunk("section", 0, 10, ChunkType.SECTION, chunk_id="sec")
    orphan = chunk("far away", 500, 600, ChunkType.PARAGRAPH, parent_id="sec")

    tree = build([section, orphan])

    assert node_for(tree, "far away").parent_id == node_for(tree, "section").node_id
