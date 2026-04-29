import pytest
from pathlib import Path
from ingestion.loader import DocumentLoader, Document
from ingestion.chunker import SemanticChunker, Chunk


class TestDocumentLoader:
    def test_load_txt_file(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("Hello world. This is a test document.")
        loader = DocumentLoader()
        docs = loader.load(f)
        assert len(docs) > 0
        assert isinstance(docs[0], Document)
        assert "Hello world" in docs[0].content

    def test_load_unsupported_raises(self, tmp_path):
        f = tmp_path / "test.csv"
        f.write_text("a,b,c")
        loader = DocumentLoader()
        with pytest.raises(ValueError):
            loader.load(f)

    def test_load_missing_file_raises(self):
        loader = DocumentLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("nonexistent.txt")

    def test_load_directory(self, tmp_path):
        (tmp_path / "a.txt").write_text("Document A content.")
        (tmp_path / "b.txt").write_text("Document B content.")
        loader = DocumentLoader()
        docs = loader.load_directory(tmp_path)
        assert len(docs) == 2


class TestSemanticChunker:
    def test_chunk_returns_chunks(self):
        docs = [Document(content="Sentence one. Sentence two. Sentence three.", source="test.txt")]
        chunker = SemanticChunker(target_tokens=10, overlap_tokens=2)
        chunks = chunker.chunk(docs)
        assert len(chunks) > 0
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_ids_are_unique(self):
        docs = [Document(content=" ".join(["word"] * 200), source="test.txt")]
        chunker = SemanticChunker(target_tokens=30)
        chunks = chunker.chunk(docs)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_preserves_source(self):
        docs = [Document(content="Some content here.", source="my_doc.txt")]
        chunker = SemanticChunker()
        chunks = chunker.chunk(docs)
        assert all(c.source == "my_doc.txt" for c in chunks)

    def test_oversized_unbroken_text_is_hard_split(self):
        """A 'sentence' with no punctuation (PDF table, dense block) must be hard-split,
        not emitted as a single oversized chunk that overflows downstream LLM context."""
        long_block = " ".join(["word"] * 2000)  # no .!? — single 'sentence' to the regex
        docs = [Document(content=long_block, source="dense.pdf")]
        chunker = SemanticChunker(target_tokens=400, overlap_tokens=50)
        chunks = chunker.chunk(docs)
        assert len(chunks) > 1
        # After tightening to 1× target_tokens hard-split, the worst-case chunk is
        # one capped sentence (≤ target_tokens) plus carry-over overlap.
        max_allowed = chunker.target_tokens + chunker.overlap_tokens
        for c in chunks:
            est = max(1, int(len(c.text.split()) / 0.75))
            assert est <= max_allowed, f"chunk has {est} tokens, exceeds {max_allowed}"
