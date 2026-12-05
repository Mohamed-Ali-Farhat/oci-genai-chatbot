"""Tests for document loading, chunking, the vector store and the demo backend."""

from __future__ import annotations

import numpy as np
import pytest

from config import ConfigError, load_settings
from conftest import ROOT
from demo_client import DemoClient
from rag import (
    Chunk,
    DocumentError,
    Hit,
    KnowledgeBase,
    VectorStore,
    build_rag_system_prompt,
    chunk_text,
    read_document,
)

SAMPLES = ROOT / "data" / "sample_docs"


# ---------------------------------------------------------------- chunking
def test_chunks_respect_size_and_keep_all_words():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(20))
    chunks = chunk_text(text, size=500, overlap=80)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)
    for i in range(20):
        assert any(f"Paragraph {i}." in c for c in chunks)


def test_very_long_paragraph_is_split_without_looping():
    text = "x" * 5000 + " " + "y " * 3000
    for overlap in (0, 100, 499):
        chunks = chunk_text(text, size=500, overlap=overlap)
        assert chunks and all(len(c) <= 500 for c in chunks)


def test_short_text_is_one_chunk():
    assert chunk_text("Hello world.", 1000, 150) == ["Hello world."]


# ---------------------------------------------------------------- loading
def test_read_markdown_and_reject_unknown_types():
    pages = read_document("a.md", b"# Title\n\nSome text")
    assert pages == [("# Title\n\nSome text", None)]
    with pytest.raises(DocumentError):
        read_document("a.docx", b"data")
    with pytest.raises(DocumentError):
        read_document("empty.txt", b"   ")


def _tiny_pdf(text: str) -> bytes:
    """Build a minimal one-page PDF containing `text`."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def test_read_pdf_with_page_numbers():
    pages = read_document("doc.pdf", _tiny_pdf("Oracle Cloud RAG test"))
    assert len(pages) == 1
    text, page = pages[0]
    assert "Oracle Cloud RAG test" in text and page == 1


def test_corrupt_pdf_raises_document_error():
    with pytest.raises(DocumentError):
        read_document("bad.pdf", b"not a pdf")


# ---------------------------------------------------------------- vector store
def test_vector_store_search_and_persistence(tmp_path):
    store = VectorStore("model-a")
    chunks = [Chunk(str(i), f"doc{i}.md", None, f"text {i}") for i in range(3)]
    store.add(chunks, np.eye(3, dtype=np.float32))

    hits = store.search(np.array([0.1, 0.9, 0.0]), k=2)
    assert [h.chunk.id for h in hits] == ["1", "0"]
    assert hits[0].score > hits[1].score

    store.save(tmp_path)
    assert len(VectorStore.load(tmp_path, "model-a")) == 3
    assert len(VectorStore.load(tmp_path, "model-b")) == 0  # other model: ignored

    assert store.remove_source("doc1.md") == 1
    assert [c.id for c in store.chunks] == ["0", "2"]


def test_vector_store_rejects_dimension_change():
    store = VectorStore("m")
    store.add([Chunk("a", "a", None, "a")], np.ones((1, 4)))
    with pytest.raises(ValueError, match="dimension"):
        store.add([Chunk("b", "b", None, "b")], np.ones((1, 8)))


# ---------------------------------------------------------------- end-to-end retrieval (offline)
def _demo_kb(tmp_path) -> KnowledgeBase:
    settings = load_settings()
    assert settings.demo
    return KnowledgeBase(DemoClient(settings), tmp_path, chunk_size=600, chunk_overlap=100)


def test_knowledge_base_retrieves_relevant_sample_passages(tmp_path):
    kb = _demo_kb(tmp_path)
    added = kb.add_paths(sorted(SAMPLES.iterdir()))
    assert set(added) == {"northwind_labs_handbook.md", "oci_genai_quick_reference.md"}

    hits = kb.search("How many days can I work remotely per week?", k=2)
    assert hits[0].chunk.source == "northwind_labs_handbook.md"
    assert "three days per week" in hits[0].chunk.text

    hits = kb.search("Which embedding model and how many dimensions?", k=2)
    assert hits[0].chunk.source == "oci_genai_quick_reference.md"

    # Re-indexing the same file replaces it instead of duplicating it.
    before = len(kb)
    kb.add_paths([SAMPLES / "northwind_labs_handbook.md"])
    assert len(kb) == before

    # Index survives a restart.
    assert len(_demo_kb(tmp_path)) == before


def test_demo_chat_answers_from_retrieved_passages(tmp_path):
    kb = _demo_kb(tmp_path)
    kb.add_paths([SAMPLES / "northwind_labs_handbook.md"])
    question = "What is the home-office allowance?"
    hits = kb.search(question, k=3)
    reply = kb.embedder.chat([{"role": "user", "content": question}], hits=hits)
    assert "Demo mode" in reply.text
    assert "400 EUR" in reply.text and "[1]" in reply.text


def test_rag_prompt_numbers_sources():
    hits = [Hit(Chunk("a", "x.pdf", 2, "alpha"), 0.8), Hit(Chunk("b", "y.md", None, "beta"), 0.5)]
    prompt = build_rag_system_prompt("Base.", hits)
    assert prompt.startswith("Base.")
    assert "[1] (source: x.pdf, page 2)\nalpha" in prompt
    assert "[2] (source: y.md)\nbeta" in prompt


# ---------------------------------------------------------------- config
def test_app_mode_oci_requires_configuration(monkeypatch):
    monkeypatch.setenv("APP_MODE", "oci")
    with pytest.raises(ConfigError, match="OCI_COMPARTMENT_ID"):
        load_settings()


def test_auto_mode_falls_back_to_demo_with_reason(monkeypatch):
    monkeypatch.setenv("APP_MODE", "auto")
    settings = load_settings()
    assert settings.demo and "OCI_COMPARTMENT_ID" in settings.demo_reason


def test_auto_mode_uses_oci_when_configured(monkeypatch, tmp_path):
    cfg = tmp_path / "config"
    cfg.write_text("[DEFAULT]\n")
    monkeypatch.setenv("APP_MODE", "auto")
    monkeypatch.setenv("OCI_COMPARTMENT_ID", "ocid1.compartment.oc1..x")
    monkeypatch.setenv("OCI_CONFIG_FILE", str(cfg))
    monkeypatch.setenv("OCI_REGION", "eu-frankfurt-1")
    settings = load_settings()
    assert not settings.demo
    assert settings.endpoint == "https://inference.generativeai.eu-frankfurt-1.oci.oraclecloud.com"
