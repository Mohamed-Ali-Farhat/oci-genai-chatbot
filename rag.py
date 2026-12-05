"""Retrieval-augmented generation (RAG): load documents, chunk, embed, store and search.

The vector store is a small, dependency-free NumPy index persisted to disk
(``vectors.npy`` + ``chunks.json``). Embeddings come from the active backend:
OCI Generative AI (``cohere.embed-v4.0``) or the offline demo embedder.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Protocol, Sequence

import numpy as np

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


class Embedder(Protocol):
    embed_model_id: str

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class DocumentError(ValueError):
    """Raised when a document cannot be read."""


@dataclass
class Chunk:
    id: str
    source: str
    page: int | None
    text: str

    @property
    def label(self) -> str:
        return f"{self.source}, page {self.page}" if self.page else self.source


@dataclass
class Hit:
    chunk: Chunk
    score: float


# --------------------------------------------------------------------------- loading
def read_document(name: str, data: bytes) -> list[tuple[str, int | None]]:
    """Return ``(text, page_number)`` pairs. Page is None for plain-text files."""
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise DocumentError(f"Unsupported file type '{ext}'. Use PDF, TXT or MD.")
    if ext == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            reader = PdfReader(io.BytesIO(data))
            pages = [(page.extract_text() or "", i) for i, page in enumerate(reader.pages, 1)]
        except (PdfReadError, ValueError, KeyError) as exc:
            raise DocumentError(f"Could not read PDF '{name}': {exc}") from exc
    else:
        pages = [(data.decode("utf-8", errors="replace"), None)]

    pages = [(text, page) for text, page in pages if text.strip()]
    if not pages:
        raise DocumentError(
            f"No text found in '{name}'. Scanned PDFs need OCR before they can be indexed."
        )
    return pages


def chunk_text(text: str, size: int = 1000, overlap: int = 150) -> list[str]:
    """Split text into chunks of about ``size`` characters, keeping paragraphs together
    when possible and overlapping consecutive chunks by about ``overlap`` characters."""
    paragraphs = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    paragraphs = [p for p in paragraphs if p]

    # Break paragraphs that are longer than one chunk into word-aligned windows.
    pieces: list[str] = []
    for para in paragraphs:
        while len(para) > size:
            cut = para.rfind(" ", 0, size)
            cut = cut if cut > size // 2 else size
            pieces.append(para[:cut].strip())
            # Step back by `overlap`, but always move forward by at least half the cut.
            start = max(cut - overlap, cut // 2)
            if start and para[start - 1] != " ":  # begin the next window on a word
                nxt = para.find(" ", start, cut)
                start = nxt + 1 if nxt != -1 else start
            para = para[start:].strip()
        if para:
            pieces.append(para)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            tail = tail[tail.find(" ") + 1 :] if " " in tail else tail
            current = f"{tail}\n\n{piece}".strip() if tail else piece
            if len(current) > size:  # overlap would overflow: start fresh
                current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def make_chunks(name: str, data: bytes, size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for text, page in read_document(name, data):
        for piece in chunk_text(text, size, overlap):
            digest = hashlib.sha1(f"{name}|{page}|{piece}".encode()).hexdigest()[:12]
            chunks.append(Chunk(id=digest, source=name, page=page, text=piece))
    return chunks


# --------------------------------------------------------------------------- store
def _normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


class VectorStore:
    """In-memory cosine-similarity index with JSON + .npy persistence."""

    def __init__(self, embed_model_id: str):
        self.embed_model_id = embed_model_id
        self.chunks: list[Chunk] = []
        self.vectors = np.zeros((0, 0), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    @property
    def sources(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self.chunks:
            counts[c.source] = counts.get(c.source, 0) + 1
        return counts

    def add(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        vectors = _normalize(vectors)
        if len(self.chunks) and vectors.shape[1] != self.vectors.shape[1]:
            raise ValueError(
                f"Embedding dimension changed ({self.vectors.shape[1]} -> {vectors.shape[1]}). "
                "Clear the index and re-ingest your documents."
            )
        self.chunks.extend(chunks)
        self.vectors = vectors if not len(self.vectors) else np.vstack([self.vectors, vectors])

    def remove_source(self, source: str) -> int:
        keep = [i for i, c in enumerate(self.chunks) if c.source != source]
        removed = len(self.chunks) - len(keep)
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if keep else np.zeros((0, 0), dtype=np.float32)
        return removed

    def search(self, query_vector: np.ndarray, k: int = 4, min_score: float = 0.0) -> list[Hit]:
        if not self.chunks:
            return []
        scores = self.vectors @ _normalize(query_vector)[0]
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i])) for i in top if scores[i] > min_score]

    # ---- persistence
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self.vectors)
        meta = {
            "embed_model_id": self.embed_model_id,
            "chunks": [asdict(c) for c in self.chunks],
        }
        (directory / "chunks.json").write_text(json.dumps(meta, ensure_ascii=False), "utf-8")

    @classmethod
    def load(cls, directory: Path, embed_model_id: str) -> "VectorStore":
        """Load a saved index. An index built with another embedding model is ignored,
        because vectors from different models are not comparable."""
        store = cls(embed_model_id)
        meta_file, vec_file = directory / "chunks.json", directory / "vectors.npy"
        if not (meta_file.is_file() and vec_file.is_file()):
            return store
        try:
            meta = json.loads(meta_file.read_text("utf-8"))
            if meta.get("embed_model_id") != embed_model_id:
                return store
            chunks = [Chunk(**c) for c in meta["chunks"]]
            vectors = np.load(vec_file)
        except (OSError, ValueError, KeyError, TypeError):
            return store  # corrupt index: start fresh rather than crash
        if len(chunks) == len(vectors):
            store.chunks, store.vectors = chunks, vectors.astype(np.float32)
        return store


# --------------------------------------------------------------------------- knowledge base
class KnowledgeBase:
    """Ties documents, an embedder and a persistent vector store together."""

    def __init__(self, embedder: Embedder, directory: Path, chunk_size: int = 1000, chunk_overlap: int = 150):
        self.embedder = embedder
        # Keep one index per embedding model so switching models never mixes vectors.
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", embedder.embed_model_id)
        self.directory = Path(directory) / safe
        self.chunk_size, self.chunk_overlap = chunk_size, chunk_overlap
        self.store = VectorStore.load(self.directory, embedder.embed_model_id)

    def __len__(self) -> int:
        return len(self.store)

    @property
    def sources(self) -> dict[str, int]:
        return self.store.sources

    def add_document(self, name: str, data: bytes) -> int:
        """Index one document (re-indexing replaces an older copy). Returns chunk count."""
        chunks = make_chunks(name, data, self.chunk_size, self.chunk_overlap)
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        self.store.remove_source(name)
        self.store.add(chunks, vectors)
        self.store.save(self.directory)
        return len(chunks)

    def add_paths(self, paths: Iterable[Path]) -> dict[str, int]:
        results = {}
        for path in paths:
            if path.suffix.lower() in SUPPORTED_EXTENSIONS:
                results[path.name] = self.add_document(path.name, path.read_bytes())
        return results

    def remove_document(self, name: str) -> None:
        self.store.remove_source(name)
        self.store.save(self.directory)

    def clear(self) -> None:
        self.store = VectorStore(self.embedder.embed_model_id)
        self.store.save(self.directory)

    def search(self, query: str, k: int = 4, min_score: float = 0.0) -> list[Hit]:
        if not len(self.store) or not query.strip():
            return []
        return self.store.search(self.embedder.embed_query(query), k, min_score)


# --------------------------------------------------------------------------- prompting
def build_rag_system_prompt(system_prompt: str, hits: Sequence[Hit]) -> str:
    """Append numbered context passages and grounding rules to the system prompt."""
    context = "\n\n".join(
        f"[{i}] (source: {h.chunk.label})\n{h.chunk.text}" for i, h in enumerate(hits, 1)
    )
    rules = (
        "Answer the user's question using the context passages below. "
        "Cite the passages you use with their number in square brackets, e.g. [1]. "
        "If the context does not contain the answer, say so plainly, then answer from "
        "general knowledge only if you are confident, and make clear which part is not "
        "from the documents."
    )
    base = system_prompt.strip()
    return f"{base}\n\n{rules}\n\n### Context\n{context}" if base else f"{rules}\n\n### Context\n{context}"
