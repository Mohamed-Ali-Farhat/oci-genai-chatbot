"""Index documents into the RAG knowledge base from the command line.

Usage:
    python ingest.py data/sample_docs          # a folder (PDF, TXT, MD)
    python ingest.py report.pdf notes.md       # individual files
    python ingest.py --clear                   # empty the index
    python ingest.py --query "remote work"     # test retrieval
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from config import ConfigError, load_settings
from oci_client import ChatbotError, create_backend
from rag import SUPPORTED_EXTENSIONS, DocumentError, KnowledgeBase


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", type=Path, help="files or folders to index")
    parser.add_argument("--clear", action="store_true", help="remove everything from the index first")
    parser.add_argument("--query", help="run a test search after indexing")
    parser.add_argument("-k", type=int, default=4, help="results for --query (default 4)")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        backend = create_backend(settings)
    except (ConfigError, ChatbotError) as exc:
        print(f"Configuration problem: {exc}", file=sys.stderr)
        return 2

    mode = "demo (offline)" if backend.is_demo else f"OCI {settings.region}"
    print(f"Backend: {mode} | embedding model: {backend.embed_model_id}")
    kb = KnowledgeBase(backend, settings.vector_store_dir, settings.chunk_size, settings.chunk_overlap)

    if args.clear:
        kb.clear()
        print("Index cleared.")

    files: list[Path] = []
    for path in args.paths:
        if path.is_dir():
            files += sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED_EXTENSIONS)
        elif path.is_file():
            files.append(path)
        else:
            print(f"Skipping {path}: not found", file=sys.stderr)

    failed = 0
    for path in files:
        try:
            n = kb.add_document(path.name, path.read_bytes())
            print(f"  + {path.name}: {n} chunks")
        except (DocumentError, ChatbotError, ValueError) as exc:
            failed += 1
            print(f"  ! {path.name}: {exc}", file=sys.stderr)

    print(f"Index: {len(kb)} chunks from {len(kb.sources)} document(s) -> {kb.directory}")

    if args.query:
        try:
            hits = kb.search(args.query, k=args.k)
        except ChatbotError as exc:
            print(f"Search failed: {exc}", file=sys.stderr)
            return 1
        for i, hit in enumerate(hits, 1):
            preview = hit.chunk.text[:160].replace("\n", " ")
            print(f"[{i}] {hit.score:.3f}  {hit.chunk.label}\n    {preview}...")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
