import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Keep tests hermetic: offline demo backend and a throwaway vector store,
    regardless of any local .env file."""
    monkeypatch.setenv("APP_MODE", "demo")
    monkeypatch.setenv("OCI_COMPARTMENT_ID", "")
    monkeypatch.setenv("VECTOR_STORE_DIR", str(tmp_path / "vs"))
    for var in ("OCI_GENAI_MODEL_ID", "OCI_EMBED_MODEL_ID", "OCI_REGION", "SYSTEM_PROMPT",
                "RAG_CHUNK_SIZE", "RAG_CHUNK_OVERLAP", "RAG_TOP_K"):
        monkeypatch.delenv(var, raising=False)
