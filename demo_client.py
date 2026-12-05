"""Offline demo backend: lets you run and explore the app without an OCI account.

* Embeddings use a deterministic hashing vectorizer (word unigrams + bigrams), so
  document retrieval genuinely works offline.
* Chat does not call any language model. With RAG on, it answers extractively by
  quoting the most relevant sentences from the retrieved passages. Without RAG, it
  explains how to connect OCI Generative AI.
"""

from __future__ import annotations

import hashlib
import re
from typing import Iterable, Sequence

import numpy as np

from config import Settings
from oci_client import ChatMessage, ChatReply, validate_history
from rag import Hit

DEMO_EMBED_DIM = 1024
DEMO_EMBED_MODEL_ID = "demo-hashing-v1"

_STOPWORDS = set(
    """a an and are as at be by can do does for from has have how i in is it its of on or
    that the this to was what when where which who why will with you your""".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if len(t) > 1 and t not in _STOPWORDS]


def _hash_embed(text: str) -> np.ndarray:
    vec = np.zeros(DEMO_EMBED_DIM, dtype=np.float32)
    toks = _tokens(text)
    for feature in toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        vec[h % DEMO_EMBED_DIM] += 1.0 if (h >> 63) & 1 else -1.0
    vec = np.sign(vec) * np.log1p(np.abs(vec))  # sublinear term frequency
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


class DemoClient:
    """Same interface as OCIChatClient, but fully offline."""

    is_demo = True
    embed_model_id = DEMO_EMBED_MODEL_ID

    def __init__(self, settings: Settings):
        self.settings = settings

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return np.vstack([_hash_embed(t) for t in texts]) if texts else np.zeros((0, DEMO_EMBED_DIM))

    def embed_query(self, text: str) -> np.ndarray:
        return _hash_embed(text)

    def chat(
        self,
        history: Iterable[ChatMessage],
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        hits: Sequence[Hit] = (),
    ) -> ChatReply:
        history = list(history)
        validate_history(history)
        question = history[-1]["content"]

        if hits:
            text = self._extractive_answer(question, hits)
        else:
            text = (
                "🧪 **Demo mode.** No language model was called, because OCI Generative AI "
                f"is not configured ({self.settings.demo_reason}).\n\n"
                "To get real answers, fill in `.env` (see the README) and restart the app.\n\n"
                "Retrieval works offline, though: upload a document (or load the samples), "
                "turn on **Answer from my documents**, and ask about it."
            )
        return ChatReply(text=text, model_id="demo")

    @staticmethod
    def _extractive_answer(question: str, hits: Sequence[Hit], max_sentences: int = 3) -> str:
        q = set(_tokens(question))
        scored: list[tuple[float, int, str]] = []
        for n, hit in enumerate(hits, 1):
            for sentence in re.split(r"(?<=[.!?])\s+|\n+", hit.chunk.text):
                sentence = sentence.strip(" -*#\t")
                if len(sentence) < 20:
                    continue
                overlap = len(q & set(_tokens(sentence)))
                if overlap:
                    scored.append((overlap + hit.score, n, sentence))

        header = "🧪 **Demo mode** (no language model called). Most relevant passages from your documents:\n\n"
        if not scored:
            return header + "\n".join(
                f"- {h.chunk.text[:220].strip()}… [{n}]" for n, h in enumerate(hits[:2], 1)
            )
        best = sorted(scored, key=lambda s: -s[0])[:max_sentences]
        return header + "\n".join(f"- {s} [{n}]" for _, n, s in best)
