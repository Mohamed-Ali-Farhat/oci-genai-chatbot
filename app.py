"""Streamlit chat UI for OCI Generative AI with RAG.  Run with:  streamlit run app.py"""

from __future__ import annotations

import re

import streamlit as st

from config import PROJECT_DIR, ConfigError, load_settings
from oci_client import ChatbotError, create_backend
from rag import SUPPORTED_EXTENSIONS, DocumentError, KnowledgeBase

SAMPLE_DOCS_DIR = PROJECT_DIR / "data" / "sample_docs"

st.set_page_config(page_title="OCI GenAI Chatbot", page_icon="💬", layout="centered")


def plain_preview(text: str, limit: int = 500) -> str:
    """One-line preview with Markdown syntax neutralised, so document headings,
    links, underscores or `$` signs are shown as text instead of being rendered."""
    text = re.sub(r"(?m)^\s*#+\s*", "", text)
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0] + " …"
    return re.sub(r"([\\`*_{}\[\]()<>#+!|$~-])", r"\\\1", text)


@st.cache_resource(show_spinner=False)
def get_backend_and_kb():
    settings = load_settings()
    backend = create_backend(settings)
    kb = KnowledgeBase(backend, settings.vector_store_dir, settings.chunk_size, settings.chunk_overlap)
    return settings, backend, kb


# --------------------------------------------------------------------- setup
try:
    settings, backend, kb = get_backend_and_kb()
except (ConfigError, ChatbotError) as exc:
    st.title("💬 OCI GenAI Chatbot")
    st.error(f"**Configuration problem:** {exc}")
    st.info("See the *OCI setup* section of the README, then restart the app.")
    st.stop()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("indexed_uploads", set())


def index_files(files: list[tuple[str, bytes]]) -> None:
    for name, data in files:
        try:
            with st.spinner(f"Indexing {name}…"):
                n = kb.add_document(name, data)
            st.toast(f"Indexed {name}: {n} chunks", icon="✅")
        except (DocumentError, ChatbotError, ValueError) as exc:
            st.sidebar.error(str(exc))


# --------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    system_prompt = st.text_area(
        "System prompt",
        value=settings.system_prompt,
        height=120,
        help="Instructions that shape the assistant's behaviour for the whole conversation.",
    )
    temperature = st.slider(
        "Temperature", 0.0, 1.0, 0.7, 0.05,
        help="Lower = more focused and deterministic. Higher = more creative.",
    )
    max_tokens = st.slider(
        "Max tokens", 64, 4000, 1024, 64,
        help="Upper limit on the length of each answer.",
    )

    st.divider()
    st.header("📚 Knowledge base (RAG)")
    use_rag = st.toggle(
        "Answer from my documents",
        value=len(kb) > 0,
        help="Retrieve the most relevant passages and give them to the model as context.",
    )
    top_k = st.slider("Passages per question (top-k)", 1, 10, settings.top_k)

    uploads = st.file_uploader(
        "Add documents",
        type=[e.lstrip(".") for e in sorted(SUPPORTED_EXTENSIONS)],
        accept_multiple_files=True,
    )
    new_files = [f for f in uploads or [] if (f.name, f.size) not in st.session_state.indexed_uploads]
    if new_files:
        index_files([(f.name, f.getvalue()) for f in new_files])
        st.session_state.indexed_uploads |= {(f.name, f.size) for f in new_files}

    col1, col2 = st.columns(2)
    if col1.button("Load samples", use_container_width=True, disabled=not SAMPLE_DOCS_DIR.is_dir()):
        index_files([(p.name, p.read_bytes()) for p in sorted(SAMPLE_DOCS_DIR.iterdir())
                     if p.suffix.lower() in SUPPORTED_EXTENSIONS])
        st.rerun()
    if col2.button("Clear index", use_container_width=True, disabled=not len(kb)):
        kb.clear()
        st.session_state.indexed_uploads = set()
        st.rerun()

    if kb.sources:
        st.caption(f"**{len(kb)} chunks** from {len(kb.sources)} document(s):")
        for name, count in kb.sources.items():
            c1, c2 = st.columns([6, 1], vertical_alignment="center")
            c1.caption(f"📄 {plain_preview(name, 80)} · {count} chunks")
            if c2.button("✕", key=f"rm-{name}", help=f"Remove {name}"):
                kb.remove_document(name)
                st.rerun()
    else:
        st.caption("No documents indexed yet.")

    st.divider()
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.caption(
        f"**Mode:** {'🧪 Demo (offline)' if backend.is_demo else '☁️ OCI Generative AI'}  \n"
        f"**Chat model:** `{settings.model_id if not backend.is_demo else 'demo'}`  \n"
        f"**Embedding model:** `{backend.embed_model_id}`  \n"
        f"**Region:** `{settings.region}` · **Format:** `{settings.api_format}`"
    )

# --------------------------------------------------------------------- chat
st.title("💬 OCI GenAI Chatbot")
st.caption("Chat with Oracle Cloud Infrastructure Generative AI, grounded in your own documents (RAG)")
if backend.is_demo:
    st.warning(
        f"**Demo mode:** OCI is not configured, so no language model is called. "
        f"Retrieval still works. Reason: {settings.demo_reason}",
        icon="🧪",
    )


def render_sources(sources: list[dict]) -> None:
    with st.expander(f"📎 Sources ({len(sources)})"):
        for i, s in enumerate(sources, 1):
            st.markdown(f"**[{i}] {plain_preview(s['label'], 200)}** · similarity {s['score']:.2f}")
            st.caption(plain_preview(s["text"]))


for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

if prompt := st.chat_input("Ask me anything…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            hits = []
            if use_rag and len(kb):
                with st.spinner("Searching your documents…"):
                    hits = kb.search(prompt, k=top_k)
            with st.spinner("Thinking…"):
                history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
                reply = backend.chat(
                    history,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    hits=hits,
                )
        except ChatbotError as exc:
            # Drop the unanswered turn so the user can retry cleanly.
            st.session_state.messages.pop()
            st.error(str(exc))
            st.stop()

        sources = [
            {"label": h.chunk.label, "score": h.score, "text": h.chunk.text} for h in hits
        ]
        st.markdown(reply.text)
        if sources:
            render_sources(sources)
        if reply.prompt_tokens is not None:
            st.caption(f"Tokens: {reply.prompt_tokens} in / {reply.completion_tokens} out")

    st.session_state.messages.append({"role": "assistant", "content": reply.text, "sources": sources})
