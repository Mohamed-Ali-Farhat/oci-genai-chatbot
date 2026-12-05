"""Streamlit chat UI for OCI Generative AI.  Run with:  streamlit run app.py"""

from __future__ import annotations

import streamlit as st

from config import ConfigError, load_settings
from oci_client import ChatbotError, OCIChatClient

st.set_page_config(page_title="OCI GenAI Chatbot", page_icon="💬", layout="centered")


@st.cache_resource(show_spinner=False)
def get_client() -> OCIChatClient:
    return OCIChatClient(load_settings())


# --------------------------------------------------------------------- setup
try:
    client = get_client()
except (ConfigError, ChatbotError) as exc:
    st.title("💬 OCI GenAI Chatbot")
    st.error(f"**Configuration problem:** {exc}")
    st.info("See the *OCI setup* section of the README, then restart the app.")
    st.stop()

settings = client.settings

if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    system_prompt = st.text_area(
        "System prompt",
        value=settings.system_prompt,
        height=140,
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
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        f"**Model:** `{settings.model_id}`  \n"
        f"**Region:** `{settings.region}`  \n"
        f"**API format:** `{settings.api_format}`  \n"
        f"**Profile:** `{settings.oci_profile}`"
    )

# --------------------------------------------------------------------- chat
st.title("💬 OCI GenAI Chatbot")
st.caption("Powered by Oracle Cloud Infrastructure Generative AI")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask me anything…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                reply = client.chat(
                    st.session_state.messages,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except ChatbotError as exc:
                # Drop the unanswered turn so the user can retry cleanly.
                st.session_state.messages.pop()
                st.error(str(exc))
                st.stop()
        st.markdown(reply.text)
        if reply.prompt_tokens is not None:
            st.caption(f"Tokens: {reply.prompt_tokens} in / {reply.completion_tokens} out")

    st.session_state.messages.append({"role": "assistant", "content": reply.text})
