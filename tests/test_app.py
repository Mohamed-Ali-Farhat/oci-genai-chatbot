"""UI tests using Streamlit's AppTest. No cloud calls are made."""

from __future__ import annotations

from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from conftest import ROOT
from oci_client import ChatReply

APP = str(ROOT / "app.py")


def run_app() -> AppTest:
    st.cache_resource.clear()  # each test gets a fresh backend for its own env
    return AppTest.from_file(APP, default_timeout=60).run()


def test_config_error_is_shown_when_oci_mode_is_forced(monkeypatch):
    monkeypatch.setenv("APP_MODE", "oci")
    at = run_app()
    assert not at.exception
    assert "OCI_COMPARTMENT_ID" in at.error[0].value


def test_demo_mode_rag_round_trip():
    at = run_app()
    assert not at.exception
    assert "Demo mode" in at.warning[0].value
    assert len(at.sidebar.slider) == 3  # temperature, max tokens, top-k

    at.sidebar.button[0].click().run()  # "Load samples"
    assert not at.exception
    assert any("chunks" in c.value for c in at.sidebar.caption)

    at.sidebar.toggle[0].set_value(True)
    at.chat_input[0].set_value("How many days of paid annual leave do I get?").run()
    assert not at.exception
    answer = at.chat_message[1].markdown[0].value
    assert "25 days" in answer
    assert at.chat_message[1].expander, "sources should be listed under the answer"


def test_oci_mode_chat_round_trip(monkeypatch, tmp_path):
    cfg = tmp_path / "config"
    cfg.write_text("[DEFAULT]\n")
    monkeypatch.setenv("APP_MODE", "oci")
    monkeypatch.setenv("OCI_COMPARTMENT_ID", "ocid1.compartment.oc1..test")
    monkeypatch.setenv("OCI_CONFIG_FILE", str(cfg))

    with patch("oci_client.OCIChatClient._build_client", return_value=object()), patch(
        "oci_client.OCIChatClient.chat",
        return_value=ChatReply("Hello from OCI!", "meta.llama-3.3-70b-instruct", 5, 4),
    ) as chat:
        at = run_app()
        assert not at.warning  # no demo banner
        at.chat_input[0].set_value("Hi").run()

    assert not at.exception
    assert [m.markdown[0].value for m in at.chat_message] == ["Hi", "Hello from OCI!"]
    assert chat.call_args.kwargs["temperature"] == 0.7
    assert chat.call_args.kwargs["hits"] == []
