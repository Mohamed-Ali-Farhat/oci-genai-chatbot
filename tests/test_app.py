"""UI tests using Streamlit's AppTest; OCI is mocked."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from oci_client import ChatReply

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_shows_config_error_without_compartment(monkeypatch):
    monkeypatch.setenv("OCI_COMPARTMENT_ID", "")
    at = AppTest.from_file(APP).run(timeout=30)
    assert not at.exception
    assert "OCI_COMPARTMENT_ID" in at.error[0].value


def test_chat_round_trip(monkeypatch, tmp_path):
    cfg = tmp_path / "config"
    cfg.write_text("[DEFAULT]\n")
    monkeypatch.setenv("OCI_COMPARTMENT_ID", "ocid1.compartment.oc1..test")
    monkeypatch.setenv("OCI_CONFIG_FILE", str(cfg))

    with patch("oci_client.OCIChatClient._build_client", return_value=object()), patch(
        "oci_client.OCIChatClient.chat",
        return_value=ChatReply("Hello from OCI!", "meta.llama-3.3-70b-instruct", 5, 4),
    ) as chat:
        at = AppTest.from_file(APP).run(timeout=30)
        assert len(at.sidebar.slider) == 2
        at.chat_input[0].set_value("Hi").run(timeout=30)

    assert not at.exception
    assert [m.markdown[0].value for m in at.chat_message] == ["Hi", "Hello from OCI!"]
    assert chat.call_args.kwargs["temperature"] == 0.7
