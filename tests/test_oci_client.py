"""Offline unit tests: the OCI client is mocked, so no cloud account is needed."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import oci
import pytest
from oci.generative_ai_inference import models as m

from config import Settings
from oci_client import ChatbotError, OCIChatClient
from rag import Chunk, Hit


def make_settings(model_id: str = "meta.llama-3.3-70b-instruct") -> Settings:
    return Settings(
        compartment_id="ocid1.compartment.oc1..test",
        region="us-chicago-1",
        model_id=model_id,
        embed_model_id="cohere.embed-v4.0",
        oci_config_file="~/.oci/config",
        oci_profile="DEFAULT",
        endpoint="https://inference.generativeai.us-chicago-1.oci.oraclecloud.com",
        system_prompt="Be nice.",
        vector_store_dir=Path("unused"),
    )


HISTORY = [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
    {"role": "user", "content": "What is OCI?"},
]


def generic_result(text: str) -> MagicMock:
    resp = MagicMock()
    resp.data = m.ChatResult(
        model_id="meta.llama-3.3-70b-instruct",
        chat_response=m.GenericChatResponse(
            choices=[
                m.ChatChoice(
                    index=0,
                    message=m.AssistantMessage(content=[m.TextContent(text=text)]),
                    finish_reason="stop",
                )
            ],
            usage=m.Usage(prompt_tokens=12, completion_tokens=5, total_tokens=17),
        ),
    )
    return resp


def test_generic_request_and_parse():
    fake = MagicMock()
    fake.chat.return_value = generic_result("Oracle Cloud Infrastructure.")
    reply = OCIChatClient(make_settings(), client=fake).chat(
        HISTORY, system_prompt="Be nice.", temperature=0.2, max_tokens=300
    )

    assert reply.text == "Oracle Cloud Infrastructure."
    assert (reply.prompt_tokens, reply.completion_tokens) == (12, 5)

    details: m.ChatDetails = fake.chat.call_args.args[0]
    assert details.compartment_id == "ocid1.compartment.oc1..test"
    assert isinstance(details.serving_mode, m.OnDemandServingMode)
    req = details.chat_request
    assert isinstance(req, m.GenericChatRequest)
    assert req.api_format == "GENERIC"
    assert (req.temperature, req.max_tokens) == (0.2, 300)
    assert [msg.role for msg in req.messages] == ["SYSTEM", "USER", "ASSISTANT", "USER"]
    assert req.messages[-1].content[0].text == "What is OCI?"


def test_cohere_request_and_parse():
    fake = MagicMock()
    resp = MagicMock()
    resp.data = m.ChatResult(
        model_id="cohere.command-a-03-2025",
        chat_response=m.CohereChatResponse(text="A cloud.", finish_reason="COMPLETE"),
    )
    fake.chat.return_value = resp

    reply = OCIChatClient(make_settings("cohere.command-a-03-2025"), client=fake).chat(
        HISTORY, system_prompt="Be nice."
    )
    assert reply.text == "A cloud."

    req = fake.chat.call_args.args[0].chat_request
    assert isinstance(req, m.CohereChatRequest)
    assert req.api_format == "COHERE"
    assert req.message == "What is OCI?"
    assert req.preamble_override == "Be nice."
    assert [type(x).__name__ for x in req.chat_history] == [
        "CohereUserMessage",
        "CohereChatBotMessage",
    ]


def test_service_error_becomes_friendly_error():
    fake = MagicMock()
    fake.chat.side_effect = oci.exceptions.ServiceError(
        status=404, code="NotAuthorizedOrNotFound", headers={}, message="nope"
    )
    with pytest.raises(ChatbotError, match="IAM policy"):
        OCIChatClient(make_settings(), client=fake).chat(HISTORY)


def test_history_must_end_with_user():
    with pytest.raises(ChatbotError):
        OCIChatClient(make_settings(), client=MagicMock()).chat(HISTORY[:2])


def test_rag_context_is_added_to_system_prompt():
    fake = MagicMock()
    fake.chat.return_value = generic_result("Three days [1].")
    hit = Hit(Chunk("id1", "handbook.md", None, "Remote work up to three days."), 0.9)
    OCIChatClient(make_settings(), client=fake).chat(HISTORY, system_prompt="Be nice.", hits=[hit])

    system = fake.chat.call_args.args[0].chat_request.messages[0].content[0].text
    assert system.startswith("Be nice.")
    assert "[1] (source: handbook.md)" in system
    assert "Remote work up to three days." in system


def test_embed_documents_batches_requests_of_96():
    fake = MagicMock()

    def embed(details):
        resp = MagicMock()
        resp.data = m.EmbedTextResult(embeddings=[[1.0, 0.0, 0.0]] * len(details.inputs))
        return resp

    fake.embed_text.side_effect = embed
    client = OCIChatClient(make_settings(), client=fake)
    vectors = client.embed_documents([f"text {i}" for i in range(200)])

    assert vectors.shape == (200, 3)
    sizes = [len(c.args[0].inputs) for c in fake.embed_text.call_args_list]
    assert sizes == [96, 96, 8]
    first = fake.embed_text.call_args_list[0].args[0]
    assert first.serving_mode.model_id == "cohere.embed-v4.0"
    assert first.input_type == "SEARCH_DOCUMENT"
    assert first.truncate == "END"

    client.embed_query("hello")
    assert fake.embed_text.call_args.args[0].input_type == "SEARCH_QUERY"
