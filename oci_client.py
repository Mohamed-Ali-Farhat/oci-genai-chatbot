"""Thin wrapper around the OCI Generative AI Inference API (chat + text embeddings)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Literal, Sequence, TypedDict

import numpy as np
import oci
from oci.generative_ai_inference import GenerativeAiInferenceClient
from oci.generative_ai_inference import models as m

from config import Settings
from rag import build_rag_system_prompt

if TYPE_CHECKING:
    from rag import Hit

Role = Literal["user", "assistant"]

# OCI embed_text accepts at most 96 inputs per request.
EMBED_BATCH_SIZE = 96


class ChatMessage(TypedDict):
    role: Role
    content: str


@dataclass
class ChatReply:
    text: str
    model_id: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ChatbotError(RuntimeError):
    """A user-facing error raised for any failure talking to OCI."""


# Friendly hints for the most common OCI service errors.
_STATUS_HINTS = {
    400: "The request was rejected. Check that the model ID is right for this operation "
    "(chat vs. embedding) and that max tokens is within the model's limit.",
    401: "Authentication failed. Check the API key, fingerprint and key_file in your OCI config.",
    404: "Not found or not authorized. Check the compartment OCID, that the model is "
    "available on-demand in your region, and that an IAM policy grants access to "
    "generative-ai-family.",
    429: "Rate limit reached. Wait a moment and try again.",
}


def validate_history(history: list[ChatMessage]) -> None:
    if not history or history[-1]["role"] != "user":
        raise ChatbotError("The conversation must end with a user message.")


class OCIChatClient:
    """Sends chats and embedding requests to on-demand OCI Generative AI models."""

    is_demo = False

    def __init__(self, settings: Settings, client: GenerativeAiInferenceClient | None = None):
        self.settings = settings
        self._client = client or self._build_client(settings)

    @property
    def embed_model_id(self) -> str:
        return self.settings.embed_model_id

    @staticmethod
    def _build_client(settings: Settings) -> GenerativeAiInferenceClient:
        try:
            oci_config = oci.config.from_file(
                file_location=settings.oci_config_file,
                profile_name=settings.oci_profile,
            )
            oci.config.validate_config(oci_config)
        except oci.exceptions.ProfileNotFound as exc:
            raise ChatbotError(
                f"Profile '{settings.oci_profile}' not found in {settings.oci_config_file}."
            ) from exc
        except (oci.exceptions.ConfigFileNotFound, oci.exceptions.InvalidConfig) as exc:
            raise ChatbotError(f"Invalid OCI config: {exc}") from exc
        except (OSError, ValueError) as exc:  # e.g. unreadable key_file
            raise ChatbotError(f"Could not load OCI config: {exc}") from exc

        return GenerativeAiInferenceClient(
            config=oci_config,
            service_endpoint=settings.endpoint,
            retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY,
            timeout=(10, 240),
        )

    def _call(self, fn, details):
        try:
            return fn(details).data
        except oci.exceptions.ServiceError as exc:
            hint = _STATUS_HINTS.get(exc.status, "")
            raise ChatbotError(
                f"OCI Generative AI error {exc.status} ({exc.code}): {exc.message} {hint}".strip()
            ) from exc
        except oci.exceptions.RequestException as exc:
            raise ChatbotError(
                f"Could not reach {self.settings.endpoint}. Check your network and region. ({exc})"
            ) from exc

    # ------------------------------------------------------------------ chat requests
    @staticmethod
    def _generic_request(
        history: list[ChatMessage], system_prompt: str, temperature: float, max_tokens: int
    ) -> m.GenericChatRequest:
        messages: list[m.Message] = []
        if system_prompt.strip():
            messages.append(m.SystemMessage(content=[m.TextContent(text=system_prompt)]))
        for msg in history:
            content = [m.TextContent(text=msg["content"])]
            if msg["role"] == "assistant":
                messages.append(m.AssistantMessage(content=content))
            else:
                messages.append(m.UserMessage(content=content))
        return m.GenericChatRequest(
            api_format=m.BaseChatRequest.API_FORMAT_GENERIC,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            is_stream=False,
        )

    @staticmethod
    def _cohere_request(
        history: list[ChatMessage], system_prompt: str, temperature: float, max_tokens: int
    ) -> m.CohereChatRequest:
        *previous, last = history
        chat_history: list[m.CohereMessage] = [
            m.CohereChatBotMessage(message=msg["content"])
            if msg["role"] == "assistant"
            else m.CohereUserMessage(message=msg["content"])
            for msg in previous
        ]
        return m.CohereChatRequest(
            api_format=m.BaseChatRequest.API_FORMAT_COHERE,
            message=last["content"],
            chat_history=chat_history or None,
            preamble_override=system_prompt.strip() or None,
            temperature=temperature,
            max_tokens=max_tokens,
            is_stream=False,
        )

    # ------------------------------------------------------------------ public API
    def chat(
        self,
        history: Iterable[ChatMessage],
        system_prompt: str = "",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        hits: Sequence["Hit"] = (),
    ) -> ChatReply:
        """Send the conversation (ending with the user's turn) and return the reply.

        When ``hits`` (retrieved document chunks) are given, they are added to the
        system prompt so the model answers from them (retrieval-augmented generation).
        """
        history = list(history)
        validate_history(history)
        if hits:
            system_prompt = build_rag_system_prompt(system_prompt, hits)

        if self.settings.api_format == "COHERE":
            chat_request = self._cohere_request(history, system_prompt, temperature, max_tokens)
        else:
            chat_request = self._generic_request(history, system_prompt, temperature, max_tokens)

        details = m.ChatDetails(
            compartment_id=self.settings.compartment_id,
            serving_mode=m.OnDemandServingMode(model_id=self.settings.model_id),
            chat_request=chat_request,
        )
        return self._parse(self._call(self._client.chat, details))

    def _parse(self, result: m.ChatResult) -> ChatReply:
        chat_response = result.chat_response
        usage = getattr(chat_response, "usage", None)

        if isinstance(chat_response, m.CohereChatResponse):
            text = chat_response.text or ""
        else:
            choice = chat_response.choices[0]
            parts = (choice.message.content or []) if choice.message else []
            text = "".join(getattr(p, "text", "") or "" for p in parts)

        return ChatReply(
            text=text.strip() or "_(The model returned an empty response.)_",
            model_id=result.model_id or self.settings.model_id,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )

    # ------------------------------------------------------------------ embeddings
    def _embed(self, texts: Sequence[str], input_type: str) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            details = m.EmbedTextDetails(
                inputs=list(texts[start : start + EMBED_BATCH_SIZE]),
                serving_mode=m.OnDemandServingMode(model_id=self.settings.embed_model_id),
                compartment_id=self.settings.compartment_id,
                input_type=input_type,
                truncate=m.EmbedTextDetails.TRUNCATE_END,
            )
            result: m.EmbedTextResult = self._call(self._client.embed_text, details)
            vectors.extend(result.embeddings)
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts, m.EmbedTextDetails.INPUT_TYPE_SEARCH_DOCUMENT)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], m.EmbedTextDetails.INPUT_TYPE_SEARCH_QUERY)[0]


def create_backend(settings: Settings):
    """Return the OCI client, or the offline demo backend when settings.demo is True."""
    if settings.demo:
        from demo_client import DemoClient

        return DemoClient(settings)
    return OCIChatClient(settings)


if __name__ == "__main__":
    # Quick connectivity check: `python oci_client.py`
    from config import load_settings

    s = load_settings()
    if s.demo:
        raise SystemExit(f"OCI is not configured, so the app would run in demo mode: {s.demo_reason}")
    client = OCIChatClient(s)
    print(f"Region: {s.region} | Chat model: {s.model_id} ({s.api_format}) | Embed: {s.embed_model_id}")
    reply = client.chat(
        [{"role": "user", "content": "Say hello from OCI Generative AI in one sentence."}],
        system_prompt=s.system_prompt,
        max_tokens=100,
    )
    print("Chat OK ->", reply.text)
    vec = client.embed_query("hello")
    print(f"Embeddings OK -> dimension {vec.shape[0]}")
