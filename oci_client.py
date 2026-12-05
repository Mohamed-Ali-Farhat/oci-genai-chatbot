"""Thin wrapper around the OCI Generative AI Inference chat API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, TypedDict

import oci
from oci.generative_ai_inference import GenerativeAiInferenceClient
from oci.generative_ai_inference import models as m

from config import Settings

Role = Literal["user", "assistant"]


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
    400: "The request was rejected. Check that the model ID is a chat model and that "
    "max tokens is within the model's limit.",
    401: "Authentication failed. Check the API key, fingerprint and key_file in your OCI config.",
    404: "Not found or not authorized. Check the compartment OCID, that the model is "
    "available on-demand in your region, and that an IAM policy grants access to "
    "generative-ai-family.",
    429: "Rate limit reached. Wait a moment and try again.",
}


class OCIChatClient:
    """Sends chat conversations to an on-demand OCI Generative AI model."""

    def __init__(self, settings: Settings, client: GenerativeAiInferenceClient | None = None):
        self.settings = settings
        self._client = client or self._build_client(settings)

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

        return GenerativeAiInferenceClient(
            config=oci_config,
            service_endpoint=settings.endpoint,
            retry_strategy=oci.retry.DEFAULT_RETRY_STRATEGY,
            timeout=(10, 240),
        )

    # ------------------------------------------------------------------ requests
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
    ) -> ChatReply:
        """Send the whole conversation (ending with the user's turn) and return the reply."""
        history = list(history)
        if not history or history[-1]["role"] != "user":
            raise ChatbotError("The conversation must end with a user message.")

        if self.settings.api_format == "COHERE":
            chat_request = self._cohere_request(history, system_prompt, temperature, max_tokens)
        else:
            chat_request = self._generic_request(history, system_prompt, temperature, max_tokens)

        details = m.ChatDetails(
            compartment_id=self.settings.compartment_id,
            serving_mode=m.OnDemandServingMode(model_id=self.settings.model_id),
            chat_request=chat_request,
        )

        try:
            response = self._client.chat(details)
        except oci.exceptions.ServiceError as exc:
            hint = _STATUS_HINTS.get(exc.status, "")
            raise ChatbotError(
                f"OCI Generative AI error {exc.status} ({exc.code}): {exc.message} {hint}".strip()
            ) from exc
        except oci.exceptions.RequestException as exc:
            raise ChatbotError(
                f"Could not reach {self.settings.endpoint}. Check your network and region. ({exc})"
            ) from exc

        return self._parse(response.data)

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


if __name__ == "__main__":
    # Quick connectivity check: `python oci_client.py`
    from config import load_settings

    s = load_settings()
    print(f"Region: {s.region} | Model: {s.model_id} | Format: {s.api_format}")
    reply = OCIChatClient(s).chat(
        [{"role": "user", "content": "Say hello from OCI Generative AI in one sentence."}],
        system_prompt=s.system_prompt,
        max_tokens=100,
    )
    print(reply.text)
    print(f"Tokens: prompt={reply.prompt_tokens} completion={reply.completion_tokens}")
