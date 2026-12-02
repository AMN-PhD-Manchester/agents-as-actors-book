"""Claude models behind the provider interface, through the official Anthropic SDK.

The runtime owns retries and deadlines, so the SDK's retries are switched off. Assistant turns
that this provider produced are sent back exactly as they came, which keeps thinking blocks valid,
and turns from other providers are rebuilt as plain text and tool-use blocks. Given ``on_text``, the
request streams and hands over each piece of text as it arrives.
"""
from __future__ import annotations

from typing import Callable

import anthropic

from .model import ModelError, ModelReply, ModelRequest, RetryableModelError, ToolCall, ToolSpec

# Models that accept server-side refusal fallbacks. Haiku models do not.
_FALLBACK_MODELS = ("claude-fable-5", "claude-mythos-5", "claude-opus-5", "claude-sonnet-5-5")


class AnthropicModel:
    def __init__(self, model: str = "claude-opus-5-5", *, effort: str = "high", max_tokens: int = 16000,
                 client: anthropic.AsyncAnthropic | None = None, refusal_fallbacks: bool | None = None):
        self.model = model
        self.name = f"anthropic:{model}"
        self.effort = effort
        self.max_tokens = max_tokens
        self.client = client or anthropic.AsyncAnthropic(max_retries=0)
        self.refusal_fallbacks = model.startswith(_FALLBACK_MODELS) if refusal_fallbacks is None else refusal_fallbacks

    async def complete(self, request: ModelRequest, timeout: float,
                       on_text: Callable[[str], None] | None = None) -> ModelReply:
        params = {
            "model": self.model,
            "max_tokens": request.max_tokens or self.max_tokens,
            "system": request.system,
            "messages": to_messages(request.transcript, self.name),
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
            "cache_control": {"type": "ephemeral"},
        }
        if request.tools:
            params["tools"] = [tool_definition(spec) for spec in request.tools]
        client = self.client.with_options(timeout=timeout)
        messages = client.messages
        if self.refusal_fallbacks:
            messages = client.beta.messages
            params.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        try:
            if on_text is None:
                response = await messages.create(**params)
            else:
                async with messages.stream(**params) as stream:
                    async for text in stream.text_stream:
                        on_text(text)
                    response = await stream.get_final_message()
        except anthropic.RateLimitError as error:
            raise RetryableModelError(f"rate limited, {error.message}", _retry_after(error)) from error
        except anthropic.APITimeoutError as error:
            raise RetryableModelError("the request timed out") from error
        except anthropic.APIConnectionError as error:
            raise RetryableModelError(f"could not connect, {error}") from error
        except anthropic.APIStatusError as error:
            if error.status_code in (408, 409) or error.status_code >= 500:
                raise RetryableModelError(f"server error {error.status_code}, {error.message}") from error
            raise ModelError(f"request rejected with {error.status_code}, {error.message}") from error
        except anthropic.AnthropicError as error:
            # Missing credentials and other setup problems will not pass on a retry, so the task fails once.
            raise ModelError(f"{type(error).__name__}, {error}") from error
        return from_response(response, self.name)


def tool_definition(spec: ToolSpec) -> dict:
    return {"name": spec.name, "description": spec.description, "input_schema": spec.input_schema,
            "strict": spec.strict}


def to_messages(transcript: list[dict], provider: str) -> list[dict]:
    """Turns the provider-neutral transcript into Messages API messages."""
    messages: list[dict] = []

    def add(role: str, blocks: list[dict]) -> None:
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": role, "content": list(blocks)})

    for entry in transcript:
        role = entry["role"]
        if role == "user":
            add("user", [{"type": "text", "text": entry["text"]}])
        elif role == "assistant":
            if entry.get("raw") and entry.get("provider") == provider:
                add("assistant", entry["raw"])
                continue
            blocks = [{"type": "text", "text": entry["text"]}] if entry.get("text") else []
            blocks += [{"type": "tool_use", "id": call["id"], "name": call["name"], "input": call["input"]}
                       for call in entry.get("tool_calls", [])]
            add("assistant", blocks or [{"type": "text", "text": "(no output)"}])
        elif role == "tool":
            add("user", [{"type": "tool_result", "tool_use_id": result["id"], "content": result["content"],
                          "is_error": bool(result.get("is_error"))} for result in entry["results"]])
    return messages


def from_response(response, provider: str) -> ModelReply:
    text = "".join(block.text for block in response.content if block.type == "text")
    calls = [ToolCall(block.id, block.name, dict(block.input)) for block in response.content if block.type == "tool_use"]
    raw = [block.model_dump(mode="json", exclude_none=True) for block in response.content]
    usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
    return ModelReply(text=text, tool_calls=calls, stop=response.stop_reason or "end_turn", raw=raw,
                      provider=provider, usage=usage)


def _retry_after(error: anthropic.APIStatusError) -> float | None:
    try:
        return float(error.response.headers.get("retry-after"))
    except (TypeError, ValueError, AttributeError):
        return None
