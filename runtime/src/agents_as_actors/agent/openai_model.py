"""Models served through the OpenAI-compatible Chat Completions API.

OpenAI serves this API, and so do most open-source model servers, including Ollama
(``http://localhost:11434/v1``), vLLM, LM Studio and llama.cpp's server, along with hosted routers
such as OpenRouter. One adapter therefore covers all of them, given a ``base_url``. Given
``on_text``, the request streams, and the tool calls are put back together from their pieces.
"""
from __future__ import annotations

import json
import os
from typing import Callable

import openai

from .model import ModelError, ModelReply, ModelRequest, RetryableModelError, ToolCall, ToolSpec


class OpenAICompatibleModel:
    def __init__(self, model: str, *, base_url: str | None = None, api_key: str | None = None,
                 max_tokens_param: str = "max_completion_tokens", client: openai.AsyncOpenAI | None = None):
        self.model = model
        host = base_url or "api.openai.com"
        self.name = f"openai-compatible:{model}@{host}"
        self.max_tokens_param = max_tokens_param
        # Local servers such as Ollama ignore the key but the SDK requires one.
        key = api_key or os.environ.get("OPENAI_API_KEY") or ("local" if base_url else None)
        self.client = client or openai.AsyncOpenAI(base_url=base_url, api_key=key, max_retries=0)

    @classmethod
    def ollama(cls, model: str, host: str = "http://localhost:11434") -> "OpenAICompatibleModel":
        return cls(model, base_url=f"{host}/v1", max_tokens_param="max_tokens")

    async def complete(self, request: ModelRequest, timeout: float,
                       on_text: Callable[[str], None] | None = None) -> ModelReply:
        params: dict = {"model": self.model, "messages": to_messages(request.system, request.transcript)}
        if request.tools:
            params["tools"] = [tool_definition(spec) for spec in request.tools]
        if request.max_tokens:
            params[self.max_tokens_param] = request.max_tokens
        client = self.client.with_options(timeout=timeout)
        try:
            if on_text is None:
                return from_response(await client.chat.completions.create(**params), self.name)
            stream = await client.chat.completions.create(**params, stream=True,
                                                          stream_options={"include_usage": True})
            return await from_stream(stream, self.name, on_text)
        except openai.RateLimitError as error:
            raise RetryableModelError(f"rate limited, {error.message}") from error
        except openai.APITimeoutError as error:
            raise RetryableModelError("the request timed out") from error
        except openai.APIConnectionError as error:
            raise RetryableModelError(f"could not connect, {error}") from error
        except openai.APIStatusError as error:
            if error.status_code in (408, 409) or error.status_code >= 500:
                raise RetryableModelError(f"server error {error.status_code}, {error.message}") from error
            raise ModelError(f"request rejected with {error.status_code}, {error.message}") from error
        except openai.OpenAIError as error:
            # Missing credentials and other setup problems will not pass on a retry, so the task fails once.
            raise ModelError(f"{type(error).__name__}, {error}") from error


def tool_definition(spec: ToolSpec) -> dict:
    return {"type": "function",
            "function": {"name": spec.name, "description": spec.description, "parameters": spec.input_schema}}


def to_messages(system: str, transcript: list[dict]) -> list[dict]:
    """Turns the provider-neutral transcript into Chat Completions messages."""
    messages: list[dict] = [{"role": "system", "content": system}] if system else []
    for entry in transcript:
        role = entry["role"]
        if role == "user":
            messages.append({"role": "user", "content": entry["text"]})
        elif role == "assistant":
            message: dict = {"role": "assistant", "content": entry.get("text") or None}
            calls = entry.get("tool_calls", [])
            if calls:
                message["tool_calls"] = [{"id": call["id"], "type": "function",
                                          "function": {"name": call["name"], "arguments": json.dumps(call["input"])}}
                                         for call in calls]
            messages.append(message)
        elif role == "tool":
            messages.extend({"role": "tool", "tool_call_id": result["id"],
                             "content": ("Error. " if result.get("is_error") else "") + result["content"]}
                            for result in entry["results"])
    return messages


def from_response(response, provider: str) -> ModelReply:
    choice = response.choices[0]
    message = choice.message
    calls = [_tool_call(call.id, call.function.name, call.function.arguments) for call in message.tool_calls or []
             if getattr(call, "type", "function") == "function"]
    return ModelReply(text=message.content or "", tool_calls=calls, stop=_stop(choice.finish_reason),
                      provider=provider, usage=_usage(response.usage))


async def from_stream(stream, provider: str, on_text: Callable[[str], None]) -> ModelReply:
    text: list[str] = []
    pieces: dict[int, dict] = {}
    finish, usage = None, None
    async for chunk in stream:
        usage = chunk.usage or usage
        for choice in chunk.choices:
            delta = choice.delta
            if delta.content:
                text.append(delta.content)
                on_text(delta.content)
            for call in delta.tool_calls or []:
                piece = pieces.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
                piece["id"] = call.id or piece["id"]
                if call.function is not None:
                    piece["name"] = call.function.name or piece["name"]
                    piece["arguments"] += call.function.arguments or ""
            finish = choice.finish_reason or finish
    calls = [_tool_call(**pieces[index]) for index in sorted(pieces)]
    return ModelReply(text="".join(text), tool_calls=calls, stop=_stop(finish), provider=provider,
                      usage=_usage(usage))


def _tool_call(id: str, name: str, arguments: str | None) -> ToolCall:
    try:
        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        parsed = {"_unparsed": arguments}
    return ToolCall(id, name, parsed)


def _stop(finish_reason: str | None) -> str:
    return {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens",
            "content_filter": "refusal"}.get(finish_reason or "stop", finish_reason or "end_turn")


def _usage(usage) -> dict:
    if usage is None:
        return {}
    return {"input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens}
