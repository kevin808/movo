from __future__ import annotations

from typing import Any, AsyncGenerator

from pydantic import BaseModel

from app.llm.providers.default_openai import DefaultOpenAIClient
from app.llm.providers.responses_protocol import (
    convert_messages,
    convert_tools,
    extract_response_tool_calls,
    extract_usage,
    stream_output_chunk,
)
from app.llm.types import LLMResponse, Message, Role


class ResponsesOpenAIClient(DefaultOpenAIClient):
    """OpenAI-compatible provider that uses Responses for every invocation."""

    def _request_params(self, messages: list[Message], kwargs: dict[str, Any]) -> dict[str, Any]:
        instructions, input_items = convert_messages(messages)
        params: dict[str, Any] = {
            "model": self.model,
            "input": input_items,
            "store": False,
            **kwargs,
        }
        if instructions:
            params["instructions"] = instructions
        params.pop("stream", None)
        params.pop("stream_options", None)
        for key in ("max_completion_tokens", "max_tokens"):
            limit = params.pop(key, None)
            if limit is not None:
                params.setdefault("max_output_tokens", limit)
        if params.get("tools") is not None:
            params["tools"] = [
                {"strict": False, **tool} if tool.get("type") == "function" else tool
                for tool in convert_tools(params["tools"])
            ]
        response_format = params.pop("response_format", None)
        if isinstance(response_format, dict):
            text = dict(params.get("text") or {})
            if response_format.get("type") == "json_schema":
                response_format = {"type": "json_schema", **response_format["json_schema"]}
            text.setdefault("format", response_format)
            params["text"] = text
        choice = params.get("tool_choice")
        if isinstance(choice, dict) and isinstance(choice.get("function"), dict):
            params["tool_choice"] = {"type": "function", "name": choice["function"]["name"]}
        return params

    async def ainvoke(self, messages: list[Message], **kwargs: Any) -> LLMResponse:
        self._last_invocation_meta = None
        response = await self.client.responses.create(**self._request_params(messages, kwargs))
        if response.status == "failed":
            raise RuntimeError(response.error.message if response.error else "Responses request failed")
        usage = extract_usage(response)
        payload = response.model_dump()
        self._set_last_invocation_meta(usage=usage, response_payload=payload)
        return LLMResponse(
            message=Message(
                role=Role.ASSISTANT,
                content=response.output_text,
                tool_calls=extract_response_tool_calls(response),
            ),
            raw_response=payload,
            usage=usage,
        )

    async def astream(self, messages: list[Message], **kwargs: Any) -> AsyncGenerator[LLMResponse, None]:
        self._last_invocation_meta = None
        stream = await self.client.responses.create(stream=True, **self._request_params(messages, kwargs))
        completed = None
        saw_output = False
        async with stream:
            async for event in stream:
                if event.type == "error":
                    raise RuntimeError(event.message)
                if event.type == "response.failed":
                    error = event.response.error
                    raise RuntimeError(error.message if error else "Responses stream failed")
                if event.type in {"response.completed", "response.incomplete"}:
                    completed = event.response
                chunk = stream_output_chunk(event)
                if chunk is not None:
                    saw_output = True
                    yield chunk
        if completed is None:
            raise RuntimeError("Responses stream ended before a terminal event")
        if not saw_output:
            raise RuntimeError("Responses stream returned no text or tool calls")
        usage = extract_usage(completed)
        payload = completed.model_dump()
        self._set_last_invocation_meta(usage=usage, response_payload=payload)
        if usage:
            yield LLMResponse(message=Message(role=Role.ASSISTANT, content=""), usage=usage)

    async def ainvoke_structured(
        self, messages: list[Message], schema: type[BaseModel], **kwargs: Any,
    ) -> BaseModel:
        if self.structured_output_mode not in {"native", "openai_native"}:
            return await super().ainvoke_structured(messages, schema, **kwargs)
        self._last_invocation_meta = None
        params = self._request_params(messages, kwargs)
        if isinstance(params.get("text"), dict):
            params["text"] = {key: value for key, value in params["text"].items() if key != "format"}
        response = await self.client.responses.parse(text_format=schema, **params)
        if response.status == "failed":
            raise RuntimeError(response.error.message if response.error else "Responses request failed")
        self._set_last_invocation_meta(usage=extract_usage(response), response_payload=response.model_dump())
        if response.output_parsed is not None:
            return response.output_parsed
        return schema.model_validate_json(response.output_text)
