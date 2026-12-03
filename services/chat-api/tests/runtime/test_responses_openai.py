from __future__ import annotations

import json
from unittest.mock import AsyncMock

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel

from app.api.endpoints import models
from app.dsh_runtime.model_gateway import service as gateway
from app.dsh_runtime.model_gateway.token import ModelGatewayClaims
from app.llm import configured_models
from app.llm.providers import default_openai
from app.llm.providers.responses_openai import ResponsesOpenAIClient
from app.llm.types import Message, Role


USAGE = {
    "input_tokens": 12,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens": 8,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 20,
}


def _response(output: list[dict]) -> dict:
    return {
        "id": "resp_test",
        "object": "response",
        "model": "test-model",
        "created_at": 0,
        "status": "completed",
        "output": output,
        "usage": USAGE,
    }


def _text_output(text: str) -> dict:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _sse(*events: dict) -> httpx.Response:
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
    )


@pytest.fixture
def model_config(monkeypatch):
    monkeypatch.setattr(configured_models, "decrypt_secret", lambda value: "test-key")
    instance = {
        "_id": "test-model-id",
        "model_name": "test-model",
        "status": "active",
        "capabilities": ["chat"],
    }
    provider = {"provider_type": "openai_compatible", "default_base_url": "https://provider.invalid/v1"}

    def configure(protocol: str | None = None):
        record = dict(instance)
        if protocol is not None:
            record["chat_api_protocol"] = protocol
        return configured_models._to_runtime_config(record, provider)

    return configure


@pytest.mark.asyncio
@pytest.mark.parametrize(("protocol", "fails"), [(None, False), ("responses", False), ("responses", True)])
async def test_connectivity_probe_uses_saved_protocol(monkeypatch, model_config, protocol, fails):
    def provider(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.method == "POST"
        assert payload["stream"] is True
        if protocol == "responses":
            assert request.url.path == "/v1/responses"
            assert payload["input"] == [{"type": "message", "role": "user", "content": "Hello"}]
            assert payload["instructions"]
            if fails:
                failed = _response([])
                failed.update(status="failed", error={"code": "server_error", "message": "Upstream failed"})
                return _sse({"type": "response.failed", "response": failed})
            return _sse(
                {"type": "response.output_text.delta", "delta": "Connected"},
                {"type": "response.completed", "response": _response([_text_output("Connected")])},
            )
        assert request.url.path == "/v1/chat/completions"
        assert payload["messages"][-1] == {"role": "user", "content": "Hello"}
        return _sse({"choices": [{"delta": {"content": "Connected"}, "finish_reason": "stop"}]})

    monkeypatch.setattr(configured_models, "get_model_config", AsyncMock(return_value=model_config(protocol)))
    health = AsyncMock()
    monkeypatch.setattr(models, "update_model_health", health)
    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        monkeypatch.setattr(default_openai, "AsyncOpenAI", lambda **kwargs: AsyncOpenAI(http_client=http, **kwargs))
        response = await models.stream_model_test("test-model-id", models.ModelTestPayload(prompt="Hello"))
        events = [json.loads(line.removeprefix("data: ")) async for line in response.body_iterator]

    if fails:
        assert [event["type"] for event in events] == ["start", "error"]
        assert health.await_args.args[2] == "failed"
    else:
        assert [event["type"] for event in events] == ["start", "delta", "done"]
        assert events[-1]["message"] == "Connected"
        assert health.await_args.args[2] == "healthy"


@pytest.mark.asyncio
async def test_responses_tool_call_and_result_round_trip(monkeypatch, model_config):
    tool_call = {
        "id": "fc_item",
        "call_id": "call_echo",
        "type": "function_call",
        "name": "echo",
        "arguments": '{"text":"hello"}',
        "status": "completed",
    }
    requests = []

    def provider(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            return _sse(
                {"type": "response.output_item.done", "output_index": 0, "item": tool_call},
                {"type": "response.completed", "response": _response([tool_call])},
            )
        return _sse(
            {"type": "response.output_text.delta", "delta": "hello"},
            {"type": "response.completed", "response": _response([_text_output("hello")])},
        )

    monkeypatch.setattr(gateway, "get_model_config", AsyncMock(return_value=model_config("responses")))
    claims = ModelGatewayClaims(
        tenant_id="tenant", user_id="user", profile_version="1", model_instance_id="test-model-id",
        issued_at=0, expires_at=1,
    )
    request = gateway.ModelGatewayRequest(
        profileVersion="1", modelInstanceId="test-model-id", provider="askai-model-gateway", model="test-model",
        messages=[{"role": "user", "content": "Echo hello"}],
        tools=[{"name": "echo", "description": "Echo text", "parameters": {"type": "object"}}],
        maxTokens=320,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        monkeypatch.setattr(default_openai, "AsyncOpenAI", lambda **kwargs: AsyncOpenAI(http_client=http, **kwargs))
        model_gateway = gateway.ModelGatewayService()
        first = [event async for event in await model_gateway.stream(request, claims)]
        assert first[0] == {
            "type": "tool-call", "id": "call_echo", "name": "echo", "arguments": '{"text":"hello"}',
        }
        request.messages.extend([
            {"role": "assistant", "content": [{"type": "tool-call", "id": "call_echo", "name": "echo", "arguments": '{"text":"hello"}'}]},
            {"role": "tool", "toolCallId": "call_echo", "content": "hello"},
        ])
        second = [event async for event in await model_gateway.stream(request, claims)]

    assert requests[0]["max_output_tokens"] == 320
    assert requests[0]["tools"][0]["name"] == "echo"
    assert requests[0]["tools"][0]["strict"] is False
    assert requests[1]["input"][-2]["type"] == "function_call"
    assert requests[1]["input"][-2]["call_id"] == "call_echo"
    assert requests[1]["input"][-1] == {"type": "function_call_output", "call_id": "call_echo", "output": "hello"}
    assert second == [
        {"type": "text-delta", "text": "hello"},
        {"type": "usage", "usage": {"inputTokens": 12, "outputTokens": 8}},
        {"type": "finish", "reason": {"kind": "stop"}},
    ]


@pytest.mark.asyncio
async def test_responses_nonstreaming_image_and_native_schema():
    class Answer(BaseModel):
        text: str

    def provider(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/responses"
        payload = json.loads(request.content)
        assert payload["store"] is False
        assert payload.get("stream", False) is False
        assert payload["input"][0]["content"] == [{
            "type": "input_image", "image_url": "data:image/png;base64,AA==", "detail": "auto",
        }]
        if "text" in payload:
            assert payload["text"]["format"]["type"] == "json_schema"
            return httpx.Response(200, json=_response([_text_output('{"text":"image"}')]))
        return httpx.Response(200, json=_response([_text_output("image")]))

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as http:
        client = ResponsesOpenAIClient("test-key", "https://provider.invalid/v1", http_client=http)
        messages = [Message(role=Role.USER, content=[{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}])]
        plain = await client.ainvoke(messages)
        structured = await client.ainvoke_structured(messages, Answer)
    assert plain.content == "image"
    assert plain.usage == {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}
    assert structured.text == "image"
