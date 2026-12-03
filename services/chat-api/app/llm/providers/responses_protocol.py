"""Shared OpenAI Responses request and output formats."""

import json
from typing import Any

from app.llm.types import LLMResponse, Message, Role


def parse_tool_arguments(raw: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    text = str(raw or "").strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except Exception:
        return {"_raw": text}

def convert_content(content: Any) -> Any:
    if not isinstance(content, list):
        return content
    result: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, dict):
            result.append({"type": "input_text", "text": str(part or "")})
            continue
        part_type = str(part.get("type") or "").strip()
        if part_type in {"text", "input_text"}:
            result.append({"type": "input_text", "text": str(part.get("text") or "")})
            continue
        if part_type in {"image_url", "input_image"}:
            image_url = part.get("image_url")
            detail = part.get("detail")
            if isinstance(image_url, dict):
                detail = image_url.get("detail") or detail
                image_url = image_url.get("url")
            result.append({"type": "input_image", "image_url": str(image_url or ""), "detail": detail or "auto"})
            continue
        result.append(part)
    return result

def convert_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for call in list(tool_calls or []):
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(call.get("name") or function.get("name") or "").strip()
        call_id = str(call.get("id") or call.get("call_id") or "").strip()
        if not name or not call_id:
            continue
        arguments = call.get("arguments")
        if arguments is None:
            arguments = function.get("arguments")
        if arguments is None and "args" in call:
            arguments = json.dumps(call.get("args") or {}, ensure_ascii=False)
        if isinstance(arguments, (dict, list)):
            arguments = json.dumps(arguments, ensure_ascii=False)
        result.append(
            {
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": str(arguments or "{}"),
                "status": "completed",
            }
        )
    return result

def convert_messages(messages: list[Message]) -> tuple[str, list[dict[str, Any]]]:
    instructions_parts: list[str] = []
    result: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, dict):
            role = msg.get("role")
            content = msg.get("content")
            tool_calls = msg.get("tool_calls")
            tool_call_id = msg.get("tool_call_id")
        else:
            role = msg.role
            content = msg.content
            tool_calls = msg.tool_calls
            tool_call_id = msg.tool_call_id
        role_value = role.value if isinstance(role, Role) else str(role or "")
        if role_value == Role.SYSTEM.value:
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, dict) and str(part.get("type") or "") in {"text", "input_text"}:
                        text_parts.append(str(part.get("text") or ""))
                    elif not isinstance(part, dict):
                        text_parts.append(str(part or ""))
                if text_parts:
                    instructions_parts.append("\n".join([p for p in text_parts if p]))
            else:
                instructions_parts.append(str(content or ""))
            continue
        if role_value == Role.TOOL.value and tool_call_id:
            result.append(
                {
                    "type": "function_call_output",
                    "call_id": str(tool_call_id),
                    "output": str(content or ""),
                }
            )
            continue
        calls = convert_tool_calls(tool_calls)
        if content or not calls:
            result.append({"type": "message", "role": role_value, "content": convert_content(content)})
        result.extend(calls)
    instructions = "\n\n".join([part.strip() for part in instructions_parts if str(part or "").strip()]).strip()
    return instructions, result

def convert_tools(tools: Any) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in list(tools or []):
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            fn = dict(tool.get("function") or {})
            converted.append(
                {
                    "type": "function",
                    "name": str(fn.get("name") or ""),
                    "description": str(fn.get("description") or ""),
                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                    **({"strict": fn["strict"]} if "strict" in fn else {}),
                }
            )
            continue
        converted.append(tool)
    return converted

def extract_usage(response: Any) -> dict[str, int] | None:
    usage = getattr(response, "usage", None)
    if not usage:
        return None
    prompt_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }

def extract_response_tool_calls(response: Any) -> list[dict[str, Any]] | None:
    output = list(getattr(response, "output", None) or [])
    tool_calls: list[dict[str, Any]] = []
    for item in output:
        if str(getattr(item, "type", "") or "") != "function_call":
            continue
        tool_calls.append(
            {
                "id": str(getattr(item, "call_id", "") or getattr(item, "id", "") or ""),
                "call_id": str(getattr(item, "call_id", "") or ""),
                "type": "function",
                "name": str(getattr(item, "name", "") or ""),
                "args": parse_tool_arguments(getattr(item, "arguments", "")),
                "function": {
                    "name": str(getattr(item, "name", "") or ""),
                    "arguments": str(getattr(item, "arguments", "") or "{}"),
                },
            }
        )
    return tool_calls or None


def stream_output_chunk(event: Any) -> LLMResponse | None:
    event_type = getattr(event, "type", "")
    if event_type == "response.output_item.done":
        item = getattr(event, "item", None)
        if getattr(item, "type", "") == "function_call":
            call = {
                "index": int(getattr(event, "output_index", 0) or 0),
                "id": str(getattr(item, "call_id", "") or getattr(item, "id", "") or ""),
                "name": str(getattr(item, "name", "") or ""),
                "arguments": str(getattr(item, "arguments", "") or "{}"),
            }
            return LLMResponse(
                message=Message(role=Role.ASSISTANT, content="", tool_calls=[call]),
                raw_response=event.model_dump(),
            )
    if event_type in {"response.output_text.delta", "response.refusal.delta"}:
        delta = getattr(event, "delta", "")
        if delta:
            return LLMResponse(
                message=Message(role=Role.ASSISTANT, content=delta),
                raw_response=event.model_dump(),
            )
    return None
