"""OpenAI Responses API (/v1/responses) request/response adapters and SSE formatting.

Translates Responses API payloads (including client-side `tool_search`,
`defer_loading`, `tool_search_call`, and `tool_search_output`) onto the wrapper's
ChatCompletionRequest / persistent-worker pipeline.
"""

from datetime import datetime
import json
import uuid
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field

from models import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    FunctionDefinition,
    Message,
    ToolDefinition,
    Usage,
)
from tool_search import ToolSearchError


CLIENT_TOOL_SEARCH_NAME = "tool_search"


class ResponsesRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str
    input: Union[str, List[Dict[str, Any]]]
    instructions: Optional[str] = None
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: bool = True
    reasoning: Optional[Dict[str, Any]] = None
    stream: Optional[bool] = False
    previous_response_id: Optional[str] = None
    prompt_cache_key: Optional[str] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_output_tokens: Optional[int] = None
    user: Optional[str] = None
    store: Optional[bool] = True
    metadata: Optional[Dict[str, Any]] = None


def _extract_message_content(raw_content: Any) -> Any:
    """Normalize Responses API message content into Chat Completions message content."""
    if raw_content is None or isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts = []
        for part in raw_content:
            if isinstance(part, str):
                parts.append({"type": "text", "text": part})
            elif isinstance(part, dict):
                ptype = part.get("type")
                if ptype in ("input_text", "output_text", "text"):
                    text = part.get("text", "")
                    if not isinstance(text, str):
                        raise ValueError(f"{ptype} text must be a string")
                    parts.append({"type": "text", "text": text})
                else:
                    parts.append(part)
            else:
                parts.append(part)
        return parts
    return raw_content


def _normalize_tool_choice(
    tool_choice: Optional[Union[str, Dict[str, Any]]]
) -> Optional[Union[str, Dict[str, Any]]]:
    if tool_choice is None or isinstance(tool_choice, str):
        return tool_choice
    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function" and "name" in tool_choice and "function" not in tool_choice:
            return {"type": "function", "function": {"name": tool_choice["name"]}}
        if tool_choice.get("type") == "tool_search":
            return {"type": "function", "function": {"name": CLIENT_TOOL_SEARCH_NAME}}
    return tool_choice


def _convert_tools(
    raw_tools: Optional[List[Dict[str, Any]]]
) -> Tuple[Optional[List[ToolDefinition]], bool]:
    """Convert Responses API tools to ToolDefinition list.

    Returns (tools, has_native_tool_search_decl).
    """
    if raw_tools is None:
        return None, False

    converted: List[ToolDefinition] = []
    has_native_tool_search = False

    for raw in raw_tools:
        if not isinstance(raw, dict):
            raise ToolSearchError("Each tool entry must be an object.")
        ttype = raw.get("type")
        if ttype == "tool_search":
            execution = raw.get("execution", "server")
            if execution != "client":
                raise ToolSearchError(
                    "Only client-side tool_search (execution='client') is supported (defer_loading)."
                )
            has_native_tool_search = True
            converted.append(
                ToolDefinition(
                    type="function",
                    function=FunctionDefinition(
                        name=CLIENT_TOOL_SEARCH_NAME,
                        description=raw.get(
                            "description",
                            "Search available deferred tools by query.",
                        ),
                        parameters=raw.get(
                            "parameters",
                            {
                                "type": "object",
                                "properties": {
                                    "query": {"type": "string"},
                                    "max_results": {"type": "integer"},
                                },
                                "required": ["query"],
                            },
                        ),
                    ),
                )
            )
            continue

        if ttype != "function":
            raise ToolSearchError(f"Unsupported tool type '{ttype}' in /v1/responses.")

        if isinstance(raw.get("function"), dict):
            fn = raw["function"]
        else:
            fn = {
                "name": raw.get("name"),
                "description": raw.get("description"),
                "parameters": raw.get("parameters") or {},
            }
        if not isinstance(fn.get("name"), str) or not fn["name"].strip():
            raise ToolSearchError("Function tool must define a non-empty string 'name'.")

        converted.append(
            ToolDefinition(
                type="function",
                function=FunctionDefinition(
                    name=fn["name"],
                    description=fn.get("description"),
                    parameters=fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {},
                ),
                defer_loading=raw.get("defer_loading"),
            )
        )

    return converted, has_native_tool_search


def _extract_search_output_references(raw_tools: Any) -> List[Dict[str, Any]]:
    """Extract tool_reference parts from a `tool_search_output` item's `tools` array."""
    if not isinstance(raw_tools, list) or not raw_tools:
        raise ToolSearchError(
            "tool_search_output must include a non-empty 'tools' array (defer_loading)."
        )
    refs: List[Dict[str, Any]] = []
    for entry in raw_tools:
        if not isinstance(entry, dict):
            raise ToolSearchError(
                "Each entry in tool_search_output.tools must be an object (defer_loading)."
            )
        etype = entry.get("type")
        if etype == "tool_reference":
            refs.append({"type": "tool_reference", "tool_name": entry.get("tool_name")})
        elif etype == "function":
            name = (
                entry["function"].get("name")
                if isinstance(entry.get("function"), dict)
                else entry.get("name")
            )
            refs.append({"type": "tool_reference", "tool_name": name})
        else:
            raise ToolSearchError(
                f"Unsupported entry type '{etype}' in tool_search_output.tools (defer_loading)."
            )
    return refs


def _add_tool_call(
    messages: List[Message], turn: Optional[Message], call: Dict[str, Any]
) -> Message:
    """
    Add a call to the assistant turn it belongs to: the Responses API gives each parallel call (and the turn's text)
    its own output item, while the turn is one assistant message, as this server stores its replies. Splitting a
    turn into one message per call would make a resent history miss the stored one and restart the session's worker.
    """
    if turn is None:
        turn = Message(role="assistant", content=None, tool_calls=[])
        messages.append(turn)
    turn.tool_calls = (turn.tool_calls or []) + [call]
    return turn


def _convert_input_to_messages(
    req: ResponsesRequest,
) -> List[Message]:
    messages: List[Message] = []
    if req.instructions:
        messages.append(Message(role="system", content=req.instructions))

    if isinstance(req.input, str):
        messages.append(Message(role="user", content=req.input))
        return messages

    # The assistant message the current run of assistant output items belongs to (None between turns).
    turn: Optional[Message] = None
    for item in req.input:
        if not isinstance(item, dict):
            raise ToolSearchError("Each input item must be an object.")
        itype = item.get("type")
        if itype not in ("function_call", "tool_search_call"):
            turn = None

        if itype == "function_call":
            call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex}"
            name = item.get("name", "")
            args = item.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, separators=(",", ":"))
            turn = _add_tool_call(messages, turn, {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": args},
            })
            continue

        if itype == "tool_search_call":
            call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex}"
            args = item.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, separators=(",", ":"))
            turn = _add_tool_call(messages, turn, {
                "id": call_id,
                "type": "function",
                "function": {"name": CLIENT_TOOL_SEARCH_NAME, "arguments": args},
            })
            continue

        if itype == "function_call_output":
            call_id = item.get("call_id")
            if not call_id:
                raise ToolSearchError("function_call_output requires 'call_id'.")
            messages.append(
                Message.model_validate(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": item.get("output", ""),
                    }
                )
            )
            continue

        if itype == "tool_search_output":
            call_id = item.get("call_id")
            if not call_id:
                raise ToolSearchError("tool_search_output requires 'call_id' (defer_loading).")
            refs = _extract_search_output_references(item.get("tools"))
            messages.append(
                Message.model_validate(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": refs,
                    }
                )
            )
            continue

        # Standard message item (either type == "message" or shorthand with "role").
        if itype in (None, "message") and "role" in item:
            role = item["role"]
            if role == "developer":
                role = "system"
            messages.append(
                Message.model_validate(
                    {
                        "role": role,
                        "content": _extract_message_content(item.get("content")),
                    }
                )
            )
            if role == "assistant":
                turn = messages[-1]
            continue

        raise ToolSearchError(f"Unsupported input item type '{itype}' in /v1/responses.")

    return messages


def responses_to_chat_request(
    req: ResponsesRequest,
    session_id: Optional[str] = None,
) -> Tuple[ChatCompletionRequest, bool]:
    """Translate a ResponsesRequest into a ChatCompletionRequest.

    Returns (chat_request, has_native_tool_search_decl).
    """
    tools, has_native_tool_search = _convert_tools(req.tools)
    messages = _convert_input_to_messages(req)
    effort = (req.reasoning or {}).get("effort") if isinstance(req.reasoning, dict) else None

    chat_req = ChatCompletionRequest(
        model=req.model,
        messages=messages,
        tools=tools,
        tool_choice=_normalize_tool_choice(req.tool_choice),
        parallel_tool_calls=req.parallel_tool_calls,
        reasoning_effort=effort,
        temperature=req.temperature if req.temperature is not None else 1.0,
        top_p=req.top_p if req.top_p is not None else 1.0,
        max_tokens=req.max_output_tokens,
        stream=bool(req.stream),
        user=req.user,
        session_id=session_id,
        prompt_cache_key=req.prompt_cache_key,
    )
    return chat_req, has_native_tool_search


def format_responses_usage(usage: Optional[Usage]) -> Optional[Dict[str, Any]]:
    if usage is None:
        return None
    cached_tokens = (getattr(usage, "prompt_tokens_details", None) or {}).get("cached_tokens", 0)
    reasoning_tokens = (getattr(usage, "completion_tokens_details", None) or {}).get(
        "reasoning_tokens", 0
    )
    return {
        "input_tokens": usage.prompt_tokens,
        "input_tokens_details": {"cached_tokens": int(cached_tokens or 0)},
        "output_tokens": usage.completion_tokens,
        "output_tokens_details": {"reasoning_tokens": int(reasoning_tokens or 0)},
        "total_tokens": usage.total_tokens,
        **({"cost": usage.cost} if getattr(usage, "cost", None) is not None else {}),
    }


def _output_items_from_message(
    message: Message,
    has_native_tool_search: bool,
) -> Tuple[List[Dict[str, Any]], str]:
    items: List[Dict[str, Any]] = []
    output_text = ""

    if message.tool_calls:
        for call in message.tool_calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            call_id = call.get("id") or f"call_{uuid.uuid4().hex}"
            if has_native_tool_search and name == CLIENT_TOOL_SEARCH_NAME:
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_args = {"query": str(raw_args)}
                items.append(
                    {
                        "id": f"tsc_{uuid.uuid4().hex[:16]}",
                        "type": "tool_search_call",
                        "status": "completed",
                        "call_id": call_id,
                        "execution": "client",
                        "arguments": parsed_args,
                    }
                )
            else:
                items.append(
                    {
                        "id": f"fc_{uuid.uuid4().hex[:16]}",
                        "type": "function_call",
                        "status": "completed",
                        "call_id": call_id,
                        "name": name,
                        "arguments": raw_args if isinstance(raw_args, str) else json.dumps(raw_args),
                    }
                )
    else:
        output_text = message.content or ""
        items.append(
            {
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": output_text,
                        "annotations": [],
                    }
                ],
            }
        )

    return items, output_text


def build_responses_payload(
    response_id: str,
    req: ResponsesRequest,
    chat_response: ChatCompletionResponse,
    has_native_tool_search: bool = False,
) -> Dict[str, Any]:
    """Convert a ChatCompletionResponse into an OpenAI Responses API object."""
    message = chat_response.choices[0].message
    output_items, output_text = _output_items_from_message(message, has_native_tool_search)
    return {
        "id": response_id,
        "object": "response",
        "created_at": chat_response.created or int(datetime.now().timestamp()),
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": req.instructions,
        "model": req.model,
        "output": output_items,
        "output_text": output_text,
        "parallel_tool_calls": req.parallel_tool_calls,
        "previous_response_id": req.previous_response_id,
        "tool_choice": req.tool_choice if req.tool_choice is not None else "auto",
        "tools": req.tools or [],
        "usage": format_responses_usage(chat_response.usage),
    }


def _sse(event_type: str, data: Dict[str, Any]) -> str:
    return f"event: {event_type}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n"


async def stream_responses_payload(payload: Dict[str, Any]) -> AsyncGenerator[str, None]:
    """Emit standard OpenAI Responses API SSE events for a completed response payload."""
    base_in_progress = {
        **payload,
        "status": "in_progress",
        "output": [],
        "output_text": "",
        "usage": None,
    }
    yield _sse("response.created", {"type": "response.created", "response": base_in_progress})
    yield _sse("response.in_progress", {"type": "response.in_progress", "response": base_in_progress})

    for out_idx, item in enumerate(payload.get("output", [])):
        itype = item.get("type")
        if itype == "message":
            text = ""
            if item.get("content"):
                text = item["content"][0].get("text", "")
            added_item = {**item, "status": "in_progress", "content": []}
            yield _sse(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": out_idx,
                    "item": added_item,
                },
            )
            empty_part = {"type": "output_text", "text": "", "annotations": []}
            yield _sse(
                "response.content_part.added",
                {
                    "type": "response.content_part.added",
                    "item_id": item["id"],
                    "output_index": out_idx,
                    "content_index": 0,
                    "part": empty_part,
                },
            )
            if text:
                yield _sse(
                    "response.output_text.delta",
                    {
                        "type": "response.output_text.delta",
                        "item_id": item["id"],
                        "output_index": out_idx,
                        "content_index": 0,
                        "delta": text,
                    },
                )
            yield _sse(
                "response.output_text.done",
                {
                    "type": "response.output_text.done",
                    "item_id": item["id"],
                    "output_index": out_idx,
                    "content_index": 0,
                    "text": text,
                },
            )
            yield _sse(
                "response.content_part.done",
                {
                    "type": "response.content_part.done",
                    "item_id": item["id"],
                    "output_index": out_idx,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": text, "annotations": []},
                },
            )
            yield _sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": out_idx,
                    "item": item,
                },
            )
        elif itype == "function_call":
            added_item = {**item, "status": "in_progress", "arguments": ""}
            yield _sse(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": out_idx,
                    "item": added_item,
                },
            )
            args = item.get("arguments", "")
            if args:
                yield _sse(
                    "response.function_call_arguments.delta",
                    {
                        "type": "response.function_call_arguments.delta",
                        "item_id": item["id"],
                        "output_index": out_idx,
                        "delta": args,
                    },
                )
            yield _sse(
                "response.function_call_arguments.done",
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": item["id"],
                    "output_index": out_idx,
                    "arguments": args,
                },
            )
            yield _sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": out_idx,
                    "item": item,
                },
            )
        else:
            # tool_search_call or any other item
            added_item = {**item, "status": "in_progress"}
            yield _sse(
                "response.output_item.added",
                {
                    "type": "response.output_item.added",
                    "output_index": out_idx,
                    "item": added_item,
                },
            )
            yield _sse(
                "response.output_item.done",
                {
                    "type": "response.output_item.done",
                    "output_index": out_idx,
                    "item": item,
                },
            )

    yield _sse("response.completed", {"type": "response.completed", "response": payload})
