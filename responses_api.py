"""
The subset of OpenAI's Responses API (POST /v1/responses) that agent clients use for function calling with
client-side tool search, on top of the chat-completions tool emulation.

A request is translated to a ChatCompletionRequest and runs through the same worker path. Tool search follows the
API's semantics: tools marked "defer_loading" stay out of the model's prompt; a {"type": "tool_search", "execution":
"client"} tool is offered to the model as a function named tool_search; the client runs the search and sends back a
tool_search_output item whose "tools" are the loaded definitions, which the model reads at that point of the
conversation and may then call by name. The tool list the worker sees never changes, so its prompt cache holds.

Requests are stateless (the whole input every time); the conversation is keyed for the worker by prompt_cache_key
or the X-Session-ID header, as for chat completions. store, include and previous_response_id are not supported
(store/include are ignored; previous_response_id is refused).
"""

import json
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from agy_tools import TOOL_SEARCH_NAME
from models import ChatCompletionRequest, ChatCompletionResponse, Usage


class ResponsesError(ValueError):
    pass


def _text(content: Any) -> str:
    if content is None or isinstance(content, str):
        return content or ""
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if text is not None and not isinstance(text, str):
                    raise ResponsesError("Message content text must be a string")
                parts.append(text or "")
            else:
                parts.append(part if isinstance(part, str) else "")
        return "\n".join(parts)
    return json.dumps(content)


def _function_tool(tool: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "function", "function": {
        "name": tool["name"], "description": tool.get("description") or "",
        "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
    }}


def _objects(value: Any, field: str) -> List[Dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise ResponsesError(f"{field} must be an array of objects")
    return value


def _tool_name(tool: Dict[str, Any], field: str) -> str:
    name = tool.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ResponsesError(f"{field} requires a non-empty name")
    return name


def _tool_choice(choice: Any, available: set[str]) -> Any:
    """Translate Responses named tools to the shape used by Chat Completions."""
    if not isinstance(choice, dict):
        return choice
    nested = choice.get("function")
    kind = choice.get("type", "function" if isinstance(nested, dict) else None)
    if kind == "tool_search":
        name = TOOL_SEARCH_NAME
    elif kind == "function":
        choice_function = nested if isinstance(nested, dict) and "name" not in choice else choice
        name = _tool_name(choice_function, "tool_choice")
    else:
        raise ResponsesError("tool_choice must name a function or client tool_search")
    if name not in available:
        raise ResponsesError("tool_choice names a function that was not offered")
    return {"type": "function", "function": {"name": name}}


def loaded_tools_text(tools: List[Dict[str, Any]]) -> str:
    """A tool_search_output as the model reads it: the loaded tools' definitions."""
    if not tools:
        return "No tools matched; nothing was loaded."
    lines = [f"<function>{json.dumps(_function_tool(tool)['function'], ensure_ascii=False)}</function>"
             for tool in tools]
    names = ", ".join(tool["name"] for tool in tools)
    return f"Loaded tools: {names}. Call them by name from now on.\n<functions>\n" + "\n".join(lines) + "\n</functions>"


def to_chat_request(body: Any) -> Tuple[ChatCompletionRequest, Dict[str, Any]]:
    """
    (the chat request, facts about the call the reply needs). Raises ResponsesError for what is not supported.
    """
    if not isinstance(body, dict):
        raise ResponsesError("Request body must be a JSON object")
    if body.get("previous_response_id"):
        raise ResponsesError("previous_response_id is not supported; send the whole input (store: false)")
    tools, deferred, search = [], set(), False
    for tool in _objects(body.get("tools"), "tools"):
        kind = tool.get("type")
        if kind == "function":
            name = _tool_name(tool, "function tool")
            if tool.get("defer_loading"):
                deferred.add(name)
            else:
                tools.append(_function_tool(tool))
        elif kind == "tool_search":
            if tool.get("execution") != "client":
                raise ResponsesError("only client-executed tool_search is supported")
            search = True
            tools.append({"type": "function", "function": {
                "name": TOOL_SEARCH_NAME, "description": tool.get("description") or "Load deferred tools.",
                "parameters": tool.get("parameters") or {"type": "object", "properties": {
                    "query": {"type": "string"}}, "required": ["query"]},
            }})
        else:
            raise ResponsesError(f"tool type {kind!r} is not supported")
    if deferred and not search:
        raise ResponsesError("defer_loading needs a tool_search tool")

    messages: List[Dict[str, Any]] = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})
    items = body.get("input")
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    else:
        items = _objects(items, "input")
    loaded: List[str] = []

    def assistant_with_calls() -> Dict[str, Any]:
        last = messages[-1] if messages else None
        if not (last and last["role"] == "assistant" and last.get("tool_calls") is not None):
            last = {"role": "assistant", "content": None, "tool_calls": []}
            messages.append(last)
        return last

    for item in items:
        kind = item.get("type") or ("message" if "role" in item else None)
        if kind == "message":
            role = item.get("role")
            if role in ("system", "developer"):
                messages.append({"role": "system", "content": _text(item.get("content"))})
            elif role in ("user", "assistant"):
                messages.append({"role": role, "content": _text(item.get("content"))})
            else:
                raise ResponsesError(f"input role {role!r} is not supported")
        elif kind in ("function_call", "tool_search_call"):
            if kind == "tool_search_call" and item.get("execution", "client") != "client":
                continue
            arguments = item.get("arguments")
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments or {}, separators=(",", ":"))
            assistant_with_calls()["tool_calls"].append({
                "id": item.get("call_id"), "type": "function",
                "function": {"name": item.get("name") if kind == "function_call" else TOOL_SEARCH_NAME,
                             "arguments": arguments},
            })
        elif kind == "function_call_output":
            messages.append({"role": "tool", "tool_call_id": item.get("call_id"), "content": _text(item.get("output"))})
        elif kind == "tool_search_output":
            found = _objects(item.get("tools"), "tool_search_output.tools")
            loaded.extend(_tool_name(tool, "tool_search_output tool") for tool in found)
            messages.append({"role": "tool", "tool_call_id": item.get("call_id"), "content": loaded_tools_text(found)})
        elif kind == "reasoning":
            continue  # this server returns none; a client's own reasoning items cannot be replayed to Claude
        else:
            raise ResponsesError(f"input item type {kind!r} is not supported")

    reasoning = body.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ResponsesError("reasoning must be an object")
    available = {tool["function"]["name"] for tool in tools} | set(loaded)
    request = ChatCompletionRequest(
        model=body.get("model"), messages=messages, tools=tools or None,
        tool_choice=_tool_choice(body.get("tool_choice"), available),
        parallel_tool_calls=body.get("parallel_tool_calls", True),
        reasoning_effort=(reasoning or {}).get("effort"), stream=bool(body.get("stream")),
        prompt_cache_key=body.get("prompt_cache_key"),
    )
    request._loaded_tools = list(dict.fromkeys(loaded))
    return request, {"search": search}


def output_items(response: ChatCompletionResponse, search: bool) -> List[Dict[str, Any]]:
    message = response.choices[0].message
    items: List[Dict[str, Any]] = []
    if message.content:
        items.append({"type": "message", "id": f"msg_{uuid.uuid4().hex}", "role": "assistant",
                      "status": "completed",
                      "content": [{"type": "output_text", "text": message.content, "annotations": []}]})
    for call in message.tool_calls or []:
        name, arguments = call["function"]["name"], call["function"]["arguments"]
        if search and name == TOOL_SEARCH_NAME:
            items.append({"type": "tool_search_call", "id": f"tsc_{uuid.uuid4().hex}", "call_id": call["id"],
                          "execution": "client", "status": "completed", "arguments": json.loads(arguments)})
        else:
            items.append({"type": "function_call", "id": f"fc_{uuid.uuid4().hex}", "call_id": call["id"],
                          "name": name, "arguments": arguments, "status": "completed"})
    return items


def responses_usage(usage: Optional[Usage]) -> Optional[Dict[str, Any]]:
    if usage is None:
        return None
    details = usage.prompt_tokens_details or {}
    out = {"input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
           "total_tokens": usage.total_tokens,
           "input_tokens_details": {"cached_tokens": details.get("cached_tokens", 0),
                                    "cache_write_tokens": details.get("cache_write_tokens", 0)},
           "output_tokens_details": {"reasoning_tokens": (usage.completion_tokens_details or {}).get("reasoning_tokens", 0)}}
    if usage.cost is not None:
        out["cost"] = usage.cost
    if usage.estimated:
        out["estimated"] = True
    return out


def response_object(response: ChatCompletionResponse, search: bool, response_id: str) -> Dict[str, Any]:
    return {"id": response_id, "object": "response", "created_at": int(time.time()), "status": "completed",
            "model": response.model, "output": output_items(response, search),
            "usage": responses_usage(response.usage), "store": False}


def sse_events(final: Dict[str, Any]):
    """The event stream of a finished response (the worker answers whole, so nothing streams earlier)."""
    sequence = 0

    def event(kind: str, **fields) -> str:
        nonlocal sequence
        sequence += 1
        # data-only lines: the event name is in "type" (older openai SDKs wrap named events in {"data", "event"})
        return f"data: {json.dumps(dict(type=kind, sequence_number=sequence, **fields))}\n\n"

    yield event("response.created", response=dict(final, status="in_progress", output=[], usage=None))
    for index, item in enumerate(final["output"]):
        yield event("response.output_item.added", output_index=index, item=dict(item, status="in_progress"))
        if item["type"] == "message":
            text = item["content"][0]["text"]
            yield event("response.output_text.delta", item_id=item["id"], output_index=index, content_index=0,
                        delta=text)
            yield event("response.output_text.done", item_id=item["id"], output_index=index, content_index=0,
                        text=text)
        yield event("response.output_item.done", output_index=index, item=item)
    yield event("response.completed", response=final)
