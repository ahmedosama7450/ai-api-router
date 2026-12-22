import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from agy_cli import AgyCLI
from session_manager import SessionManager
from test_agy_worker import FakeProcess


RESP_TOOL_SEARCH = {"type": "tool_search", "execution": "client"}

RESP_TOOL_A = {
    "type": "function",
    "name": "sa_size",
    "description": "Measure surface area size",
    "defer_loading": True,
    "parameters": {
        "type": "object",
        "properties": {"id": {"type": "string"}},
        "required": ["id"],
    },
}

RESP_TOOL_B = {
    "type": "function",
    "name": "sa_compute",
    "description": "Compute stress analysis",
    "defer_loading": True,
    "parameters": {
        "type": "object",
        "properties": {"load": {"type": "number"}},
        "required": ["load"],
    },
}

RESP_PLAIN_TOOL = {
    "type": "function",
    "name": "get_number",
    "description": "Return the test number",
    "parameters": {"type": "object", "properties": {}},
}


def _parse_sse(text: str):
    events = []
    current_event = None
    for line in text.splitlines():
        if line.startswith("event: "):
            current_event = line[7:].strip()
        elif line.startswith("data: "):
            events.append((current_event, json.loads(line[6:])))
    return events


def test_responses_text_non_streaming_and_streaming(monkeypatch):
    import main

    async def completion(**kwargs):
        yield {"content": [{"type": "text", "text": "Hello from responses!"}]}
        yield {
            "type": "usage",
            "usage": {"prompt_tokens": 12, "completion_tokens": 4, "total_tokens": 16},
        }

    monkeypatch.setattr(main.claude_cli, "run_completion", completion)
    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    monkeypatch.setattr(main.claude_worker_cli, "verify_cli", AsyncMock(return_value=True))

    with TestClient(main.app) as client:
        r = client.post(
            "/v1/responses",
            json={"model": "agy-default", "input": "Say hi."},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["object"] == "response"
        assert body["status"] == "completed"
        assert body["id"].startswith("resp_")
        assert body["output_text"] == "Hello from responses!"
        assert body["output"][0]["type"] == "message"
        assert body["output"][0]["content"][0]["type"] == "output_text"
        assert body["usage"]["input_tokens"] == 12
        assert body["usage"]["output_tokens"] == 4
        assert body["usage"]["total_tokens"] == 16

        s = client.post(
            "/v1/responses",
            json={"model": "agy-default", "input": "Say hi.", "stream": True},
        )
        assert s.status_code == 200, s.text
        events = _parse_sse(s.text)
        event_names = [name for name, _ in events]
        assert event_names[0] == "response.created"
        assert "response.output_text.delta" in event_names
        assert event_names[-1] == "response.completed"
        completed = events[-1][1]["response"]
        assert completed["output_text"] == "Hello from responses!"


def test_responses_tool_search_round_trip_with_previous_response_id(monkeypatch):
    import main

    processes = []

    class ResponsesToolSearchProcess(FakeProcess):
        def write(self, data):
            self.turns.append(json.loads(data))
            turn = len(self.turns)
            if turn == 1:
                output = {
                    "content": "",
                    "tool_calls": [{"name": "tool_search", "arguments": {"query": "size"}}],
                }
                usage = {
                    "prompt_tokens": 350,
                    "completion_tokens": 15,
                    "total_tokens": 365,
                    "prompt_tokens_details": {"cached_tokens": 0},
                }
            elif turn == 2:
                output = {
                    "content": "",
                    "tool_calls": [{"name": "sa_size", "arguments": {"id": "part-7"}}],
                }
                usage = {
                    "prompt_tokens": 430,
                    "completion_tokens": 14,
                    "total_tokens": 444,
                    "prompt_tokens_details": {"cached_tokens": 340},
                }
            else:
                output = {"content": "Area is 42.5 cm2.", "tool_calls": []}
                usage = {
                    "prompt_tokens": 470,
                    "completion_tokens": 10,
                    "total_tokens": 480,
                    "prompt_tokens_details": {"cached_tokens": 420},
                }
            self.events.put_nowait(
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "status": "SUCCESS",
                            "structured_output": output,
                            "usage": usage,
                        },
                    }
                ).encode()
                + b"\n"
            )

    async def spawn(*args, **kwargs):
        process = ResponsesToolSearchProcess()
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(main, "session_manager", SessionManager())
    monkeypatch.setattr(main, "claude_cli", AgyCLI(timeout=30000))
    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    monkeypatch.setattr(main.claude_worker_cli, "verify_cli", AsyncMock(return_value=True))
    main._response_sessions.clear()

    tools = [RESP_TOOL_SEARCH, RESP_TOOL_A, RESP_TOOL_B]
    with TestClient(main.app) as client:
        # Turn 1: client sends tool_search + deferred tools -> gets tool_search_call.
        r1 = client.post(
            "/v1/responses",
            json={
                "model": "agy-default",
                "instructions": "You are a CAD assistant.",
                "tools": tools,
                "input": "Measure part-7.",
            },
        )
        assert r1.status_code == 200, r1.text
        b1 = r1.json()
        assert len(b1["output"]) == 1
        tsc = b1["output"][0]
        assert tsc["type"] == "tool_search_call"
        assert tsc["execution"] == "client"
        assert tsc["arguments"] == {"query": "size"}

        # Turn 2: client replies with tool_search_output via previous_response_id -> gets function_call for sa_size.
        r2 = client.post(
            "/v1/responses",
            json={
                "model": "agy-default",
                "previous_response_id": b1["id"],
                "tools": tools,
                "input": [
                    {
                        "type": "tool_search_output",
                        "call_id": tsc["call_id"],
                        "execution": "client",
                        "status": "completed",
                        "tools": [RESP_TOOL_A],
                    }
                ],
            },
        )
        assert r2.status_code == 200, r2.text
        b2 = r2.json()
        fc = b2["output"][0]
        assert fc["type"] == "function_call"
        assert fc["name"] == "sa_size"
        assert json.loads(fc["arguments"]) == {"id": "part-7"}
        assert b2["usage"]["input_tokens_details"]["cached_tokens"] == 340

        # Turn 3: client replies with function_call_output -> final answer on same worker.
        r3 = client.post(
            "/v1/responses",
            json={
                "model": "agy-default",
                "previous_response_id": b2["id"],
                "tools": tools,
                "input": [
                    {
                        "type": "function_call_output",
                        "call_id": fc["call_id"],
                        "output": "42.5 cm2",
                    }
                ],
            },
        )
        assert r3.status_code == 200, r3.text
        assert r3.json()["output_text"] == "Area is 42.5 cm2."

    # Single persistent worker reused across all 3 turns.
    assert len(processes) == 1
    assert "sa_size" not in processes[0].turns[0]["message"]["content"]
    assert "sa_compute" not in processes[0].turns[0]["message"]["content"]
    assert '"name":"sa_size"' in processes[0].turns[1]["message"]["content"]
    assert "sa_compute" not in processes[0].turns[1]["message"]["content"]


def test_responses_streaming_function_call(monkeypatch):
    import main

    async def completion(**kwargs):
        yield {
            "type": "result",
            "structured_output": {
                "content": "",
                "tool_calls": [{"name": "get_number", "arguments": {}}],
            },
        }

    monkeypatch.setattr(main.claude_cli, "run_completion", completion)
    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    with TestClient(main.app) as client:
        resp = client.post(
            "/v1/responses",
            json={
                "model": "agy-default",
                "tools": [RESP_PLAIN_TOOL],
                "tool_choice": {"type": "function", "name": "get_number"},
                "input": "Get the number.",
                "stream": True,
            },
        )
    assert resp.status_code == 200, resp.text
    events = _parse_sse(resp.text)
    names = [name for name, _ in events]
    assert "response.output_item.added" in names
    assert "response.function_call_arguments.delta" in names
    assert "response.function_call_arguments.done" in names
    assert names[-1] == "response.completed"
    completed = events[-1][1]["response"]
    assert completed["output"][0]["type"] == "function_call"
    assert completed["output"][0]["name"] == "get_number"


def test_responses_validation_errors(monkeypatch):
    import main

    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    with TestClient(main.app) as client:
        # Unknown previous_response_id
        r1 = client.post(
            "/v1/responses",
            json={"model": "agy-default", "previous_response_id": "resp_missing", "input": "hi"},
        )
        assert r1.status_code == 400

        # Server-side tool_search execution rejected with defer_loading in message
        r2 = client.post(
            "/v1/responses",
            json={
                "model": "agy-default",
                "tools": [{"type": "tool_search", "execution": "server"}, RESP_TOOL_A],
                "input": "hi",
            },
        )
        assert r2.status_code == 400
        assert "defer_loading" in r2.text

        # tool_search_output naming an unknown tool
        r3 = client.post(
            "/v1/responses",
            json={
                "model": "agy-default",
                "tools": [RESP_TOOL_SEARCH, RESP_TOOL_A],
                "input": [
                    {
                        "type": "tool_search_output",
                        "call_id": "call_1",
                        "tools": [{"type": "function", "name": "unknown_tool"}],
                    }
                ],
            },
        )
        assert r3.status_code == 400
        assert "unknown_tool" in r3.text


def test_consecutive_function_calls_are_one_assistant_turn():
    from responses_api import ResponsesRequest, _convert_input_to_messages

    req = ResponsesRequest(
        model="haiku",
        input=[
            {"role": "user", "content": "go"},
            {"type": "function_call", "call_id": "c1", "name": "a", "arguments": "{}"},
            {"type": "function_call", "call_id": "c2", "name": "b", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "1"},
            {"type": "function_call_output", "call_id": "c2", "output": "2"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Next:"}]},
            {"type": "function_call", "call_id": "c3", "name": "a", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c3", "output": "3"},
            {"type": "function_call", "call_id": "c4", "name": "b", "arguments": "{}"},
        ],
    )
    messages = _convert_input_to_messages(req)
    shape = [(m.role, m.content, [c["id"] for c in m.tool_calls or []], m.tool_call_id) for m in messages]
    assert shape == [
        ("user", "go", [], None),
        ("assistant", None, ["c1", "c2"], None),
        ("tool", "1", [], "c1"),
        ("tool", "2", [], "c2"),
        ("assistant", "Next:", ["c3"], None),
        ("tool", "3", [], "c3"),
        ("assistant", None, ["c4"], None),
    ]
