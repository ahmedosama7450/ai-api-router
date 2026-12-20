import asyncio
import json

import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock

from claude_cli import ClaudeCodeCLI, turn_usage
from test_claude_worker import FakeClaudeProcess


def test_turn_usage_reports_turn_tokens_and_cost_delta():
    usage = turn_usage({"usage": {"input_tokens": 3, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 20,
                                  "output_tokens": 7, "iterations": [{}, {}], "output_tokens_details": {"thinking_tokens": 4}},
                        "total_cost_usd": 0.5}, 0.2)
    assert usage["input_tokens"] == 3 and usage["cache_read_input_tokens"] == 100
    assert usage["cache_creation_input_tokens"] == 20 and usage["output_tokens"] == 7
    assert usage["cost_usd"] == pytest.approx(0.3) and usage["api_calls"] == 2 and usage["thinking_tokens"] == 4
    assert turn_usage({"type": "result"}, 0) is None


@pytest.mark.asyncio
async def test_worker_yields_usage_per_turn_and_runs_without_mcp(monkeypatch):
    commands = []
    structured = {"content": "ok", "tool_calls": []}

    class Process(FakeClaudeProcess):
        def write(self, data):
            self.turns.append(json.loads(data))
            n = len(self.turns)
            result = {"type": "result", "subtype": "success", "is_error": False, "structured_output": structured,
                      "total_cost_usd": 0.1 * n,
                      "usage": {"input_tokens": 2, "cache_read_input_tokens": 1000 * (n - 1),
                                "cache_creation_input_tokens": 500, "output_tokens": 9}}
            self.events.put_nowait((json.dumps(result) + "\n").encode())

    async def start(*args, **kwargs):
        commands.append(args)
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    cli = ClaudeCodeCLI(timeout=30000)
    turns = []
    for _ in range(2):
        turns.append([c async for c in cli.run_completion(
            "p", session_id="u", incremental_prompt="p", structured_schema={"type": "object"},
            external_tools=True, context_key="k")])
    usage = [c["usage"] for turn in turns for c in turn if c.get("usage")]
    assert [u["cost_usd"] for u in usage] == pytest.approx([0.1, 0.1])  # delta of the cumulative total
    assert [u["cache_read_input_tokens"] for u in usage] == [0, 1000]
    assert len(commands) == 1
    assert "--strict-mcp-config" in commands[0] and "--disable-slash-commands" in commands[0]
    await cli.close_session("u")


TOOL = {"type": "function", "function": {"name": "get_weather", "description": "Weather of a city",
                                         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}
USAGE = {"input_tokens": 5, "cache_read_input_tokens": 9000, "cache_creation_input_tokens": 300,
         "output_tokens": 40, "thinking_tokens": 25, "cost_usd": 0.0123, "api_calls": 1}


def _fake_worker(monkeypatch, outputs):
    import main
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        yield {"type": "usage", "usage": USAGE}
        yield {"type": "result", "structured_output": outputs[len(calls) - 1]}

    monkeypatch.setattr(main.claude_worker_cli, "run_completion", completion)
    monkeypatch.setattr(main.claude_worker_cli, "close_session", AsyncMock())
    monkeypatch.setattr(main.claude_cli, "close_session", AsyncMock())
    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    return main, calls


def test_chat_tool_turns_send_catalogue_once_and_report_real_usage(monkeypatch):
    main, calls = _fake_worker(monkeypatch, [
        {"content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Cairo"}}]},
        {"content": "Sunny", "tool_calls": []},
    ])
    messages = [{"role": "system", "content": "SYSTEM TEXT"}, {"role": "user", "content": "Weather in Cairo?"}]
    with TestClient(main.app) as client:
        first = client.post("/v1/chat/completions", json={
            "model": "opus", "messages": messages, "tools": [TOOL], "prompt_cache_key": "c1"})
        assert first.status_code == 200, first.text
        usage = first.json()["usage"]
        assert usage["prompt_tokens"] == 9305 and usage["completion_tokens"] == 40
        assert usage["prompt_tokens_details"] == {"cached_tokens": 9000, "cache_write_tokens": 300}
        assert usage["cost"] == pytest.approx(0.0123)
        assert usage["completion_tokens_details"] == {"reasoning_tokens": 25}
        reply = first.json()["choices"][0]["message"]
        messages += [reply, {"role": "tool", "tool_call_id": reply["tool_calls"][0]["id"], "content": "31 C"}]
        with client.stream("POST", "/v1/chat/completions", json={
                "model": "opus", "messages": messages, "tools": [TOOL], "prompt_cache_key": "c1", "stream": True,
                "stream_options": {"include_usage": True}}) as second:
            chunks = [json.loads(line[6:]) for line in second.iter_lines()
                      if line.startswith("data: ") and line != "data: [DONE]"]
    assert chunks[-1]["choices"] == [] and chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 9000
    assert "get_weather" in calls[0]["prompt"] and "SYSTEM TEXT" in calls[0]["system_prompt"]
    incremental = calls[1]["incremental_prompt"]
    assert "31 C" in incremental
    assert "get_weather\", \"description" not in incremental and "SYSTEM TEXT" not in incremental
    assert calls[0]["context_key"] == calls[1]["context_key"]
    main.session_manager.delete_session("c1")


def test_responses_named_tool_choice(monkeypatch):
    main, calls = _fake_worker(monkeypatch, [
        {"content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Cairo"}}]},
    ])
    body = {
        "model": "opus",
        "input": "Weather in Cairo?",
        "tools": [{"type": "function", **TOOL["function"]}],
        "tool_choice": {"type": "function", "name": "get_weather"},
    }
    with TestClient(main.app) as client:
        result = client.post("/v1/responses", json=body)
        assert result.status_code == 200, result.text
        assert result.json()["output"][0]["name"] == "get_weather"
        unknown = client.post("/v1/responses", json={
            **body, "tool_choice": {"type": "function", "name": "unknown"},
        })
        assert unknown.status_code == 400, unknown.text
        assert "not offered" in unknown.text
    assert len(calls) == 1


@pytest.mark.parametrize("body", [
    [],
    {"model": "opus", "tools": [None]},
    {"model": "opus", "tools": [{"type": "function"}]},
    {"model": "opus", "input": [None]},
    {"model": "opus", "input": [{"role": "user", "content": [{"type": "input_text", "text": 123}]}]},
    {"model": "opus", "reasoning": ["high"]},
])
def test_responses_rejects_malformed_payload_before_starting_worker(monkeypatch, body):
    main, calls = _fake_worker(monkeypatch, [])
    with TestClient(main.app) as client:
        result = client.post("/v1/responses", json=body)
    assert result.status_code in (400, 422), result.text  # 422: FastAPI's schema validation
    assert calls == []


def test_responses_tool_search_round_trip(monkeypatch):
    main, calls = _fake_worker(monkeypatch, [
        {"content": "", "tool_calls": [{"name": "tool_search", "arguments": {"query": "select:get_weather"}}]},
        {"content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Cairo"}}]},
        {"content": "Sunny", "tool_calls": []},
    ])
    deferred = {"type": "function", "name": "get_weather", "description": "Weather of a city",
                "parameters": TOOL["function"]["parameters"], "defer_loading": True}
    tools = [{"type": "function", "name": "ask_user", "description": "Ask", "parameters": {"type": "object"}},
             deferred,
             {"type": "tool_search", "execution": "client", "description": "Load deferred tools",
              "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}]
    body = {"model": "opus", "instructions": "SYS", "tools": tools, "store": False, "stream": True,
            "include": ["reasoning.encrypted_content"], "reasoning": {"effort": "medium"},
            "prompt_cache_key": "r1", "input": [{"role": "user", "content": "Weather in Cairo?"}]}

    def post(client, body):
        with client.stream("POST", "/v1/responses", json=body) as response:
            assert response.status_code == 200, response.read()
            events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
        assert events[-1]["type"] == "response.completed"
        return events[-1]["response"]

    with TestClient(main.app) as client:
        first = post(client, body)
        (search_call,) = first["output"]
        assert search_call["type"] == "tool_search_call" and search_call["execution"] == "client"
        assert search_call["arguments"] == {"query": "select:get_weather"}
        assert first["usage"]["input_tokens_details"]["cached_tokens"] == 9000
        loaded = {k: v for k, v in deferred.items() if k != "defer_loading"}
        body["input"] += [{k: v for k, v in search_call.items() if k != "id"},
                          {"type": "tool_search_output", "call_id": search_call["call_id"], "execution": "client",
                           "status": "completed", "tools": [loaded]}]
        second = post(client, body)
        (call,) = second["output"]
        assert call["type"] == "function_call" and call["name"] == "get_weather"
        body["input"] += [{k: v for k, v in call.items() if k != "id"},
                          {"type": "function_call_output", "call_id": call["call_id"], "output": "31 C"}]
        third = post(client, body)
        assert third["output"][0]["content"][0]["text"] == "Sunny"
        refused = client.post("/v1/responses", json=dict(body, tools=[deferred]))
        assert refused.status_code == 400 and "defer_loading" in refused.text
    # deferred definitions stay out of the prompt until loaded; the worker's context never changes
    assert "Weather of a city" not in calls[0]["prompt"] and "ask_user" in calls[0]["prompt"]
    assert "Weather of a city" in calls[1]["incremental_prompt"]
    assert "31 C" in calls[2]["incremental_prompt"] and "Weather of a city" not in calls[2]["incremental_prompt"]
    assert calls[0]["context_key"] == calls[1]["context_key"] == calls[2]["context_key"]
    assert calls[0]["effort"] == "medium" and {c["session_id"] for c in calls} == {"r1"}
    main.session_manager.delete_session("r1")
