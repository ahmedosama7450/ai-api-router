"""An empty worker reply (no content, no tool call) is salvaged, repaired once, or refused with a 502 (Phase 6)."""
import asyncio
import json
import logging

import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock

from claude_cli import ClaudeCodeCLI
from test_claude_worker import FakeClaudeProcess
from test_usage_and_responses import TOOL, USAGE

EMPTY = {"content": "", "tool_calls": []}
CALL = {"content": "", "tool_calls": [{"name": "get_weather", "arguments": {"city": "Cairo"}}]}


def _worker(monkeypatch, turns):
    """turns: (structured_output, raw) per worker turn."""
    import main
    calls = []

    async def completion(**kwargs):
        calls.append(kwargs)
        structured, raw = turns[len(calls) - 1]
        yield {"type": "usage", "usage": USAGE}
        yield {"type": "result", "structured_output": structured, "raw": raw}

    closed = AsyncMock()
    monkeypatch.setattr(main.claude_worker_cli, "run_completion", completion)
    monkeypatch.setattr(main.claude_worker_cli, "close_session", closed)
    monkeypatch.setattr(main.claude_cli, "close_session", AsyncMock())
    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    return main, calls, closed


def _body(key):
    return {"model": "opus", "instructions": "SYS", "stream": True, "store": False, "prompt_cache_key": key,
            "tools": [{"type": "function", **TOOL["function"]}],
            "input": [{"role": "user", "content": "Weather in Cairo?"}]}


def _post(client, body):
    with client.stream("POST", "/v1/responses", json=body) as response:
        if response.status_code != 200:
            return response.status_code, response.read().decode()
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]
    return 200, events[-1]["response"]


def test_empty_reply_is_repaired_by_one_more_turn(monkeypatch, caplog):
    raw = {"assistant": [{"type": "thinking", "chars": 500}, {"type": "text", "text": "private assistant text"},
                         {"type": "tool_use", "name": "get_weather", "input": {"city": "private tool argument"}},
                         {"type": "tool_use", "name": "StructuredOutput", "input": EMPTY}],
           "result": "private result text"}
    main, calls, closed = _worker(monkeypatch, [(EMPTY, raw), (CALL, None)])
    caplog.set_level(logging.WARNING, logger="main")
    with TestClient(main.app) as client:
        status, response = _post(client, _body("e1"))
    assert status == 200
    (call,) = response["output"]
    assert call["type"] == "function_call" and call["name"] == "get_weather"
    assert len(calls) == 2 and calls[1]["incremental_prompt"] == main.EMPTY_REPLY_NUDGE
    assert calls[1]["session_id"] == "e1" and calls[0]["context_key"] == calls[1]["context_key"]
    assert response["usage"]["output_tokens"] == 2 * USAGE["output_tokens"]  # both turns billed
    assert response["usage"]["cost"] == pytest.approx(2 * USAGE["cost_usd"])
    assert "outcome=detected" in caplog.text and "outcome=repaired" in caplog.text
    assert "private assistant text" not in caplog.text
    assert "private tool argument" not in caplog.text
    assert "private result text" not in caplog.text
    assert closed.await_count == 1  # only the first request's check for a stale worker
    main.session_manager.delete_session("e1")


def test_reply_written_but_not_returned_is_salvaged(monkeypatch):
    raw = {"assistant": [{"type": "tool_use", "name": "StructuredOutput", "input": CALL},
                         {"type": "tool_use", "name": "StructuredOutput", "input": EMPTY}], "result": ""}
    main, calls, _ = _worker(monkeypatch, [(EMPTY, raw)])
    with TestClient(main.app) as client:
        status, response = _post(client, _body("e2"))
    assert status == 200 and len(calls) == 1
    assert response["output"][0]["name"] == "get_weather"
    main.session_manager.delete_session("e2")


def test_json_text_block_is_salvaged_but_a_tool_not_offered_is_not(monkeypatch):
    import main
    from agy_tools import parse_tool_result
    from models import ChatCompletionRequest
    request = ChatCompletionRequest(model="opus", messages=[{"role": "user", "content": "Weather in Cairo?"}],
                                    tools=[TOOL])
    parse = lambda output: parse_tool_result(output, request)  # noqa: E731
    fenced = {"assistant": [{"type": "text", "text": "```json\n" + json.dumps(CALL) + "\n```"}]}
    content, calls = main.salvage_tool_result(fenced, parse)
    assert content is None and calls[0]["function"]["name"] == "get_weather"
    bad = {"assistant": [{"type": "tool_use", "input": {"content": "", "tool_calls": [
        {"name": "rm_rf", "arguments": {}}]}}], "result": "   "}
    assert main.salvage_tool_result(bad, parse) is None
    assert main.salvage_tool_result(None, parse) is None


def test_empty_twice_is_a_502_and_the_retry_starts_a_fresh_worker(monkeypatch, caplog):
    retry_raw = {"assistant": [{"type": "text", "text": "private retry text"},
                              {"type": "tool_use", "input": {"city": "private retry tool argument"}}]}
    main, calls, closed = _worker(monkeypatch, [(EMPTY, {"assistant": []}), (EMPTY, retry_raw), (CALL, None)])
    caplog.set_level(logging.WARNING, logger="main")
    body = _body("e3")
    with TestClient(main.app) as client:
        status, detail = _post(client, body)
        assert status == 502 and "empty reply" in detail and "not offered" not in detail  # not ADT's unknown_tool
        assert closed.await_count == 2 and closed.await_args.args == ("e3",)  # the stale check, then the reset
        assert main.session_manager.get_session("e3").messages[1:] == []  # only the system text stays stored
        status, response = _post(client, body)  # the client's retry: same request
    assert status == 200 and response["output"][0]["name"] == "get_weather"
    assert "outcome=failed" in caplog.text
    assert "private retry text" not in caplog.text
    assert "private retry tool argument" not in caplog.text
    assert "Weather in Cairo?" in calls[2]["incremental_prompt"]
    main.session_manager.delete_session("e3")


@pytest.mark.asyncio
async def test_worker_returns_the_turns_raw_output_with_the_structured_one(monkeypatch):
    class Process(FakeClaudeProcess):
        def write(self, data):
            self.turns.append(json.loads(data))
            for event in (
                {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "hmm"}]}},
                {"type": "assistant", "message": {"content": [
                    {"type": "text", "text": "plan"},
                    {"type": "tool_use", "name": "StructuredOutput", "input": EMPTY}]}},
                {"type": "result", "subtype": "success", "is_error": False, "structured_output": EMPTY,
                 "result": "", "num_turns": 2, "stop_reason": "end_turn"},
            ):
                self.events.put_nowait((json.dumps(event) + "\n").encode())

    async def start(*args, **kwargs):
        return Process()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
    cli = ClaudeCodeCLI(timeout=30000)
    chunks = [c async for c in cli.run_completion("p", session_id="w", structured_schema={"type": "object"},
                                                  external_tools=True, context_key="k")]
    (result,) = [c for c in chunks if c.get("type") == "result"]
    assert result["structured_output"] == EMPTY
    assert result["raw"] == {"assistant": [{"type": "thinking", "chars": 3}, {"type": "text", "text": "plan"},
                                           {"type": "tool_use", "name": "StructuredOutput", "input": EMPTY}],
                             "result": "", "num_turns": 2, "stop_reason": "end_turn"}
    await cli.close_session("w")
