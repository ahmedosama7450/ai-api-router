"""Persistent Claude Code CLI worker for OpenAI-compatible chat requests."""

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional


logger = logging.getLogger(__name__)
CLI_EVENT_LINE_LIMIT = 16 * 1024 * 1024


def turn_usage(result: Dict[str, Any], previous_total_cost: float) -> Optional[Dict[str, Any]]:
    """
    This turn's token usage from a CLI result event. The event's `usage` covers the turn (all its API calls), while
    `total_cost_usd` is cumulative for the worker process, so the turn's cost is the difference.
    """
    raw = result.get("usage")
    if not isinstance(raw, dict):
        return None
    tokens = {key: int(raw.get(key) or 0) for key in (
        "input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")}
    total = result.get("total_cost_usd")
    cost = max(0.0, float(total) - previous_total_cost) if isinstance(total, (int, float)) else 0.0
    thinking = int((raw.get("output_tokens_details") or {}).get("thinking_tokens") or 0)
    return dict(tokens, thinking_tokens=thinking, cost_usd=cost, api_calls=len(raw.get("iterations") or []) or None,
                cache_creation=raw.get("cache_creation"))


def raw_assistant_blocks(event: Dict[str, Any]) -> List[Dict[str, Any]]:
    """An assistant event's content blocks as kept for diagnostics: text and tool input whole, thinking by size."""
    out = []
    for block in (event.get("message") or {}).get("content") or []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            out.append({"type": "text", "text": block.get("text") or ""})
        elif kind == "tool_use":
            out.append({"type": "tool_use", "name": block.get("name"), "input": block.get("input")})
        elif kind in ("thinking", "redacted_thinking"):
            out.append({"type": kind, "chars": len(block.get("thinking") or block.get("data") or "")})
        else:
            out.append({"type": kind})
    return out


class _ClaudeWorker:
    def __init__(self, session_id: Optional[str] = None):
        self.session_id = session_id
        self.lock = asyncio.Lock()
        self.process = None
        self.command = None
        self.context_key = None
        self.stderr_task = None
        self.last_used = time.monotonic()
        self.total_cost = 0.0  # the CLI's total_cost_usd so far (it is cumulative per process)


async def _stop_worker(worker: _ClaudeWorker, request_id: str = "shutdown", reason: str = "stop") -> None:
    process = worker.process
    if process is None:
        return
    logger.info("claude worker request=%s session=%r pid=%s action=close reason=%s",
                request_id, worker.session_id, getattr(process, "pid", None), reason)
    try:
        if process.returncode is None:
            process.kill()
            await asyncio.wait_for(process.wait(), timeout=5)
        if worker.stderr_task:
            try:
                await asyncio.wait_for(worker.stderr_task, timeout=5)
            except asyncio.TimeoutError:
                worker.stderr_task.cancel()
    finally:
        worker.process = None
        worker.command = None
        worker.stderr_task = None
        worker.total_cost = 0.0


class ClaudeCodeCLI:
    def __init__(self, timeout: int = 600000, cwd: Optional[str] = None):
        self.timeout = timeout / 1000
        self.cwd = Path(cwd) if cwd else Path.cwd()
        from auth import auth_manager, validate_claude_code_auth

        is_valid, auth_info = validate_claude_code_auth()
        if not is_valid:
            logger.warning("Claude Code authentication issues detected: %s", auth_info["errors"])
        self.claude_env_vars = auth_manager.get_claude_code_env_vars()
        self._workers: Dict[str, _ClaudeWorker] = {}
        self._workers_lock = asyncio.Lock()

    async def verify_cli(self) -> bool:
        try:
            process = await asyncio.create_subprocess_exec(
                "claude", "--version", stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE, cwd=str(self.cwd),
            )
            await asyncio.wait_for(process.communicate(), timeout=10)
            return process.returncode == 0
        except (OSError, asyncio.TimeoutError):
            logger.warning("Claude Code CLI is unavailable")
            return False

    async def close_session(self, session_id: str) -> None:
        async with self._workers_lock:
            worker = self._workers.pop(session_id, None)
        if worker:
            async with worker.lock:
                await _stop_worker(worker, reason="session_deleted")

    async def shutdown(self) -> None:
        async with self._workers_lock:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            async with worker.lock:
                await _stop_worker(worker)

    async def reap_idle(self, idle_seconds: float = 3600) -> None:
        now = time.monotonic()
        async with self._workers_lock:
            idle = [worker for worker in self._workers.values()
                    if worker.process is not None and now - worker.last_used >= idle_seconds]
        for worker in idle:
            async with worker.lock:
                if worker.process is not None and time.monotonic() - worker.last_used >= idle_seconds:
                    await _stop_worker(worker, reason="idle")

    async def run_completion(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        effort: Optional[str] = None,
        stream: bool = True,
        max_turns: int = 10,
        allowed_tools: Optional[List[str]] = None,
        disallowed_tools: Optional[List[str]] = None,
        session_id: Optional[str] = None,
        continue_session: bool = False,
        request_id: Optional[str] = None,
        incremental_prompt: Optional[str] = None,
        structured_schema: Optional[Dict[str, Any]] = None,
        external_tools: bool = False,
        context_key: Optional[str] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        command = [
            "claude", "--print", "--verbose", "--input-format", "stream-json",
            "--output-format", "stream-json", "--include-partial-messages",
            "--no-session-persistence", "--permission-prompts", "none",
            "--max-turns", str(max_turns),
        ]
        if model:
            command.extend(["--model", model])
        if effort:
            command.extend(["--effort", effort])
        if system_prompt:
            command.extend(["--system-prompt", system_prompt])
        elif external_tools or disallowed_tools:
            # Replace Claude Code's large built-in agent prompt when CLI tools are disabled.
            command.extend(["--system-prompt", "You are a helpful assistant."])
        if external_tools or disallowed_tools:
            # No Claude Code tools: also no MCP servers (claude.ai connectors join after the first turn, adding
            # their tool definitions and breaking the prompt cache) and no skill/command listing.
            command.extend(["--tools", "", "--strict-mcp-config", "--disable-slash-commands"])
        elif allowed_tools:
            command.extend(["--allowedTools", ",".join(allowed_tools)])
        if structured_schema is not None:
            command.extend(["--json-schema", json.dumps(structured_schema)])

        if session_id is not None:
            async with self._workers_lock:
                worker = self._workers.setdefault(session_id, _ClaudeWorker(session_id))
        else:
            worker = _ClaudeWorker()
        run_id = request_id or "unknown"
        async with worker.lock:
            if worker.process is not None and (
                worker.process.returncode is not None or worker.command != command
                # Tool prompts embed functions/system text in the prompt; restart when it changes.
                or worker.context_key != context_key
            ):
                await _stop_worker(worker, run_id, reason="settings_changed_or_exited")
            fresh = worker.process is None
            if fresh:
                worker.process = await asyncio.create_subprocess_exec(
                    *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE, cwd=str(self.cwd),
                    limit=CLI_EVENT_LINE_LIMIT,
                    env={**os.environ, **self.claude_env_vars},
                )
                worker.command = command
                worker.context_key = context_key
                worker.stderr_task = asyncio.create_task(worker.process.stderr.read())
                logger.info("claude worker request=%s session=%r pid=%s action=start model=%s effort=%s",
                            run_id, session_id, getattr(worker.process, "pid", None), model, effort)
            else:
                logger.info("claude worker request=%s session=%r pid=%s action=reuse",
                            run_id, session_id, getattr(worker.process, "pid", None))

            process = worker.process
            completed = False
            saw_result = False
            streamed_current_assistant = False
            native_calls: List[Dict[str, Any]] = []  # first native tool_use batch (the CLI rejects them all)
            raw_blocks: List[Dict[str, Any]] = []  # the turn's assistant output when a schema is set (diagnostics)
            deadline = time.monotonic() + self.timeout + 5
            try:
                turn = (
                    prompt
                    if fresh or session_id is None or incremental_prompt is None
                    else incremental_prompt
                )
                request = {"type": "user", "message": {"role": "user", "content": turn}}
                logger.info("claude worker request=%s session=%r action=turn_start", run_id, session_id)
                process.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
                await process.stdin.drain()
                if session_id is None:
                    process.stdin.close()

                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise asyncio.TimeoutError
                    line = await asyncio.wait_for(process.stdout.readline(), timeout=remaining)
                    if not line:
                        break
                    try:
                        event = json.loads(line.decode("utf-8-sig"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise RuntimeError("Claude Code CLI returned invalid JSON") from exc
                    event_type = event.get("type")
                    if structured_schema is not None and event_type in ("stream_event", "assistant"):
                        if event_type == "assistant":
                            raw_blocks += raw_assistant_blocks(event)
                        if event_type == "assistant" and not native_calls:
                            native_calls = [
                                {"name": block.get("name"), "arguments": block.get("input") or {}}
                                for block in event.get("message", {}).get("content", [])
                                if isinstance(block, dict) and block.get("type") == "tool_use"
                                and block.get("name") != "StructuredOutput"
                            ]
                        continue
                    if event_type == "stream_event":
                        inner = event.get("event") or {}
                        delta = inner.get("delta") or {}
                        if inner.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                            text = delta.get("text")
                            if text:
                                streamed_current_assistant = True
                                yield {"content": [{"type": "text", "text": text}]}
                    elif event_type == "assistant":
                        if not streamed_current_assistant:
                            blocks = event.get("message", {}).get("content", [])
                            text = "".join(block.get("text", "") for block in blocks
                                           if isinstance(block, dict) and block.get("type") == "text")
                            if text:
                                yield {"content": [{"type": "text", "text": text}]}
                        streamed_current_assistant = False
                    elif event_type == "result":
                        saw_result = True
                        logger.info("claude worker request=%s session=%r action=result subtype=%s cost=%s",
                                    run_id, session_id, event.get("subtype"), event.get("total_cost_usd"))
                        turn = turn_usage(event, worker.total_cost)
                        worker.total_cost = event.get("total_cost_usd") or worker.total_cost
                        if turn:
                            # num_turns: the CLI's model turns for this request; >1 means it re-read the context
                            logger.info("claude worker request=%s session=%r action=usage input=%s cache_read=%s "
                                        "cache_write=%s output=%s thinking=%s api_calls=%s num_turns=%s cost=%.6f",
                                        run_id, session_id, turn["input_tokens"], turn["cache_read_input_tokens"],
                                        turn["cache_creation_input_tokens"], turn["output_tokens"],
                                        turn["thinking_tokens"], turn["api_calls"], event.get("num_turns"),
                                        turn["cost_usd"])
                        if event.get("is_error") or event.get("subtype") != "success":
                            raise RuntimeError(event.get("result") or event.get("error") or "Claude Code CLI failed")
                        usage = event.get("usage")
                        if turn and isinstance(usage, dict):
                            # the CLI's raw usage plus this turn's cost (its total_cost_usd is cumulative) and thinking
                            usage = dict(usage)
                            if isinstance(event.get("total_cost_usd"), (int, float)):
                                usage["cost_usd"] = turn["cost_usd"]
                            if turn["thinking_tokens"]:
                                usage["thinking_tokens"] = turn["thinking_tokens"]
                        if structured_schema is not None:
                            structured_output = event.get("structured_output")
                            if not isinstance(structured_output, dict):
                                raise RuntimeError("Claude Code CLI did not return structured output")
                            payload: Dict[str, Any] = {
                                "type": "result",
                                "structured_output": structured_output,
                                "raw": {"assistant": raw_blocks, "result": event.get("result"),
                                        "num_turns": event.get("num_turns"), "stop_reason": event.get("stop_reason")},
                            }
                            if isinstance(usage, dict) and usage:
                                payload["usage"] = usage
                            if native_calls:
                                payload["native_tool_calls"] = native_calls
                            yield payload
                        elif isinstance(usage, dict) and usage:
                            yield {"type": "usage", "usage": usage}
                        completed = True
                        break
                if not saw_result:
                    if process.returncode is None:
                        await asyncio.wait_for(process.wait(), timeout=5)
                    detail = await worker.stderr_task
                    raise RuntimeError("Claude Code CLI returned no result: " +
                                       detail.decode("utf-8", errors="replace").strip()[-500:])
            except asyncio.TimeoutError as exc:
                raise RuntimeError("Claude Code CLI timed out") from exc
            finally:
                worker.last_used = time.monotonic()
                if session_id is None or not completed or native_calls:
                    # After a native call the worker's history holds the CLI's rejection, not the program's
                    # result: a fresh worker rebuilt from the conversation keeps both sides in agreement.
                    await _stop_worker(worker, run_id, reason="native_tool_call" if native_calls and completed
                                       else "request_end" if completed else "incomplete")

    @staticmethod
    def parse_claude_message(messages: List[Dict[str, Any]]) -> Optional[str]:
        return "".join(
            block["text"] for message in messages for block in message.get("content", [])
            if isinstance(block, dict) and block.get("type") == "text"
        ) or None
