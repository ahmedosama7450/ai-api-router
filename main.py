import os
import json
import asyncio
import logging
import secrets
import string
import anyio
from collections import OrderedDict
from typing import Optional, AsyncGenerator, Dict, Any, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.security import HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from dotenv import load_dotenv

from models import (
    ChatCompletionRequest, 
    ChatCompletionResponse, 
    ChatCompletionStreamResponse,
    Choice, 
    Message, 
    Usage,
    StreamChoice,
    ErrorResponse,
    ErrorDetail,
    SessionInfo,
    SessionListResponse
)
from claude_cli import ClaudeCodeCLI
from agy_cli import AgyCLI
from agy_tools import (
    TOOL_RESULT_SCHEMA,
    build_incremental_tool_prompt,
    build_tool_context_key,
    build_tool_prompt,
    parse_tool_result,
    tool_system_prompt,
)
from tool_search import (
    ToolSearchError,
    expand_tool_search,
    resolve_tool_search_mode,
    validate_tool_search_request,
)
from responses_api import (
    ResponsesRequest,
    build_responses_payload,
    responses_to_chat_request,
    stream_responses_payload,
)
from message_adapter import MessageAdapter
from auth import verify_api_key, security, validate_claude_code_auth, get_claude_code_auth_info
from parameter_validator import ParameterValidator, CompatibilityReporter
from session_manager import session_manager
from auto_sessions import AutomaticSessionCache, CachedStreamingResponse

# Load environment variables
load_dotenv()
BACKEND = os.getenv("AGENT_BACKEND", "agy").lower()
if BACKEND not in {"claude", "agy"}:
    raise ValueError("AGENT_BACKEND must be 'claude' or 'agy'")

# Configure logging based on debug mode
DEBUG_MODE = os.getenv('DEBUG_MODE', 'false').lower() in ('true', '1', 'yes', 'on')
VERBOSE = os.getenv('VERBOSE', 'false').lower() in ('true', '1', 'yes', 'on')

# Set logging level based on debug/verbose mode
log_level = logging.DEBUG if (DEBUG_MODE or VERBOSE) else logging.INFO
logging.basicConfig(
    level=log_level,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variable to store runtime-generated API key
runtime_api_key = None

def generate_secure_token(length: int = 32) -> str:
    """Generate a secure random token for API authentication."""
    alphabet = string.ascii_letters + string.digits + '-_'
    return ''.join(secrets.choice(alphabet) for _ in range(length))

def prompt_for_api_protection() -> Optional[str]:
    """
    Interactively ask user if they want API key protection.
    Returns the generated token if user chooses protection, None otherwise.
    """
    # Don't prompt if API_KEY is already set via environment variable
    if os.getenv("API_KEY"):
        return None
    
    print("\n" + "="*60)
    print("🔐 API Endpoint Security Configuration")
    print("="*60)
    print("Would you like to protect your API endpoint with an API key?")
    print("This adds a security layer when accessing your server remotely.")
    print("")
    
    while True:
        try:
            choice = input("Enable API key protection? (y/N): ").strip().lower()
            
            if choice in ['', 'n', 'no']:
                print("✅ API endpoint will be accessible without authentication")
                print("="*60)
                return None
            
            elif choice in ['y', 'yes']:
                token = generate_secure_token()
                print("")
                print("🔑 API Key Generated!")
                print("="*60)
                print(f"API Key: {token}")
                print("="*60)
                print("📋 IMPORTANT: Save this key - you'll need it for API calls!")
                print("   Example usage:")
                print(f'   curl -H "Authorization: Bearer {token}" \\')
                print("        http://localhost:8000/v1/models")
                print("="*60)
                return token
            
            else:
                print("Please enter 'y' for yes or 'n' for no (or press Enter for no)")
                
        except (EOFError, KeyboardInterrupt):
            print("\n✅ Defaulting to no authentication")
            return None

# Keep both CLIs available; the request model chooses which worker receives it.
claude_cli = AgyCLI(
    timeout=int(os.getenv("MAX_TIMEOUT", "600000")),
    cwd=os.getenv("AGY_CWD"),
)
claude_worker_cli = ClaudeCodeCLI(
    timeout=int(os.getenv("MAX_TIMEOUT", "600000")),
    cwd=os.getenv("CLAUDE_CWD"),
)
CLAUDE_ALIASES = ("opus", "sonnet", "haiku")


async def close_cached_session(session_id: str) -> None:
    await claude_cli.close_session(session_id)
    if claude_worker_cli is not claude_cli:
        await claude_worker_cli.close_session(session_id)


auto_sessions = AutomaticSessionCache(session_manager, close_cached_session)

MAX_RESPONSE_SESSIONS = 1024
_response_sessions: "OrderedDict[str, str]" = OrderedDict()


def _record_response_session(response_id: str, session_id: Optional[str]) -> None:
    if not session_id:
        return
    _response_sessions[response_id] = session_id
    _response_sessions.move_to_end(response_id)
    while len(_response_sessions) > MAX_RESPONSE_SESSIONS:
        _response_sessions.popitem(last=False)


async def process_session_messages(request: ChatCompletionRequest):
    """Merge the request into its session; return (all messages, session id, messages new to the worker)."""
    all_messages, session_id, new_messages = session_manager.process_messages(
        request.messages, request.session_id
    )
    if session_id and len(new_messages) == len(all_messages):
        # The worker must see the whole conversation, so a live one from an older history is stale.
        await claude_cli.close_session(session_id)
        await claude_worker_cli.close_session(session_id)
    return all_messages, session_id, new_messages


def backend_for_model(model: str) -> str:
    return "claude" if model in CLAUDE_ALIASES else "agy"


def cli_for_model(model: str):
    return claude_worker_cli if model in CLAUDE_ALIASES else claude_cli


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Check both CLIs and start session cleanup."""
    logger.info("Verifying Antigravity and Claude Code CLIs...")
    
    # Validate authentication first
    auth_valid, auth_info = validate_claude_code_auth()
    
    if not auth_valid:
        logger.warning("Claude Code authentication is unavailable; Antigravity requests can still run")
        for error in auth_info.get('errors', []):
            logger.error(f"  - {error}")
        logger.warning("Authentication setup guide:")
        logger.warning("  1. For Anthropic API: Set ANTHROPIC_API_KEY")
        logger.warning("  2. For Bedrock: Set CLAUDE_CODE_USE_BEDROCK=1 + AWS credentials")
        logger.warning("  3. For Vertex AI: Set CLAUDE_CODE_USE_VERTEX=1 + GCP credentials")
    else:
        logger.info(f"✅ Claude Code authentication validated: {auth_info['method']}")
    
    for name, backend_cli in (("Antigravity", claude_cli), ("Claude Code", claude_worker_cli)):
        if await backend_cli.verify_cli():
            logger.info("%s CLI verified successfully", name)
        else:
            logger.warning("%s CLI is unavailable; its requests may fail", name)
    
    # Log debug information if debug mode is enabled
    if DEBUG_MODE or VERBOSE:
        logger.debug("🔧 Debug mode enabled - Enhanced logging active")
        logger.debug(f"🔧 Environment variables:")
        logger.debug(f"   DEBUG_MODE: {DEBUG_MODE}")
        logger.debug(f"   VERBOSE: {VERBOSE}")
        logger.debug(f"   PORT: {os.getenv('PORT', '8000')}")
        logger.debug(f"   CORS_ORIGINS: {os.getenv('CORS_ORIGINS', '[\"*\"]')}")
        logger.debug(f"   MAX_TIMEOUT: {os.getenv('MAX_TIMEOUT', '600000')}")
        logger.debug(f"   CLAUDE_CWD: {os.getenv('CLAUDE_CWD', 'Not set')}")
        logger.debug(f"🔧 Available endpoints:")
        logger.debug(f"   POST /v1/chat/completions - Main chat endpoint")
        logger.debug(f"   GET  /v1/models - List available models")
        logger.debug(f"   POST /v1/debug/request - Debug request validation")
        logger.debug(f"   GET  /v1/auth/status - Authentication status")
        logger.debug(f"   GET  /health - Health check")
        logger.debug(f"🔧 API Key protection: {'Enabled' if (os.getenv('API_KEY') or runtime_api_key) else 'Disabled'}")
    
    # Start session cleanup task
    session_manager.start_cleanup_task()
    async def reap_workers():
        while True:
            await asyncio.sleep(60)
            await auto_sessions.reap()
            await claude_cli.reap_idle()
            if claude_worker_cli is not claude_cli:
                await claude_worker_cli.reap_idle()

    worker_reaper = asyncio.create_task(reap_workers())
    
    yield
    
    # Cleanup on shutdown
    logger.info("Shutting down session manager...")
    if worker_reaper:
        worker_reaper.cancel()
        try:
            await worker_reaper
        except asyncio.CancelledError:
            pass
    await auto_sessions.shutdown()
    await claude_cli.shutdown()
    if claude_worker_cli is not claude_cli:
        await claude_worker_cli.shutdown()
    session_manager.shutdown()


# Create FastAPI app
app = FastAPI(
    title="Claude Code OpenAI API Wrapper",
    description="OpenAI-compatible API for Claude Code",
    version="1.0.0",
    lifespan=lifespan
)

# Configure CORS
cors_origins = json.loads(os.getenv("CORS_ORIGINS", '["*"]'))
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Add debug logging middleware
from starlette.middleware.base import BaseHTTPMiddleware

class DebugLoggingMiddleware(BaseHTTPMiddleware):
    """ASGI-compliant middleware for logging request/response details when debug mode is enabled."""
    
    async def dispatch(self, request: Request, call_next):
        if not (DEBUG_MODE or VERBOSE):
            return await call_next(request)
        
        # Log request details
        start_time = asyncio.get_event_loop().time()
        
        # Log basic request info
        logger.debug(f"🔍 Incoming request: {request.method} {request.url}")
        logger.debug(f"🔍 Headers: {dict(request.headers)}")
        
        # For POST requests, try to log body (but don't break if we can't)
        body_logged = False
        if request.method == "POST" and request.url.path.startswith("/v1/"):
            try:
                # Only attempt to read body if it's reasonable size and content-type
                content_length = request.headers.get("content-length")
                if content_length and int(content_length) < 100000:  # Less than 100KB
                    body = await request.body()
                    if body:
                        try:
                            import json as json_lib
                            parsed_body = json_lib.loads(body.decode())
                            logger.debug(f"🔍 Request body: {json_lib.dumps(parsed_body, indent=2)}")
                            body_logged = True
                        except:
                            logger.debug(f"🔍 Request body (raw): {body.decode()[:500]}...")
                            body_logged = True
            except Exception as e:
                logger.debug(f"🔍 Could not read request body: {e}")
        
        if not body_logged and request.method == "POST":
            logger.debug("🔍 Request body: [not logged - streaming or large payload]")
        
        # Process the request
        try:
            response = await call_next(request)
            
            # Log response details
            end_time = asyncio.get_event_loop().time()
            duration = (end_time - start_time) * 1000  # Convert to milliseconds
            
            logger.debug(f"🔍 Response: {response.status_code} in {duration:.2f}ms")
            
            return response
            
        except Exception as e:
            end_time = asyncio.get_event_loop().time()
            duration = (end_time - start_time) * 1000
            
            logger.debug(f"🔍 Request failed after {duration:.2f}ms: {e}")
            raise

# Add the debug middleware
app.add_middleware(DebugLoggingMiddleware)


# Custom exception handler for 422 validation errors
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle request validation errors with detailed debugging information."""
    
    # Log the validation error details
    logger.error(f"❌ Request validation failed for {request.method} {request.url}")
    logger.error(f"❌ Validation errors: {exc.errors()}")
    
    # Create detailed error response
    error_details = []
    for error in exc.errors():
        location = " -> ".join(str(loc) for loc in error.get("loc", []))
        error_details.append({
            "field": location,
            "message": error.get("msg", "Unknown validation error"),
            "type": error.get("type", "validation_error"),
            "input": error.get("input")
        })
    
    # If debug mode is enabled, include the raw request body
    debug_info = {}
    if DEBUG_MODE or VERBOSE:
        try:
            body = await request.body()
            if body:
                debug_info["raw_request_body"] = body.decode()
        except:
            debug_info["raw_request_body"] = "Could not read request body"
    
    error_response = {
        "error": {
            "message": "Request validation failed - the request body doesn't match the expected format",
            "type": "validation_error", 
            "code": "invalid_request_error",
            "details": error_details,
            "help": {
                "common_issues": [
                    "Missing required fields (model, messages)",
                    "Invalid field types (e.g. messages should be an array)",
                    "Invalid role values (must be 'system', 'user', or 'assistant')",
                    "Invalid parameter ranges (e.g. temperature must be 0-2)"
                ],
                "debug_tip": "Set DEBUG_MODE=true or VERBOSE=true environment variable for more detailed logging"
            }
        }
    }
    
    # Add debug info if available
    if debug_info:
        error_response["error"]["debug"] = debug_info
    
    return JSONResponse(
        status_code=422,
        content=error_response
    )


def _usage_from_chunks(
    chunks: List[Dict[str, Any]], fallback_prompt: str, fallback_completion: str
) -> Usage:
    """Extract real CLI token usage when available, falling back to character estimates."""
    raw = next(
        (chunk["usage"] for chunk in reversed(chunks) if isinstance(chunk.get("usage"), dict)),
        None,
    )
    if raw:
        extras: Dict[str, Any] = {}
        raw_prompt_details = raw.get("prompt_tokens_details") if isinstance(raw.get("prompt_tokens_details"), dict) else {}
        cached = (
            raw_prompt_details.get("cached_tokens")
            if raw_prompt_details.get("cached_tokens") is not None
            else raw.get("cache_read_input_tokens", raw.get("cached_tokens"))
        )
        if cached:
            extras["prompt_tokens_details"] = {"cached_tokens": int(cached)}
        written = raw.get("cache_creation_input_tokens")
        if written:
            extras.setdefault("prompt_tokens_details", {"cached_tokens": 0})["cache_write_tokens"] = int(written)
        if raw.get("cost_usd") is not None:
            extras["cost"] = round(float(raw["cost_usd"]), 8)  # the turn's USD cost as Claude Code computes it

        raw_comp_details = raw.get("completion_tokens_details") if isinstance(raw.get("completion_tokens_details"), dict) else {}
        reasoning = (
            raw_comp_details.get("reasoning_tokens")
            if raw_comp_details.get("reasoning_tokens") is not None
            else raw.get("reasoning_tokens", raw.get("thoughts_token_count", raw.get("thinking_tokens")))
        )
        if reasoning:
            extras["completion_tokens_details"] = {"reasoning_tokens": int(reasoning)}

        prompt_tokens = raw.get("prompt_tokens")
        if prompt_tokens is None and "input_tokens" in raw:
            prompt_tokens = (
                (raw.get("input_tokens") or 0)
                + (raw.get("cache_creation_input_tokens") or 0)
                + (raw.get("cache_read_input_tokens") or 0)
            )
        completion_tokens = raw.get("completion_tokens")
        if completion_tokens is None:
            completion_tokens = raw.get("output_tokens")
        total_tokens = raw.get("total_tokens")
        if prompt_tokens is not None and completion_tokens is not None:
            return Usage(
                prompt_tokens=int(prompt_tokens),
                completion_tokens=int(completion_tokens),
                total_tokens=int(
                    total_tokens if total_tokens is not None else prompt_tokens + completion_tokens
                ),
                **extras,
            )
        if total_tokens is not None:
            est_completion = MessageAdapter.estimate_tokens(fallback_completion)
            total = int(total_tokens)
            return Usage(
                prompt_tokens=max(0, total - est_completion),
                completion_tokens=min(total, est_completion),
                total_tokens=total,
                **extras,
            )
    prompt_tokens = MessageAdapter.estimate_tokens(fallback_prompt)
    completion_tokens = MessageAdapter.estimate_tokens(fallback_completion)
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


async def generate_agy_tool_completion(
    request: ChatCompletionRequest, request_id: str
) -> ChatCompletionResponse:
    """Ask the model's worker to choose from the caller's functions without running CLI tools."""
    tool_search_mode = resolve_tool_search_mode(backend_for_model(request.model), request.model)
    try:
        validate_tool_search_request(request.tools, request.messages, mode=tool_search_mode)
    except ToolSearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    all_messages, actual_session_id, new_messages = await process_session_messages(request)
    try:
        expansion = expand_tool_search(request.tools, all_messages, mode=tool_search_mode)
    except ToolSearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(request.tool_choice, dict):
        forced = (request.tool_choice.get("function") or {}).get("name")
        if forced not in {tool.function.name for tool in request.tools or []}:
            raise HTTPException(status_code=400, detail="tool_choice names a function that was not offered")
    expanded_all = expansion.messages
    expanded_new = expanded_all[len(all_messages) - len(new_messages):]
    prior_call_names = {
        call.get("id"): call.get("function", {}).get("name")
        for message in all_messages
        for call in message.tool_calls or []
    }
    for message in request.messages:
        if message.role == "tool":
            logger.info(
                "program tool result request=%s call=%s name=%s outcome=received",
                request_id, message.tool_call_id,
                prior_call_names.get(message.tool_call_id),
            )
    conversation, system_prompt = MessageAdapter.messages_to_prompt(expanded_all)
    prompt = build_tool_prompt(
        conversation, None, request, visible_tools=expansion.initial_tools
    )
    new_conversation, _ = MessageAdapter.messages_to_prompt(expanded_new)
    incremental_prompt = build_incremental_tool_prompt(
        new_conversation, request, visible_tools=expansion.initial_tools
    )
    context_key = build_tool_context_key(
        system_prompt, request, visible_tools=expansion.initial_tools
    )
    stored_count = len(all_messages) - len(new_messages)
    offered = {tool.function.name for tool in expansion.loaded_tools or []}

    def parse(structured_output: Dict[str, Any]):
        return parse_tool_result(structured_output, request, allowed_tools=expansion.loaded_tools)

    async def worker_turn(full_prompt: str, turn_prompt: str):
        structured_output, raw = None, None
        native_calls: List[Dict[str, Any]] = []
        chunks: List[Dict[str, Any]] = []
        async for chunk in cli_for_model(request.model).run_completion(
            prompt=full_prompt,
            system_prompt=tool_system_prompt(system_prompt),
            model=request.model,
            effort=request.agy_effort,
            structured_schema=TOOL_RESULT_SCHEMA,
            external_tools=True,
            request_id=request_id,
            stream=False,
            session_id=actual_session_id,
            incremental_prompt=turn_prompt,
            context_key=context_key,
        ):
            chunks.append(chunk)
            if chunk.get("type") == "result":
                structured_output, raw = chunk.get("structured_output"), chunk.get("raw")
                native_calls = chunk.get("native_tool_calls") or []
        if structured_output is None:
            raise HTTPException(status_code=502, detail="Worker returned no structured tool response")
        if (native_calls and not structured_output.get("tool_calls")
                and all(call["name"] in offered for call in native_calls)):
            # The model called program tools natively; the CLI rejected them, but they are what it asked for.
            logger.info("program tool native call rescued request=%s names=%s",
                        request_id, [call["name"] for call in native_calls])
            structured_output = {"content": "", "tool_calls": native_calls if request.parallel_tool_calls
                                 else native_calls[:1]}
        try:
            return parse(structured_output), raw, chunks
        except ValueError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    (content, tool_calls), raw, result_chunks = await worker_turn(prompt, incremental_prompt)
    if is_empty_reply(content, tool_calls):
        # An empty reply (no text, no tool call) ends a client's agent loop as if it were done (Phase 6 pilot:
        # 5/31 runs). Keep what the worker wrote, take a reply it made but did not return, else ask it once more.
        logger.warning("empty worker reply request=%s outcome=detected", request_id)
        salvaged = salvage_tool_result(raw, parse)
        if salvaged:
            content, tool_calls = salvaged
            logger.warning("empty worker reply request=%s outcome=salvaged tool_calls=%d", request_id,
                           len(tool_calls))
        else:
            (content, tool_calls), _, again = await worker_turn(
                f"{prompt}\n\n{EMPTY_REPLY_NUDGE}", EMPTY_REPLY_NUDGE)
            # a repaired reply bills both turns
            result_chunks = [{"usage": add_usage(_raw_usage(result_chunks), _raw_usage(again))}]
            outcome = "failed" if is_empty_reply(content, tool_calls) else "repaired"
            logger.warning("empty worker reply request=%s outcome=%s", request_id, outcome)
        if is_empty_reply(content, tool_calls):
            # A 5xx the client can retry: drop this turn from the session and the worker, so a resent request
            # starts a fresh worker with the whole conversation.
            if actual_session_id:
                session = session_manager.get_session(actual_session_id)
                if session:
                    session.messages = session.messages[:stored_count]
                await cli_for_model(request.model).close_session(actual_session_id)
            raise HTTPException(status_code=502, detail="Worker returned an empty reply (no content and no tool "
                                                        "calls) twice; retry the request")
    for call in tool_calls:
        logger.info(
            "program tool requested request=%s call=%s name=%s outcome=requested",
            request_id, call["id"], call["function"]["name"],
        )

    assistant_message = Message(
        role="assistant", content=content, tool_calls=tool_calls or None
    )
    if actual_session_id:
        session_manager.add_assistant_response(actual_session_id, assistant_message)
    usage = _usage_from_chunks(
        result_chunks, prompt, content or json.dumps(tool_calls)
    )
    cached_tokens = (
        (getattr(usage, "prompt_tokens_details", None) or {}).get("cached_tokens", 0)
    )
    logger.info(
        "program tool usage request=%s session=%r prompt_tokens=%d cached_tokens=%d "
        "completion_tokens=%d tool_search=%s loaded_tools=%d",
        request_id,
        actual_session_id,
        usage.prompt_tokens,
        cached_tokens,
        usage.completion_tokens,
        expansion.active,
        len(expansion.loaded_tools or []),
    )
    return ChatCompletionResponse(
        id=request_id,
        model=request.model,
        choices=[Choice(
            index=0, message=assistant_message,
            finish_reason="tool_calls" if tool_calls else "stop",
        )],
        usage=usage,
    )


EMPTY_REPLY_NUDGE = (
    "Your last reply was empty: content was an empty string and tool_calls was an empty array, so the calling "
    "program received nothing. Reply again to the same conversation as the JSON object: put the tool calls you "
    "intended in tool_calls, or your answer to the user in content."
)


def salvage_tool_result(raw: Optional[Dict[str, Any]], parse):
    """
    A non-empty {content, tool_calls} the worker wrote during the turn but did not return as its structured output
    (a structured-output tool call or a JSON text block), latest first; None when there is none.
    parse: the turn's parse_tool_result, so only offered tools are accepted.
    """
    candidates = []
    for block in (raw or {}).get("assistant") or []:
        if block.get("type") == "tool_use" and isinstance(block.get("input"), dict):
            candidates.append(block["input"])
        elif block.get("type") == "text":
            candidates.append(block.get("text"))
    candidates.append((raw or {}).get("result"))
    for candidate in reversed(candidates):
        if isinstance(candidate, str):
            text = candidate.strip()
            if text.startswith("```"):
                text = text.strip("`").partition("\n")[2]
            try:
                candidate = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                continue
        if not isinstance(candidate, dict):
            continue
        try:
            content, tool_calls = parse(candidate)
        except ValueError:
            continue
        if not is_empty_reply(content, tool_calls):
            return content, tool_calls
    return None


def is_empty_reply(content: Optional[str], tool_calls: List[Dict[str, Any]]) -> bool:
    return not tool_calls and not (content or "").strip()


def _raw_usage(chunks: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return next((chunk["usage"] for chunk in reversed(chunks) if isinstance(chunk.get("usage"), dict)), None)


def add_usage(first: Optional[Dict[str, Any]], second: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Two worker turns' raw usage as one: numeric counts both report are summed."""
    if not first or not second:
        return first or second
    out = dict(first)
    for key, value in second.items():
        if (isinstance(value, (int, float)) and not isinstance(value, bool)
                and isinstance(first.get(key), (int, float))):
            out[key] = first[key] + value
    return out


async def generate_agy_tool_stream(
    response: ChatCompletionResponse, request_id: str, include_usage: bool = False
) -> AsyncGenerator[str, None]:
    """Emit a valid OpenAI tool-call stream after the structured agy result."""
    choice = response.choices[0]
    role_chunk = ChatCompletionStreamResponse(
        id=request_id, model=response.model,
        choices=[StreamChoice(index=0, delta={"role": "assistant"})],
    )
    yield f"data: {role_chunk.model_dump_json(exclude_none=True)}\n\n"
    if choice.message.tool_calls:
        for index, call in enumerate(choice.message.tool_calls):
            chunk = ChatCompletionStreamResponse(
                id=request_id, model=response.model,
                choices=[StreamChoice(index=0, delta={
                    "tool_calls": [{"index": index, **call}]
                })],
            )
            yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
    else:
        chunk = ChatCompletionStreamResponse(
            id=request_id, model=response.model,
            choices=[StreamChoice(index=0, delta={"content": choice.message.content or ""})],
        )
        yield f"data: {chunk.model_dump_json(exclude_none=True)}\n\n"
    final_chunk = ChatCompletionStreamResponse(
        id=request_id, model=response.model,
        choices=[StreamChoice(index=0, delta={}, finish_reason=choice.finish_reason)],
    )
    yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"
    if include_usage and response.usage is not None:
        usage_chunk = ChatCompletionStreamResponse(
            id=request_id, model=response.model, choices=[], usage=response.usage
        )
        yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"
    yield "data: [DONE]\n\n"


async def _generate_streaming_response_impl(
    request: ChatCompletionRequest,
    request_id: str,
    claude_headers: Optional[Dict[str, Any]] = None
) -> AsyncGenerator[str, None]:
    """Generate SSE formatted streaming response."""
    backend = backend_for_model(request.model)
    backend_cli = cli_for_model(request.model)
    try:
        # Process messages with session management
        all_messages, actual_session_id, new_messages = await process_session_messages(request)
        
        # Convert messages to prompt
        prompt, system_prompt = MessageAdapter.messages_to_prompt(all_messages)
        
        # Filter content for unsupported features
        prompt = MessageAdapter.filter_content(prompt)
        new_prompt, _ = MessageAdapter.messages_to_prompt(new_messages)
        new_prompt = MessageAdapter.filter_content(new_prompt)
        if system_prompt:
            system_prompt = MessageAdapter.filter_content(system_prompt)
        
        # Get Claude Code SDK options from request
        claude_options = request.to_claude_options()
        
        # Merge with Claude-specific headers if provided
        if claude_headers:
            claude_options.update(claude_headers)
        
        # Validate model
        if backend == "claude" and claude_options.get('model'):
            ParameterValidator.validate_model(claude_options['model'])
        
        # Handle tools - disabled by default for OpenAI compatibility
        if not request.enable_tools:
            # Set disallowed_tools to all available tools to disable them
            disallowed_tools = ['Task', 'Bash', 'Glob', 'Grep', 'LS', 'exit_plan_mode', 
                                'Read', 'Edit', 'MultiEdit', 'Write', 'NotebookRead', 
                                'NotebookEdit', 'WebFetch', 'TodoRead', 'TodoWrite', 'WebSearch']
            claude_options['disallowed_tools'] = disallowed_tools
            claude_options['max_turns'] = 1  # Single turn for Q&A
            logger.info("Antigravity plan mode selected" if backend == "agy" else "Tools disabled (default behavior for OpenAI compatibility)")
        else:
            logger.info("Antigravity auto mode selected" if backend == "agy" else "Tools enabled by user request")
        
        # Run Claude Code
        chunks_buffer = []
        role_sent = False  # Track if we've sent the initial role chunk
        content_sent = False  # Track if we've sent any content
        
        async for chunk in backend_cli.run_completion(
            prompt=prompt,
            system_prompt=system_prompt,
            model=claude_options.get('model'),
            max_turns=claude_options.get('max_turns', 10),
            allowed_tools=claude_options.get('allowed_tools'),
            disallowed_tools=claude_options.get('disallowed_tools'),
            stream=True,
            effort=request.agy_effort,
            request_id=request_id,
            session_id=actual_session_id,
            incremental_prompt=new_prompt,
        ):
            chunks_buffer.append(chunk)
            
            # Check if we have an assistant message
            # Handle both old format (type/message structure) and new format (direct content)
            content = None
            if chunk.get("type") == "assistant" and "message" in chunk:
                # Old format: {"type": "assistant", "message": {"content": [...]}}
                message = chunk["message"]
                if isinstance(message, dict) and "content" in message:
                    content = message["content"]
            elif "content" in chunk and isinstance(chunk["content"], list):
                # New format: {"content": [TextBlock(...)]}  (converted AssistantMessage)
                content = chunk["content"]
            
            if content is not None:
                # Send initial role chunk if we haven't already
                if not role_sent:
                    initial_chunk = ChatCompletionStreamResponse(
                        id=request_id,
                        model=request.model,
                        choices=[StreamChoice(
                            index=0,
                            delta={"role": "assistant", "content": ""},
                            finish_reason=None
                        )]
                    )
                    yield f"data: {initial_chunk.model_dump_json()}\n\n"
                    role_sent = True
                
                # Handle content blocks
                if isinstance(content, list):
                    for block in content:
                        # Handle TextBlock objects from Claude Code SDK
                        if hasattr(block, 'text'):
                            raw_text = block.text
                        # Handle dictionary format for backward compatibility
                        elif isinstance(block, dict) and block.get("type") == "text":
                            raw_text = block.get("text", "")
                        else:
                            continue
                            
                        # Workers emit only assistant text, so preserve each delta exactly.
                        filtered_text = raw_text

                        if filtered_text:
                            # Create streaming chunk
                            stream_chunk = ChatCompletionStreamResponse(
                                id=request_id,
                                model=request.model,
                                choices=[StreamChoice(
                                    index=0,
                                    delta={"content": filtered_text},
                                    finish_reason=None
                                )]
                            )
                            
                            yield f"data: {stream_chunk.model_dump_json()}\n\n"
                            content_sent = True
                
                elif isinstance(content, str):
                    filtered_content = content

                    if filtered_content:
                        # Create streaming chunk
                        stream_chunk = ChatCompletionStreamResponse(
                            id=request_id,
                            model=request.model,
                            choices=[StreamChoice(
                                index=0,
                                delta={"content": filtered_content},
                                finish_reason=None
                            )]
                        )
                        
                        yield f"data: {stream_chunk.model_dump_json()}\n\n"
                        content_sent = True
        
        # Handle case where no role was sent (send at least role chunk)
        if not role_sent:
            # Send role chunk with empty content if we never got any assistant messages
            initial_chunk = ChatCompletionStreamResponse(
                id=request_id,
                model=request.model,
                choices=[StreamChoice(
                    index=0,
                    delta={"role": "assistant", "content": ""},
                    finish_reason=None
                )]
            )
            yield f"data: {initial_chunk.model_dump_json()}\n\n"
            role_sent = True
        
        # If we sent role but no content, send a minimal response
        if role_sent and not content_sent:
            fallback_chunk = ChatCompletionStreamResponse(
                id=request_id,
                model=request.model,
                choices=[StreamChoice(
                    index=0,
                    delta={"content": "I'm unable to provide a response at the moment."},
                    finish_reason=None
                )]
            )
            yield f"data: {fallback_chunk.model_dump_json()}\n\n"
        
        # Extract assistant response from all chunks for session storage
        assistant_content = None
        if chunks_buffer:
            assistant_content = backend_cli.parse_claude_message(chunks_buffer)
            if actual_session_id and assistant_content:
                assistant_message = Message(role="assistant", content=assistant_content)
                session_manager.add_assistant_response(actual_session_id, assistant_message)
        
        # Send final chunk with finish reason
        final_chunk = ChatCompletionStreamResponse(
            id=request_id,
            model=request.model,
            choices=[StreamChoice(
                index=0,
                delta={},
                finish_reason="stop"
            )]
        )
        yield f"data: {final_chunk.model_dump_json(exclude_none=True)}\n\n"
        if (request.stream_options or {}).get("include_usage"):
            usage = _usage_from_chunks(chunks_buffer, prompt, assistant_content or "")
            usage_chunk = ChatCompletionStreamResponse(
                id=request_id,
                model=request.model,
                choices=[],
                usage=usage,
            )
            yield f"data: {usage_chunk.model_dump_json(exclude_none=True)}\n\n"
        yield "data: [DONE]\n\n"
        
    except Exception as e:
        logger.error(f"Streaming error: {e}")
        error_chunk = {
            "error": {
                "message": str(e),
                "type": "streaming_error"
            }
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"


async def generate_streaming_response(
    request: ChatCompletionRequest,
    request_id: str,
    claude_headers: Optional[Dict[str, Any]] = None,
) -> AsyncGenerator[str, None]:
    async with session_manager.request_lock(request.session_id):
        async for event in _generate_streaming_response_impl(request, request_id, claude_headers):
            yield event


async def _chat_completions_impl(
    request_body: ChatCompletionRequest,
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
):
    """OpenAI-compatible chat completions endpoint."""
    backend = backend_for_model(request_body.model)
    backend_cli = cli_for_model(request_body.model)
    # Check FastAPI API key if configured
    await verify_api_key(request, credentials)
    
    # Validate Claude Code authentication
    auth_valid, auth_info = (True, {"method": "agy CLI"}) if backend == "agy" else validate_claude_code_auth()
    
    if not auth_valid:
        error_detail = {
            "message": "Claude Code authentication failed",
            "errors": auth_info.get('errors', []),
            "method": auth_info.get('method', 'none'),
            "help": "Check /v1/auth/status for detailed authentication information"
        }
        raise HTTPException(
            status_code=503,
            detail=error_detail
        )
    
    try:
        request_id = f"chatcmpl-{os.urandom(8).hex()}"
        
        # Extract Claude-specific parameters from headers
        claude_headers = ParameterValidator.extract_claude_headers(dict(request.headers))
        
        # Log compatibility info
        if logger.isEnabledFor(logging.DEBUG):
            compatibility_report = CompatibilityReporter.generate_compatibility_report(request_body)
            logger.debug(f"Compatibility report: {compatibility_report}")

        program_tools = (
            request_body.tools is not None
            or request_body.tool_choice is not None
            or any(message.role == "tool" for message in request_body.messages)
        )
        if program_tools:
            tool_response = await generate_agy_tool_completion(request_body, request_id)
            if request_body.stream:
                include_usage = bool((request_body.stream_options or {}).get("include_usage"))
                return StreamingResponse(
                    generate_agy_tool_stream(tool_response, request_id, include_usage=include_usage),
                    media_type="text/event-stream",
                )
            return tool_response
        
        if request_body.stream:
            # Return streaming response
            return StreamingResponse(
                generate_streaming_response(request_body, request_id, claude_headers),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                }
            )
        else:
            # Non-streaming response
            # Process messages with session management
            all_messages, actual_session_id, new_messages = await process_session_messages(request_body)
            
            logger.info(f"Chat completion: session_id={actual_session_id}, total_messages={len(all_messages)}")
            
            # Convert messages to prompt
            prompt, system_prompt = MessageAdapter.messages_to_prompt(all_messages)
            
            # Filter content
            prompt = MessageAdapter.filter_content(prompt)
            new_prompt, _ = MessageAdapter.messages_to_prompt(new_messages)
            new_prompt = MessageAdapter.filter_content(new_prompt)
            if system_prompt:
                system_prompt = MessageAdapter.filter_content(system_prompt)
            
            # Get Claude Code SDK options from request
            claude_options = request_body.to_claude_options()
            
            # Merge with Claude-specific headers
            if claude_headers:
                claude_options.update(claude_headers)
            
            # Validate model
            if backend == "claude" and claude_options.get('model'):
                ParameterValidator.validate_model(claude_options['model'])
            
            # Handle tools - disabled by default for OpenAI compatibility
            if not request_body.enable_tools:
                # Set disallowed_tools to all available tools to disable them
                disallowed_tools = ['Task', 'Bash', 'Glob', 'Grep', 'LS', 'exit_plan_mode', 
                                    'Read', 'Edit', 'MultiEdit', 'Write', 'NotebookRead', 
                                    'NotebookEdit', 'WebFetch', 'TodoRead', 'TodoWrite', 'WebSearch']
                claude_options['disallowed_tools'] = disallowed_tools
                claude_options['max_turns'] = 1  # Single turn for Q&A
                logger.info("Antigravity plan mode selected" if backend == "agy" else "Tools disabled (default behavior for OpenAI compatibility)")
            else:
                logger.info("Antigravity auto mode selected" if backend == "agy" else "Tools enabled by user request")
            
            # Collect all chunks
            chunks = []
            async for chunk in backend_cli.run_completion(
                prompt=prompt,
                system_prompt=system_prompt,
                model=claude_options.get('model'),
                max_turns=claude_options.get('max_turns', 10),
                allowed_tools=claude_options.get('allowed_tools'),
                disallowed_tools=claude_options.get('disallowed_tools'),
                stream=False,
                effort=request_body.agy_effort,
                request_id=request_id,
                session_id=actual_session_id,
                incremental_prompt=new_prompt,
            ):
                chunks.append(chunk)
            
            # Extract assistant message
            raw_assistant_content = backend_cli.parse_claude_message(chunks)
            
            if not raw_assistant_content:
                raise HTTPException(status_code=500, detail="No response from Claude Code")
            
            # Filter out tool usage and thinking blocks
            assistant_content = MessageAdapter.filter_content(raw_assistant_content)
            
            # Add assistant response to session if using session mode
            if actual_session_id:
                assistant_message = Message(role="assistant", content=assistant_content)
                session_manager.add_assistant_response(actual_session_id, assistant_message)
            
            # Create response
            response = ChatCompletionResponse(
                id=request_id,
                model=request_body.model,
                choices=[Choice(
                    index=0,
                    message=Message(role="assistant", content=assistant_content),
                    finish_reason="stop"
                )],
                usage=_usage_from_chunks(chunks, prompt, assistant_content),
            )
            
            return response
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Chat completion error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/chat/completions")
async def chat_completions(
    request_body: ChatCompletionRequest,
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
):
    # OpenAI clients key conversations with prompt_cache_key or an X-Session-ID header.
    request_body.session_id = (
        request_body.session_id or request.headers.get("x-session-id") or request_body.prompt_cache_key
    )
    await verify_api_key(request, credentials)
    tool_search_mode = resolve_tool_search_mode(
        backend_for_model(request_body.model), request_body.model
    )
    try:
        validate_tool_search_request(
            request_body.tools, request_body.messages, mode=tool_search_mode
        )
    except ToolSearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    automatic_id = None
    if request_body.session_id is None:
        automatic_id = await auto_sessions.reserve(
            request_body, ParameterValidator.extract_claude_headers(dict(request.headers))
        )
        request_body.session_id = automatic_id
    handed_to_stream = False
    success = False
    try:
        async with session_manager.request_lock(request_body.session_id):
            response = await _chat_completions_impl(request_body, request, credentials)
        if automatic_id and isinstance(response, StreamingResponse):
            response = CachedStreamingResponse(response, auto_sessions, automatic_id)
            handed_to_stream = True
        success = True
        return response
    finally:
        if automatic_id and not handed_to_stream:
            with anyio.CancelScope(shield=True):
                await auto_sessions.finish(automatic_id, success)


@app.post("/v1/responses")
async def create_response(
    request_body: ResponsesRequest,
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security),
):
    """OpenAI Responses API endpoint backed by the wrapper's persistent CLI workers."""
    await verify_api_key(request, credentials)

    session_id: Optional[str] = None
    if request_body.previous_response_id:
        session_id = _response_sessions.get(request_body.previous_response_id)
        if session_id is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown previous_response_id: {request_body.previous_response_id}",
            )
    else:
        session_id = request.headers.get("x-session-id") or request_body.prompt_cache_key

    try:
        chat_request, has_native_tool_search = responses_to_chat_request(
            request_body, session_id=session_id
        )
    except (ToolSearchError, ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    tool_search_mode = resolve_tool_search_mode(
        backend_for_model(chat_request.model), chat_request.model
    )
    try:
        validate_tool_search_request(
            chat_request.tools, chat_request.messages, mode=tool_search_mode
        )
    except ToolSearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Run the underlying completion non-streaming so we can format the Responses object
    # and emit standard Responses SSE events cleanly when stream=True.
    want_stream = bool(request_body.stream)
    chat_request.stream = False

    if chat_request.session_id is None:
        chat_request.session_id = f"resp-sess-{os.urandom(8).hex()}"

    response_id = f"resp_{os.urandom(12).hex()}"
    async with session_manager.request_lock(chat_request.session_id):
        chat_response = await _chat_completions_impl(chat_request, request, credentials)
    payload = build_responses_payload(
        response_id=response_id,
        req=request_body,
        chat_response=chat_response,
        has_native_tool_search=has_native_tool_search,
    )
    _record_response_session(response_id, chat_request.session_id)
    if want_stream:
        return StreamingResponse(
            stream_responses_payload(payload),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )
    return payload


@app.get("/v1/models")
async def list_models():
    """List available models."""
    claude_models = [
        {"id": alias, "object": "model", "owned_by": "anthropic"}
        for alias in CLAUDE_ALIASES
    ]
    try:
        agy_models = await claude_cli.list_models()
    except (OSError, RuntimeError) as exc:
        logger.warning("Antigravity model listing unavailable: %s", exc)
        agy_models = []
    seen_ids = {model["id"] for model in agy_models}
    return {"object": "list", "data": agy_models + [
        model for model in claude_models if model["id"] not in seen_ids
    ]}


@app.post("/v1/compatibility")
async def check_compatibility(request_body: ChatCompletionRequest):
    """Check OpenAI API compatibility for a request."""
    report = CompatibilityReporter.generate_compatibility_report(request_body)
    return {
        "compatibility_report": report,
        "claude_code_sdk_options": {
            "supported": [
                "model", "system_prompt", "max_turns", "allowed_tools", 
                "disallowed_tools", "permission_mode", "max_thinking_tokens",
                "continue_conversation", "resume", "cwd"
            ],
            "custom_headers": [
                "X-Claude-Max-Turns", "X-Claude-Allowed-Tools", 
                "X-Claude-Disallowed-Tools", "X-Claude-Permission-Mode",
                "X-Claude-Max-Thinking-Tokens"
            ]
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "service": "claude-code-openai-wrapper"}


@app.post("/v1/debug/request")
async def debug_request_validation(request: Request):
    """Debug endpoint to test request validation and see what's being sent."""
    try:
        # Get the raw request body
        body = await request.body()
        raw_body = body.decode() if body else ""
        
        # Try to parse as JSON
        parsed_body = None
        json_error = None
        try:
            import json as json_lib
            parsed_body = json_lib.loads(raw_body) if raw_body else {}
        except Exception as e:
            json_error = str(e)
        
        # Try to validate against our model
        validation_result = {"valid": False, "errors": []}
        if parsed_body:
            try:
                chat_request = ChatCompletionRequest(**parsed_body)
                validation_result = {"valid": True, "validated_data": chat_request.model_dump()}
            except ValidationError as e:
                validation_result = {
                    "valid": False,
                    "errors": [
                        {
                            "field": " -> ".join(str(loc) for loc in error.get("loc", [])),
                            "message": error.get("msg", "Unknown error"),
                            "type": error.get("type", "validation_error"),
                            "input": error.get("input")
                        }
                        for error in e.errors()
                    ]
                }
        
        return {
            "debug_info": {
                "headers": dict(request.headers),
                "method": request.method,
                "url": str(request.url),
                "raw_body": raw_body,
                "json_parse_error": json_error,
                "parsed_body": parsed_body,
                "validation_result": validation_result,
                "debug_mode_enabled": DEBUG_MODE or VERBOSE,
                "example_valid_request": {
                    "model": "claude-3-sonnet-20240229",
                    "messages": [
                        {"role": "user", "content": "Hello, world!"}
                    ],
                    "stream": False
                }
            }
        }
        
    except Exception as e:
        return {
            "debug_info": {
                "error": f"Debug endpoint error: {str(e)}",
                "headers": dict(request.headers),
                "method": request.method,
                "url": str(request.url)
            }
        }


@app.get("/v1/auth/status")
async def get_auth_status():
    """Get Claude Code authentication status."""
    from auth import auth_manager
    
    auth_info = get_claude_code_auth_info()
    active_api_key = auth_manager.get_api_key()
    
    return {
        "claude_code_auth": auth_info,
        "backend": "model_routed",
        "backends": ["agy", "claude"],
        "server_info": {
            "api_key_required": bool(active_api_key),
            "api_key_source": "environment" if os.getenv("API_KEY") else ("runtime" if runtime_api_key else "none"),
            "version": "1.0.0"
        }
    }


@app.get("/v1/sessions/stats")
async def get_session_stats(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
):
    """Get session manager statistics."""
    stats = session_manager.get_stats()
    return {
        "session_stats": stats,
        "cleanup_interval_minutes": session_manager.cleanup_interval_minutes,
        "default_ttl_hours": session_manager.default_ttl_hours
    }


@app.get("/v1/sessions")
async def list_sessions(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
):
    """List all active sessions."""
    sessions = session_manager.list_sessions()
    return SessionListResponse(sessions=sessions, total=len(sessions))


@app.get("/v1/sessions/{session_id}")
async def get_session(
    session_id: str,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
):
    """Get information about a specific session."""
    session = session_manager.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return session.to_session_info()


@app.delete("/v1/sessions/{session_id}")
async def delete_session(
    session_id: str,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
):
    """Delete a specific session."""
    async with session_manager.request_lock(session_id):
        deleted = session_manager.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Session not found")
        await auto_sessions.discard(session_id)
        await claude_cli.close_session(session_id)
        if claude_worker_cli is not claude_cli:
            await claude_worker_cli.close_session(session_id)
    
    return {"message": f"Session {session_id} deleted successfully"}


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Format HTTP exceptions as OpenAI-style errors."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "message": exc.detail,
                "type": "api_error",
                "code": str(exc.status_code)
            }
        }
    )


def find_available_port(start_port: int = 8000, max_attempts: int = 10) -> int:
    """Find an available port starting from start_port."""
    import socket
    
    for port in range(start_port, start_port + max_attempts):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        try:
            result = sock.connect_ex(('127.0.0.1', port))
            if result != 0:  # Port is available
                return port
        except Exception:
            return port
        finally:
            sock.close()
    
    raise RuntimeError(f"No available ports found in range {start_port}-{start_port + max_attempts - 1}")


def run_server(port: int = None):
    """Run the server - used as Poetry script entry point."""
    import uvicorn
    import socket
    
    # Handle interactive API key protection
    global runtime_api_key
    runtime_api_key = prompt_for_api_protection()
    
    # Priority: CLI arg > ENV var > default
    if port is None:
        port = int(os.getenv("PORT", "8000"))
    preferred_port = port
    
    try:
        # Try the preferred port first
        uvicorn.run(app, host="0.0.0.0", port=preferred_port)
    except OSError as e:
        if "Address already in use" in str(e) or e.errno == 48:
            logger.warning(f"Port {preferred_port} is already in use. Finding alternative port...")
            try:
                available_port = find_available_port(preferred_port + 1)
                logger.info(f"Starting server on alternative port {available_port}")
                print(f"\n🚀 Server starting on http://localhost:{available_port}")
                print(f"📝 Update your client base_url to: http://localhost:{available_port}/v1")
                uvicorn.run(app, host="0.0.0.0", port=available_port)
            except RuntimeError as port_error:
                logger.error(f"Could not find available port: {port_error}")
                print(f"\n❌ Error: {port_error}")
                print("💡 Try setting a specific port with: PORT=9000 poetry run python main.py")
                raise
        else:
            raise


if __name__ == "__main__":
    import sys
    
    # Simple CLI argument parsing for port
    port = None
    if len(sys.argv) > 1:
        try:
            port = int(sys.argv[1])
            print(f"Using port from command line: {port}")
        except ValueError:
            print(f"Invalid port number: {sys.argv[1]}. Using default.")
    
    run_server(port)
