from __future__ import annotations

import json

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from deerflow.models import openai_codex_provider as codex_provider_module
from deerflow.models.claude_provider import ClaudeChatModel
from deerflow.models.credential_loader import CodexCliCredential
from deerflow.models.openai_codex_provider import CodexChatModel


def test_codex_provider_rejects_non_positive_retry_attempts():
    with pytest.raises(ValueError, match="retry_max_attempts must be >= 1"):
        CodexChatModel(retry_max_attempts=0)


def test_codex_provider_requires_credentials(monkeypatch):
    monkeypatch.setattr(CodexChatModel, "_load_codex_auth", lambda self: None)

    with pytest.raises(ValueError, match="Codex CLI credential not found"):
        CodexChatModel()


@pytest.mark.parametrize(
    "payload",
    [
        {"access_token": "   "},
        {"token": "\t\n"},
        {"tokens": {"access_token": " \r\n "}},
    ],
)
def test_codex_provider_rejects_blank_file_credentials(tmp_path, monkeypatch, payload):
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv("CODEX_AUTH_PATH", str(auth_path))

    with pytest.raises(ValueError, match="Codex CLI credential not found"):
        CodexChatModel(model="gpt-5.4")


def test_codex_provider_uses_normalized_access_token_in_authorization_header(tmp_path, monkeypatch):
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(json.dumps({"access_token": "  codex-access-token\n"}), encoding="utf-8")
    monkeypatch.setenv("CODEX_AUTH_PATH", str(auth_path))

    captured: dict[str, dict] = {}

    def capture_request(self, headers, payload):
        captured["headers"] = headers
        captured["payload"] = payload
        return {"output": [], "usage": {}}

    monkeypatch.setattr(CodexChatModel, "_stream_response", capture_request)

    model = CodexChatModel(model="gpt-5.4")
    model._call_codex_api([HumanMessage(content="hello")])

    assert captured["headers"]["Authorization"] == "Bearer codex-access-token"
    assert captured["payload"]["input"] == [{"role": "user", "content": "hello"}]


def test_codex_provider_concatenates_multiple_system_messages(monkeypatch):
    monkeypatch.setattr(
        CodexChatModel,
        "_load_codex_auth",
        lambda self: CodexCliCredential(access_token="token", account_id="acct"),
    )

    model = CodexChatModel()
    instructions, input_items = model._convert_messages(
        [
            SystemMessage(content="First system prompt."),
            SystemMessage(content="Second system prompt."),
            HumanMessage(content="Hello"),
        ]
    )

    assert instructions == "First system prompt.\n\nSecond system prompt."
    assert input_items == [{"role": "user", "content": "Hello"}]


def test_codex_provider_flattens_structured_text_blocks(monkeypatch):
    monkeypatch.setattr(
        CodexChatModel,
        "_load_codex_auth",
        lambda self: CodexCliCredential(access_token="token", account_id="acct"),
    )

    model = CodexChatModel()
    instructions, input_items = model._convert_messages(
        [
            HumanMessage(content=[{"type": "text", "text": "Hello from blocks"}]),
        ]
    )

    assert instructions == "You are a helpful assistant."
    assert input_items == [{"role": "user", "content": "Hello from blocks"}]


def test_claude_provider_rejects_non_positive_retry_attempts():
    with pytest.raises(ValueError, match="retry_max_attempts must be >= 1"):
        ClaudeChatModel(model="claude-sonnet-4-6", retry_max_attempts=0)


def test_codex_provider_skips_terminal_sse_markers(monkeypatch):
    monkeypatch.setattr(
        CodexChatModel,
        "_load_codex_auth",
        lambda self: CodexCliCredential(access_token="token", account_id="acct"),
    )

    model = CodexChatModel()

    assert model._parse_sse_data_line("data: [DONE]") is None
    assert model._parse_sse_data_line("event: response.completed") is None


def test_codex_provider_skips_non_json_sse_frames(monkeypatch):
    monkeypatch.setattr(
        CodexChatModel,
        "_load_codex_auth",
        lambda self: CodexCliCredential(access_token="token", account_id="acct"),
    )

    model = CodexChatModel()

    assert model._parse_sse_data_line("data: not-json") is None


def test_codex_provider_marks_invalid_tool_call_arguments(monkeypatch):
    monkeypatch.setattr(
        CodexChatModel,
        "_load_codex_auth",
        lambda self: CodexCliCredential(access_token="token", account_id="acct"),
    )

    model = CodexChatModel()
    result = model._parse_response(
        {
            "model": "gpt-5.4",
            "output": [
                {
                    "type": "function_call",
                    "name": "bash",
                    "arguments": "{invalid",
                    "call_id": "tc-1",
                }
            ],
            "usage": {},
        }
    )

    message = result.generations[0].message
    assert message.tool_calls == []
    assert len(message.invalid_tool_calls) == 1
    assert message.invalid_tool_calls[0]["type"] == "invalid_tool_call"
    assert message.invalid_tool_calls[0]["name"] == "bash"
    assert message.invalid_tool_calls[0]["args"] == "{invalid"
    assert message.invalid_tool_calls[0]["id"] == "tc-1"
    assert "Failed to parse tool arguments" in message.invalid_tool_calls[0]["error"]


def test_codex_provider_parses_valid_tool_arguments(monkeypatch):
    monkeypatch.setattr(
        CodexChatModel,
        "_load_codex_auth",
        lambda self: CodexCliCredential(access_token="token", account_id="acct"),
    )

    model = CodexChatModel()
    result = model._parse_response(
        {
            "model": "gpt-5.4",
            "output": [
                {
                    "type": "function_call",
                    "name": "bash",
                    "arguments": json.dumps({"cmd": "pwd"}),
                    "call_id": "tc-1",
                }
            ],
            "usage": {},
        }
    )

    assert result.generations[0].message.tool_calls == [{"name": "bash", "args": {"cmd": "pwd"}, "id": "tc-1", "type": "tool_call"}]


class _FakeResponseStream:
    def __init__(self, lines: list[str]):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def raise_for_status(self):
        return None

    def iter_lines(self):
        yield from self._lines


class _FakeHttpxClient:
    def __init__(self, lines: list[str], *_args, **_kwargs):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def stream(self, *_args, **_kwargs):
        return _FakeResponseStream(self._lines)


def test_codex_provider_merges_streamed_output_items_when_completed_output_is_empty(monkeypatch):
    monkeypatch.setattr(
        CodexChatModel,
        "_load_codex_auth",
        lambda self: CodexCliCredential(access_token="token", account_id="acct"),
    )

    lines = [
        'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"output_text","text":"Hello from stream"}]}}',
        'data: {"type":"response.completed","response":{"model":"gpt-5.4","output":[],"usage":{"input_tokens":1,"output_tokens":2,"total_tokens":3}}}',
    ]

    monkeypatch.setattr(
        codex_provider_module.httpx,
        "Client",
        lambda *args, **kwargs: _FakeHttpxClient(lines, *args, **kwargs),
    )

    model = CodexChatModel()
    response = model._stream_response(headers={}, payload={})
    parsed = model._parse_response(response)

    assert response["output"] == [
        {
            "type": "message",
            "content": [{"type": "output_text", "text": "Hello from stream"}],
        }
    ]
    assert parsed.generations[0].message.content == "Hello from stream"


def test_codex_provider_orders_streamed_output_items_by_output_index(monkeypatch):
    monkeypatch.setattr(
        CodexChatModel,
        "_load_codex_auth",
        lambda self: CodexCliCredential(access_token="token", account_id="acct"),
    )

    lines = [
        'data: {"type":"response.output_item.done","output_index":1,"item":{"type":"message","content":[{"type":"output_text","text":"Second"}]}}',
        'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","content":[{"type":"output_text","text":"First"}]}}',
        'data: {"type":"response.completed","response":{"model":"gpt-5.4","output":[],"usage":{}}}',
    ]

    monkeypatch.setattr(
        codex_provider_module.httpx,
        "Client",
        lambda *args, **kwargs: _FakeHttpxClient(lines, *args, **kwargs),
    )

    model = CodexChatModel()
    response = model._stream_response(headers={}, payload={})

    assert [item["content"][0]["text"] for item in response["output"]] == [
        "First",
        "Second",
    ]


def test_codex_provider_preserves_completed_output_when_stream_only_has_placeholder(monkeypatch):
    monkeypatch.setattr(
        CodexChatModel,
        "_load_codex_auth",
        lambda self: CodexCliCredential(access_token="token", account_id="acct"),
    )

    lines = [
        'data: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","status":"in_progress","content":[]}}',
        'data: {"type":"response.completed","response":{"model":"gpt-5.4","output":[{"type":"message","content":[{"type":"output_text","text":"Final from completed"}]}],"usage":{}}}',
    ]

    monkeypatch.setattr(
        codex_provider_module.httpx,
        "Client",
        lambda *args, **kwargs: _FakeHttpxClient(lines, *args, **kwargs),
    )

    model = CodexChatModel()
    response = model._stream_response(headers={}, payload={})
    parsed = model._parse_response(response)

    assert response["output"] == [
        {
            "type": "message",
            "content": [{"type": "output_text", "text": "Final from completed"}],
        }
    ]
    assert parsed.generations[0].message.content == "Final from completed"


# ---------------------------------------------------------------------------
# Completed Codex refusals
# ---------------------------------------------------------------------------

_REFUSAL_TEXT = "I cannot help with that request."


def _make_codex_model(monkeypatch, **kwargs) -> CodexChatModel:
    monkeypatch.setattr(
        CodexChatModel,
        "_load_codex_auth",
        lambda self: CodexCliCredential(access_token="token", account_id="acct"),
    )
    return CodexChatModel(model="gpt-5.4", **kwargs)


def _message_item(content: list[dict]) -> dict:
    return {"type": "message", "role": "assistant", "status": "completed", "content": content}


def test_codex_provider_preserves_completed_refusal(monkeypatch):
    model = _make_codex_model(monkeypatch)

    result = model._parse_response(
        {
            "status": "completed",
            "output": [_message_item([{"type": "refusal", "refusal": _REFUSAL_TEXT}])],
        }
    )

    message = result.generations[0].message
    assert message.content == [{"type": "refusal", "refusal": _REFUSAL_TEXT}]
    assert message.additional_kwargs["refusal"] == _REFUSAL_TEXT


def test_codex_provider_text_only_content_shape_unchanged(monkeypatch):
    model = _make_codex_model(monkeypatch)

    result = model._parse_response(
        {
            "model": "gpt-5.4",
            "status": "completed",
            "output": [_message_item([{"type": "output_text", "text": "Hello"}, {"type": "output_text", "text": " world"}])],
            "usage": {},
        }
    )

    message = result.generations[0].message
    assert message.content == "Hello world"
    assert message.additional_kwargs == {}
    assert message.response_metadata == {"model": "gpt-5.4", "usage": {}}


def test_codex_provider_preserves_mixed_text_and_refusal_order(monkeypatch):
    model = _make_codex_model(monkeypatch)

    result = model._parse_response(
        {
            "output": [
                _message_item(
                    [
                        {"type": "output_text", "text": "Before\n"},
                        {"type": "refusal", "refusal": _REFUSAL_TEXT},
                        {"type": "output_text", "text": "\nAfter"},
                    ]
                )
            ]
        }
    )

    message = result.generations[0].message
    assert message.content == [
        {"type": "text", "text": "Before\n"},
        {"type": "refusal", "refusal": _REFUSAL_TEXT},
        {"type": "text", "text": "\nAfter"},
    ]
    assert message.additional_kwargs["refusal"] == _REFUSAL_TEXT


def test_codex_provider_replays_refusal_blocks_as_text(monkeypatch):
    model = _make_codex_model(monkeypatch)

    _, input_items = model._convert_messages(
        [
            HumanMessage(content="question"),
            AIMessage(
                content=[{"type": "refusal", "refusal": _REFUSAL_TEXT}],
                additional_kwargs={"refusal": _REFUSAL_TEXT},
            ),
        ]
    )

    assert input_items == [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": _REFUSAL_TEXT},
    ]


def test_codex_provider_replays_refusal_metadata_when_content_is_empty(monkeypatch):
    model = _make_codex_model(monkeypatch)

    _, input_items = model._convert_messages([AIMessage(content="", additional_kwargs={"refusal": _REFUSAL_TEXT})])

    assert input_items == [{"role": "assistant", "content": _REFUSAL_TEXT}]


class _SseByteStream(httpx.SyncByteStream, httpx.AsyncByteStream):
    def __init__(self, events: list[dict]) -> None:
        self.events = events
        self.closed = False

    def __iter__(self):
        for event in self.events:
            yield f"data: {json.dumps(event)}\n\n".encode()

    async def __aiter__(self):
        for chunk in self:
            yield chunk

    def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        self.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["refusal", "output_text"])
@pytest.mark.parametrize("recover_output", [False, True])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_completed_refusal_avoids_agent_empty_response_retry(monkeypatch, kind, recover_output, asynchronous):
    from types import SimpleNamespace

    import httpx as real_httpx
    from langchain.agents import create_agent
    from langchain_core.messages import HumanMessage

    from deerflow.agents.middlewares.llm_error_handling_middleware import LLMErrorHandlingMiddleware
    from deerflow.agents.middlewares.safety_finish_reason_middleware import SafetyFinishReasonMiddleware
    from deerflow.agents.middlewares.terminal_response_middleware import TerminalResponseMiddleware
    from deerflow.config.app_config import AppConfig, LlmCallConfig
    from deerflow.config.sandbox_config import SandboxConfig

    expected_text = _REFUSAL_TEXT if kind == "refusal" else "Control response"
    part = {"type": kind, "refusal" if kind == "refusal" else "text": expected_text}
    item = _message_item([part])
    response = {
        "id": "resp_fixture",
        "model": "gpt-5.4",
        "status": "completed",
        "output": [] if recover_output else [item],
        "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
    }
    events = [
        {"type": "response.output_item.done", "output_index": 0, "item": item},
        {"type": "response.completed", "response": response},
    ]
    requests = []
    streams = []

    def handle(request):
        requests.append(request)
        stream = _SseByteStream(events)
        streams.append(stream)
        return real_httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

    transport = real_httpx.MockTransport(handle)
    httpx_binding = SimpleNamespace(**{key: getattr(real_httpx, key) for key in dir(real_httpx) if not key.startswith("__")})
    httpx_binding.Client = lambda **kwargs: real_httpx.Client(transport=transport, trust_env=False, **kwargs)
    httpx_binding.AsyncClient = lambda **kwargs: real_httpx.AsyncClient(transport=transport, trust_env=False, **kwargs)
    monkeypatch.setattr(codex_provider_module, "httpx", httpx_binding)

    model = _make_codex_model(monkeypatch)
    config = AppConfig(
        sandbox=SandboxConfig(use="test"),
        llm_call=LlmCallConfig(retry_base_delay_ms=1, retry_cap_delay_ms=1),
    )
    graph = create_agent(
        model,
        tools=[],
        middleware=[LLMErrorHandlingMiddleware(app_config=config), TerminalResponseMiddleware(), SafetyFinishReasonMiddleware()],
    )
    inputs = {"messages": [HumanMessage(content="Synthetic fixture request")]}
    state = await graph.ainvoke(inputs) if asynchronous else graph.invoke(inputs)
    message = state["messages"][-1]

    assert len(requests) == 1
    if kind == "refusal":
        assert message.content == [{"type": "refusal", "refusal": expected_text}]
        assert message.additional_kwargs.get("refusal") == expected_text
    else:
        assert message.content == expected_text
        assert "refusal" not in message.additional_kwargs
    assert message.usage_metadata == {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    assert not message.additional_kwargs.get("deerflow_error_fallback")
    assert all(stream.closed for stream in streams)
