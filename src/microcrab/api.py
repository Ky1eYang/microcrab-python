"""Owned public values for the in-process MicroCrab SDK."""
from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Literal


class MicroCrabError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass(frozen=True, kw_only=True)
class Model:
    endpoint: str = field(repr=False)
    model: str
    api_key: str | None = field(default=None, repr=False)
    protocol: Literal["openai-compatible", "openai", "anthropic", "google"] = "openai-compatible"
    auth: Literal["native", "bearer"] = "native"
    headers: Mapping[str, str] | None = field(default=None, repr=False)
    timeout_ms: int = 60_000
    max_request_bytes: int | None = None


@dataclass(frozen=True)
class Input:
    text: str
    _: KW_ONLY
    variables: Mapping[str, Any] | None = None
    remove: Sequence[str] = ()

    def _encode(self) -> str:
        if not isinstance(self.text, str) or isinstance(self.remove, str):
            raise TypeError("expected text and a sequence of variable names")
        return json.dumps({
            "parts": [{"type": "text", "text": self.text}],
            "variables": {"set": dict(self.variables or {}), "remove": list(self.remove)},
        }, allow_nan=False)


@dataclass(frozen=True)
class Rule:
    action: Literal["allow", "ask", "deny"]
    tool: str | None
    agent: str | None = None
    mode: str | None = None

    def __post_init__(self) -> None:
        if self.action not in ("allow", "ask", "deny"):
            raise ValueError("expected allow, ask or deny")
        if self.tool is None and self.action == "deny":
            return
        if not isinstance(self.tool, str) or not self.tool:
            raise ValueError("a tool name is required")

    @classmethod
    def allow(cls, tool: str, *, agent: str | None = None, mode: str | None = None) -> Rule:
        return cls("allow", tool, agent, mode)

    @classmethod
    def ask(cls, tool: str, *, agent: str | None = None, mode: str | None = None) -> Rule:
        return cls("ask", tool, agent, mode)

    @classmethod
    def deny(cls, tool: str | None = None, *, agent: str | None = None, mode: str | None = None) -> Rule:
        return cls("deny", tool, agent, mode)

    def _payload(self) -> dict[str, Any]:
        matcher = None if self.tool is None else {"kind": "exact", "value": self.tool}
        return {"tool": matcher, "action": self.action, "agent": self.agent, "mode": self.mode}


@dataclass(frozen=True)
class Decision:
    action: Literal["allow", "deny"]
    reason: str | None = None

    @classmethod
    def allow(cls) -> Decision:
        return cls("allow")

    @classmethod
    def deny(cls, reason: str) -> Decision:
        return cls("deny", reason)


@dataclass(frozen=True)
class ToolCall:
    session_id: str
    call_id: str
    agent: str
    tool: str
    arguments: dict[str, Any] = field(repr=False)
    mode: str | None = None
    turn_id: int | None = None
    round_id: int | None = None


@dataclass(frozen=True)
class PermissionRequest:
    session_id: str
    call_id: str
    agent: str
    mode: str
    tool: str
    arguments: dict[str, Any] = field(repr=False)
    revision: int


@dataclass(frozen=True)
class ToolFailure:
    """Public, model-visible failure. Never include private exception text."""
    code: str
    message: str
    retryable: bool = False


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Mapping[str, Any]
    handler: Callable[[ToolCall], Awaitable[str | ToolFailure]] = field(repr=False)


def tool(*, name: str, description: str, parameters: Mapping[str, Any]) -> Callable[
    [Callable[[ToolCall], Awaitable[str | ToolFailure]]], Tool
]:
    """Register an async Python tool with an explicit JSON object schema."""
    def decorate(handler: Callable[[ToolCall], Awaitable[str | ToolFailure]]) -> Tool:
        if not inspect.iscoroutinefunction(handler):
            raise TypeError("tool handler must be an async function")
        return Tool(name, description, parameters, handler)
    return decorate


@dataclass(frozen=True)
class Usage:
    input_tokens: int | None
    output_tokens: int | None
    cache_read_tokens: int | None
    cache_write_tokens: int | None
    reasoning_tokens: int | None
    uncached_input_tokens: int | None
    non_reasoning_output_tokens: int | None
    total_tokens: int | None
    samples: int

    @classmethod
    def _parse(cls, data: dict[str, Any]) -> Usage:
        return cls(**{k: v for k, v in data.items() if k != "provider_details"})


@dataclass(frozen=True)
class AuditEvent:
    sequence: int
    event: str
    epoch: int
    turn_id: int | None
    round: int | None
    call_id: str | None
    tool_call_id: str | None
    outcome: str | None
    elapsed_ms: int | None
    usage: Usage | None


@dataclass(frozen=True)
class TurnOutcome:
    content: str
    rounds: int
    stop_reason: str
    usage: Usage


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ReasoningDelta:
    text: str


@dataclass(frozen=True)
class ToolCallDelta:
    index: int
    id: str | None
    name: str | None
    arguments: str = field(repr=False)


@dataclass(frozen=True)
class ModelFinished:
    usage: Usage


@dataclass(frozen=True)
class TurnFinished:
    outcome: TurnOutcome


Event = TextDelta | ReasoningDelta | ToolCallDelta | ModelFinished | TurnFinished


def _event(data: str) -> Event:
    envelope = json.loads(data)
    if envelope["type"] == "finished":
        result = envelope["outcome"]
        return TurnFinished(TurnOutcome(
            result["content"], result["rounds"], result["stop_reason"], Usage._parse(result["usage"])
        ))
    event = envelope["event"]
    match event.pop("type"):
        case "text_delta":
            return TextDelta(**event)
        case "reasoning_delta":
            return ReasoningDelta(**event)
        case "tool_call_delta":
            return ToolCallDelta(**event)
        case "finished":
            return ModelFinished(Usage._parse(event["usage"]))
        case other:
            raise MicroCrabError("protocol", f"unsupported model event {other}")
