"""Owned public values for the in-process MicroCrab SDK."""
from __future__ import annotations

import inspect
import json
import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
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
    reasoning_effort: str | None = None
    max_output_tokens: int | None = None

    @classmethod
    def openai(
        cls,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        protocol: Literal["openai-compatible", "openai"] = "openai-compatible",
        headers: Mapping[str, str] | None = None,
        timeout_ms: int = 60_000,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Model:
        """Build a Model for OpenAI or an OpenAI-compatible chat completions endpoint."""
        endpoint = base_url.rstrip("/")
        if not endpoint.endswith(("/chat/completions", "/responses")):
            endpoint = f"{endpoint}/chat/completions"
        return cls(
            endpoint=endpoint,
            model=model,
            api_key=api_key,
            protocol=protocol,
            headers=headers,
            timeout_ms=timeout_ms,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
        )

    @classmethod
    def anthropic(
        cls,
        model: str = "claude-3-7-sonnet-latest",
        *,
        api_key: str | None = None,
        endpoint: str = "https://api.anthropic.com/v1/messages",
        headers: Mapping[str, str] | None = None,
        timeout_ms: int = 60_000,
        max_output_tokens: int | None = None,
    ) -> Model:
        """Build a Model for the Anthropic Messages API."""
        return cls(
            endpoint=endpoint,
            model=model,
            api_key=api_key,
            protocol="anthropic",
            headers=headers,
            timeout_ms=timeout_ms,
            max_output_tokens=max_output_tokens,
        )

    @classmethod
    def google(
        cls,
        model: str = "gemini-2.5-flash",
        *,
        api_key: str | None = None,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        headers: Mapping[str, str] | None = None,
        timeout_ms: int = 60_000,
        max_output_tokens: int | None = None,
    ) -> Model:
        """Build a Model for the Google Gemini API."""
        endpoint = f"{base_url.rstrip('/')}/models/{model}:streamGenerateContent"
        return cls(
            endpoint=endpoint,
            model=model,
            api_key=api_key,
            protocol="google",
            headers=headers,
            timeout_ms=timeout_ms,
            max_output_tokens=max_output_tokens,
        )

    @classmethod
    def from_env(
        cls,
        *,
        model: str | None = None,
        endpoint: str | None = None,
        api_key: str | None = None,
        protocol: Literal["openai-compatible", "openai", "anthropic", "google"] | None = None,
        timeout_ms: int = 60_000,
        reasoning_effort: str | None = None,
        max_output_tokens: int | None = None,
    ) -> Model:
        """Build a Model from standard environment variables.

        Checks `MICROCRAB_MODEL` / `OPENAI_MODEL`, `MICROCRAB_ENDPOINT` / `OPENAI_BASE_URL`,
        `MICROCRAB_API_KEY` / `OPENAI_API_KEY`, and `MICROCRAB_PROTOCOL`.
        """
        resolved_model = model or os.environ.get("MICROCRAB_MODEL") or os.environ.get("OPENAI_MODEL")
        if not resolved_model:
            raise ValueError("model is required (pass model=... or set MICROCRAB_MODEL / OPENAI_MODEL)")
        resolved_protocol = (
            protocol
            or os.environ.get("MICROCRAB_PROTOCOL")
            or "openai-compatible"
        )
        resolved_key = api_key or os.environ.get("MICROCRAB_API_KEY") or os.environ.get("OPENAI_API_KEY")
        resolved_endpoint = (
            endpoint
            or os.environ.get("MICROCRAB_ENDPOINT")
            or os.environ.get("OPENAI_BASE_URL")
            or "https://api.openai.com/v1/chat/completions"
        )
        if resolved_protocol in ("openai-compatible", "openai"):
            trimmed = resolved_endpoint.rstrip("/")
            if not trimmed.endswith(("/chat/completions", "/responses")):
                resolved_endpoint = f"{trimmed}/chat/completions"
        return cls(
            endpoint=resolved_endpoint,
            model=resolved_model,
            api_key=resolved_key,
            protocol=resolved_protocol,  # type: ignore[arg-type]
            timeout_ms=timeout_ms,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
        )

    def _payload(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "model": self.model,
            "api_key": self.api_key,
            "protocol": self.protocol,
            "auth": self.auth,
            "headers": dict(self.headers or {}),
            "timeout_ms": self.timeout_ms,
            "max_request_bytes": self.max_request_bytes,
            "reasoning_effort": self.reasoning_effort,
            "max_output_tokens": self.max_output_tokens,
        }


_DECISION_PROTOCOL_MAP: dict[str, str] = {
    "systemone": "systemone",
    "openai-decision": "openai-decision",
    "google-decision": "google-decision",
    "openai": "openai-decision",
    "google": "google-decision",
}


@dataclass(frozen=True, kw_only=True)
class DecisionModel:
    endpoint: str = field(repr=False)
    model: str
    api_key: str | None = field(default=None, repr=False)
    protocol: Literal["systemone", "openai-decision", "google-decision", "openai", "google"] = "openai-decision"
    auth: Literal["native", "bearer"] = "native"
    headers: Mapping[str, str] | None = field(default=None, repr=False)
    timeout_ms: int = 30_000
    max_request_bytes: int | None = None

    def _payload(self) -> dict[str, Any]:
        normalized = _DECISION_PROTOCOL_MAP.get(self.protocol)
        if normalized is None:
            raise ValueError(f"unsupported decision protocol: {self.protocol}")
        return {
            "endpoint": self.endpoint,
            "model": self.model,
            "api_key": self.api_key,
            "protocol": normalized,
            "auth": self.auth,
            "headers": dict(self.headers or {}),
            "timeout_ms": self.timeout_ms,
            "max_request_bytes": self.max_request_bytes,
        }


@dataclass(frozen=True, kw_only=True)
class ModelRoles:
    functional_generate: Model | None = None
    delegate_generate: Model | None = None
    functional_decision: DecisionModel | Model | None = None

    def __post_init__(self) -> None:
        if self.functional_generate is not None and not isinstance(self.functional_generate, Model):
            raise TypeError("functional_generate must be a Model or None")
        if self.delegate_generate is not None and not isinstance(self.delegate_generate, Model):
            raise TypeError("delegate_generate must be a Model or None")
        if self.functional_decision is not None and not isinstance(
            self.functional_decision, (DecisionModel, Model)
        ):
            raise TypeError("functional_decision must be a DecisionModel, Model, or None")

    def _payload(self) -> dict[str, Any]:
        decision_payload: dict[str, Any] | None = None
        if isinstance(self.functional_decision, DecisionModel):
            decision_payload = {"kind": "native", "config": self.functional_decision._payload()}
        elif isinstance(self.functional_decision, Model):
            decision_payload = {"kind": "generate", "model": self.functional_decision._payload()}
        return {
            "functional_generate": (
                self.functional_generate._payload() if self.functional_generate is not None else None
            ),
            "delegate_generate": (
                self.delegate_generate._payload() if self.delegate_generate is not None else None
            ),
            "functional_decision": decision_payload,
        }


@dataclass(frozen=True)
class TextPart:
    text: str

    def _payload(self) -> dict[str, Any]:
        if not isinstance(self.text, str):
            raise TypeError("TextPart.text must be a string")
        return {"type": "text", "text": self.text}


@dataclass(frozen=True)
class ImagePart:
    _source: dict[str, Any] = field(repr=False)
    media_type: str | None = None
    kind: Literal["data", "path", "url"] = "data"

    @classmethod
    def from_bytes(cls, data: bytes | bytearray, media_type: str) -> ImagePart:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("image data must be bytes or bytearray")
        if not isinstance(media_type, str) or not media_type.strip():
            raise ValueError("image media_type must be a nonempty string")
        raw = bytes(data)
        return cls(
            {"type": "data", "media_type": media_type, "data": list(raw)},
            media_type=media_type,
            kind="data",
        )

    @classmethod
    def from_path(cls, path: str | Path) -> ImagePart:
        if not isinstance(path, (str, Path)):
            raise TypeError("image path must be str or Path")
        return cls({"type": "path", "path": str(Path(path))}, media_type=None, kind="path")

    @classmethod
    def from_url(cls, url: str) -> ImagePart:
        if not isinstance(url, str) or not url.strip():
            raise ValueError("image url must be a nonempty string")
        return cls({"type": "url", "url": url}, media_type=None, kind="url")

    def _payload(self) -> dict[str, Any]:
        return {"type": "image", "source": dict(self._source)}


InputPart = TextPart | ImagePart


@dataclass(frozen=True)
class Input:
    text: str | None = None
    _: KW_ONLY
    parts: Sequence[InputPart] = ()
    variables: Mapping[str, Any] | None = None
    remove: Sequence[str] = ()

    def _payload(self) -> dict[str, Any]:
        if isinstance(self.remove, str) or isinstance(self.parts, (str, bytes)):
            raise TypeError("parts and remove must be sequences, not strings")
        encoded_parts: list[dict[str, Any]] = []
        if self.text is not None:
            if not isinstance(self.text, str):
                raise TypeError("expected text to be a string")
            encoded_parts.append(TextPart(self.text)._payload())
        for part in self.parts:
            if not isinstance(part, (TextPart, ImagePart)):
                raise TypeError("parts must contain TextPart or ImagePart instances")
            encoded_parts.append(part._payload())
        if not encoded_parts:
            raise ValueError("input requires text or at least one part")
        return {
            "parts": encoded_parts,
            "variables": {"set": dict(self.variables or {}), "remove": list(self.remove)},
        }

    def _encode(self) -> str:
        return json.dumps(self._payload(), allow_nan=False)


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


ToolReturn = str | Mapping[str, Any] | Sequence[Any] | ToolFailure


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: Mapping[str, Any]
    handler: Callable[[ToolCall], Awaitable[ToolReturn]] = field(repr=False)


def tool(*, name: str, description: str, parameters: Mapping[str, Any]) -> Callable[
    [Callable[[ToolCall], Awaitable[ToolReturn]]], Tool
]:
    """Register an async Python tool with an explicit JSON object schema."""
    def decorate(handler: Callable[[ToolCall], Awaitable[ToolReturn]]) -> Tool:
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
class GenerateOutput:
    content: str = field(repr=False)
    usage: Usage
    elapsed_ms: int

    @classmethod
    def _parse(cls, data: dict[str, Any]) -> GenerateOutput:
        return cls(
            content=data["content"],
            usage=Usage._parse(data["usage"]),
            elapsed_ms=data["elapsed_ms"],
        )


@dataclass(frozen=True)
class DecisionMessage:
    role: str
    content: str = field(repr=False)

    def _payload(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class ChoiceOption:
    label: str
    description: str | None = None

    def _payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"label": self.label}
        if self.description is not None:
            out["description"] = self.description
        return out


@dataclass(frozen=True)
class ScoreLevel:
    label: str
    value: float
    description: str | None = None

    def _payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"label": self.label, "value": self.value}
        if self.description is not None:
            out["description"] = self.description
        return out


@dataclass(frozen=True)
class PredicateQuestion:
    prompt: str
    criteria: Sequence[str] | None = None

    def _payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": "predicate", "prompt": self.prompt}
        if self.criteria is not None:
            out["criteria"] = list(self.criteria)
        return out


@dataclass(frozen=True)
class ChoiceQuestion:
    prompt: str
    options: Sequence[ChoiceOption]
    criteria: Sequence[str] | None = None

    def _payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "choice",
            "prompt": self.prompt,
            "options": [opt._payload() for opt in self.options],
        }
        if self.criteria is not None:
            out["criteria"] = list(self.criteria)
        return out


@dataclass(frozen=True)
class ScoreQuestion:
    prompt: str
    levels: Sequence[ScoreLevel]
    criteria: Sequence[str] | None = None

    def _payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "score",
            "prompt": self.prompt,
            "levels": [level._payload() for level in self.levels],
        }
        if self.criteria is not None:
            out["criteria"] = list(self.criteria)
        return out


DecisionQuestion = PredicateQuestion | ChoiceQuestion | ScoreQuestion


@dataclass(frozen=True)
class DecisionUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None

    @classmethod
    def _parse(cls, data: dict[str, Any]) -> DecisionUsage:
        return cls(
            input_tokens=data.get("input_tokens"),
            output_tokens=data.get("output_tokens"),
            total_tokens=data.get("total_tokens"),
            cached_tokens=data.get("cached_tokens"),
        )


@dataclass(frozen=True)
class PredicateAnswer:
    probability: float
    confidence: float | None = None


@dataclass(frozen=True)
class ChoiceAnswer:
    selected: str
    probabilities: dict[str, float]
    confidence: float | None = None


@dataclass(frozen=True)
class ScoreAnswer:
    score: float
    probabilities: dict[str, float]
    confidence: float | None = None


@dataclass(frozen=True)
class RefusedAnswer:
    reason: str


@dataclass(frozen=True)
class ErrorAnswer:
    message: str
    code: str | None = None


DecisionAnswer = PredicateAnswer | ChoiceAnswer | ScoreAnswer | RefusedAnswer | ErrorAnswer


def _parse_decision_answer(raw: dict[str, Any]) -> DecisionAnswer:
    kind = raw.get("type")
    if kind == "predicate":
        return PredicateAnswer(probability=raw["probability"], confidence=raw.get("confidence"))
    if kind == "choice":
        return ChoiceAnswer(
            selected=raw["selected"],
            probabilities=dict(raw.get("probabilities", {})),
            confidence=raw.get("confidence"),
        )
    if kind == "score":
        return ScoreAnswer(
            score=raw["score"],
            probabilities=dict(raw.get("probabilities", {})),
            confidence=raw.get("confidence"),
        )
    if kind == "refused":
        return RefusedAnswer(reason=raw["reason"])
    if kind == "error":
        return ErrorAnswer(message=raw["message"], code=raw.get("code"))
    raise MicroCrabError("protocol", f"unsupported decision answer type {kind}")


@dataclass(frozen=True)
class DecisionOutput:
    answers: dict[str, DecisionAnswer]
    model: str | None
    backend: Literal["native", "generated"] | None
    usage: DecisionUsage | None

    @classmethod
    def _parse(cls, data: dict[str, Any]) -> DecisionOutput:
        usage_raw = data.get("usage")
        return cls(
            answers={k: _parse_decision_answer(v) for k, v in data["answers"].items()},
            model=data.get("model"),
            backend=data.get("backend"),
            usage=DecisionUsage._parse(usage_raw) if usage_raw is not None else None,
        )


@dataclass(frozen=True)
class SlashArgSpec:
    name: str
    description: str
    required: bool = False

    @classmethod
    def _parse(cls, data: dict[str, Any]) -> SlashArgSpec:
        return cls(
            name=data["name"],
            description=data["description"],
            required=bool(data.get("required", False)),
        )


@dataclass(frozen=True)
class SlashCommandSpec:
    name: str
    description: str
    usage: str
    args: tuple[SlashArgSpec, ...] = ()
    allow_while_busy: bool = False

    @classmethod
    def _parse(cls, data: dict[str, Any]) -> SlashCommandSpec:
        return cls(
            name=data["name"],
            description=data["description"],
            usage=data["usage"],
            args=tuple(SlashArgSpec._parse(a) for a in data.get("args", ())),
            allow_while_busy=bool(data.get("allow_while_busy", False)),
        )


@dataclass(frozen=True)
class SlashInvocation:
    command: str
    raw_args: str = ""

    def _payload(self) -> dict[str, str]:
        if not isinstance(self.command, str) or not self.command.strip():
            raise ValueError("slash command name must be a nonempty string")
        if not isinstance(self.raw_args, str):
            raise TypeError("slash raw_args must be a string")
        return {"command": self.command, "raw_args": self.raw_args}


@dataclass(frozen=True)
class SlashControlOutput:
    command: str
    raw_args: str = field(repr=False)
    output: str = field(repr=False)
    visibility: Literal["ephemeral", "recorded"]
    rejected: bool = False

    @classmethod
    def _parse(cls, data: dict[str, Any]) -> SlashControlOutput:
        return cls(
            command=data["command"],
            raw_args=data.get("raw_args", ""),
            output=data["output"],
            visibility=data["visibility"],
            rejected=bool(data.get("rejected", False)),
        )


@dataclass(frozen=True)
class SlashSettlement:
    epoch_id: int
    turn_id: int
    command: str
    raw_args: str = field(repr=False)
    output: str = field(repr=False)
    visibility: Literal["ephemeral", "recorded"]
    rejected: bool
    llm_calls: int
    tokens_used: int
    invocations: tuple[SlashInvocation, ...] = ()
    control_outputs: tuple[SlashControlOutput, ...] = ()

    @classmethod
    def _parse(cls, data: dict[str, Any]) -> SlashSettlement:
        return cls(
            epoch_id=data["epoch_id"],
            turn_id=data["turn_id"],
            command=data["command"],
            raw_args=data.get("raw_args", ""),
            output=data["output"],
            visibility=data["visibility"],
            rejected=bool(data["rejected"]),
            llm_calls=data["llm_calls"],
            tokens_used=data["tokens_used"],
            invocations=tuple(
                SlashInvocation(inv["command"], inv.get("raw_args", ""))
                for inv in data.get("invocations", ())
            ),
            control_outputs=tuple(
                SlashControlOutput._parse(item) for item in data.get("control_outputs", ())
            ),
        )


@dataclass(frozen=True)
class Travel:
    _payload: Any

    @classmethod
    def undo(cls) -> Travel:
        return cls("Undo")

    @classmethod
    def redo(cls) -> Travel:
        return cls("Redo")

    @classmethod
    def undo_to(cls, checkpoint_id: str) -> Travel:
        if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
            raise ValueError("checkpoint_id must be a nonempty string")
        return cls({"UndoTo": {"checkpoint_id": checkpoint_id}})

    @classmethod
    def to(cls, checkpoint_id: str) -> Travel:
        if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
            raise ValueError("checkpoint_id must be a nonempty string")
        return cls({"To": {"checkpoint_id": checkpoint_id}})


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
    slash: SlashSettlement | None = None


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


@dataclass(frozen=True)
class AgentSpec:
    """Explicit WASM agent component specification with optional SHA-256 verification."""

    source: str | Path | bytes | bytearray = field(repr=False)
    _: KW_ONLY
    sha256: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.source, (str, Path, bytes, bytearray)):
            raise TypeError("AgentSpec.source must be a str, Path, bytes, or bytearray")
        if self.sha256 is not None and (not isinstance(self.sha256, str) or not self.sha256.strip()):
            raise ValueError("AgentSpec.sha256 must be a nonempty string or None")

    @classmethod
    def universal(cls) -> AgentSpec:
        """Return the SHA-256 verified bundled `universal.wasm` agent component."""
        from . import agents

        return agents.universal()


@dataclass(frozen=True)
class ProbedAgent:
    name: str
    modes: tuple[str, ...]
    tools: tuple[str, ...]


@dataclass(frozen=True)
class AgentProbeReport:
    healthy: bool
    digest: str
    agents: tuple[ProbedAgent, ...]
    failure_phase: str | None = None
    failure_code: str | None = None
    diagnostic: str | None = None

    @classmethod
    def _parse(cls, data: dict[str, Any]) -> AgentProbeReport:
        agents: list[ProbedAgent] = []
        for raw_agent in data.get("agents", ()):
            modes = tuple(m["name"] for m in raw_agent.get("modes", ()))
            tools = tuple(t["name"] for t in raw_agent.get("tools", ()))
            agents.append(ProbedAgent(name=raw_agent["name"], modes=modes, tools=tools))
        return cls(
            healthy=bool(data.get("healthy", False)),
            digest=str(data.get("digest", "")),
            agents=tuple(agents),
            failure_phase=data.get("failure_phase"),
            failure_code=data.get("failure_code"),
            diagnostic=data.get("diagnostic"),
        )


def _event(data: str) -> Event:
    envelope = json.loads(data)
    if envelope["type"] == "finished":
        result = envelope["outcome"]
        slash_raw = result.get("slash")
        return TurnFinished(
            TurnOutcome(
                result["content"],
                result["rounds"],
                result["stop_reason"],
                Usage._parse(result["usage"]),
                SlashSettlement._parse(slash_raw) if slash_raw is not None else None,
            )
        )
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
