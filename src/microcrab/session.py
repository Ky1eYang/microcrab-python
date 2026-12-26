"""One asyncio loop owns each Session and its callback lifetimes."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TypeVar

from . import _core
from ._callbacks import Callbacks
from .api import (
    AuditEvent,
    ChoiceQuestion,
    Decision,
    DecisionMessage,
    DecisionOutput,
    DecisionQuestion,
    Event,
    GenerateOutput,
    Input,
    MicroCrabError,
    Model,
    ModelRoles,
    PermissionRequest,
    PredicateQuestion,
    Rule,
    ScoreQuestion,
    SlashCommandSpec,
    SlashInvocation,
    Tool,
    Travel,
    TurnFinished,
    TurnOutcome,
    _event,
)

_T = TypeVar("_T")


async def _native(value: Awaitable[_T]) -> _T:
    try:
        return await value
    except _core.NativeError as exc:
        code, message = exc.args
        if code == "cancelled":
            raise asyncio.CancelledError from None
        raise MicroCrabError(code, message) from None


async def _settle(task: asyncio.Task[_T]) -> _T:
    """Do not let a second cancellation abandon an acquired native resource."""
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except Exception:
            break
    if cancelled is not None:
        if not task.cancelled() and (error := task.exception()) is not None:
            cancelled.add_note(f"cleanup also failed: {error}")
        raise cancelled
    return task.result()


async def _cleanup(operation: Awaitable[None], primary: BaseException | None) -> None:
    try:
        await operation
    except (Exception, asyncio.CancelledError) as error:
        if primary is None:
            raise
        if error is not primary:
            primary.add_note(f"cleanup also failed: {error}")


class Session:
    """Open an in-memory session with a local NativeHost using async with."""

    def __init__(
        self,
        *,
        model: Model,
        roles: ModelRoles | None = None,
        agent: str | Path | bytes | bytearray | None = None,
        agent_sha256: str | None = None,
        mode: str | None = None,
        host: None = None,
        workspace: str | Path | None = None,
        system: str | None = None,
        tools: Sequence[Tool] = (),
        permissions: Sequence[Rule] = (),
        on_permission: Callable[[PermissionRequest], Awaitable[Decision]] | None = None,
        action_review: bool = False,
        on_audit: Callable[[AuditEvent], Awaitable[None]] | None = None,
        permission_timeout_ms: int = 120_000,
    ):
        if host is not None:
            raise TypeError("this build supports only the default local Host")
        if not isinstance(model, Model):
            raise TypeError("model must be a Model")
        if roles is not None and not isinstance(roles, ModelRoles):
            raise TypeError("roles must be a ModelRoles or None")
        if mode is not None and agent is None:
            raise ValueError("mode requires an Agent component")
        if type(permission_timeout_ms) is not int or not 0 < permission_timeout_ms <= 2**63 - 1:
            raise ValueError("permission_timeout_ms must be a positive integer in range")
        if agent_sha256 is not None and (not isinstance(agent_sha256, str) or not agent_sha256.strip()):
            raise ValueError("agent_sha256 must be a nonempty string or None")

        self._agent_path: Path | None = None
        self._agent_bytes: bytes | None = None
        if isinstance(agent, (bytes, bytearray)):
            self._agent_bytes = bytes(agent)
        elif isinstance(agent, (str, Path)):
            self._agent_path = Path(agent)
        elif agent is not None:
            raise TypeError("agent must be a Path, str, bytes, bytearray, or None")

        self._workspace = Path(workspace) if workspace is not None else Path(".")
        self._roles = roles if roles is not None else ModelRoles()
        tools = tuple(tools)
        self._callbacks = Callbacks(tools, on_permission, on_audit)
        self._options = json.dumps(
            {
                "model": model._payload(),
                "roles": self._roles._payload(),
                "mode": mode,
                "system": system,
                "agent_sha256": agent_sha256,
                "tools": [
                    {"name": t.name, "description": t.description, "parameters": dict(t.parameters)}
                    for t in tools
                ],
                "permissions": [rule._payload() for rule in permissions],
                "permission_timeout_ms": permission_timeout_ms,
                "permission_callback": on_permission is not None,
                "action_review": bool(action_review),
                "audit": on_audit is not None,
            },
            allow_nan=False,
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._handle: _core.NativeSession | None = None
        self._opening: asyncio.Task[_core.NativeSession] | None = None
        self._closing: asyncio.Task[None] | None = None
        self._primary_turn: Turn | None = None
        self._open_turns: set[Turn] = set()
        self._dropped = 0

    def _check_owner(self) -> None:
        if self._callbacks.reentrant():
            raise MicroCrabError("reentrant", "a callback cannot issue commands to its own session")
        if self._loop is not None and asyncio.get_running_loop() is not self._loop:
            raise MicroCrabError("loop", "use the asyncio loop that opened this session")

    def _active(self) -> _core.NativeSession:
        self._check_owner()
        if self._handle is None or self._closing is not None:
            raise MicroCrabError("closed", "session is not open")
        return self._handle

    async def __aenter__(self) -> Self:
        self._check_owner()
        if self._loop is not None or self._closing is not None:
            raise MicroCrabError("closed", "a session can only be entered once")
        self._loop = asyncio.get_running_loop()
        cwd = Path.cwd()
        agent_path = cwd / self._agent_path if self._agent_path is not None else None
        options, self._options = self._options, ""
        self._opening = asyncio.create_task(
            _native(
                _core.NativeSession.open(
                    options,
                    self._callbacks,
                    cwd / self._workspace,
                    agent_path,
                    self._agent_bytes,
                )
            )
        )
        try:
            handle = await asyncio.shield(self._opening)
            if self._closing is not None:
                raise MicroCrabError("closed", "session was closed during startup")
            self._handle = handle
            return self
        except asyncio.CancelledError as exc:
            await _cleanup(self.close(), exc)
            raise
        finally:
            self._opening = None
            self._agent_bytes = None

    async def __aexit__(
        self,
        typ: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await _cleanup(self.close(), exc)

    @property
    def id(self) -> str:
        return self._active().id

    @property
    def agent_digest(self) -> str | None:
        return self._active().agent_digest

    @property
    def model_roles(self) -> ModelRoles:
        self._active()
        return self._roles

    @property
    def audit_dropped_count(self) -> int:
        return self._handle.audit_dropped_count if self._handle else self._dropped

    async def replace_model_roles(self, roles: ModelRoles) -> None:
        handle = self._active()
        if not isinstance(roles, ModelRoles):
            raise TypeError("roles must be a ModelRoles")
        payload = json.dumps(roles._payload(), allow_nan=False)
        try:
            handle.replace_model_roles(payload)
        except _core.NativeError as exc:
            code, message = exc.args
            raise MicroCrabError(code, message) from None
        self._roles = roles

    async def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        max_output_tokens: int | None = None,
        timeout_ms: int | None = None,
    ) -> GenerateOutput:
        handle = self._active()
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        payload: dict[str, Any] = {"prompt": prompt}
        if system is not None:
            payload["system"] = system
        if max_output_tokens is not None:
            payload["max_output_tokens"] = max_output_tokens
        if timeout_ms is not None:
            payload["timeout_ms"] = timeout_ms
        raw = await _native(handle.generate(json.dumps(payload, allow_nan=False)))
        return GenerateOutput._parse(json.loads(raw))

    async def decision(
        self,
        questions: Mapping[str, DecisionQuestion],
        *,
        input: str | Sequence[DecisionMessage] | Mapping[str, Any],
        safety_identifier: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> DecisionOutput:
        handle = self._active()
        encoded_input: Any
        if isinstance(input, str):
            encoded_input = input
        elif isinstance(input, Mapping):
            encoded_input = dict(input)
        elif isinstance(input, Sequence):
            encoded_input = [
                m._payload() if isinstance(m, DecisionMessage) else _bad_decision_message()
                for m in input
            ]
        else:
            raise TypeError("input must be str, sequence of DecisionMessage, or mapping")

        encoded_questions: dict[str, Any] = {}
        for key, question in questions.items():
            if not isinstance(question, (PredicateQuestion, ChoiceQuestion, ScoreQuestion)):
                raise TypeError("questions must map names to DecisionQuestion values")
            encoded_questions[key] = question._payload()

        payload: dict[str, Any] = {"input": encoded_input, "questions": encoded_questions}
        if safety_identifier is not None:
            payload["safety_identifier"] = safety_identifier
        if metadata is not None:
            payload["metadata"] = dict(metadata)
        raw = await _native(handle.decision(json.dumps(payload, allow_nan=False)))
        return DecisionOutput._parse(json.loads(raw))

    async def list_slash_commands(self) -> list[SlashCommandSpec]:
        handle = self._active()
        raw = await _native(handle.list_slash_commands())
        return [SlashCommandSpec._parse(item) for item in json.loads(raw)]

    def stream(self, prompt: str | Input) -> Turn:
        self._active()
        if isinstance(prompt, str):
            prompt = Input(prompt)
        if not isinstance(prompt, Input):
            raise TypeError("expected a string or Input")
        encoded = prompt._encode()
        return Turn(self, lambda handle: handle.submit(encoded), exclusive=True)

    def stream_slash(self, command: str, raw_args: str = "") -> Turn:
        return self.stream_slash_batch((SlashInvocation(command, raw_args),))

    def stream_slash_batch(
        self,
        commands: Sequence[SlashInvocation],
        *,
        user_input: str | Input | None = None,
    ) -> Turn:
        self._active()
        encoded_commands = []
        for cmd in commands:
            if not isinstance(cmd, SlashInvocation):
                raise TypeError("commands must contain SlashInvocation instances")
            encoded_commands.append(cmd._payload())
        if not encoded_commands:
            raise ValueError("slash batch requires at least one command")
        payload: dict[str, Any] = {"commands": encoded_commands}
        if user_input is not None:
            if isinstance(user_input, str):
                user_input = Input(user_input)
            if not isinstance(user_input, Input):
                raise TypeError("user_input must be a string, Input, or None")
            payload["user_input"] = user_input._payload()
        encoded = json.dumps(payload, allow_nan=False)
        return Turn(self, lambda handle: handle.execute_slash_batch(encoded), exclusive=False)

    async def run(self, prompt: str | Input) -> TurnOutcome:
        async with self.stream(prompt) as turn:
            async for event in turn:
                if isinstance(event, TurnFinished):
                    return event.outcome
        raise MicroCrabError("protocol", "turn ended without an outcome")

    async def slash(self, command: str, raw_args: str = "") -> TurnOutcome:
        return await self.slash_batch((SlashInvocation(command, raw_args),))

    async def slash_batch(
        self,
        commands: Sequence[SlashInvocation],
        *,
        user_input: str | Input | None = None,
    ) -> TurnOutcome:
        async with self.stream_slash_batch(commands, user_input=user_input) as turn:
            async for event in turn:
                if isinstance(event, TurnFinished):
                    return event.outcome
        raise MicroCrabError("protocol", "slash turn ended without an outcome")

    async def checkpoint(self) -> None:
        handle = self._active()
        if self._open_turns:
            raise MicroCrabError("busy", "checkpoint requires an idle session")
        await _settle(asyncio.create_task(_native(handle.checkpoint())))

    async def travel(self, via: Travel) -> None:
        handle = self._active()
        if not isinstance(via, Travel):
            raise TypeError("via must be a Travel")
        if self._open_turns:
            raise MicroCrabError("busy", "travel requires an idle session")
        payload = json.dumps(via._payload, allow_nan=False)
        await _settle(asyncio.create_task(_native(handle.travel(payload))))

    async def select_mode(self, name: str) -> None:
        handle = self._active()
        if self._open_turns:
            raise MicroCrabError("busy", "mode changes require an idle session")
        await _settle(asyncio.create_task(_native(handle.select_mode(name))))

    async def flush_audit(self) -> None:
        await _native(self._active().flush_audit())

    async def close(self) -> None:
        self._check_owner()
        if self._closing is None:
            self._closing = asyncio.create_task(self._close())
        await _settle(self._closing)

    async def _close(self) -> None:
        handle = self._handle
        if handle is None and self._opening is not None:
            handle = await self._opening
        if handle is None:
            return
        try:
            for turn in tuple(self._open_turns):
                await turn.cancel()
        finally:
            try:
                await _native(handle.close())
            finally:
                self._dropped = handle.audit_dropped_count
                self._handle = None
                await self._callbacks.drain()


def _bad_decision_message() -> dict[str, str]:
    raise TypeError("input sequence must contain DecisionMessage instances")


class Turn:
    """A single-reader async iterator. Exit cancels unfinished work and waits for cleanup."""

    def __init__(
        self,
        session: Session,
        starter: Callable[[_core.NativeSession], Awaitable[_core.NativeTurn]],
        *,
        exclusive: bool,
    ):
        self._session = session
        self._starter = starter
        self._exclusive = exclusive
        self._submission: asyncio.Task[_core.NativeTurn] | None = None
        self._finishing: asyncio.Task[None] | None = None
        self._reading = False
        self._terminal = False

    async def __aenter__(self) -> Self:
        handle = self._session._active()
        if self._submission is not None:
            raise MicroCrabError("busy", "turn already entered")
        if self._exclusive and self._session._primary_turn is not None:
            raise MicroCrabError("busy", "another turn is active")
        self._submission = asyncio.create_task(_native(self._starter(handle)))
        self._session._open_turns.add(self)
        if self._exclusive:
            self._session._primary_turn = self
        try:
            await asyncio.shield(self._submission)
            if self._finishing is not None:
                raise asyncio.CancelledError
            return self
        except BaseException as exc:
            await _cleanup(self.cancel(), exc)
            raise

    async def __aexit__(
        self,
        typ: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await _cleanup(self.cancel(), exc)

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> Event:
        self._session._check_owner()
        if self._terminal:
            raise StopAsyncIteration
        if self._finishing is not None:
            raise asyncio.CancelledError
        if self._submission is None or not self._submission.done():
            raise MicroCrabError("closed", "enter the turn before reading")
        if self._reading:
            raise MicroCrabError("busy", "turn already has a reader")
        self._reading = True
        try:
            event = _event(await _native(self._submission.result().read()))
            self._terminal = isinstance(event, TurnFinished)
            return event
        except BaseException as exc:
            await _cleanup(self.cancel(), exc)
            raise
        finally:
            self._reading = False

    async def cancel(self) -> None:
        self._session._check_owner()
        if self._submission is None:
            raise MicroCrabError("closed", "turn has not been entered")
        if self._finishing is None:
            self._finishing = asyncio.create_task(self._finish(self._submission))
        await _settle(self._finishing)

    async def _finish(self, submission: asyncio.Task[_core.NativeTurn]) -> None:
        try:
            handle = await submission
            await _native(handle.finish())
        finally:
            await self._session._callbacks.drain()
            self._session._open_turns.discard(self)
            if self._session._primary_turn is self:
                self._session._primary_turn = None
