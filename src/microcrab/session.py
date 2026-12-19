"""One asyncio loop owns each Session and its callback lifetimes."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from types import TracebackType
from typing import Self, TypeVar

from . import _core
from ._callbacks import Callbacks
from .api import (
    AuditEvent, Decision, Event, Input, MicroCrabError, Model, PermissionRequest,
    Rule, Tool, TurnFinished, TurnOutcome, _event,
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
        self, *, model: Model, agent: str | Path | None = None,
        mode: str | None = None, host: None = None, workspace: str | Path | None = None,
        system: str | None = None, tools: Sequence[Tool] = (), permissions: Sequence[Rule] = (),
        on_permission: Callable[[PermissionRequest], Awaitable[Decision]] | None = None,
        on_audit: Callable[[AuditEvent], Awaitable[None]] | None = None,
        permission_timeout_ms: int = 120_000,
    ):
        if host is not None:
            raise TypeError("this build supports only the default local Host")
        if not isinstance(model, Model):
            raise TypeError("model must be a Model")
        if mode is not None and agent is None:
            raise ValueError("mode requires an Agent component")
        if type(permission_timeout_ms) is not int or not 0 < permission_timeout_ms <= 2**63 - 1:
            raise ValueError("permission_timeout_ms must be a positive integer in range")
        self._workspace = Path(workspace) if workspace is not None else Path(".")
        self._agent = Path(agent) if agent is not None else None
        tools = tuple(tools)
        self._callbacks = Callbacks(tools, on_permission, on_audit)
        self._options = json.dumps({
            "model": {**asdict(model), "headers": dict(model.headers or {})},
            "mode": mode,
            "system": system,
            "tools": [
                {"name": t.name, "description": t.description, "parameters": dict(t.parameters)}
                for t in tools
            ],
            "permissions": [rule._payload() for rule in permissions],
            "permission_timeout_ms": permission_timeout_ms,
            "review": on_permission is not None,
            "audit": on_audit is not None,
        }, allow_nan=False)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._handle: _core.NativeSession | None = None
        self._opening: asyncio.Task[_core.NativeSession] | None = None
        self._closing: asyncio.Task[None] | None = None
        self._turn: Turn | None = None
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
        agent = cwd / self._agent if self._agent is not None else None
        options, self._options = self._options, ""
        self._opening = asyncio.create_task(_native(
            _core.NativeSession.open(options, self._callbacks, cwd / self._workspace, agent)
        ))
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

    async def __aexit__(self, typ: type[BaseException] | None, exc: BaseException | None,
                        tb: TracebackType | None) -> None:
        await _cleanup(self.close(), exc)

    @property
    def id(self) -> str:
        return self._active().id

    @property
    def agent_digest(self) -> str | None:
        return self._active().agent_digest

    @property
    def audit_dropped_count(self) -> int:
        return self._handle.audit_dropped_count if self._handle else self._dropped

    def stream(self, prompt: str | Input) -> Turn:
        self._active()
        if isinstance(prompt, str):
            prompt = Input(prompt)
        if not isinstance(prompt, Input):
            raise TypeError("expected a string or Input")
        return Turn(self, prompt._encode())

    async def run(self, prompt: str | Input) -> TurnOutcome:
        async with self.stream(prompt) as turn:
            async for event in turn:
                if isinstance(event, TurnFinished):
                    return event.outcome
        raise MicroCrabError("protocol", "turn ended without an outcome")

    async def select_mode(self, name: str) -> None:
        handle = self._active()
        if self._turn is not None:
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
            if self._turn is not None:
                await self._turn.cancel()
        finally:
            try:
                await _native(handle.close())
            finally:
                self._dropped = handle.audit_dropped_count
                self._handle = None
                await self._callbacks.drain()


class Turn:
    """A single-reader async iterator. Exit cancels unfinished work and waits for cleanup."""

    def __init__(self, session: Session, data: str):
        self._session = session
        self._data = data
        self._submission: asyncio.Task[_core.NativeTurn] | None = None
        self._finishing: asyncio.Task[None] | None = None
        self._reading = False
        self._terminal = False

    async def __aenter__(self) -> Self:
        handle = self._session._active()
        if self._submission is not None or self._session._turn is not None:
            raise MicroCrabError("busy", "turn already entered or another turn is active")
        self._submission = asyncio.create_task(_native(handle.submit(self._data)))
        self._session._turn = self
        try:
            await asyncio.shield(self._submission)
            if self._finishing is not None:
                raise asyncio.CancelledError
            return self
        except BaseException as exc:
            await _cleanup(self.cancel(), exc)
            raise

    async def __aexit__(self, typ: type[BaseException] | None, exc: BaseException | None,
                        tb: TracebackType | None) -> None:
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
            self._session._turn = None
