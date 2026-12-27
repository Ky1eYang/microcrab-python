"""Async trampolines invoked only on the application's event loop."""
from __future__ import annotations

import asyncio
import contextvars
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import asdict
from typing import Any

from . import _core
from .api import AuditEvent, Decision, PermissionRequest, Tool, ToolCall, ToolFailure, Usage

_active: contextvars.ContextVar[object | None] = contextvars.ContextVar(
    "microcrab_callback", default=None
)


class Callbacks:
    def __init__(
        self, tools: tuple[Tool, ...],
        review: Callable[[PermissionRequest], Awaitable[Decision]] | None,
        audit: Callable[[AuditEvent], Awaitable[None]] | None,
    ):
        self._tools = {tool.name: tool.handler for tool in tools}
        if len(self._tools) != len(tools):
            raise ValueError("duplicate Python tool name")
        self._review = review
        self._audit = audit
        self._pending: set[asyncio.Task[Any]] = set()

    def reentrant(self) -> bool:
        return _active.get() is self

    async def drain(self) -> None:
        # A thread-safe scheduling notification can precede the coroutine's first poll.
        await asyncio.sleep(0)
        while self._pending:
            await asyncio.wait(tuple(self._pending))

    async def __call__(self, kind: str, data: str, token: _core.Cancellation) -> str:
        if token.is_cancelled():
            raise asyncio.CancelledError
        marker = _active.set(self)
        task = asyncio.current_task()
        assert task is not None
        if kind != "audit":
            self._pending.add(task)
        try:
            work = asyncio.create_task(self._invoke(kind, json.loads(data)))
            signal = token.wait()
            try:
                await asyncio.wait((work, signal), return_when=asyncio.FIRST_COMPLETED)
                if token.is_cancelled():
                    raise asyncio.CancelledError
                return work.result()
            finally:
                signal.cancel()
                if not work.done() and not work.cancelling():
                    work.cancel()
                await asyncio.gather(work, signal, return_exceptions=True)
        finally:
            self._pending.discard(task)
            _active.reset(marker)

    async def _invoke(self, kind: str, data: dict[str, Any]) -> str:
        if kind == "audit" and self._audit is not None:
            if data["usage"] is not None:
                data["usage"] = Usage._parse(data["usage"])
            await self._audit(AuditEvent(**data))
            return ""
        if kind == "permission" and self._review is not None:
            reply = await self._review(PermissionRequest(**data))
            if not isinstance(reply, Decision):
                raise TypeError("permission callback must return a Decision")
            return json.dumps(asdict(reply), allow_nan=False)
        if kind == "tool":
            call = ToolCall(**data)
            result = await self._tools[call.tool](call)
            if isinstance(result, ToolFailure):
                return json.dumps({
                    "content": result.message,
                    "failure": {**asdict(result), "cancelled": False},
                }, allow_nan=False)
            if isinstance(result, str):
                return json.dumps({"content": result})
            if isinstance(result, (Mapping, Sequence)) and not isinstance(result, (bytes, bytearray)):
                return json.dumps({"content": json.dumps(result, ensure_ascii=False, allow_nan=False)})
            raise TypeError("tool must return str, JSON-serializable mapping/sequence, or ToolFailure")
        raise RuntimeError("unregistered callback")
