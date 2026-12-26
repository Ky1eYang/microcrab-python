"""Pluggable storage backends backed by Core's Sans-I/O `RuntimeStateKernel`."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

from . import _core

StoreErrorKind = Literal[
    "session_retired",
    "pending",
    "unknown",
    "conflict",
    "expired_result",
    "denied_scope",
    "exhausted_budget",
    "corrupt",
    "unavailable",
    "unsupported",
    "invalid_input",
    "not_durable",
    "not_found",
]


class StoreBackendError(Exception):
    """Structured storage backend error forwarded to Core `StoreError`."""

    def __init__(self, kind: StoreErrorKind, message: str):
        self.kind = kind
        self.message = message
        self._microcrab_store_error = json.dumps(
            {"kind": kind, "message": message},
            allow_nan=False,
        )
        super().__init__(message)


class StorageBackend:
    """Base type for pluggable MicroCrab storage backends."""

    _storage_kind: str


class MemoryStorage(StorageBackend):
    """Zero-GIL in-memory `RuntimeStoragePort` backed by Rust `MemoryStorageInstance`."""

    _storage_kind = "memory"

    def __init__(self) -> None:
        self._native = _core.NativeMemoryStorage()


class StoragePort(StorageBackend, ABC):
    """4-method async persistence contract wrapping Core's `RuntimeStateKernel`."""

    _storage_kind = "python"

    @abstractmethod
    async def is_durable(self) -> bool:
        """Return True only if committed writes survive process restarts."""

    @abstractmethod
    async def load_state(self) -> tuple[str | None, Sequence[str]]:
        """Return `(optional_snapshot_json, ordered_runtime_delta_jsons)`."""

    @abstractmethod
    async def commit_tx(
        self,
        blobs: Sequence[tuple[str, str, str, bytes]],
        deltas: Sequence[str],
    ) -> None:
        """Atomically persist content-addressed `(owner, scope_key, digest_hex, bytes)` blobs and deltas."""

    @abstractmethod
    async def get_blob(self, owner: str, scope_key: str, digest_hex: str) -> bytes | None:
        """Return stored blob bytes for `(owner, scope_key, digest_hex)`, or `None`."""

    async def _dispatch(self, op: str, args_json: str, payload: Any) -> Any:
        if op == "is_durable":
            return bool(await self.is_durable())
        if op == "load_state":
            snapshot, deltas = await self.load_state()
            return (snapshot, list(deltas))
        if op == "get_blob":
            args = json.loads(args_json)
            data = await self.get_blob(args["owner"], args["scope_key"], args["digest_hex"])
            return None if data is None else bytes(data)
        if op == "commit_tx":
            blobs_raw, deltas_raw = payload
            blobs = [(o, s, d, bytes(b)) for (o, s, d, b) in blobs_raw]
            await self.commit_tx(blobs, list(deltas_raw))
            return None
        raise StoreBackendError("unsupported", f"unsupported storage op: {op}")


class SqliteStorage(StoragePort):
    """WAL-mode SQLite persistence built directly on the 4-method `StoragePort` contract."""

    def __init__(self, path: str | Path = ":memory:"):
        raw_path = str(path)
        self._is_memory = raw_path == ":memory:"
        self.path = raw_path
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="microcrab-sqlite")
        self._conn = sqlite3.connect(
            raw_path,
            check_same_thread=False,
            isolation_level=None,
        )
        self._closed = False
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        if not self._is_memory:
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=FULL")
        cur.execute("PRAGMA foreign_keys=ON")
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS blobs (
                owner TEXT NOT NULL,
                scope_key TEXT NOT NULL,
                digest_hex TEXT NOT NULL,
                data BLOB NOT NULL,
                PRIMARY KEY (owner, scope_key, digest_hex)
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS wal_deltas (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                delta_json TEXT NOT NULL
            )
            """
        )

    def _run_sync(self, fn: Any, *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return loop.run_in_executor(self._executor, fn, *args)

    def _ensure_open(self) -> None:
        if self._closed:
            raise StoreBackendError("unavailable", "sqlite storage is closed")

    async def is_durable(self) -> bool:
        return not self._is_memory

    async def load_state(self) -> tuple[str | None, Sequence[str]]:
        self._ensure_open()

        def _load() -> tuple[str | None, list[str]]:
            cur = self._conn.execute("SELECT delta_json FROM wal_deltas ORDER BY seq ASC")
            return (None, [row[0] for row in cur.fetchall()])

        return await self._run_sync(_load)

    async def commit_tx(
        self,
        blobs: Sequence[tuple[str, str, str, bytes]],
        deltas: Sequence[str],
    ) -> None:
        self._ensure_open()

        def _commit() -> None:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                if blobs:
                    cur.executemany(
                        "INSERT OR IGNORE INTO blobs (owner, scope_key, digest_hex, data) VALUES (?, ?, ?, ?)",
                        blobs,
                    )
                if deltas:
                    cur.executemany(
                        "INSERT INTO wal_deltas (delta_json) VALUES (?)",
                        [(d,) for d in deltas],
                    )
                cur.execute("COMMIT")
            except BaseException:
                cur.execute("ROLLBACK")
                raise

        await self._run_sync(_commit)

    async def get_blob(self, owner: str, scope_key: str, digest_hex: str) -> bytes | None:
        self._ensure_open()

        def _get() -> bytes | None:
            cur = self._conn.execute(
                "SELECT data FROM blobs WHERE owner = ? AND scope_key = ? AND digest_hex = ?",
                (owner, scope_key, digest_hex),
            )
            row = cur.fetchone()
            return None if row is None else bytes(row[0])

        return await self._run_sync(_get)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        typ: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True

        def _close_conn() -> None:
            self._conn.close()

        await self._run_sync(_close_conn)
        self._executor.shutdown(wait=True)


__all__ = [
    "MemoryStorage",
    "SqliteStorage",
    "StorageBackend",
    "StoragePort",
    "StoreBackendError",
    "StoreErrorKind",
]
