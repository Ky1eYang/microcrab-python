"""Pluggable Host carriers: NativeHost, Hostless, PythonHost, MemoryVfs, and GrpcHost."""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, Self

from . import _core

HostErrorCategory = Literal[
    "not_found",
    "permission",
    "timeout",
    "cancelled",
    "conflict",
    "unsupported",
    "io",
]


class HostToolError(Exception):
    """Structured Host failure whose `public_reason` safely crosses into model diagnostics."""

    def __init__(self, category: HostErrorCategory, public_reason: str):
        self.category = category
        self.public_reason = public_reason
        self._microcrab_host_error = json.dumps(
            {"category": category, "public_reason": public_reason},
            allow_nan=False,
        )
        super().__init__(public_reason)


class HostCarrier:
    """Base type for pluggable MicroCrab Host carriers."""

    _host_kind: str


class NativeHost(HostCarrier):
    """Local OS workspace carrier backed by Rust `microcrab-host-native`."""

    _host_kind = "native"

    def __init__(
        self,
        workspace: str | Path = ".",
        *,
        max_memory_bytes: int | None = None,
        capture_ring_bytes: int | None = None,
    ):
        self.workspace = Path(workspace)
        self.max_memory_bytes = max_memory_bytes
        self.capture_ring_bytes = capture_ring_bytes


class Hostless(HostCarrier):
    """Zero-capability virtual Host with no filesystem, shell, process, or network ports."""

    _host_kind = "hostless"

    def __init__(self, *, description: str | None = None):
        self.description = description


@dataclass(frozen=True)
class FsStat:
    kind: Literal["file", "dir", "symlink"]
    size: int
    modified_ms: int | None = None


@dataclass(frozen=True)
class FsDirEntry:
    name: str
    kind: Literal["file", "dir", "symlink"]


class PythonFs(ABC):
    """7-method async virtual filesystem interface for `PythonHost`."""

    @abstractmethod
    async def stat(self, path: str) -> FsStat: ...

    @abstractmethod
    async def list_dir(self, path: str) -> Sequence[FsDirEntry]: ...

    @abstractmethod
    async def read_bytes(self, path: str) -> bytes: ...

    @abstractmethod
    async def write_bytes(
        self,
        path: str,
        data: bytes,
        *,
        create: bool = True,
        truncate: bool = True,
        exclusive: bool = False,
    ) -> None: ...

    @abstractmethod
    async def mkdir(self, path: str, *, parents: bool = False) -> None: ...

    @abstractmethod
    async def rename(self, src: str, dst: str) -> None: ...

    @abstractmethod
    async def remove(self, path: str, *, recursive: bool = False) -> None: ...


def _norm_vfs_path(path: str) -> str:
    raw = path.replace("\\", "/").strip()
    if "\0" in raw or raw.startswith("/"):
        raise HostToolError("permission", "path escapes virtual workspace root")
    parts: list[str] = []
    for seg in raw.split("/"):
        if seg in ("", "."):
            continue
        if seg == "..":
            if not parts:
                raise HostToolError("permission", "path escapes virtual workspace root")
            parts.pop()
        else:
            parts.append(seg)
    return ".".join(()) if not parts else "/".join(parts)


class MemoryVfs(PythonFs):
    """Thread-safe in-memory hierarchical virtual filesystem with version authority."""

    def __init__(
        self,
        initial_files: Mapping[str, bytes | bytearray | str] | None = None,
        *,
        authority_id: str | None = None,
    ):
        self.authority_id = authority_id or f"memory-vfs://{uuid.uuid4()}"
        self._files: dict[str, tuple[bytes, int]] = {}
        self._dirs: set[str] = {""}
        if initial_files:
            for rel, content in initial_files.items():
                key = _norm_vfs_path(rel)
                if not key:
                    raise ValueError("cannot initialize workspace root as a file")
                raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
                self._ensure_parents(key)
                self._files[key] = (raw, int(time.time() * 1000))

    def _ensure_parents(self, key: str) -> None:
        parts = key.split("/")
        for i in range(1, len(parts)):
            self._dirs.add("/".join(parts[:i]))

    def _parent(self, key: str) -> str:
        return key.rsplit("/", 1)[0] if "/" in key else ""

    def files_snapshot(self) -> dict[str, bytes]:
        return {k: v[0] for k, v in self._files.items()}

    def read_text(self, path: str) -> str:
        key = _norm_vfs_path(path)
        entry = self._files.get(key)
        if entry is None:
            raise FileNotFoundError(path)
        return entry[0].decode("utf-8")

    async def stat(self, path: str) -> FsStat:
        key = _norm_vfs_path(path)
        if key in self._dirs:
            return FsStat(kind="dir", size=0)
        entry = self._files.get(key)
        if entry is not None:
            return FsStat(kind="file", size=len(entry[0]), modified_ms=entry[1])
        raise HostToolError("not_found", f"path not found: {key or '.'}")

    async def list_dir(self, path: str) -> Sequence[FsDirEntry]:
        key = _norm_vfs_path(path)
        if key not in self._dirs:
            if key in self._files:
                raise HostToolError("conflict", f"path is not a directory: {key}")
            raise HostToolError("not_found", f"directory not found: {key or '.'}")
        prefix = "" if not key else f"{key}/"
        seen: dict[str, Literal["file", "dir"]] = {}
        for d in self._dirs:
            if not d or (prefix and not d.startswith(prefix)):
                continue
            rest = d[len(prefix) :]
            if "/" not in rest:
                seen[rest] = "dir"
        for f in self._files:
            if prefix and not f.startswith(prefix):
                continue
            rest = f[len(prefix) :]
            if "/" not in rest:
                seen[rest] = "file"
        return [FsDirEntry(name=name, kind=kind) for name, kind in sorted(seen.items())]

    async def read_bytes(self, path: str) -> bytes:
        key = _norm_vfs_path(path)
        if key in self._dirs:
            raise HostToolError("conflict", f"path is a directory: {key or '.'}")
        entry = self._files.get(key)
        if entry is None:
            raise HostToolError("not_found", f"file not found: {key}")
        return entry[0]

    async def write_bytes(
        self,
        path: str,
        data: bytes,
        *,
        create: bool = True,
        truncate: bool = True,
        exclusive: bool = False,
    ) -> None:
        key = _norm_vfs_path(path)
        if not key:
            raise HostToolError("conflict", "cannot write workspace root")
        if key in self._dirs:
            raise HostToolError("conflict", f"path is a directory: {key}")
        parent = self._parent(key)
        if parent not in self._dirs:
            raise HostToolError("not_found", f"parent directory not found: {parent}")
        exists = key in self._files
        if exists and exclusive:
            raise HostToolError("conflict", f"file already exists: {key}")
        if not exists and not create:
            raise HostToolError("not_found", f"file not found: {key}")
        payload = bytes(data) if (truncate or not exists) else self._files[key][0] + bytes(data)
        self._files[key] = (payload, int(time.time() * 1000))

    async def mkdir(self, path: str, *, parents: bool = False) -> None:
        key = _norm_vfs_path(path)
        if not key:
            return
        if key in self._files:
            raise HostToolError("conflict", f"file exists at path: {key}")
        if parents:
            self._ensure_parents(key)
            self._dirs.add(key)
        else:
            parent = self._parent(key)
            if parent not in self._dirs:
                raise HostToolError("not_found", f"parent directory not found: {parent}")
            self._dirs.add(key)

    async def rename(self, src: str, dst: str) -> None:
        skey = _norm_vfs_path(src)
        dkey = _norm_vfs_path(dst)
        if not skey or not dkey:
            raise HostToolError("conflict", "cannot rename workspace root")
        dparent = self._parent(dkey)
        if dparent not in self._dirs:
            raise HostToolError("not_found", f"destination parent not found: {dparent}")
        if skey in self._files:
            if dkey in self._dirs:
                raise HostToolError("conflict", f"destination is a directory: {dkey}")
            self._files[dkey] = self._files.pop(skey)
            return
        if skey in self._dirs:
            if dkey in self._files or dkey in self._dirs:
                raise HostToolError("conflict", f"destination already exists: {dkey}")
            sprefix = f"{skey}/"
            new_dirs = {dkey}
            for d in list(self._dirs):
                if d.startswith(sprefix):
                    self._dirs.remove(d)
                    new_dirs.add(f"{dkey}/{d[len(sprefix):]}")
            self._dirs.remove(skey)
            self._dirs.update(new_dirs)
            for f in list(self._files):
                if f.startswith(sprefix):
                    self._files[f"{dkey}/{f[len(sprefix):]}"] = self._files.pop(f)
            return
        raise HostToolError("not_found", f"source not found: {skey}")

    async def remove(self, path: str, *, recursive: bool = False) -> None:
        key = _norm_vfs_path(path)
        if not key:
            raise HostToolError("permission", "cannot remove workspace root")
        if key in self._files:
            del self._files[key]
            return
        if key in self._dirs:
            prefix = f"{key}/"
            has_child = any(f.startswith(prefix) for f in self._files) or any(
                d.startswith(prefix) for d in self._dirs
            )
            if has_child and not recursive:
                raise HostToolError("conflict", f"directory not empty: {key}")
            for f in [p for p in self._files if p.startswith(prefix)]:
                del self._files[f]
            for d in [p for p in self._dirs if p == key or p.startswith(prefix)]:
                self._dirs.remove(d)
            return
        raise HostToolError("not_found", f"path not found: {key}")


@dataclass(frozen=True)
class ProcessResult:
    code: int | None = 0
    stdout: bytes = b""
    stderr: bytes = b""


class PythonProcess(ABC):
    """Async virtual process runner for `PythonHost`."""

    @abstractmethod
    async def exec_process(
        self,
        command: Sequence[str],
        *,
        cwd: str,
        env: Mapping[str, str],
        cancel: _core.Cancellation,
    ) -> ProcessResult: ...


class PythonHost(HostCarrier):
    """Host carrier backed directly by Python async `PythonFs` / `PythonProcess` objects."""

    _host_kind = "python"

    def __init__(
        self,
        *,
        fs: PythonFs | None = None,
        process: PythonProcess | None = None,
        os_family: Literal["unix", "windows", "other"] = "other",
        os: str = "python-host",
        arch: str = "virtual",
        shell: str = "",
        version_authority: str | None = None,
        description: str | None = None,
    ):
        self.fs = fs
        self.process = process
        if process is not None and not shell.strip():
            shell = "pwsh" if os_family == "windows" else "sh"
        if version_authority is None and fs is not None and hasattr(fs, "authority_id"):
            candidate = getattr(fs, "authority_id")
            if isinstance(candidate, str) and candidate.strip():
                version_authority = candidate
        self._config_json = json.dumps(
            {
                "os_family": os_family,
                "os": os,
                "arch": arch,
                "shell": shell,
                "version_authority": version_authority,
                "description": description,
                "has_fs": fs is not None,
                "has_process": process is not None,
            },
            allow_nan=False,
        )

    async def _dispatch(
        self,
        op: str,
        args_json: str,
        raw_bytes: bytes | None,
        cancel: _core.Cancellation,
    ) -> Any:
        if cancel.is_cancelled():
            raise asyncio.CancelledError
        args = json.loads(args_json)
        if op == "fs.stat":
            assert self.fs is not None
            st = await self.fs.stat(args["path"])
            return json.dumps(
                {"kind": st.kind, "size": st.size, "modified_ms": st.modified_ms},
                allow_nan=False,
            )
        if op == "fs.list_dir":
            assert self.fs is not None
            entries = await self.fs.list_dir(args["path"])
            return json.dumps(
                [{"name": e.name, "kind": e.kind} for e in entries],
                allow_nan=False,
            )
        if op == "fs.read_bytes":
            assert self.fs is not None
            data = await self.fs.read_bytes(args["path"])
            return bytes(data)
        if op == "fs.write_bytes":
            assert self.fs is not None
            await self.fs.write_bytes(
                args["path"],
                bytes(raw_bytes or b""),
                create=bool(args.get("create", True)),
                truncate=bool(args.get("truncate", True)),
                exclusive=bool(args.get("exclusive", False)),
            )
            return "{}"
        if op == "fs.mkdir":
            assert self.fs is not None
            await self.fs.mkdir(args["path"], parents=bool(args.get("parents", False)))
            return "{}"
        if op == "fs.rename":
            assert self.fs is not None
            await self.fs.rename(args["src"], args["dst"])
            return "{}"
        if op == "fs.remove":
            assert self.fs is not None
            await self.fs.remove(args["path"], recursive=bool(args.get("recursive", False)))
            return "{}"
        if op == "process.exec":
            assert self.process is not None
            result = await self.process.exec_process(
                args["command"],
                cwd=args["cwd"],
                env=args.get("env", {}),
                cancel=cancel,
            )
            return json.dumps(
                {
                    "code": result.code,
                    "stdout": list(bytes(result.stdout)),
                    "stderr": list(bytes(result.stderr)),
                },
                allow_nan=False,
            )
        raise HostToolError("unsupported", f"unsupported python host op: {op}")


class _GrpcHostConnection:
    """Dual awaitable / async context manager returned by `GrpcHost.connect(...)`."""

    def __init__(self, args: dict[str, Any]):
        self._args = args
        self._host: GrpcHost | None = None

    def __await__(self):
        return self._open().__await__()

    async def _open(self) -> GrpcHost:
        if self._host is None:
            try:
                native = await _core.NativeGrpcHost.connect(**self._args)
            except _core.NativeError as exc:
                from .api import MicroCrabError

                code, message = exc.args
                raise MicroCrabError(code, message) from None
            self._host = GrpcHost(native)
        return self._host

    async def __aenter__(self) -> GrpcHost:
        return await self._open()

    async def __aexit__(
        self,
        typ: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self._host is not None:
            await self._host.close()


class GrpcHost(HostCarrier):
    """Pure-Rust data-plane remote Host carrier connected via HTTP/2 gRPC."""

    _host_kind = "grpc"

    def __init__(self, native: _core.NativeGrpcHost):
        self._native = native

    @classmethod
    def connect(
        cls,
        url: str,
        *,
        token: str | None = None,
        directory: str | None = None,
        project_id: str = "python-session",
        origin: str = "http://localhost",
        expected_host_id: str | None = None,
        expected_workspace_id: str | None = None,
    ) -> _GrpcHostConnection:
        return _GrpcHostConnection(
            {
                "url": url,
                "token": token,
                "directory": directory,
                "project_id": project_id,
                "origin": origin,
                "expected_host_id": expected_host_id,
                "expected_workspace_id": expected_workspace_id,
            }
        )

    @property
    def host_id(self) -> str:
        return self._native.host_id

    @property
    def workspace_id(self) -> str:
        return self._native.workspace_id

    @property
    def platform(self) -> str:
        return self._native.platform

    @property
    def is_connected(self) -> bool:
        return self._native.is_connected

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
        await self._native.close()


__all__ = [
    "FsDirEntry",
    "FsStat",
    "GrpcHost",
    "HostCarrier",
    "HostErrorCategory",
    "HostToolError",
    "Hostless",
    "MemoryVfs",
    "NativeHost",
    "ProcessResult",
    "PythonFs",
    "PythonHost",
    "PythonProcess",
]
