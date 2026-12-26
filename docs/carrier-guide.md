# MicroCrab Python Carrier Guide

Design contracts and best practices for embedding `microcrab` in Python services
and applications using pluggable WASM agents, Host carriers, and custom storage
backends.

## 1. Shared `Engine`, `AgentSpec`, and Multi-WASM `subagents`

### Reuse one `Engine` per process / event loop

Creating an `Engine` owns a shared Tokio runtime handle and Wasmtime probing
context. Open it once with `async with Engine() as engine:` and pass it into
sessions that share the same loop:

```python
async with Engine() as engine:
    report = await engine.probe_agent(Path("coding.wasm"), host=host)
    if not report.healthy:
        raise RuntimeError(f"{report.failure_phase}/{report.failure_code}: {report.diagnostic}")
```

`probe_agent(...)` accepts `Path`, `str`, `bytes`, `bytearray`, or `AgentSpec`,
and accepts either `host=...` or `workspace=...` (never both). It returns an
`AgentProbeReport`:

- `healthy: bool` — whether static catalog discovery and Host-bound resolution succeeded.
- `digest: str` — lowercase SHA-256 hex digest of the exact component bytes.
- `agents: tuple[ProbedAgent, ...]` — each with `name`, `modes`, and Host-projected `tools`.
- `failure_phase`, `failure_code`, `diagnostic` — populated when unhealthy.

### Pluggable multi-WASM delegation (`subagents`)

Pass `agent=` for the main session component and `subagents=[...]` for sibling
WASM components:

```python
async with Session(
    engine=engine,
    model=main_model,
    roles=ModelRoles(delegate_generate=worker_model),
    host=host,
    agent=AgentSpec(Path("orchestrator.wasm"), sha256=orch_sha),
    subagents=[Path("coding.wasm"), Path("universal.wasm")],
    permissions=[
        Rule.allow("subagent_deploy_topology"),
        Rule.allow("subagent_status"),
        Rule.allow("subagent_close"),
        Rule.allow("delegate"),
        Rule.allow("job"),
        Rule.allow("send_message"),
    ],
) as session:
    ...
```

Key delegation invariants enforced by Rust Core (`microcrab-session`):

1. **Frozen creation-time catalog**: `main` component's `selection_catalog()` and
   all `subagents` metadata are merged and validated before session start.
   Duplicate agent names are rejected.
2. **Explicit child `AgentLifecycle` binding**: Every delegated child session
   (same-component or cross-component) loads with `WasmAgent::load_selected` /
   `binding.resolve_selected` and attaches `with_agent_binding(agent.lifecycle())`,
   so Guest `on-session-created` hooks, round hooks, and per-child component
   SHA-256 pins stay intact.
3. **Anti-substitution**: If the parent component declares an Agent identity
   itself, Core still requires any child matching that identity to originate from
   the parent's exact component digest. Separate bound WASM components are only
   admitted for identities **not** declared by the parent component.
4. **Live permission ceiling**: Every child session inherits the parent
   `PermissionController` policy snapshot and live ceiling via
   `.permission_parent(...)`, ensuring a child can never escalate beyond the
   parent session's active permissions.

## 2. Host Carriers (`microcrab.hosts`)

Choose the narrowest carrier that matches your trust and deployment boundary:

| Carrier | Backing Implementation | Best For | Filesystem / Process |
| --- | --- | --- | --- |
| `Hostless()` | Pure Rust zero-capability carrier | Stateless chat, planning, or read-only orchestration with no Host tools | None |
| `NativeHost(workspace)` | Rust `microcrab-host-native` | Local CLI tools or single-machine dev workspaces | OS workspace root |
| `PythonHost(fs=..., process=...)` | Domain-frozen Rust adapter calling async Python `PythonFs` / `PythonProcess` | Virtual workspaces (`MemoryVfs`), S3/cloud VFS, container/notebook bridges, strict custom sandboxes | Exactly what `fs` / `process` provide |
| `GrpcHost.connect(url, ...)` | Pure-Rust `microcrab-host-proxy` over HTTP/2 gRPC | Connecting directly to a remote or isolated `microcrab-host daemon` with zero GIL overhead on data plane | Remote Host workspace |

### Implementing a custom `PythonFs`

Subclass `PythonFs` and implement all 7 async methods:

- `async def stat(self, path: str) -> FsStat`
- `async def list_dir(self, path: str) -> Sequence[FsDirEntry]`
- `async def read_bytes(self, path: str) -> bytes`
- `async def write_bytes(self, path: str, data: bytes, *, create: bool = True, truncate: bool = True, exclusive: bool = False) -> None`
- `async def mkdir(self, path: str, *, parents: bool = False) -> None`
- `async def rename(self, src: str, dst: str) -> None`
- `async def remove(self, path: str, *, recursive: bool = False) -> None`

Rules enforced across the Rust/Python boundary:

- **Relative paths only**: The Rust adapter rejects absolute paths, `\0`, and
  `..` escapes before calling Python (`normalize_rel_path`). Normalize again
  inside custom `PythonFs` implementations (as `MemoryVfs` does).
- **Version authority**: `PythonHost(..., version_authority=...)` defaults to
  `fs.authority_id` when present (e.g. `MemoryVfs.authority_id`). Core computes
  SHA-256 content hashes for optimistic edit/preflight mutation checks.
- **Closed errors & redaction**: Raise `HostToolError(category, public_reason)`
  where `category` is one of `"not_found"`, `"permission"`, `"timeout"`,
  `"cancelled"`, `"conflict"`, `"unsupported"`, `"io"`. Any unexpected Python
  exception (such as a database DSN or secret string) is redacted into a generic
  Host I/O error before reaching model-visible context.
- **Process execution (`PythonProcess`)**: When `process=` is passed with an
  empty `shell=`, `PythonHost` defaults `shell` to `"pwsh"` on `os_family="windows"`
  and `"sh"` otherwise so Guest tool projection gets a valid portable shell name.
  Check `cancel.is_cancelled()` cooperatively for long-running commands.

### Connecting to `microcrab-host` via `GrpcHost`

`GrpcHost.connect(...)` performs the `Inspect -> Pair -> Hello` HTTP/2 gRPC
handshake, attaches `x-microcrab-execute-token`, spawns the Rust mux task, and
reconciles the Host route for the active generation before returning:

```python
async with GrpcHost.connect(
    f"http://{addr}",
    token=pairing_token,
    origin="http://localhost",
    expected_host_id=host_id,            # optional pin
    expected_workspace_id=workspace_id,  # optional pin
) as host:
    async with Session(
        model=model,
        host=host,
        agent=Path("coding.wasm"),
        mode="build",
        permissions=[Rule.allow("read"), Rule.allow("write")],
    ) as session:
        await session.run("Inspect hello.txt")
```

All file I/O, mutation preflights, glob/grep, and process streams run directly
between Rust Core and `microcrab-host` without acquiring the Python GIL.

## 3. Custom Persistence (`microcrab.storage`)

Core's Sans-I/O `RuntimeStateKernel` owns CAS fencing, revision ordering,
redo-stack linked lists, `ContentOp::Put` extraction, stream hash-chaining, and
multi-tenant `owner` scope checks. Python backends only implement 4 small async
methods on `StoragePort`:

```python
from collections.abc import Sequence
from microcrab import StoragePort, StoreBackendError


class DictStoragePort(StoragePort):
    """Minimal reference StoragePort for testing or adapting an external DB."""

    def __init__(self) -> None:
        self._blobs: dict[tuple[str, str, str], bytes] = {}
        self._deltas: list[str] = []

    async def is_durable(self) -> bool:
        return False

    async def load_state(self) -> tuple[str | None, Sequence[str]]:
        return (None, list(self._deltas))

    async def commit_tx(
        self,
        blobs: Sequence[tuple[str, str, str, bytes]],
        deltas: Sequence[str],
    ) -> None:
        # Real backends (Postgres, SQLite, DynamoDB, etc.) MUST write blobs and
        # deltas atomically in one transaction and raise StoreBackendError on failure.
        for owner, scope_key, digest_hex, data in blobs:
            self._blobs.setdefault((owner, scope_key, digest_hex), bytes(data))
        self._deltas.extend(deltas)

    async def get_blob(self, owner: str, scope_key: str, digest_hex: str) -> bytes | None:
        return self._blobs.get((owner, scope_key, digest_hex))
```

### Contract requirements

- **`commit_tx(blobs, deltas)` must be atomic**: Either every content-addressed
  `(owner, scope_key, digest_hex, bytes)` blob and every ordered `delta_json`
  commits together, or none do. Raise `StoreBackendError(kind, message)` on
  conflict or unavailability.
- **Tenant isolation**: Passing `session_id=...`, `owner=...`, and
  `storage=...` scopes every session and delegated child session under `owner`.
  A different `owner` attempting `restore=True` on an existing `session_id` fails
  closed with `MicroCrabError`.
- **Fail-closed restore**: Passing `restore=True` for a missing `session_id`
  raises `MicroCrabError` instead of silently creating an empty session.
- **Built-in backends**:
  - `MemoryStorage()` — zero-GIL Rust `MemoryStorageInstance` (ephemeral).
  - `SqliteStorage(path)` — WAL-mode (`synchronous=FULL`) SQLite database over
    a dedicated single-worker thread executor; pass `":memory:"` for ephemeral
    SQL testing (`is_durable() == False`).

## 4. Runtime & Security Invariants

- **Single-loop affinity**: Enter each `Session` from one `asyncio` event loop.
  All Rust futures release the GIL (`future_into_py`).
- **Cancellation & cleanup**: Cancelling a task cancels the underlying Rust
  turn/control call and settles cleanup safely even on repeated cancellation.
- **No secret leakage**: API keys, custom headers, raw endpoints, and unhandled
  Python exception strings from `PythonFs` / `PythonProcess` are excluded from
  `repr()`, model-visible context, and ordinary error messages.
- **No callback re-entry deadlocks**: Avoid calling owner-fenced mutations on
  the same `Session` from inside `on_permission` or `on_audit` callbacks.
