# microcrab-python

In-process async CPython SDK (`import microcrab`) backed by `microcrab-embed`,
Core's Sans-I/O `RuntimeStateKernel`, `microcrab-host-proxy` (HTTP/2 gRPC), and
PyO3. Run deterministic MicroCrab sessions, pluggable single- and multi-WASM
Component Model agents (`orchestrator.wasm` + `subagents=[...]`), virtual or
remote Hosts, custom persistence backends, external async Python tools, isolated
`generate` / `decision` control calls, and Agent Slash directives directly
inside your Python event loop.

See [`docs/carrier-guide.md`](docs/carrier-guide.md) for the full carrier
architecture, custom `PythonFs` / `StoragePort` contracts, and operational
invariants.

## Capabilities

- **Shared `Engine` & Capability Probing**: Reuse a process-level `Engine` and
  inspect `.wasm` components read-only via `await engine.probe_agent(wasm, host=...)`,
  returning `AgentProbeReport` (`healthy`, `digest`, `agents`, `failure_phase`,
  `failure_code`, `diagnostic`).
- **Pluggable Multi-WASM Agents**: Load `.wasm` components by `Path`, `str`, raw
  `bytes`, or `AgentSpec(source, sha256=...)`, and pass `subagents=[...]` to run
  cross-component WASM delegation (`orchestrator.wasm` delegating to bound
  `coding.wasm` / `universal.wasm` children) with explicit child
  `AgentLifecycle` binding and live parent `PermissionController` ceiling
  inheritance.
- **Pluggable Host Carriers (`microcrab.hosts`)**:
  - `NativeHost(workspace)` — local OS carrier backed by `microcrab-host-native`.
  - `Hostless()` — zero-capability diskless sandbox.
  - `PythonHost(fs=..., process=...)` — domain-frozen Python runtime carrier
    with the 7-method async `PythonFs` ABC, built-in thread-safe `MemoryVfs`
    (with `authority_id` version authority and traversal guards), `PythonProcess`,
    closed `HostToolError` mapping, and raw Python exception redaction.
  - `GrpcHost.connect(url, token=..., origin=...)` — zero-GIL Rust `HostProxy`
    HTTP/2 gRPC carrier talking directly to `microcrab-host daemon`.
- **Custom Persistence (`microcrab.storage`)**:
  - `MemoryStorage()` — zero-GIL in-memory `RuntimeStoragePort`.
  - `StoragePort` — 4-method async persistence contract (`is_durable`,
    `load_state`, `commit_tx`, `get_blob`) wrapping Core's Sans-I/O
    `RuntimeStateKernel` (CAS fencing, redo trees, content hashing, owner scope).
  - `SqliteStorage(path)` — built-in WAL-mode SQLite backend supporting
    `session_id`, multi-tenant `owner` isolation, and lossless `restore=True`.
- **Model Roles, Control Plane & Hooks**: `Model`, `DecisionModel`,
  `ModelRoles` (`functional_generate`, `delegate_generate`,
  `functional_decision`), `replace_model_roles(...)`, `generate()`, `decision()`,
  `list_slash_commands()`, `slash()` / `slash_batch()`, `stream_slash()` /
  `stream_slash_batch()`, async `@tool`, `Rule` policy with `on_permission`
  (and optional `action_review=True`), redacted `on_audit`, typed `Input`
  (`TextPart`, `ImagePart`), and `checkpoint()` / `travel(Travel.undo() | Travel.redo())`.

## Installation

```sh
pip install microcrab
```

`microcrab` ships prebuilt `abi3` wheels for Linux (`manylinux` x86_64 / aarch64)
and Windows (`x64`) on Python 3.11+, with a SHA-256 verified `universal.wasm`
agent bundled inside the package (`AgentSpec.universal()`).

## Quick Use

### 0. Zero-Setup Bundled `universal.wasm` + `Model.from_env()`

```python
import asyncio
from microcrab import AgentSpec, Engine, Hostless, Model, Rule, tool


@tool(
    name="get_status",
    description="Return structured runtime status.",
    parameters={"type": "object", "properties": {}, "additionalProperties": False},
)
async def get_status(call):
    return {"healthy": True, "version": "0.3.1"}  # dicts/lists auto-serialize to JSON


async def main() -> None:
    model = Model.from_env(model="gpt-4o-mini")  # reads MICROCRAB_* / OPENAI_*
    async with Engine() as engine:
        async with engine.session(
            model=model,
            host=Hostless(),
            agent=AgentSpec.universal(),
            tools=[get_status],
            permissions=[Rule.allow("get_status")],
        ) as session:
            outcome = await session.run("Check runtime status.")
            print(outcome.content)


asyncio.run(main())
```

### 1. Virtual `MemoryVfs` + Durable `SqliteStorage` (`restore=True`)

```python
import asyncio
from pathlib import Path
from microcrab import (
    AgentSpec,
    Engine,
    MemoryVfs,
    Model,
    PythonHost,
    Rule,
    Session,
    SqliteStorage,
)


async def main() -> None:
    vfs = MemoryVfs({"app.py": "def add(a, b):\n    return a - b\n"})
    host = PythonHost(fs=vfs)
    model = Model(endpoint="https://api.openai.com/v1/chat/completions", model="gpt-4o-mini")

    async with Engine() as engine, SqliteStorage("./state.sqlite3") as store:
        report = await engine.probe_agent(Path("coding.wasm"), host=host)
        assert report.healthy, report.diagnostic

        async with Session(
            engine=engine,
            session_id="task-001",
            owner="tenant-a",
            storage=store,
            host=host,
            model=model,
            agent=AgentSpec(Path("coding.wasm")),
            mode="build",
            permissions=[Rule.allow("read"), Rule.allow("write")],
        ) as session:
            outcome = await session.run("Inspect app.py and fix the subtraction bug.")
            await session.checkpoint()
            print(outcome.stop_reason, outcome.content)

        # Resume the same session cleanly in a later run (owner mismatch fails closed).
        async with Session(
            engine=engine,
            session_id="task-001",
            owner="tenant-a",
            storage=store,
            restore=True,
            host=host,
            model=model,
            agent=Path("coding.wasm"),
            mode="build",
            permissions=[Rule.allow("read"), Rule.allow("write")],
        ) as resumed:
            follow_up = await resumed.run("Summarize what you changed.")
            print(follow_up.content)


asyncio.run(main())
```

### 2. Multi-WASM Orchestration (`orchestrator.wasm` + `subagents`)

```python
import asyncio
from pathlib import Path
from microcrab import Engine, MemoryVfs, Model, ModelRoles, PythonHost, Rule, Session


async def main() -> None:
    main_model = Model(endpoint="https://api.openai.com/v1/chat/completions", model="gpt-4o")
    worker_model = Model(endpoint="https://api.openai.com/v1/chat/completions", model="gpt-4o-mini")
    host = PythonHost(fs=MemoryVfs({"README.md": "hello\n"}))

    async with Engine() as engine:
        async with Session(
            engine=engine,
            model=main_model,
            roles=ModelRoles(delegate_generate=worker_model),
            host=host,
            agent=Path("orchestrator.wasm"),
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
            outcome = await session.run("Deploy a coder_reviewer topology for README.md.")
            print(outcome.content)


asyncio.run(main())
```

### 3. Remote `GrpcHost`, Async `@tool` & System 1 `DecisionModel`

```python
import asyncio
from pathlib import Path
from microcrab import (
    Decision,
    DecisionModel,
    GrpcHost,
    Model,
    ModelRoles,
    PredicateQuestion,
    Rule,
    Session,
    TextDelta,
    TurnFinished,
    tool,
)


@tool(
    name="lookup_area",
    description="Return the responsibility of a repository component.",
    parameters={
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    },
)
async def lookup_area(call):
    return {"core": "Sans-FS runtime"}.get(call.arguments["name"], "unknown")


async def main() -> None:
    model = Model(endpoint="https://api.openai.com/v1/chat/completions", model="gpt-4o-mini")
    judge = DecisionModel(
        endpoint="https://api.openai.com/v1/systemone",
        model="decision-model",
        protocol="systemone",
    )

    async def approve(request):
        return Decision.allow()

    async with GrpcHost.connect(
        "http://127.0.0.1:50051",
        token="pairing-token-from-microcrab-host",
        origin="http://localhost",
    ) as host:
        async with Session(
            model=model,
            roles=ModelRoles(functional_decision=judge),
            host=host,
            agent=Path("coding.wasm"),
            mode="build",
            tools=[lookup_area],
            permissions=[Rule.allow("read"), Rule.ask("lookup_area")],
            on_permission=approve,
        ) as session:
            check = await session.decision(
                {"safe": PredicateQuestion("Is this read-only?")},
                input="lookup_area(core)",
            )
            print("decision:", check.backend, check.answers["safe"])

            async with session.stream("Explain what core owns.") as turn:
                async for event in turn:
                    if isinstance(event, TextDelta):
                        print(event.text, end="", flush=True)
                    elif isinstance(event, TurnFinished):
                        print("\nstop:", event.outcome.stop_reason)


asyncio.run(main())
```

## Examples

Both examples run completely offline using embedded loopback SSE fixture servers:

```sh
python examples/session_hello.py --offline --wasm ../.microcrab/agents/universal.wasm

python examples/carrier_showcase.py --offline \
  --universal-wasm ../.microcrab/agents/universal.wasm \
  --coding-wasm ../.microcrab/agents/coding.wasm \
  --orchestrator-wasm ../.microcrab/agents/orchestrator.wasm \
  --host-bin ../target/py-build/debug/microcrab-host.exe
```

Omit `--host-bin` to skip the `GrpcHost` section; pass `--endpoint`, `--model`,
and `--key-env` instead of `--offline` to run against a live OpenAI-compatible
provider.

## Build from Source

Requires Rust (edition 2024, MSRV 1.95.0), Python 3.11+, and `maturin`. Core
crates resolve directly from crates.io (and `microcrab-host-proxy` /
`microcrab-host-protocol` from pinned GitHub commits):

```sh
maturin build --release --manifest-path Cargo.toml --out dist --locked
pip install dist/microcrab-*.whl
```

Run the integration test suite (set the WASM and Host binary env vars to cover
real components and gRPC Host end-to-end):

```sh
export MICROCRAB_UNIVERSAL_WASM=../.microcrab/agents/universal.wasm
export MICROCRAB_CODING_WASM=../.microcrab/agents/coding.wasm
export MICROCRAB_ORCHESTRATOR_WASM=../.microcrab/agents/orchestrator.wasm
export MICROCRAB_HOST_BIN=../target/py-build/debug/microcrab-host
python -m unittest discover -s tests -v
```

## Documentation

- [`docs/carrier-guide.md`](docs/carrier-guide.md) — Engine, multi-WASM subagents,
  Host carrier matrix, custom `PythonFs` & `StoragePort` contracts, and runtime
  invariants.
- Superproject root (`docs/architecture/python-status.md`) — cross-repository
  governance and source pin history.

## License

MIT License.
