"""End-to-end showcase of the MicroCrab Python carrier architecture.

Demonstrates:
1. Shared `Engine` and read-only `engine.probe_agent(...)` discovery.
2. `PythonHost(fs=MemoryVfs(...))` running `coding.wasm` (`mode="build"`) with zero host disk I/O.
3. Custom `StoragePort` (`DictStoragePort`) and WAL-mode `SqliteStorage` with `restore=True` and tenant isolation.
4. Multi-WASM orchestration (`orchestrator.wasm` + `subagents=[coding.wasm, universal.wasm]`).
5. Optional `GrpcHost.connect(...)` talking to a detached `microcrab-host daemon` (when `--host-bin` is passed).

Usage (offline loopback SSE fixture):
    python examples/carrier_showcase.py --offline \
      --universal-wasm ../.microcrab/agents/universal.wasm \
      --coding-wasm ../.microcrab/agents/coding.wasm \
      --orchestrator-wasm ../.microcrab/agents/orchestrator.wasm \
      --host-bin ../target/py-build/debug/microcrab-host.exe

Usage (live OpenAI-compatible provider):
    python examples/carrier_showcase.py \
      --endpoint URL --model MODEL --key-env ENV_VAR \
      --universal-wasm PATH --coding-wasm PATH --orchestrator-wasm PATH
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from microcrab import (
    AgentSpec,
    Engine,
    GrpcHost,
    Hostless,
    MemoryVfs,
    MicroCrabError,
    Model,
    ModelRoles,
    PythonHost,
    Rule,
    Session,
    SqliteStorage,
    StoragePort,
)


def _tool_call(name: str, *, call_id: str, **arguments: Any) -> dict[str, Any]:
    return {
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps(arguments),
    }


class DictStoragePort(StoragePort):
    """Minimal in-memory reference implementation of the 4-method `StoragePort` contract."""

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
        for owner, scope_key, digest_hex, data in blobs:
            self._blobs.setdefault((owner, scope_key, digest_hex), bytes(data))
        self._deltas.extend(deltas)

    async def get_blob(self, owner: str, scope_key: str, digest_hex: str) -> bytes | None:
        return self._blobs.get((owner, scope_key, digest_hex))


class ScriptedSseServer:
    """Loopback OpenAI-compatible SSE server with separate main & delegate scripts."""

    def __init__(self) -> None:
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0
        self.main_script: list[str | dict[str, Any]] = []
        self.delegate_script: list[str | dict[str, Any]] = []
        self.requests: list[tuple[str, dict[str, Any]]] = []

    async def __aenter__(self) -> ScriptedSseServer:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *args: object) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    @property
    def main_endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}/main/v1/chat/completions"

    @property
    def delegate_endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}/delegate/v1/chat/completions"

    def _sse_body(self, step: str | dict[str, Any]) -> bytes:
        events: list[bytes] = []
        if isinstance(step, str):
            events.append(
                f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': step}, 'finish_reason': None}]})}\n\n".encode()
            )
            finish_reason = "stop"
        else:
            events.append(
                f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': 0, 'id': step['call_id'], 'type': 'function', 'function': {'name': step['name'], 'arguments': step['arguments']}}]}, 'finish_reason': None}]})}\n\n".encode()
            )
            finish_reason = "tool_calls"
        events.append(
            f"data: {json.dumps({'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish_reason}]})}\n\n".encode()
        )
        events.append(
            f"data: {json.dumps({'choices': [], 'usage': {'prompt_tokens': 4, 'completion_tokens': 4, 'total_tokens': 8}})}\n\n".encode()
        )
        events.append(b"data: [DONE]\n\n")
        return b"".join(events)

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            first_line = head.splitlines()[0].decode("ascii", errors="replace")
            path = first_line.split(" ")[1] if len(first_line.split(" ")) >= 2 else "/"
            length = next(
                (
                    int(line.split(b":", 1)[1].strip())
                    for line in head.lower().splitlines()
                    if line.startswith(b"content-length:")
                ),
                0,
            )
            raw_body = await reader.readexactly(length) if length else b"{}"
            payload = json.loads(raw_body.decode("utf-8"))
            self.requests.append((path, payload))

            queue = self.delegate_script if path.startswith("/delegate") else self.main_script
            step: str | dict[str, Any] = queue.pop(0) if queue else "ok"
            body = self._sse_body(step)
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Connection: close\r\n\r\n" + body
            )
            await writer.drain()
        finally:
            writer.close()


async def run_showcase(
    args: argparse.Namespace,
    main_model: Model,
    delegate_model: Model,
    server: ScriptedSseServer | None,
) -> None:
    vfs = MemoryVfs({"app.py": "def add(a, b):\n    return a - b\n", "README.md": "hello\n"})
    py_host = PythonHost(fs=vfs)

    async with Engine() as engine:
        # 1. Read-only capability probing across all configured components.
        u_probe = await engine.probe_agent(args.universal_wasm, host=Hostless())
        c_probe = await engine.probe_agent(args.coding_wasm, host=py_host)
        o_probe = await engine.probe_agent(args.orchestrator_wasm, host=py_host)
        print(
            f"[1/5 probe] universal={u_probe.healthy} ({u_probe.digest[:12]}), "
            f"coding={c_probe.healthy} tools={len(c_probe.agents[0].tools)}, "
            f"orchestrator={o_probe.healthy} tools={len(o_probe.agents[0].tools)}"
        )

        # 2. Pure in-memory PythonHost(fs=MemoryVfs) with coding.wasm (build mode).
        if server is not None:
            server.main_script = [
                _tool_call("read", call_id="s-read", path="app.py"),
                _tool_call(
                    "write",
                    call_id="s-write",
                    path="app.py",
                    content="def add(a, b):\n    return a + b\n",
                ),
                "vfs-fixed",
            ]
        async with Session(
            engine=engine,
            model=main_model,
            host=py_host,
            agent=AgentSpec(args.coding_wasm),
            mode="build",
            permissions=[Rule.allow("read"), Rule.allow("write")],
        ) as session:
            outcome = await session.run("Inspect app.py and fix the subtraction bug.")
            print(f"[2/5 python-host] content={outcome.content!r} app.py={vfs.read_text('app.py')!r}")

        # 3. Custom StoragePort + WAL-mode SqliteStorage restore and tenant isolation.
        dict_store = DictStoragePort()
        if server is not None:
            server.main_script = ["dict-turn-1"]
        async with Session(
            engine=engine,
            session_id="custom-001",
            owner="acme",
            storage=dict_store,
            host=Hostless(),
            model=main_model,
            agent=args.universal_wasm,
        ) as session:
            await session.run("Remember dict-storage-ok.")
            await session.checkpoint()

        if server is not None:
            server.main_script = ["dict-turn-2"]
        async with Session(
            engine=engine,
            session_id="custom-001",
            owner="acme",
            storage=dict_store,
            restore=True,
            host=Hostless(),
            model=main_model,
            agent=args.universal_wasm,
        ) as restored:
            r_out = await restored.run("Confirm restored turn.")

        with tempfile.TemporaryDirectory(prefix="microcrab-showcase-") as tmp_dir:
            tmp = Path(tmp_dir)
            db_path = tmp / "state.sqlite3"
            if server is not None:
                server.main_script = ["sqlite-turn-1"]
            async with SqliteStorage(db_path) as sql_store:
                async with Session(
                    engine=engine,
                    session_id="sql-001",
                    owner="tenant-a",
                    storage=sql_store,
                    host=Hostless(),
                    model=main_model,
                    agent=args.universal_wasm,
                ) as session:
                    await session.run("Persist codeword cobalt-42.")
                    await session.checkpoint()

            if server is not None:
                server.main_script = ["sqlite-turn-2"]
            async with SqliteStorage(db_path) as sql_store:
                async with Session(
                    engine=engine,
                    session_id="sql-001",
                    owner="tenant-a",
                    storage=sql_store,
                    restore=True,
                    host=Hostless(),
                    model=main_model,
                    agent=args.universal_wasm,
                ) as session:
                    s_out = await session.run("Recall codeword.")

                denied = False
                try:
                    async with Session(
                        engine=engine,
                        session_id="sql-001",
                        owner="tenant-b",
                        storage=sql_store,
                        restore=True,
                        host=Hostless(),
                        model=main_model,
                        agent=args.universal_wasm,
                    ):
                        pass
                except MicroCrabError:
                    denied = True
            print(
                f"[3/5 storage] dict_restore={r_out.content!r} "
                f"sqlite_restore={s_out.content!r} tenant_b_denied={denied}"
            )

            # 4. Multi-WASM orchestrator delegating to separate coding.wasm & universal.wasm.
            if server is not None:
                server.main_script = [
                    _tool_call(
                        "subagent_deploy_topology",
                        call_id="s-deploy",
                        preset="coder_reviewer",
                        nodes=[
                            {
                                "role": "coder",
                                "target": "coding",
                                "input": "Check README.md",
                                "interaction": "persistent",
                            },
                            {
                                "role": "reviewer",
                                "target": "universal",
                                "input": "Review coder notes",
                                "interaction": "persistent",
                            },
                        ],
                    ),
                    _tool_call("subagent_status", call_id="s-status"),
                    _tool_call("subagent_close", call_id="s-close", all=True),
                    "orch-complete",
                ]
                server.delegate_script = ["coder-ok", "reviewer-ok"]
            async with Session(
                engine=engine,
                model=main_model,
                roles=ModelRoles(delegate_generate=delegate_model),
                host=py_host,
                agent=args.orchestrator_wasm,
                subagents=[args.coding_wasm, args.universal_wasm],
                permissions=[
                    Rule.allow("subagent_deploy_topology"),
                    Rule.allow("subagent_status"),
                    Rule.allow("subagent_close"),
                    Rule.allow("delegate"),
                    Rule.allow("job"),
                    Rule.allow("send_message"),
                ],
            ) as session:
                o_out = await session.run("Deploy coder_reviewer topology for README.md.")
                print(f"[4/5 multi-wasm] content={o_out.content!r}")

            # 5. Optional pure-Rust gRPC Host end-to-end against microcrab-host daemon.
            if args.host_bin is not None:
                remote_ws = tmp / "remote-ws"
                state_dir = tmp / "host-state"
                remote_ws.mkdir()
                (remote_ws / "hello.txt").write_text("before-grpc\n", encoding="utf-8")
                proc = subprocess.run(
                    [
                        str(args.host_bin),
                        "daemon",
                        "--detach",
                        "--state-dir",
                        str(state_dir),
                        "--root",
                        str(remote_ws),
                        "--origin",
                        "http://localhost",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                    check=True,
                )
                try:
                    record = json.loads(proc.stdout.strip().splitlines()[0])
                    addr = record["transport"]["addr"]
                    token = record["pairing_token"]
                    if server is not None:
                        server.main_script = [
                            _tool_call("read", call_id="g-read", path="hello.txt"),
                            _tool_call(
                                "write",
                                call_id="g-write",
                                path="hello.txt",
                                content="after-grpc\n",
                            ),
                            "grpc-complete",
                        ]
                    async with GrpcHost.connect(
                        f"http://{addr}",
                        token=token,
                        origin="http://localhost",
                    ) as grpc_host:
                        async with Session(
                            engine=engine,
                            model=main_model,
                            host=grpc_host,
                            agent=args.coding_wasm,
                            mode="build",
                            permissions=[Rule.allow("read"), Rule.allow("write")],
                        ) as session:
                            g_out = await session.run("Update hello.txt over gRPC.")
                    after = (remote_ws / "hello.txt").read_text(encoding="utf-8")
                    print(f"[5/5 grpc-host] content={g_out.content!r} hello.txt={after!r}")
                finally:
                    if (state_dir / "daemon.json").is_file():
                        subprocess.run(
                            [str(args.host_bin), "daemon", "stop", "--state-dir", str(state_dir)],
                            capture_output=True,
                            timeout=10,
                        )
            else:
                print("[5/5 grpc-host] skipped (pass --host-bin to run)")


async def _main(args: argparse.Namespace) -> None:
    if args.offline:
        async with ScriptedSseServer() as server:
            main_model = Model(endpoint=server.main_endpoint, model="local-main")
            delegate_model = Model(endpoint=server.delegate_endpoint, model="local-delegate")
            await run_showcase(args, main_model, delegate_model, server)
    else:
        api_key = os.environ[args.key_env]
        model = Model(endpoint=args.endpoint, model=args.model, api_key=api_key)
        await run_showcase(args, model, model, None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use embedded loopback SSE fixture")
    parser.add_argument("--endpoint", help="Full OpenAI-compatible chat/completions URL")
    parser.add_argument("--model", help="Model identifier")
    parser.add_argument("--key-env", help="Environment variable holding the API key")
    parser.add_argument("--universal-wasm", type=Path, required=True)
    parser.add_argument("--coding-wasm", type=Path, required=True)
    parser.add_argument("--orchestrator-wasm", type=Path, required=True)
    parser.add_argument("--host-bin", type=Path, default=None, help="Path to microcrab-host binary")
    args = parser.parse_args()
    if args.offline:
        if any((args.endpoint, args.model, args.key_env)):
            parser.error("--offline cannot be combined with live provider options")
    elif not all((args.endpoint, args.model, args.key_env)):
        parser.error("live provider mode requires --endpoint, --model, and --key-env")
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
