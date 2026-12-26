"""Acceptance tests for 0.3.0 carrier features: Engine/probe, Hostless/PythonHost/MemoryVfs,
pluggable multi-WASM subagents (orchestrator), SqliteStorage/MemoryStorage restore, and GrpcHost.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from microcrab import (
    AgentSpec,
    Engine,
    FsDirEntry,
    FsStat,
    GrpcHost,
    HostToolError,
    Hostless,
    MemoryStorage,
    MemoryVfs,
    MicroCrabError,
    Model,
    ModelRoles,
    NativeHost,
    ProcessResult,
    PythonFs,
    PythonHost,
    PythonProcess,
    Rule,
    Session,
    SqliteStorage,
    Travel,
)


def call(name: str, call_id: str | None = None, **arguments: object) -> dict[str, object]:
    return {
        "tool_calls": [
            {
                "index": 0,
                "id": call_id or f"call-{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ]
    }


def sse(delta: dict[str, object], finish: str | None = None) -> bytes:
    event = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return b"data: " + json.dumps(event).encode() + b"\n\n"


class EchoProcess(PythonProcess):
    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    async def exec_process(self, command, *, cwd, env, cancel):
        self.commands.append(list(command))
        return ProcessResult(code=0, stdout=f"ran:{' '.join(command)}@{cwd}".encode(), stderr=b"")


class SecretLeakingFs(PythonFs):
    async def stat(self, path: str) -> FsStat:
        raise RuntimeError("top-secret-dsn-12345")

    async def list_dir(self, path: str):
        raise RuntimeError("top-secret-dsn-12345")

    async def read_bytes(self, path: str) -> bytes:
        raise RuntimeError("top-secret-dsn-12345")

    async def write_bytes(self, path: str, data: bytes, *, create=True, truncate=True, exclusive=False) -> None:
        raise RuntimeError("top-secret-dsn-12345")

    async def mkdir(self, path: str, *, parents=False) -> None:
        raise RuntimeError("top-secret-dsn-12345")

    async def rename(self, src: str, dst: str) -> None:
        raise RuntimeError("top-secret-dsn-12345")

    async def remove(self, path: str, *, recursive=False) -> None:
        raise RuntimeError("top-secret-dsn-12345")


class CarrierTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.script: list[object] = []
        self.helper_script: list[object] = []
        self.requests: list[dict[str, object]] = []
        self.connections: set[asyncio.Task[object]] = set()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_dir = Path(self.tmp.name)
        self.server = await asyncio.start_server(self.respond, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        self.model = Model(
            endpoint=f"http://127.0.0.1:{self.port}/v1/chat/completions",
            model="carrier-fixture",
        )
        self.helper_model = Model(
            endpoint=f"http://127.0.0.1:{self.port}/helper/chat/completions",
            model="carrier-helper",
        )

    async def asyncTearDown(self) -> None:
        self.server.close()
        await self.server.wait_closed()
        for task in self.connections:
            task.cancel()
        await asyncio.gather(*self.connections, return_exceptions=True)

    async def respond(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        current = asyncio.current_task()
        if current is not None:
            self.connections.add(current)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin1").splitlines()
            path = lines[0].split()[1]
            length = next(
                (
                    int(x.split(":", 1)[1].strip())
                    for x in lines[1:]
                    if x.lower().startswith("content-length:")
                ),
                0,
            )
            body_raw = await reader.readexactly(length) if length else b"{}"
            payload = json.loads(body_raw)
            self.requests.append(payload)

            queue = self.helper_script if path.startswith("/helper/") else self.script
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            )
            if not queue:
                writer.write(sse({"content": "ok"}) + sse({}, "stop"))
            else:
                value = queue.pop(0)
                if isinstance(value, str):
                    writer.write(sse({"content": value}) + sse({}, "stop"))
                else:
                    writer.write(sse(value) + sse({}, "tool_calls"))
            writer.write(
                b'data: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}}\n\ndata: [DONE]\n\n'
            )
            await writer.drain()
        finally:
            writer.close()
            if current is not None:
                self.connections.discard(current)

    async def test_engine_probe_hostless_python_host_and_redaction(self) -> None:
        universal = os.environ.get("MICROCRAB_UNIVERSAL_WASM")
        coding = os.environ.get("MICROCRAB_CODING_WASM")
        if not universal or not coding:
            self.skipTest("set MICROCRAB_UNIVERSAL_WASM and MICROCRAB_CODING_WASM")

        universal_bytes = Path(universal).read_bytes()
        coding_bytes = Path(coding).read_bytes()

        vfs = MemoryVfs({"app.py": "def add(a, b):\n    return a - b\n"})
        proc = EchoProcess()
        py_host = PythonHost(fs=vfs, process=proc, os="memory-py")

        async with Engine() as engine:
            u_probe = await engine.probe_agent(universal_bytes, host=Hostless())
            self.assertTrue(u_probe.healthy, u_probe.diagnostic)
            self.assertGreaterEqual(len(u_probe.agents), 1)

            c_probe = await engine.probe_agent(coding_bytes, host=py_host)
            self.assertTrue(c_probe.healthy, c_probe.diagnostic)
            self.assertIn("read", c_probe.agents[0].tools)

            # Verify universal agent runs in Hostless() with zero disk access.
            self.script = ["hostless-ok"]
            async with Session(
                engine=engine,
                model=self.model,
                host=Hostless(),
                agent=universal_bytes,
            ) as session:
                outcome = await session.run("ping")
                self.assertEqual(outcome.content, "hostless-ok")

            # Verify universal/coding agent reads and edits purely inside MemoryVfs.
            self.script = [
                call("read", call_id="c-read", path="app.py"),
                call(
                    "write",
                    call_id="c-write",
                    path="app.py",
                    content="def add(a, b):\n    return a + b\n",
                ),
                "fixed",
            ]
            async with Session(
                engine=engine,
                model=self.model,
                host=py_host,
                agent=AgentSpec(coding_bytes),
                mode="build",
                permissions=[Rule.allow("read"), Rule.allow("write")],
            ) as session:
                outcome = await session.run("Fix app.py")
                self.assertEqual(outcome.content, "fixed")
                self.assertEqual(vfs.read_text("app.py"), "def add(a, b):\n    return a + b\n")
                await session.checkpoint()

            # Verify unhandled Python exception strings never leak through PythonHost.
            self.script = [
                call("read", call_id="c-leak", path="app.py"),
                "handled",
            ]
            async with Session(
                engine=engine,
                model=self.model,
                host=PythonHost(fs=SecretLeakingFs()),
                agent=coding_bytes,
                mode="build",
                permissions=[Rule.allow("read")],
            ) as session:
                outcome = await session.run("try read")
                self.assertEqual(outcome.content, "handled")
                all_req_text = json.dumps(self.requests[-1])
                self.assertNotIn("top-secret-dsn-12345", all_req_text)

    async def test_multi_wasm_orchestrator_subagents(self) -> None:
        orch = os.environ.get("MICROCRAB_ORCHESTRATOR_WASM")
        coding = os.environ.get("MICROCRAB_CODING_WASM")
        universal = os.environ.get("MICROCRAB_UNIVERSAL_WASM")
        if not orch or not coding or not universal:
            self.skipTest(
                "set MICROCRAB_ORCHESTRATOR_WASM, MICROCRAB_CODING_WASM, MICROCRAB_UNIVERSAL_WASM"
            )

        vfs = MemoryVfs({"README.md": "hello\n"})
        host = PythonHost(fs=vfs)

        self.script = [
            call(
                "subagent_deploy_topology",
                call_id="c-deploy",
                preset="coder_reviewer",
                nodes=[
                    {
                        "role": "coder",
                        "target": "coding",
                        "input": "Check README",
                        "interaction": "persistent",
                    },
                    {
                        "role": "reviewer",
                        "target": "universal",
                        "input": "Review coder",
                        "interaction": "persistent",
                    },
                ],
            ),
            call("subagent_status", call_id="c-status"),
            call("subagent_close", call_id="c-close", all=True),
            "orch-done",
        ]
        self.helper_script = ["coder-done", "reviewer-done"]

        async with Engine() as engine:
            async with Session(
                engine=engine,
                model=self.model,
                roles=ModelRoles(delegate_generate=self.helper_model),
                host=host,
                agent=Path(orch),
                subagents=[Path(coding), Path(universal)],
                permissions=[
                    Rule.allow("subagent_deploy_topology"),
                    Rule.allow("subagent_status"),
                    Rule.allow("subagent_close"),
                    Rule.allow("delegate"),
                    Rule.allow("job"),
                    Rule.allow("send_message"),
                ],
            ) as session:
                outcome = await session.run("Deploy coder/reviewer pair")
                self.assertEqual(outcome.content, "orch-done")

        # Confirm deploy_topology tool response included deployed status & two roles.
        deploy_payload = None
        for req in self.requests:
            for msg in req.get("messages", []):
                if msg.get("role") == "tool" and msg.get("tool_call_id") == "c-deploy":
                    deploy_payload = msg.get("content", "")
        self.assertIsNotNone(deploy_payload)
        assert isinstance(deploy_payload, str)
        self.assertIn("deployed", deploy_payload)
        self.assertIn("coder", deploy_payload)
        self.assertIn("reviewer", deploy_payload)

    async def test_sqlite_storage_restore_and_tenant_isolation(self) -> None:
        universal = os.environ.get("MICROCRAB_UNIVERSAL_WASM")
        if not universal:
            self.skipTest("set MICROCRAB_UNIVERSAL_WASM")

        db_path = self.tmp_dir / "sessions.sqlite3"
        vfs = MemoryVfs({"note.txt": "alpha\n"})
        host = PythonHost(fs=vfs)

        # Turn 1 + checkpoint -> close everything cleanly.
        self.script = ["remembered-cobalt-42"]
        async with SqliteStorage(db_path) as store:
            self.assertTrue(await store.is_durable())
            async with Session(
                session_id="persist-001",
                owner="tenant-a",
                storage=store,
                host=host,
                model=self.model,
                agent=Path(universal),
            ) as session:
                out1 = await session.run("Remember the codeword cobalt-42.")
                self.assertEqual(out1.content, "remembered-cobalt-42")
                await session.checkpoint()

        # Reopen fresh storage & session with restore=True -> assert Turn 1 history restored.
        self.script = ["confirmed-restore"]
        async with SqliteStorage(db_path) as store:
            async with Session(
                session_id="persist-001",
                owner="tenant-a",
                storage=store,
                restore=True,
                host=host,
                model=self.model,
                agent=Path(universal),
            ) as session:
                out2 = await session.run("What was the codeword?")
                self.assertEqual(out2.content, "confirmed-restore")

            last_req_json = json.dumps(self.requests[-1])
            self.assertIn("cobalt-42", last_req_json)
            self.assertIn("remembered-cobalt-42", last_req_json)

            # Tenant isolation: tenant-b cannot open or restore tenant-a's session.
            with self.assertRaises(MicroCrabError):
                async with Session(
                    session_id="persist-001",
                    owner="tenant-b",
                    storage=store,
                    restore=True,
                    host=host,
                    model=self.model,
                    agent=Path(universal),
                ):
                    pass

            # Missing session with restore=True fails closed.
            with self.assertRaises(MicroCrabError):
                async with Session(
                    session_id="does-not-exist",
                    owner="tenant-a",
                    storage=store,
                    restore=True,
                    host=host,
                    model=self.model,
                    agent=Path(universal),
                ):
                    pass

        # Verify in-process zero-GIL MemoryStorage also supports restore across sessions.
        mem = MemoryStorage()
        self.script = ["mem-turn-1"]
        async with Session(
            session_id="mem-001",
            owner="local",
            storage=mem,
            host=Hostless(),
            model=self.model,
        ) as session:
            await session.run("hello memory")
            await session.checkpoint()

        self.script = ["mem-turn-2"]
        async with Session(
            session_id="mem-001",
            owner="local",
            storage=mem,
            restore=True,
            host=Hostless(),
            model=self.model,
        ) as session:
            out = await session.run("follow up")
            self.assertEqual(out.content, "mem-turn-2")
        self.assertIn("hello memory", json.dumps(self.requests[-1]))

    async def test_grpc_host_end_to_end(self) -> None:
        host_bin = os.environ.get("MICROCRAB_HOST_BIN")
        coding = os.environ.get("MICROCRAB_CODING_WASM")
        if not host_bin or not coding:
            self.skipTest("set MICROCRAB_HOST_BIN and MICROCRAB_CODING_WASM")
        host_exe = Path(host_bin)
        if not host_exe.is_file():
            self.skipTest(f"microcrab-host binary not found: {host_exe}")

        remote_ws = self.tmp_dir / "remote-ws"
        state_dir = self.tmp_dir / "host-state"
        remote_ws.mkdir()
        (remote_ws / "hello.txt").write_text("before-grpc\n", encoding="utf-8")

        def stop_daemon() -> None:
            if (state_dir / "daemon.json").is_file():
                subprocess.run(
                    [str(host_exe), "daemon", "stop", "--state-dir", str(state_dir)],
                    capture_output=True,
                    timeout=10,
                )

        self.addCleanup(stop_daemon)
        proc = subprocess.run(
            [
                str(host_exe),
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
        record = json.loads(proc.stdout.strip().splitlines()[0])
        addr = record["transport"]["addr"]
        token = record["pairing_token"]

        self.script = [
            call("read", call_id="g-read", path="hello.txt"),
            call(
                "write",
                call_id="g-write",
                path="hello.txt",
                content="after-grpc\n",
            ),
            "grpc-done",
        ]
        async with GrpcHost.connect(
            f"http://{addr}",
            token=token,
            origin="http://localhost",
        ) as grpc_host:
            self.assertTrue(grpc_host.is_connected)
            async with Session(
                model=self.model,
                host=grpc_host,
                agent=Path(coding),
                mode="build",
                permissions=[Rule.allow("read"), Rule.allow("write")],
            ) as session:
                outcome = await session.run("Update hello.txt over gRPC")
                self.assertEqual(outcome.content, "grpc-done")

        self.assertFalse(grpc_host.is_connected)
        self.assertEqual((remote_ws / "hello.txt").read_text(encoding="utf-8"), "after-grpc\n")
