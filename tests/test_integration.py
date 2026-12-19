"""Exercise the installed wheel with a local scripted OpenAI-compatible provider."""
import asyncio
import contextvars
from dataclasses import fields
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from microcrab import (
    Decision, Input, MicroCrabError, Model, ModelFinished, Rule, Session, TextDelta,
    ToolCallDelta, ToolFailure, TurnFinished, tool,
)


def call(name, **arguments):
    return {"tool_calls": [{
        "index": 0, "id": f"call-{name}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]}


def sse(delta, finish=None):
    event = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return b"data: " + json.dumps(event).encode() + b"\n\n"


def echo(handler):
    return tool(name="lookup", description="Look up a label", parameters={
        "type": "object", "properties": {"key": {"type": "string"}},
        "required": ["key"], "additionalProperties": False,
    })(handler)


class LocalSessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.script = []
        self.requests = []
        self.connections = set()
        self.arrived = asyncio.Event()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = Path(self.tmp.name)
        self.server = await asyncio.start_server(self.respond, "127.0.0.1", 0)
        port = self.server.sockets[0].getsockname()[1]
        self.model = Model(endpoint=f"http://127.0.0.1:{port}/v1/chat/completions", model="fixture")
        self.loop = asyncio.get_running_loop()

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()
        for task in self.connections:
            task.cancel()
        await asyncio.gather(*self.connections, return_exceptions=True)

    async def respond(self, reader, writer):
        current = asyncio.current_task()
        self.connections.add(current)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next(int(x.split(b":")[1]) for x in head.lower().splitlines()
                          if x.startswith(b"content-length:"))
            self.requests.append(json.loads(await reader.readexactly(length)))
            self.arrived.set()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            if not self.script:
                writer.write(b"data: {}\n\n")
                return
            value = self.script.pop(0)
            if isinstance(value, asyncio.Event):
                writer.write(sse({"content": "partial"}))
                await writer.drain()
                await value.wait()
                value = "end"
            if isinstance(value, str):
                writer.write(sse({"content": value}) + sse({}, "stop"))
            else:
                writer.write(sse(value) + sse({}, "tool_calls"))
            writer.write(b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\ndata: [DONE]\n\n')
            await writer.drain()
        finally:
            writer.close()
            self.connections.discard(current)

    def session(self, **kwargs):
        return Session(model=self.model, workspace=self.workspace, **kwargs)

    def results(self):
        return [msg["content"] for msg in self.requests[-1]["messages"] if msg["role"] == "tool"]

    async def test_stream_and_followup(self):
        self.script = ["你好", "second"]
        async with self.session() as session:
            self.assertTrue(session.id)
            self.assertIsNone(session.agent_digest)
            async with session.stream(Input("hello", variables={"topic": "test"})) as turn:
                events = [event async for event in turn]
            self.assertEqual([type(x) for x in events], [TextDelta, ModelFinished, TurnFinished])
            self.assertEqual(events[0].text, "你好")
            self.assertEqual(events[-1].outcome.content, "你好")
            self.assertEqual(events[-1].outcome.usage.input_tokens, 3)
            result = await session.run("continue")
            self.assertEqual(result.content, "second")
            self.assertEqual(result.stop_reason, "model_completed")
            self.assertIn("你好", json.dumps(self.requests[-1], ensure_ascii=False))
        self.assertFalse(list(self.workspace.iterdir()))
        await session.close()
        with self.assertRaisesRegex(MicroCrabError, "not open"):
            await session.run("closed")

    async def test_tool_review_and_audit(self):
        self.script = [call("lookup", key="private-value"), "done"]
        calls, decisions, records = [], [], []
        tag = contextvars.ContextVar("tag")
        tag.set("application")

        @echo
        async def lookup(request):
            calls.append((request, asyncio.get_running_loop(), tag.get()))
            with self.assertRaisesRegex(MicroCrabError, "callback"):
                await session.run("reentrant")
            return "python-result"

        async def review(request):
            decisions.append(request)
            return Decision.allow()

        async def audit(record):
            records.append(record)

        async with self.session(tools=[lookup], permissions=[Rule.deny(), Rule.ask("lookup")],
                                on_permission=review, on_audit=audit) as session:
            async with session.stream("invoke lookup") as turn:
                events = [event async for event in turn]
            await session.flush_audit()
            self.assertEqual(session.audit_dropped_count, 0)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1:], (self.loop, "application"))
        self.assertEqual(len(decisions), 1)
        self.assertEqual(calls[0][0].call_id, decisions[0].call_id)
        self.assertEqual(calls[0][0].arguments, {"key": "private-value"})
        self.assertEqual(self.results(), ["python-result"])
        self.assertTrue(any(isinstance(x, ToolCallDelta) for x in events))
        self.assertEqual(sum(isinstance(x, ModelFinished) for x in events), 2)
        self.assertEqual(sum(isinstance(x, TurnFinished) for x in events), 1)
        self.assertEqual(events[-1].outcome.rounds, 2)
        self.assertEqual(records[-1].event, "session_terminated")
        self.assertIn("tool_result", [x.event for x in records])
        self.assertEqual([r.sequence for r in records], sorted({r.sequence for r in records}))
        self.assertNotIn("private-value", repr(records))
        self.assertFalse({"payload", "sent_request", "response"} & {f.name for f in fields(records[0])})

    async def test_real_coding_agent_and_python(self):
        path = Path(os.environ["MICROCRAB_CODING_WASM"])
        data = path.read_bytes()
        (self.workspace / "README.md").write_text("workspace-marker", encoding="utf8")
        self.script = [call("read", path="README.md"), call("lookup", key="local"), "done"]
        seen = []

        @echo
        async def lookup(request):
            seen.append(request.agent)
            return "interpreter-marker"

        async def review(request):
            return Decision.allow() if request.arguments == {"path": "README.md"} else Decision.deny("scope")

        cwd = Path.cwd()
        async with self.session(agent=path, mode="plan", tools=[lookup], on_permission=review,
                                permissions=[Rule.deny(), Rule.ask("read"), Rule.allow("lookup")]) as session:
            self.assertEqual(session.agent_digest, hashlib.sha256(data).hexdigest())
            result = await session.run("read the README and invoke lookup")
            self.assertEqual(result.content, "done")
            self.assertEqual(seen, ["coding"])
            self.assertIn("workspace-marker", str(self.results()))
            self.assertIn("interpreter-marker", str(self.results()))
            await session.select_mode("build")
        self.assertEqual(cwd, Path.cwd())
