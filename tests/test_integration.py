"""Exercise the installed wheel with a local scripted provider and real WASM Agents."""
from __future__ import annotations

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
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    Decision,
    DecisionMessage,
    DecisionModel,
    ImagePart,
    Input,
    MicroCrabError,
    Model,
    ModelFinished,
    ModelRoles,
    PredicateAnswer,
    PredicateQuestion,
    Rule,
    Session,
    TextDelta,
    TextPart,
    ToolCallDelta,
    Travel,
    TurnFinished,
    tool,
)


def call(name, **arguments):
    return {
        "tool_calls": [
            {
                "index": 0,
                "id": f"call-{name}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
        ]
    }


def sse(delta, finish=None):
    event = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return b"data: " + json.dumps(event).encode() + b"\n\n"


def echo(handler):
    return tool(
        name="lookup",
        description="Look up a label",
        parameters={
            "type": "object",
            "properties": {"key": {"type": "string"}},
            "required": ["key"],
            "additionalProperties": False,
        },
    )(handler)


class LocalSessionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.script = []
        self.helper_script = []
        self.decision_script = []
        self.requests = []
        self.request_paths = []
        self.connections = set()
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = Path(self.tmp.name)
        self.server = await asyncio.start_server(self.respond, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        self.model = Model(
            endpoint=f"http://127.0.0.1:{self.port}/v1/chat/completions",
            model="fixture",
        )
        self.helper_model = Model(
            endpoint=f"http://127.0.0.1:{self.port}/helper/chat/completions",
            model="helper-fixture",
        )
        self.decision_model = DecisionModel(
            endpoint=f"http://127.0.0.1:{self.port}/v1/systemone",
            model="decision-fixture",
            protocol="systemone",
        )
        self.loop = asyncio.get_running_loop()

    async def asyncTearDown(self):
        self.server.close()
        await self.server.wait_closed()
        for task in self.connections:
            task.cancel()
        await asyncio.gather(*self.connections, return_exceptions=True)

    def _send_json(self, writer, payload):
        body = json.dumps(payload).encode()
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode()
            + body
        )

    async def respond(self, reader, writer):
        current = asyncio.current_task()
        self.connections.add(current)
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            lines = head.decode("latin1").splitlines()
            path = lines[0].split()[1]
            length = next(
                (int(x.split(":", 1)[1].strip()) for x in lines[1:] if x.lower().startswith("content-length:")),
                0,
            )
            body_raw = await reader.readexactly(length) if length else b"{}"
            payload = json.loads(body_raw)
            self.request_paths.append(path)
            self.requests.append(payload)

            if path.endswith("/systemone") or path.endswith("/decisions"):
                if self.decision_script:
                    reply = self.decision_script.pop(0)
                else:
                    answers = {}
                    for qid, q in payload.get("questions", {}).items():
                        qtype = q.get("type")
                        if qtype in ("predicate", "noul"):
                            answers[qid] = {"probability": 0.91, "confidence": 0.88}
                        elif qtype == "choice":
                            criteria = q.get("criteria")
                            if isinstance(criteria, dict) and criteria:
                                opts = list(criteria.keys())
                            else:
                                opts = [o["label"] for o in q.get("options", [])]
                            selected = opts[0]
                            answers[qid] = {
                                "type": "choice",
                                "selected": selected,
                                "probabilities": {label: (1.0 if label == selected else 0.0) for label in opts},
                                "confidence": 0.95,
                            }
                        else:
                            answers[qid] = {"score": 1.0, "probabilities": {}}
                    reply = {
                        "model": "decision-fixture",
                        "answers": answers,
                        "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
                    }
                self._send_json(writer, reply)
                await writer.drain()
                return

            queue = self.helper_script if path.startswith("/helper/") else self.script
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            if not queue:
                writer.write(b"data: {}\n\n")
                return
            value = queue.pop(0)
            if isinstance(value, asyncio.Event):
                writer.write(sse({"content": "partial"}))
                await writer.drain()
                await value.wait()
                value = "end"
            if isinstance(value, str):
                writer.write(sse({"content": value}) + sse({}, "stop"))
            else:
                writer.write(sse(value) + sse({}, "tool_calls"))
            writer.write(
                b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\ndata: [DONE]\n\n'
            )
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

        async with self.session(
            tools=[lookup],
            permissions=[Rule.deny(), Rule.ask("lookup")],
            on_permission=review,
            on_audit=audit,
        ) as session:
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

    async def test_roles_generate_decision_and_redaction(self):
        secret_model = Model(
            endpoint="https://secret.invalid/v1/chat/completions",
            model="m",
            api_key="sk-sentinel-key",
            headers={"X-Secret": "header-sentinel"},
        )
        secret_decision = DecisionModel(
            endpoint="https://decision.invalid/v1/systemone",
            model="d",
            protocol="systemone",
            api_key="dc-sentinel-key",
            headers={"X-Dec": "dec-sentinel"},
        )
        redacted_repr = repr(ModelRoles(functional_generate=secret_model, functional_decision=secret_decision))
        for token in ("secret.invalid", "sk-sentinel-key", "header-sentinel", "decision.invalid", "dc-sentinel-key", "dec-sentinel"):
            self.assertNotIn(token, redacted_repr)

        self.helper_script = ["isolated-helper-reply"]
        generated_decision_json = json.dumps(
            {
                "answers": {
                    "safe": {"type": "predicate", "probability": 0.75, "confidence": 0.8},
                }
            }
        )
        roles = ModelRoles(
            functional_generate=self.helper_model,
            functional_decision=self.decision_model,
        )
        async with self.session(roles=roles) as session:
            gen = await session.generate("summarize", system="be brief", max_output_tokens=64)
            self.assertEqual(gen.content, "isolated-helper-reply")
            self.assertEqual(gen.usage.input_tokens, 3)
            self.assertIn("/helper/chat/completions", self.request_paths[-1])

            native = await session.decision(
                {
                    "safe": PredicateQuestion("Is this safe?"),
                    "route": ChoiceQuestion(
                        "Pick a lane",
                        options=[ChoiceOption("fast"), ChoiceOption("deep")],
                    ),
                },
                input=[DecisionMessage("user", "Inspect config")],
            )
            self.assertEqual(native.backend, "native")
            self.assertIsInstance(native.answers["safe"], PredicateAnswer)
            self.assertAlmostEqual(native.answers["safe"].probability, 0.91)
            self.assertIsInstance(native.answers["route"], ChoiceAnswer)
            self.assertEqual(native.answers["route"].selected, "fast")
            self.assertTrue(self.request_paths[-1].endswith("/v1/systemone"))

            # Switch functional_decision to the helper Generate model (generated-decision codec).
            self.helper_script = [generated_decision_json]
            await session.replace_model_roles(
                ModelRoles(
                    functional_generate=self.helper_model,
                    functional_decision=self.helper_model,
                )
            )
            fallback = await session.decision(
                {"safe": PredicateQuestion("Still safe?")},
                input="Check again",
            )
            self.assertEqual(fallback.backend, "generated")
            self.assertIsInstance(fallback.answers["safe"], PredicateAnswer)
            self.assertAlmostEqual(fallback.answers["safe"].probability, 0.75)
            self.assertIn("/helper/chat/completions", self.request_paths[-1])

    async def test_input_parts_and_action_review(self):
        # 1x1 PNG bytes
        png = bytes.fromhex(
            "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
            "0000000a49444154789c63000100000500010d0a2db40000000049454e44ae426082"
        )
        self.script = [call("lookup", key="reviewed"), "after-review"]
        self.decision_script = [
            {
                "model": "decision-fixture",
                "answers": {
                    "action_review": {
                        "type": "choice",
                        "selected": "allow_once",
                        "probabilities": {"allow_once": 0.99},
                        "confidence": 0.99,
                    }
                },
                "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6},
            }
        ]
        seen = []
        human_calls = []

        async def human(request):
            human_calls.append(request.tool)
            return Decision.allow()

        @echo
        async def lookup(request):
            seen.append(request.arguments["key"])
            return "ok"

        async with self.session(
            roles=ModelRoles(functional_decision=self.decision_model),
            tools=[lookup],
            permissions=[Rule.deny(), Rule.ask("lookup")],
            on_permission=human,
            action_review=True,
        ) as session:
            result = await session.run(
                Input(parts=[TextPart("describe image"), ImagePart.from_bytes(png, "image/png")])
            )
            self.assertEqual(result.content, "after-review")
        self.assertEqual(seen, ["reviewed"])
        self.assertEqual(human_calls, ["lookup"])
        self.assertTrue(any(p.endswith("/v1/systemone") for p in self.request_paths))

    async def test_checkpoint_and_travel(self):
        self.script = ["first-marker", "second-marker", "third-marker"]
        async with self.session() as session:
            r1 = await session.run("turn one")
            self.assertEqual(r1.content, "first-marker")
            await session.checkpoint()
            r2 = await session.run("turn two")
            self.assertEqual(r2.content, "second-marker")
            await session.checkpoint()

            await session.travel(Travel.undo())
            r3 = await session.run("turn three")
            self.assertEqual(r3.content, "third-marker")
            sent = json.dumps(self.requests[-1]["messages"])
            self.assertIn("first-marker", sent)
            self.assertNotIn("second-marker", sent)

    async def test_universal_bytes_digest_and_empty_slash(self):
        env_path = os.environ.get("MICROCRAB_UNIVERSAL_WASM")
        if env_path:
            data = Path(env_path).read_bytes()
        else:
            from microcrab import agents

            data = agents.universal_bytes()
        expected_digest = hashlib.sha256(data).hexdigest()

        with self.assertRaisesRegex(MicroCrabError, "SHA-256 mismatch"):
            async with self.session(agent=data, agent_sha256="0" * 64):
                pass

        async with self.session(agent=data, agent_sha256=expected_digest) as session:
            self.assertEqual(session.agent_digest, expected_digest)
            self.assertEqual(await session.list_slash_commands(), [])

    async def test_real_coding_agent_slash_and_python(self):
        coding = os.environ.get("MICROCRAB_CODING_WASM")
        if not coding:
            self.skipTest("set MICROCRAB_CODING_WASM")
        path = Path(coding)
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
        async with self.session(
            agent=path,
            mode="plan",
            tools=[lookup],
            on_permission=review,
            permissions=[Rule.deny(), Rule.ask("read"), Rule.allow("lookup")],
        ) as session:
            self.assertEqual(session.agent_digest, hashlib.sha256(data).hexdigest())
            catalog = await session.list_slash_commands()
            self.assertIn("goal", [spec.name for spec in catalog])

            requests_before = len(self.requests)
            status = await session.slash("goal", "")
            self.assertEqual(len(self.requests), requests_before)
            self.assertEqual(status.stop_reason, "direct_slash")
            self.assertIsNotNone(status.slash)
            self.assertEqual(status.slash.command, "goal")
            self.assertEqual(status.slash.llm_calls, 0)
            self.assertIn("No active Coding goal.", status.content)
            self.assertNotIn("output=", repr(status.slash))

            result = await session.run("read the README and invoke lookup")
            self.assertEqual(result.content, "done")
            self.assertEqual(seen, ["coding"])
            self.assertIn("workspace-marker", str(self.results()))
            self.assertIn("interpreter-marker", str(self.results()))
            await session.select_mode("build")
        self.assertEqual(cwd, Path.cwd())


if __name__ == "__main__":
    unittest.main()
