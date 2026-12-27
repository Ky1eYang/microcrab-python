"""Tests for 0.3.1 ergonomics, bundled universal.wasm, and Model factories."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import unittest
from unittest.mock import patch

import microcrab
from microcrab import (
    AgentSpec,
    Engine,
    Hostless,
    Model,
    Rule,
    agents,
    tool,
)


def sse(delta: dict[str, object], finish: str | None = None) -> bytes:
    event = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return b"data: " + json.dumps(event).encode() + b"\n\n"


class ErgonomicsTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.script: list[object] = []
        self.requests: list[dict[str, object]] = []
        self.server = await asyncio.start_server(self.respond, "127.0.0.1", 0)
        self.port = self.server.sockets[0].getsockname()[1]
        self.model = Model.openai(
            "ergo-fixture",
            base_url=f"http://127.0.0.1:{self.port}/v1",
        )

    async def asyncTearDown(self) -> None:
        self.server.close()
        await self.server.wait_closed()

    async def respond(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            raw_head = await reader.readuntil(b"\r\n\r\n")
            headers: dict[str, str] = {}
            for line in raw_head.decode().split("\r\n")[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            length = int(headers.get("content-length", "0"))
            body = await reader.readexactly(length) if length else b""
            self.requests.append(json.loads(body.decode()) if body else {})
            chunks = self.script.pop(0) if self.script else [sse({"content": "ok"}, "stop")]
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
            )
            for chunk in chunks:
                writer.write(chunk)
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    def test_version_and_model_factories(self) -> None:
        self.assertTrue(microcrab.__version__)
        m_oai = Model.openai("gpt-4o", base_url="https://example.test/v1")
        self.assertEqual(m_oai.endpoint, "https://example.test/v1/chat/completions")
        self.assertEqual(m_oai.protocol, "openai-compatible")

        m_ant = Model.anthropic("claude-sonnet", api_key="sk-ant-secret-123")
        self.assertEqual(m_ant.protocol, "anthropic")
        self.assertNotIn("sk-ant-secret-123", repr(m_ant))

        m_goo = Model.google("gemini-2.5-flash")
        self.assertIn("gemini-2.5-flash:streamGenerateContent", m_goo.endpoint)
        self.assertEqual(m_goo.protocol, "google")

        with patch.dict(
            os.environ,
            {
                "MICROCRAB_MODEL": "env-model",
                "MICROCRAB_ENDPOINT": "https://env.test/v1",
                "MICROCRAB_API_KEY": "secret-key",
            },
            clear=False,
        ):
            m_env = Model.from_env()
            self.assertEqual(m_env.model, "env-model")
            self.assertEqual(m_env.endpoint, "https://env.test/v1/chat/completions")
            self.assertEqual(m_env.api_key, "secret-key")

    async def test_bundled_universal_agent_probe_and_json_tool(self) -> None:
        raw = agents.universal_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), agents.UNIVERSAL_WASM_SHA256)
        spec = AgentSpec.universal()
        self.assertEqual(spec.sha256, agents.UNIVERSAL_WASM_SHA256)

        @tool(
            name="inspect_status",
            description="Return structured status JSON.",
            parameters={
                "type": "object",
                "properties": {"target": {"type": "string"}},
                "required": ["target"],
                "additionalProperties": False,
            },
        )
        async def inspect_status(call):
            return {"target": call.arguments["target"], "ok": True, "items": [1, 2]}

        self.script = [
            [
                sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "inspect_status",
                                    "arguments": json.dumps({"target": "bridge"}),
                                },
                            }
                        ]
                    },
                    "tool_calls",
                )
            ],
            [sse({"content": "status checked"}, "stop")],
        ]

        async with Engine() as engine:
            report = await engine.probe_agent(spec, host=Hostless())
            self.assertTrue(report.healthy, report.diagnostic)
            self.assertEqual(report.digest, agents.UNIVERSAL_WASM_SHA256)
            self.assertTrue(any(a.name == "universal" for a in report.agents))

            async with engine.session(
                model=self.model,
                host=Hostless(),
                agent=spec,
                tools=[inspect_status],
                permissions=[Rule.allow("inspect_status")],
            ) as session:
                outcome = await session.run("Check bridge status")
                self.assertEqual(outcome.content, "status checked")

        # Verify the dict return was serialized as JSON into the tool message.
        second_req = self.requests[1]
        tool_msgs = [m for m in second_req["messages"] if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        payload = json.loads(tool_msgs[0]["content"])
        self.assertEqual(payload, {"target": "bridge", "ok": True, "items": [1, 2]})


if __name__ == "__main__":
    unittest.main()
