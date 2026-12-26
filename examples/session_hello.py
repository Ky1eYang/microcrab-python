"""Minimal in-process asyncio embedding using Engine, NativeHost, and a WASM Agent.

Usage (offline loopback SSE fixture):
    python examples/session_hello.py --offline --wasm ../.microcrab/agents/universal.wasm

Usage (live OpenAI-compatible provider):
    python examples/session_hello.py --endpoint URL --model MODEL --key-env ENV_VAR --wasm PATH
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from microcrab import Engine, Model, Rule, Session, TextDelta, TurnFinished


class LocalFixtureServer:
    """Loopback SSE provider for verifying the real Session/Host/WASM loop offline."""

    def __init__(self) -> None:
        self._server: asyncio.AbstractServer | None = None
        self.port: int = 0

    async def __aenter__(self) -> LocalFixtureServer:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *args: object) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1/chat/completions"

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next(
                (
                    int(line.split(b":", 1)[1].strip())
                    for line in head.lower().splitlines()
                    if line.startswith(b"content-length:")
                ),
                0,
            )
            if length:
                await reader.readexactly(length)
            chunk = json.dumps(
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "Hello from Python, Rust, and WASM!"},
                            "finish_reason": None,
                        }
                    ]
                }
            )
            stop = json.dumps(
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            )
            usage = json.dumps(
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 8, "total_tokens": 12},
                }
            )
            body = (
                f"data: {chunk}\n\ndata: {stop}\n\ndata: {usage}\n\ndata: [DONE]\n\n"
            ).encode()
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/event-stream\r\n"
                b"Connection: close\r\n\r\n" + body
            )
            await writer.drain()
        finally:
            writer.close()


async def run_example(model: Model, wasm_path: Path, root: Path, prompt: str) -> str:
    async with Engine() as engine:
        async with Session(
            engine=engine,
            model=model,
            agent=wasm_path,
            workspace=root,
            permissions=[Rule.deny(), Rule.allow("todo")],
        ) as session:
            chunks: list[str] = []
            async with session.stream(prompt) as turn:
                async for event in turn:
                    if isinstance(event, TextDelta):
                        chunks.append(event.text)
                    elif isinstance(event, TurnFinished):
                        return event.outcome.content
            return "".join(chunks)


async def _main(args: argparse.Namespace) -> None:
    if args.offline:
        async with LocalFixtureServer() as server:
            model = Model(endpoint=server.endpoint, model="local-fixture")
            print(await run_example(model, args.wasm, args.root, args.prompt), flush=True)
    else:
        api_key = os.environ[args.key_env]
        model = Model(endpoint=args.endpoint, model=args.model, api_key=api_key)
        print(await run_example(model, args.wasm, args.root, args.prompt), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use local SSE fixture server")
    parser.add_argument("--endpoint", help="Full OpenAI-compatible chat/completions URL")
    parser.add_argument("--model", help="Model identifier")
    parser.add_argument("--key-env", help="Environment variable holding the API key")
    parser.add_argument("--wasm", type=Path, required=True, help="Path to a WASM Agent component")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Local Host workspace root")
    parser.add_argument("--prompt", default="hello")
    args = parser.parse_args()
    if args.offline:
        if any((args.endpoint, args.model, args.key_env)):
            parser.error("--offline cannot be combined with live provider options")
    elif not all((args.endpoint, args.model, args.key_env)):
        parser.error("live provider mode requires --endpoint, --model, and --key-env")
    asyncio.run(_main(args))


if __name__ == "__main__":
    main()
