"""A complete asyncio embedding with the real Rust Host and WASM component.

From the repository root: uv run --frozen --offline --no-sync python examples/session_hello.py
    --offline --wasm .microcrab/agents/universal.wasm
Use --endpoint, --model and --key-env instead of --offline for a real provider.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from microcrab import (
    Auditor, HookContext, Injection, Moment, Plugin, VariablesChange, LocalHostConfig, OpenAICompatibleConfig, Session,
    TodoTool, TurnOutcome, WasmAgentConfig, Permission, PermissionMatcher,
)


class ScriptedProvider:
    """Offline HTTP fixture; all session/tool execution stays in the real runtime."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.request_bytes: list[bytes] = []
        self.response_bytes: list[bytes] = []
        self.errors: list[str] = []
        self.shell_status: dict[str, Any] | None = None
        self.shell_stdout = ""
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                try:
                    raw_request = self.rfile.read(int(self.headers["Content-Length"]))
                    request = json.loads(raw_request)
                    owner.request_bytes.append(raw_request)
                    owner.requests.append(request)
                    def tool_calls(calls):
                        return {"role": "assistant", "content": None, "tool_calls": [
                            {"id": f"hello-{len(owner.requests)}-{index}", "type": "function", "function": {
                                "name": name, "arguments": json.dumps(arguments)}}
                            for index, (name, arguments) in enumerate(calls)]}

                    if not request.get("tools"):
                        # Functional naming has its own tool-free Context. A retry
                        # of the foreground request must never receive this title.
                        message = {"role": "assistant", "content": "Python Rust WASM greeting"}
                        reason = "stop"
                    else:
                        calls_by_id = {
                            call["id"]: (call["function"]["name"], json.loads(call["function"]["arguments"]))
                            for item in request["messages"] if item["role"] == "assistant"
                            for call in item.get("tool_calls", [])
                        }
                        results = [(*calls_by_id[item["tool_call_id"]], json.loads(item["content"]))
                                   for item in request["messages"] if item["role"] == "tool"]
                        shell = "pwsh" if os.name == "nt" else "bash"
                        if not results:
                            command = (
                                "Write-Output 'hello'; Start-Sleep -Seconds 7; Write-Output 'hello complete after 7s'; exit 0"
                                if os.name == "nt" else
                                "printf 'hello\\n'; sleep 7; printf 'hello complete after 7s\\n'; exit 0"
                            )
                            message = tool_calls([
                                ("todo", {"action": "add", "text": "Say hello"}),
                                (shell, {"command": command, "yield_ms": 0}),
                            ])
                            reason = "tool_calls"
                        else:
                            todo = next((result for name, _, result in results if name == "todo"), {})
                            if todo.get("todos", [{}])[0].get("text") != "Say hello":
                                raise ValueError("Todo execution did not produce the expected result")
                            launched = next((result for name, _, result in results if name == shell), {})
                            receipt_id = launched.get("execution_id")
                            if receipt_id is None:
                                # A tool may finish during its own observation window.
                                if launched.get("exit_code") != 0 or "hello complete after 7s" not in launched.get("stdout", ""):
                                    raise ValueError("Real WASM shell final result did not prove completion")
                                owner.shell_stdout = launched["stdout"]
                                owner.shell_status = {"status": "succeeded", "exit_code": launched["exit_code"]}
                                message = {"role": "assistant", "content": "Hello from Python, Rust, and WASM!"}
                                reason = "stop"
                            else:
                                address = launched.get("id")
                                if type(receipt_id) is not int or receipt_id <= 0 or address != f"{launched.get('session_id')}/{receipt_id}":
                                    raise ValueError("WASM shell did not return an exact execution handle")
                                observed = results[-2:]
                                if len(observed) == 2 and observed[0][:2] == ("job", {"id": address, "action": "status"}) and observed[1][:2] == ("job", {"id": address, "action": "read"}):
                                    status, output = observed[0][2], observed[1][2]
                                    if status.get("execution_id") != receipt_id or output.get("execution_id") != receipt_id or status.get("session_id") != launched["session_id"]:
                                        raise ValueError("Retained observation changed the execution identity")
                                    owner.shell_status = status
                                    owner.shell_stdout = "".join(chunk["content"] for chunk in output.get("chunks", []) if chunk.get("channel") == "stdout")
                                    if status["status"] in ("running", "waiting", "cancelling"):
                                        # Wait observes this generic producer's terminal state;
                                        # no process identity or special sleep sentinel is used.
                                        message = tool_calls([("job", {"id": address, "action": "wait"})])
                                        reason = "tool_calls"
                                    else:
                                        if status["status"] != "succeeded" or status.get("failure") is not None or not output.get("closed") or "hello complete after 7s" not in owner.shell_stdout:
                                            raise ValueError("Real WASM shell producer did not complete successfully")
                                        message = {"role": "assistant", "content": "Hello from Python, Rust, and WASM!"}
                                        reason = "stop"
                                else:
                                    message = tool_calls([
                                        ("job", {"id": address, "action": "status"}),
                                        ("job", {"id": address, "action": "read"}),
                                    ])
                                    reason = "tool_calls"
                    body = json.dumps({"choices": [{"message": message, "finish_reason": reason}],
                                       "usage": {"prompt_tokens": 3, "completion_tokens": 2}}).encode()
                    owner.response_bytes.append(body)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except Exception as error:
                    owner.errors.append(type(error).__name__)
                    self.send_error(500)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def config(self) -> OpenAICompatibleConfig:
        return OpenAICompatibleConfig(
            endpoint=f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions",
            model="local-scripted-smoke",
            retry_max_attempts=1,
        )

    async def __aenter__(self) -> ScriptedProvider:
        self.thread.start()
        return self

    async def __aexit__(self, *args: Any) -> None:
        def stop() -> None:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join()
        await asyncio.to_thread(stop)


async def run_session(config: OpenAICompatibleConfig, host: LocalHostConfig,
                      agent: WasmAgentConfig, prompt: str = "hello", *,
                      session_root: str | Path | None = None) -> str:
    """Drain workers and audits; audit.jsonl retains paired authored and sent provider attempts."""
    todo = TodoTool()
    inputs: asyncio.Queue[str | None] = asyncio.Queue()
    outputs: asyncio.Queue[TurnOutcome | Exception] = asyncio.Queue()

    async def seed(moment: Moment, context: HookContext):
        if moment == Moment.SESSION_CREATED:
            return Injection(VariablesChange(set={"application": "session_hello"}))

    async with await Session.create(
        config, session_root=session_root, host=host, agent=agent, permission_initialization="allow", tools=[todo], allow_tools=["todo", "pwsh" if os.name == "nt" else "bash", "job", "sleep"],
        plugins=[todo.plugin, Plugin(seed, moments=[Moment.SESSION_CREATED])], auditor=Auditor(),
        permissions=[
            Permission("allow", tool=PermissionMatcher.exact("todo")),
            Permission("allow", tool=PermissionMatcher.exact("job")),
        ],
    ) as session:
        async def worker() -> None:
            while True:
                item = await inputs.get()
                try:
                    if item is None:
                        return
                    try:
                        await outputs.put(await session.submit(item))
                    except Exception as error:
                        await outputs.put(error)
                finally:
                    inputs.task_done()

        task = asyncio.create_task(worker(), name="session-hello-worker")
        try:
            await inputs.put(prompt)
            result = await outputs.get()
            outputs.task_done()
            if isinstance(result, Exception):
                raise result
            await inputs.put(None)
            await inputs.join()
            await task
            await outputs.join()
            print(f"Session title: {session.title}", flush=True)
            return result.content
        finally:
            # A cancelled caller also interrupts its turn and drains the worker.
            if not task.done():
                session.interrupt()
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            while not inputs.empty():
                inputs.get_nowait()
                inputs.task_done()
            while not outputs.empty():
                outputs.get_nowait()
                outputs.task_done()
            await inputs.join()
            await outputs.join()
    # The async context closes Rust, lifecycle consumers and the audit task.


async def _run(arguments: argparse.Namespace) -> None:
    host = LocalHostConfig(root=arguments.root)
    agent = WasmAgentConfig(path=arguments.wasm)
    if arguments.offline:
        async with ScriptedProvider() as provider:
            response = await run_session(provider.config, host, agent, arguments.prompt)
            if provider.errors:
                raise RuntimeError(f"Offline provider errors: {provider.errors}")
            print(response, flush=True)
    else:
        config = OpenAICompatibleConfig(
            endpoint=arguments.endpoint, model=arguments.model,
            api_key=os.environ[arguments.key_env],
        )
        print(await run_session(config, host, agent, arguments.prompt), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use the local scripted HTTP provider")
    parser.add_argument("--endpoint", help="Complete chat/completions URL")
    parser.add_argument("--model", help="Explicit provider model")
    parser.add_argument("--key-env", help="Environment variable holding the provider key")
    parser.add_argument("--wasm", type=Path, required=True, help="Actual universal WASM component")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Local Host root")
    parser.add_argument("--prompt", default="hello")
    arguments = parser.parse_args()
    if arguments.offline:
        if any((arguments.endpoint, arguments.model, arguments.key_env)):
            parser.error("--offline cannot be combined with provider options")
    elif not all((arguments.endpoint, arguments.model, arguments.key_env)):
        parser.error("real providers require --endpoint, --model and --key-env")
    asyncio.run(_run(arguments))


if __name__ == "__main__":
    main()
