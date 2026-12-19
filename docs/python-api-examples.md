# Python SDK first release · Complete example for both hosts

[Public API proposal](python-api-proposal.md) · Discussion draft, 2026-12-17

This is usage design for review. It assumes a compatible Coding component on
the Python machine, a README in the target workspace, and a model supporting
tool calls through the OpenAI-compatible Chat Completions protocol. The example
uses an application-owned mapping to illustrate a Python function that runs
locally even when the Agent reads the README on a Bridge.

The example's environment variables are application inputs. The SDK does not
automatically read them. Set `MODEL_ENDPOINT` to the full Chat Completions URL
and `MODEL_NAME` to the model identifier. `MODEL_API_KEY` is optional. In Bridge
mode supply the exact allowed origin and enter the pairing token privately.
Use a dedicated Bridge workspace and an available pairing token. A successful
Pair can consume a generated token. A real run can incur model charges.

```python
import argparse
import asyncio
import os
import sys
from getpass import getpass
from pathlib import Path

from microcrab import (
    AuditEvent, Decision, GrpcBridge, Model, PermissionRequest, Rule,
    Session, TextDelta, ToolCall, TurnFinished, tool,
)

AREAS = {
    "core": "Session, execution policy and model transport",
    "apps": "Server, native Host carriers and Web UI",
}


@tool(
    name="lookup_area",
    description="Look up the responsibilities of a MicroCrab component.",
    parameters={
        "type": "object",
        "properties": {"area": {"type": "string", "enum": ["core", "apps"]}},
        "required": ["area"],
        "additionalProperties": False,
    },
)
async def lookup_area(call: ToolCall) -> str:
    return AREAS[call.arguments["area"]]


async def review(request: PermissionRequest) -> Decision:
    if request.tool == "read" and request.arguments.get("path") == "README.md":
        return Decision.allow()
    return Decision.deny("This example only permits reading README.md.")


async def audit(event: AuditEvent) -> None:
    print(
        f"[audit {event.sequence}] {event.event} turn={event.turn_id}",
        file=sys.stderr,
    )


async def run_demo(model, agent, *, host=None, workspace=None):
    async with Session(
        model=model,
        agent=agent,
        mode="plan",
        host=host,
        workspace=workspace,
        tools=[lookup_area],
        permissions=[Rule.deny(), Rule.allow("lookup_area"), Rule.ask("read")],
        on_permission=review,
        on_audit=audit,
    ) as session:
        print("Loaded Agent", session.agent_digest[:12], file=sys.stderr)
        prompt = (
            "Use lookup_area with area='core', then use read with path='README.md'. "
            "Summarize how the README describes the role of Core. "
            "If either tool fails, explain what could not be verified."
        )
        async with session.stream(prompt) as turn:
            async for event in turn:
                if isinstance(event, TextDelta):
                    print(event.text, end="", flush=True)
                elif isinstance(event, TurnFinished):
                    outcome = event.outcome
                    print()
                    print(
                        f"stop={outcome.stop_reason} rounds={outcome.rounds} "
                        f"tokens={outcome.usage.total_tokens}",
                        file=sys.stderr,
                    )

        follow_up = await session.run("Give me a one-sentence summary.")
        print(follow_up.content)
        await session.flush_audit()


async def main(args, token):
    model = Model(
        endpoint=os.environ["MODEL_ENDPOINT"],
        model=os.environ["MODEL_NAME"],
        api_key=os.environ.get("MODEL_API_KEY"),
    )
    if args.bridge is None:
        await run_demo(model, args.agent, workspace=args.workspace)
        return

    async with GrpcBridge(
        args.bridge, origin=args.origin, token=token, directory=args.directory
    ) as bridge:
        await run_demo(model, args.agent, host=bridge)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True, type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--bridge")
    parser.add_argument("--origin")
    parser.add_argument("--directory")
    args = parser.parse_args()
    token = None
    if args.bridge is not None:
        if args.workspace is not None or not args.origin:
            parser.error("Bridge mode requires --origin and excludes --workspace")
        token = getpass("Bridge pairing token: ")
    elif args.origin is not None or args.directory is not None:
        parser.error("--origin and --directory require --bridge")
    asyncio.run(main(args, token))
```

Example invocations once the proposed package exists, using `demo.py` for the
sample above. The last invocation assumes an already running Bridge on loopback
with the matching allowed origin. The origin is a Bridge configuration value.
The SDK makes no HTTP request to that origin.

```sh
python demo.py --agent ./coding.wasm
python demo.py --agent ./coding.wasm --workspace ./example-project
python demo.py --agent ./coding.wasm --bridge http://127.0.0.1:8789 --origin http://127.0.0.1:4096 --directory example-project
```

Omit `--directory` to use the Bridge default root. The explicit rule order
allows `lookup_area`, sends `read` to the reviewer and denies other tools.
The model chooses whether to call tools. For deterministic acceptance, use a
scripted model with a known call sequence. Use the final outcome when retaining
an answer. Concatenated deltas can include text from intermediate model rounds.

### Early cancellation

```python
async def preview(session):
    async with session.stream("Summarize the project.") as turn:
        async for event in turn:
            if isinstance(event, TextDelta):
                print(event.text)
                await turn.cancel()
                break
```

An early break also triggers cleanup at context exit. Explicit cancellation
makes the caller's intent visible. It cannot roll back a completed effect.
