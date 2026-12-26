# microcrab-python

In-process async CPython SDK (`import microcrab`) backed by `microcrab-embed` and
PyO3. Run deterministic MicroCrab sessions, local `NativeHost` workspaces, WASM
Component Model agents, external async Python tools, isolated `generate` /
`decision` control calls, and Agent Slash directives directly inside your Python
event loop—without running a separate Server process.

## Capabilities

- **Session & Model Roles**: `Model`, `DecisionModel`, `ModelRoles`
  (`functional_generate`, `delegate_generate`, `functional_decision`), and live
  `replace_model_roles(...)` with secret/header redaction.
- **Dual Transports**: Main streaming generation (`session.stream`, `session.run`),
  isolated tool-less `session.generate(...)`, and System 1 `session.decision(...)`
  (native `systemone` / `openai-decision` / `google-decision` or generated codec).
- **WASM Agents & Slash Control Plane**: Load `.wasm` agents by path or raw
  `bytes` with optional SHA-256 verification; discover and invoke guest commands
  via `list_slash_commands()`, `slash()`, `slash_batch()`, `stream_slash()`, and
  `stream_slash_batch()`.
- **Tools, Permissions & Travel**: Async `@tool` callbacks, `Rule` policy with
  `on_permission` (plus optional `action_review=True` dispatching Functional
  Decision advisory requests alongside `on_permission`), redacted `on_audit` hooks,
  typed `Input` (`TextPart`, `ImagePart`), and in-memory `checkpoint()` /
  `travel(Travel.undo() | Travel.redo())`.

## Quick Use

```python
import asyncio
from pathlib import Path
from microcrab import (
    Decision,
    DecisionModel,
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

    async with Session(
        model=model,
        roles=ModelRoles(functional_decision=judge),
        workspace=Path("."),
        tools=[lookup_area],
        permissions=[Rule.deny(), Rule.ask("lookup_area")],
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

## Build from Source

Requires Rust (edition 2024), Python 3.11+, `maturin`, and the sibling
`microcrab-core` checkout at `../microcrab-core`:

```sh
maturin build --manifest-path Cargo.toml --out dist --locked --offline
pip install dist/microcrab-*.whl
```

Run the loopback integration test suite (set `MICROCRAB_UNIVERSAL_WASM` and
`MICROCRAB_CODING_WASM` to exercise real WASM Agent components):

```sh
python -m unittest discover -s tests -v
```

## Development and Documentation

Cross-repository architecture contracts, `microcrab-embed` boundaries, and
integration plans are maintained in the MicroCrab superproject root (`docs/`).

## License

MIT License.
