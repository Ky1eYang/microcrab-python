# PyO3 for an in-process MicroCrab Session

Research note · 2026-12-17 · Python component only

## Confirmed goal

The goal is to run a WASM Agent with local tools inside an application's existing
CPython process. The caller supplies a model and selects an Agent and mode.
Core provides the local Host. The application needs no Server, Bridge, pairing,
second interpreter, Cython module or Python Host definition. The priority is a
short path from import to a working Session. WASM support stays in the extension.

This review covers [project ownership](../../docs/architecture/ownership.md),
[Session](../../docs/architecture/session.md), [Host](../../docs/architecture/host-security.md)
and the [previous binding](../../docs/architecture/python-status.md).
The API and tests below are proposals. No runtime change, release reservation or
compatibility guarantee follows from this note.

## Source inspected

| Checkout | Source identity | Consequence |
| --- | --- | --- |
| Superproject | dev `8062a10fcfa25a6dbe63ac962adac7bbcfef2340` with ongoing edits | Its committed pins still select Core `d42fad1` and Python `2e23263`. |
| Core | dev `8ef1e3cc08889d23ee5d3a5de9d08352ef3d0006` | Agent WIT `0.13.3`. Embed includes slash commands, badges, decision and isolated generation beyond the pinned baseline. |
| Python | dev `db29415414ca8d502f9f10991c803c3dcb1ba7ed` | Only the README changed since the root pin. The old distribution still declares `0.1.15`. |

The [Core facade](../../microcrab-core/crates/microcrab/README.md) describes
in-process execution. [Embed](../../microcrab-core/crates/embed/README.md) is
the designated Rust boundary for language bindings. It already assembles the
Session without the application server. Use the exact Core source identity for
local verification. Both inspected Embed revisions declare `0.6.19`, so the
package version alone cannot identify the available API.

## What happens when the application opens a session

1. Resolve the optional workspace once at entry. Default to the caller's current
   directory. Resolve the registered component path at the same point. Keep both
   paths absolute and leave the process working directory unchanged.
2. Build `EmbedSessionConfig` with the model, workspace and optional
   `WasmAgentConfig`, initial mode, tool definitions and permission rules.
   Use Core defaults for resource limits and an in-memory journal. Pass the
   existing Tokio handle to [EmbedEngine](../../microcrab-core/crates/embed/src/engine.rs).
3. [EmbedSession::open](../../microcrab-core/crates/embed/src/session.rs) creates
   one `NativeHost` per Session and shares it with the WASM loader and Session.
   It reads bounded component bytes, computes the digest, registers builtins,
   Guest tools and external tools, and connects the policy, transport and journal.
   Request auto-start so that a startup error also initiates close.
4. On successful entry, expose one Session to the caller. Keep tool admission,
   Context epochs, SessionState, execution IDs, limits and cleanup in Core.
   A Python tool is an optional callback behind the same dispatch and permission
   checks. It runs as trusted application code with the process's own rights.

### Consequences for local execution

- [NativeHost construction](../../microcrab-core/crates/host/native/src/shell.rs)
  requires an existing directory and resolves `pwsh.exe` on Windows or `bash` on
  Unix from absolute PATH entries. This also applies to model-only sessions.
  Embed always calls `NativeHost::new`. Its config has no filesystem-only switch.
- [Process execution](../../microcrab-core/crates/host/native/src/jobs.rs) starts
  child programs in a workspace-relative directory. They retain the embedding
  user's OS rights. A workspace root provides no OS sandbox. A shell command
  named `python` can select a different interpreter when the caller launched
  a virtual environment by absolute path without [activating it](https://docs.python.org/3/library/venv.html#how-venvs-work).
  Leave PATH unchanged. Use an explicit Python callback for access to live objects.
- A native Host makes resources available. The [builtin set](../../microcrab-core/crates/session/src/runtime/tool.rs)
  is `delegate`, `job`, `reference`, `sleep` and `switch_mode`. The selected Guest supplies
  its own file and shell tools. Preserve the application registration and
  selection boundary, WIT import discovery and per-call policy. Never synthesize
  an allow-all rule, a second command runner or an Agent-specific loader.
- For a fresh Session, Embed accepts one Agent identity per component.
  [Core selection](../../microcrab-core/crates/session/src/runtime/wasm.rs) requires
  a mode for a multi-mode component. The [Coding catalog](../../microcrab-agents/agents/coding/src/catalog.json)
  illustrates this with `plan` and `build`. Offer an optional bounded probe for
  discovery. Keep the digest of the bytes actually loaded authoritative. No
  manual digest or duplicate capability declarations are required.
- File history has a platform limit. The current native implementation only
  supplies authenticated file-version identity on supported Linux workspaces.
  [Travel](../../microcrab-core/crates/session/src/inner/recovery/travel.rs)
  checks that identity. Verify local tool execution and reversible file effects
  separately. Never invent an identity in the binding.

## Proposed Python surface

The existing import name is retained here for illustration. The application
provides a configured model, a registered component path and the selected mode.

```python
from microcrab import Session

async def inspect_project(model, agent, mode):
    async with Session(model=model, agent=agent, mode=mode) as session:
        result = await session.run("Summarize the README in this workspace.")
        return result.content
```

For streaming, the proposed turn context also owns cleanup on an early exit.

```python
async def print_response(session, prompt):
    async with session.stream(prompt) as turn:
        async for event in turn:
            if event.type == "model" and event.event.type == "text_delta":
                print(event.event.text, end="", flush=True)
            elif event.type == "finished":
                return event.outcome
```

Both forms consume the same Core turn. A [model finish](../../microcrab-core/crates/transport/generate/src/client.rs)
ends one model request. The Agent can still call tools and start another round.
Only the outer [EmbedEvent::Finished](../../microcrab-core/crates/embed/src/types.rs)
carries the final outcome. Return that outcome directly, including its stop
reason, usage and round count. Treat an unexpected end without an outcome as
an error unless cancellation or another concrete error already explains it.
Tool argument fragments are display data. Only Core dispatches completed calls.

| Caller need | Existing boundary | Proposed behavior |
| --- | --- | --- |
| Model and workspace | [TransportConfig](../../microcrab-core/crates/transport/generate/src/config.rs), `EmbedSessionConfig` | Use the built-in streaming transport. Accept optional `workspace=` and `system=`. Keep credentials out of repr and error bodies. |
| Select an Agent | `wasm_agent`, `initial_mode`, `select_mode` | Accept one selected registration through `agent=`. Preserve Core validation and exact component identity. |
| Run and stream | `submit`, `EmbedTurn::next`, `EmbedTurn::cancel` | Accept text or structured input. Enforce one reader per turn and retain pull-based backpressure. |
| Permission review | [EmbedPermissionReviewer](../../microcrab-core/crates/embed/src/permission.rs) | Supply optional async review for Ask. Preserve Core decisions and cancellation. No implicit approval when the reviewer is absent. |
| Python functions | [EmbedExternalTool](../../microcrab-core/crates/embed/src/tool.rs) | Register async functions with a frozen schema. Pass owned call data and a cancellation signal. Return final text or structured failure. |
| Observe and close | [EmbedAuditor](../../microcrab-core/crates/embed/src/auditor.rs), `EmbedSession::close` | Use bounded observation when enabled. Keep the loop alive through settlement. Surface close and audit failures. |

### Async implementation constraints

- Keep two private PyO3 handles. The Session handle retains the engine and an
  `Arc<EmbedSession>`. The turn handle owns a single `EmbedTurn`. Convert Python
  inputs to owned Rust values before building a `Send + 'static` future with
  `future_into_py`. Never carry a borrowed PyO3 reference across an await.
  Convert events to typed Python values at the boundary. The caller should
  never have to encode config, inputs or results as JSON strings.
- For a pull-based iterator, let one Tokio task own the turn. Each request for
  the next event grants one read. Race both the request wait and the read
  against a per-turn cancellation signal. On cancellation, call `turn.cancel()`
  and drain the [Session stream](../../microcrab-core/crates/session/src/session.rs)
  to settlement. Bound the request channel and retain the task until it finishes.
  This avoids holding a mutex across a blocked read that also blocks cancellation.
- Reuse `pyo3_async_runtimes::tokio::get_runtime().handle().clone()` in
  `EngineConfig.runtime_handle`. Keep runtime ownership with the async bridge.
  Avoid a second worker pool per Session and global log installation. Use
  [the Tokio adapters](https://docs.rs/pyo3-async-runtimes/latest/pyo3_async_runtimes/tokio/index.html)
  for awaitables. The cached 0.30.0 sources confirm these entry points.
- Bind each Session to its creating asyncio loop. Capture task locals explicitly
  for callbacks and run user code on that loop. Keep the GIL out of Rust waits
  and component loading. Reject same-Session reentrant commands from callbacks.
- A cancelled Python await can drop the Rust future. Keep ownership of a pending
  open or submit until it either fails or hands back a handle that can be closed.
  Never retry a submission to recover a lost return value. Cancel the exact turn,
  drain or release its stream, then observe settlement. A stale iterator must
  never cancel a newer turn. Keep cancellation independent of a blocked read.
- Dropping the Rust receiver of `into_future_with_locals` alone cannot establish
  that Python ran its cleanup. Forward cancellation to the callback task once,
  await its finalizers, and retain a [strong reference to the shielded close task](https://docs.python.org/3/library/asyncio-task.html#shielding-from-cancellation).
  Share that result across close callers. Report cleanup failures separately
  from the primary exception. Preserve [Core error categories](../../microcrab-core/crates/embed/src/error.rs)
  and use safe diagnostic text, including for callback failures visible to a model.

## Replacing the paused binding

[The manifest](../Cargo.toml) tracks ten Core crates on a moving Git branch.
Two dependency names have disappeared, `microcrab-host-local` and
`microcrab-transport`. [Old creation code](../src/session/create.rs) also
builds the Host, tool registry, child management and usage infrastructure using
retired contracts. Renaming those dependencies would leave the ownership problem.

- **Reuse** the mixed Python/Rust package layout, typed stubs, single-loop checks,
  cancellation tests and the mixed Guest/Python tool scenario in
  [integration tests](../tests/test_integration.py).
- **Replace** the Rust assembly and the public `LocalHostConfig` with a private
  PyO3 module depending directly on `microcrab-embed` as its only Core dependency.
  Use a local path to the inspected sibling crate for development, verify the
  actual revision and feature graph, then lock the Python Cargo graph. The
  checkout contains `uv.lock` and lacks `Cargo.lock`. Keep the project local-only.
- **Candidate build** keeps CPython 3.11+, PyO3 0.30 and pyo3-async-runtimes
  0.30 with Tokio. Let [maturin configure extension builds](https://pyo3.rs/v0.30.1/building-and-distribution.html).
  Keep extension-specific linking out of test builds. Try Embed with
  defaults off and `tls-rustls` for the memory-only package. Its
  [manifest](../../microcrab-core/crates/embed/Cargo.toml) still enables native
  Host and WASM. Measure wheel size, import time and first open before making
  claims about footprint.
- **Defer** durable storage, checkpoint travel, custom model callbacks, slash
  commands and decision APIs until the main loop works. Embed exposes these
  capabilities in the reviewed checkout. The old mutable State handle, live
  permission replacement, buffered Python output and direct execution controls
  lack equivalent public Embed methods. Keep such gaps explicit. A subsequent
  extension to Core would require separate approval. Guest-owned Jobs continue
  to use Core's existing Job protocol.

## Acceptance to run after implementation approval

Use a fresh Python test environment, separate build output, disposable workspaces
and a scripted model. The [root runner](../../docs/build.md) excludes Python.
Prepare dependencies explicitly before locked offline verification. Never use
live credentials, service endpoints, project data or a shared launch directory.

| Exercise | Required evidence |
| --- | --- |
| Build and import the wheel | Exactly one Core source revision, no Apps graph, no listener or workspace mutation on import. Verify the installed extension outside the source tree. |
| Run two turns | A scripted model emits a tool call, ends its request and follows up. The tool runs once. Streaming and aggregate results agree. A subsequent turn can start. |
| Load a maintained WASM Agent | Discover its modes, reject ambiguous selection, run a permitted local operation in a temporary workspace and verify the loaded digest. Check missing shell, invalid workspace and malformed component diagnostics separately. |
| Exercise policy and Python callbacks | Allow, deny, Ask, missing reviewer and cancellation. Denied calls produce zero side effects. Verify loop affinity, callback finalizers, redaction and no reentry deadlock. |
| Interrupt and close | Cancel pending open, submit, blocked read, active tool and close. Break a stream early, then start a new turn. Verify late cleanup cannot interrupt the new turn. Confirm no leaked Python tasks or child processes. |
| Check isolation | Open two sessions in separate directories. Verify independent files, permissions and cancellation, unchanged process cwd and no writes to the live project. |

Relevant Rust examples are [bridge tests](../../microcrab-core/crates/embed/tests/embed_bridges.rs)
and [deadlock tests](../../microcrab-core/crates/embed/tests/embed_deadlocks.rs).
They do not exercise the CPython extension. No extension build, Python test,
model call or runtime acceptance was performed for this research.
