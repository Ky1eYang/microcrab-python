# Python SDK first release · API proposal

**Discussion draft, 2026-12-17.** The signatures and examples describe a
proposed public API. No SDK code, release number or changes to another repository
have been approved. This draft extends the [local runtime study](pyo3-runtime-research.md)
with direct gRPC and supersedes its illustrative stream syntax. The combined
package may link the Apps Host libraries. Keep the Server binary, manager and
UI out of the Python dependency graph. This updates the earlier local study's
build criterion for the combined package.
Read the [complete local and Bridge examples](python-api-examples.md) alongside this draft.

## Confirmed product boundaries

The application runs in an existing CPython process. The ordinary path uses
Core's local Host without any Host configuration. The optional direct path
connects to an existing gRPC Host Bridge. Neither path needs MicroCrab Server.
Keep WASM Agents, Python tools, streaming, permission review and audit callbacks
in the first release.

| Operation | Default session | Session with a connected Bridge |
| --- | --- | --- |
| Session, model requests, policy, event stream, journal | Python process via Core | Same |
| Load and execute WASM | Python process | Python process |
| Select Agent capabilities | Local Host facts | Authenticated Bridge Host facts |
| Agent filesystem, shell, process and other Host operations | Local NativeHost | Selected Bridge workspace through HostProxy |
| Python functions, permission callbacks and audit sink | Calling Python environment | Calling Python environment |
| Working directory for Host operations | Current directory captured at entry or explicit local workspace | Bridge default root or Bridge-resolved directory |
| Close | Settle Core work and callbacks | Settle work before releasing the connection. Leave the Bridge process running. |

Resolve relative component paths against the Python process's current directory
at session entry, independently of the selected workspace. A Python
callback using `open()` still reads from the Python machine. The SDK never changes
the process cwd, PATH or interpreter and never mirrors a remote directory.
A workspace root constrains Host operations. It provides no OS sandbox for
programs launched as the OS user or for trusted Python callbacks.

## Proposed public API

Import the SDK as `microcrab`. Use explicit keyword
arguments, Python values and typed results. Keep `_core`, engine ownership,
Host traits, protocol frames and callback scheduling private.

### Opening a session

```text
Model(*, endpoint, model, api_key=None, protocol="openai-compatible",
      auth="native", headers=None, timeout_ms=60_000, max_request_bytes=None)

GrpcBridge(url, *, origin, token, directory=None)
    async with ... as bridge
    bridge.workspace_root -> str
    await bridge.resume() -> None
    await bridge.close() -> None

Session(*, model, agent=None, mode=None, host=None, workspace=None,
        system=None, tools=(), permissions=(), on_permission=None,
        on_audit=None, permission_timeout_ms=120_000)
    async with ... as session
    session.id -> str
    session.agent_digest -> str | None
    await session.run(prompt) -> TurnOutcome
    async with session.stream(prompt) as turn
    await session.select_mode(name) -> None
    await session.flush_audit() -> None
    session.audit_dropped_count -> int
    await session.close() -> None
```

- **Model.** Mirror [Core transport configuration](../../microcrab-core/crates/transport/generate/src/config.rs).
  The [protocol names](../../microcrab-core/crates/transport/generate/src/protocol.rs)
  are `openai-compatible` (complete Chat Completions URL), `openai` (Responses),
  `anthropic` and `google`. Auth supports `native` and `bearer`.
  Redact keys, private endpoint data and header values from representations and errors.
- **Local.** Omit `host`. Capture the current directory once when entering
  the session or accept a local path in `workspace`. The current
  [NativeHost](../../microcrab-core/crates/host/native/src/shell.rs) requires
  an existing directory and a discoverable `pwsh.exe` on Windows or `bash` on Unix.
- **Bridge.** Pass a connected `GrpcBridge` as `host`. Reject a simultaneous
  `workspace` before opening the session. `directory` is a string in the Bridge's
  path syntax. Omission selects its configured root. The caller owns the
  connection and can reuse it for sequential sessions in one process. Reject
  a second simultaneous session on that connection in the first release.
  The connection cannot silently switch workspace or fall back to local execution.
- **Agent.** `agent` is the trusted application's selected local WASM path.
  A path registers a single component for this session. A configured application
  can pass the result of its normal `agent` / `agents` selection. Never use a
  model-supplied path for registration. Core loads bounded bytes, computes
  identity and discovers WIT imports against the selected Host. Preserve the
  exact digest internally. Require an explicit mode for a multi-mode component.
  [Coding](../../microcrab-agents/agents/coding/src/catalog.json) has `plan` and
  `build`. No Agent name, mode or tool receives special treatment in the SDK.
  Reject ambiguous multi-identity components on first open. Omit the Agent for
  a Core session with builtins and optional Python tools.
- **Lifetime.** Async entry opens and starts the Session. Use one asyncio loop,
  an in-memory journal and Core's default limits. Freeze tool definitions before
  entry. Mode changes occur at idle boundaries. A single close task settles
  outstanding work and audit delivery even when a waiting caller is cancelled.
  Do not install a global logger or start network listeners.

### Turns and output

`prompt` accepts a string or `Input(text, *, variables=None, remove=())`.
The structured form supplies one text part plus ordinary variable updates under
[Core input admission](../../microcrab-core/crates/shared/protocol/src/types.rs).
No mutable State handle crosses the boundary.

| Public event | Fields | Meaning |
| --- | --- | --- |
| `TextDelta` | `text` | Incremental text. Final content may differ across rounds. |
| `ReasoningDelta` | `text` | Reasoning output supplied by the provider, when present. |
| `ToolCallDelta` | `index, id, name, arguments` | Display-only fragments. Identity and name can be absent. |
| `ModelFinished` | `usage` | One provider request ended. More work can follow. |
| `TurnFinished` | `outcome` | The turn settled. This is the only successful stream terminator. |

The two distinct finish types map [ModelEvent](../../microcrab-core/crates/transport/generate/src/client.rs)
and [EmbedEvent](../../microcrab-core/crates/embed/src/types.rs) without exposing
nested JSON. `TurnOutcome` has `content`, `rounds`, `stop_reason` and `usage`.
Preserve Core stop reasons even for a round limit. Unknown token counts stay
`None`. `run()` consumes exactly the same stream and returns the outer outcome.
A failed stream raises its concrete error. No synthetic success or hidden retry.

One ordinary turn per session and one reader per stream. The stream context
returns an async iterator with `await turn.cancel()`. Early exit, task cancellation
and explicit cancellation must target only that turn. Wait for settlement
before admitting another turn. Preserve `asyncio.CancelledError` on caller
cancellation. An old iterator cannot affect a later turn.

### Tools, permission and audit

```text
@tool(name=..., description=..., parameters=...)
async def handler(call: ToolCall) -> str | ToolFailure

Rule.allow(tool, *, agent=None, mode=None)
Rule.ask(tool, *, agent=None, mode=None)
Rule.deny(tool=None, *, agent=None, mode=None)
async def on_permission(request: PermissionRequest) -> Decision
async def on_audit(event: AuditEvent) -> None
```

1. **Tools.** Require an async handler and explicit JSON object schema.
   [ToolCall](../../microcrab-core/crates/embed/src/tool.rs) contains
   `call_id, tool, arguments, session_id, agent, mode, turn_id, round_id`.
   Return final text or `ToolFailure(code, message, retryable=False)`.
   A Python exception becomes a sanitized failure with a stable code.
   Cancellation reaches the handler's task and waits for its `finally` block.
   No arbitrary JSON result can create a Job. Core still handles Guest-created
   Jobs, receipts and release.
2. **Permission.** User rules map to the existing [Core overrides](../../microcrab-core/crates/shared/permission/src/lib.rs).
   Names match exactly. `Rule.deny()` matches all tools. Within this layer the last
   matching rule wins. Unmatched calls continue through mode and tool defaults.
   Core denies a call when no rule in any layer matches. The SDK adds no blanket
   grant. Core's other admission checks and the selected Host's limits still apply.
3. **Ask.** Only Ask calls [the reviewer](../../microcrab-core/crates/embed/src/permission.rs).
   Its request contains `session_id, call_id, agent, mode, tool, arguments, revision`.
   Return `Decision.allow()` or `Decision.deny(reason)` for this invocation only.
   Propose explicitly disabling the optional automatic model reviewer in this
   Python profile so a timeout cannot adopt a model recommendation. This differs
   from Core's `review=true` default. Missing reviewer or timeout denies. An
   exception or malformed reply fails review without execution. Cancellation
   cancels the pending review. Do not log arbitrary arguments.
4. **Audit.** Map [AuditRecord](../../microcrab-core/crates/auditor/src/records.rs)
   to a metadata-only `AuditEvent(sequence, event, epoch, turn_id, round,
   call_id, tool_call_id, outcome, elapsed_ms, usage)`. Preserve optional fields.
   Use normalized token counts only. The [event name](../../microcrab-core/crates/shared/protocol/src/hooks.rs)
   identifies the Core moment. Exclude prompts, request or response bodies,
   credentials, arguments and tool results. Use the [bounded audit bridge](../../microcrab-core/crates/embed/src/auditor.rs).
   Surface callback failures and overflow at flush or close. An observation
   cannot authorize, veto or undo an action. Delivery is independent of stream order.
5. **Callback safety.** Schedule callbacks on the session's creating loop,
   preserve Python context variables and reject same-session command reentry.
   Never hold the GIL during Rust waits. Callback cancellation is cooperative.

Expose a common `MicroCrabError` with a stable `code` and safe `message`,
including distinguishable configuration, Bridge, WASM, model transport, audit,
permission, busy, closed and cleanup failures. Preserve the original failure if
cleanup also fails. A normal denied tool call can return to the model as a tool
result. It need not terminate the whole turn.

## Direct gRPC and repository boundaries

### What exists

The reviewed Core checkout is `8ef1e3c`. Its [session factory](../../microcrab-core/crates/embed/src/session.rs)
and [probe](../../microcrab-core/crates/embed/src/engine.rs) both construct
`NativeHost` unconditionally. A Python keyword alone cannot route their work
to a Bridge. The underlying [Session builder](../../microcrab-core/crates/session/src/session.rs)
and [WASM loader](../../microcrab-core/crates/session/src/runtime/wasm.rs) already
accept a Host.

Apps `618b438` provides the [gRPC protocol](../../microcrab-apps/crates/hosts/protocol/proto/host_bridge.proto)
and a [HostProxy implementing Core's Host](../../microcrab-apps/crates/hosts/proxy/src/calls.rs).
The ready-to-use [gRPC connection machinery](../../microcrab-apps/crates/surfaces/server/src/manager/direct/grpc.rs)
is private to Server's manager. The [negotiation and admission](../../microcrab-apps/crates/surfaces/server/src/manager/direct.rs)
also use Server-owned identities and state. Reusing the protocol types alone
does not implement that lifecycle. The [Apps manifest](../../microcrab-apps/Cargo.toml)
pins another Core revision. Verify a single Core and Host API identity across
the binding and proxy before accepting a combined build.

### Recommended changes for later approval

| Owner | Proposed responsibility |
| --- | --- |
| Core Embed | Preserve the current local constructors. Add a narrow generic entry for a supplied Host in open and probe. Share the existing assembly, validation, restore and shutdown path. No dependency on Apps or gRPC. |
| Apps Host libraries | Extract the reusable gRPC client transport and connection lifetime behind a library entry. Reuse the existing protocol, proxy, feature negotiation and receipt handling. Keep Server authentication and project management in Server. |
| Python | Select the local default or pass the connected proxy to Embed. Own the Python application's connection scope, loop, public API and callbacks. Keep Session policy and Guest dispatch in Core. |

This is a design recommendation requiring separate authorization before changing
non-Python code. A Python-only implementation can start with the local path.
Forcing direct gRPC through the current public Embed API would require a different
assembly path or a copied carrier. Do not ship a nonfunctional Bridge option or
silently redirect it to local operations. A local-only milestone would be partial
delivery against the requested first release.

### Connection lifetime

1. Open only an explicitly requested connection. Use the [Bridge's allowed origin](../../microcrab-apps/crates/hosts/host/src/main.rs)
   and a token supplied by the caller. Use loopback or a separately protected
   transport for the current plaintext gRPC carrier. No automatic service discovery,
   process launch or access to the Server's stored credentials.
2. Generate an application-owned [Project scope](../../microcrab-apps/crates/hosts/protocol/src/scope.rs)
   per binding. The protocol requires this scope even without a Server.
   Keep identifiers and credentials private to the connection. Never borrow an
   existing Server project's authority.
3. Inspect the requested workspace, bind the authenticated descriptor, then pair.
   Confirm the returned Host, workspace, capabilities and active connection.
   Wait for [proxy readiness](../../microcrab-apps/crates/hosts/proxy/src/readiness.rs)
   before opening the Session. Keep the connection alive through tool cleanup.
4. On loss, stop admitting affected work. Propose `await bridge.resume()` for the
   same live binding using only its in-memory resume state. Check the original
  scope and identity and reconcile pending receipts. Re-establishing a route
  never resubmits an interrupted turn. Never automatically
   re-pair or replay uncertain effects. Report unresolved operation IDs to the
   caller. No cross-process credential storage in this release.
5. Close sessions before releasing the Bridge. Settle the exact outstanding
   operations and report unconfirmed cleanup honestly. Closing the client
   leaves the Bridge daemon running.

## Deferred surface and acceptance

Defer a sync wrapper, multi-Agent selection within a component, arbitrary Python
Host implementations, persistence and travel, mutable State, buffered Python
producers, custom model clients, audit intervention, persistent grants, slash
commands, SSH, browser relay and Server APIs. None of these exclusions disable
the corresponding features in the existing applications.

The [complete example](python-api-examples.md) doubles as the acceptance scenario.
Use a scripted provider, real maintained component, isolated Bridge fixture and
two temporary directories with distinct README markers. Verify these outcomes
before calling the proposed API implemented.

- **Placement.** Local and Bridge runs read different markers. The Python tool
  sees the same application mapping in both runs. A missing local shell cannot
  force local Host construction on the Bridge path.
- **Admission.** A permitted Python tool executes once. An approved read targets
  only the selected workspace. A denied read, missing reviewer, timeout or
  callback error produces no effect. A mismatched mode fails before model work.
- **Streaming.** Script two model rounds and one terminal outcome. Compare
  `run` with streaming. Test early exit, concurrent reads, cancellation during
  review, callbacks, pending submission, and repeated close.
- **Audit.** Check monotonically ordered delivered records, metadata redaction,
  overflow reporting and flush or close errors. Test absence of raw bodies in
  Python callbacks and exception representations.
- **Bridge.** Exercise rejected pairing, mismatched workspace, disconnect,
  explicit resume, unresolved operations, cleanup and sequential reuse. Prove
  no local fallback, duplicate mutation, Server dependency or daemon shutdown.

This draft records source inspection only. It grants no implementation approval
and reports no build or runtime acceptance.
