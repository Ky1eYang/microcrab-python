# Changelog

All notable changes to `microcrab` (Python SDK) are documented in this file.

## [0.3.1] - 2026-12-27

### Added
- Bundled `universal.wasm` inside the wheel (`microcrab.agents.universal()`, `AgentSpec.universal()`, `microcrab.agents.universal_bytes()`), verified by pinned SHA-256 digest.
- Ergonomic instantiation helpers: `microcrab.__version__`, `Model.openai(...)`, `Model.anthropic(...)`, `Model.google(...)`, `Model.from_env(...)`, and `Engine.session(...)`.
- Automatic JSON serialization for `Mapping` and `Sequence` return values from `@tool` async handlers.
- PyPI release readiness: standalone crates.io `microcrab-core` dependencies, `abi3-py311` + `extension-module` wheels, PEP 621/639 metadata, `LICENSE`, and GitHub Actions CI/CD workflows for Linux (`manylinux`) and Windows (`x64`).

## [0.3.0] - 2026-12-27

### Added
- Shared `Engine` and read-only `engine.probe_agent(...)` returning `AgentProbeReport`.
- Multi-WASM cross-component delegation (`subagents=[...]`) with explicit child `AgentLifecycle` binding and live parent permission ceiling inheritance.
- Pluggable Host carriers (`NativeHost`, `Hostless`, `PythonHost` with `PythonFs`/`MemoryVfs`/`PythonProcess`, and zero-GIL `GrpcHost.connect(...)`).
- Pluggable storage (`MemoryStorage`, 4-method async `StoragePort`, WAL-mode `SqliteStorage`, and multi-tenant `restore=True`).

## [0.2.0] - 2026-12-26

### Added
- Initial `microcrab-embed` 0.7.4 PyO3 async SDK replacing retired `micro-pyclab` bindings.
