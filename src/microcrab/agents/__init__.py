"""Bundled WASM agents shipped inside the `microcrab` wheel."""
from __future__ import annotations

from importlib import resources

from ..api import AgentSpec

UNIVERSAL_WASM_SHA256 = "4abd26454386a7b2bd3f7be08b301dfdcf7ce9a0e5ff1c91662fe6427998fc70"


def universal_bytes() -> bytes:
    """Return the raw bytes of the bundled `universal.wasm` agent component."""
    return resources.files(__package__).joinpath("universal.wasm").read_bytes()


def universal() -> AgentSpec:
    """Return a SHA-256 verified `AgentSpec` for the bundled `universal.wasm` component."""
    return AgentSpec(universal_bytes(), sha256=UNIVERSAL_WASM_SHA256)


__all__ = [
    "UNIVERSAL_WASM_SHA256",
    "universal",
    "universal_bytes",
]
