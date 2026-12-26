//! CPython adapter for the public MicroCrab embedding boundary.
#![forbid(unsafe_code)]
mod callback;
mod engine;
mod grpc_host;
mod multi_agent;
mod py_host;
mod session;
mod storage;
mod turn;

use microcrab_embed::EmbedError;
use pyo3::prelude::*;

pyo3::create_exception!(microcrab._core, NativeError, pyo3::exceptions::PyRuntimeError);

#[pymodule]
fn _core(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("NativeError", module.py().get_type::<NativeError>())?;
    module.add_class::<engine::NativeEngine>()?;
    module.add_class::<session::NativeSession>()?;
    module.add_class::<turn::NativeTurn>()?;
    module.add_class::<callback::Cancellation>()?;
    module.add_class::<grpc_host::NativeGrpcHost>()?;
    module.add_class::<storage::NativeMemoryStorage>()
}

fn native_error(err: EmbedError) -> PyErr {
    let code = match &err {
        EmbedError::Config(_) => "config",
        EmbedError::Runtime(_) => "runtime",
        EmbedError::Session(_) => "session",
        EmbedError::Storage(_) => "storage",
        EmbedError::Transport(_) => "transport",
        EmbedError::Wasm(_) => "wasm",
        EmbedError::Audit(_) => "audit",
        EmbedError::Permission(_) => "permission",
        EmbedError::Tool(_) => "tool",
        EmbedError::Cancelled => "cancelled",
        EmbedError::Closed => "closed",
        EmbedError::Io(_) => "io",
    };
    NativeError::new_err((code, err.message()))
}

fn decode<T: serde::de::DeserializeOwned>(data: &str, field: &str) -> PyResult<T> {
    // Serde's display text can contain the rejected string (including private settings).
    serde_json::from_str(data).map_err(|err| {
        NativeError::new_err((
            "config",
            format!(
                "cannot decode {field} at line {}, column {}",
                err.line(),
                err.column()
            ),
        ))
    })
}
