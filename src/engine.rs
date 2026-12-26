//! Long-lived shared `EmbedEngine` and read-only WASM capability probing.
use crate::py_host::HostlessCarrier;
use crate::{decode, native_error};
use microcrab_embed::{EmbedEngine, EmbedError, EngineConfig, WasmLimits};
use microcrab_host_api::Host;
use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::{future_into_py, get_runtime};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};

static DEFAULT_ENGINE: LazyLock<Result<Arc<EmbedEngine>, String>> = LazyLock::new(|| {
    EmbedEngine::new(EngineConfig {
        runtime_handle: Some(get_runtime().handle().clone()),
        ..EngineConfig::default()
    })
    .map(Arc::new)
    .map_err(|err| err.message())
});

pub(crate) fn default_engine() -> PyResult<Arc<EmbedEngine>> {
    match &*DEFAULT_ENGINE {
        Ok(engine) => Ok(Arc::clone(engine)),
        Err(msg) => Err(native_error(EmbedError::Runtime(msg.clone()))),
    }
}

#[pyclass(module = "microcrab._core", frozen)]
pub(crate) struct NativeEngine {
    inner: Arc<EmbedEngine>,
}

impl NativeEngine {
    pub(crate) fn inner(&self) -> Arc<EmbedEngine> {
        Arc::clone(&self.inner)
    }
}

#[pymethods]
impl NativeEngine {
    #[new]
    fn new() -> PyResult<Self> {
        let engine = EmbedEngine::new(EngineConfig {
            runtime_handle: Some(get_runtime().handle().clone()),
            ..EngineConfig::default()
        })
        .map_err(native_error)?;
        Ok(Self {
            inner: Arc::new(engine),
        })
    }

    #[pyo3(signature = (agent_path=None, agent_bytes=None, host=None, workspace=None))]
    fn probe_agent<'py>(
        &self,
        py: Python<'py>,
        agent_path: Option<PathBuf>,
        agent_bytes: Option<Vec<u8>>,
        host: Option<Py<PyAny>>,
        workspace: Option<PathBuf>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.inner);
        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let resolved_host = match (host, workspace) {
            (Some(carrier), None) => Some(crate::py_host::resolve_host_carrier(py, carrier, locals)?),
            (None, Some(root)) => Some(crate::py_host::native_host_arc(root, None, None)?),
            (None, None) => Some(Arc::new(HostlessCarrier::default()) as Arc<dyn Host>),
            (Some(_), Some(_)) => {
                return Err(native_error(EmbedError::Config(
                    "specify at most one of host or workspace".into(),
                )));
            }
        };
        future_into_py(py, async move {
            let bytes = match (agent_path, agent_bytes) {
                (Some(_), Some(_)) => {
                    return Err(native_error(EmbedError::Config(
                        "specify at most one of agent path or bytes".into(),
                    )));
                }
                (Some(path), None) => {
                    std::fs::read(&path).map_err(|err| native_error(EmbedError::from(err)))?
                }
                (None, Some(raw)) => raw,
                (None, None) => {
                    return Err(native_error(EmbedError::Config(
                        "probe_agent requires agent path or bytes".into(),
                    )));
                }
            };
            let host_arc = resolved_host.expect("host resolved");
            let report = tokio::task::spawn_blocking(move || {
                engine.probe_wasm_agent_with_host(&bytes, WasmLimits::default(), host_arc)
            })
            .await
            .map_err(|_| native_error(EmbedError::Runtime("wasm probe task failed".into())))?;
            serde_json::to_string(&report)
                .map_err(|err| native_error(EmbedError::from(err)))
        })
    }

    fn shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.inner);
        future_into_py(py, async move { engine.shutdown().await.map_err(native_error) })
    }
}

#[allow(dead_code)]
pub(crate) fn _check_decode<T: serde::de::DeserializeOwned>(s: &str, f: &str) -> PyResult<T> {
    decode(s, f)
}
