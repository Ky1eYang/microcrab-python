use crate::callback::{Callbacks, ExternalTool};
use crate::turn::NativeTurn;
use crate::{decode, native_error};
use microcrab_embed::{
    EmbedEngine, EmbedModelSource, EmbedSession, EngineConfig, Permission, PermissionConfig,
    SessionInput, ToolDefinition, TransportConfig, WasmAgentConfig,
};
use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::{future_into_py, get_current_locals, get_runtime};
use serde::Deserialize;
use std::{path::PathBuf, sync::Arc};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    model: TransportConfig,
    mode: Option<String>,
    system: Option<String>,
    tools: Vec<ToolDefinition>,
    permissions: Vec<Permission>,
    permission_timeout_ms: u64,
    review: bool,
    audit: bool,
}

#[pyclass(module = "microcrab._core", frozen)]
pub(crate) struct NativeSession {
    inner: Arc<EmbedSession>,
    engine: Arc<EmbedEngine>,
}

#[pymethods]
impl NativeSession {
    #[staticmethod]
    #[pyo3(signature = (options, callback, workspace, agent))]
    fn open<'py>(
        py: Python<'py>,
        options: String,
        callback: Py<PyAny>,
        workspace: PathBuf,
        agent: Option<PathBuf>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let callbacks = Arc::new(Callbacks::new(callback, get_current_locals(py)?));
        future_into_py(py, async move {
            let options: Options = decode(&options, "session settings")?;
            let engine = EmbedEngine::new(EngineConfig {
                runtime_handle: Some(get_runtime().handle().clone()),
                ..EngineConfig::default()
            })
            .map_err(native_error)?;
            let mut cfg =
                engine.session_config(workspace, EmbedModelSource::Transport(options.model));
            cfg.system_prompt = options.system;
            cfg.auto_start = true;
            cfg.wasm_agent = agent.map(|path| WasmAgentConfig {
                path,
                expected_sha256: None,
                limits: Default::default(),
            });
            cfg.initial_mode = options.mode;
            cfg.permissions = PermissionConfig {
                overrides: options.permissions,
                // Ask is settled by the application callback alone.
                review: false,
                ..PermissionConfig::default()
            };
            cfg.review_timeout_ms = options.permission_timeout_ms;
            if options.review {
                cfg.permission_reviewer = Some(callbacks.clone());
            }
            if options.audit {
                cfg.auditor = Some(callbacks.clone());
            }
            for definition in options.tools {
                cfg.external_tools.push(Arc::new(ExternalTool {
                    definition,
                    callbacks: callbacks.clone(),
                }));
            }
            let session = engine.open_session(cfg).await.map_err(native_error)?;
            Ok(Self {
                inner: Arc::new(session),
                engine: Arc::new(engine),
            })
        })
    }

    #[getter]
    fn id(&self) -> String {
        self.inner.session_id()
    }

    #[getter]
    fn agent_digest(&self) -> Option<String> {
        self.inner.wasm_agent_digest()
    }

    fn submit<'py>(&self, py: Python<'py>, input: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let input: SessionInput = decode(&input, "session input")?;
            let turn = session.submit(input).await.map_err(native_error)?;
            Ok(NativeTurn::new(turn))
        })
    }

    fn select_mode<'py>(&self, py: Python<'py>, mode: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            session.select_mode(mode).await.map_err(native_error)
        })
    }

    #[getter]
    fn audit_dropped_count(&self) -> u64 {
        self.inner.audit_dropped_count()
    }

    fn flush_audit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            session.flush_audit().await.map_err(native_error)
        })
    }

    fn close<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        let engine = self.engine.clone();
        future_into_py(py, async move {
            let result = session.close().await;
            let shutdown = engine.shutdown().await;
            result.and(shutdown).map_err(native_error)
        })
    }
}
