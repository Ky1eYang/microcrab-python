use crate::callback::{Callbacks, ExternalTool};
use crate::turn::NativeTurn;
use crate::{decode, native_error};
use microcrab_embed::{
    AuthMode, CancellationToken, ControlGenerateRequest, DecisionConfig, DecisionModel,
    DecisionRequest, EmbedEngine, EmbedError, EmbedModelSource, EmbedSession, EngineConfig, Model,
    ModelRoles, Permission, PermissionConfig, Protocol, SessionInput, SlashInvocation,
    ToolDefinition, TransportConfig, Travel, WasmAgentConfig, WasmAgentSource,
};
use microcrab_generate_transport::OpenAiCompatibleRequestOptions;
use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::{future_into_py, get_current_locals, get_runtime};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

fn default_generate_timeout_ms() -> u64 {
    60_000
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GenerateModelWire {
    endpoint: String,
    model: String,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    protocol: Option<Protocol>,
    #[serde(default)]
    auth: AuthMode,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default = "default_generate_timeout_ms")]
    timeout_ms: u64,
    #[serde(default)]
    max_request_bytes: Option<u64>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    max_output_tokens: Option<u32>,
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum DecisionRoleWire {
    Native { config: DecisionConfig },
    Generate { model: GenerateModelWire },
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RolesWire {
    #[serde(default)]
    functional_generate: Option<GenerateModelWire>,
    #[serde(default)]
    delegate_generate: Option<GenerateModelWire>,
    #[serde(default)]
    functional_decision: Option<DecisionRoleWire>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SlashBatchWire {
    commands: Vec<SlashInvocation>,
    #[serde(default)]
    user_input: Option<SessionInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Options {
    model: GenerateModelWire,
    #[serde(default)]
    roles: RolesWire,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    system: Option<String>,
    #[serde(default)]
    agent_sha256: Option<String>,
    tools: Vec<ToolDefinition>,
    permissions: Vec<Permission>,
    permission_timeout_ms: u64,
    permission_callback: bool,
    #[serde(default)]
    action_review: bool,
    audit: bool,
}

fn build_generate_model(
    wire: GenerateModelWire,
) -> Result<Model<dyn microcrab_generate_transport::Client>, EmbedError> {
    let config = TransportConfig {
        auth: wire.auth,
        protocol: wire.protocol.unwrap_or(Protocol::OpenaiCompatible),
        endpoint: wire.endpoint,
        model: wire.model,
        api_key: wire.api_key,
        timeout_ms: wire.timeout_ms,
        max_request_bytes: wire.max_request_bytes,
        headers: wire.headers,
    };
    let options = OpenAiCompatibleRequestOptions {
        reasoning_effort: wire.reasoning_effort,
    };
    let model = Model::generate(config, options).map_err(EmbedError::from)?;
    Ok(model
        .with_max_output_tokens(wire.max_output_tokens)
        .into_generate())
}

fn build_roles(wire: RolesWire) -> Result<ModelRoles, EmbedError> {
    let functional_generate = wire
        .functional_generate
        .map(build_generate_model)
        .transpose()?;
    let delegate_generate = wire
        .delegate_generate
        .map(build_generate_model)
        .transpose()?;
    let functional_decision = match wire.functional_decision {
        Some(DecisionRoleWire::Native { config }) => Some(DecisionModel::Native(
            Model::decision(config).map_err(EmbedError::from)?,
        )),
        Some(DecisionRoleWire::Generate { model }) => {
            Some(DecisionModel::Generate(build_generate_model(model)?))
        }
        None => None,
    };
    Ok(ModelRoles {
        functional_generate,
        delegate_generate,
        functional_decision,
    })
}

fn encode<T: Serialize>(value: &T) -> PyResult<String> {
    serde_json::to_string(value).map_err(|err| native_error(EmbedError::from(err)))
}

#[pyclass(module = "microcrab._core", frozen)]
pub(crate) struct NativeSession {
    inner: Arc<EmbedSession>,
    engine: Arc<EmbedEngine>,
}

#[pymethods]
impl NativeSession {
    #[staticmethod]
    #[pyo3(signature = (options, callback, workspace, agent_path=None, agent_bytes=None))]
    fn open<'py>(
        py: Python<'py>,
        options: String,
        callback: Py<PyAny>,
        workspace: PathBuf,
        agent_path: Option<PathBuf>,
        agent_bytes: Option<Vec<u8>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let callbacks = Arc::new(Callbacks::new(callback, get_current_locals(py)?));
        future_into_py(py, async move {
            let options: Options = decode(&options, "session settings")?;
            let wasm_agent = match (agent_path, agent_bytes) {
                (Some(_), Some(_)) => {
                    return Err(native_error(EmbedError::Config(
                        "specify at most one of agent path or bytes".into(),
                    )));
                }
                (Some(path), None) => Some(WasmAgentConfig {
                    source: WasmAgentSource::Path(path),
                    expected_sha256: options.agent_sha256,
                    limits: Default::default(),
                }),
                (None, Some(bytes)) => Some(WasmAgentConfig {
                    source: WasmAgentSource::Bytes(Arc::from(bytes)),
                    expected_sha256: options.agent_sha256,
                    limits: Default::default(),
                }),
                (None, None) => None,
            };
            let main = build_generate_model(options.model).map_err(native_error)?;
            let roles = build_roles(options.roles).map_err(native_error)?;
            let engine = EmbedEngine::new(EngineConfig {
                runtime_handle: Some(get_runtime().handle().clone()),
                ..EngineConfig::default()
            })
            .map_err(native_error)?;
            let mut cfg =
                engine.session_config(workspace, EmbedModelSource::Assembled(main));
            cfg.roles = roles;
            cfg.system_prompt = options.system;
            cfg.auto_start = true;
            cfg.wasm_agent = wasm_agent;
            cfg.initial_mode = options.mode;
            cfg.permissions = PermissionConfig {
                overrides: options.permissions,
                review: options.action_review,
                ..PermissionConfig::default()
            };
            cfg.review_timeout_ms = options.permission_timeout_ms;
            if options.permission_callback {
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

    fn replace_model_roles(&self, roles: String) -> PyResult<()> {
        let wire: RolesWire = decode(&roles, "model roles")?;
        let built = build_roles(wire).map_err(native_error)?;
        self.inner.replace_model_roles(built).map_err(native_error)
    }

    fn submit<'py>(&self, py: Python<'py>, input: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let input: SessionInput = decode(&input, "session input")?;
            let turn = session.submit(input).await.map_err(native_error)?;
            Ok(NativeTurn::new(turn))
        })
    }

    fn list_slash_commands<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let cancel = CancellationToken::new();
            let _guard = cancel.clone().drop_guard();
            let specs = session
                .list_slash_commands(cancel)
                .await
                .map_err(native_error)?;
            encode(&specs)
        })
    }

    fn execute_slash_batch<'py>(
        &self,
        py: Python<'py>,
        batch: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let wire: SlashBatchWire = decode(&batch, "slash batch")?;
            let turn = session
                .execute_slash_batch(wire.commands, wire.user_input, CancellationToken::new())
                .await
                .map_err(native_error)?;
            Ok(NativeTurn::new(turn))
        })
    }

    fn generate<'py>(&self, py: Python<'py>, request: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let request: ControlGenerateRequest = decode(&request, "generate request")?;
            let cancel = CancellationToken::new();
            let _guard = cancel.clone().drop_guard();
            let response = session.generate(request, cancel).await.map_err(native_error)?;
            encode(&response)
        })
    }

    fn decision<'py>(&self, py: Python<'py>, request: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let request: DecisionRequest = decode(&request, "decision request")?;
            let cancel = CancellationToken::new();
            let _guard = cancel.clone().drop_guard();
            let response = session.decision(request, cancel).await.map_err(native_error)?;
            encode(&response)
        })
    }

    fn checkpoint<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            session.checkpoint().await.map_err(native_error)
        })
    }

    fn travel<'py>(&self, py: Python<'py>, via: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let via: Travel = decode(&via, "travel target")?;
            session.travel(via).await.map_err(native_error)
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
