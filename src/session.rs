use crate::callback::{Callbacks, ExternalTool};
use crate::engine::{NativeEngine, default_engine};
use crate::multi_agent::{ManagedMultiSession, ManagedOpenArgs, TurnBackend};
use crate::turn::NativeTurn;
use crate::{decode, native_error};
use microcrab_embed::{
    AuthMode, CancellationToken, ControlGenerateRequest, DecisionConfig, DecisionModel,
    DecisionRequest, EmbedEngine, EmbedError, EmbedModelSource, EmbedSession, Model, ModelRoles,
    Permission, PermissionConfig, Protocol, SessionInput, SlashInvocation, ToolDefinition,
    TransportConfig, Travel, WasmAgentConfig, WasmAgentSource,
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
    session_id: Option<String>,
    #[serde(default)]
    owner: Option<String>,
    #[serde(default)]
    restore: bool,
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

enum SessionBackend {
    Embed(EmbedSession),
    Managed(ManagedMultiSession),
}

#[pyclass(module = "microcrab._core", frozen)]
pub(crate) struct NativeSession {
    inner: Arc<SessionBackend>,
    _engine: Arc<EmbedEngine>,
}

fn parse_agent_spec(
    path: Option<PathBuf>,
    bytes: Option<Vec<u8>>,
    sha256: Option<String>,
) -> Result<Option<WasmAgentConfig>, EmbedError> {
    match (path, bytes) {
        (Some(_), Some(_)) => Err(EmbedError::Config(
            "specify at most one of agent path or bytes".into(),
        )),
        (Some(p), None) => Ok(Some(WasmAgentConfig {
            source: WasmAgentSource::Path(p),
            expected_sha256: sha256,
            limits: Default::default(),
        })),
        (None, Some(b)) => Ok(Some(WasmAgentConfig {
            source: WasmAgentSource::Bytes(Arc::from(b)),
            expected_sha256: sha256,
            limits: Default::default(),
        })),
        (None, None) => Ok(None),
    }
}

type RawAgentArg = (Option<PathBuf>, Option<Vec<u8>>, Option<String>);

#[pymethods]
impl NativeSession {
    #[staticmethod]
    #[pyo3(signature = (options, callback, workspace, agent_path=None, agent_bytes=None, engine=None, host=None, storage=None, subagents=None))]
    #[allow(clippy::too_many_arguments)]
    fn open<'py>(
        py: Python<'py>,
        options: String,
        callback: Py<PyAny>,
        workspace: PathBuf,
        agent_path: Option<PathBuf>,
        agent_bytes: Option<Vec<u8>>,
        engine: Option<PyRef<'py, NativeEngine>>,
        host: Option<Py<PyAny>>,
        storage: Option<Py<PyAny>>,
        subagents: Option<Vec<RawAgentArg>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let locals = get_current_locals(py)?;
        let callbacks = Arc::new(Callbacks::new(callback, locals.clone()));
        let engine_arc = match engine {
            Some(eng) => eng.inner(),
            None => default_engine()?,
        };
        let resolved_host = match host {
            Some(carrier) => Some(crate::py_host::resolve_embed_host_config(
                py,
                carrier,
                locals.clone(),
            )?),
            None => None,
        };
        let options_decoded: Options = decode(&options, "session settings")?;
        let resolved_storage = match storage {
            Some(backend) => Some(crate::storage::resolve_storage_port(py, backend, locals)?),
            None => None,
        };

        future_into_py(py, async move {
            let options = options_decoded;
            let wasm_agent =
                parse_agent_spec(agent_path, agent_bytes, options.agent_sha256).map_err(native_error)?;
            let mut subagent_cfgs = Vec::new();
            if let Some(items) = subagents {
                for (sp, sb, ss) in items {
                    if let Some(cfg) = parse_agent_spec(sp, sb, ss).map_err(native_error)? {
                        subagent_cfgs.push(cfg);
                    }
                }
            }
            let main = build_generate_model(options.model).map_err(native_error)?;
            let roles = build_roles(options.roles).map_err(native_error)?;
            let owner = options.owner.unwrap_or_else(|| "local".into());
            let session_id = options
                .session_id
                .unwrap_or_else(|| format!("embed-{}", uuid::Uuid::new_v4()));
            if let Some(st) = &resolved_storage {
                st.ensure_session(&owner, &session_id, &session_id, None, options.restore)
                    .await
                    .map_err(native_error)?;
            }

            if subagent_cfgs.is_empty() {
                let storage_port = resolved_storage.map(|st| (st.port(), owner, options.restore));
                let mut cfg = match resolved_host {
                    Some((_, host_arc)) => {
                        engine_arc.session_config_with_host(host_arc, EmbedModelSource::Assembled(main))
                    }
                    None => engine_arc.session_config(workspace, EmbedModelSource::Assembled(main)),
                };
                cfg.session_id = session_id;
                cfg.storage_port = storage_port;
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
                let session = engine_arc.open_session(cfg).await.map_err(native_error)?;
                Ok(Self {
                    inner: Arc::new(SessionBackend::Embed(session)),
                    _engine: engine_arc,
                })
            } else {
                let storage_port = resolved_storage.map(|st| (st, owner, options.restore));
                let host_arc = match resolved_host {
                    Some((_, h)) => h,
                    None => crate::py_host::native_host_arc(workspace, None, None)?,
                };
                let mut external_tools: Vec<Arc<dyn microcrab_embed::EmbedExternalTool>> =
                    Vec::with_capacity(options.tools.len());
                for definition in options.tools {
                    external_tools.push(Arc::new(ExternalTool {
                        definition,
                        callbacks: callbacks.clone(),
                    }));
                }
                let managed = ManagedMultiSession::open(ManagedOpenArgs {
                    session_id,
                    host: host_arc,
                    main_model: main,
                    roles,
                    wasm_agent,
                    subagents: subagent_cfgs,
                    initial_mode: options.mode,
                    system_prompt: options.system,
                    permissions: PermissionConfig {
                        overrides: options.permissions,
                        review: options.action_review,
                        ..PermissionConfig::default()
                    },
                    permission_reviewer: options
                        .permission_callback
                        .then(|| callbacks.clone() as Arc<dyn microcrab_embed::EmbedPermissionReviewer>),
                    review_timeout_ms: options.permission_timeout_ms,
                    auditor: options
                        .audit
                        .then(|| callbacks.clone() as Arc<dyn microcrab_embed::EmbedAuditor>),
                    external_tools,
                    storage_port,
                    runtime_handle: get_runtime().handle().clone(),
                })
                .await
                .map_err(native_error)?;
                Ok(Self {
                    inner: Arc::new(SessionBackend::Managed(managed)),
                    _engine: engine_arc,
                })
            }
        })
    }

    #[getter]
    fn id(&self) -> String {
        match &*self.inner {
            SessionBackend::Embed(s) => s.session_id(),
            SessionBackend::Managed(s) => s.session_id(),
        }
    }

    #[getter]
    fn agent_digest(&self) -> Option<String> {
        match &*self.inner {
            SessionBackend::Embed(s) => s.wasm_agent_digest(),
            SessionBackend::Managed(s) => s.wasm_agent_digest(),
        }
    }

    fn replace_model_roles(&self, roles: String) -> PyResult<()> {
        let wire: RolesWire = decode(&roles, "model roles")?;
        let built = build_roles(wire).map_err(native_error)?;
        match &*self.inner {
            SessionBackend::Embed(s) => s.replace_model_roles(built),
            SessionBackend::Managed(s) => s.replace_model_roles(built),
        }
        .map_err(native_error)
    }

    fn submit<'py>(&self, py: Python<'py>, input: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let input: SessionInput = decode(&input, "session input")?;
            let turn = match &*session {
                SessionBackend::Embed(s) => TurnBackend::Embed(s.submit(input).await.map_err(native_error)?),
                SessionBackend::Managed(s) => TurnBackend::Managed(s.submit(input).await.map_err(native_error)?),
            };
            Ok(NativeTurn::new(turn))
        })
    }

    fn list_slash_commands<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let cancel = CancellationToken::new();
            let _guard = cancel.clone().drop_guard();
            let specs = match &*session {
                SessionBackend::Embed(s) => s.list_slash_commands(cancel).await,
                SessionBackend::Managed(s) => s.list_slash_commands(cancel).await,
            }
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
            let turn = match &*session {
                SessionBackend::Embed(s) => TurnBackend::Embed(
                    s.execute_slash_batch(wire.commands, wire.user_input, CancellationToken::new())
                        .await
                        .map_err(native_error)?,
                ),
                SessionBackend::Managed(s) => TurnBackend::Managed(
                    s.execute_slash_batch(wire.commands, wire.user_input, CancellationToken::new())
                        .await
                        .map_err(native_error)?,
                ),
            };
            Ok(NativeTurn::new(turn))
        })
    }

    fn generate<'py>(&self, py: Python<'py>, request: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let request: ControlGenerateRequest = decode(&request, "generate request")?;
            let cancel = CancellationToken::new();
            let _guard = cancel.clone().drop_guard();
            let response = match &*session {
                SessionBackend::Embed(s) => s.generate(request, cancel).await,
                SessionBackend::Managed(s) => s.generate(request, cancel).await,
            }
            .map_err(native_error)?;
            encode(&response)
        })
    }

    fn decision<'py>(&self, py: Python<'py>, request: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let request: DecisionRequest = decode(&request, "decision request")?;
            let cancel = CancellationToken::new();
            let _guard = cancel.clone().drop_guard();
            let response = match &*session {
                SessionBackend::Embed(s) => s.decision(request, cancel).await,
                SessionBackend::Managed(s) => s.decision(request, cancel).await,
            }
            .map_err(native_error)?;
            encode(&response)
        })
    }

    fn checkpoint<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            match &*session {
                SessionBackend::Embed(s) => s.checkpoint().await,
                SessionBackend::Managed(s) => s.checkpoint().await,
            }
            .map_err(native_error)
        })
    }

    fn travel<'py>(&self, py: Python<'py>, via: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            let via: Travel = decode(&via, "travel target")?;
            match &*session {
                SessionBackend::Embed(s) => s.travel(via).await,
                SessionBackend::Managed(s) => s.travel(via).await,
            }
            .map_err(native_error)
        })
    }

    fn select_mode<'py>(&self, py: Python<'py>, mode: String) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            match &*session {
                SessionBackend::Embed(s) => s.select_mode(mode).await,
                SessionBackend::Managed(s) => s.select_mode(mode).await,
            }
            .map_err(native_error)
        })
    }

    #[getter]
    fn audit_dropped_count(&self) -> u64 {
        match &*self.inner {
            SessionBackend::Embed(s) => s.audit_dropped_count(),
            SessionBackend::Managed(s) => s.audit_dropped_count(),
        }
    }

    fn flush_audit<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            match &*session {
                SessionBackend::Embed(s) => s.flush_audit().await,
                SessionBackend::Managed(s) => s.flush_audit().await,
            }
            .map_err(native_error)
        })
    }

    fn close<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let session = self.inner.clone();
        future_into_py(py, async move {
            match &*session {
                SessionBackend::Embed(s) => s.close().await,
                SessionBackend::Managed(s) => s.close().await,
            }
            .map_err(native_error)
        })
    }
}
