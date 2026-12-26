//! Multi-WASM subagent pool (`ChildFactory` + `OwnedDelegateExecutor`) over shared `Host` & `RuntimeStoragePort`.
use async_trait::async_trait;
use microcrab_agent_types::AgentInfo;
use microcrab_auditor::{Auditor, NoopAuditor};
use microcrab_embed::{
    CancellationToken, ControlGenerateRequest, ControlGenerateResponse, DecisionRequest,
    DecisionResponse, EmbedAuditorBridge, EmbedAuditorConfig, EmbedError, EmbedEvent,
    EmbedExternalTool, EmbedTurn, Model, ModelRoles, PermissionConfig, SessionInput,
    SlashCommandSpec, SlashInvocation, Travel, WasmAgentConfig, WasmAgentSource, WasmLimits,
};
use microcrab_generate_transport::Client;
use microcrab_host_api::Host;
use microcrab_permission::Permission;
use microcrab_protocol::Usage;
use microcrab_session::runtime::execution::process::ProcessControl;
use microcrab_session::runtime::tool::Tool;
use microcrab_session::runtime::wasm::{ResolveBootstrap, WasmAgent, static_catalog};
use microcrab_session::runtime::{BuiltinTool, Runtime, ToolRegistration, builtin_tools};
use microcrab_session::{
    ChildFactory, ChildSession, Children, DelegateUsage, Error as SessionError, Journal,
    OwnedDelegateExecutor, Session, SessionStream, SettlementGuard, TravelOutcome, TravelPlan,
};
use crate::storage::ResolvedStorage;
use microcrab_storage::CreatorJournal;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use uuid::Uuid;

static NEXT_TURN_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn read_wasm_source(
    cfg: &WasmAgentConfig,
) -> Result<(Arc<[u8]>, String, String), EmbedError> {
    let (bytes, digest, label) = match &cfg.source {
        WasmAgentSource::Bytes(raw) => {
            let digest = format!("{:x}", Sha256::digest(&raw[..]));
            (Arc::clone(raw), digest, "in-memory WASM bytes".to_owned())
        }
        WasmAgentSource::Path(path) => {
            let (raw, digest) = read_bounded_wasm(path, cfg.limits.max_component_bytes)?;
            (Arc::from(raw), digest, path.display().to_string())
        }
    };
    if let Some(expected) = &cfg.expected_sha256 {
        let normalized = expected.trim().to_ascii_lowercase();
        if normalized != digest {
            return Err(EmbedError::Wasm(format!(
                "WASM SHA-256 mismatch for {label}: expected {normalized}, got {digest}",
            )));
        }
    }
    Ok((bytes, digest, label))
}

fn read_bounded_wasm(path: &Path, max_component_bytes: usize) -> Result<(Vec<u8>, String), EmbedError> {
    let mut bytes = Vec::new();
    let limit = (max_component_bytes as u64).saturating_add(1);
    File::open(path)?.take(limit).read_to_end(&mut bytes)?;
    let digest = format!("{:x}", Sha256::digest(&bytes));
    Ok((bytes, digest))
}

struct SubagentEntry {
    bytes: Arc<[u8]>,
    limits: WasmLimits,
    info: AgentInfo,
}

struct ZeroUsage;

impl DelegateUsage for ZeroUsage {
    fn total(&self) -> Usage {
        Usage::default()
    }
}

struct WasmChildFactory {
    parent_id: String,
    seq: AtomicUsize,
    parent_binding: Option<microcrab_session::runtime::wasm::AgentLifecycle>,
    parent_catalog: Vec<AgentInfo>,
    parent_permissions: Arc<microcrab_session::policy::PermissionController>,
    entries: BTreeMap<String, SubagentEntry>,
    host: Arc<dyn Host>,
    child_model: Model<dyn Client>,
    roles: ModelRoles,
    permission_reviewer: Option<Arc<dyn microcrab_embed::EmbedPermissionReviewer>>,
    review_timeout: Duration,
    storage: Option<(ResolvedStorage, String)>,
}

enum ResolvedChildSource<'a> {
    ParentComponent(&'a AgentInfo, &'a microcrab_session::runtime::wasm::AgentLifecycle),
    ExternalComponent(&'a SubagentEntry),
}

impl WasmChildFactory {
    fn resolve_target(
        &self,
        target: &str,
    ) -> Result<(ResolvedChildSource<'_>, Option<String>), SessionError> {
        if let Some(binding) = &self.parent_binding
            && let Some(info) = self.parent_catalog.iter().find(|a| a.name == target)
        {
            return Ok((ResolvedChildSource::ParentComponent(info, binding), None));
        }
        if let Some(entry) = self.entries.get(target) {
            return Ok((ResolvedChildSource::ExternalComponent(entry), None));
        }
        let mut matched: Vec<(ResolvedChildSource<'_>, String)> = Vec::new();
        if let Some(binding) = &self.parent_binding {
            for info in &self.parent_catalog {
                if info.modes.iter().any(|m| {
                    m.name == target
                        && matches!(
                            m.role,
                            microcrab_agent_types::AgentRole::SubAgent
                                | microcrab_agent_types::AgentRole::Both
                        )
                }) {
                    matched.push((
                        ResolvedChildSource::ParentComponent(info, binding),
                        target.to_owned(),
                    ));
                }
            }
        }
        for entry in self.entries.values() {
            if entry.info.modes.iter().any(|m| m.name == target) {
                matched.push((
                    ResolvedChildSource::ExternalComponent(entry),
                    target.to_owned(),
                ));
            }
        }
        match matched.len() {
            1 => {
                let (source, mode) = matched.pop().expect("len checked as 1");
                Ok((source, Some(mode)))
            }
            0 => Err(SessionError::Config(
                format!("unknown subagent target '{target}'").into(),
            )),
            _ => Err(SessionError::Config(
                format!("ambiguous subagent mode target '{target}'; specify canonical agent name")
                    .into(),
            )),
        }
    }
}

#[async_trait]
impl ChildFactory for WasmChildFactory {
    async fn create(
        &self,
        _caller_mode: Option<&str>,
        target: &str,
        requested_mode: Option<&str>,
        _context_mode: &str,
        parent_processes: Arc<dyn ProcessControl>,
    ) -> Result<ChildSession, SessionError> {
        let (source, resolved_mode) = self.resolve_target(target)?;
        let info = match &source {
            ResolvedChildSource::ParentComponent(info, _) => *info,
            ResolvedChildSource::ExternalComponent(entry) => &entry.info,
        };
        let agent_name = info.name.clone();
        let selected_mode = requested_mode
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or(resolved_mode)
            .or_else(|| {
                info.modes
                    .iter()
                    .find(|m| {
                        matches!(
                            m.role,
                            microcrab_agent_types::AgentRole::SubAgent
                                | microcrab_agent_types::AgentRole::Both
                        )
                    })
                    .or_else(|| info.modes.first())
                    .map(|m| m.name.clone())
            })
            .ok_or_else(|| SessionError::config("subagent has no selectable modes"))?;

        let host = Arc::clone(&self.host);
        let load_name = agent_name.clone();
        let load_mode = selected_mode.clone();
        let agent = match source {
            ResolvedChildSource::ParentComponent(_, binding) => {
                let binding = binding.clone();
                tokio::task::spawn_blocking(move || {
                    binding.resolve_selected(host, &load_name, &load_mode, None)
                })
                .await
                .map_err(|_| SessionError::tool("child Agent resolution worker stopped unexpectedly"))??
            }
            ResolvedChildSource::ExternalComponent(entry) => {
                let bytes = Arc::clone(&entry.bytes);
                let limits = entry.limits.clone();
                tokio::task::spawn_blocking(move || {
                    WasmAgent::load_selected(&bytes, limits, host, &load_name, &load_mode)
                })
                .await
                .map_err(|_| SessionError::tool("child Agent resolution worker stopped unexpectedly"))??
            }
        };
        let resolved_agent = agent
            .agents()
            .iter()
            .find(|a| a.name == agent_name)
            .cloned()
            .ok_or_else(|| {
                SessionError::config("resolved child component missing selected Agent metadata")
            })?;

        let mut registrations: Vec<ToolRegistration> = builtin_tools()
            .into_iter()
            .filter(|reg| !matches!(reg, ToolRegistration::Builtin(BuiltinTool::Delegate)))
            .collect();
        for tool in agent.tools() {
            registrations.push(ToolRegistration::Wasm(tool));
        }

        let permission = Arc::new(crate::callback::DirectPermissionAdapter::new(
            self.permission_reviewer.clone(),
            self.review_timeout,
        ));
        let runtime = Runtime::new(registrations, permission)?
            .with_agent_binding(agent.lifecycle())?;
        let parent_snapshot = self
            .parent_permissions
            .snapshot()
            .map_err(|e| SessionError::config_with_private(e.public_reason(), e.to_string()))?;

        let idx = self.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let child_id = format!("{}:sub:{idx}", self.parent_id);

        let mut builder = Session::builder_arc(self.child_model.client(), runtime)
            .main_max_output_tokens(self.child_model.max_output_tokens())
            .model_roles(self.roles.clone())
            .session_id(child_id.clone())
            .is_main(false)
            .agent(resolved_agent)
            .permissions(parent_snapshot.config)
            .permission_parent(Arc::clone(&self.parent_permissions))
            .host(Arc::clone(&self.host))
            .processes_parent(parent_processes);
        if let Some(identity) = self.child_model.identity().cloned() {
            builder = builder.main_identity(identity);
        }
        if let Some((st, owner)) = &self.storage {
            st.ensure_session(
                owner,
                &self.parent_id,
                &child_id,
                Some(self.parent_id.clone()),
                false,
            )
            .await
            .map_err(|err| SessionError::Config(err.to_string().into()))?;
            let (journal, _) = CreatorJournal::open(st.port(), owner.clone(), child_id.clone(), false)
                .await
                .map_err(|err| SessionError::Config(err.to_string().into()))?;
            builder = builder.journal_arc(Arc::new(journal));
        }

        let session = builder.build()?;
        Ok(ChildSession {
            id: child_id,
            session,
            mode: selected_mode,
            ledger: Arc::new(ZeroUsage),
            auditor: Arc::new(NoopAuditor),
        })
    }
}

struct ActiveTurnSlot {
    active: Arc<Mutex<Option<(u64, CancellationToken)>>>,
    turn_id: u64,
}

impl ActiveTurnSlot {
    fn clear(&self) {
        let mut guard = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((current_id, _)) = guard.as_ref()
            && *current_id == self.turn_id
        {
            *guard = None;
        }
    }
}

impl Drop for ActiveTurnSlot {
    fn drop(&mut self) {
        self.clear();
    }
}

pub(crate) struct ManagedTurn {
    stream: SessionStream,
    cancel: CancellationToken,
    guard: Option<ActiveTurnSlot>,
    settlement: Option<SettlementGuard>,
}

impl ManagedTurn {
    pub(crate) fn cancel(&self) {
        self.cancel.cancel();
    }

    fn release_ownership(&mut self) {
        drop(self.settlement.take());
        drop(self.guard.take());
    }

    pub(crate) async fn next(&mut self) -> Option<Result<EmbedEvent, EmbedError>> {
        let next = self
            .stream
            .recv()
            .await
            .map(|res| res.map(EmbedEvent::from).map_err(EmbedError::from));
        if next.is_none() || matches!(next, Some(Err(_)) | Some(Ok(EmbedEvent::Finished { .. }))) {
            self.release_ownership();
        }
        next
    }
}

impl Drop for ManagedTurn {
    fn drop(&mut self) {
        self.release_ownership();
    }
}

pub(crate) enum TurnBackend {
    Embed(EmbedTurn),
    Managed(ManagedTurn),
}

impl TurnBackend {
    pub(crate) fn cancel(&self) {
        match self {
            Self::Embed(turn) => turn.cancel(),
            Self::Managed(turn) => turn.cancel(),
        }
    }

    pub(crate) async fn next(&mut self) -> Option<Result<EmbedEvent, EmbedError>> {
        match self {
            Self::Embed(turn) => turn.next().await,
            Self::Managed(turn) => turn.next().await,
        }
    }
}

pub(crate) struct ManagedMultiSession {
    session_id: String,
    session: Session,
    journal: Arc<CreatorJournal>,
    auditor_bridge: Option<Arc<EmbedAuditorBridge>>,
    external_tools: Vec<Arc<dyn Tool>>,
    wasm_agent_digest: Option<String>,
    active_turn: Arc<Mutex<Option<(u64, CancellationToken)>>>,
    closed: AtomicBool,
}

pub(crate) struct ManagedOpenArgs {
    pub(crate) session_id: String,
    pub(crate) host: Arc<dyn Host>,
    pub(crate) main_model: Model<dyn Client>,
    pub(crate) roles: ModelRoles,
    pub(crate) wasm_agent: Option<WasmAgentConfig>,
    pub(crate) subagents: Vec<WasmAgentConfig>,
    pub(crate) initial_mode: Option<String>,
    pub(crate) system_prompt: Option<String>,
    pub(crate) permissions: PermissionConfig,
    pub(crate) permission_reviewer: Option<Arc<dyn microcrab_embed::EmbedPermissionReviewer>>,
    pub(crate) review_timeout_ms: u64,
    pub(crate) auditor: Option<Arc<dyn microcrab_embed::EmbedAuditor>>,
    pub(crate) external_tools: Vec<Arc<dyn EmbedExternalTool>>,
    pub(crate) storage_port: Option<(ResolvedStorage, String, bool)>,
    pub(crate) runtime_handle: tokio::runtime::Handle,
}

impl ManagedMultiSession {
    pub(crate) async fn open(args: ManagedOpenArgs) -> Result<Self, EmbedError> {
        let session_id = args.session_id;
        if session_id.trim().is_empty() {
            return Err(EmbedError::Config("session_id must not be empty".into()));
        }

        let storage_for_children = args
            .storage_port
            .as_ref()
            .map(|(st, owner, _)| (st.clone(), owner.clone()));
        let (journal, recover) = match args.storage_port {
            Some((st, owner, restore)) => {
                CreatorJournal::open(st.port(), owner, session_id.clone(), restore)
                    .await
                    .map_err(EmbedError::from)?
            }
            None => CreatorJournal::ephemeral(&session_id)
                .await
                .map_err(EmbedError::from)?,
        };
        let journal = Arc::new(journal);

        let mut registrations: Vec<ToolRegistration> = builtin_tools().into_iter().collect();
        let mut loaded_agent_info: Option<AgentInfo> = None;
        let mut agent_binding = None;
        let mut wasm_agent_digest = None;
        let mut catalog: Vec<AgentInfo> = Vec::new();

        if let Some(wasm_cfg) = &args.wasm_agent {
            let (bytes, digest, _) = read_wasm_source(wasm_cfg)?;
            let limits = wasm_cfg.limits.clone();
            let agent = if let Some(saved) = &recover {
                let bootstrap = ResolveBootstrap::from_recover(saved)?;
                WasmAgent::load_restored(
                    &bytes,
                    limits,
                    Arc::clone(&args.host),
                    bootstrap.agent(),
                    bootstrap.mode(),
                    &bootstrap,
                )?
            } else if let Some(mode) = &args.initial_mode {
                let cat = static_catalog(&bytes, limits.clone())?;
                let [identity] = cat.agents() else {
                    return Err(EmbedError::Config(
                        "Main WASM component must export a single Agent identity".into(),
                    ));
                };
                WasmAgent::load_selected(
                    &bytes,
                    limits,
                    Arc::clone(&args.host),
                    &identity.name,
                    mode,
                )?
            } else {
                WasmAgent::load(&bytes, limits, Arc::clone(&args.host))?
            };
            if let Some(info) = agent.agents().first().cloned() {
                loaded_agent_info = Some(info);
            }
            catalog.extend(agent.selection_catalog());
            agent_binding = Some(agent.lifecycle());
            for tool in agent.tools() {
                registrations.push(ToolRegistration::Wasm(tool));
            }
            wasm_agent_digest = Some(digest);
        }
        let parent_catalog = catalog.clone();

        let mut entries: BTreeMap<String, SubagentEntry> = BTreeMap::new();
        for sub_cfg in &args.subagents {
            let (bytes, _, _) = read_wasm_source(sub_cfg)?;
            let cat = static_catalog(&bytes, sub_cfg.limits.clone())?;
            for agent in cat.agents() {
                let name = agent.name.clone();
                if catalog.iter().any(|c| c.name == name) || entries.contains_key(&name) {
                    return Err(EmbedError::Config(format!(
                        "duplicate agent identity '{name}' in subagents catalog"
                    )));
                }
                let mut merged_info: Option<AgentInfo> = None;
                let mut resolved_modes: Vec<microcrab_agent_types::AgentMode> =
                    Vec::with_capacity(agent.modes.len());
                for m in &agent.modes {
                    let loaded = if agent.modes.len() == 1 {
                        WasmAgent::load(&bytes, sub_cfg.limits.clone(), Arc::clone(&args.host))?
                    } else {
                        WasmAgent::load_selected(
                            &bytes,
                            sub_cfg.limits.clone(),
                            Arc::clone(&args.host),
                            &name,
                            &m.name,
                        )?
                    };
                    let resolved = loaded.agents().first().cloned().ok_or_else(|| {
                        EmbedError::Wasm(format!(
                            "subagent '{name}' mode '{}' exported no Agent metadata",
                            m.name
                        ))
                    })?;
                    if let Some(rm) = resolved.modes.iter().find(|rm| rm.name == m.name).cloned() {
                        resolved_modes.push(rm);
                    }
                    if merged_info.is_none() {
                        merged_info = Some(resolved);
                    }
                }
                let mut info = merged_info.ok_or_else(|| {
                    EmbedError::Config(format!("subagent '{name}' declared no modes"))
                })?;
                info.modes = resolved_modes;
                catalog.push(info.clone());
                entries.insert(
                    name,
                    SubagentEntry {
                        bytes: Arc::clone(&bytes),
                        limits: sub_cfg.limits.clone(),
                        info,
                    },
                );
            }
        }

        let mut external_tools: Vec<Arc<dyn Tool>> = Vec::with_capacity(args.external_tools.len());
        for ext in args.external_tools {
            let adapted = Arc::new(DirectExternalToolAdapter { inner: ext });
            registrations.push(ToolRegistration::External(Arc::clone(&adapted) as Arc<dyn Tool>));
            external_tools.push(adapted);
        }

        let review_timeout = Duration::from_millis(args.review_timeout_ms.max(1));
        let child_model = args
            .roles
            .delegate_generate
            .clone()
            .unwrap_or_else(|| args.main_model.clone());
        let permission_adapter = Arc::new(crate::callback::DirectPermissionAdapter::new(
            args.permission_reviewer.clone(),
            review_timeout,
        ));
        let runtime = Runtime::new(registrations, permission_adapter)?;
        let parent_binding_for_factory = agent_binding.clone();
        let runtime = match agent_binding {
            Some(binding) => runtime.with_agent_binding(binding)?,
            None => runtime,
        };
        let parent_permissions = runtime.permission_controller();

        let factory = Arc::new(WasmChildFactory {
            parent_id: session_id.clone(),
            seq: AtomicUsize::new(0),
            parent_binding: parent_binding_for_factory,
            parent_catalog,
            parent_permissions,
            entries,
            host: Arc::clone(&args.host),
            child_model,
            roles: args.roles.clone(),
            permission_reviewer: args.permission_reviewer,
            review_timeout,
            storage: storage_for_children,
        });
        let executor = Arc::new(OwnedDelegateExecutor::new(Children::default(), factory));
        let runtime = runtime.with_delegate_executor(executor);

        let auditor_bridge = args
            .auditor
            .map(|auditor| EmbedAuditorBridge::new(auditor, EmbedAuditorConfig::default(), args.runtime_handle));

        let mut builder = Session::builder_arc(args.main_model.client(), runtime)
            .main_max_output_tokens(args.main_model.max_output_tokens())
            .model_roles(args.roles)
            .session_id(session_id.clone())
            .host(args.host)
            .permissions(args.permissions)
            .journal_arc(Arc::clone(&journal) as Arc<dyn Journal>)
            .catalog(catalog)
            .is_main(true);
        if let Some(identity) = args.main_model.identity().cloned() {
            builder = builder.main_identity(identity);
        }
        if let Some(agent) = loaded_agent_info {
            builder = builder.agent(agent);
        }
        if let Some(system_prompt) = args.system_prompt {
            builder = builder.system(system_prompt);
        }
        if let Some(bridge) = &auditor_bridge {
            builder = builder.auditor(Arc::clone(bridge));
        }

        let session = match recover {
            Some(saved) => Session::restore(builder, saved).await?,
            None => builder.build()?,
        };

        let managed = Self {
            session_id,
            session,
            journal,
            auditor_bridge,
            external_tools,
            wasm_agent_digest,
            active_turn: Arc::new(Mutex::new(None)),
            closed: AtomicBool::new(false),
        };
        if let Err(err) = managed.session.start().await {
            let _ = managed.close().await;
            return Err(EmbedError::from(err));
        }
        if args.wasm_agent.is_none()
            && let Some(mode) = args.initial_mode
            && let Err(err) = managed.session.select_mode(mode).await
        {
            let _ = managed.close().await;
            return Err(EmbedError::from(err));
        }
        Ok(managed)
    }

    pub(crate) fn session_id(&self) -> String {
        self.session_id.clone()
    }

    pub(crate) fn wasm_agent_digest(&self) -> Option<String> {
        self.wasm_agent_digest.clone()
    }

    pub(crate) fn replace_model_roles(&self, roles: ModelRoles) -> Result<(), EmbedError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(EmbedError::Closed);
        }
        self.session
            .replace_model_roles(roles)
            .map_err(EmbedError::from)
    }

    pub(crate) async fn submit(&self, input: SessionInput) -> Result<ManagedTurn, EmbedError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(EmbedError::Closed);
        }
        let cancel = CancellationToken::new();
        let turn_id = NEXT_TURN_ID.fetch_add(1, Ordering::Relaxed);
        {
            let mut active = self.active_turn.lock().unwrap_or_else(|e| e.into_inner());
            if active.is_some() {
                return Err(EmbedError::Session("a turn is already active".into()));
            }
            *active = Some((turn_id, cancel.clone()));
        }
        let guard = ActiveTurnSlot {
            active: Arc::clone(&self.active_turn),
            turn_id,
        };
        let stream = self
            .session
            .stream_with_cancellation(input, cancel.clone())
            .await?;
        Ok(ManagedTurn {
            stream,
            cancel,
            guard: Some(guard),
            settlement: None,
        })
    }

    pub(crate) async fn list_slash_commands(
        &self,
        cancel: CancellationToken,
    ) -> Result<Vec<SlashCommandSpec>, EmbedError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(EmbedError::Closed);
        }
        self.session
            .list_slash_commands_with_cancellation(cancel)
            .await
            .map_err(EmbedError::from)
    }

    pub(crate) async fn execute_slash_batch(
        &self,
        commands: Vec<SlashInvocation>,
        user_input: Option<SessionInput>,
        cancel: CancellationToken,
    ) -> Result<ManagedTurn, EmbedError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(EmbedError::Closed);
        }
        let turn_id = NEXT_TURN_ID.fetch_add(1, Ordering::Relaxed);
        let guard = {
            let mut active = self.active_turn.lock().unwrap_or_else(|e| e.into_inner());
            if active.is_none() {
                *active = Some((turn_id, cancel.clone()));
                Some(ActiveTurnSlot {
                    active: Arc::clone(&self.active_turn),
                    turn_id,
                })
            } else {
                None
            }
        };
        let (stream, settlement) = self
            .session
            .stream_agent_slash_batch_with_settlement(commands, user_input, None, cancel.clone())
            .await?;
        let guard = settlement.holds_reservation().then(|| {
            guard.unwrap_or_else(|| {
                *self.active_turn.lock().unwrap_or_else(|e| e.into_inner()) =
                    Some((turn_id, cancel.clone()));
                ActiveTurnSlot {
                    active: Arc::clone(&self.active_turn),
                    turn_id,
                }
            })
        });
        Ok(ManagedTurn {
            stream,
            cancel,
            guard,
            settlement: Some(settlement),
        })
    }

    pub(crate) async fn generate(
        &self,
        request: ControlGenerateRequest,
        cancel: CancellationToken,
    ) -> Result<ControlGenerateResponse, EmbedError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(EmbedError::Closed);
        }
        let prepared = self.session.prepare_generate(request)?;
        self.session
            .execute_prepared_generate(prepared, cancel)
            .await
            .map_err(EmbedError::from)
    }

    pub(crate) async fn decision(
        &self,
        request: DecisionRequest,
        cancel: CancellationToken,
    ) -> Result<DecisionResponse, EmbedError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(EmbedError::Closed);
        }
        let prepared = self.session.prepare_decision()?;
        self.session
            .execute_prepared_decision(prepared, &request, cancel)
            .await
            .map_err(EmbedError::from)
    }

    pub(crate) async fn checkpoint(&self) -> Result<(), EmbedError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(EmbedError::Closed);
        }
        let recover = self.session.checkpoint().await?;
        self.journal.commit(recover).await?;
        Ok(())
    }

    pub(crate) async fn travel(&self, via: Travel) -> Result<(), EmbedError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(EmbedError::Closed);
        }
        let plan = self.journal.prepare_travel_plan(via).await?;
        let session_plan = TravelPlan {
            operation_id: Uuid::new_v4().to_string(),
            recover: plan.recover,
            direction: plan.direction,
            expected_head: plan.expected.checkpoint_id,
            target_head: plan.target.checkpoint_id,
            mutations: plan.mutations,
            crosses_barrier: plan.crosses_barrier,
        };
        match self
            .session
            .recover_with_travel(session_plan, Some(self.external_tools.clone()))
            .await
        {
            Ok(TravelOutcome::Committed) => Ok(()),
            Ok(TravelOutcome::RejectedPreEffect { reason }) => {
                self.journal.cancel_pending().await;
                Err(EmbedError::Session(format!("travel rejected: {reason}")))
            }
            Ok(TravelOutcome::RejectedCompensated { reason }) => {
                self.journal.cancel_pending().await;
                Err(EmbedError::Session(format!(
                    "travel compensated after failure: {reason}"
                )))
            }
            Ok(TravelOutcome::FailedUnverified(failure)) => {
                self.journal.cancel_pending().await;
                Err(EmbedError::Session(format!(
                    "travel failed unverified: {}",
                    failure.failure_message
                )))
            }
            Err(err) => {
                self.journal.cancel_pending().await;
                Err(EmbedError::from(err))
            }
        }
    }

    pub(crate) async fn select_mode(&self, mode: String) -> Result<(), EmbedError> {
        if self.closed.load(Ordering::Acquire) {
            return Err(EmbedError::Closed);
        }
        self.session.select_mode(mode).await?;
        Ok(())
    }

    pub(crate) fn audit_dropped_count(&self) -> u64 {
        self.auditor_bridge
            .as_ref()
            .map_or(0, |bridge| bridge.dropped_count())
    }

    pub(crate) async fn flush_audit(&self) -> Result<(), EmbedError> {
        let Some(bridge) = &self.auditor_bridge else {
            return Ok(());
        };
        bridge.flush().await.map_err(EmbedError::from)
    }

    pub(crate) async fn close(&self) -> Result<(), EmbedError> {
        self.closed.store(true, Ordering::Release);
        {
            let active = self.active_turn.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((_, token)) = active.as_ref() {
                token.cancel();
            }
        }
        let session_result = self.session.close().await.map_err(EmbedError::from);
        let audit_result = match &self.auditor_bridge {
            Some(bridge) => bridge.settle_terminal().await.map_err(EmbedError::from),
            None => Ok(()),
        };
        match (session_result, audit_result) {
            (Ok(()), Ok(())) => Ok(()),
            (Ok(()), Err(err)) => Err(err),
            (Err(EmbedError::Session(_)), Err(err)) => Err(err),
            (Err(err), _) => Err(err),
        }
    }
}

struct DirectExternalToolAdapter {
    inner: Arc<dyn EmbedExternalTool>,
}

#[async_trait]
impl Tool for DirectExternalToolAdapter {
    fn definition(&self) -> microcrab_protocol::ToolDefinition {
        self.inner.definition()
    }

    fn permission_defaults(&self) -> Vec<Permission> {
        self.inner.permission_defaults()
    }

    async fn execute(
        &self,
        arguments: serde_json::Value,
        context: microcrab_session::runtime::tool::ToolContext,
    ) -> Result<microcrab_session::runtime::execution::ToolOutput, SessionError> {
        use microcrab_embed::EmbedToolCall;
        use microcrab_session::runtime::execution::{ToolFailureKind, ToolOutput};
        use microcrab_session::runtime::tool::{FinalOutput, ToolFailure};
        let call = EmbedToolCall {
            call_id: context.call_id,
            tool: context.tool,
            session_id: context.session_id,
            agent: context.agent,
            mode: context.mode,
            turn_id: context.turn_id,
            round_id: context.round_id,
            arguments,
        };
        match self.inner.execute(call, context.cancellation).await {
            Ok(output) => Ok(ToolOutput::Final(FinalOutput {
                content: output.content,
                failure: output.failure.map(|f| ToolFailure {
                    kind: if f.cancelled {
                        ToolFailureKind::Cancelled
                    } else {
                        ToolFailureKind::Failed
                    },
                    code: f.code,
                    message: f.message,
                    retryable: f.retryable,
                }),
                attachments: Vec::new(),
            })),
            Err(EmbedError::Cancelled) => Err(SessionError::Cancelled),
            Err(err) => {
                let message = err.to_string();
                Ok(ToolOutput::failed(
                    message.clone(),
                    ToolFailure::failed("external_tool_error", message),
                ))
            }
        }
    }
}
