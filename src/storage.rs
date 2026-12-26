//! Storage bridges backed by Core's Sans-I/O `RuntimeStateKernel`.
//!
//! - `MemoryStorage`: zero-GIL `MemoryStorageInstance`.
//! - `PyStoragePort`: wraps `RuntimeStateKernel` and delegates only 4 coarse
//!   async methods (`is_durable`, `load_state`, `commit_tx`, `get_blob`) to Python.
use async_trait::async_trait;
use microcrab_embed::EmbedError;
use microcrab_storage::ir::{
    CommitOutcome, ContentDomain, ContentOp, ContentPort, ContentRef, Digest32,
    DisplayBlockEntry, DisplayLinkEntry, DisplayLinkKind, EvidenceSlotRef, EvidenceSourceKind,
    HistoryCommit, HistoryNodeEntry, InboxBatchCommit, InboxHeadEntry, InboxMessageEntry,
    InboxPort, InstanceAuthority, JournalCommitWitness, JournalHeadEntry, JournalPort,
    MemoryStorageInstance, OwnerScope, PreparedCommit, RecoveryRead, RecoveryWrite, RuntimeDelta,
    RuntimeStateKernel, RuntimeStoragePort, SegmentedEvent, SessionScope, SessionStateKind,
    StoreError, StoreMeta, StoreResult, StreamEventEntry, StreamHeadEntry, StreamKey, StreamPort,
    TravelIntent, WriteCounts,
};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};
use pyo3_async_runtimes::TaskLocals;
use serde::Deserialize;
use std::sync::Arc;
use tokio::sync::{Mutex as AsyncMutex, MutexGuard};

#[pyclass(module = "microcrab._core", frozen)]
pub(crate) struct NativeMemoryStorage {
    inner: Arc<MemoryStorageInstance>,
}

impl NativeMemoryStorage {
    pub(crate) fn instance(&self) -> Arc<MemoryStorageInstance> {
        Arc::clone(&self.inner)
    }
}

#[pymethods]
impl NativeMemoryStorage {
    #[new]
    fn new() -> Self {
        Self {
            inner: Arc::new(MemoryStorageInstance::with_default_frame_cap(
                "python-memory",
            )),
        }
    }
}

#[derive(Deserialize)]
struct StoreErrorWire {
    kind: String,
    message: String,
}

fn parse_store_error(raw: StoreErrorWire) -> StoreError {
    match raw.kind.as_str() {
        "session_retired" => StoreError::SessionRetired(raw.message),
        "pending" => StoreError::Pending(raw.message),
        "unknown" => StoreError::Unknown(raw.message),
        "conflict" => StoreError::Conflict(raw.message),
        "expired_result" => StoreError::ExpiredResult(raw.message),
        "denied_scope" => StoreError::DeniedScope(raw.message),
        "exhausted_budget" => StoreError::ExhaustedBudget(raw.message),
        "corrupt" => StoreError::Corrupt(raw.message),
        "unavailable" => StoreError::Unavailable(raw.message),
        "unsupported" => StoreError::Unsupported(raw.message),
        "invalid_input" => StoreError::InvalidInput(raw.message),
        "not_durable" => StoreError::NotDurable(raw.message),
        "not_found" => StoreError::NotFound(raw.message),
        _ => StoreError::Unavailable(raw.message),
    }
}

fn map_py_store_err(py_err: PyErr) -> StoreError {
    Python::attach(|py| {
        let value = py_err.value(py);
        if let Ok(json_str) = value.getattr("_microcrab_store_error")
            && let Ok(text) = json_str.extract::<String>()
            && let Ok(wire) = serde_json::from_str::<StoreErrorWire>(&text)
        {
            return parse_store_error(wire);
        }
        StoreError::Unavailable("python storage callback failed".into())
    })
}

struct LoadedKernel {
    kernel: RuntimeStateKernel,
    durable: bool,
}

pub(crate) struct PyStoragePort {
    dispatch: Arc<Py<PyAny>>,
    locals: Arc<TaskLocals>,
    state: AsyncMutex<Option<LoadedKernel>>,
}

impl PyStoragePort {
    pub(crate) fn new(dispatch: Py<PyAny>, locals: TaskLocals) -> Self {
        Self {
            dispatch: Arc::new(dispatch),
            locals: Arc::new(locals),
            state: AsyncMutex::new(None),
        }
    }

    async fn call_is_durable(&self) -> StoreResult<bool> {
        let fut = Python::attach(|py| {
            let coro = self.dispatch.bind(py).call1(("is_durable", "{}", py.None()))?;
            pyo3_async_runtimes::into_future_with_locals(&self.locals, coro)
        })
        .map_err(map_py_store_err)?;
        let val = fut.await.map_err(map_py_store_err)?;
        Python::attach(|py| val.extract::<bool>(py)).map_err(map_py_store_err)
    }

    async fn call_load_state(&self) -> StoreResult<(Option<String>, Vec<String>)> {
        let fut = Python::attach(|py| {
            let coro = self.dispatch.bind(py).call1(("load_state", "{}", py.None()))?;
            pyo3_async_runtimes::into_future_with_locals(&self.locals, coro)
        })
        .map_err(map_py_store_err)?;
        let val = fut.await.map_err(map_py_store_err)?;
        Python::attach(|py| val.extract::<(Option<String>, Vec<String>)>(py))
            .map_err(map_py_store_err)
    }

    async fn call_get_blob(
        &self,
        owner: &str,
        scope_key: &str,
        digest_hex: &str,
    ) -> StoreResult<Option<Vec<u8>>> {
        let args = serde_json::json!({
            "owner": owner,
            "scope_key": scope_key,
            "digest_hex": digest_hex,
        })
        .to_string();
        let fut = Python::attach(|py| {
            let coro = self.dispatch.bind(py).call1(("get_blob", args, py.None()))?;
            pyo3_async_runtimes::into_future_with_locals(&self.locals, coro)
        })
        .map_err(map_py_store_err)?;
        let val = fut.await.map_err(map_py_store_err)?;
        Python::attach(|py| val.extract::<Option<Vec<u8>>>(py)).map_err(map_py_store_err)
    }

    async fn call_commit_tx(
        &self,
        blobs: Vec<(String, String, String, Vec<u8>)>,
        deltas_json: Vec<String>,
    ) -> StoreResult<()> {
        let fut = Python::attach(|py| {
            let py_blobs = PyList::empty(py);
            for (owner, scope_key, digest_hex, data) in blobs {
                let b = PyBytes::new(py, &data);
                py_blobs.append((owner, scope_key, digest_hex, b))?;
            }
            let py_deltas = PyList::new(py, deltas_json)?;
            let coro = self
                .dispatch
                .bind(py)
                .call1(("commit_tx", "{}", (py_blobs, py_deltas)))?;
            pyo3_async_runtimes::into_future_with_locals(&self.locals, coro)
        })
        .map_err(map_py_store_err)?;
        let _ = fut.await.map_err(map_py_store_err)?;
        Ok(())
    }

    async fn ensure_loaded(&self) -> StoreResult<MutexGuard<'_, Option<LoadedKernel>>> {
        let mut guard = self.state.lock().await;
        if guard.is_none() {
            let durable = self.call_is_durable().await?;
            let (snapshot_json, delta_jsons) = self.call_load_state().await?;
            let mut kernel = match snapshot_json {
                Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw)
                    .map_err(|_| StoreError::Corrupt("invalid storage snapshot JSON".into()))?,
                _ => RuntimeStateKernel::default(),
            };
            for raw_delta in delta_jsons {
                let delta: RuntimeDelta = serde_json::from_str(&raw_delta)
                    .map_err(|_| StoreError::Corrupt("invalid storage delta JSON".into()))?;
                kernel.apply(delta);
            }
            kernel.rebuild_indexes();
            *guard = Some(LoadedKernel { kernel, durable });
        }
        Ok(guard)
    }

    async fn commit_prepared<T>(
        &self,
        loaded: &mut LoadedKernel,
        prepared: PreparedCommit<T>,
    ) -> StoreResult<CommitOutcome<T>> {
        if prepared.replayed {
            return Ok(CommitOutcome {
                value: prepared.value,
                replayed: true,
                writes: WriteCounts::zero(),
            });
        }
        let mut writes = prepared.row_writes;
        let mut blobs: Vec<(String, String, String, Vec<u8>)> = Vec::new();
        for op in prepared.content_ops {
            match op {
                ContentOp::Put { domain, bytes } => {
                    domain.validate()?;
                    let digest = Digest32::of_bytes(&bytes);
                    let len = bytes.len() as u64;
                    blobs.push((
                        domain.owner().to_owned(),
                        domain.scope_key().to_owned(),
                        digest.to_hex(),
                        bytes,
                    ));
                    writes.content_manifests_added += 1;
                    writes.content_chunks_added += 1;
                    writes.content_bytes_added += len;
                }
                ContentOp::VerifyExisting {
                    domain,
                    digest,
                    expected_len,
                } => {
                    domain.validate()?;
                    let found = self
                        .call_get_blob(domain.owner(), domain.scope_key(), &digest.to_hex())
                        .await?;
                    match found {
                        Some(b) if b.len() as u64 == expected_len => {
                            writes.content_reused_hits += 1;
                        }
                        _ => {
                            return Err(StoreError::Corrupt(
                                "referenced content blob missing or length mismatch".into(),
                            ));
                        }
                    }
                }
            }
        }
        let mut delta_jsons = Vec::with_capacity(prepared.deltas.len());
        for d in &prepared.deltas {
            let encoded = serde_json::to_string(d)
                .map_err(|_| StoreError::InvalidInput("cannot encode runtime delta".into()))?;
            delta_jsons.push(encoded);
        }
        if !blobs.is_empty() || !delta_jsons.is_empty() {
            self.call_commit_tx(blobs, delta_jsons).await?;
        }
        for d in prepared.deltas {
            loaded.kernel.apply(d);
        }
        Ok(CommitOutcome {
            value: prepared.value,
            replayed: false,
            writes,
        })
    }

    pub(crate) async fn ensure_session_scope(
        &self,
        scope: SessionScope,
        restore: bool,
    ) -> StoreResult<()> {
        scope.validate()?;
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        if let Some(existing) = loaded.kernel.sessions.get(&scope.session_id) {
            if existing.scope.owner != scope.owner {
                return Err(StoreError::DeniedScope(format!(
                    "owner mismatch on session {}",
                    scope.session_id
                )));
            }
            return Ok(());
        }
        if restore {
            return Err(StoreError::NotFound(format!(
                "session '{}' not found for restore",
                scope.session_id
            )));
        }
        let delta = RuntimeDelta::SessionScopeUpserted {
            scope,
            state: SessionStateKind::Ready,
        };
        let encoded = serde_json::to_string(&delta)
            .map_err(|_| StoreError::InvalidInput("cannot encode session scope delta".into()))?;
        self.call_commit_tx(Vec::new(), vec![encoded]).await?;
        loaded.kernel.apply(delta);
        Ok(())
    }
}

#[async_trait]
impl InstanceAuthority for PyStoragePort {
    async fn meta(&self) -> StoreResult<StoreMeta> {
        let guard = self.ensure_loaded().await?;
        let loaded = guard.as_ref().expect("loaded initialized");
        Ok(StoreMeta {
            namespace: "python-storage-port".into(),
            format: 1,
            writer_epoch: 1,
            dashboard_since_ms: None,
            durable: loaded.durable,
        })
    }

    async fn is_durable(&self) -> bool {
        self.ensure_loaded()
            .await
            .ok()
            .and_then(|g| g.as_ref().map(|l| l.durable))
            .unwrap_or(false)
    }

    async fn drain(&self) -> StoreResult<()> {
        Ok(())
    }

    async fn get_session_scope(
        &self,
        owner: &OwnerScope,
        session_id: &str,
    ) -> StoreResult<Option<(SessionScope, SessionStateKind)>> {
        let guard = self.ensure_loaded().await?;
        let loaded = guard.as_ref().expect("loaded initialized");
        loaded.kernel.get_session_scope(owner, session_id)
    }

    async fn list_session_descendants(
        &self,
        owner: &OwnerScope,
        root_session: &str,
    ) -> StoreResult<Vec<SessionScope>> {
        let guard = self.ensure_loaded().await?;
        let loaded = guard.as_ref().expect("loaded initialized");
        Ok(loaded.kernel.list_session_descendants(owner, root_session))
    }
}

#[async_trait]
impl ContentPort for PyStoragePort {
    async fn put_bytes(
        &self,
        domain: &ContentDomain,
        bytes: &[u8],
    ) -> StoreResult<CommitOutcome<ContentRef>> {
        domain.validate()?;
        {
            let guard = self.ensure_loaded().await?;
            let loaded = guard.as_ref().expect("loaded initialized");
            if let ContentDomain::Session { owner, session_id } = domain {
                let _ = loaded.kernel.check_live(owner, session_id, true)?;
            }
        }
        let digest = Digest32::of_bytes(bytes);
        let len = bytes.len() as u64;
        self.call_commit_tx(
            vec![(
                domain.owner().to_owned(),
                domain.scope_key().to_owned(),
                digest.to_hex(),
                bytes.to_vec(),
            )],
            Vec::new(),
        )
        .await?;
        Ok(CommitOutcome {
            value: ContentRef {
                domain: domain.clone(),
                digest,
                length: len,
            },
            replayed: false,
            writes: WriteCounts {
                content_manifests_added: 1,
                content_chunks_added: 1,
                content_bytes_added: len,
                ..WriteCounts::zero()
            },
        })
    }

    async fn get_bytes(
        &self,
        domain: &ContentDomain,
        digest: Digest32,
    ) -> StoreResult<Option<Vec<u8>>> {
        domain.validate()?;
        self.call_get_blob(domain.owner(), domain.scope_key(), &digest.to_hex())
            .await
    }

    async fn chunk_count(
        &self,
        domain: &ContentDomain,
        digest: Digest32,
    ) -> StoreResult<Option<u64>> {
        domain.validate()?;
        Ok(self
            .call_get_blob(domain.owner(), domain.scope_key(), &digest.to_hex())
            .await?
            .map(|_| 1))
    }
}

#[async_trait]
impl JournalPort for PyStoragePort {
    async fn get_head(
        &self,
        owner: &OwnerScope,
        session_id: &str,
    ) -> StoreResult<Option<JournalHeadEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .get_journal_head(owner, session_id)
    }

    async fn get_node(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        node: Digest32,
    ) -> StoreResult<Option<HistoryNodeEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .get_node(owner, session_id, node)
    }

    async fn get_commit_witness(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        commit_id: &str,
    ) -> StoreResult<Option<JournalCommitWitness>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .get_commit_witness(owner, session_id, commit_id)
    }

    async fn get_redo_stack(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        limit: usize,
    ) -> StoreResult<Vec<Digest32>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .get_redo_stack(owner, session_id, limit)
    }

    async fn commit_history(
        &self,
        commit: HistoryCommit,
    ) -> StoreResult<CommitOutcome<(JournalHeadEntry, JournalCommitWitness)>> {
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        let prepared = loaded.kernel.prepare_commit_history(commit)?;
        self.commit_prepared(loaded, prepared).await
    }

    async fn put_evidence(
        &self,
        evidence: EvidenceSlotRef,
        bytes: &[u8],
    ) -> StoreResult<CommitOutcome<EvidenceSlotRef>> {
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        let prepared = loaded.kernel.prepare_put_evidence(evidence, bytes)?;
        self.commit_prepared(loaded, prepared).await
    }

    async fn get_evidence(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        source_kind: EvidenceSourceKind,
        source_id: &str,
        slot: &str,
    ) -> StoreResult<Option<EvidenceSlotRef>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .get_evidence(owner, session_id, source_kind, source_id, slot)
    }

    async fn get_latest_travel_intent(
        &self,
        owner: &OwnerScope,
        session_id: &str,
    ) -> StoreResult<Option<TravelIntent>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .get_latest_travel_intent(owner, session_id)
    }

    async fn read_recovery(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        include_versions: bool,
    ) -> StoreResult<Option<RecoveryRead>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .read_recovery(owner, session_id, include_versions)
    }

    async fn write_recovery(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        update: RecoveryWrite,
    ) -> StoreResult<()> {
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        let prepared = loaded
            .kernel
            .prepare_write_recovery(owner, session_id, update)?;
        let _ = self.commit_prepared(loaded, prepared).await?;
        Ok(())
    }
}

#[async_trait]
impl InboxPort for PyStoragePort {
    async fn init_agent(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        agent: String,
    ) -> StoreResult<CommitOutcome<InboxHeadEntry>> {
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        let prepared = loaded.kernel.prepare_init_agent(owner, session_id, agent)?;
        self.commit_prepared(loaded, prepared).await
    }

    async fn get_head(
        &self,
        owner: &OwnerScope,
        session_id: &str,
    ) -> StoreResult<Option<InboxHeadEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .get_inbox_head(owner, session_id)
    }

    async fn admit_message(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        agent: &str,
        message_op: String,
        input_hash: Digest32,
        carrier_bytes: &[u8],
        dialogue_bytes: Option<Vec<u8>>,
    ) -> StoreResult<CommitOutcome<(InboxHeadEntry, InboxMessageEntry)>> {
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        let prepared = loaded.kernel.prepare_admit_message(
            owner,
            session_id,
            agent,
            message_op,
            input_hash,
            carrier_bytes,
            dialogue_bytes,
        )?;
        self.commit_prepared(loaded, prepared).await
    }

    async fn consume_message(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        message_op: &str,
        expected_rev: u64,
    ) -> StoreResult<CommitOutcome<(InboxHeadEntry, InboxMessageEntry)>> {
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        let prepared = loaded
            .kernel
            .prepare_consume_message(owner, session_id, message_op, expected_rev)?;
        self.commit_prepared(loaded, prepared).await
    }

    async fn get_message(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        message_op: &str,
    ) -> StoreResult<Option<InboxMessageEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .get_inbox_message(owner, session_id, message_op)
    }

    async fn list_queued(
        &self,
        owner: &OwnerScope,
        session_id: &str,
    ) -> StoreResult<Vec<InboxMessageEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .list_queued(owner, session_id)
    }

    async fn list_inbox_messages(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        agent: &str,
        limit: Option<usize>,
    ) -> StoreResult<Vec<InboxMessageEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .list_inbox_messages(owner, session_id, agent, limit)
    }

    async fn apply_inbox_batch(&self, batch: InboxBatchCommit) -> StoreResult<()> {
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        let prepared = loaded.kernel.prepare_apply_inbox_batch(batch)?;
        let _ = self.commit_prepared(loaded, prepared).await?;
        Ok(())
    }
}

#[async_trait]
impl StreamPort for PyStoragePort {
    async fn append_event(
        &self,
        key: StreamKey,
        expected_seq: u64,
        origin: String,
        input_hash: Digest32,
        body_bytes: &[u8],
        event_kind: String,
        prev_hash: Option<Digest32>,
        record_hash: Option<Digest32>,
        attempt: Option<String>,
        occurred_ms: u64,
        metrics_bytes: Option<Vec<u8>>,
        display_blocks: Vec<DisplayBlockEntry>,
        display_links: Vec<DisplayLinkEntry>,
        checkpoint_bytes: Option<Vec<u8>>,
    ) -> StoreResult<CommitOutcome<(StreamHeadEntry, StreamEventEntry)>> {
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        let prepared = loaded.kernel.prepare_append_event(
            key,
            expected_seq,
            origin,
            input_hash,
            body_bytes,
            Vec::new(),
            event_kind,
            prev_hash,
            record_hash,
            attempt,
            occurred_ms,
            metrics_bytes,
            display_blocks,
            display_links,
            checkpoint_bytes,
        )?;
        self.commit_prepared(loaded, prepared).await
    }

    async fn get_head(&self, key: &StreamKey) -> StoreResult<Option<StreamHeadEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .get_stream_head(key)
    }

    async fn read_events(
        &self,
        key: &StreamKey,
        after_seq: u64,
        limit: usize,
    ) -> StoreResult<Vec<StreamEventEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .read_events(key, after_seq, limit)
    }

    async fn advance_usage_checkpoint(
        &self,
        key: &StreamKey,
        expected_checkpoint_seq: u64,
        new_checkpoint_seq: u64,
        summary_bytes: &[u8],
    ) -> StoreResult<CommitOutcome<StreamHeadEntry>> {
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        let prepared = loaded.kernel.prepare_usage_checkpoint(
            key,
            expected_checkpoint_seq,
            new_checkpoint_seq,
            summary_bytes,
        )?;
        self.commit_prepared(loaded, prepared).await
    }

    async fn read_display_block(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        block_id: &str,
    ) -> StoreResult<Option<DisplayBlockEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .read_display_block(owner, session_id, block_id)
    }

    async fn read_display_link(
        &self,
        owner: &OwnerScope,
        session_id: &str,
        kind: DisplayLinkKind,
        link_key: &str,
    ) -> StoreResult<Option<DisplayLinkEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .read_display_link(owner, session_id, kind, link_key)
    }

    async fn append_segmented_event(
        &self,
        event: SegmentedEvent<'_>,
    ) -> StoreResult<CommitOutcome<(StreamHeadEntry, StreamEventEntry)>> {
        let fields = event.details.for_stream(event.key.kind, event.input_hash)?;
        let mut guard = self.ensure_loaded().await?;
        let loaded = guard.as_mut().expect("loaded initialized");
        let prepared = loaded.kernel.prepare_append_event(
            event.key,
            event.expected_seq,
            event.origin,
            event.input_hash,
            event.envelope_bytes,
            event.extra_blobs,
            fields.event_kind,
            fields.prev_hash,
            fields.record_hash,
            fields.attempt,
            event.occurred_ms,
            None,
            fields.blocks,
            fields.links,
            fields.checkpoint,
        )?;
        self.commit_prepared(loaded, prepared).await
    }

    async fn list_display_blocks(
        &self,
        owner: &OwnerScope,
        session_id: &str,
    ) -> StoreResult<Vec<DisplayBlockEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .list_display_blocks(owner, session_id)
    }

    async fn list_display_links(
        &self,
        owner: &OwnerScope,
        session_id: &str,
    ) -> StoreResult<Vec<DisplayLinkEntry>> {
        let guard = self.ensure_loaded().await?;
        guard
            .as_ref()
            .expect("loaded initialized")
            .kernel
            .list_display_links(owner, session_id)
    }
}

#[derive(Clone)]
pub(crate) enum ResolvedStorage {
    Memory(Arc<MemoryStorageInstance>),
    Python(Arc<PyStoragePort>),
}

impl ResolvedStorage {
    pub(crate) fn port(&self) -> Arc<dyn RuntimeStoragePort> {
        match self {
            Self::Memory(m) => Arc::clone(m) as Arc<dyn RuntimeStoragePort>,
            Self::Python(p) => Arc::clone(p) as Arc<dyn RuntimeStoragePort>,
        }
    }

    pub(crate) async fn ensure_session(
        &self,
        owner: &str,
        root_session: &str,
        session_id: &str,
        parent_session: Option<String>,
        restore: bool,
    ) -> Result<(), EmbedError> {
        let scope = SessionScope {
            owner: owner.to_owned(),
            root_session: root_session.to_owned(),
            session_id: session_id.to_owned(),
            parent_session,
            project_id: None,
        };
        match self {
            Self::Memory(m) => {
                if restore {
                    let owner_scope = OwnerScope::new(owner)
                        .map_err(|e| EmbedError::Storage(e.to_string()))?;
                    let existing = m
                        .get_session_scope(&owner_scope, session_id)
                        .await
                        .map_err(|e| EmbedError::Storage(e.to_string()))?;
                    if existing.is_none() {
                        return Err(EmbedError::Storage(format!(
                            "session '{session_id}' not found for restore"
                        )));
                    }
                    return Ok(());
                }
                m.ensure_ephemeral_session(scope)
                    .map_err(|e| EmbedError::Storage(e.to_string()))
            }
            Self::Python(p) => p
                .ensure_session_scope(scope, restore)
                .await
                .map_err(|e| EmbedError::Storage(e.to_string())),
        }
    }
}

pub(crate) fn resolve_storage_port(
    py: Python<'_>,
    storage: Py<PyAny>,
    locals: TaskLocals,
) -> PyResult<ResolvedStorage> {
    let bound = storage.bind(py);
    let kind: String = bound
        .getattr("_storage_kind")
        .and_then(|v| v.extract())
        .map_err(|_| {
            crate::native_error(EmbedError::Config("invalid storage backend".into()))
        })?;
    match kind.as_str() {
        "memory" => {
            let native: PyRef<'_, NativeMemoryStorage> = bound.getattr("_native")?.extract()?;
            Ok(ResolvedStorage::Memory(native.instance()))
        }
        "python" => {
            let dispatch: Py<PyAny> = bound.getattr("_dispatch")?.unbind();
            Ok(ResolvedStorage::Python(Arc::new(PyStoragePort::new(
                dispatch, locals,
            ))))
        }
        other => Err(crate::native_error(EmbedError::Config(format!(
            "unsupported storage backend kind: {other}"
        )))),
    }
}
