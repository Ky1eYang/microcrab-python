//! Invoke Python coroutine trampolines on the creating asyncio loop.
use microcrab_embed::{
    AuditRecord, AuditorError, BoxFuture, CancellationToken, EmbedAuditor, EmbedError,
    EmbedExternalTool, EmbedPermissionReviewer, EmbedToolCall, EmbedToolOutput, PermissionDecision,
    PermissionReviewRequest, ToolDefinition,
};
use pyo3::prelude::*;
use pyo3_async_runtimes::TaskLocals;
use serde_json::json;
use std::sync::Arc;

#[pyclass(module = "microcrab._core", frozen)]
pub(crate) struct Cancellation(pub(crate) CancellationToken);

#[pymethods]
impl Cancellation {
    fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }

    fn wait<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let token = self.0.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            token.cancelled().await;
            Ok(())
        })
    }
}

#[derive(Clone)]
pub(crate) struct Callbacks {
    dispatch: Arc<Py<PyAny>>,
    locals: Arc<TaskLocals>,
}

impl Callbacks {
    pub(crate) fn new(dispatch: Py<PyAny>, locals: TaskLocals) -> Self {
        Self {
            dispatch: Arc::new(dispatch),
            locals: Arc::new(locals),
        }
    }

    async fn invoke(
        &self,
        kind: &str,
        data: String,
        cancel: CancellationToken,
    ) -> Result<String, EmbedError> {
        let signal = cancel.child_token();
        // Dropping the Rust wait (including a review timeout) must notify the Python task.
        let _guard = signal.clone().drop_guard();
        let wait = Python::attach(|py| {
            let coroutine = self
                .dispatch
                .bind(py)
                .call1((kind, data, Cancellation(signal)))?;
            pyo3_async_runtimes::into_future_with_locals(&self.locals, coroutine)
        })
        .map_err(|_| EmbedError::Runtime(format!("could not schedule Python {kind} callback")))?;
        let result = wait.await;
        if cancel.is_cancelled() {
            return Err(EmbedError::Cancelled);
        }
        // Never expose Python exception bodies to a model, logs, or diagnostics.
        let value = result.map_err(|_| {
            EmbedError::Runtime(format!("Python {kind} callback raised an exception"))
        })?;
        Python::attach(|py| value.extract::<String>(py))
            .map_err(|_| EmbedError::Runtime(format!("unexpected Python {kind} reply type")))
    }
}

pub(crate) struct ExternalTool {
    pub(crate) definition: ToolDefinition,
    pub(crate) callbacks: Arc<Callbacks>,
}

impl EmbedExternalTool for ExternalTool {
    fn definition(&self) -> ToolDefinition {
        self.definition.clone()
    }

    fn execute(
        &self,
        call: EmbedToolCall,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<EmbedToolOutput, EmbedError>> {
        let callbacks = self.callbacks.clone();
        Box::pin(async move {
            let data = serde_json::to_string(&call)?;
            let reply = callbacks.invoke("tool", data, cancel).await?;
            serde_json::from_str(&reply)
                .map_err(|_| EmbedError::Tool("malformed Python tool output".into()))
        })
    }
}

impl EmbedPermissionReviewer for Callbacks {
    fn review(
        &self,
        request: PermissionReviewRequest,
        cancel: CancellationToken,
    ) -> BoxFuture<Result<PermissionDecision, EmbedError>> {
        let callbacks = self.clone();
        Box::pin(async move {
            let data = serde_json::to_string(&request)?;
            let reply = callbacks.invoke("permission", data, cancel).await?;
            serde_json::from_str(&reply)
                .map_err(|_| EmbedError::Permission("malformed review decision".into()))
        })
    }
}

impl EmbedAuditor for Callbacks {
    fn on_audit(&self, record: AuditRecord) -> BoxFuture<Result<(), AuditorError>> {
        let callbacks = self.clone();
        Box::pin(async move {
            // Project a closed metadata set before crossing into Python.
            let usage = record.usage.map(|mut u| {
                u.provider_details.clear();
                u
            });
            let data = json!({
                "sequence": record.sequence,
                "event": record.event,
                "epoch": record.epoch,
                "turn_id": record.turn_id,
                "round": record.round,
                "call_id": record.call_id,
                "tool_call_id": record.tool_call_id,
                "outcome": record.outcome,
                "elapsed_ms": record.elapsed_ms,
                "usage": usage,
            });
            callbacks
                .invoke("audit", data.to_string(), CancellationToken::new())
                .await
                .map_err(|err| AuditorError(err.message()))?;
            Ok(())
        })
    }
}

pub(crate) struct DirectPermissionAdapter {
    reviewer: Option<Arc<dyn EmbedPermissionReviewer>>,
    review_timeout: std::time::Duration,
}

impl DirectPermissionAdapter {
    pub(crate) fn new(
        reviewer: Option<Arc<dyn EmbedPermissionReviewer>>,
        review_timeout: std::time::Duration,
    ) -> Self {
        Self {
            reviewer,
            review_timeout,
        }
    }
}

#[async_trait::async_trait]
impl microcrab_session::policy::SessionPermission for DirectPermissionAdapter {
    fn declarative_policy(&self) -> bool {
        true
    }

    async fn evaluate(
        &self,
        policy: &microcrab_permission::PolicySnapshot,
        request: &microcrab_permission::PermissionRequest,
    ) -> Result<microcrab_permission::Decision, microcrab_session::policy::PermissionError> {
        microcrab_permission::evaluate(policy, request).map_err(|error| {
            microcrab_session::policy::PermissionError::InvalidConfiguration(error.to_string())
        })
    }

    fn features(&self) -> microcrab_permission::PermissionFeatures {
        microcrab_permission::PermissionFeatures {
            interactive_ask: self.reviewer.is_some(),
            remembered_grants: false,
            live_edit: true,
        }
    }

    async fn open_interaction(
        &self,
        request: &microcrab_permission::PermissionRequest,
        _attribution: &microcrab_session::policy::AskAttribution,
    ) -> Result<
        Option<Arc<dyn microcrab_session::policy::PermissionInteraction>>,
        microcrab_session::policy::PermissionError,
    > {
        let Some(reviewer) = &self.reviewer else {
            return Ok(None);
        };
        Ok(Some(Arc::new(DirectPermissionInteraction {
            reviewer: Arc::clone(reviewer),
            request: PermissionReviewRequest {
                session_id: request.session_id.clone(),
                call_id: request.call_id.clone(),
                agent: request.agent.clone(),
                mode: request.mode.clone(),
                tool: request.tool.clone(),
                arguments: request.arguments.clone(),
                revision: request.revision,
            },
            deadline: tokio::time::Instant::now() + self.review_timeout,
        })))
    }
}

struct DirectPermissionInteraction {
    reviewer: Arc<dyn EmbedPermissionReviewer>,
    request: PermissionReviewRequest,
    deadline: tokio::time::Instant,
}

#[async_trait::async_trait]
impl microcrab_session::policy::PermissionInteraction for DirectPermissionInteraction {
    fn deadline(&self) -> tokio::time::Instant {
        self.deadline
    }

    async fn user_reply(
        &self,
    ) -> Result<microcrab_session::policy::AskReply, microcrab_session::policy::PermissionError>
    {
        let cancel = CancellationToken::new();
        let _guard = cancel.clone().drop_guard();
        match self.reviewer.review(self.request.clone(), cancel).await {
            Ok(PermissionDecision::Allow { reason }) => Ok(microcrab_session::policy::AskReply {
                action: microcrab_permission::Action::Allow,
                reason: bound_reason(reason.as_deref(), 512)
                    .unwrap_or_else(|| "user_once".to_owned()),
                user_reason: None,
            }),
            Ok(PermissionDecision::Deny { reason }) => {
                let user_reason =
                    bound_reason(reason.as_deref(), microcrab_permission::MAX_USER_REASON_BYTES)
                        .filter(|r| microcrab_permission::validate_user_reason(r).is_ok());
                Ok(microcrab_session::policy::AskReply {
                    action: microcrab_permission::Action::Deny,
                    reason: "user_once".into(),
                    user_reason,
                })
            }
            Err(EmbedError::Cancelled) => {
                Err(microcrab_session::policy::PermissionError::Cancelled)
            }
            Err(_) => Err(microcrab_session::policy::PermissionError::Review),
        }
    }

    async fn review(
        &self,
        _: &microcrab_session::policy::ReviewResult,
        _: tokio::time::Instant,
    ) -> Result<tokio::time::Instant, microcrab_session::policy::PermissionError> {
        Ok(self.deadline)
    }

    async fn settle(
        &self,
        decision: &microcrab_permission::Decision,
    ) -> Result<microcrab_session::policy::AskReply, microcrab_session::policy::PermissionError>
    {
        Ok(microcrab_session::policy::AskReply {
            action: decision.action,
            reason: decision.reason.clone(),
            user_reason: None,
        })
    }
}

fn bound_reason(raw: Option<&str>, max_bytes: usize) -> Option<String> {
    let clean: String = raw?.trim().chars().filter(|c| *c != '\0').collect();
    let trimmed = clean.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.len() <= max_bytes {
        return Some(trimmed.to_owned());
    }
    let mut end = max_bytes;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    let prefix = trimmed[..end].trim();
    (!prefix.is_empty()).then(|| prefix.to_owned())
}
