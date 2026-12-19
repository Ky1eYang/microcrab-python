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
pub(crate) struct Cancellation(CancellationToken);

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
