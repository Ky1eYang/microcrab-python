//! The reader owns one EmbedTurn. Cancellation never looks up a newer session turn.
use crate::multi_agent::TurnBackend;
use crate::native_error;
use microcrab_embed::{CancellationToken, EmbedError, EmbedEvent};
use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::future_into_py;
use tokio::sync::{mpsc, oneshot, watch};

struct ReadRequest(oneshot::Sender<Result<String, EmbedError>>);

#[pyclass(module = "microcrab._core", frozen)]
pub(crate) struct NativeTurn {
    requests: mpsc::Sender<ReadRequest>,
    cancel: CancellationToken,
    settled: watch::Receiver<Option<Result<(), EmbedError>>>,
}

impl Drop for NativeTurn {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

impl NativeTurn {
    pub(crate) fn new(turn: TurnBackend) -> Self {
        let (requests, reader) = mpsc::channel(1);
        let (done, settled) = watch::channel(None);
        let cancel = CancellationToken::new();
        let stop = cancel.clone();
        tokio::spawn(async move {
            let result = serve(turn, reader, stop).await;
            done.send_replace(Some(result));
        });
        Self {
            requests,
            cancel,
            settled,
        }
    }
}

fn reader_stopped() -> EmbedError {
    EmbedError::Runtime("turn reader stopped without a settlement".into())
}

async fn serve(
    mut turn: TurnBackend,
    mut reader: mpsc::Receiver<ReadRequest>,
    stop: CancellationToken,
) -> Result<(), EmbedError> {
    loop {
        let req = tokio::select! {
            biased;
            _ = stop.cancelled() => break,
            request = reader.recv() => match request {
                Some(req) => req,
                None => break,
            }
        };
        let event = tokio::select! {
            biased;
            _ = stop.cancelled() => {
                let _ = req.0.send(Err(EmbedError::Cancelled));
                break;
            },
            item = turn.next() => item.unwrap_or_else(|| Err(EmbedError::Session(
                "turn ended without a final outcome".into()
            )))
        };
        let terminal = !matches!(event, Ok(EmbedEvent::Model { .. }));
        let result = event.and_then(|ev| serde_json::to_string(&ev).map_err(EmbedError::from));
        let failed = result.is_err();
        let abandoned = req.0.send(result).is_err();
        if terminal {
            return Ok(());
        }
        if abandoned || failed {
            break;
        }
    }
    turn.cancel();
    // Cancellation is a request. Continue reading until the Core worker settles.
    while let Some(item) = turn.next().await {
        match item {
            Err(EmbedError::Cancelled) => (),
            Err(other) => return Err(other),
            Ok(_) => (),
        }
    }
    Ok(())
}

#[pymethods]
impl NativeTurn {
    fn read<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let sender = self.requests.clone();
        let cancel = self.cancel.clone();
        future_into_py(py, async move {
            let disconnected = || {
                native_error(if cancel.is_cancelled() {
                    EmbedError::Cancelled
                } else {
                    reader_stopped()
                })
            };
            let (tx, rx) = oneshot::channel();
            sender
                .send(ReadRequest(tx))
                .await
                .map_err(|_| disconnected())?;
            rx.await.map_err(|_| disconnected())?.map_err(native_error)
        })
    }

    fn finish<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.cancel.cancel();
        let mut settled = self.settled.clone();
        future_into_py(py, async move {
            let result = settled
                .wait_for(Option::is_some)
                .await
                .map_err(|_| native_error(reader_stopped()))?
                .clone();
            result
                .unwrap_or_else(|| Err(reader_stopped()))
                .map_err(native_error)
        })
    }
}
