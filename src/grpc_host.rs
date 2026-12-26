//! Pure-Rust data-plane `GrpcHost` built directly on `microcrab-host-protocol` and `HostProxy`.
use crate::native_error;
use microcrab_embed::EmbedError;
use microcrab_host_api::{ErrorCategory, Host, HostError, PrivateFileBuffer, ToolError};
use microcrab_host_protocol::pb::private_files_client::PrivateFilesClient;
use microcrab_host_protocol::{
    BindingScope, GRPC_EXECUTE_TOKEN_HEADER, GRPC_GLOB_IGNORE_HEADER, GRPC_GLOB_IGNORE_V1,
    GRPC_GLOB_PATHS_HEADER, GRPC_GLOB_PATHS_V1, GRPC_PRIVATE_FILE_HEADER, GRPC_PRIVATE_FILE_V1,
    HostBridgeClient, HostFrame, InspectAuthentication, InspectRequest, MAX_FRAME_BYTES,
    NativeControlFeatures, ProjectScope, TransferRef, frame_from_proto,
    frame_from_proto_with_native_control_features, frame_to_proto,
    frame_to_proto_with_native_control_features,
};
use microcrab_host_proxy::{HostProxy, PrivateFileReader, PrivateFileTransfer};
use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::future_into_py;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::task::{AbortHandle, Id, JoinSet};
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use tonic::metadata::{Ascii, MetadataMap, MetadataValue};
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Request, Status};
use uuid::Uuid;

const HTTP2_WINDOW: u32 = 1024 * 1024;
const DIAL_TIMEOUT: Duration = Duration::from_secs(10);

fn grpc_err(message: impl Into<String>) -> PyErr {
    native_error(EmbedError::Io(message.into()))
}

fn host_client(channel: Channel) -> HostBridgeClient<Channel> {
    HostBridgeClient::new(channel)
        .max_decoding_message_size(MAX_FRAME_BYTES)
        .max_encoding_message_size(MAX_FRAME_BYTES)
}

fn is_reply_frame(frame: &HostFrame) -> bool {
    !matches!(
        frame,
        HostFrame::Inspect { .. }
            | HostFrame::Pair { .. }
            | HostFrame::Resume { .. }
            | HostFrame::Request { .. }
            | HostFrame::Cancel { .. }
            | HostFrame::Ping { .. }
    )
}

struct PrivateReader {
    client: PrivateFilesClient<Channel>,
    origin: String,
    capability: MetadataValue<Ascii>,
}

impl PrivateReader {
    fn new(channel: Channel, origin: &str, capability: MetadataValue<Ascii>) -> Self {
        Self {
            client: PrivateFilesClient::new(channel)
                .max_encoding_message_size(MAX_FRAME_BYTES)
                .max_decoding_message_size(MAX_FRAME_BYTES),
            origin: origin.to_owned(),
            capability,
        }
    }
}

fn private_ack(metadata: &MetadataMap) -> bool {
    let mut vals = metadata.get_all(GRPC_PRIVATE_FILE_HEADER).iter();
    vals.next().is_some_and(|v| v == GRPC_PRIVATE_FILE_V1) && vals.next().is_none()
}

fn map_private_status(status: Status) -> ToolError {
    let category = match status.code() {
        Code::PermissionDenied | Code::Unauthenticated => ErrorCategory::Permission,
        Code::NotFound => ErrorCategory::NotFound,
        Code::DeadlineExceeded => ErrorCategory::Timeout,
        Code::Cancelled => ErrorCategory::Cancelled,
        Code::FailedPrecondition | Code::Aborted | Code::AlreadyExists => ErrorCategory::Conflict,
        Code::Unimplemented => return ToolError::unsupported("read_private_file"),
        Code::ResourceExhausted => {
            return ToolError::OperationLimit(status.message().to_owned().into());
        }
        Code::InvalidArgument => {
            return ToolError::InvalidRequest(status.message().to_owned().into());
        }
        _ => ErrorCategory::Io,
    };
    HostError::new(category, status.message()).into()
}

#[async_trait::async_trait]
impl PrivateFileReader for PrivateReader {
    async fn read(&self, mut transfer: PrivateFileTransfer) -> Result<PrivateFileBuffer, ToolError> {
        let mut request = Request::new(transfer.request().clone());
        request.metadata_mut().insert(
            "origin",
            MetadataValue::try_from(self.origin.as_str())
                .map_err(|_| ToolError::worker("invalid gRPC origin metadata"))?,
        );
        request
            .metadata_mut()
            .insert(GRPC_EXECUTE_TOKEN_HEADER, self.capability.clone());
        let mut client = self.client.clone();
        let mut stream = client
            .read(request)
            .await
            .map_err(map_private_status)?
            .into_inner();
        while let Some(frame) = stream.message().await.map_err(map_private_status)? {
            transfer.receive(frame)?;
        }
        transfer.finish()
    }
}

async fn execute_stream(
    mut client: HostBridgeClient<Channel>,
    call: Request<microcrab_host_protocol::pb::HostFrame>,
    proxy: Arc<HostProxy>,
    generation: u64,
    request_id: String,
    operation_id: String,
) -> Result<(), String> {
    let response = tokio::time::timeout(DIAL_TIMEOUT, client.execute(call))
        .await
        .map_err(|_| "gRPC Host Execute admission exceeded 10 seconds".to_owned())?
        .map_err(|status| format!("gRPC Host Execute rejected ({:?})", status.code()))?;
    let mut stream = response.into_inner();
    let mut transfer: Option<String> = None;
    let mut responded = false;
    loop {
        let proto = stream
            .message()
            .await
            .map_err(|status| format!("gRPC Host Execute stream failed ({:?})", status.code()))?
            .ok_or_else(|| {
                if responded {
                    "gRPC Host Execute ended before transfer EOF".to_owned()
                } else {
                    "gRPC Host Execute ended before response".to_owned()
                }
            })?;
        let frame = frame_from_proto(proto)
            .map_err(|err| format!("gRPC Host Execute frame rejected: {}", err.message))?;
        let terminal = match &frame {
            HostFrame::Response {
                request_id: req,
                operation_id: op,
                result,
            } if !responded && req == &request_id && op == &operation_id => {
                responded = true;
                transfer = result
                    .as_ref()
                    .ok()
                    .and_then(|v| serde_json::from_value::<TransferRef>(v.clone()).ok())
                    .map(|r| r.transfer_id);
                transfer.is_none()
            }
            HostFrame::TransferChunk {
                transfer_id, eof, ..
            } if transfer.as_ref() == Some(transfer_id) => *eof,
            _ => {
                return Err(
                    "gRPC Host Execute returned a frame outside its invocation".into(),
                );
            }
        };
        proxy
            .receive(generation, frame)
            .map_err(|err| format!("gRPC Host Execute reply validation failed: {err}"))?;
        if terminal {
            return Ok(());
        }
    }
}

#[pyclass(module = "microcrab._core", frozen)]
pub(crate) struct NativeGrpcHost {
    proxy: Arc<HostProxy>,
    stop: CancellationToken,
    generation: u64,
}

impl NativeGrpcHost {
    pub(crate) fn host_arc(&self) -> Arc<dyn Host> {
        Arc::clone(&self.proxy) as Arc<dyn Host>
    }
}

impl Drop for NativeGrpcHost {
    fn drop(&mut self) {
        self.stop.cancel();
        self.proxy.detach(self.generation);
    }
}

#[pymethods]
impl NativeGrpcHost {
    #[staticmethod]
    #[pyo3(signature = (url, token=None, directory=None, project_id="python-session", origin="http://localhost", expected_host_id=None, expected_workspace_id=None))]
    #[allow(clippy::too_many_arguments)]
    fn connect<'py>(
        py: Python<'py>,
        url: String,
        token: Option<String>,
        directory: Option<String>,
        project_id: &str,
        origin: &str,
        expected_host_id: Option<String>,
        expected_workspace_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let project_id = project_id.to_owned();
        let origin = origin.to_owned();
        future_into_py(py, async move {
            let endpoint = Endpoint::from_shared(url.clone())
                .map_err(|_| grpc_err("gRPC host address is invalid"))?
                .connect_timeout(DIAL_TIMEOUT)
                .initial_stream_window_size(HTTP2_WINDOW)
                .initial_connection_window_size(HTTP2_WINDOW);
            let channel = tokio::time::timeout(DIAL_TIMEOUT, endpoint.connect())
                .await
                .map_err(|_| grpc_err("gRPC host dial exceeded 10 seconds"))?
                .map_err(|_| grpc_err("gRPC host connection failed"))?;

            let origin_val = MetadataValue::try_from(origin.as_str())
                .map_err(|_| grpc_err("origin is not valid gRPC metadata"))?;
            let scope = BindingScope::Project(ProjectScope {
                binding_id: Uuid::new_v4().to_string(),
                backend_id: "python-sdk".into(),
                project_id,
            });
            let pair_token = token.unwrap_or_default();

            let mut client = host_client(channel.clone());
            let inspect_req = HostFrame::Inspect {
                request: InspectRequest {
                    request_id: Uuid::new_v4().to_string(),
                    authentication: InspectAuthentication::Pair {
                        token: pair_token.clone(),
                    },
                    scope: scope.clone(),
                    directory: directory.clone(),
                    expected_host_id: expected_host_id.clone(),
                    expected_workspace_id: expected_workspace_id.clone(),
                },
            };
            let mut req = Request::new(
                frame_to_proto(&inspect_req)
                    .map_err(|_| grpc_err("cannot encode Host inspect request"))?,
            );
            req.metadata_mut().insert("origin", origin_val.clone());
            let inspect_resp = tokio::time::timeout(DIAL_TIMEOUT, client.inspect(req))
                .await
                .map_err(|_| grpc_err("gRPC host inspect exceeded 10 seconds"))?
                .map_err(|status| grpc_err(format!("gRPC host inspect rejected ({:?})", status.code())))?;
            let inspected = frame_from_proto(inspect_resp.into_inner())
                .map_err(|_| grpc_err("gRPC host inspect reply is invalid"))?;
            let descriptor = match inspected {
                HostFrame::Inspected { result: Ok(descriptor), .. } => descriptor,
                HostFrame::Inspected {
                    result: Err(err), ..
                } => return Err(grpc_err(format!("gRPC host inspect denied: {}", err.message))),
                _ => return Err(grpc_err("unexpected inspect response frame")),
            };

            let (control_tx, control_rx) = mpsc::channel(32);
            let mut ctrl_req = Request::new(ReceiverStream::new(control_rx));
            ctrl_req.metadata_mut().insert("origin", origin_val.clone());
            ctrl_req.metadata_mut().insert(
                GRPC_PRIVATE_FILE_HEADER,
                MetadataValue::from_static(GRPC_PRIVATE_FILE_V1),
            );
            ctrl_req.metadata_mut().insert(
                GRPC_GLOB_IGNORE_HEADER,
                MetadataValue::from_static(GRPC_GLOB_IGNORE_V1),
            );
            ctrl_req.metadata_mut().insert(
                GRPC_GLOB_PATHS_HEADER,
                MetadataValue::from_static(GRPC_GLOB_PATHS_V1),
            );

            let pair_frame = HostFrame::Pair {
                token: pair_token,
                scope: scope.clone(),
                directory,
                expected_host_id,
                expected_workspace_id,
                expected_descriptor_digest: Some(descriptor.descriptor_digest.clone()),
                expected_workspace_root: Some(descriptor.workspace_root.clone()),
            };
            control_tx
                .send(
                    frame_to_proto_with_native_control_features(
                        &pair_frame,
                        NativeControlFeatures::default(),
                    )
                    .map_err(|_| grpc_err("cannot encode Host pair frame"))?,
                )
                .await
                .map_err(|_| grpc_err("gRPC host control stream closed before pairing"))?;

            let response = tokio::time::timeout(DIAL_TIMEOUT, client.control(ctrl_req))
                .await
                .map_err(|_| grpc_err("gRPC host control stream exceeded 10 seconds"))?
                .map_err(|status| grpc_err(format!("gRPC host control stream rejected ({:?})", status.code())))?;

            let mut execute_token = response
                .metadata()
                .get(GRPC_EXECUTE_TOKEN_HEADER)
                .filter(|v| v.to_str().is_ok_and(|s| !s.is_empty()))
                .cloned()
                .ok_or_else(|| grpc_err("gRPC host omitted execute token"))?;
            execute_token.set_sensitive(true);
            let glob_ignore = response
                .metadata()
                .get(GRPC_GLOB_IGNORE_HEADER)
                .and_then(|v| v.to_str().ok())
                == Some(GRPC_GLOB_IGNORE_V1);
            let glob_paths = response
                .metadata()
                .get(GRPC_GLOB_PATHS_HEADER)
                .and_then(|v| v.to_str().ok())
                == Some(GRPC_GLOB_PATHS_V1);
            let private_files = private_ack(response.metadata()).then(|| {
                Arc::new(PrivateReader::new(
                    channel.clone(),
                    &origin,
                    execute_token.clone(),
                )) as Arc<dyn PrivateFileReader>
            });

            let mut inbound = response.into_inner();
            let hello_proto = tokio::time::timeout(DIAL_TIMEOUT, inbound.message())
                .await
                .map_err(|_| grpc_err("gRPC host hello exceeded 10 seconds"))?
                .map_err(|status| grpc_err(format!("gRPC host hello failed ({:?})", status.code())))?
                .ok_or_else(|| grpc_err("gRPC host closed before Hello"))?;
            let (hello, _) = frame_from_proto_with_native_control_features(hello_proto)
                .map_err(|_| grpc_err("invalid Hello frame from gRPC host"))?;
            let (lease_generation, bridge_instance_id) = match hello {
                HostFrame::Hello {
                    descriptor: hello_desc,
                    lease_generation,
                    ..
                } => {
                    if hello_desc.descriptor_digest != descriptor.descriptor_digest {
                        return Err(grpc_err("gRPC host descriptor changed during pairing"));
                    }
                    (lease_generation, hello_desc.bridge_instance_id)
                }
                HostFrame::HandshakeRejected { error } => {
                    return Err(grpc_err(format!("gRPC host rejected pairing: {}", error.message)));
                }
                _ => return Err(grpc_err("unexpected handshake frame from gRPC host")),
            };

            let proxy = HostProxy::new(descriptor)
                .map_err(|err| grpc_err(format!("invalid HostDescriptor: {err}")))?;
            proxy
                .set_scope(scope)
                .map_err(|err| grpc_err(format!("invalid Host scope: {err}")))?;

            let generation = 1u64;
            let (outbound_tx, mut outbound_rx) = mpsc::channel::<HostFrame>(64);
            proxy
                .attach_route_with_native_capabilities(
                    outbound_tx,
                    generation,
                    lease_generation,
                    bridge_instance_id,
                    private_files,
                    (glob_ignore, glob_paths),
                    (false, false),
                    None,
                )
                .map_err(|err| grpc_err(format!("cannot attach HostProxy route: {err}")))?;

            let stop = CancellationToken::new();
            let worker_stop = stop.clone();
            let worker_proxy = Arc::clone(&proxy);
            tokio::spawn(async move {
                let reader_proxy = Arc::clone(&worker_proxy);
                let writer_proxy = Arc::clone(&worker_proxy);
                let writer = async move {
                    let mut tasks = JoinSet::<Result<(), String>>::new();
                    let mut calls = HashMap::<Id, (String, String, AbortHandle)>::new();
                    loop {
                        tokio::select! {
                            biased;
                            completed = tasks.join_next_with_id(), if !tasks.is_empty() => {
                                if let Some(completed) = completed {
                                    let (id, res) = match completed {
                                        Ok((id, r)) => (id, r),
                                        Err(e) => (e.id(), Err(format!("execute task stopped: {e}"))),
                                    };
                                    if let Some((req_id, op_id, _)) = calls.remove(&id)
                                        && let Err(msg) = res
                                    {
                                        writer_proxy.fail_request(generation, &req_id, &op_id, msg);
                                    }
                                }
                            }
                            frame = outbound_rx.recv() => {
                                let Some(frame) = frame else { break };
                                if let HostFrame::Request { request_id, operation_id, .. } = &frame {
                                    let proto = match frame_to_proto(&frame) {
                                        Ok(p) => p,
                                        Err(e) => {
                                            writer_proxy.fail_request(generation, request_id, operation_id, e.message);
                                            continue;
                                        }
                                    };
                                    let mut call = Request::new(proto);
                                    call.metadata_mut().insert("origin", origin_val.clone());
                                    call.metadata_mut().insert(GRPC_EXECUTE_TOKEN_HEADER, execute_token.clone());
                                    let child = tasks.spawn(execute_stream(
                                        client.clone(),
                                        call,
                                        Arc::clone(&writer_proxy),
                                        generation,
                                        request_id.clone(),
                                        operation_id.clone(),
                                    ));
                                    calls.insert(child.id(), (request_id.clone(), operation_id.clone(), child));
                                } else {
                                    if let HostFrame::Cancel { request_id, .. } = &frame {
                                        for (req_id, _, child) in calls.values() {
                                            if req_id == request_id {
                                                child.abort();
                                            }
                                        }
                                    }
                                    let Ok(proto) = frame_to_proto(&frame) else { break };
                                    if control_tx.send(proto).await.is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                };
                let reader = async move {
                    while let Ok(Some(proto)) = inbound.message().await {
                        let Ok(frame) = frame_from_proto(proto) else { break };
                        if !is_reply_frame(&frame) {
                            break;
                        }
                        if reader_proxy.receive(generation, frame).is_err() {
                            break;
                        }
                    }
                };
                tokio::select! {
                    biased;
                    _ = worker_stop.cancelled() => {}
                    _ = writer => {}
                    _ = reader => {}
                }
                worker_proxy.detach(generation);
            });

            proxy
                .reconcile_for_generation(generation)
                .await
                .map_err(|err| {
                    stop.cancel();
                    proxy.detach(generation);
                    grpc_err(format!("gRPC host reconciliation failed: {err}"))
                })?;

            Ok(Self {
                proxy,
                stop,
                generation,
            })
        })
    }

    #[getter]
    fn host_id(&self) -> String {
        self.proxy.descriptor().host_id.clone()
    }

    #[getter]
    fn workspace_id(&self) -> String {
        self.proxy.descriptor().workspace_id.clone()
    }

    #[getter]
    fn platform(&self) -> String {
        self.proxy.descriptor().platform.clone()
    }

    #[getter]
    fn is_connected(&self) -> bool {
        self.proxy.is_connected()
    }

    fn close<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let stop = self.stop.clone();
        let proxy = Arc::clone(&self.proxy);
        let generation = self.generation;
        future_into_py(py, async move {
            stop.cancel();
            proxy.detach(generation);
            Ok(())
        })
    }
}
