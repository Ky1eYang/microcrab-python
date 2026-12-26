//! Pluggable Host carriers: `NativeHost`, `Hostless`, and domain-frozen `PythonHost`.
use crate::callback::Cancellation;
use crate::native_error;
use async_trait::async_trait;
use bytes::Bytes;
use globset::{Glob, GlobSetBuilder};
use microcrab_embed::{EmbedError, EmbedHostConfig, ResourceLimits};
use microcrab_host_api::filesystem::{
    DirEntry, FileHandle, FileKind, FileMeta, FsApi, ListOptions, OpenOptions,
};
use microcrab_host_api::net::NetApi;
use microcrab_host_api::process::{ExitStatus, ProcessApi, ProcessHandle, ProcessSpec, ProcessState, ProcessStatus, Signal};
use microcrab_host_api::shell::ShellApi;
use microcrab_host_api::{
    BoxStream, Capabilities, ErrorCategory, FileMutation, GlobOutput, GlobRequest, GrepMatch,
    GrepOutput, GrepRequest, HandleId, Host, HostAPI, HostError, HostInfo, MAX_MUTATION_BYTES,
    MutationOutput, OpContext, OsFamily, Platform, ReadOutput, ReadRequest, ToolError, WriteOutput,
    WritePrecondition, WriteRequest,
};
use microcrab_host_native::NativeHost;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3_async_runtimes::TaskLocals;
use regex::RegexBuilder;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, UNIX_EPOCH};
use tokio::sync::{Mutex as AsyncMutex, watch};
use tokio_util::sync::CancellationToken;

const MAX_SANDBOX_REASON_BYTES: usize = 512;

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    format!("{digest:x}")
}

fn sanitize_reason(raw: &str) -> String {
    let clean: String = raw.chars().filter(|c| *c != '\0').collect();
    let trimmed = clean.trim();
    if trimmed.len() <= MAX_SANDBOX_REASON_BYTES {
        return trimmed.to_owned();
    }
    let mut end = MAX_SANDBOX_REASON_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    trimmed[..end].trim().to_owned()
}

/// Normalize a host-relative path into portable slash notation (`"."` for root).
/// Rejects NUL bytes, absolute escapes, and parent traversal (`..`) leaving the root.
pub(crate) fn normalize_rel_path(path: &Path) -> Result<String, HostError> {
    let raw = path
        .to_str()
        .ok_or_else(|| HostError::new(ErrorCategory::Permission, "path must be valid UTF-8"))?;
    if raw.contains('\0') {
        return Err(HostError::new(
            ErrorCategory::Permission,
            "path must not contain NUL bytes",
        ));
    }
    let replaced = raw.replace('\\', "/");
    if replaced.starts_with('/') {
        return Err(HostError::new(
            ErrorCategory::Permission,
            "absolute path outside virtual workspace root",
        ));
    }
    // Reject Windows drive-letter prefixes such as `C:...`.
    let bytes = replaced.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(HostError::new(
            ErrorCategory::Permission,
            "absolute drive path outside virtual workspace root",
        ));
    }
    let mut parts: Vec<&str> = Vec::new();
    for seg in replaced.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(HostError::new(
                        ErrorCategory::Permission,
                        "path escapes virtual workspace root",
                    ));
                }
            }
            other => parts.push(other),
        }
    }
    if parts.is_empty() {
        Ok(".".to_owned())
    } else {
        Ok(parts.join("/"))
    }
}

fn join_rel(parent: &str, name: &str) -> String {
    if parent == "." || parent.is_empty() {
        name.to_owned()
    } else {
        format!("{parent}/{name}")
    }
}

fn parent_rel(rel: &str) -> String {
    match rel.rsplit_once('/') {
        Some((p, _)) if !p.is_empty() => p.to_owned(),
        _ => ".".to_owned(),
    }
}

pub(crate) fn native_host_arc(
    workspace_root: PathBuf,
    max_memory_bytes: Option<u64>,
    capture_ring_bytes: Option<usize>,
) -> PyResult<Arc<dyn Host>> {
    let mut limits = ResourceLimits::default();
    if let Some(m) = max_memory_bytes {
        limits.max_memory_bytes = Some(m);
    }
    if let Some(m) = capture_ring_bytes {
        limits.capture_ring_bytes = m;
    }
    let host = NativeHost::new(&workspace_root, limits)
        .map_err(|err| native_error(EmbedError::Config(err.to_string())))?;
    Ok(Arc::new(host))
}

#[derive(Default)]
pub(crate) struct HostlessCarrier {
    description: Option<String>,
    capabilities: Capabilities,
}

impl HostlessCarrier {
    pub(crate) fn new(description: Option<String>) -> Self {
        Self {
            description,
            capabilities: Capabilities::default(),
        }
    }
}

impl ProcessApi for HostlessCarrier {}
impl ShellApi for HostlessCarrier {}
impl FsApi for HostlessCarrier {}
impl NetApi for HostlessCarrier {}

impl HostAPI for HostlessCarrier {
    fn platform(&self) -> Platform {
        Platform::Other
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }
}

#[async_trait]
impl Host for HostlessCarrier {
    fn info(&self) -> Result<HostInfo, ToolError> {
        Ok(HostInfo {
            os_family: OsFamily::Other,
            os: "hostless".into(),
            arch: "virtual".into(),
            shell: String::new(),
            path_separator: "/".into(),
            newline: "\n".into(),
            capabilities: Vec::new(),
            resources: None,
            virtual_shell: None,
            description: Some(
                self.description
                    .clone()
                    .unwrap_or_else(|| "No filesystem, process, shell or network execution ports.".into()),
            ),
        })
    }
}

#[derive(Deserialize)]
struct HostErrorWire {
    category: String,
    public_reason: String,
}

fn parse_host_error_category(raw: &str) -> ErrorCategory {
    match raw {
        "not_found" => ErrorCategory::NotFound,
        "permission" => ErrorCategory::Permission,
        "timeout" => ErrorCategory::Timeout,
        "cancelled" => ErrorCategory::Cancelled,
        "conflict" => ErrorCategory::Conflict,
        "unsupported" => ErrorCategory::Unsupported,
        _ => ErrorCategory::Io,
    }
}

fn map_py_host_err(py_err: PyErr) -> HostError {
    Python::attach(|py| {
        let value = py_err.value(py);
        if let Ok(json_str) = value.getattr("_microcrab_host_error")
            && let Ok(text) = json_str.extract::<String>()
            && let Ok(wire) = serde_json::from_str::<HostErrorWire>(&text)
        {
            let reason = sanitize_reason(&wire.public_reason);
            let category = parse_host_error_category(&wire.category);
            return HostError::new(category, reason.clone()).with_public_reason(&reason);
        }
        // Never leak raw Python exception messages or tracebacks across the Host boundary.
        HostError::new(ErrorCategory::Io, "python host callback failed")
            .with_public_reason("python host callback failed")
    })
}

fn map_host_to_tool_err(err: HostError) -> ToolError {
    match err.category {
        ErrorCategory::Permission => {
            if err.public_reason.as_deref() == Some("path escapes virtual workspace root")
                || err.public_reason.as_deref()
                    == Some("absolute path outside virtual workspace root")
            {
                ToolError::PathOutsideRoot
            } else {
                ToolError::Host(err)
            }
        }
        ErrorCategory::Cancelled => ToolError::Cancelled,
        ErrorCategory::Timeout => ToolError::Timeout,
        ErrorCategory::Unsupported => ToolError::Host(err),
        ErrorCategory::Conflict => ToolError::FileConflict,
        _ => ToolError::Host(err),
    }
}

#[derive(Deserialize)]
struct FsStatWire {
    kind: String,
    size: u64,
    #[serde(default)]
    modified_ms: Option<u64>,
}

#[derive(Deserialize)]
struct FsDirEntryWire {
    name: String,
    kind: String,
}

#[derive(Deserialize)]
struct ProcessResultWire {
    #[serde(default)]
    code: Option<i32>,
    #[serde(default)]
    stdout: Vec<u8>,
    #[serde(default)]
    stderr: Vec<u8>,
}

fn parse_file_kind(raw: &str) -> FileKind {
    match raw {
        "dir" | "directory" => FileKind::Directory,
        "symlink" => FileKind::Symlink,
        "file" => FileKind::File,
        _ => FileKind::Other,
    }
}

struct OpenFileState {
    rel: String,
    options: OpenOptions,
    buffer: Vec<u8>,
    dirty: bool,
    is_temp: bool,
}

struct SpawnedProcessState {
    stdout_rx: Option<tokio::sync::oneshot::Receiver<Vec<u8>>>,
    stderr_rx: Option<tokio::sync::oneshot::Receiver<Vec<u8>>>,
    status: Arc<Mutex<ProcessState>>,
    exit_code: Arc<Mutex<Option<ExitStatus>>>,
    watch_tx: watch::Sender<u64>,
    cancel: CancellationToken,
}

#[derive(Deserialize)]
pub(crate) struct PythonHostConfigWire {
    #[serde(default)]
    pub(crate) os_family: String,
    #[serde(default)]
    pub(crate) os: String,
    #[serde(default)]
    pub(crate) arch: String,
    #[serde(default)]
    pub(crate) shell: String,
    #[serde(default)]
    pub(crate) version_authority: Option<String>,
    #[serde(default)]
    pub(crate) description: Option<String>,
    #[serde(default)]
    pub(crate) has_fs: bool,
    #[serde(default)]
    pub(crate) has_process: bool,
}

pub(crate) struct PyHostAdapter {
    dispatch: Arc<Py<PyAny>>,
    locals: Arc<TaskLocals>,
    info: HostInfo,
    platform: Platform,
    capabilities: Capabilities,
    tool_caps: Vec<String>,
    version_authority: Option<String>,
    has_fs: bool,
    has_process: bool,
    next_handle: AtomicU64,
    files: Mutex<HashMap<u64, OpenFileState>>,
    write_lock: AsyncMutex<()>,
    processes: Mutex<HashMap<u64, SpawnedProcessState>>,
}

impl PyHostAdapter {
    pub(crate) fn new(
        dispatch: Py<PyAny>,
        locals: TaskLocals,
        cfg: PythonHostConfigWire,
    ) -> Self {
        let os_family = match cfg.os_family.as_str() {
            "unix" => OsFamily::Unix,
            "windows" => OsFamily::Windows,
            _ => OsFamily::Other,
        };
        let platform = match os_family {
            OsFamily::Unix => Platform::Linux,
            OsFamily::Windows => Platform::Windows,
            OsFamily::Other => Platform::Other,
        };
        let mut capabilities = Capabilities::default();
        let mut tool_caps = Vec::new();
        let mut wit_caps = Vec::new();
        if cfg.has_fs {
            for op in [
                "file_mutation",
                "filesystem.stat",
                "filesystem.list",
                "filesystem.open",
                "filesystem.read",
                "filesystem.write",
                "filesystem.fsync",
                "filesystem.close",
                "filesystem.mkdir",
                "filesystem.rename",
                "filesystem.remove",
                "filesystem.create-temp",
                "filesystem.atomic-write",
            ] {
                capabilities.supported_operations.insert(op.to_owned());
            }
            for tc in ["read", "write", "edit", "glob", "grep", "file_mutation"] {
                tool_caps.push(tc.to_owned());
            }
            wit_caps.push("fs".to_owned());
        }
        if cfg.has_process {
            for op in [
                "process.spawn",
                "process.status",
                "process.pid",
                "process.wait",
                "process.watch",
                "process.signal",
                "process.kill-tree",
                "process.stdout",
                "process.stderr",
                "process.write-stdin",
                "process.close-stdin",
                "process.release",
            ] {
                capabilities.supported_operations.insert(op.to_owned());
            }
            capabilities.process_kill_tree = true;
            wit_caps.push("process".to_owned());
        }
        let info = HostInfo {
            os_family,
            os: if cfg.os.is_empty() {
                "python-host".into()
            } else {
                cfg.os
            },
            arch: if cfg.arch.is_empty() {
                "virtual".into()
            } else {
                cfg.arch
            },
            shell: cfg.shell,
            path_separator: "/".into(),
            newline: "\n".into(),
            capabilities: wit_caps,
            resources: None,
            virtual_shell: None,
            description: cfg.description,
        };
        Self {
            dispatch: Arc::new(dispatch),
            locals: Arc::new(locals),
            info,
            platform,
            capabilities,
            tool_caps,
            version_authority: cfg.version_authority,
            has_fs: cfg.has_fs,
            has_process: cfg.has_process,
            next_handle: AtomicU64::new(1),
            files: Mutex::new(HashMap::new()),
            write_lock: AsyncMutex::new(()),
            processes: Mutex::new(HashMap::new()),
        }
    }

    async fn call_json(
        &self,
        op: &str,
        args_json: String,
        raw: Option<Vec<u8>>,
        cancel: CancellationToken,
    ) -> Result<String, HostError> {
        if cancel.is_cancelled() {
            return Err(HostError::known(
                ErrorCategory::Cancelled,
                "host operation cancelled",
            ));
        }
        let signal = cancel.child_token();
        let _guard = signal.clone().drop_guard();
        let fut = Python::attach(|py| {
            let py_bytes = raw
                .as_deref()
                .map(|b| PyBytes::new(py, b).into_any().unbind())
                .unwrap_or_else(|| py.None());
            let coro = self
                .dispatch
                .bind(py)
                .call1((op, args_json, py_bytes, Cancellation(signal)))?;
            pyo3_async_runtimes::into_future_with_locals(&self.locals, coro)
        })
        .map_err(map_py_host_err)?;
        let val = fut.await.map_err(map_py_host_err)?;
        if cancel.is_cancelled() {
            return Err(HostError::known(
                ErrorCategory::Cancelled,
                "host operation cancelled",
            ));
        }
        Python::attach(|py| val.extract::<String>(py)).map_err(map_py_host_err)
    }

    async fn call_bytes(
        &self,
        op: &str,
        args_json: String,
        cancel: CancellationToken,
    ) -> Result<Vec<u8>, HostError> {
        if cancel.is_cancelled() {
            return Err(HostError::known(
                ErrorCategory::Cancelled,
                "host operation cancelled",
            ));
        }
        let signal = cancel.child_token();
        let _guard = signal.clone().drop_guard();
        let fut = Python::attach(|py| {
            let coro = self
                .dispatch
                .bind(py)
                .call1((op, args_json, py.None(), Cancellation(signal)))?;
            pyo3_async_runtimes::into_future_with_locals(&self.locals, coro)
        })
        .map_err(map_py_host_err)?;
        let val = fut.await.map_err(map_py_host_err)?;
        if cancel.is_cancelled() {
            return Err(HostError::known(
                ErrorCategory::Cancelled,
                "host operation cancelled",
            ));
        }
        Python::attach(|py| val.extract::<Vec<u8>>(py)).map_err(map_py_host_err)
    }

    async fn fs_stat_rel(&self, ctx: &OpContext, rel: &str) -> Result<FileMeta, HostError> {
        if !self.has_fs {
            return Err(HostError::unsupported_known("filesystem.stat"));
        }
        let args = serde_json::json!({ "path": rel }).to_string();
        let raw = self.call_json("fs.stat", args, None, ctx.cancel.clone()).await?;
        let wire: FsStatWire = serde_json::from_str(&raw)
            .map_err(|_| HostError::new(ErrorCategory::Io, "invalid python fs.stat response"))?;
        Ok(FileMeta {
            kind: parse_file_kind(&wire.kind),
            size: wire.size,
            modified: wire
                .modified_ms
                .map(|ms| UNIX_EPOCH + Duration::from_millis(ms)),
        })
    }

    async fn fs_list_rel(&self, ctx: &OpContext, rel: &str) -> Result<Vec<DirEntry>, HostError> {
        if !self.has_fs {
            return Err(HostError::unsupported_known("filesystem.list"));
        }
        let args = serde_json::json!({ "path": rel }).to_string();
        let raw = self.call_json("fs.list_dir", args, None, ctx.cancel.clone()).await?;
        let wire: Vec<FsDirEntryWire> = serde_json::from_str(&raw)
            .map_err(|_| HostError::new(ErrorCategory::Io, "invalid python fs.list_dir response"))?;
        Ok(wire
            .into_iter()
            .map(|e| DirEntry {
                name: e.name,
                kind: parse_file_kind(&e.kind),
            })
            .collect())
    }

    async fn fs_read_rel(&self, ctx: &OpContext, rel: &str) -> Result<Vec<u8>, HostError> {
        if !self.has_fs {
            return Err(HostError::unsupported_known("filesystem.read"));
        }
        let args = serde_json::json!({ "path": rel }).to_string();
        let data = self.call_bytes("fs.read_bytes", args, ctx.cancel.clone()).await?;
        if data.len() > MAX_MUTATION_BYTES {
            return Err(HostError::new(
                ErrorCategory::Io,
                "virtual file exceeds byte limit",
            ));
        }
        Ok(data)
    }

    async fn fs_write_rel(
        &self,
        ctx: &OpContext,
        rel: &str,
        data: Vec<u8>,
        create: bool,
        truncate: bool,
        exclusive: bool,
    ) -> Result<(), HostError> {
        if !self.has_fs {
            return Err(HostError::unsupported_known("filesystem.write"));
        }
        if data.len() > MAX_MUTATION_BYTES {
            return Err(HostError::new(
                ErrorCategory::Io,
                "write payload exceeds byte limit",
            ));
        }
        let args = serde_json::json!({
            "path": rel,
            "create": create,
            "truncate": truncate,
            "exclusive": exclusive,
        })
        .to_string();
        let _ = self
            .call_json("fs.write_bytes", args, Some(data), ctx.cancel.clone())
            .await?;
        Ok(())
    }

    async fn walk_files(
        &self,
        ctx: &OpContext,
        root_rel: &str,
        include_hidden: bool,
        include_directories: bool,
        max_entries: usize,
    ) -> Result<Vec<(String, FileKind)>, HostError> {
        let mut out = Vec::new();
        let mut stack = vec![root_rel.to_owned()];
        while let Some(dir) = stack.pop() {
            ctx.check()?;
            let entries = self.fs_list_rel(ctx, &dir).await?;
            for entry in entries {
                if !include_hidden && entry.name.starts_with('.') {
                    continue;
                }
                let child_rel = join_rel(&dir, &entry.name);
                match entry.kind {
                    FileKind::Directory => {
                        if include_directories {
                            out.push((child_rel.clone(), FileKind::Directory));
                        }
                        stack.push(child_rel);
                    }
                    FileKind::File => {
                        out.push((child_rel, FileKind::File));
                    }
                    other => {
                        if include_directories {
                            out.push((child_rel, other));
                        }
                    }
                }
                if out.len() >= max_entries {
                    return Ok(out);
                }
            }
        }
        Ok(out)
    }

    fn alloc_handle(&self) -> HandleId {
        HandleId(self.next_handle.fetch_add(1, Ordering::SeqCst))
    }

    fn is_non_empty_valid_write(rel: &str) -> Result<(), ToolError> {
        if rel == "." || rel.is_empty() {
            return Err(ToolError::invalid_request("file path cannot be workspace root"));
        }
        Ok(())
    }
}

#[async_trait]
impl FsApi for PyHostAdapter {
    fn supports_file_read(&self) -> bool {
        self.has_fs
    }

    async fn read_file_into(
        &self,
        ctx: &OpContext,
        path: &Path,
        output: &mut (dyn tokio::io::AsyncWrite + Unpin + Send),
    ) -> Result<(), HostError> {
        use tokio::io::AsyncWriteExt;
        ctx.check()?;
        let rel = normalize_rel_path(path)?;
        let data = self.fs_read_rel(ctx, &rel).await?;
        output.write_all(&data).await?;
        output.flush().await?;
        Ok(())
    }

    async fn stat(&self, ctx: &OpContext, path: &Path) -> Result<FileMeta, HostError> {
        ctx.check()?;
        let rel = normalize_rel_path(path)?;
        self.fs_stat_rel(ctx, &rel).await
    }

    async fn list(
        &self,
        ctx: &OpContext,
        path: &Path,
        options: ListOptions,
    ) -> Result<Vec<DirEntry>, HostError> {
        ctx.check()?;
        let rel = normalize_rel_path(path)?;
        if !options.recursive {
            let entries = self.fs_list_rel(ctx, &rel).await?;
            return Ok(entries
                .into_iter()
                .filter(|e| options.include_hidden || !e.name.starts_with('.'))
                .collect());
        }
        let mut results = Vec::new();
        let mut stack: Vec<(String, u32)> = vec![(rel.clone(), 0)];
        while let Some((dir, depth)) = stack.pop() {
            ctx.check()?;
            if let Some(max_depth) = options.depth
                && depth >= max_depth
            {
                continue;
            }
            for entry in self.fs_list_rel(ctx, &dir).await? {
                if !options.include_hidden && entry.name.starts_with('.') {
                    continue;
                }
                let child = join_rel(&dir, &entry.name);
                let display_name = if rel == "." {
                    child.clone()
                } else {
                    child
                        .strip_prefix(&format!("{rel}/"))
                        .unwrap_or(&child)
                        .to_owned()
                };
                if entry.kind == FileKind::Directory {
                    stack.push((child, depth + 1));
                }
                results.push(DirEntry {
                    name: display_name,
                    kind: entry.kind,
                });
            }
        }
        Ok(results)
    }

    async fn open(
        &self,
        ctx: &OpContext,
        path: &Path,
        options: OpenOptions,
    ) -> Result<FileHandle, HostError> {
        if !self.has_fs {
            return Err(HostError::unsupported_known("filesystem.open"));
        }
        ctx.check()?;
        let rel = normalize_rel_path(path)?;
        if rel == "." {
            return Err(HostError::new(
                ErrorCategory::Io,
                "cannot open workspace root as file",
            ));
        }
        let existing = self.fs_read_rel(ctx, &rel).await;
        let buffer = match existing {
            Ok(bytes) => {
                if options.exclusive && options.create {
                    return Err(HostError::new(
                        ErrorCategory::Conflict,
                        "file already exists",
                    ));
                }
                if options.truncate && options.write {
                    Vec::new()
                } else {
                    bytes
                }
            }
            Err(err) if err.category == ErrorCategory::NotFound => {
                if !options.create {
                    return Err(err);
                }
                self.fs_write_rel(ctx, &rel, Vec::new(), true, true, options.exclusive)
                    .await?;
                Vec::new()
            }
            Err(err) => return Err(err),
        };
        let dirty = options.truncate && options.write;
        let id = self.alloc_handle();
        self.files.lock().unwrap_or_else(|e| e.into_inner()).insert(
            id.0,
            OpenFileState {
                rel,
                options,
                buffer,
                dirty,
                is_temp: false,
            },
        );
        Ok(FileHandle(id))
    }

    async fn read(
        &self,
        ctx: &OpContext,
        handle: FileHandle,
        offset: u64,
        len: usize,
    ) -> Result<Bytes, HostError> {
        ctx.check()?;
        let files = self.files.lock().unwrap_or_else(|e| e.into_inner());
        let state = files.get(&handle.0.0).ok_or_else(|| {
            HostError::new(ErrorCategory::NotFound, "file handle is invalid or closed")
        })?;
        let start = usize::try_from(offset).unwrap_or(state.buffer.len());
        if start >= state.buffer.len() {
            return Ok(Bytes::new());
        }
        let end = start.saturating_add(len).min(state.buffer.len());
        Ok(Bytes::copy_from_slice(&state.buffer[start..end]))
    }

    async fn write(
        &self,
        ctx: &OpContext,
        handle: FileHandle,
        offset: u64,
        data: Bytes,
    ) -> Result<usize, HostError> {
        ctx.check()?;
        let mut files = self.files.lock().unwrap_or_else(|e| e.into_inner());
        let state = files.get_mut(&handle.0.0).ok_or_else(|| {
            HostError::new(ErrorCategory::NotFound, "file handle is invalid or closed")
        })?;
        if !state.options.write {
            return Err(HostError::new(
                ErrorCategory::Permission,
                "file handle is not writable",
            ));
        }
        let start = if state.options.append {
            state.buffer.len()
        } else {
            usize::try_from(offset).unwrap_or(state.buffer.len())
        };
        let end = start.saturating_add(data.len());
        if end > MAX_MUTATION_BYTES {
            return Err(HostError::new(
                ErrorCategory::Io,
                "write exceeds maximum file size",
            ));
        }
        if end > state.buffer.len() {
            state.buffer.resize(end, 0);
        }
        state.buffer[start..end].copy_from_slice(&data);
        state.dirty = true;
        Ok(data.len())
    }

    async fn fsync(&self, ctx: &OpContext, handle: FileHandle) -> Result<(), HostError> {
        ctx.check()?;
        let (rel, data, dirty) = {
            let files = self.files.lock().unwrap_or_else(|e| e.into_inner());
            let state = files.get(&handle.0.0).ok_or_else(|| {
                HostError::new(ErrorCategory::NotFound, "file handle is invalid or closed")
            })?;
            (state.rel.clone(), state.buffer.clone(), state.dirty)
        };
        if dirty {
            self.fs_write_rel(ctx, &rel, data, true, true, false)
                .await?;
            if let Some(state) = self
                .files
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get_mut(&handle.0.0)
            {
                state.dirty = false;
            }
        }
        Ok(())
    }

    async fn close(&self, ctx: &OpContext, handle: FileHandle) -> Result<(), HostError> {
        let removed = self
            .files
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&handle.0.0);
        let Some(state) = removed else {
            return Ok(());
        };
        if state.dirty && state.options.write {
            self.fs_write_rel(ctx, &state.rel, state.buffer, true, true, false)
                .await?;
        }
        let _ = state.is_temp;
        Ok(())
    }

    async fn mkdir(&self, ctx: &OpContext, path: &Path, recursive: bool) -> Result<(), HostError> {
        if !self.has_fs {
            return Err(HostError::unsupported_known("filesystem.mkdir"));
        }
        ctx.check()?;
        let rel = normalize_rel_path(path)?;
        let args = serde_json::json!({ "path": rel, "parents": recursive }).to_string();
        let _ = self
            .call_json("fs.mkdir", args, None, ctx.cancel.clone())
            .await?;
        Ok(())
    }

    async fn rename(&self, ctx: &OpContext, from: &Path, to: &Path) -> Result<(), HostError> {
        if !self.has_fs {
            return Err(HostError::unsupported_known("filesystem.rename"));
        }
        ctx.check()?;
        let src = normalize_rel_path(from)?;
        let dst = normalize_rel_path(to)?;
        let args = serde_json::json!({ "src": src, "dst": dst }).to_string();
        let _ = self
            .call_json("fs.rename", args, None, ctx.cancel.clone())
            .await?;
        Ok(())
    }

    async fn remove(&self, ctx: &OpContext, path: &Path, recursive: bool) -> Result<(), HostError> {
        if !self.has_fs {
            return Err(HostError::unsupported_known("filesystem.remove"));
        }
        ctx.check()?;
        let rel = normalize_rel_path(path)?;
        let args = serde_json::json!({ "path": rel, "recursive": recursive }).to_string();
        let _ = self
            .call_json("fs.remove", args, None, ctx.cancel.clone())
            .await?;
        Ok(())
    }

    async fn create_temp(&self, ctx: &OpContext, dir: &Path) -> Result<(PathBuf, FileHandle), HostError> {
        if !self.has_fs {
            return Err(HostError::unsupported_known("filesystem.create-temp"));
        }
        ctx.check()?;
        let dir_rel = normalize_rel_path(dir)?;
        let name = format!(".microcrab-tmp-{}", uuid::Uuid::new_v4().simple());
        let temp_rel = join_rel(&dir_rel, &name);
        self.fs_write_rel(ctx, &temp_rel, Vec::new(), true, true, true)
            .await?;
        let id = self.alloc_handle();
        self.files.lock().unwrap_or_else(|e| e.into_inner()).insert(
            id.0,
            OpenFileState {
                rel: temp_rel.clone(),
                options: OpenOptions {
                    read: true,
                    write: true,
                    create: true,
                    truncate: true,
                    append: false,
                    exclusive: true,
                },
                buffer: Vec::new(),
                dirty: false,
                is_temp: true,
            },
        );
        Ok((PathBuf::from(temp_rel), FileHandle(id)))
    }
}

#[async_trait]
impl ProcessApi for PyHostAdapter {
    async fn spawn(&self, ctx: &OpContext, spec: ProcessSpec) -> Result<ProcessHandle, HostError> {
        if !self.has_process {
            return Err(HostError::unsupported_known("process.spawn"));
        }
        ctx.check()?;
        let cwd_rel = match &spec.cwd {
            Some(c) => normalize_rel_path(c)?,
            None => ".".to_owned(),
        };
        let mut command = Vec::with_capacity(1 + spec.args.len());
        command.push(spec.program.clone());
        command.extend(spec.args.clone());
        let env_map: BTreeMap<String, String> = spec.env.clone().into_iter().collect();

        let id = self.alloc_handle();
        let (stdout_tx, stdout_rx) = tokio::sync::oneshot::channel();
        let (stderr_tx, stderr_rx) = tokio::sync::oneshot::channel();
        let status = Arc::new(Mutex::new(ProcessState::Running));
        let exit_code = Arc::new(Mutex::new(None));
        let (watch_tx, _) = watch::channel(0u64);
        let proc_cancel = CancellationToken::new();

        self.processes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                id.0,
                SpawnedProcessState {
                    stdout_rx: Some(stdout_rx),
                    stderr_rx: Some(stderr_rx),
                    status: Arc::clone(&status),
                    exit_code: Arc::clone(&exit_code),
                    watch_tx: watch_tx.clone(),
                    cancel: proc_cancel.clone(),
                },
            );

        let args_json = serde_json::json!({
            "command": command,
            "cwd": cwd_rel,
            "env": env_map,
        })
        .to_string();
        let dispatch = Arc::clone(&self.dispatch);
        let locals = Arc::clone(&self.locals);
        let status_bg = Arc::clone(&status);
        let exit_bg = Arc::clone(&exit_code);
        tokio::spawn(async move {
            let signal = proc_cancel.child_token();
            let _guard = signal.clone().drop_guard();
            let fut = Python::attach(|py| {
                let coro = dispatch.bind(py).call1((
                    "process.exec",
                    args_json,
                    PyBytes::new(py, &[]).into_any().unbind(),
                    Cancellation(signal),
                ))?;
                pyo3_async_runtimes::into_future_with_locals(&locals, coro)
            });
            let result: Result<ProcessResultWire, HostError> = match fut {
                Ok(f) => match f.await.map_err(map_py_host_err) {
                    Ok(val) => Python::attach(|py| val.extract::<String>(py))
                        .map_err(map_py_host_err)
                        .and_then(|text| {
                            serde_json::from_str(&text).map_err(|_| {
                                HostError::new(ErrorCategory::Io, "invalid process.exec response")
                            })
                        }),
                    Err(e) => Err(e),
                },
                Err(e) => Err(map_py_host_err(e)),
            };
            match result {
                Ok(wire) => {
                    let _ = stdout_tx.send(wire.stdout);
                    let _ = stderr_tx.send(wire.stderr);
                    let exit = ExitStatus {
                        code: wire.code,
                        signal: None,
                    };
                    *exit_bg.lock().unwrap_or_else(|e| e.into_inner()) = Some(exit);
                    *status_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                        ProcessState::Exited { status: exit };
                }
                Err(_) => {
                    let _ = stdout_tx.send(Vec::new());
                    let _ = stderr_tx.send(Vec::new());
                    let exit = ExitStatus {
                        code: Some(1),
                        signal: None,
                    };
                    *exit_bg.lock().unwrap_or_else(|e| e.into_inner()) = Some(exit);
                    *status_bg.lock().unwrap_or_else(|e| e.into_inner()) =
                        ProcessState::Exited { status: exit };
                }
            }
            watch_tx.send_modify(|n| *n = n.saturating_add(1));
        });

        Ok(ProcessHandle(id))
    }

    fn has_running_processes(&self) -> bool {
        self.processes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .any(|p| matches!(*p.status.lock().unwrap_or_else(|e| e.into_inner()), ProcessState::Running))
    }

    fn watch(&self, handle: ProcessHandle) -> Result<watch::Receiver<u64>, HostError> {
        let procs = self.processes.lock().unwrap_or_else(|e| e.into_inner());
        let proc_state = procs
            .get(&handle.0.0)
            .ok_or_else(|| HostError::new(ErrorCategory::NotFound, "unknown process handle"))?;
        Ok(proc_state.watch_tx.subscribe())
    }

    async fn status(&self, ctx: &OpContext, handle: ProcessHandle) -> Result<ProcessStatus, HostError> {
        ctx.check()?;
        let procs = self.processes.lock().unwrap_or_else(|e| e.into_inner());
        let proc_state = procs
            .get(&handle.0.0)
            .ok_or_else(|| HostError::new(ErrorCategory::NotFound, "unknown process handle"))?;
        let state = proc_state
            .status
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        Ok(ProcessStatus {
            state,
            pid: None,
            elapsed_s: 0,
        })
    }

    async fn wait(&self, ctx: &OpContext, handle: ProcessHandle) -> Result<ExitStatus, HostError> {
        ctx.check()?;
        let (exit_arc, mut rx) = {
            let procs = self.processes.lock().unwrap_or_else(|e| e.into_inner());
            let proc_state = procs
                .get(&handle.0.0)
                .ok_or_else(|| HostError::new(ErrorCategory::NotFound, "unknown process handle"))?;
            (Arc::clone(&proc_state.exit_code), proc_state.watch_tx.subscribe())
        };
        loop {
            if let Some(code) = *exit_arc.lock().unwrap_or_else(|e| e.into_inner()) {
                return Ok(code);
            }
            tokio::select! {
                _ = ctx.cancel.cancelled() => return Err(HostError::known(ErrorCategory::Cancelled, "wait cancelled")),
                changed = rx.changed() => {
                    if changed.is_err() {
                        return Ok(ExitStatus { code: Some(1), signal: None });
                    }
                }
            }
        }
    }

    async fn signal(&self, ctx: &OpContext, handle: ProcessHandle, _signal: Signal) -> Result<(), HostError> {
        ctx.check()?;
        if let Some(p) = self
            .processes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&handle.0.0)
        {
            p.cancel.cancel();
            return Ok(());
        }
        Err(HostError::new(ErrorCategory::NotFound, "unknown process handle"))
    }

    async fn kill_tree(&self, ctx: &OpContext, handle: ProcessHandle, _force: bool) -> Result<(), HostError> {
        self.signal(ctx, handle, Signal::Kill).await
    }

    fn stdout(&self, handle: ProcessHandle) -> Result<BoxStream<Bytes>, HostError> {
        let mut procs = self.processes.lock().unwrap_or_else(|e| e.into_inner());
        let proc_state = procs
            .get_mut(&handle.0.0)
            .ok_or_else(|| HostError::new(ErrorCategory::NotFound, "unknown process handle"))?;
        let rx = proc_state
            .stdout_rx
            .take()
            .ok_or_else(|| HostError::new(ErrorCategory::Conflict, "stdout already taken"))?;
        Ok(Box::pin(futures_util::stream::once(async move {
            match rx.await {
                Ok(data) => Ok(Bytes::from(data)),
                Err(_) => Ok(Bytes::new()),
            }
        })))
    }

    fn stderr(&self, handle: ProcessHandle) -> Result<BoxStream<Bytes>, HostError> {
        let mut procs = self.processes.lock().unwrap_or_else(|e| e.into_inner());
        let proc_state = procs
            .get_mut(&handle.0.0)
            .ok_or_else(|| HostError::new(ErrorCategory::NotFound, "unknown process handle"))?;
        let rx = proc_state
            .stderr_rx
            .take()
            .ok_or_else(|| HostError::new(ErrorCategory::Conflict, "stderr already taken"))?;
        Ok(Box::pin(futures_util::stream::once(async move {
            match rx.await {
                Ok(data) => Ok(Bytes::from(data)),
                Err(_) => Ok(Bytes::new()),
            }
        })))
    }

    async fn write_stdin(&self, _ctx: &OpContext, _handle: ProcessHandle, _data: Bytes) -> Result<(), HostError> {
        Err(HostError::unsupported_known("process.write_stdin"))
    }

    async fn close_stdin(&self, _ctx: &OpContext, _handle: ProcessHandle) -> Result<(), HostError> {
        Ok(())
    }

    async fn release(&self, _ctx: &OpContext, handle: ProcessHandle) -> Result<(), HostError> {
        if let Some(p) = self
            .processes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&handle.0.0)
        {
            p.cancel.cancel();
        }
        Ok(())
    }
}

impl ShellApi for PyHostAdapter {}
impl NetApi for PyHostAdapter {}

impl HostAPI for PyHostAdapter {
    fn platform(&self) -> Platform {
        self.platform
    }

    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }
}

#[async_trait]
impl Host for PyHostAdapter {
    fn file_version_authority(&self) -> Option<String> {
        self.version_authority.clone()
    }

    fn tool_capabilities(&self) -> Vec<String> {
        self.tool_caps.clone()
    }

    fn info(&self) -> Result<HostInfo, ToolError> {
        Ok(self.info.clone())
    }

    async fn normalize_resource(
        &self,
        path: PathBuf,
        cancellation: CancellationToken,
    ) -> Result<String, ToolError> {
        if cancellation.is_cancelled() {
            return Err(ToolError::Cancelled);
        }
        normalize_rel_path(&path).map_err(map_host_to_tool_err)
    }

    async fn read_file(
        &self,
        path: PathBuf,
        max_bytes: usize,
        cancellation: CancellationToken,
    ) -> Result<Vec<u8>, ToolError> {
        if !self.has_fs {
            return Err(ToolError::unsupported("read_file"));
        }
        let ctx = OpContext {
            cancel: cancellation,
            ..OpContext::default()
        };
        let rel = normalize_rel_path(&path).map_err(map_host_to_tool_err)?;
        let data = self
            .fs_read_rel(&ctx, &rel)
            .await
            .map_err(map_host_to_tool_err)?;
        if data.len() > max_bytes {
            return Err(ToolError::FileLimit);
        }
        Ok(data)
    }

    async fn read_text(
        &self,
        request: ReadRequest,
        cancellation: CancellationToken,
    ) -> Result<ReadOutput, ToolError> {
        if !self.has_fs {
            return Err(ToolError::unsupported("read"));
        }
        let ctx = OpContext {
            cancel: cancellation,
            ..OpContext::default()
        };
        let rel = normalize_rel_path(&request.path).map_err(map_host_to_tool_err)?;
        let bytes = self
            .fs_read_rel(&ctx, &rel)
            .await
            .map_err(map_host_to_tool_err)?;
        let version = sha256_hex(&bytes);
        let text = String::from_utf8(bytes)
            .map_err(|_| ToolError::invalid_request("file is not valid UTF-8"))?;
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let start_idx = request.offset_line.saturating_sub(1);
        let mut out = String::new();
        let mut next_line: Option<usize> = None;
        let mut truncated = false;
        for (taken, (idx, line)) in lines.iter().enumerate().skip(start_idx).enumerate() {
            if taken >= request.max_lines {
                next_line = Some(idx + 1);
                truncated = true;
                break;
            }
            if out.len().saturating_add(line.len()) > request.max_bytes {
                if taken == 0 {
                    return Err(ToolError::FileLimit);
                }
                next_line = Some(idx + 1);
                truncated = true;
                break;
            }
            out.push_str(line);
        }
        Ok(ReadOutput {
            content: out,
            start_line: request.offset_line.max(1),
            next_line,
            truncated,
            version,
        })
    }

    async fn write(
        &self,
        request: WriteRequest,
        cancellation: CancellationToken,
    ) -> Result<WriteOutput, ToolError> {
        if !self.has_fs {
            return Err(ToolError::unsupported("write"));
        }
        let _guard = self.write_lock.lock().await;
        let ctx = OpContext {
            cancel: cancellation,
            ..OpContext::default()
        };
        let rel = normalize_rel_path(&request.path).map_err(map_host_to_tool_err)?;
        Self::is_non_empty_valid_write(&rel)?;
        let current = self.fs_read_rel(&ctx, &rel).await;
        match (&request.precondition, current) {
            (WritePrecondition::Missing, Err(e)) if e.category == ErrorCategory::NotFound => {}
            (WritePrecondition::Missing, Ok(_)) => return Err(ToolError::FileConflict),
            (WritePrecondition::Version(expected), Ok(bytes)) => {
                if sha256_hex(&bytes) != expected.to_ascii_lowercase() {
                    return Err(ToolError::FileConflict);
                }
            }
            (WritePrecondition::Version(_), Err(e)) => return Err(map_host_to_tool_err(e)),
            (WritePrecondition::Missing, Err(e)) => return Err(map_host_to_tool_err(e)),
        }
        let bytes = request.content.into_bytes();
        let len = bytes.len();
        let version = sha256_hex(&bytes);
        self.fs_write_rel(&ctx, &rel, bytes, true, true, false)
            .await
            .map_err(map_host_to_tool_err)?;
        Ok(WriteOutput { version, bytes: len })
    }

    async fn preflight_mutations(
        &self,
        mutations: Vec<FileMutation>,
        cancellation: CancellationToken,
    ) -> Result<Vec<FileMutation>, ToolError> {
        if !self.has_fs {
            return Err(ToolError::unsupported("file_mutation"));
        }
        if cancellation.is_cancelled() {
            return Err(ToolError::Cancelled);
        }
        let mut normalized = Vec::with_capacity(mutations.len());
        for m in mutations {
            match m {
                FileMutation::Write(w) => {
                    let rel = normalize_rel_path(&w.path).map_err(map_host_to_tool_err)?;
                    Self::is_non_empty_valid_write(&rel)?;
                    normalized.push(FileMutation::Write(WriteRequest {
                        path: PathBuf::from(rel),
                        ..w
                    }));
                }
                FileMutation::Delete(d) => {
                    let rel = normalize_rel_path(&d.path).map_err(map_host_to_tool_err)?;
                    Self::is_non_empty_valid_write(&rel)?;
                    normalized.push(FileMutation::Delete(microcrab_host_api::DeleteRequest {
                        path: PathBuf::from(rel),
                        ..d
                    }));
                }
                FileMutation::Move(mv) => {
                    let src = normalize_rel_path(&mv.path).map_err(map_host_to_tool_err)?;
                    let dst = normalize_rel_path(&mv.destination).map_err(map_host_to_tool_err)?;
                    Self::is_non_empty_valid_write(&src)?;
                    Self::is_non_empty_valid_write(&dst)?;
                    normalized.push(FileMutation::Move(microcrab_host_api::MoveRequest {
                        path: PathBuf::from(src),
                        destination: PathBuf::from(dst),
                        ..mv
                    }));
                }
            }
        }
        Ok(normalized)
    }

    async fn mutate(
        &self,
        mutation: FileMutation,
        cancellation: CancellationToken,
    ) -> Result<MutationOutput, ToolError> {
        if !self.has_fs {
            return Err(ToolError::unsupported("file_mutation"));
        }
        let _guard = self.write_lock.lock().await;
        let ctx = OpContext {
            cancel: cancellation,
            ..OpContext::default()
        };
        match mutation {
            FileMutation::Write(w) => {
                let rel = normalize_rel_path(&w.path).map_err(map_host_to_tool_err)?;
                Self::is_non_empty_valid_write(&rel)?;
                let current = self.fs_read_rel(&ctx, &rel).await;
                match (&w.precondition, current) {
                    (WritePrecondition::Missing, Err(e)) if e.category == ErrorCategory::NotFound => {}
                    (WritePrecondition::Missing, Ok(_)) => return Err(ToolError::FileConflict),
                    (WritePrecondition::Version(exp), Ok(bytes)) => {
                        if sha256_hex(&bytes) != exp.to_ascii_lowercase() {
                            return Err(ToolError::FileConflict);
                        }
                    }
                    (_, Err(e)) => return Err(map_host_to_tool_err(e)),
                }
                let data = w.content.into_bytes();
                let bytes = data.len();
                let version = sha256_hex(&data);
                self.fs_write_rel(&ctx, &rel, data, true, true, false)
                    .await
                    .map_err(map_host_to_tool_err)?;
                Ok(MutationOutput {
                    version: Some(version),
                    bytes,
                    source_removed: false,
                    destination_written: true,
                    diagnostic: None,
                })
            }
            FileMutation::Delete(d) => {
                let rel = normalize_rel_path(&d.path).map_err(map_host_to_tool_err)?;
                Self::is_non_empty_valid_write(&rel)?;
                let bytes = self
                    .fs_read_rel(&ctx, &rel)
                    .await
                    .map_err(map_host_to_tool_err)?;
                if sha256_hex(&bytes) != d.expected_version.to_ascii_lowercase() {
                    return Err(ToolError::FileConflict);
                }
                self.remove(&ctx, Path::new(&rel), false)
                    .await
                    .map_err(map_host_to_tool_err)?;
                Ok(MutationOutput {
                    version: None,
                    bytes: 0,
                    source_removed: true,
                    destination_written: false,
                    diagnostic: None,
                })
            }
            FileMutation::Move(mv) => {
                let src = normalize_rel_path(&mv.path).map_err(map_host_to_tool_err)?;
                let dst = normalize_rel_path(&mv.destination).map_err(map_host_to_tool_err)?;
                Self::is_non_empty_valid_write(&src)?;
                Self::is_non_empty_valid_write(&dst)?;
                let src_bytes = self
                    .fs_read_rel(&ctx, &src)
                    .await
                    .map_err(map_host_to_tool_err)?;
                if sha256_hex(&src_bytes) != mv.expected_version.to_ascii_lowercase() {
                    return Err(ToolError::FileConflict);
                }
                match self.fs_stat_rel(&ctx, &dst).await {
                    Ok(_) => return Err(ToolError::FileConflict),
                    Err(e) if e.category == ErrorCategory::NotFound => {}
                    Err(e) => return Err(map_host_to_tool_err(e)),
                }
                let _ = parent_rel(&dst);
                let data = mv.content.into_bytes();
                let bytes = data.len();
                let version = sha256_hex(&data);
                self.fs_write_rel(&ctx, &dst, data, true, true, true)
                    .await
                    .map_err(map_host_to_tool_err)?;
                let remove_res = self.remove(&ctx, Path::new(&src), false).await;
                let (source_removed, diagnostic) = match remove_res {
                    Ok(()) => (true, None),
                    Err(_) => (false, Some("destination written but source removal failed".into())),
                };
                Ok(MutationOutput {
                    version: Some(version),
                    bytes,
                    source_removed,
                    destination_written: true,
                    diagnostic,
                })
            }
        }
    }

    async fn glob(
        &self,
        request: GlobRequest,
        cancellation: CancellationToken,
    ) -> Result<GlobOutput, ToolError> {
        if !self.has_fs {
            return Err(ToolError::unsupported("glob"));
        }
        let ctx = OpContext {
            cancel: cancellation,
            ..OpContext::default()
        };
        let root_rel = normalize_rel_path(&request.root).map_err(map_host_to_tool_err)?;
        let glob = Glob::new(&request.pattern)
            .map_err(|_| ToolError::invalid_request("invalid glob pattern"))?;
        let mut builder = GlobSetBuilder::new();
        builder.add(glob);
        let matcher = builder
            .build()
            .map_err(|_| ToolError::invalid_request("invalid glob set"))?;
        let all = self
            .walk_files(
                &ctx,
                &root_rel,
                request.include_hidden,
                request.include_directories,
                4096,
            )
            .await
            .map_err(map_host_to_tool_err)?;
        let mut entries = Vec::new();
        let mut truncated = false;
        for (full_rel, kind) in all {
            let rel_to_root = if root_rel == "." {
                full_rel.as_str()
            } else {
                full_rel
                    .strip_prefix(&format!("{root_rel}/"))
                    .unwrap_or(full_rel.as_str())
            };
            if matcher.is_match(rel_to_root) {
                if entries.len() >= request.max_results {
                    truncated = true;
                    break;
                }
                let entry_kind = match kind {
                    FileKind::Directory => microcrab_host_api::GlobEntryKind::Directory,
                    FileKind::Symlink => microcrab_host_api::GlobEntryKind::Symlink,
                    _ => microcrab_host_api::GlobEntryKind::File,
                };
                entries.push(microcrab_host_api::GlobEntry {
                    path: PathBuf::from(full_rel),
                    kind: entry_kind,
                });
            }
        }
        entries.sort_by(|a, b| a.path.cmp(&b.path));
        Ok(GlobOutput { entries, truncated })
    }

    async fn grep(
        &self,
        request: GrepRequest,
        cancellation: CancellationToken,
    ) -> Result<GrepOutput, ToolError> {
        if !self.has_fs {
            return Err(ToolError::unsupported("grep"));
        }
        let ctx = OpContext {
            cancel: cancellation,
            ..OpContext::default()
        };
        let root_rel = normalize_rel_path(&request.root).map_err(map_host_to_tool_err)?;
        let regex = if request.literal {
            RegexBuilder::new(&regex::escape(&request.pattern))
        } else {
            RegexBuilder::new(&request.pattern)
        }
        .case_insensitive(!request.case_sensitive)
        .build()
        .map_err(|_| ToolError::invalid_request("invalid grep pattern"))?;
        let glob_matcher = match &request.include_glob {
            Some(pat) if !pat.trim().is_empty() => {
                let mut b = GlobSetBuilder::new();
                b.add(Glob::new(pat).map_err(|_| ToolError::invalid_request("invalid glob"))?);
                Some(b.build().map_err(|_| ToolError::invalid_request("invalid glob set"))?)
            }
            _ => None,
        };
        let files = self
            .walk_files(&ctx, &root_rel, false, false, 4096)
            .await
            .map_err(map_host_to_tool_err)?;
        let mut matches = Vec::new();
        let mut total_bytes = 0usize;
        let mut truncated = false;
        'outer: for (rel, kind) in files {
            if kind != FileKind::File {
                continue;
            }
            if let Some(gm) = &glob_matcher {
                let rel_to_root = if root_rel == "." {
                    rel.as_str()
                } else {
                    rel.strip_prefix(&format!("{root_rel}/"))
                        .unwrap_or(rel.as_str())
                };
                if !gm.is_match(rel_to_root) {
                    continue;
                }
            }
            let Ok(bytes) = self.fs_read_rel(&ctx, &rel).await else {
                continue;
            };
            let Ok(text) = String::from_utf8(bytes) else {
                continue;
            };
            for (idx, line) in text.lines().enumerate() {
                if regex.is_match(line) {
                    let entry_bytes = rel.len().saturating_add(line.len());
                    if matches.len() >= request.max_matches
                        || total_bytes.saturating_add(entry_bytes) > request.max_bytes
                    {
                        truncated = true;
                        break 'outer;
                    }
                    total_bytes = total_bytes.saturating_add(entry_bytes);
                    matches.push(GrepMatch {
                        path: PathBuf::from(rel.clone()),
                        line: idx + 1,
                        text: line.to_owned(),
                    });
                }
            }
        }
        Ok(GrepOutput { matches, truncated })
    }
}

pub(crate) fn resolve_host_carrier(
    py: Python<'_>,
    carrier: Py<PyAny>,
    locals: TaskLocals,
) -> PyResult<Arc<dyn Host>> {
    let bound = carrier.bind(py);
    let kind: String = bound
        .getattr("_host_kind")
        .and_then(|v| v.extract())
        .map_err(|_| native_error(EmbedError::Config("invalid host carrier".into())))?;
    match kind.as_str() {
        "native" => {
            let ws: PathBuf = bound.getattr("workspace")?.extract()?;
            let max_mem: Option<u64> = bound.getattr("max_memory_bytes")?.extract()?;
            let ring: Option<usize> = bound.getattr("capture_ring_bytes")?.extract()?;
            native_host_arc(ws, max_mem, ring)
        }
        "hostless" => {
            let desc: Option<String> = bound.getattr("description")?.extract()?;
            Ok(Arc::new(HostlessCarrier::new(desc)))
        }
        "python" => {
            let cfg_json: String = bound.getattr("_config_json")?.extract()?;
            let cfg: PythonHostConfigWire = serde_json::from_str(&cfg_json)
                .map_err(|_| native_error(EmbedError::Config("invalid PythonHost config".into())))?;
            let dispatch: Py<PyAny> = bound.getattr("_dispatch")?.unbind();
            Ok(Arc::new(PyHostAdapter::new(dispatch, locals, cfg)))
        }
        "grpc" => {
            let native_grpc: PyRef<'_, crate::grpc_host::NativeGrpcHost> = bound
                .getattr("_native")?
                .extract()?;
            Ok(native_grpc.host_arc())
        }
        other => Err(native_error(EmbedError::Config(format!(
            "unsupported host carrier kind: {other}"
        )))),
    }
}

pub(crate) fn resolve_embed_host_config(
    py: Python<'_>,
    carrier: Py<PyAny>,
    locals: TaskLocals,
) -> PyResult<(EmbedHostConfig, Arc<dyn Host>)> {
    let host = resolve_host_carrier(py, carrier, locals)?;
    Ok((EmbedHostConfig::Injected(Arc::clone(&host)), host))
}
