mod chain;
mod os;
mod pool;
mod read;
use common::Process;
pub use chain::{read_ptr_w, resolve_path, resolve_path_reason};
pub use os::MapsGroup;
pub use os::MemoryMap;
pub use pool::MemoryPool;
pub use read::{Window, coalesce_overlaps, read_salvaged, segment_windows, subtract_ranges};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

// ── Shared log buffer (so Muramasa's debug window can capture mm logs) ──

static MM_LOG: Mutex<Vec<String>> = Mutex::new(Vec::new());

#[macro_export]
macro_rules! log_mm {
  ($($arg:tt)*) => {{
    let msg = format!($($arg)*);
    eprintln!("{}", msg);
    $crate::mm_log_push(msg);
  }};
}

pub fn mm_log_push(msg: String) {
  if let Ok(mut buf) = MM_LOG.lock() {
    buf.push(msg);
  }
}

pub fn mm_log_drain() -> Vec<String> {
  MM_LOG.lock().ok().map(|mut buf| buf.drain(..).collect()).unwrap_or_default()
}

pub fn mm_log_clear() {
  if let Ok(mut buf) = MM_LOG.lock() {
    buf.clear();
  }
}

// ── Universal operation mode + centric read/write dispatch ─────────────────
//
// Every read/write funnels through `mm::read` / `mm::write`. The process-wide
// operation mode decides whether those go External (process_vm / ptrace),
// Internal (injected probe self-read over SHM), or Kernel (driver). The
// Internal provider is a thin function-pointer registry so `mm` stays decoupled
// from `dbg`/`probe` (which register the actual reader when an Internal backend
// attaches).

use common::OperationMode;

static OP_MODE: Mutex<Option<OperationMode>> = Mutex::new(None);

/// Set the process-wide operation mode. `None` resets to the default (External).
pub fn set_operation_mode(mode: Option<OperationMode>) {
  if let Ok(mut m) = OP_MODE.lock() {
    *m = mode;
  }
  log_mm!("[mm] operation mode set to {:?}", mode.unwrap_or(OperationMode::External));
}

/// Return the active process-wide operation mode (defaults to External).
pub fn operation_mode() -> OperationMode {
  OP_MODE.lock().unwrap_or_else(|e| e.into_inner()).unwrap_or(OperationMode::External)
}

/// Callbacks the Internal backend registers so `mm::read`/`mm::write` can route
/// to the injected probe running inside the target.
#[derive(Clone, Copy)]
pub struct InternalProvider {
  pub read: fn(i32, usize, usize) -> Result<Vec<u8>, Box<dyn std::error::Error>>,
  /// Batched read: several discontiguous ranges in one channel round trip.
  /// `None` = the backend can only read one range at a time, and
  /// `read_multi` falls back to per-range calls.  The Internal backend
  /// implements it (`IO_OP_READ_MULTI`); without it a rescan pays a full
  /// post/ack round trip per address.
  pub read_multi: Option<fn(i32, &[(usize, usize)]) -> Vec<Result<Vec<u8>, Box<dyn std::error::Error>>>>,
  pub write: fn(i32, usize, &[u8]) -> Result<(), Box<dyn std::error::Error>>,
  /// Maps snapshot provider: returns probe-published SHM maps in Internal mode
  /// (no host /proc reads).  Mirrors the `Used`/`All`/`Free` gap synthesis.
  pub maps: fn(i32, MapsGroup) -> std::io::Result<std::collections::VecDeque<MemoryMap>>,
  /// Maximum length a single provider read/write can carry (0 = no cap). The
  /// internal probe channel is `IO_BUF_SZ` (1 MiB); the scanner sizes its
  /// chunks to this so it never splits big requests for no reason.
  pub max_read: usize,
  /// Optional maps-snapshot refresh hook (Internal mode): re-publishes the
  /// probe's SHM maps snapshot so region walks and range resolution reflect the
  /// CURRENT process layout instead of the attach-time copy.  `None` = treat
  /// the published snapshot as good enough.
  pub refresh_maps: Option<fn(i32, std::time::Duration) -> Result<u32, Box<dyn std::error::Error>>>,
}

static INTERNAL_PROVIDER: Mutex<Option<InternalProvider>> = Mutex::new(None);

static INTERNAL_SELF_RANGES: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Register the Internal read/write provider (called when an Internal backend
/// attaches). Clears any existing provider first.
pub fn register_internal_provider(p: InternalProvider) {
  if let Ok(mut slot) = INTERNAL_PROVIDER.lock() {
    *slot = Some(p);
  }
  log_mm!("[mm] internal provider registered");
}

/// Unregister the Internal provider (called on detach / mode switch away).
pub fn unregister_internal_provider() {
  if let Ok(mut slot) = INTERNAL_PROVIDER.lock() {
    *slot = None;
  }
  if let Ok(mut r) = INTERNAL_SELF_RANGES.lock() {
    r.clear();
  }
  log_mm!("[mm] internal provider unregistered");
}

/// True when reads can still be served: External/Kernel modes never depend on
/// the internal provider, Internal mode requires it to be registered. Target
/// death (`cleanup`) unregisters the provider, flipping this to false so
/// callers can abort instead of grinding a dead backend.
pub fn internal_provider_ok() -> bool {
  operation_mode() != OperationMode::Internal || internal_provider().is_some()
}

/// Maximum length supported by the active provider in a single read (0 = no
/// cap). The scanner uses this to size its chunks.
pub fn provider_max_read() -> usize {
  internal_provider().map(|p| p.max_read).unwrap_or(0)
}

/// Address ranges owned by the injected probe (library mapping + SHM region)
/// that must never be scanned as target memory. Empty outside Internal mode.
pub fn set_internal_self_ranges(ranges: Vec<(usize, usize)>) {
  if let Ok(mut r) = INTERNAL_SELF_RANGES.lock() {
    *r = ranges;
  }
}

/// Copy of the injected probe's own (start, len) ranges, used by the scanner
/// to exclude debugger-injected memory from scan results.
pub fn internal_self_ranges() -> Vec<(usize, usize)> {
  match INTERNAL_SELF_RANGES.lock() {
    Ok(g) => g.clone(),
    Err(e) => e.into_inner().clone(),
  }
}

/// Copy the currently registered internal provider, if any, without holding the
/// lock across the subsequent read/write call (avoids reentrancy deadlock).
fn internal_provider() -> Option<InternalProvider> {
  let g = match INTERNAL_PROVIDER.lock() {
    Ok(g) => g,
    Err(e) => e.into_inner(),
  };
  match &*g {
    Some(p) => Some(*p),
    None => None,
  }
}

/// Route a read by operation mode. Falls back to the external reader when
/// Internal is selected but no provider is registered, logging loudly so no
/// access is silently dropped.
pub(crate) fn dispatch_read(
  proc: &Process,
  address: usize,
  len: usize,
  external: impl FnOnce(&Process, usize, usize) -> Result<Vec<u8>, Box<dyn std::error::Error>>,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let mode = operation_mode();
  let pid = proc.pid();
  match mode {
    OperationMode::External => external(proc, address, len),
    OperationMode::Internal => {
      let provider = internal_provider();
      match provider {
        Some(p) => (p.read)(pid, address, len),
        None => Err(format!("internal mode selected but no provider registered — cannot read @ {address:#x}").into()),
      }
    }
    OperationMode::Kernel => Err(format!("kernel mode read not implemented @ {address:#x}").into()),
  }
}

/// Route a write strictly by operation mode: internal = probe provider only,
/// no fallback to the external writer.
pub(crate) fn dispatch_write(
  proc: &Process,
  address: usize,
  bytes: &[u8],
  external: impl FnOnce(&Process, usize, &[u8]) -> Result<(), Box<dyn std::error::Error>>,
) -> Result<(), Box<dyn std::error::Error>> {
  let mode = operation_mode();
  let pid = proc.pid();
  match mode {
    OperationMode::External => external(proc, address, bytes),
    OperationMode::Internal => {
      let provider = internal_provider();
      match provider {
        Some(p) => (p.write)(pid, address, bytes),
        None => Err(format!("internal mode selected but no provider registered — cannot write @ {address:#x}").into()),
      }
    }
    OperationMode::Kernel => Err(format!("kernel mode write not implemented @ {address:#x}").into()),
  }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, strum_macros::VariantNames)]
pub enum OverwriteMode {
  None = 0,
  Exact = 1,
  Increasable = 2,
  Decreasable = 3,
}

impl Default for OverwriteMode {
  fn default() -> Self { Self::None }
}

impl OverwriteMode {
  pub fn list() -> Vec<String> {
    use strum::VariantNames;
    Self::VARIANTS.iter().map(|s| s.to_string()).collect()
  }
}

pub fn read(proc: &Process, address: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  dispatch_read(proc, address, len, |p, a, l| os::read(p.pid(), a, l))
}

/// Read several discontiguous ranges.
///
/// Returns one result per input range, in order. In External mode this uses a
/// single batched `process_vm_readv` call that falls back to per-range reads on
/// failure; in Internal mode the provider's own batched op carries the whole
/// slice in one channel round trip when it has one, and each range is read
/// via the registered provider otherwise.
pub fn read_multi(proc: &Process, ranges: &[(usize, usize)]) -> Vec<Result<Vec<u8>, Box<dyn std::error::Error>>> {
  match operation_mode() {
    OperationMode::External => os::read_multi(proc.pid(), ranges),
    OperationMode::Internal => {
      let provider = internal_provider();
      match provider {
        Some(p) => {
          let pid = proc.pid();
          match p.read_multi {
            Some(batched) => batched(pid, ranges),
            None => ranges.iter().map(|&(a, l)| (p.read)(pid, a, l)).collect(),
          }
        }
        None => {
          let pid = proc.pid();
          ranges.iter().map(|&(a, _)| Err(format!("internal mode selected but no provider registered — cannot read @ {a:#x}").into())).collect()
        }
      }
    }
    OperationMode::Kernel => ranges.iter().map(|&(a, _)| Err(format!("kernel mode read_multi not implemented @ {a:#x}").into())).collect(),
  }
}

fn read_n(proc: &Process, address: usize, size: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  dispatch_read(proc, address, size, |p, a, l| os::read(p.pid(), a, l))
}

pub fn read_p(proc: &Process, address: usize) -> Result<usize, Box<dyn std::error::Error>> { Ok(usize::from_ne_bytes(read_n(proc, address, size_of::<usize>())?.as_slice().try_into()?)) }
pub fn read_u8(proc: &Process, address: usize) -> Result<u8, Box<dyn std::error::Error>> { Ok(u8::from_ne_bytes(read_n(proc, address, size_of::<u8>())?.as_slice().try_into()?)) }
pub fn read_u16(proc: &Process, address: usize) -> Result<u16, Box<dyn std::error::Error>> { Ok(u16::from_ne_bytes(read_n(proc, address, size_of::<u16>())?.as_slice().try_into()?)) }
pub fn read_u32(proc: &Process, address: usize) -> Result<u32, Box<dyn std::error::Error>> { Ok(u32::from_ne_bytes(read_n(proc, address, size_of::<u32>())?.as_slice().try_into()?)) }
pub fn read_u64(proc: &Process, address: usize) -> Result<u64, Box<dyn std::error::Error>> { Ok(u64::from_ne_bytes(read_n(proc, address, size_of::<u64>())?.as_slice().try_into()?)) }
pub fn read_u128(proc: &Process, address: usize) -> Result<u128, Box<dyn std::error::Error>> { Ok(u128::from_ne_bytes(read_n(proc, address, size_of::<u128>())?.as_slice().try_into()?)) }
pub fn read_f32(proc: &Process, address: usize) -> Result<f32, Box<dyn std::error::Error>> {
  Ok(f32::from_bits(u32::from_ne_bytes(read_n(proc, address, size_of::<f32>())?.as_slice().try_into()?)))
}
pub fn read_f64(proc: &Process, address: usize) -> Result<f64, Box<dyn std::error::Error>> {
  Ok(f64::from_bits(u64::from_ne_bytes(read_n(proc, address, size_of::<f64>())?.as_slice().try_into()?)))
}

pub fn write(proc: &Process, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  dispatch_write(proc, address, bytes, |p, a, b| os::write(p.pid(), a, b))
}
fn write_n(proc: &Process, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  dispatch_write(proc, address, bytes, |p, a, b| os::write(p.pid(), a, b))
}

pub fn write_p(proc: &Process, address: usize, value: usize) -> Result<(), Box<dyn std::error::Error>> { write_n(proc, address, &value.to_ne_bytes()) }
pub fn write_u8(proc: &Process, address: usize, value: u8) -> Result<(), Box<dyn std::error::Error>> { write_n(proc, address, &value.to_ne_bytes()) }
pub fn write_u16(proc: &Process, address: usize, value: u16) -> Result<(), Box<dyn std::error::Error>> { write_n(proc, address, &value.to_ne_bytes()) }
pub fn write_u32(proc: &Process, address: usize, value: u32) -> Result<(), Box<dyn std::error::Error>> { write_n(proc, address, &value.to_ne_bytes()) }
pub fn write_u64(proc: &Process, address: usize, value: u64) -> Result<(), Box<dyn std::error::Error>> { write_n(proc, address, &value.to_ne_bytes()) }
pub fn write_u128(proc: &Process, address: usize, value: u128) -> Result<(), Box<dyn std::error::Error>> { write_n(proc, address, &value.to_ne_bytes()) }
pub fn write_f32(proc: &Process, address: usize, value: f32) -> Result<(), Box<dyn std::error::Error>> { write_n(proc, address, &value.to_ne_bytes()) }
pub fn write_f64(proc: &Process, address: usize, value: f64) -> Result<(), Box<dyn std::error::Error>> { write_n(proc, address, &value.to_ne_bytes()) }

/// Hand back the process handle this crate is holding open, if the platform
/// keeps one between calls.
///
/// Windows caches a single process handle so that reads and writes do not open
/// and close one apiece. Other platforms hold nothing to release. Safe to call
/// with a pid that is not the cached one: it is then a no-op.
pub fn release_cached_handle(pid: i32) {
  #[cfg(windows)]
  os::release_cached_handle(pid);
  #[cfg(not(windows))]
  let _ = pid;
}

pub fn maps(proc: &Process, group: MapsGroup) -> Result<std::collections::VecDeque<os::MemoryMap>, std::io::Error> {
  match operation_mode() {
    OperationMode::External | OperationMode::Kernel => os::maps(proc.pid(), group),
    OperationMode::Internal => {
      let provider = internal_provider();
      match provider {
        Some(p) => (p.maps)(proc.pid(), group),
        None => Err(std::io::Error::new(
          std::io::ErrorKind::NotConnected,
          "internal mode selected but no maps provider registered",
        )),
      }
    }
  }
}

/// In Internal mode, request a fresh maps snapshot from the probe.  Callers use
/// this right before a scan so the region list reflects the process's current
/// layout: after a target restart (or mapping churn since attach) the existing
/// snapshot can describe spans the process no longer maps, and walking those
/// stale spans costs a read round-trip per chunk for zero results.  No-op in
/// External/Kernel modes, where maps come straight from /proc.
pub fn refresh_maps(proc: &Process, timeout: std::time::Duration) -> Result<(), Box<dyn std::error::Error>> {
  match operation_mode() {
    OperationMode::External | OperationMode::Kernel => Ok(()),
    OperationMode::Internal => {
      let provider = internal_provider();
      match provider {
        Some(p) => match p.refresh_maps {
          Some(f) => f(proc.pid(), timeout).map(|_| ()),
          None => Ok(()),
        },
        None => Err("internal mode selected but no maps provider registered".into()),
      }
    }
  }
}

// ── Pointer validation ────────────────────────────────────────────

/// Extract pointer values from `bytes` at each byte offset in `offsets`,
/// then attempt a 1-byte read at each pointer address to test readability.
///
/// Returns one bool per offset: `true` = pointer is readable, `false` = not.
pub fn validate_pointers(proc: &Process, bytes: &[u8], offsets: &[usize], bitness: u32) -> Vec<bool> {
  let ptr_size = if bitness == 64 { 8 } else { 4 };
  offsets.iter().map(|&off| {
    if off + ptr_size > bytes.len() { return false; }
    let val = if bitness == 64 {
      u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
    } else {
      u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as u64
    };
    if val == 0 { return false; }
    read(proc, val as usize, 1).is_ok()
  }).collect()
}

// ── Value classification ──────────────────────────────────────────────

/// Describes what a byte pattern plausibly represents.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ValueKind {
  /// Bytes represent a normal finite float (f32 or f64) — finite, non-zero, not subnormal.
  NormalFloat,
  /// Bytes represent a subnormal (denormalized) float.
  SubnormalFloat,
  /// Bytes represent NaN or infinity.
  SpecialFloat,
  /// All bytes are zero.
  Zero,
  /// Unknown / no float interpretation (wrong size or mixed data).
  Other,
}

/// Classify a byte slice to suggest what kind of value it might represent.
///
/// This checks only the byte pattern itself, not the process memory maps.
/// The classification is most useful for 4‑byte (possible f32) and 8‑byte
/// (possible f64) slices. Other sizes always return [`ValueKind::Other`].
pub fn classify(bytes: &[u8]) -> ValueKind {
  if bytes.iter().all(|&b| b == 0) {
    return ValueKind::Zero;
  }
  match bytes.len() {
    4 => {
      let bits = u32::from_ne_bytes(bytes.try_into().unwrap());
      let biased_exp = (bits >> 23) & 0xFF;
      if biased_exp == 0xFF {
        ValueKind::SpecialFloat
      } else if biased_exp == 0 {
        ValueKind::SubnormalFloat
      } else {
        ValueKind::NormalFloat
      }
    }
    8 => {
      let bits = u64::from_ne_bytes(bytes.try_into().unwrap());
      let biased_exp = (bits >> 52) & 0x7FF;
      if biased_exp == 0x7FF {
        ValueKind::SpecialFloat
      } else if biased_exp == 0 {
        ValueKind::SubnormalFloat
      } else {
        ValueKind::NormalFloat
      }
    }
    _ => ValueKind::Other,
  }
}

/// Allocate `size` bytes of RWX memory in the target process.
///
/// On Linux this uses ptrace syscall injection and temporarily pauses the
/// target. On macOS this uses `mach_vm_allocate`. On Windows this uses
/// `VirtualAllocEx`.
pub fn allocate(proc: &Process, size: usize) -> Result<u64, Box<dyn std::error::Error>> { os::allocate(proc.pid(), size) }

/// Free memory previously allocated by [`allocate`].
pub fn deallocate(proc: &Process, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> { os::deallocate(proc.pid(), address, size) }

/// Allocate memory in a process that is already paused in a ptrace‑stop.
///
/// If `hint_addr` is `Some(addr)`, the kernel is asked to place the mapping
/// near `addr` (non‑`MAP_FIXED` hint).
///
/// Internal – used by [`dbg::Dbg`] which holds the ptrace attachment.
pub fn allocate_paused(proc: &Process, size: usize, hint_addr: Option<u64>) -> Result<u64, Box<dyn std::error::Error>> { os::allocate_paused(proc.pid(), size, hint_addr) }

/// Allocate memory near a target address in a paused process.
///
/// Tries to place the allocation within ±2 GB of `target_addr` so a near jmp
/// can reach it. Falls back to [`allocate_paused`] on failure.
pub fn allocate_near(proc: &Process, target_addr: u64, size: usize) -> Result<u64, Box<dyn std::error::Error>> { os::allocate_near(proc.pid(), target_addr, size) }

/// Free memory in a process that is already paused in a ptrace‑stop.
pub fn deallocate_paused(proc: &Process, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> { os::deallocate_paused(proc.pid(), address, size) }

// ── String extraction ────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StringKind {
  Ascii,
  Utf8,
  Utf16Le,
}

#[derive(Debug, Clone)]
pub struct StringEntry {
  pub address: u64,
  pub text: String,
  pub kind: StringKind,
}

fn is_printable_ascii(b: u8) -> bool { b == b'\t' || b == b'\n' || b == b'\r' || (b' '..=b'~').contains(&b) }

#[derive(Default)]
struct AsciiScanner {
  run: Vec<u8>,
  address: u64,
}

impl AsciiScanner {
  fn feed(&mut self, buf: &[u8], base: u64, min_len: usize, out: &mut Vec<StringEntry>) {
    let mut i = 0;
    while i < buf.len() {
      if is_printable_ascii(buf[i]) {
        let start = i;
        while i < buf.len() && is_printable_ascii(buf[i]) {
          i += 1;
        }
        if self.run.is_empty() {
          self.address = base + start as u64;
        }
        self.run.extend_from_slice(&buf[start..i]);
        if i < buf.len() {
          self.emit(min_len, out);
        }
      } else {
        self.emit(min_len, out);
        i += 1;
      }
    }
  }

  fn emit(&mut self, min_len: usize, out: &mut Vec<StringEntry>) {
    if self.run.len() >= min_len {
      if let Ok(s) = std::str::from_utf8(&self.run) {
        if !s.trim().is_empty() {
          let kind = if s.is_ascii() { StringKind::Ascii } else { StringKind::Utf8 };
          out.push(StringEntry { address: self.address, text: s.to_string(), kind });
        }
      }
    }
    self.run.clear();
  }

  fn finish(&mut self, min_len: usize, out: &mut Vec<StringEntry>) { self.emit(min_len, out); }
  fn reset(&mut self, min_len: usize, out: &mut Vec<StringEntry>) { self.emit(min_len, out); }
}

struct Utf16Scanner {
  run: Vec<u8>,
  address: u64,
  pending: Option<(u64, u8)>,
  parity: u64,
}

impl Utf16Scanner {
  fn new(start: u64, offset: u64) -> Self {
    Self { run: Vec::new(), address: 0, pending: None, parity: (start + offset) & 1 }
  }

  fn feed(&mut self, buf: &[u8], base: u64, min_len: usize, out: &mut Vec<StringEntry>) {
    let mut i = 0;
    if let Some((address, byte)) = self.pending.take() {
      if i == buf.len() {
        self.pending = Some((address, byte));
        return;
      }
      self.pair(address, byte, buf[i], min_len, out);
      i = 1;
    } else {
      while i < buf.len() && ((base + i as u64) & 1) != self.parity {
        i += 1;
      }
    }
    while i + 1 < buf.len() {
      self.pair(base + i as u64, buf[i], buf[i + 1], min_len, out);
      i += 2;
    }
    if i < buf.len() {
      self.pending = Some((base + i as u64, buf[i]));
    }
  }

  fn pair(&mut self, address: u64, lo: u8, hi: u8, min_len: usize, out: &mut Vec<StringEntry>) {
    if lo == 0 && hi == 0 {
      self.emit(min_len, out);
    } else if hi == 0 && is_printable_ascii(lo) {
      if self.run.is_empty() {
        self.address = address;
      }
      self.run.push(lo);
      self.run.push(hi);
    } else {
      self.emit(min_len, out);
    }
  }

  fn emit(&mut self, min_len: usize, out: &mut Vec<StringEntry>) {
    if self.run.len() / 2 >= min_len {
      let text: String = self.run.chunks_exact(2).map(|c| char::from_u32(u16::from_le_bytes([c[0], c[1]]) as u32).unwrap_or('\u{FFFD}')).collect();
      if !text.trim().is_empty() {
        out.push(StringEntry { address: self.address, text, kind: StringKind::Utf16Le });
      }
    }
    self.run.clear();
  }

  fn finish(&mut self, min_len: usize, out: &mut Vec<StringEntry>) { self.emit(min_len, out); }

  fn reset(&mut self, min_len: usize, out: &mut Vec<StringEntry>) {
    self.emit(min_len, out);
    self.pending = None;
  }
}

const MAX_CHUNK: usize = 16 * 1024 * 1024;

/// Scan a specific memory [`start`, `end`) range for strings.
/// Ranges are read in chunks capped by the active provider's maximum read
/// size (16 MB otherwise); string runs are carried across chunk boundaries.
pub fn strings_in_range(proc: &Process, start: u64, end: u64, min_len: usize) -> Result<Vec<StringEntry>, Box<dyn std::error::Error>> {
  let len = (end - start) as usize;
  if len == 0 {
    return Ok(Vec::new());
  }

  let provider_cap = provider_max_read();
  let chunk_cap = if provider_cap > 0 { MAX_CHUNK.min(provider_cap) } else { MAX_CHUNK };
  let single = len <= chunk_cap;

  let mut all = Vec::new();
  let mut ascii = AsciiScanner::default();
  let mut utf16 = [Utf16Scanner::new(start, 0), Utf16Scanner::new(start, 1)];
  let mut pos = start as usize;
  let end_u = end as usize;
  while pos < end_u {
    let chunk = chunk_cap.min(end_u - pos);
    match read(proc, pos, chunk) {
      Ok(buf) => {
        ascii.feed(&buf, pos as u64, min_len, &mut all);
        utf16[0].feed(&buf, pos as u64, min_len, &mut all);
        utf16[1].feed(&buf, pos as u64, min_len, &mut all);
      }
      Err(e) if single => return Err(e),
      Err(_) => {
        ascii.reset(min_len, &mut all);
        utf16[0].reset(min_len, &mut all);
        utf16[1].reset(min_len, &mut all);
      }
    }
    pos += chunk;
  }

  ascii.finish(min_len, &mut all);
  utf16[0].finish(min_len, &mut all);
  utf16[1].finish(min_len, &mut all);
  Ok(all)
}

/// Scan every readable mapped region of the process for strings.
pub fn strings(proc: &Process, min_len: usize) -> Result<Vec<StringEntry>, Box<dyn std::error::Error>> {
  let maps = maps(proc, MapsGroup::Used)?;
  let mut all = Vec::new();
  for map in &maps {
    if !map.perms.contains('r') {
      continue;
    }
    let (start, end) = map.address;
    match strings_in_range(proc, start as u64, end as u64, min_len) {
      Ok(entries) => all.extend(entries),
      Err(_) => { /* skip regions that became inaccessible */ }
    }
  }
  all.sort_by_key(|e| e.address);
  Ok(all)
}

// ── Scroll entry types ──────────────────────────────────────────────────

pub const ENTRY_SIZE: usize = 256;

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DropdownItem {
  pub description: String,
  pub value: String,
}

/// A key combo bound to an entry, e.g. `Control+F1`.
///
/// Canonical combo format is GDK-style: modifier names joined by `+` then the
/// key, e.g. `"Control+Shift+F1"`.
///
/// `action` is one of the verbs below.  `freeze`/`unfreeze`/
/// `set_value`/`increase_value`/`decrease_value` are the CE Lua handlers
/// `mrhActivate` / `mrhDeactivate` / `mrhSetValue` / `mrhIncreaseValue` /
/// `mrhDecreaseValue`; `toggle` and the two `toggle_allow_*` forms are
/// `mrhToggleActivation` and its increase/decrease variants.  Note that
/// `freeze`/`unfreeze` are deliberately *not* named `enable`/`disable`:
/// those two verbs already belong to Lua's `MemoryRecord:setActive`, which
/// only sets the entry's active flag and never starts or stops a freeze.
///
/// Eight verbs act on the entry:
///
/// * `toggle` — flip the freeze (value entries) / the script (script entries)
/// * `toggle_allow_increase` — as `toggle`, and a value change may raise the value
/// * `toggle_allow_decrease` — as `toggle`, and a value change may lower the value
/// * `freeze` — start the freeze / enable the script
/// * `unfreeze` — stop the freeze / disable the script
/// * `set_value` — write `value` to the entry
/// * `increase_value` — add `value` to the entry
/// * `decrease_value` — subtract `value` from the entry
///
/// Seventeen more act on the *scanner* instead of on the entry, and are what CE
/// hangs on a scan result row's hotkey (`mrhNextScan` and its conditioned
/// forms).  They never change the entry, so the entry's own type is irrelevant.
/// Each one names a scan type, so every type the scanner supports is reachable
/// from a hotkey:
///
/// * `rescan` / `new_scan` — use the panel's own comparison; the only two
///   rows that name no type
/// * `rescan_equal` / `new_scan_equal` — exact value (`value` is the target)
/// * `rescan_less` / `new_scan_less` — smaller than (`value` is the bound)
/// * `rescan_greater` / `new_scan_greater` — bigger than (`value` is the bound)
/// * `rescan_between` / `new_scan_between` — between (`value` and `value2`)
/// * `rescan_increased` / `rescan_decreased` — went up / went down
/// * `rescan_increased_by` / `rescan_decreased_by` — by an amount (`value`)
/// * `rescan_changed` / `rescan_unchanged` — moved / did not move
/// * `new_scan_unknown` — unknown initial value
///
/// The two groups are deliberately different sizes, because the scanner's own
/// models are.  A fresh scan has no previous value to compare against, so
/// increased, decreased, changed and unchanged are rescan-only; and
/// unknown-initial-value is the mirror of that, the one type that can only be a
/// fresh scan.  Between the two groups every type is covered.
///
/// Which operands a verb takes follows the scan type itself rather than a list
/// written out beside it, so it cannot drift from the scanner: exact,
/// smaller-than, bigger-than, between, increased-by and decreased-by take
/// `value`, and only between also takes `value2`.
///
/// A type the panel's value type cannot express is refused, and logged.  A
/// byte-array or string scan has no ordering, so a rescan there offers only
/// changed and unchanged and a fresh scan only an exact pattern.  The hotkey then
/// does nothing at all: falling back to whatever the panel happened to be set to
/// would run a different comparison than the one the user bound, which is worse
/// than running none.
///
/// Arbitrary text can reach the operands — a string scan's comparison value, or a
/// byte-array scan's pattern — so neither `value` nor `value2` may contain a
/// U+001F: that character separates the fields on the way to the hotkey
/// dispatcher, and one inside an operand would silently split it and run the scan
/// against half the value the user asked for.  It is stripped when the hotkey is
/// saved, which is lossy but visible; keeping it would be neither.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct EntryHotkey {
  /// Canonical combo string, e.g. `"Control+Shift+F1"`.
  pub combo: String,
  /// One of the verbs documented above.
  pub action: String,
  /// Optional user description (from the CT `<Description>` when imported).
  pub description: String,
  /// First operand: the target for `set_value` and for the `*_scan_equal` /
  /// `*_scan_less` / `*_scan_greater` / `*_scan_between` verbs, the amount for
  /// `*_scan_increased_by` / `*_scan_decreased_by`, and the base that the
  /// `increase_value` / `decrease_value` verbs add to or subtract from.  Empty
  /// for every verb that takes no operand.  Defaulted so hotkeys written before
  /// this field existed keep loading.
  #[serde(default)]
  pub value: String,
  /// Second operand, used only by the `*_scan_between` verbs as the upper bound;
  /// `value` is the lower one.  Empty for every other verb.  Defaulted for the
  /// same reason as `value`.
  #[serde(default)]
  pub value2: String,
  /// Whether the hotkey is live.  A disabled hotkey is still stored and shown
  /// but never fires.  Defaulted to `true` for backwards compatibility.
  #[serde(default = "default_true")]
  pub active: bool,
  /// When true (default), fire only on the initial key press and ignore repeats
  /// while the key remains held down. When false, fire on every key event.
  #[serde(default = "default_true")]
  pub fire_once: bool,
}

fn default_true() -> bool {
  true
}

#[derive(Clone, Debug)]
pub struct ScrollEntry {
  pub id: u64,
  pub index: u64,
  pub name: String,
  pub typ: common::VType,
  /// Byte order used to read/write this entry's value. Defaults to native.
  pub endianness: common::Endian,
  pub address: Option<String>,
  pub value: Option<String>,
  pub pointer: bool,
  pub offsets: Vec<u64>,
  pub script: String,
  pub lang: u32,
  pub colour: u32,
  pub overwrite: OverwriteMode,
  pub enabled: bool,
  pub readonly: bool,
  pub hex: bool,
  pub signed: bool,
  pub expanded: bool,
  pub child: Option<u64>,
  pub dropdown: Option<Vec<DropdownItem>>,
  /// Row shows a button that writes [`Self::flag_value`] to the address.
  pub flag: bool,
  /// Value written by the row's flag button (defaults to "1" when `None`).
  pub flag_value: Option<String>,
  /// The row's dropdown shows only descriptions (no "= value" suffix).
  pub dropdown_desc_only: bool,
  /// Per-entry hotkeys (edited in the entry dialog), each with its own action.
  pub hotkeys: Vec<EntryHotkey>,
}

impl Default for ScrollEntry {
  fn default() -> Self {
    ScrollEntry {
      id: 0,
      index: 0,
      name: String::new(),
      typ: common::VType::default(),
      endianness: common::Endian::machine(),
      address: None,
      value: None,
      pointer: false,
      offsets: Vec::new(),
      script: String::new(),
      lang: 0,
      colour: 0,
      overwrite: OverwriteMode::None,
      enabled: false,
      readonly: false,
      hex: false,
      signed: false,
      expanded: true,
      child: None,
      dropdown: None,
      flag: false,
      flag_value: None,
      dropdown_desc_only: false,
      hotkeys: Vec::new(),
    }
  }
}

impl serde::Serialize for ScrollEntry {
  fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeStruct;
    let def = ScrollEntry::default();
    let cnt = [
      self.id != def.id,
      self.index != def.index,
      !self.name.is_empty(),
      self.typ != def.typ,
      self.endianness != def.endianness,
      self.address.is_some(),
      self.overwrite != OverwriteMode::None && self.value.is_some(),
      self.pointer != def.pointer,
      !self.offsets.is_empty(),
      !self.script.is_empty(),
      self.lang != def.lang,
      self.colour != def.colour,
      self.overwrite != def.overwrite,
      self.readonly != def.readonly,
      self.hex != def.hex,
      self.signed != def.signed,
      self.child.is_some(),
      self.dropdown.is_some(),
      self.flag != def.flag,
      self.flag_value.is_some(),
      self.dropdown_desc_only != def.dropdown_desc_only,
      self.expanded != def.expanded,
      !self.hotkeys.is_empty(),
    ]
    .into_iter()
    .filter(|&v| v)
    .count();
    let mut s = serializer.serialize_struct("ScrollEntry", cnt)?;
    if self.id != def.id {
      s.serialize_field("id", &self.id)?;
    }
    if self.index != def.index {
      s.serialize_field("index", &self.index)?;
    }
    if !self.name.is_empty() {
      s.serialize_field("name", &self.name)?;
    }
    if self.typ != def.typ {
      s.serialize_field("typ", &(self.typ as u32))?;
    }
    if self.endianness != def.endianness {
      s.serialize_field("endianness", &self.endianness)?;
    }
    if self.address.is_some() {
      s.serialize_field("address", &self.address)?;
    }
    if self.overwrite != OverwriteMode::None && self.value.is_some() {
      s.serialize_field("value", &self.value)?;
    }
    if self.pointer != def.pointer {
      s.serialize_field("pointer", &self.pointer)?;
    }
    if !self.offsets.is_empty() {
      s.serialize_field("offsets", &self.offsets)?;
    }
    if !self.script.is_empty() {
      s.serialize_field("script", &self.script)?;
    }
    if self.lang != def.lang {
      s.serialize_field("lang", &self.lang)?;
    }
    if self.colour != def.colour {
      s.serialize_field("colour", &self.colour)?;
    }
    if self.overwrite != def.overwrite {
      s.serialize_field("overwrite", &self.overwrite)?;
    }
    if self.readonly != def.readonly {
      s.serialize_field("readonly", &self.readonly)?;
    }
    if self.hex != def.hex {
      s.serialize_field("hex", &self.hex)?;
    }
    if self.signed != def.signed {
      s.serialize_field("signed", &self.signed)?;
    }
    if self.child.is_some() {
      s.serialize_field("child", &self.child)?;
    }
    if self.dropdown.is_some() {
      s.serialize_field("dropdown", &self.dropdown)?;
    }
    if self.flag != def.flag {
      s.serialize_field("flag", &self.flag)?;
    }
    if self.flag_value.is_some() {
      s.serialize_field("flag_value", &self.flag_value)?;
    }
    if self.dropdown_desc_only != def.dropdown_desc_only {
      s.serialize_field("dropdown_desc_only", &self.dropdown_desc_only)?;
    }
    if self.expanded != def.expanded {
      s.serialize_field("expanded", &self.expanded)?;
    }
    if !self.hotkeys.is_empty() {
      s.serialize_field("hotkeys", &self.hotkeys)?;
    }
    s.end()
  }
}

impl<'de> serde::Deserialize<'de> for ScrollEntry {
  fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    #[derive(serde::Deserialize)]
    struct Helper {
      #[serde(default)]
      id: u64,
      #[serde(default)]
      index: u64,
      #[serde(default)]
      name: String,
      #[serde(alias = "st", default = "default_typ_u32")]
      typ: u32,
      #[serde(default)]
      endianness: common::Endian,
      #[serde(default)]
      address: Option<String>,
      #[serde(default)]
      value: Option<String>,
      #[serde(default)]
      pointer: bool,
      #[serde(default)]
      offsets: Vec<u64>,
      #[serde(default)]
      script: String,
      #[serde(default)]
      lang: u32,
      #[serde(default)]
      colour: u32,
      #[serde(default)]
      overwrite: OverwriteMode,
      #[serde(default)]
      readonly: bool,
      #[serde(default)]
      hex: bool,
      #[serde(default)]
      signed: bool,
      #[serde(default)]
      child: Option<u64>,
      #[serde(default)]
      dropdown: Option<Vec<DropdownItem>>,
      #[serde(default)]
      flag: bool,
      #[serde(default)]
      flag_value: Option<String>,
      #[serde(default)]
      dropdown_desc_only: bool,
      #[serde(default = "default_expanded_true")]
      expanded: bool,
      #[serde(default)]
      hotkeys: Vec<EntryHotkey>,
    }
    let h = Helper::deserialize(deserializer)?;
    Ok(ScrollEntry {
      id: h.id,
      index: h.index,
      name: h.name,
      typ: common::VType::from_repr(h.typ as usize).unwrap_or_default(),
      endianness: h.endianness,
      address: h.address,
      value: if h.overwrite != OverwriteMode::None { h.value } else { None },
      pointer: h.pointer,
      offsets: h.offsets,
      script: h.script,
      lang: h.lang,
      colour: h.colour,
      overwrite: h.overwrite,
      enabled: false,
      readonly: h.readonly,
      hex: h.hex,
      signed: h.signed,
      child: h.child,
      dropdown: h.dropdown,
      flag: h.flag,
      flag_value: h.flag_value,
      dropdown_desc_only: h.dropdown_desc_only,
      expanded: h.expanded,
      hotkeys: h.hotkeys,
    })
  }
}

fn default_typ_u32() -> u32 { common::VType::default() as u32 }
fn default_expanded_true() -> bool { true }

pub fn flatten_tree(entries: &[ScrollEntry]) -> Vec<(usize, u32)> {
  fn push_children(entries: &[ScrollEntry], idx: usize, depth: u32, children_map: &HashMap<u64, Vec<usize>>, result: &mut Vec<(usize, u32)>) {
    result.push((idx, depth));
    if entries[idx].expanded {
      if let Some(children) = children_map.get(&entries[idx].id) {
        for &child_idx in children {
          push_children(entries, child_idx, depth + 1, children_map, result);
        }
      }
    }
  }

  let children_map: HashMap<u64, Vec<usize>> = {
    let mut map: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, e) in entries.iter().enumerate() {
      if let Some(parent_id) = e.child {
        map.entry(parent_id).or_default().push(i);
      }
    }
    for v in map.values_mut() {
      v.sort_by_key(|&i| entries[i].index);
    }
    map
  };

  let mut roots: Vec<usize> = entries.iter().enumerate().filter(|(_, e)| e.child.is_none()).map(|(i, _)| i).collect();
  roots.sort_by_key(|&i| entries[i].index);

  let mut result = Vec::new();
  for &root in &roots {
    push_children(entries, root, 0, &children_map, &mut result);
  }
  result
}

pub fn write_entries_bytes(entries: &[ScrollEntry]) -> Vec<u8> {
  let flat = flatten_tree(entries);
  let parent_set: std::collections::HashSet<u64> = entries.iter().filter(|e| entries.iter().any(|other| other.child == Some(e.id))).map(|e| e.id).collect();

  let mut bytes = Vec::with_capacity(flat.len() * ENTRY_SIZE);
  for &(entry_idx, depth) in &flat {
    let e = &entries[entry_idx];
    let mut buf = [0u8; ENTRY_SIZE];
    buf[..8].copy_from_slice(&e.id.to_le_bytes());
    buf[8..16].copy_from_slice(&e.index.to_le_bytes());
    let name = e.name.as_bytes();
    let n = name.len().min(64);
    buf[16..16 + n].copy_from_slice(&name[..n]);
    buf[80..84].copy_from_slice(&(e.typ as u32).to_le_bytes());
    if let Some(ref addr) = e.address {
      let a = addr.as_bytes();
      let n = a.len().min(32);
      buf[84..84 + n].copy_from_slice(&a[..n]);
    }
    if e.overwrite != OverwriteMode::None {
      if let Some(ref val) = e.value {
        let v = val.as_bytes();
        let n = v.len().min(32);
        buf[116..116 + n].copy_from_slice(&v[..n]);
      }
    }
    buf[148..152].copy_from_slice(&e.colour.to_le_bytes());
    let mut flags = 0u8;
    if e.typ == common::VType::Script || e.typ == common::VType::None {
      if e.enabled { flags |= 1; }
    } else {
      flags |= (e.overwrite as u8) & 0b11;
    }
    if e.readonly {
      flags |= 2;
    }
    if e.hex {
      flags |= 8;
    }
    if e.signed {
      flags |= 16;
    }
    if e.pointer {
      flags |= 32;
    }
    if e.expanded {
      flags |= 64;
    }
    if e.flag {
      flags |= 128;
    }
    buf[152] = flags;
    buf[153] = depth as u8;
    buf[154] = if parent_set.contains(&e.id) { 1 } else { 0 };
    let off_count = e.offsets.len().min(8);
    buf[155] = off_count as u8;
    buf[156] = if e.endianness == common::Endian::Big { 1 } else { 0 };
    let mut dbits = 0u8;
    if e.dropdown.as_ref().map(|d| !d.is_empty()).unwrap_or(false) {
      dbits |= 1;
    }
    if e.dropdown_desc_only {
      dbits |= 2;
    }
    buf[160] = dbits;
    for (i, &off) in e.offsets.iter().take(off_count).enumerate() {
      buf[176 + i * 8..184 + i * 8].copy_from_slice(&off.to_le_bytes());
    }
    buf[168..176].copy_from_slice(&e.child.unwrap_or(0).to_le_bytes());
    bytes.extend_from_slice(&buf);
  }
  bytes
}

pub fn write_entries(path: &Path, entries: &[ScrollEntry]) -> std::io::Result<()> {
  if let Some(parent) = path.parent() {
    std::fs::create_dir_all(parent)?;
  }
  std::fs::write(path, write_entries_bytes(entries))
}

pub fn entry_from_bytes(data: &[u8]) -> ScrollEntry {
  let id = u64::from_le_bytes(data[..8].try_into().unwrap_or([0u8; 8]));
  let index = u64::from_le_bytes(data[8..16].try_into().unwrap_or([0u8; 8]));
  let name = cstr_at(data, 16, 64);
  let typ_val = u32::from_le_bytes(data[80..84].try_into().unwrap_or([0u8; 4]));
  let typ = common::VType::from_repr(typ_val as usize).unwrap_or_default();
  let address = {
    let s = cstr_at(data, 84, 32);
    if s.is_empty() { None } else { Some(s) }
  };
  let colour = u32::from_le_bytes(data[148..152].try_into().unwrap_or([0u8; 4]));
  let flags = data.get(152).copied().unwrap_or(0);
  let overwrite = if typ == common::VType::Script || typ == common::VType::None {
    OverwriteMode::None
  } else {
    match flags & 0b11 {
      1 => OverwriteMode::Exact,
      2 => OverwriteMode::Increasable,
      3 => OverwriteMode::Decreasable,
      _ => OverwriteMode::None,
    }
  };
  let value = {
    let s = cstr_at(data, 116, 32);
    if s.is_empty() || overwrite == OverwriteMode::None { None } else { Some(s) }
  };
  let endianness = if data.get(156).copied().unwrap_or(0) == 1 { common::Endian::Big } else { common::Endian::Little };
  let child = {
    let v = u64::from_le_bytes(data[168..176].try_into().unwrap_or([0u8; 8]));
    if v == 0 { None } else { Some(v) }
  };
  ScrollEntry {
    id,
    index,
    name,
    typ,
    endianness,
    address,
    value,
    pointer: flags & 32 != 0,
    offsets: {
      let count = data.get(155).copied().unwrap_or(0).min(8) as usize;
      let mut offs = Vec::with_capacity(count);
      for i in 0..count {
        let start = 176 + i * 8;
        offs.push(u64::from_le_bytes(data[start..start + 8].try_into().unwrap_or([0u8; 8])));
      }
      offs
    },
    script: String::new(),
    lang: 0,
    colour,
    overwrite,
    enabled: if typ == common::VType::Script { flags & 1 != 0 } else { false },
    readonly: flags & 2 != 0,
    hex: flags & 8 != 0,
    signed: flags & 16 != 0,
    expanded: flags & 64 != 0,
    child,
    dropdown: None,
    flag: flags & 128 != 0,
    flag_value: None,
    dropdown_desc_only: {
      let b = data.get(160).copied().unwrap_or(0);
      b & 2 != 0
    },
    hotkeys: Vec::new(),
  }
}

fn cstr_at(data: &[u8], offset: usize, max: usize) -> String {
  let end = data.len().min(offset + max);
  let slice = &data[offset..end];
  let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
  String::from_utf8_lossy(&slice[..nul]).to_string()
}

pub fn value_to_bytes(value: &str, vt: common::VType) -> Vec<u8> {
  value_to_bytes_e(value, vt, common::Endian::machine())
}

pub fn value_to_bytes_e(value: &str, vt: common::VType, endian: common::Endian) -> Vec<u8> {
  use common::ToBytes;
  match vt {
    common::VType::Bit8 => value.parse::<u8>().unwrap_or(0).to_bytes(endian),
    common::VType::Bit16 => value.parse::<u16>().unwrap_or(0).to_bytes(endian),
    common::VType::Bit32 => value.parse::<u32>().unwrap_or(0).to_bytes(endian),
    common::VType::Bit64 => value.parse::<u64>().unwrap_or(0).to_bytes(endian),
    common::VType::Bit128 => value.parse::<u128>().unwrap_or(0).to_bytes(endian),
    common::VType::Float32 => value.parse::<f32>().unwrap_or(0.0).to_bytes(endian),
    common::VType::Float64 => value.parse::<f64>().unwrap_or(0.0).to_bytes(endian),
    common::VType::ByteArray | common::VType::Str | common::VType::Script => value.as_bytes().to_vec(),
    common::VType::None => Vec::new(),
  }
}

pub fn value_to_bytes_hex(value: &str, vt: common::VType) -> Vec<u8> {
  value_to_bytes_hex_e(value, vt, common::Endian::machine())
}

pub fn value_to_bytes_hex_e(value: &str, vt: common::VType, endian: common::Endian) -> Vec<u8> {
  use common::ToBytes;
  match vt {
    common::VType::Bit8 => u8::from_str_radix(value, 16).unwrap_or(0).to_bytes(endian),
    common::VType::Bit16 => u16::from_str_radix(value, 16).unwrap_or(0).to_bytes(endian),
    common::VType::Bit32 => u32::from_str_radix(value, 16).unwrap_or(0).to_bytes(endian),
    common::VType::Bit64 => u64::from_str_radix(value, 16).unwrap_or(0).to_bytes(endian),
    common::VType::Bit128 => u128::from_str_radix(value, 16).unwrap_or(0).to_bytes(endian),
    common::VType::Float32 => value.parse::<f32>().unwrap_or(0.0).to_bytes(endian),
    common::VType::Float64 => value.parse::<f64>().unwrap_or(0.0).to_bytes(endian),
    common::VType::ByteArray | common::VType::Str | common::VType::Script => value.as_bytes().to_vec(),
    common::VType::None => Vec::new(),
  }
}

#[cfg(test)]
mod tests {
  use crate::ScrollEntry;

  /// A batch read must return every good range even when one address in the
  /// middle of it is unmapped: the rescan feeds it addresses that may have died
  /// since the scan, and losing the whole batch to one of them would turn every
  /// batch back into per-address reads.
  #[cfg(target_os = "linux")]
  #[test]
  fn read_multi_isolates_a_dead_range() {
    let live: Vec<u32> = (0..64u32).map(|i| i.wrapping_mul(7)).collect();
    let base = live.as_ptr() as usize;
    let proc = common::Process::Unix(std::process::id() as i32);

    let mut ranges: Vec<(usize, usize)> = (0..64).map(|i| (base + i * 4, 4)).collect();
    // One unmapped hole early in the batch and one at the very end, so the
    // bisection has to find both.
    ranges.insert(3, (1usize, 4));
    ranges.push((2usize, 8));

    let out = crate::read_multi(&proc, &ranges);
    assert_eq!(out.len(), ranges.len(), "one result per range");
    assert!(out[3].is_err(), "the unmapped hole must report an error, not a value");
    assert!(out[out.len() - 1].is_err(), "the second unmapped hole must report an error, not a value");

    for (k, res) in out.iter().enumerate() {
      if k == 3 || k == out.len() - 1 {
        continue;
      }
      let want = if k < 3 { k } else { k - 1 };
      let bytes = res.as_ref().unwrap_or_else(|e| panic!("range {k} failed: {e}"));
      assert_eq!(bytes, &live[want].to_ne_bytes(), "range {k} read the wrong value");
    }
  }

  #[test]
  fn scroll_entry_ron_roundtrip_without_address() {
    // Regression: entries created from a CT group header have `address`/`value`
    // as None.  The compact serializer omits them, so the deserializer must
    // default them instead of erroring ("missing field").
    let entries = vec![
      ScrollEntry {
        id: 1,
        index: 0,
        name: "Group header".into(),
        ..Default::default()
      },
      ScrollEntry {
        id: 2,
        index: 1,
        name: "Script entry".into(),
        address: Some("0x7f0000001000".into()),
        value: Some("1337".into()),
        typ: common::VType::Bit32,
        // Only a frozen entry carries a stored value.
        overwrite: crate::OverwriteMode::Exact,
        enabled: true,
        ..Default::default()
      },
    ];
    let text = ron::ser::to_string(&entries).expect("serialize");
    let decoded: Vec<ScrollEntry> = ron::from_str(&text).expect("deserialize");
    assert_eq!(decoded.len(), 2);
    assert_eq!(decoded[0].address, None);
    assert_eq!(decoded[0].name, "Group header");
    assert_eq!(decoded[1].address.as_deref(), Some("0x7f0000001000"));
    assert_eq!(decoded[1].value.as_deref(), Some("1337"));
    assert_eq!(decoded[1].typ, common::VType::Bit32);
    // `enabled` is intentionally not serialized; restore always loads disabled.
    assert!(!decoded[1].enabled);
  }

  #[test]
  fn value_only_persisted_when_frozen() {
    // A non-frozen entry's `value` must never be stored or persisted, so the
    // UI can only ever show the current live read. Freezing captures a value;
    // unfreezing clears it.
    let non_frozen = ScrollEntry {
      id: 7,
      index: 2,
      name: "live row".into(),
      address: Some("0x1000".into()),
      value: Some("999".into()),
      typ: common::VType::Bit32,
      ..Default::default()
    };
    let text = ron::ser::to_string(&non_frozen).expect("serialize");
    assert!(!text.contains("value:"), "non-frozen value was serialized: {text}");
    let decoded: ScrollEntry = ron::from_str(&text).expect("deserialize");
    assert_eq!(decoded.value, None);

    let frozen = ScrollEntry {
      overwrite: crate::OverwriteMode::Exact,
      value: Some("4242".into()),
      ..non_frozen.clone()
    };
    let text = ron::ser::to_string(&frozen).expect("serialize");
    assert!(text.contains("value:"), "frozen value was omitted: {text}");
    let decoded: ScrollEntry = ron::from_str(&text).expect("deserialize");
    assert_eq!(decoded.value.as_deref(), Some("4242"));
    assert_eq!(decoded.overwrite, crate::OverwriteMode::Exact);
  }

  #[test]
  fn scroll_entry_ron_roundtrip_legacy_compact_format() {
    // A snapshot written before address/value were defaultable (compact form).
    let text = r#"[(id:1,index:0,name:"Group header",typ:2)]"#;
    let decoded: Vec<ScrollEntry> = ron::from_str(text).expect("legacy compact format");
    assert_eq!(decoded[0].name, "Group header");
    assert_eq!(decoded[0].address, None);
    assert_eq!(decoded[0].typ, common::VType::from_repr(2).unwrap_or_default());
  }

  #[test]
  fn ascii_runs_survive_chunk_boundaries() {
    let chunks: [&[u8]; 2] = [b"abc\0hello wo", b"rld\0xyz"];
    let mut scan = crate::AsciiScanner::default();
    let mut out = Vec::new();
    let mut base = 0x1000u64;
    for chunk in chunks {
      scan.feed(chunk, base, 3, &mut out);
      base += chunk.len() as u64;
    }
    scan.finish(3, &mut out);
    let got: Vec<(u64, &str)> = out.iter().map(|e| (e.address, e.text.as_str())).collect();
    assert_eq!(got, vec![(0x1000, "abc"), (0x1004, "hello world"), (0x1010, "xyz")]);
  }

  #[test]
  fn utf16_runs_survive_odd_chunk_boundaries() {
    let data = b"h\0e\0l\0l\0o\0\0\0w\0o\0r\0l\0d\0\0\0";
    let mut scan = crate::Utf16Scanner::new(0x1000, 0);
    let mut out = Vec::new();
    let mut base = 0x1000u64;
    for chunk in data.chunks(7) {
      scan.feed(chunk, base, 4, &mut out);
      base += chunk.len() as u64;
    }
    scan.finish(4, &mut out);
    let got: Vec<(u64, &str)> = out.iter().map(|e| (e.address, e.text.as_str())).collect();
    assert_eq!(got, vec![(0x1000, "hello"), (0x100C, "world")]);
  }

  #[test]
  fn utf16_odd_alignment_survives_chunk_boundaries() {
    let data = [0u8, b'h', 0, b'i', 0, 0, 0];
    let mut scan = crate::Utf16Scanner::new(0x1000, 1);
    let mut out = Vec::new();
    let mut base = 0x1000u64;
    for chunk in data.chunks(3) {
      scan.feed(chunk, base, 2, &mut out);
      base += chunk.len() as u64;
    }
    scan.finish(2, &mut out);
    let got: Vec<(u64, &str)> = out.iter().map(|e| (e.address, e.text.as_str())).collect();
    assert_eq!(got, vec![(0x1001, "hi")]);
  }
}

pub fn write_entry_value(proc: Option<&common::Process>, address: &str, value: &str, vt: common::VType) {
  write_entry_value_e(proc, address, value, vt, common::Endian::machine());
}

pub fn write_entry_value_e(proc: Option<&common::Process>, address: &str, value: &str, vt: common::VType, endian: common::Endian) {
  let addr = if let Some(hex) = address.strip_prefix("0x").or_else(|| address.strip_prefix("0X")) { usize::from_str_radix(hex, 16).unwrap_or(0) } else { address.parse::<usize>().unwrap_or(0) };
  let bytes = value_to_bytes_e(value, vt, endian);
  if let Some(proc) = proc {
    if let Err(e) = crate::write(proc, addr, &bytes) {
      eprintln!("write to address {:#X} failed: {}", addr, e);
    }
  } else {
    eprintln!("no process attached, cannot write to address");
  }
}

pub fn colour_to_string(c: u32) -> String { format!("#{:02X}{:02X}{:02X}{:02X}", (c >> 24) & 0xFF, (c >> 16) & 0xFF, (c >> 8) & 0xFF, c & 0xFF) }
