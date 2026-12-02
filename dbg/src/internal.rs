use crate::nav::{NavHistories, NavPane};
use crate::trace::{self, TraceBreakpointMode, TraceConfig, TraceEntry, TraceState, trace_step_over_timeout_error};
use crate::{BpType, Breakpoint, DebugEvent, DisasmSyntax, DisassembledInstr, FormatterKind, FpuState, HexCell, HexFormat, HexLine, HexViewType, HookInfo, HookLookup, HwCondition, MemoryEdit, ProcessStatus, ProbeDiagnostic, Registers, TokenOutput, WatchpointHit, assemble_line, hex_values_from_bytes_e, parse_value_as_bytes_e};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Formatter, GasFormatter, IntelFormatter, NasmFormatter, OpKind, code_asm::CodeAssembler};
use shm_abi::{CTRL_CHAIN, CTRL_CONTINUE, CTRL_STEP, DIAG_MSG_LEN, DIAG_RING_CAP, EXC_TRACE_SW_BREAKPOINT, EXC_WATCHPOINT_HIT, FAULT_RING_CAP, FPU_BUF_SZ, INTERNAL_VERSION, IO_BUF_SZ, IO_ERR_NO_BASE, IO_MAGIC, IO_OP_MMAP, IO_OP_MPROTECT_WRITE, IO_OP_MUNMAP, IO_OP_READ, IO_OP_READ_MULTI, IO_OP_TERMINATE, IO_OP_WRITE, IO_RESULT_POISON, MAPS_MAX, MMAP_STAGE_UNREACHED, SHM_MAGIC, SharedMem, TR_CTL_ARM, TR_CTL_CLEAR, TR_CTL_IDLE, TR_CTL_READ, TR_STATE_OK};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

#[cfg(target_os = "linux")]
fn get_thread_tids(pid: i32) -> Result<Vec<i32>, Box<dyn std::error::Error>> {
  let task_dir = format!("/proc/{}/task", pid);
  let mut tids = Vec::new();
  for entry in std::fs::read_dir(&task_dir)? {
    let entry = entry?;
    if let Some(name) = entry.file_name().to_str() {
      if let Ok(tid) = name.parse::<i32>() {
        tids.push(tid);
      }
    }
  }
  if tids.is_empty() {
    return Err("no threads found".into());
  }
  Ok(tids)
}

#[cfg(target_os = "linux")]
fn is_process_alive(pid: i32) -> bool { std::path::Path::new(&format!("/proc/{}", pid)).exists() }

fn spinner_awaiting_ack(trap_phase: u32, spin_exit: u32) -> bool { trap_phase == 2 && spin_exit == 0 }

const EVENT_FAST_YIELDS: u32 = 64;
const EVENT_FAST_SLEEPS: u32 = 192;
const EVENT_FAST_SLEEP: std::time::Duration = std::time::Duration::from_micros(100);
const EVENT_SLOW_SLEEP: std::time::Duration = std::time::Duration::from_millis(5);

fn event_poll_pause(polls: u32) {
  if polls < EVENT_FAST_YIELDS {
    std::thread::yield_now();
  } else if polls < EVENT_FAST_YIELDS + EVENT_FAST_SLEEPS {
    std::thread::sleep(EVENT_FAST_SLEEP);
  } else {
    std::thread::sleep(EVENT_SLOW_SLEEP);
  }
}

/// Live process-state character from `/proc/<pid>/stat` (field 3).
/// Returns `'\0'` when /proc is gone or unreadable.  A zombie (`Z`) or
/// exiting (`X`) process still has a /proc entry but is dead for our
/// purposes.
#[cfg(target_os = "linux")]
pub fn proc_state_char(pid: i32) -> char {
  let Ok(stat) = std::fs::read_to_string(format!("/proc/{}/stat", pid)) else {
    return '\0';
  };
  // stat format: `pid (comm) state ...` — comm may contain spaces and ')' so
  // anchor on the LAST ')' (the kernel guarantees comm is the only ')' group).
  let Some(end) = stat.rfind(')') else {
    return '\0';
  };
  let tail = stat[end + 1..].trim_start();
  tail.chars().next().unwrap_or('\0')
}

/// True while pid is present in /proc and not a zombie/exiting corpse.
#[cfg(target_os = "linux")]
pub fn proc_live(pid: i32) -> bool {
  let st = proc_state_char(pid);
  st != '\0' && st != 'Z' && st != 'X'
}

/// One resident Muramasa probe found by the attach-time signature scan.
///
/// Read from the SHM header only.  A probe is *adoptable* on integrity, never
/// on liveness: a target parked in a `SIGSTOP` group-stop has a perfectly
/// healthy probe whose service thread simply is not running, and sampling a
/// poll counter would misreport it as dead and inject a duplicate.  Liveness is
/// proven later, by the bulk-I/O self-test, at which point the target's state is
/// already known.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct ResidentProbe {
  /// Target address of the probe's `SharedMem` header (the magic lives here).
  addr: u64,
  /// The probe's `INTERNAL_VERSION`, read from the header.
  version: u32,
  /// `install_ok`: 1 once every in-target install step finished.
  install_ok: u32,
  /// `svc_stage`: 3 once the service thread is fully up and published its tid.
  svc_stage: u32,
  /// The service thread's tid (0 before it publishes itself).
  service_tid: u32,
  /// Boot-relative wall-clock time of injection, derived from the service
  /// thread's start time (the thread is spawned within milliseconds of the
  /// injection and outlives it, so it is a faithful inject-time witness).
  injected_at: Option<std::time::SystemTime>,
}

#[cfg(target_os = "linux")]
impl ResidentProbe {
  /// Same ABI as this build, fully installed, service thread published and
  /// still present in the target.  No poll counter involved, so a frozen
  /// target's probe stays adoptable; a probe whose service thread exited is
  /// degraded and must be replaced (it can never service I/O again).
  fn healthy(&self, pid: i32) -> bool {
    self.version == INTERNAL_VERSION
      && self.install_ok == 1
      && self.svc_stage == 3
      && self.service_tid != 0
      && std::path::Path::new(&format!("/proc/{}/task/{}", pid, self.service_tid)).exists()
  }

  fn info(&self, pid: i32) -> ResidentProbeInfo {
    ResidentProbeInfo { addr: self.addr, version: self.version, healthy: self.healthy(pid), service_tid: self.service_tid, injected_at: self.injected_at }
  }
}

/// Public, host-facing view of a resident probe: what the UI needs to word the
/// "reconnect or replace" question.  Deliberately carries no poll counters.
#[cfg(target_os = "linux")]
#[derive(Clone, Copy, Debug)]
pub struct ResidentProbeInfo {
  /// Target address of the probe's `SharedMem` header.
  pub addr: u64,
  /// The resident probe's `INTERNAL_VERSION`.
  pub version: u32,
  /// Same ABI as this build, fully installed, service thread present.
  pub healthy: bool,
  /// The probe's service-thread tid (0 when it never published one).
  pub service_tid: u32,
  /// When the probe was injected (derived from its service thread's start time).
  pub injected_at: Option<std::time::SystemTime>,
}

/// Read `buf.len()` bytes from `pid` at `addr` via `process_vm_readv`.  The
/// attach-time signature scan runs before any host SHM is mapped, so it cannot
/// use the in-SHM shortcut that `InternalDbg::read_bytes_from_target` takes.
#[cfg(target_os = "linux")]
fn read_target_vm(pid: i32, addr: usize, buf: &mut [u8]) -> Result<(), Box<dyn std::error::Error>> {
  use nix::sys::uio::{RemoteIoVec, process_vm_readv};
  use nix::unistd::Pid;
  let len = buf.len();
  if len == 0 {
    return Ok(());
  }
  let mut local = [std::io::IoSliceMut::new(buf)];
  let remote = [RemoteIoVec { base: addr, len }];
  let n = process_vm_readv(Pid::from_raw(pid), &mut local, &remote).map_err(|e| format!("process_vm_readv failed: {}", e))?;
  if n != len {
    return Err(format!("Short read: {} of {}", n, len).into());
  }
  Ok(())
}

/// Decode a candidate probe header (the bytes beginning at the magic) into a
/// [`ResidentProbe`], or `None` if it is not a header belonging to `pid`.
///
/// The `process_id` check is the false-positive gate.  A 4-byte `SHM_MAGIC` can
/// occur by chance in any large anonymous mapping — with ~100 MB of writable
/// mappings the odds of a stray hit are a few percent — and a stray reported as
/// a probe would pop a bogus "probe found" prompt.  The header records the
/// target pid (written by the injector from the host-side pid, so it matches in
/// a PID namespace too), and requiring it to match rejects every stray: the
/// combined false-positive odds fall to the magic *and* the pid, i.e. ~2^-64.
///
/// Only the head of the struct is read here (version + pid), then the two
/// integrity cells are fetched with small targeted reads.  The old version
/// read through `svc_polls`, ~1 MB past the header, for a poll counter that is
/// no longer consulted — so this also makes the attach-time scan cheap.
#[cfg(target_os = "linux")]
fn probe_at(pid: i32, addr: u64) -> Option<ResidentProbe> {
  let head_len = std::mem::offset_of!(SharedMem, process_id) + 4;
  let mut head = vec![0u8; head_len];
  read_target_vm(pid, addr as usize, &mut head).ok()?;
  let u32_at = |buf: &[u8], off: usize| u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]);
  if u32_at(&head, std::mem::offset_of!(SharedMem, magic)) != SHM_MAGIC {
    return None;
  }
  if u32_at(&head, std::mem::offset_of!(SharedMem, process_id)) != pid as u32 {
    return None;
  }
  let install_off = std::mem::offset_of!(SharedMem, install_ok);
  let svc_stage_off = std::mem::offset_of!(SharedMem, svc_stage);
  let service_tid_off = std::mem::offset_of!(SharedMem, service_tid);
  // install_ok and svc_stage are 4 bytes apart; one read covers both.
  let mut stages = [0u8; 8];
  read_target_vm(pid, addr as usize + install_off, &mut stages).ok()?;
  let mut tid_bytes = [0u8; 4];
  read_target_vm(pid, addr as usize + service_tid_off, &mut tid_bytes).ok()?;
  let service_tid = u32::from_le_bytes(tid_bytes);
  Some(ResidentProbe {
    addr,
    version: u32_at(&head, std::mem::offset_of!(SharedMem, version)),
    install_ok: u32::from_le_bytes([stages[0], stages[1], stages[2], stages[3]]),
    svc_stage: u32::from_le_bytes([stages[svc_stage_off - install_off], stages[svc_stage_off - install_off + 1], stages[svc_stage_off - install_off + 2], stages[svc_stage_off - install_off + 3]]),
    service_tid,
    injected_at: probe_injected_at(pid, service_tid),
  })
}

/// When the probe was injected, derived from its service thread's start time.
///
/// There is no timestamp in the SHM header, and adding one would bump the ABI
/// (which is exactly what must not happen: an older healthy probe has to stay
/// adoptable).  The service thread is raw-cloned within milliseconds of the
/// injection and outlives it, so its kernel start time is a faithful witness:
/// `starttime` is measured in clock ticks since boot, and `/proc/uptime` shares
/// the same (suspend-inclusive) clock, so the difference can be anchored to
/// wall-clock "now".  Resolution is one tick (~10 ms), far finer than the gap
/// between two injections into the same target.
#[cfg(target_os = "linux")]
fn probe_injected_at(pid: i32, service_tid: u32) -> Option<std::time::SystemTime> {
  if service_tid == 0 {
    return None;
  }
  let stat = std::fs::read_to_string(format!("/proc/{}/task/{}/stat", pid, service_tid)).ok()?;
  let tail = &stat[stat.rfind(')')? + 1..];
  let starttime_ticks: f64 = tail.split_whitespace().nth(19)?.parse().ok()?;
  let hz = unsafe { libc::sysconf(libc::_SC_CLK_TCK) } as f64;
  if hz <= 0.0 {
    return None;
  }
  let uptime_secs: f64 = std::fs::read_to_string("/proc/uptime").ok()?.split_whitespace().next()?.parse().ok()?;
  let age_secs = uptime_secs - starttime_ticks / hz;
  if !age_secs.is_finite() || age_secs < 0.0 {
    return None;
  }
  std::time::SystemTime::now().checked_sub(std::time::Duration::from_secs_f64(age_secs))
}

/// Scan `pid`'s anonymous writable mappings for Muramasa probe SHM regions and
/// return every probe found — regardless of ABI version — with its integrity
/// cells and derived injection time.
///
/// This is the single resident-probe scan: the internal backend's attach path
/// and the host-facing [`resident_probes`] query both go through it, so they
/// agree on what "a resident probe" means.  It matches the `SHM_MAGIC` header,
/// then decodes the header with [`probe_at`] (which also gates on the recorded
/// pid): a probe built from a *different* `INTERNAL_VERSION` is still seen (the
/// exact-version filter is applied by the caller), which is what lets the host
/// offer to replace an incompatible probe instead of stacking a second one.
///
/// We deliberately do NOT rely on any host-side marker file: the probe is
/// stealthy, it leaves nothing outside the target's own memory, so detection
/// happens purely by in-target signature scan at attach time.
#[cfg(target_os = "linux")]
fn scan_resident_probes(pid: i32) -> Result<Vec<ResidentProbe>, Box<dyn std::error::Error>> {
  let maps = std::fs::read_to_string(format!("/proc/{}/maps", pid))?;
  let magic = SHM_MAGIC.to_le_bytes();
  // Bounded scan per region: the SHM region is freshly mmap'd and normally
  // starts at the mapping base, but the kernel can merge adjacent anonymous
  // regions, so search a limited window.  Cap per-region bytes to bound cost
  // on huge arenas; if we miss, the caller falls back to re-injection.
  const MAX_SCAN_BYTES: usize = 256 * 1024;
  let mut found: Vec<ResidentProbe> = Vec::new();

  for line in maps.lines() {
    let parts: Vec<&str> = line.split_whitespace().collect();
    // Anonymous mappings have NO trailing pathname token (5 fields); a
    // `>= 6` guard would skip exactly the probe's SHM region we seek.
    if parts.len() < 5 {
      continue;
    }
    // Only writable regions the probe SHM can live in: anonymous dev "00:00"
    // inode "0" (old MAP_PRIVATE SHM) or a memfd dev "00:01" with a nonzero
    // anon_inode inode (/memfd:mb).  The magic content check below is the real
    // gate; perms/dev are just candidate pre-filters.
    if !parts[1].contains('w') {
      continue;
    }
    if !parts[1].contains('p') && !parts[1].contains('s') {
      continue;
    }
    if parts[2] != "00000000" {
      continue;
    }
    if parts[3] != "00:00" && parts[3] != "00:01" {
      continue;
    }
    if parts[3] == "00:00" && parts[4] != "0" {
      continue;
    }
    let addrs: Vec<&str> = parts[0].split('-').collect();
    if addrs.len() != 2 {
      continue;
    }
    let start = u64::from_str_radix(addrs[0], 16).unwrap_or(0);
    let end = u64::from_str_radix(addrs[1], 16).unwrap_or(0);
    if end <= start {
      continue;
    }

    let region_len = (end - start) as usize;
    let scan_len = region_len.min(MAX_SCAN_BYTES);
    // Read the region in page-sized chunks and search each page for the magic.
    let mut buf = vec![0u8; 4096];
    let mut off = 0usize;
    while off < scan_len {
      let chunk = scan_len - off;
      let want = chunk.min(4096);
      let addr = start as usize + off;
      if read_target_vm(pid, addr, &mut buf[0..want]).is_err() {
        off += want;
        continue;
      }
      if want >= 4 {
        for i in 0..=want - 4 {
          if buf[i] == magic[0] && buf[i + 1] == magic[1] && buf[i + 2] == magic[2] && buf[i + 3] == magic[3] {
            // Decode the header with targeted reads so a magic landing near the
            // chunk edge is still fully decoded.
            let cand = addr + i;
            if let Some(probe) = probe_at(pid, cand as u64) {
              // Skip a duplicate hit for the same header (a magic spanning a
              // chunk boundary would otherwise be counted twice).
              if !found.iter().any(|p| p.addr == probe.addr) {
                found.push(probe);
              }
            }
          }
        }
      }
      off += want;
    }
  }
  Ok(found)
}

/// Every resident probe in `pid`, best candidate first.
///
/// Ranking is exactly "latest version, healthiest, most recently injected":
/// same-ABI probes before foreign ones, healthy before degraded, then newest
/// `injected_at`, then lowest address (so the order is total and stable).  The
/// UI presents `probes[0]` as the recommended reconnect target and offers to
/// replace the rest — at most one probe is ever selectable after an attach, and
/// [`retire_resident_probe`] is what enforces that.
///
/// Returns an empty list when the target carries no probe at all.
#[cfg(target_os = "linux")]
pub fn resident_probes(pid: i32) -> Result<Vec<ResidentProbeInfo>, String> {
  let probes = scan_resident_probes(pid).map_err(|e| e.to_string())?;
  Ok(rank_probes(probes, pid).iter().map(|p| p.info(pid)).collect())
}

/// Order probes best-first: same ABI, then healthy, then most recently
/// injected, then lowest address.  The single ranking shared by the host-facing
/// query and the attach path, so the probe the UI recommends is byte-for-byte
/// the one attach would pick under [`ResidentChoice::Auto`].
#[cfg(target_os = "linux")]
fn rank_probes(mut probes: Vec<ResidentProbe>, pid: i32) -> Vec<ResidentProbe> {
  probes.sort_by(|a, b| {
    let rank = |p: &ResidentProbe| (p.version == INTERNAL_VERSION, p.healthy(pid));
    rank(b).cmp(&rank(a)).then_with(|| b.injected_at.cmp(&a.injected_at)).then_with(|| a.addr.cmp(&b.addr))
  });
  probes
}

/// Write `bytes` into `pid` at `addr` via `process_vm_writev`.  Companion to
/// [`read_target_vm`]: the attach-time retirement path runs before any host SHM
/// is mapped, so it cannot go through the bulk-I/O channel.
#[cfg(target_os = "linux")]
fn write_target_vm(pid: i32, addr: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  use nix::sys::uio::{RemoteIoVec, process_vm_writev};
  use nix::unistd::Pid;
  if bytes.is_empty() {
    return Ok(());
  }
  let local = [std::io::IoSlice::new(bytes)];
  let remote = [RemoteIoVec { base: addr, len: bytes.len() }];
  let n = process_vm_writev(Pid::from_raw(pid), &local, &remote).map_err(|e| format!("process_vm_writev failed: {}", e))?;
  if n != bytes.len() {
    return Err(format!("Short write: {} of {}", n, bytes.len()).into());
  }
  Ok(())
}

/// Retire a resident probe so it can never be adopted again, enforcing the
/// "at most one injectable probe" invariant.
///
/// The order is load-bearing.  A probe can hold the target *parked*
/// (`park_control != 0`): tombstoning its header without releasing the park
/// would leave the game frozen forever, and would break the next injection into
/// the same process.  The tracer arm is cleared for the same reason.  Only then
/// are the liveness/dead flags lowered, and `magic` is zeroed **last** so a
/// concurrent scanner never observes a half-retired header (a zeroed magic is
/// what makes the region invisible to [`scan_resident_probes`]).
///
/// Writes go through `process_vm_writev`; if the target refuses it (another
/// tracer holds it, so `ptrace_may_access` fails) the probe is briefly
/// `PTRACE_ATTACH`ed — which *is* permitted for the same reason the debugger
/// may attach — and the tombstone is written as the tracer.  A group-stopped
/// target stays group-stopped across attach/detach: the stop is not
/// ptrace-induced, so detaching re-enters it rather than resuming the group.
///
/// Returns an error only when neither route can write, i.e. when the probe
/// genuinely cannot be retired; the caller must then abort instead of injecting
/// a second probe.
#[cfg(target_os = "linux")]
pub fn retire_resident_probe(pid: i32, addr: u64) -> Result<(), String> {
  let tombstone = |pid: i32| -> Result<(), String> {
    let at = |field: usize| addr as usize + field;
    // Release any cooperative park and dis-arm the tracer first.
    write_target_vm(pid, at(std::mem::offset_of!(SharedMem, park_control)), &0u32.to_le_bytes()).map_err(|e| e.to_string())?;
    write_target_vm(pid, at(std::mem::offset_of!(SharedMem, tracer_ctl)), &TR_CTL_IDLE.to_le_bytes()).map_err(|e| e.to_string())?;
    write_target_vm(pid, at(std::mem::offset_of!(SharedMem, alive)), &[0u8]).map_err(|e| e.to_string())?;
    write_target_vm(pid, at(std::mem::offset_of!(SharedMem, install_ok)), &0u32.to_le_bytes()).map_err(|e| e.to_string())?;
    write_target_vm(pid, at(std::mem::offset_of!(SharedMem, svc_stage)), &0u32.to_le_bytes()).map_err(|e| e.to_string())?;
    write_target_vm(pid, at(std::mem::offset_of!(SharedMem, magic)), &0u32.to_le_bytes()).map_err(|e| e.to_string())?;
    eprintln!("[dbg] retire: resident probe at {:#x} tombstoned (unparked, dis-armed, magic cleared)", addr);
    Ok(())
  };
  match tombstone(pid) {
    Ok(()) => Ok(()),
    Err(first) => {
      use nix::sys::ptrace;
      use nix::unistd::Pid;
      eprintln!("[dbg] retire: direct write refused ({}), taking over as tracer", first);
      ptrace::attach(Pid::from_raw(pid)).map_err(|e| format!("retire: cannot write probe at {:#x}: {first}; ptrace attach also failed: {e}", addr))?;
      let _ = nix::sys::wait::waitpid(Pid::from_raw(pid), Some(nix::sys::wait::WaitPidFlag::__WALL));
      let res = tombstone(pid);
      let _ = ptrace::detach(Pid::from_raw(pid), None);
      res
    }
  }
}

/// What the caller wants done about probes already resident in the target.
///
/// Attach has to pick exactly one of these before it can run, because "which
/// probe do I connect to" is a user decision when a healthy one exists and an
/// integrity decision when none does.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResidentChoice {
  /// No preference: reconnect to the single best healthy probe if there is
  /// one, otherwise replace everything and inject.  The default for callers
  /// that do not present a choice.
  #[default]
  Auto,
  /// Reconnect to the probe at this SHM header address; it must be healthy.
  Reconnect(u64),
  /// Retire every resident probe and inject a fresh copy.
  ReplaceAll,
}

/// This build's probe ABI version.  The UI compares a resident probe's version
/// (from [`resident_probes`]) against this to word the probe prompt; keeping it
/// behind a function, rather than re-exporting the constant, keeps `shm_abi`
/// out of the caller's dependency list.
#[cfg(target_os = "linux")]
pub fn internal_probe_version() -> u32 {
  INTERNAL_VERSION
}

/// An attach failure that must not be retried: retrying would repeat a
/// side effect in the target (a leaked clone child, a second injection) for no
/// chance of a different result.  The retry loop `downcast_ref`s it.
#[derive(Debug)]
struct FatalAttach(String);

impl std::fmt::Display for FatalAttach {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}

impl std::error::Error for FatalAttach {}

#[cfg(target_os = "linux")]
struct TracerRoundResult {
  state: u32,
  errno: u32,
  verified: u32,
  seen: u32,
  raw_tid: u32,
  stage: u32,
  skipped: u32,
  n: u32,
  first_tid: u32,
}

/// Per-thread diagnostic for a frozen process: for every tid, the comm/state
/// char and the current thread's `syscall` line (which on Linux carries the
/// syscall number/args plus the saved user-space sp/pc — the PC being the
/// exact eip the thread is stuck at).  Cheap; used only on a stuck resume.
#[cfg(target_os = "linux")]
fn dump_thread_syscalls(pid: i32) -> String {
  use std::fmt::Write;
  let mut out = String::new();
  let Ok(tids) = get_thread_tids(pid) else { return out };
  for tid in tids {
    let sc = std::fs::read_to_string(format!("/proc/{}/task/{}/syscall", pid, tid)).unwrap_or_default();
    let state = std::fs::read_to_string(format!("/proc/{}/task/{}/stat", pid, tid)).ok().and_then(|s| s.split(' ').nth(2).map(|c| c.to_string())).unwrap_or_default();
    let _ = write!(out, " tid={}({}) [{}]", tid, state, sc.trim());
  }
  out
}

/// Per-tid park-straggler detail: state char, kernel wait channel, the
/// `/proc` syscall line (nr/args plus the saved user-space sp/pc), and the
/// signal masks.  `SigBlk` bit 28 (SIGIO) means the thread had our park poke
/// blocked at delivery — the poke stays queued and `maybe_park` never runs,
/// which is the prime suspect for a thread that will not park.  `SigPnd` bit
/// 28 means the poke is pending and deliverable but the handler has not run
/// yet.  Read-only /proc inspection, used only when pause() misses its
/// deadline.
#[cfg(target_os = "linux")]
fn tid_park_state(pid: i32, tid: i32) -> String {
  use std::fmt::Write;
  let mut out = String::new();
  let stat = std::fs::read_to_string(format!("/proc/{}/task/{}/stat", pid, tid)).unwrap_or_default();
  let state = stat.split(' ').nth(2).unwrap_or("?").to_string();
  let wchan_raw = std::fs::read_to_string(format!("/proc/{}/task/{}/wchan", pid, tid)).unwrap_or_default();
  let wchan = wchan_raw.trim();
  let sc = std::fs::read_to_string(format!("/proc/{}/task/{}/syscall", pid, tid)).unwrap_or_default();
  let status = std::fs::read_to_string(format!("/proc/{}/task/{}/status", pid, tid)).unwrap_or_default();
  let field = |name: &str| -> String { status.lines().find_map(|l| l.strip_prefix(name)).map(|v| v.trim().to_string()).unwrap_or_default() };
  let sigblk = field("SigBlk:");
  let sigpnd = field("SigPnd:");
  let io_bit = |hex: &str| -> bool { u64::from_str_radix(hex, 16).map(|v| (v >> 28) & 1 == 1).unwrap_or(false) };
  let _ = write!(out, " tid={} state={} wchan={} SigBlk={}(io_blocked={}) SigPnd={}(io_pending={}) sc=[{}]", tid, state, if wchan.is_empty() { "-" } else { wchan }, if sigblk.is_empty() { "-" } else { sigblk.as_str() }, io_bit(&sigblk), if sigpnd.is_empty() { "-" } else { sigpnd.as_str() }, io_bit(&sigpnd), sc.trim());
  out
}

/// Classify a park straggler as "effectively frozen": asleep in the kernel
/// (state S/D — not executing user code) with our SIGIO park poke queued
/// behind a blocked mask (SigBlk bit 28 + SigPnd bit 28).  In that state the
/// poke can never run the handler, and while every sibling thread is parked
/// nothing can wake the wait during a scan, so the thread cannot mutate
/// memory mid-scan.  This is the confirmed profile of the un-parkable Wine
/// threads (futex_do_wait, indefinite FUTEX_WAIT_BITSET).  Any other state
/// (R/T/Z/gone) rejects the straggler so pause() falls back to the safe
/// revert-and-run-unparked path.
#[cfg(target_os = "linux")]
fn tid_is_effectively_frozen(pid: i32, tid: i32) -> bool {
  let stat = std::fs::read_to_string(format!("/proc/{}/task/{}/stat", pid, tid)).unwrap_or_default();
  let state = stat.split(' ').nth(2).unwrap_or("?").to_string();
  if state != "S" && state != "D" {
    return false;
  }
  let status = std::fs::read_to_string(format!("/proc/{}/task/{}/status", pid, tid)).unwrap_or_default();
  let field = |name: &str| -> String { status.lines().find_map(|l| l.strip_prefix(name)).map(|v| v.trim().to_string()).unwrap_or_default() };
  let io_bit = |hex: &str| -> bool { u64::from_str_radix(hex, 16).map(|v| (v >> 28) & 1 == 1).unwrap_or(false) };
  io_bit(&field("SigBlk:")) && io_bit(&field("SigPnd:"))
}

/// `/proc/<pid>/task/<tid>/stat` state char (`S` sleeping, `R` running,
/// `t` tracing stop, …).  Empty string if the thread is gone.
fn tid_state_char(pid: i32, tid: i32) -> String { std::fs::read_to_string(format!("/proc/{}/task/{}/stat", pid, tid)).ok().and_then(|s| s.split(' ').nth(2).map(|c| c.to_string())).unwrap_or_default() }

/// Host-side pin of a park straggler for the duration of a parked scan:
/// PTRACE_SEIZE + PTRACE_INTERRUPT, then confirm the tracing stop (waitpid
/// WNOHANG, or `/proc` state `t` as a fallback) within 1 s.  A thread in a
/// tracing stop cannot execute AT ALL, so this is a "true park" even when the
/// cooperative SIGIO poke can never deliver (SIGIO blocked → poke stays
/// queued, handler never runs).  Deliberately NO PTRACE_O_EXITKILL: if
/// Muramasa dies while holding, the kernel auto-detaches the tracee and it
/// resumes inside its futex — a crashed host can never leave the target frozen
/// behind a dead tracer.
#[cfg(target_os = "linux")]
fn ptrace_hold_tid(pid: i32, tid: i32) -> bool {
  let seize = unsafe { libc::ptrace(libc::PTRACE_SEIZE, tid, std::ptr::null_mut::<libc::c_void>(), std::ptr::null_mut::<libc::c_void>()) };
  if seize != 0 {
    return false;
  }
  unsafe {
    libc::ptrace(libc::PTRACE_INTERRUPT, tid, std::ptr::null_mut::<libc::c_void>(), std::ptr::null_mut::<libc::c_void>());
  }
  let end = std::time::Instant::now() + std::time::Duration::from_millis(1000);
  loop {
    let mut st: libc::c_int = 0;
    let wp = unsafe { libc::waitpid(tid, &mut st as *mut libc::c_int, libc::WUNTRACED | libc::WNOHANG) };
    if wp == tid {
      // Wait reaped: the thread is stopped (ptrace event stop or any stop —
      // either way it is frozen).
      return true;
    }
    if wp == -1 {
      let e = std::io::Error::last_os_error();
      if e.raw_os_error() == Some(libc::ESRCH) {
        // Thread vanished (or its process died) — can never be held.
        return false;
      }
    }
    if tid_state_char(pid, tid) == "t" {
      return true;
    }
    if std::time::Instant::now() >= end {
      return false;
    }
    std::thread::sleep(std::time::Duration::from_millis(5));
  }
}

/// Release a host-side ptrace pin taken by `ptrace_hold_tid`.  Idempotent;
/// ESRCH (thread gone) is ignored.
#[cfg(target_os = "linux")]
fn ptrace_release_tid(tid: i32) {
  unsafe {
    libc::ptrace(libc::PTRACE_DETACH, tid, std::ptr::null_mut::<libc::c_void>(), std::ptr::null_mut::<libc::c_void>());
  }
}

// ── Non-Linux process-liveness fallbacks ─────────────────────────────────
// The liveness helpers below back the Linux `/proc` reader above; on Windows
// and macOS they answer the same question through the native primitive so the
// shared (non-gated) callers keep working unchanged.
#[cfg(target_os = "windows")]
fn is_process_alive(pid: i32) -> bool {
  use windows::Win32::Foundation::{CloseHandle, WAIT_TIMEOUT};
  use windows::Win32::System::Threading::{OpenProcess, WaitForSingleObject, PROCESS_SYNCHRONIZE};
  unsafe {
    let Ok(h) = OpenProcess(PROCESS_SYNCHRONIZE, false, pid as u32) else { return false };
    // The kernel signals the process object when the last handle-relevant
    // exit bookkeeping completes, so "not yet signalled" means still running.
    let alive = WaitForSingleObject(h, 0) == WAIT_TIMEOUT;
    let _ = CloseHandle(h);
    alive
  }
}

#[cfg(target_os = "windows")]
pub fn proc_state_char(pid: i32) -> char { if is_process_alive(pid) { 'R' } else { '\0' } }

#[cfg(target_os = "windows")]
pub fn proc_live(pid: i32) -> bool { is_process_alive(pid) }

#[cfg(target_os = "macos")]
fn is_process_alive(pid: i32) -> bool { unsafe { libc::kill(pid, 0) == 0 } }

#[cfg(target_os = "macos")]
pub fn proc_state_char(pid: i32) -> char { if is_process_alive(pid) { 'R' } else { '\0' } }

#[cfg(target_os = "macos")]
pub fn proc_live(pid: i32) -> bool { is_process_alive(pid) }

/// No host-side ptrace pins exist off Linux, so this is a no-op there.
#[cfg(not(target_os = "linux"))]
fn ptrace_release_tid(_tid: i32) {}

// The injected probe services ONE request at a time over the single shared
// SHM channel (io_op/io_addr/io_len/io_data/io_done are all the same region).
// Parallel host threads calling internal_read/internal_write concurrently used
// to cross-corrupt requests — thread A could read io_done set for thread B's
// request and copy B's io_data under A's base address, producing scan matches
// whose stored addresses point at memory that never held the matched value.
// This lock makes the channel single-flight: every callback read/write roundtrip
// is serialized on the host side.  (SHM_LIFE_LOCK was only a lifetime guard.)
static SHM_OP_LOCK: Mutex<()> = Mutex::new(());

// Request header range in SharedMem, from io_magic through io_done.  The probe
// fills io_data itself for reads, so the host only needs to push this 34-byte
// block (a single page) instead of the whole mirror.
const IO_HDR_OFF: usize = std::mem::offset_of!(SharedMem, io_magic);
const IO_HDR_END: usize = std::mem::offset_of!(SharedMem, io_done) + std::mem::size_of::<AtomicBool>();
// The probe's SHM memfd fd, written in-target by the injector at injection time.
// A reconnecting (adopt) host reads this cell while briefly attached so it knows
// WHICH of the probe's fds to pidfd_getfd.
const SHM_FD_OFF: usize = std::mem::offset_of!(SharedMem, shm_fd);
// The probe handler is installed for SIGIO; that old-handler slot is index 5
// (the reserved slot never used by SIGUSR1).
const SIGIO_OLD_IDX: usize = 5;
const SIGIO_SIG: i32 = 29;

// ── Internal-mode bulk I/O provider (global SHM state) ─────────────────────
//
// The mm crate's `InternalProvider` uses standalone `fn` pointers — they
// cannot capture the live `InternalDbg` instance that lives inside the
// Muramasa worker thread.  Instead, the attach path populates a process-global
// `SHM_STATE` with the target PID, the remote SHM address, and a pointer to
// the host-side mmap.  The standalone `internal_read` / `internal_write` fns
// lock this state, build a request in the local SHM, write it to the target,
// signal SIGIO, and poll until the probe's handler completes the transfer.

struct ShmState {
  pid: i32,
  target_shm_addr: u64,
  local_shm: *mut SharedMem,
}
unsafe impl Send for ShmState {}
unsafe impl Sync for ShmState {}
impl Clone for ShmState {
  fn clone(&self) -> Self { Self { pid: self.pid, target_shm_addr: self.target_shm_addr, local_shm: self.local_shm } }
}
impl Copy for ShmState {}

/// Process-global SHM state for the internal-mode bulk I/O provider.
static SHM_STATE: Mutex<Option<ShmState>> = Mutex::new(None);

/// Guards the lifetime of `SHM_STATE.local_shm` (the host-side anonymous mmap
/// the provider reads/writes through).  Every `internal_read`/`internal_write`
/// holds the READ guard for the whole operation so the region cannot be
/// unmapped under it; teardown (`unregister_provider`/`cleanup`) takes the
/// WRITE guard and nulls `SHM_STATE` before dropping the region.  Without this,
/// a read snapshotting the raw pointer and releasing the (short) mutex then
/// dereferencing the pointer races `munmap` on process-exit → use-after-free.
static SHM_LIFE_LOCK: std::sync::RwLock<()> = std::sync::RwLock::new(());

// Process-wide wine PE bitness (WoW64-aware), cached per pid so the MZ scan
// (which reads every file-backed region through the single-flight bulk-I/O
// channel) never re-runs on the main-thread render path.  resolve_decode_bitness
// asks per disasm row; the cache is primed once at attach on the worker.
#[cfg(target_os = "linux")]
static WINE_PE_BITS_CACHE: std::sync::OnceLock<std::sync::RwLock<std::collections::HashMap<i32, (std::time::Instant, Option<u32>)>>> = std::sync::OnceLock::new();

// ── Linux hardware-watchpoint arming ────────────────────────────────────────
//
// The CPU's debug registers (DR0–DR3/DR7) are per-thread.  The probe cannot
// program them for itself: a thread can't ptrace its siblings (the kernel
// rejects same-thread-group attaches) and Linux won't restore DRs from a
// signal ucontext the way Windows restores a handler's CONTEXT.  Arming is
// therefore delegated to the probe's short-lived fork-child: the debugger
// posts a DR image + tid manifest into SHM, the probe's service thread forks a
// child that SEIZE→POKEUSER→DETACHes every listed thread, leaving DRs armed
// with NO long-term ptrace, and traps arrive as EXC_WATCHPOINT_HIT via SHM.
// The legacy long-term resident-ptrace arming scheme was retired.
//
//   arm    : on place_hw_bp / place_hw_wp and on pause()
//   clear  : on detach() / last watchpoint removed
//   missed : threads created after the last arm — re-arm on pause covers this
//            for paused targets; a running target with brand-new threads is a
//            known limitation (Windows CE polls threads; we arm on demand).

/// RAII wrapper for mmap'd shared memory.  On Linux, uses anonymous mmap (no POSIX shm file).
pub(crate) struct SharedRegion {
  ptr: *mut SharedMem,
  size: usize,
  #[cfg(target_os = "linux")]
  raw: *mut u8,
  #[cfg(target_os = "windows")]
  handle: *mut std::ffi::c_void,
  #[cfg(target_os = "macos")]
  fd: i32,
  #[cfg(target_os = "macos")]
  name: String,
}
unsafe impl Send for SharedRegion {}
unsafe impl Sync for SharedRegion {}

impl SharedRegion {
  pub fn as_region_ref(&self) -> &SharedMem { unsafe { &*self.ptr } }
  pub fn as_region_mut(&mut self) -> &mut SharedMem { unsafe { &mut *self.ptr } }
}

impl std::ops::Deref for SharedRegion {
  type Target = SharedMem;
  fn deref(&self) -> &Self::Target { unsafe { &*self.ptr } }
}
impl std::ops::DerefMut for SharedRegion {
  fn deref_mut(&mut self) -> &mut Self::Target { unsafe { &mut *self.ptr } }
}

impl Drop for SharedRegion {
  fn drop(&mut self) {
    unsafe {
      #[cfg(target_os = "linux")]
      {
        libc::munmap(self.raw as *mut libc::c_void, self.size);
      }
      #[cfg(target_os = "macos")]
      {
        libc::munmap(self.ptr as *mut libc::c_void, self.size);
      }
      #[cfg(target_os = "macos")]
      {
        libc::close(self.fd);
        if let Ok(c) = std::ffi::CString::new(self.name.clone()) {
          libc::shm_unlink(c.as_ptr());
        }
      }
      #[cfg(target_os = "windows")]
      {
        let _ = windows::Win32::System::Memory::UnmapViewOfFile(windows::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: self.ptr as *mut _ });
        let _ = windows::Win32::Foundation::CloseHandle(windows::Win32::Foundation::HANDLE(self.handle));
      }
    }
  }
}

pub(crate) enum InjectHandle {
  #[cfg(target_os = "linux")]
  Linux { pid: i32 },
  #[cfg(target_os = "windows")]
  Windows { process_handle: *mut std::ffi::c_void },
  #[cfg(target_os = "macos")]
  Macos { pid: i32 },
}
unsafe impl Send for InjectHandle {}
unsafe impl Sync for InjectHandle {}

pub struct InternalDbg {
  pid: Option<i32>,
  bitness: Option<u32>,
  endianness: Option<common::Endian>,
  status: ProcessStatus,
  breakpoints: Vec<Breakpoint>,
  /// Monotonic breakpoint id source.  Ids must never be recycled: a closed
  /// watchpoint window still identifies its breakpoint by id, so reuse would
  /// make two live windows address the same breakpoint.
  next_id: u64,
  memory_edits: Vec<MemoryEdit>,
  nav: NavHistories,
  current_address: u64,
  default_syntax: DisasmSyntax,
  hooks: Vec<HookInfo>,
  trace_state: Option<TraceState>,
  trace_stop_flag: Option<Arc<AtomicBool>>,
  shared: Option<SharedRegion>,
  inject_handle: Option<InjectHandle>,
  allocations_list: Vec<(u64, usize)>,
  /// Tid of the untraced bulk-I/O service thread (reported by the probe into
  /// SHM on its first iteration).  Pause freezes every OTHER thread and must
  /// leave this one running so reads/writes keep completing.
  service_thread: Option<i32>,
  /// DR-slot → breakpoint-id mapping kept in sync with the armed DR image
  /// (slot 0..3, mirroring what `configure_hw_watchpoints` programs).
  hw_slots: [Option<u64>; 4],
  target_shm_addr: Option<u64>,
  /// Exact injected footprint (probe library + SHM mapping spans) from the last
  /// fresh injection. `None` when a pre-existing probe was adopted instead —
  /// then the ranges are re-derived from `/proc/pid/maps` at register time.
  inject_layout: Option<injector::InjectionLayout>,
  /// FPU registers captured via ptrace during attach's initial context capture
  /// (the target is ptrace-attached only for that brief window). Serves
  /// `fpu_state()` until the probe has taken its first trap and started
  /// writing the SHM fpu capture.
  fpu_cache: Option<FpuState>,
  diag_last_trap: (u32, u32, u32),
  /// Set once the probe's fatal-fault record has been surfaced to the log, so
  /// repeated bulk ops don't spam the same record.
  fault_reported: bool,
  /// Tids held frozen via a host-side PTRACE_SEIZE+PTRACE_INTERRUPT for a
  /// "true park": the cooperative SIGIO park cannot reach threads that block
  /// SIGIO (poke stays queued, handler never runs), so the host pins those
  /// stragglers with ptrace for the duration of a parked scan.  Detached in
  /// resume()/detach(); if this process dies while holding, the kernel auto-
  /// detaches the tracees (PTRACE_O_EXITKILL is deliberately NOT set).
  park_hold: Vec<i32>,
  /// Per-breakpoint-id → last captured trap RIP, for coalescing plain HW
  /// breakpoint captures (watchpoints capture every trap instead).
  last_capture_rip: std::collections::HashMap<u64, u64>,
  /// A HW DR image was staged into SHM while the target was parked, where no
  /// tracer round can succeed (parked threads mask SIGIO, so nobody can grant
  /// PR_SET_PTRACER). `resume()` applies the pending image after the park drain,
  /// when every thread can process the grant poke again.
  hw_needs_arm: bool,
  pending_swbp_install: Option<(u64, u8)>,
  pending_swbp_restore: Option<(u64, u8)>,
  /// What the caller decided about probes already resident in the target.
  /// Consumed (reset to `Auto`) by the next attach, so a stale decision can
  /// never steer a later attach to a different process.
  resident_choice: ResidentChoice,
  pending_events: Vec<DebugEvent>,
}

/// Page mask for an mmap hint, over the whole 64-bit address.
///
/// The width matters here in a way it usually does not: mask a 64-bit address
/// with a 32-bit mask and the result is not a page-aligned address, it is a
/// *different* address -- the low half of the original, tens of terabytes away
/// from where the caller meant to allocate.
const PAGE_MASK: u64 = 0xFFFF_FFFF_FFFF_F000;

/// How far a "near" allocation may sit from its target and still be reachable
/// by the short jump that code injection is built on.
///
/// `E9 rel32` carries a signed 32-bit displacement, so ±2 GB is the edge. This is
/// the whole contract of `allocate_near`: an allocation outside this window
/// cannot be jumped to, and a caller that asked for "near" and got one anyway
/// has been handed a trap -- the jump silently grows to a 14-byte absolute form,
/// and every script that sized its patch for a 5-byte jump then writes past the
/// instructions it meant to replace.
const NEAR_REACH: u64 = 0x8000_0000;

/// The lowest address a mapping may sit at, and the top of the canonical lower
/// half of a 64-bit space. Hints outside this are refused by the kernel at best.
const NEAR_HINT_FLOOR: u64 = 0x1_0000;
const NEAR_HINT_CEIL: u64 = 0x7FFF_FFFF_F000;

/// How far from the target's own page each mmap hint may sit.
///
/// Ordered nearest-first. The memory just above and below a loaded module is
/// almost always free, and the kernel picks the gap closest to the hint, so the
/// first few entries are the ones that succeed in practice; the wide ones exist
/// for a target whose neighbourhood is already mapped, where a hint at the
/// target itself would be refused and a hint far away is better than nothing.
/// Bounded so a hopeless request costs a fixed number of syscalls instead of a
/// scan.
const NEAR_HINT_LADDER: [u64; 7] = [
  0x1_0000,
  0x10_0000,
  0x1000_0000,
  0x1_0000_0000,
  0x10_0000_0000,
  0x100_0000_0000,
  0x1000_0000_0000,
];

/// The mmap hints to try for a near allocation, nearest first.
///
/// The target's own page leads, because that is the request most likely to be
/// honoured; each rung of the ladder is tried above and below it, so a target at
/// the very top of the address space still has somewhere to go. Page-masked,
/// range-checked and de-duplicated, because a hint that repeats one already
/// tried only spends a syscall to learn the same thing twice.
fn near_hints(target_page: u64) -> Vec<u64> {
  let mut hints: Vec<u64> = Vec::new();
  let mut push = |addr: u64| {
    let hint = addr & PAGE_MASK;
    if hint < NEAR_HINT_FLOOR || hint > NEAR_HINT_CEIL || hints.contains(&hint) {
      return;
    }
    hints.push(hint);
  };
  push(target_page);
  for step in NEAR_HINT_LADDER {
    push(target_page.saturating_add(step));
    push(target_page.saturating_sub(step));
  }
  hints
}

fn trace_map_views<'a, I>(maps: I) -> Vec<trace::ModuleMapView<'a>>
where I: IntoIterator<Item = &'a mm::MemoryMap> {
  maps.into_iter().map(|m| trace::ModuleMapView {
    base: m.address.0 as u64,
    end: m.address.1 as u64,
    perms: std::borrow::Cow::Borrowed(&m.perms),
    path: std::borrow::Cow::Borrowed(m.pathname.as_deref().unwrap_or("")),
  }).collect()
}

impl Default for InternalDbg {
  fn default() -> Self { Self::new() }
}

impl InternalDbg {
  pub fn new() -> Self {
    Self {
      pid: None,
      bitness: None,
      endianness: None,
      status: ProcessStatus::Dead,
      breakpoints: Vec::new(),
      next_id: 1,
      memory_edits: Vec::new(),
      nav: NavHistories::new(),
      current_address: 0,
      default_syntax: DisasmSyntax::Gas,
      hooks: Vec::new(),
      trace_state: None,
      trace_stop_flag: None,
      shared: None,
      inject_handle: None,
      allocations_list: Vec::new(),
      service_thread: None,
      hw_slots: [None, None, None, None],
      target_shm_addr: None,
      inject_layout: None,
      fpu_cache: None,
      diag_last_trap: (0, 0, 0),
      fault_reported: false,
      park_hold: Vec::new(),
      last_capture_rip: std::collections::HashMap::new(),
      hw_needs_arm: false,
      pending_swbp_install: None,
      pending_swbp_restore: None,
      resident_choice: ResidentChoice::Auto,
      pending_events: Vec::new(),
    }
  }

  // ── Accessors ─────────────────────────────────────────────────────────

  pub fn pid(&self) -> Option<i32> { self.pid }
  pub fn is_attached(&self) -> bool { self.pid.is_some() }
  pub fn target_shm_addr(&self) -> Option<u64> { self.target_shm_addr }
  #[cfg(target_os = "linux")]
  pub fn service_thread(&self) -> Option<i32> { self.service_thread }
  /// Declare what the next attach should do about probes already resident in
  /// the target.  One-shot: attach consumes it and resets to
  /// [`ResidentChoice::Auto`].
  pub fn set_resident_choice(&mut self, choice: ResidentChoice) { self.resident_choice = choice; }
  pub fn status(&self) -> ProcessStatus { self.status }
  pub fn bitness(&self) -> Option<u32> { self.bitness }
  pub fn resolved_bitness_for(&self, pid: i32, address: u64) -> Result<u32, Box<dyn std::error::Error>> { self.resolve_decode_bitness(pid, address) }
  pub fn endianness(&self) -> common::Endian { self.endianness.unwrap_or(common::Endian::machine()) }
  pub fn breakpoints(&self) -> &[Breakpoint] { &self.breakpoints }

  pub fn drain_pending_events(&mut self) -> Vec<DebugEvent> { std::mem::take(&mut self.pending_events) }

  #[cfg(target_os = "linux")]
  fn adopt_live_hw_slots(&mut self, decoded: &[crate::hw_watchpoints::HardwareSlot]) -> usize {
    if decoded.is_empty() {
      return 0;
    }
    let mut next = self.next_id;
    let adopted = {
      let breakpoints = &mut self.breakpoints;
      let hw_slots = &mut self.hw_slots;
      crate::hw_watchpoints::adopt_orphans(breakpoints, hw_slots, decoded, || {
        let id = next;
        next += 1;
        id
      })
    };
    self.next_id = next;
    let count = adopted.len();
    self.pending_events.extend(adopted);
    count
  }

  pub fn bp_list(&self) -> &[Breakpoint] { &self.breakpoints }
  pub fn set_syntax(&mut self, syntax: DisasmSyntax) { self.default_syntax = syntax; }
  pub fn syntax(&self) -> DisasmSyntax { self.default_syntax }
  pub fn sync_pid(&mut self, pid: Option<i32>) { self.pid = pid; }
  pub fn sync_endianness(&mut self, endian: common::Endian) { self.endianness = Some(endian); }
  /// Test/debug hook: direct access to the host view of the attached SHM.
  pub fn shared_debug(&self) -> Option<&SharedMem> { self.shared.as_deref() }

  /// Derive the target's true state from live sources (the SHM memfd view —
  /// MAP_SHARED, so this host-side read *is* the target's current memory —
  /// plus a `/proc` liveness/zombie check).
  ///
  /// Deliberately bypasses `self.status` (which tracks API-call outcomes for
  /// control-flow idempotency) so a stale bookkeeping flag never taints the
  /// result.  Safe to poll from any thread: the only syscalls are two cheap
  /// `/proc` reads and a few aligned loads from the shared mapping.
  #[cfg(target_os = "linux")]
  pub fn ground_truth(&self) -> crate::GroundTruth {
    let Some(pid) = self.pid else { return crate::GroundTruth::Unknown };
    if !proc_live(pid) {
      return crate::GroundTruth::Dead;
    }
    let Some(shared) = self.shared.as_ref() else {
      // No SHM view yet (attach before the probe handshake): fall back to the
      // cached status rather than guessing.
      return match self.status {
        ProcessStatus::Paused => crate::GroundTruth::Paused,
        ProcessStatus::Dead => crate::GroundTruth::Dead,
        _ => crate::GroundTruth::Running,
      };
    };
    if shared.park_control == 0 {
      // No park requested, but the group may still be kernel-stopped (a
      // SIGSTOP group-stop leaves park_control at 0 while every thread —
      // service thread included — is frozen).  Report that instead of a
      // Running that no read can back up.
      if matches!(proc_state_char(pid), 'T' | 't') {
        return crate::GroundTruth::SignalStopped;
      }
      return crate::GroundTruth::Running;
    }
    // park_control == 1: freeze requested.  `parked_expected` only becomes a
    // real count once the probe has latched it (else the publish sentinel).
    let parked = shared.parked_count.load(Ordering::SeqCst);
    let expected = shared.parked_expected;
    if expected == 0 || expected == 0xfeed_f001 {
      return crate::GroundTruth::Pausing { parked, expected };
    }
    let held = self.park_hold.len();
    let coverage = parked as usize + held;
    if coverage >= expected as usize { crate::GroundTruth::Frozen { parked, expected, held } } else { crate::GroundTruth::Pausing { parked, expected } }
  }
  #[cfg(not(target_os = "linux"))]
  pub fn ground_truth(&self) -> crate::GroundTruth { crate::GroundTruth::Unknown }

  /// Advance the liveness heartbeat in the target SHM.
  ///
  /// Called periodically by the debugger thread while attached.  A probe
  /// handler spinning for `ack` uses this to tell a live debugger from a
  /// crashed/wedged one: if the heartbeat stops advancing for a few seconds
  /// the handler resumes the process on its own instead of leaving it stopped
  /// behind a dead debugger.
  pub fn pump_heartbeat(&mut self) {
    let Some(target_shm_addr) = self.target_shm_addr else { return };
    let hb = {
      let Some(ref mut shared) = self.shared else { return };
      let hb = shared.heartbeat.load(Ordering::Relaxed);
      shared.heartbeat.store(hb.wrapping_add(1), Ordering::Release);
      hb.wrapping_add(1)
    };
    // Only push the heartbeat to the target — never a full-struct copy.  A
    // blind sync_to_target would write our stale local event_ready/ack/
    // exception_* copies over the probe's freshly-set event fields and erase
    // a pending watchpoint trap (the clobber race).
    let off = std::mem::offset_of!(SharedMem, heartbeat);
    let bytes = hb.to_ne_bytes();
    let _ = self.write_bytes_to_target((target_shm_addr as usize) + off, &bytes);
  }

  pub fn memory_edits(&self) -> &[MemoryEdit] { &self.memory_edits }

  /// Surface the probe's fatal-fault record (first fatal SEGV/BUS/ILL/FPE it
  /// chained) to the log, at most once per attach.  Returns an owned copy of
  /// the record fields when present.
  #[cfg(target_os = "linux")]
  pub fn log_fault_record(&mut self) {
    let Some(ref shared) = self.shared else { return };
    let rec = unsafe { &*shared.ptr };
    if rec.fault_recorded == 0 && rec.panic_has == 0 {
      return;
    }
    if self.fault_reported {
      return;
    }
    self.fault_reported = true;
    if rec.fault_recorded != 0 {
      let tid = rec.fault_tid;
      let svc = self.service_thread.unwrap_or(0);
      eprintln!(
        "[dbg] fault record: signal {} si_code {} addr {:#x} rip {:#x} tid {} (service tid {}{})",
        rec.fault_sig,
        rec.fault_si_code,
        rec.fault_addr,
        rec.fault_rip,
        tid,
        svc,
        if svc != 0 && svc as u32 == tid { " = service thread" } else { "" }
      );
      let phase_str = match rec.fault_phase {
        1 => "IO",
        2 => "TRACER",
        3 => "PARK",
        4 => "MAPS",
        5 => "SLEEP",
        _ => "?",
      };
      if rec.fault_stack_count != 0 {
        eprintln!(
          "[dbg] fault stack: phase={} ({}) rsp={:#x} depth={}",
          rec.fault_phase, phase_str, rec.fault_rsp, rec.fault_stack_count
        );
        let mut line = String::from("[dbg]   caller words:");
        for w in rec.fault_stack.iter().take(rec.fault_stack_count as usize) {
          line.push_str(&format!(" {:#010x}", w));
        }
        eprintln!("{line}");
        if rec.fault_sig == 4 && rec.fault_stack_count >= 16 {
          let last_stage = rec.fault_stack[14];
          let delta = rec.fault_stack[15] as i32;
          eprintln!(
            "[dbg]   ret-vs-diag: last_stage={} ret_frame - diag_frame = {} ({:#x}) [0 = same frame]",
            last_stage, delta, rec.fault_stack[15]
          );
        }
        if rec.fault_frame_len != 0 {
          let base = rec.fault_rsp as usize - 8 - 0x20;
          eprintln!(
            "[dbg] sigframe dump @{:#x} +{}+{} bytes (pretcode@+0x20, uc@+0x28, rip@+0xd0, eflags@+0xd8, cs@+0xe0, fpstate@+0x108, siginfo@+0x1d0):",
            base, 0x20, rec.fault_frame_len
          );
          let len = rec.fault_frame_len as usize;
          let bytes = &rec.fault_frame[..len];
          let mut line = String::new();
          for (i, chunk) in bytes.chunks(16).enumerate() {
            let rel = i * 16;
            let mut tagged = false;
            macro_rules! tag {
              ($off:expr, $name:expr) => {
                if rel == $off && !tagged {
                  line.push_str(&format!(" <{}>", $name));
                  tagged = true;
                }
              };
            }
            tag!(0x20, "pretcode");
            tag!(0x28, "uc_flags");
            tag!(0x38, "uc_stack");
            tag!(0xc8, "saved_rsp");
            tag!(0xd0, "saved_rip");
            tag!(0xe0, "eflags/cs");
            tag!(0x108, "fpstate?");
            tag!(0x1d0, "siginfo");
            line.push_str(&format!("{:04x}: ", rel));
            for b in chunk {
              line.push_str(&format!("{:02x} ", b));
            }
            eprintln!("[dbg]   {line}");
            line.clear();
          }
        }
      } else {
        eprintln!(
          "[dbg] fault stack: phase={} ({}) (no stack dump — not in the service stack)",
          rec.fault_phase, phase_str
        );
      }
      if (rec.fault_acts_rc >> 16) == 0xC0A2 {
        let rd = |off: usize| -> u64 {
          let mut b = [0u8; 8];
          b.copy_from_slice(&rec.fault_acts[off..off + 8]);
          u64::from_le_bytes(b)
        };
        eprintln!(
          "[dbg] live sigacts (rc ill/io={:#x}/{}): SIGILL h={:#x} fl={:#x} re={:#x} mask={:#x} | SIGIO h={:#x} fl={:#x} re={:#x} mask={:#x}",
          rec.fault_acts_rc & 0xff,
          (rec.fault_acts_rc >> 8) & 0xff,
          rd(0),
          rd(8),
          rd(16),
          rd(24),
          rd(32),
          rd(40),
          rd(48),
          rd(56),
        );
      }
      // Dump the SIGIO-handler pretcode-corruption stage ring (last 4 slots).
      if rec.diag_pc_count != 0 {
        let count = rec.diag_pc_count;
        for i in 0..4usize {
          let slot_idx = (count.wrapping_sub(4) as usize + i) & 3;
          let off = slot_idx * 32;
          let stage = u32::from_le_bytes(rec.diag_pc_slots[off..off + 4].try_into().unwrap());
          let tid = u32::from_le_bytes(rec.diag_pc_slots[off + 4..off + 8].try_into().unwrap());
          let frame = u64::from_le_bytes(rec.diag_pc_slots[off + 8..off + 16].try_into().unwrap());
          let w = u64::from_le_bytes(rec.diag_pc_slots[off + 16..off + 24].try_into().unwrap());
          let exp = u64::from_le_bytes(rec.diag_pc_slots[off + 24..off + 32].try_into().unwrap());
          let flag = if w != exp { " <== MISMATCH" } else { "" };
          eprintln!(
            "[dbg] pc-diag slot={} stage={} tid={} frame={:#x} w={:#x} exp={:#x}{}",
            i, stage, tid, frame, w, exp, flag
          );
        }
      }
      // TEMP-DIAG: recover-stub landing captures (probe `rt_sigreturn_trampoline`).
      // `*_w` = the word at `[rsp-8]` at stub entry / before the ud2 — i.e. the
      // pretcode the handler's `ret` popped (== the address control landed on).
      // `*_rip` = address of the capture instruction (identity/offset marker).
      if rec.rec_cap_entry_w_lo | rec.rec_cap_entry_w_hi | rec.rec_cap_tail_w_lo | rec.rec_cap_tail_w_hi != 0 {
        let u32pair = |lo: u32, hi: u32| -> u64 { (lo as u64) | ((hi as u64) << 32) };
        let ew = u32pair(rec.rec_cap_entry_w_lo, rec.rec_cap_entry_w_hi);
        let er = u32pair(rec.rec_cap_entry_rip_lo, rec.rec_cap_entry_rip_hi);
        let tw = u32pair(rec.rec_cap_tail_w_lo, rec.rec_cap_tail_w_hi);
        let tr = u32pair(rec.rec_cap_tail_rip_lo, rec.rec_cap_tail_rip_hi);
        eprintln!("[dbg] recover-stub capture: entry_w={ew:#x} entry_rip={er:#x} tail_w={tw:#x} tail_rip={tr:#x}");
      }
    }
    if rec.panic_has != 0 {
      let path = unsafe {
        let p = &rec.panic_path as *const u8;
        let mut end = 0;
        while end < 48 && *p.add(end) != 0 {
          end += 1;
        }
        core::str::from_utf8_unchecked(&core::slice::from_raw_parts(p, end))
      };
      let msg = unsafe {
        let p = &rec.panic_msg as *const u8;
        let mut end = 0;
        while end < 192 && *p.add(end) != 0 {
          end += 1;
        }
        core::str::from_utf8_unchecked(&core::slice::from_raw_parts(p, end))
      };
      eprintln!("[dbg] probe panic: {}:{}: {}", path, rec.panic_line, msg);
    }
  }
  /// The probe's fatal-fault recorder is Linux-only; off Linux nothing writes
  /// those SHM fields, so this is a no-op.
  #[cfg(not(target_os = "linux"))]
  pub fn log_fault_record(&mut self) {
    let _ = self;
  }

  pub fn current_address(&self) -> u64 { self.current_address }
  pub fn go_to_address(&mut self, address: u64) { self.current_address = address; }
  pub fn nav_history(&self, pane: NavPane) -> &[(u64, String)] { self.nav.get(pane).entries() }
  pub fn nav_index(&self, pane: NavPane) -> usize { self.nav.get(pane).index() }
  pub fn nav_can_back(&self, pane: NavPane) -> bool { self.nav.get(pane).can_back() }
  pub fn nav_can_forward(&self, pane: NavPane) -> bool { self.nav.get(pane).can_forward() }
  pub fn is_tracing(&self) -> bool { self.trace_state.as_ref().map_or(false, |s| s.active) }
  pub fn trace_entries(&self) -> &[TraceEntry] {
    match &self.trace_state {
      Some(s) => &s.entries,
      None => &[],
    }
  }
  pub fn hooks(&self) -> &[HookInfo] { &self.hooks }
  pub fn allocations(&self) -> &[(u64, usize)] { &self.allocations_list }

  // ── Shared memory (platform stubs) ────────────────────────────────────

  /// Map the target's SHM memfd directly (true shared memory).  `fd` is the
  /// host-side dup obtained via pidfd_getfd during injection/adoption, already
  /// truncated to `SHM_SIZE+padding` in-target.  The +8 low-byte trick is a
  /// TARGET-side requirement (its signal handler null-checks SHM_PTR via a low
  /// byte); the host maps the same pages and points `ptr` at the SharedMem
  /// struct at file offset 8, mirroring the target's `shm_addr = raw + 8`.
  #[cfg(target_os = "linux")]
  fn create_shm(&mut self, _pid: i32, fd: i32) -> Result<(), Box<dyn std::error::Error>> {
    let page = (SharedMem::SHM_SIZE + 0xFFF) & !0xFFF;
    let map_size = page + 8;
    let raw = unsafe { libc::mmap(std::ptr::null_mut(), map_size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
    if raw == libc::MAP_FAILED {
      return Err(format!("mmap SHM memfd (fd={}) failed", fd).into());
    }
    unsafe {
      let ptr = (raw as *mut u8).add(8) as *mut SharedMem;
      libc::close(fd);
      self.shared = Some(SharedRegion { raw: raw as *mut u8, ptr, size: map_size });
    }
    Ok(())
  }

  #[cfg(target_os = "macos")]
  fn create_shm(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> { self::posix_shm::create(pid, self) }

  #[cfg(target_os = "windows")]
  fn create_shm(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    use windows::Win32::System::Memory::{CreateFileMappingA, FILE_MAP_ALL_ACCESS, MapViewOfFile, PAGE_READWRITE};
    let name = format!("MuramasaInternal_{}\0", pid);
    let size = SharedMem::SHM_SIZE;
    unsafe {
      let mapping = CreateFileMappingA(
        windows::Win32::Foundation::HANDLE::default(),
        None,
        PAGE_READWRITE,
        0,
        size as u32,
        windows::core::PCSTR(name.as_ptr()),
      )
      .map_err(|e| format!("CreateFileMappingA failed: {e}"))?;
      let ptr = MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, size);
      if ptr.Value.is_null() {
        return Err("MapViewOfFile failed".into());
      }
      let base = ptr.Value as *mut u8;
      std::ptr::write_bytes(base, 0, size);
      {
        let shared = &mut *(base as *mut SharedMem);
        shared.magic = SHM_MAGIC;
        shared.version = INTERNAL_VERSION;
        shared.alive.store(true, Ordering::Release);
      }
      self.shared = Some(SharedRegion { ptr: base as *mut SharedMem, size, handle: mapping.0 as *mut _ });
    }
    Ok(())
  }

  #[cfg(target_os = "linux")]
  fn inject_library(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    let bytes_64 = include_bytes!(concat!(env!("OUT_DIR"), "/libprobe.so"));
    // Include 32-bit probe if available; fall back to empty slice if not built.
    let bytes_32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/libprobe32.so"));
    let layout = injector::InjectionManager::inject_manual_map_bytes(pid, SharedMem::SHM_SIZE, bytes_64, bytes_32)?;
    self.target_shm_addr = Some(layout.shm_addr);
    self.inject_layout = Some(layout);
    self.inject_handle = Some(InjectHandle::Linux { pid });
    Ok(())
  }

  #[cfg(target_os = "windows")]
  fn inject_library(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = include_bytes!(concat!(env!("OUT_DIR"), "/probe.dll"));
    let tmp = std::env::temp_dir().join("probe.dll");
    std::fs::write(&tmp, bytes)?;
    // Installing a SIGSEGV handler in the target while it is ptrace'd is
    // poisoned on Linux: delivery to the NEW act refuses kernel frame setup
    // (the forced-SIGSEGV path fires with si_code=SI_KERNEL).  SIGTRAP/SIGBUS/
    // SIGILL/SIGFPE installs are unaffected.  Consequence: the injected child
    // keeps its pre-injection SIGSEGV disposition for its lifetime.  (A future
    // improvement could install SIGSEGV lazily after detach.)
    unsafe {
      std::env::set_var("INJECT_NO_SEGV", "1");
    }
    injector::InjectionManager::inject(pid as u32, tmp.to_str().ok_or("bad temp path")?)?;
    let _ = std::fs::remove_file(&tmp);
    self.inject_handle = Some(InjectHandle::Windows { process_handle: std::ptr::null_mut() });
    Ok(())
  }

  #[cfg(target_os = "macos")]
  fn inject_library(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = include_bytes!(concat!(env!("OUT_DIR"), "/libprobe.dylib"));
    let tmp = std::env::temp_dir().join("libprobe.dylib");
    std::fs::write(&tmp, bytes)?;
    injector::InjectionManager::inject(pid, tmp.to_str().ok_or("bad temp path")?)?;
    let _ = std::fs::remove_file(&tmp);
    self.inject_handle = Some(InjectHandle::Macos { pid });
    Ok(())
  }

  fn wait_for_handshake(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut ticks = 0u32;
    let pid = self.pid.ok_or("not attached")?;

    // Initial sync
    self.sync_from_target()?;

    {
      let shared = self.shared.as_ref().ok_or("shared memory not created")?;
      eprintln!(
        "[dbg] wait_for_handshake: is_valid={}, magic={:#x}, version={:#x}, heartbeat={}, alive={}, process_id={}",
        shared.is_valid(),
        shared.magic,
        shared.version,
        shared.heartbeat.load(Ordering::Acquire),
        shared.alive.load(Ordering::Acquire),
        shared.process_id
      );
    }

    loop {
      {
        let shared = self.shared.as_ref().ok_or("shared memory not created")?;
        if shared.is_valid() && shared.heartbeat.load(Ordering::Acquire) > 0 {
          eprintln!("[dbg] wait_for_handshake: OK (heartbeat={})", shared.heartbeat.load(Ordering::Acquire));
          return Ok(());
        }
      }

      if std::time::Instant::now() > deadline {
        let shared = self.shared.as_ref().ok_or("shared memory not created")?;
        eprintln!(
          "[dbg] wait_for_handshake: TIMEOUT after {}ms (ticks={}), is_valid={}, heartbeat={}, alive={}, process_id={}",
          5000,
          ticks,
          shared.is_valid(),
          shared.heartbeat.load(Ordering::Acquire),
          shared.alive.load(Ordering::Acquire),
          shared.process_id
        );
        return Err("handshake timed out".into());
      }
      std::thread::sleep(std::time::Duration::from_millis(10));
      ticks += 1;
      // Sync from target to pick up heartbeat
      match self.sync_from_target() {
        Ok(()) => {}
        Err(e) => {
          let msg = e.to_string();
          if msg.contains("ESRCH") || msg.contains("No such process") {
            if !is_process_alive(pid) {
              eprintln!("[dbg] wait_for_handshake: process {} died during handshake", pid);
              self.status = ProcessStatus::Dead;
              self.pid = None;
              self.cleanup();
              return Err("process died during handshake".into());
            }
          }
          eprintln!("[dbg] wait_for_handshake: sync error: {}", e);
        }
      }
    }
  }

  fn cleanup(&mut self) {
    // On Linux, null SHM_STATE + drop the provider under the exclusive lifetime
    // lock so no in-flight internal_read/write can dereference the region after
    // it is unmapped (see SHM_LIFE_LOCK / internal_read).  This is the region's
    // Drop (munmap) point, so it must be serialized against provider I/O.
    #[cfg(target_os = "linux")]
    {
      let _life = SHM_LIFE_LOCK.write().map_err(|e| format!("SHM_LIFE_LOCK write: {}", e));
      if _life.is_err() {
        eprintln!("[dbg] cleanup: SHM_LIFE_LOCK poisoned");
      }
      let mut guard = match SHM_STATE.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
      };
      *guard = None;
      mm::unregister_internal_provider();
      io_stall_clear();
    }
    self.shared = None;
    self.inject_handle = None;
    #[cfg(target_os = "linux")]
    {
      self.target_shm_addr = None;
    }
    #[cfg(target_os = "linux")]
    {
      self.service_thread = None;
    }
  }

  // ── Target SHM sync (Linux: process_vm_readv/writev) ────────────────
  //
  // Purity boundary (documented): in steady state the host performs NO ptrace
  // and no host syscalls touch the target at all.  The injected SHM is a true
  // shared-memory channel — a target-created memfd the host maps MAP_SHARED —
  // so every cross-boundary exchange is a direct store/load/memcpy on the same
  // physical pages.  Every read/write the user performs is serviced IN-TARGET
  // by the probe's raw-clone bulk-I/O thread (raw_copy for same-bitness,
  // probe-side process_vm for i686/Wine).  process_vm_readv/writev survive
  // ONLY as attach-time tools (probe-residency scans, adoption reads, selftest
  // before the mapping exists); the mode never depends on them in steady state.

  /// Read bytes from the target.
  ///
  /// With true shared SHM the host's `SharedMem` is mapped from the SAME memfd
  /// as the target's, so a request inside the SHM range is a plain memcpy of
  /// the already-shared pages.  Everything else (attach-time scratch, probe
  /// residency scans over `/proc/pid/maps` ranges) falls through to
  /// process_vm_readv — an attach-time-only tool under the pure mode.
  #[cfg(target_os = "linux")]
  fn read_bytes_from_target(&self, target_addr: usize, buf: &mut [u8]) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(base) = self.target_shm_addr {
      let shm_start = base as usize;
      let shm_end = shm_start + SharedMem::SHM_SIZE;
      let req_end = target_addr + buf.len();
      if target_addr >= shm_start && req_end <= shm_end && !buf.is_empty() {
        if let Some(shared) = self.shared.as_ref() {
          unsafe {
            std::ptr::copy_nonoverlapping((shared.ptr as *const u8).add(target_addr - shm_start), buf.as_mut_ptr(), buf.len());
          }
          return Ok(());
        }
      }
    }
    self.read_bytes_from_target_vm(target_addr, buf)
  }

  #[cfg(target_os = "linux")]
  fn read_bytes_from_target_vm(&self, target_addr: usize, buf: &mut [u8]) -> Result<(), Box<dyn std::error::Error>> {
    use nix::sys::uio::{RemoteIoVec, process_vm_readv};
    use nix::unistd::Pid;
    let pid = self.pid.ok_or("not attached")?;
    let len = buf.len();
    if len == 0 {
      return Ok(());
    }
    let mut local = [std::io::IoSliceMut::new(buf)];
    let remote = [RemoteIoVec { base: target_addr, len }];
    let n = process_vm_readv(Pid::from_raw(pid), &mut local, &remote).map_err(|e| format!("process_vm_readv failed: {}", e))?;
    if n != len {
      return Err(format!("Short read: {} of {}", n, len).into());
    }
    Ok(())
  }

  /// Write bytes to the target.  Same dispatch as `read_bytes_from_target`:
  /// inside the shared SHM → direct store; elsewhere → process_vm_writev.
  #[cfg(target_os = "linux")]
  fn write_bytes_to_target(&self, target_addr: usize, data: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(base) = self.target_shm_addr {
      let shm_start = base as usize;
      let shm_end = shm_start + SharedMem::SHM_SIZE;
      let req_end = target_addr + data.len();
      if target_addr >= shm_start && req_end <= shm_end && !data.is_empty() {
        if let Some(shared) = self.shared.as_ref() {
          unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), (shared.ptr as *mut u8).add(target_addr - shm_start), data.len());
          }
          return Ok(());
        }
      }
    }
    self.write_bytes_to_target_vm(target_addr, data)
  }

  #[cfg(target_os = "linux")]
  fn write_bytes_to_target_vm(&self, target_addr: usize, data: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    use nix::sys::uio::{RemoteIoVec, process_vm_writev};
    use nix::unistd::Pid;
    let pid = self.pid.ok_or("not attached")?;
    if data.is_empty() {
      return Ok(());
    }
    let local = [std::io::IoSlice::new(data)];
    let remote = [RemoteIoVec { base: target_addr, len: data.len() }];
    let n = process_vm_writev(Pid::from_raw(pid), &local, &remote).map_err(|e| format!("process_vm_writev failed: {}", e))?;
    if n != data.len() {
      return Err(format!("Short write: {} of {}", n, data.len()).into());
    }
    Ok(())
  }

  /// Read the target's SHM into the local mirror.
  #[cfg(target_os = "linux")]
  fn sync_from_target(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    // No-op: the host's SharedMem is mmap'd from the target's own memfd, so the
    // "mirror" IS the target's SHM — nothing to copy (and a copy would stomp
    // atomic state the probe is concurrently poking).
    #[allow(unused_variables)]
    let shm_addr = self.target_shm_addr.ok_or("target SHM not initialized")?;
    let _ = self.shared.as_mut().ok_or("local SHM not created")?;
    Ok(())
  }

  /// Write the local SHM mirror to the target.
  #[cfg(target_os = "linux")]
  fn sync_to_target(&self) -> Result<(), Box<dyn std::error::Error>> {
    #[allow(unused_variables)]
    let shm_addr = self.target_shm_addr.ok_or("target SHM not initialized")?;
    let _ = self.shared.as_ref().ok_or("local SHM not created")?;
    Ok(())
  }
  /// Off Linux the host's `SharedRegion` is a `CreateFileMappingA` view of the
  /// same object the injected probe maps, so the local view IS the target's SHM
  /// and there is nothing to copy — copying would race the probe's atomics.
  #[cfg(not(target_os = "linux"))]
  fn sync_from_target(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let _ = self.shared.as_mut().ok_or("local SHM not created")?;
    Ok(())
  }

  /// Counterpart to `sync_from_target`; a no-op for the same reason.
  #[cfg(not(target_os = "linux"))]
  fn sync_to_target(&self) -> Result<(), Box<dyn std::error::Error>> {
    let _ = self.shared.as_ref().ok_or("local SHM not created")?;
    Ok(())
  }

  /// Off Linux there is no in-target probe channel, so reads go straight out
  /// through the host's process API.
  #[cfg(not(target_os = "linux"))]
  fn read_bytes_from_target(&self, target_addr: usize, buf: &mut [u8]) -> Result<(), Box<dyn std::error::Error>> {
    if buf.is_empty() {
      return Ok(());
    }
    let pid = self.pid.ok_or("not attached")?;
    let bytes = mm::read(&common::Process::Unix(pid), target_addr, buf.len())?;
    if bytes.len() != buf.len() {
      return Err(format!("Short read: {} of {}", bytes.len(), buf.len()).into());
    }
    buf.copy_from_slice(&bytes);
    Ok(())
  }

  /// Counterpart to `read_bytes_from_target`.
  #[cfg(not(target_os = "linux"))]
  fn write_bytes_to_target(&self, target_addr: usize, data: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    if data.is_empty() {
      return Ok(());
    }
    let pid = self.pid.ok_or("not attached")?;
    mm::write(&common::Process::Unix(pid), target_addr, data)
  }

  /// Push ONLY the bulk-I/O channel (io_magic … io_data) to the target —
  /// never the whole mirror.  The probe owns everything above `io_data`
  /// (service_tid, fpu, park_control/parked_count, tracer, fault, alt_slot),
  /// and the host mirror holds stale values for those, so a full-struct sync
  /// from `read_bulk`/`write_bulk` would clobber probe-side state (most
  /// notably the monotonic `alt_slot` claim counter).  `data_len` is the
  /// write payload size; reads only push the request header.
  fn push_io_channel(&self, data_len: usize) -> Result<(), Box<dyn std::error::Error>> {
    // No-op with true shared SHM: request fields are written directly into the
    // same pages the probe polls (see read_bulk/write_bulk).
    let _ = data_len;
    Ok(())
  }

  /// Deliver the bulk-I/O request signal to the target and wait for the probe
  /// to service a posted request (`io_done` set).  Pure-poll on every host: the
  /// persistent service thread picks `io_pending` up on its own loop, so no
  /// SIGIO poke is issued (delivery to threads other than the probe service
  /// thread has proven fatal on a bare Linux target).
  #[cfg(target_os = "linux")]
  fn deliver_sigio_and_wait(&mut self, pid: i32, deadline: std::time::Instant) -> Result<(), Box<dyn std::error::Error>> {
    loop {
      // Give the handler a chance to run, then read the result back.
      std::thread::sleep(std::time::Duration::from_micros(20));
      self.sync_from_target()?;
      let shared = unsafe { &mut *(self.shared.as_ref().ok_or("local SHM not created")?.ptr) };
      if shared.io_pending.load(Ordering::Acquire) {
        // Still in-flight; keep waiting a bounded number of times.
      } else {
        return Ok(());
      }
      if std::time::Instant::now() >= deadline {
        self.dump_io_timeout(pid);
        return Err("bulk I/O timed out (target not servicing SIGIO? running?)".into());
      }
    }
  }

  /// Live target-SHM dump on a bulk-I/O timeout.  Reads the shared region
  /// directly (not the local mirror) so probe-side state set since the last
  /// sync is visible: service-thread tid, installer progress, fault record,
  /// trap counters and the channel flags.  Split-symptoms diagnostics — one
  /// shot so a scan-time blip logs it exactly once.
  #[cfg(target_os = "linux")]
  fn dump_io_timeout(&mut self, pid: i32) {
    use std::sync::atomic::{AtomicBool as StdAtomicBool, Ordering as StdOrdering};
    static LOGGED: StdAtomicBool = StdAtomicBool::new(false);
    if LOGGED.swap(true, StdOrdering::Relaxed) {
      return;
    }
    let alive = is_process_alive(pid);
    eprintln!("[dbg] ── BULK I/O TIMEOUT dump (pid={}, process_alive={}) ──", pid, alive);
    let read_u32 = |this: &Self, off: usize| -> Option<u32> {
      let mut b = [0u8; 4];
      this.read_bytes_from_target(this.target_shm_addr.unwrap_or(0) as usize + off, &mut b).ok()?;
      Some(u32::from_ne_bytes(b))
    };
    let read_u8 = |this: &Self, off: usize| -> Option<u32> {
      let mut b = [0u8; 1];
      this.read_bytes_from_target(this.target_shm_addr.unwrap_or(0) as usize + off, &mut b).ok()?;
      Some(b[0] as u32)
    };
    let read_str = |this: &Self, off: usize, max: usize| -> Option<String> {
      let mut out = Vec::with_capacity(max.min(256));
      let mut i = 0usize;
      while i < max {
        let mut b = [0u8; 1];
        this.read_bytes_from_target(this.target_shm_addr.unwrap_or(0) as usize + off + i, &mut b).ok()?;
        if b[0] == 0 {
          break;
        }
        out.push(b[0]);
        i += 1;
      }
      Some(String::from_utf8_lossy(&out).into_owned())
    };
    let shm = self.target_shm_addr.unwrap_or(0);
    let _ = shm;
    let service_tid = read_u32(self, std::mem::offset_of!(SharedMem, service_tid));
    let heartbeat = read_u32(self, std::mem::offset_of!(SharedMem, heartbeat));
    let io_magic = read_u32(self, std::mem::offset_of!(SharedMem, io_magic));
    let io_code = read_u32(self, std::mem::offset_of!(SharedMem, io_code));
    let io_pending = read_u8(self, std::mem::offset_of!(SharedMem, io_pending));
    let io_done = read_u8(self, std::mem::offset_of!(SharedMem, io_done));
    let install_stage = read_u32(self, std::mem::offset_of!(SharedMem, install_stage));
    let install_ok = read_u32(self, std::mem::offset_of!(SharedMem, install_ok));
    let svc_stage = read_u32(self, std::mem::offset_of!(SharedMem, svc_stage));
    let svc_polls = read_u32(self, std::mem::offset_of!(SharedMem, svc_polls));
    let fault_recorded = read_u32(self, std::mem::offset_of!(SharedMem, fault_recorded));
    let fault_sig = read_u32(self, std::mem::offset_of!(SharedMem, fault_sig));
    let fault_si_code = read_u32(self, std::mem::offset_of!(SharedMem, fault_si_code));
    let fault_addr = read_u32(self, std::mem::offset_of!(SharedMem, fault_addr));
    let fault_rip = read_u32(self, std::mem::offset_of!(SharedMem, fault_rip));
    let fault_tid = read_u32(self, std::mem::offset_of!(SharedMem, fault_tid));
    let trap_count = read_u32(self, std::mem::offset_of!(SharedMem, trap_count));
    let trap_si_code = read_u32(self, std::mem::offset_of!(SharedMem, trap_si_code));
    let trap_tid = read_u32(self, std::mem::offset_of!(SharedMem, trap_tid));
    eprintln!(
      "[dbg]   service_tid={:?} heartbeat={:?} io_magic={:?} io_code={:?} io_pending={:?} io_done={:?}",
      service_tid, heartbeat, io_magic, io_code, io_pending, io_done
    );
    eprintln!(
      "[dbg]   install_stage={:?} install_ok={:?} (6=sigaction syscalls done, 1=all returned)",
      install_stage, install_ok
    );
    eprintln!(
      "[dbg]   svc_stage={:?} svc_polls={:?} (1=entered, 2=raw gettid ok, 3=poll loop running)",
      svc_stage, svc_polls
    );
    eprintln!(
      "[dbg]   fault_recorded={:?} sig={:?} si_code={:?} addr={:#?} rip={:#?} tid={:?}",
      fault_recorded,
      fault_sig,
      fault_si_code,
      fault_addr.map(|a| a as usize),
      fault_rip.map(|a| a as usize),
      fault_tid
    );
    eprintln!("[dbg]   trap count={:?} si_code={:#?} tid={:?}", trap_count, trap_si_code, trap_tid);
    // Fatal-dispatch post-mortem ring: every SEGV/BUS/ILL/FPE the probe's
    // handler dispatched (swallow/chain/record), newest first.  When the
    // killer never re-enters our handler (SIG_DFL re-raise inside Wine's
    // ntdll double fault, SIGPIPE-from-writer, external kill), these are the
    // last fault contexts the target recorded before dying.
    let fring_head = read_u32(self, std::mem::offset_of!(SharedMem, fault_ring_head));
    if let Some(head) = fring_head {
      let ring_base = std::mem::offset_of!(SharedMem, fault_ring);
      let total = head as usize;
      eprintln!(
        "[dbg]   fault_ring: {} fatal dispatch(s) recorded (RING of {})",
        total,
        FAULT_RING_CAP
      );
      let n = total.min(FAULT_RING_CAP);
      for k in 0..n {
        let slot = (total - 1 - k) & (FAULT_RING_CAP - 1); // newest first
        let off = ring_base + slot * 20;
        let sig = read_u32(self, off);
        let si_code = read_u32(self, off + 4);
        let rip = read_u32(self, off + 8);
        let addr = read_u32(self, off + 12);
        let tid = read_u32(self, off + 16);
        eprintln!(
          "[dbg]     ring[-{}] sig={:?} si_code={:?} rip={:#x?} addr={:#x?} tid={:?}",
          k, sig, si_code, rip, addr, tid
        );
      }
    } else {
      eprintln!("[dbg]   fault_ring: (unreadable)");
    }
    // Service-thread panic record (`capture_panic` writes these then
    // `exit_group`s the whole target — a death with NO signal that reaches
    // the probe handler, so `fault_ring`/`fault_recorded` stay empty).  The
    // invisible-gap that let the i686 generals death look like a silent
    // SEGV: the panic fields were never dumped.
    let panic_has = read_u32(self, std::mem::offset_of!(SharedMem, panic_has));
    let panic_line = read_u32(self, std::mem::offset_of!(SharedMem, panic_line));
    let panic_path = read_str(self, std::mem::offset_of!(SharedMem, panic_path), 48);
    let panic_msg = read_str(self, std::mem::offset_of!(SharedMem, panic_msg), 192);
    let fault_phase = read_u32(self, std::mem::offset_of!(SharedMem, fault_phase));
    let debugger_ready = read_u8(self, std::mem::offset_of!(SharedMem, debugger_ready));
    let alive_shm = read_u8(self, std::mem::offset_of!(SharedMem, alive));
    eprintln!(
      "[dbg]   panic_has={:?} line={:?} path={:?} msg={:?}",
      panic_has, panic_line, panic_path, panic_msg
    );
    eprintln!(
      "[dbg]   fault_phase={:?} (1=IO 2=TRACER 3=PARK 4=MAPS 5=SLEEP) debugger_ready={:?} shared_alive={:?}",
      fault_phase, debugger_ready, alive_shm
    );
  }

  /// Perform a bulk read of `len` bytes from target address `addr` via the
  /// injected probe's SIGIO-serviced SHM channel.
  #[cfg(target_os = "linux")]
  fn read_bulk(&mut self, addr: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if len > IO_BUF_SZ {
      return Err(format!("read_bulk: len {} exceeds IO_BUF_SZ {}", len, IO_BUF_SZ).into());
    }
    let _op_guard = SHM_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pid = self.pid.ok_or("not attached")?;
    let shared = unsafe { &mut *(self.shared.as_ref().ok_or("local SHM not created")?.ptr) };

    shared.io_magic = IO_MAGIC;
    shared.io_seq = shared.io_seq.wrapping_add(1);
    shared.io_op = IO_OP_READ;
    shared.io_code = 0;
    shared.io_addr = addr as u64;
    shared.io_len = len as u64;
    shared.io_done.store(false, Ordering::Release);
    shared.io_pending.store(true, Ordering::Release);
    self.push_io_channel(0)?;

    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
    let bulk = self.deliver_sigio_and_wait(pid, deadline);
    self.log_fault_record();
    bulk?;

    if shared.io_code != 0 {
      return Err(format!("read_bulk: probe returned errno {}", shared.io_code).into());
    }
    Ok(shared.io_data[..len].to_vec())
  }

  /// Perform a bulk write of `data` to target address `addr` via the probe's
  /// SIGIO-serviced SHM channel.
  #[cfg(target_os = "linux")]
  fn write_bulk(&mut self, addr: usize, data: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    if data.len() > IO_BUF_SZ {
      return Err(format!("write_bulk: len {} exceeds IO_BUF_SZ {}", data.len(), IO_BUF_SZ).into());
    }
    let _op_guard = SHM_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pid = self.pid.ok_or("not attached")?;
    let shared = unsafe { &mut *(self.shared.as_ref().ok_or("local SHM not created")?.ptr) };

    shared.io_magic = IO_MAGIC;
    shared.io_seq = shared.io_seq.wrapping_add(1);
    shared.io_op = IO_OP_WRITE;
    shared.io_code = 0;
    shared.io_addr = addr as u64;
    shared.io_len = data.len() as u64;
    shared.io_data[..data.len()].copy_from_slice(data);
    shared.io_done.store(false, Ordering::Release);
    shared.io_pending.store(true, Ordering::Release);
    self.push_io_channel(data.len())?;

    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
    let bulk = self.deliver_sigio_and_wait(pid, deadline);
    self.log_fault_record();
    bulk?;

    if shared.io_code != 0 {
      // EFAULT (14) from the probe's self-process_vm write: the target page is
      // mapped but read-only (code/text, or read-only data).  External mode
      // falls back to ptrace POKEDATA; internal mode must stay ptrace-free, so
      // re-post the same payload as an in-target mprotect-write — the probe
      // lifts the covered pages to writable, copies, and restores the original
      // protection.  Everything happens in-target: no host-side syscall.
      if shared.io_code == 14 && !data.is_empty() { self.deliver_mprotect_write() } else { Err(format!("write_bulk: probe returned errno {}", shared.io_code).into()) }
    } else {
      Ok(())
    }
  }

  /// Re-post the current bulk I/O request (`io_addr/io_len/io_data` already in
  /// the SHM) as an in-target mprotect-write: lift the read-only pages to
  /// writable, copy, restore.  The probe resolves and restores the protections
  /// itself, out of its own `/proc/self/maps` read; the host's snapshot below
  /// is consulted only for the policy question of whether an executable page
  /// is being patched, and never crosses into the region.
  #[cfg(target_os = "linux")]
  fn deliver_mprotect_write(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("not attached")?;
    let shared = unsafe { &mut *(self.shared.as_ref().ok_or("local SHM not created")?.ptr) };
    let addr = shared.io_addr as usize;
    let prot = shm_region_prot_at(shared, addr)?;
    guard_parked_for_exec_patch(shared as *mut SharedMem, addr, prot)?;
    shared.io_op = IO_OP_MPROTECT_WRITE;
    shared.io_code = 0;
    shared.io_done.store(false, Ordering::Release);
    shared.io_pending.store(true, Ordering::Release);
    self.push_io_channel(0)?;

    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
    let bulk = self.deliver_sigio_and_wait(pid, deadline);
    bulk?;

    if shared.io_code != 0 {
      return Err(format!("write_bulk: probe returned errno {}", shared.io_code).into());
    }
    eprintln!("[dbg] write_bulk: read-only target page @{:#x} — mprotect-write applied", addr);
    Ok(())
  }

  /// Post a bulk read of the target's own SHM header and verify the bulk-I/O
  /// service thread serviced it.  Used as an attach-time integrity check so a
  /// dead/missing service thread fails the connect instead of the first scan.
  #[cfg(target_os = "linux")]
  fn selftest_bulk_io(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    let target_base = self.target_shm_addr.ok_or("target SHM not initialized")? as usize;

    // True end-to-end check: plant a pattern in *external* target memory (just
    // past the SHM allocation, which the probe's manual map owns and is safe to
    // read in-target), then read it back through the bulk-I/O channel.  This
    // exercises `[target memory] -> io_data`, so a probe that merely returns the
    // SHM's own io_data would FAIL here (unlike a self-copy of io_data->io_data).
    // The scratch write goes THROUGH the bulk channel too (write_bulk) so the
    // selftest never needs host-side process_vm — pure shared-SHM operation.
    let scratch = target_base + SharedMem::SHM_SIZE;
    let pattern: [u8; 16] = [0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0];
    self.write_bulk(scratch, &pattern)?;

    let raw = self.read_bulk(scratch, 0x10)?;
    if raw.len() < 0x10 {
      self.dump_bulk_channel_state(pid, target_base);
      return Err("selftest_bulk_io: short read (bulk-I/O service thread not servicing)".into());
    }
    if raw != pattern {
      self.dump_bulk_channel_state(pid, target_base);
      return Err(
        format!(
          "selftest_bulk_io: round-trip mismatch (got {:02x?}, expected {:02x?}) — bulk-I/O service thread not servicing",
          &raw[..16],
          pattern,
        )
        .into(),
      );
    }
    eprintln!(
      "[dbg] selftest_bulk_io: OK — bulk-I/O service thread round-tripped {:02x?} from external target memory @{:#x}",
      &raw[..16],
      scratch
    );
    Ok(())
  }
  /// There is no in-target bulk-I/O channel off Linux — memory traffic goes
  /// straight through the host's process API — so there is nothing to self-test.
  #[cfg(not(target_os = "linux"))]
  fn selftest_bulk_io(&mut self, _pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    self.shared.as_ref().ok_or("local SHM not created")?;
    Ok(())
  }

  /// Dump the raw target-SHM bulk-I/O channel state for diagnostics.  Reads
  /// directly from the TARGET (not the local mirror) so we can tell whether
  /// the request landed and whether the probe serviced it, regardless of any
  /// host-side mirror/sync bug.
  #[cfg(target_os = "linux")]
  fn dump_bulk_channel_state(&mut self, pid: i32, target_base: usize) {
    let r = |off: usize, n: usize| -> Vec<u8> {
      let mut b = vec![0u8; n];
      match self.read_bytes_from_target(target_base + off, &mut b) {
        Ok(_) => b,
        Err(_) => b, // zeros on failure
      }
    };
    let io_pending = r(6048, 1)[0];
    let io_done = r(6049, 1)[0];
    let io_magic = u32::from_ne_bytes(r(6016, 4).try_into().unwrap());
    let io_seq = u32::from_ne_bytes(r(6020, 4).try_into().unwrap());
    let io_op = u32::from_ne_bytes(r(6024, 4).try_into().unwrap());
    let io_code = u32::from_ne_bytes(r(6028, 4).try_into().unwrap());
    let io_addr = u64::from_ne_bytes(r(6032, 8).try_into().unwrap());
    let io_len = u64::from_ne_bytes(r(6040, 8).try_into().unwrap());
    let hdr = r(0, 0x10);
    let mut hdr_hex = String::new();
    for b in &hdr {
      hdr_hex.push_str(&format!("{:02x}", b));
    }
    let io_data = r(6050, 0x10);
    let mut data = String::new();
    for b in &io_data {
      data.push_str(&format!("{:02x}", b));
    }
    eprintln!(
      "[dbg] selftest_bulk_io: target SHM dump @{:#x}: hdr_page0={} io_magic={:#x} io_seq={} io_op={} io_code={} io_pending={} io_done={} io_addr={:#x} io_len={} io_data={}",
      target_base, hdr_hex, io_magic, io_seq, io_op, io_code, io_pending, io_done, io_addr, io_len, data,
    );
  }

  #[cfg(target_os = "linux")]
  fn run_tracer_round(&self, ctl: u32) -> Result<TracerRoundResult, Box<dyn std::error::Error>> {
    let base = self.target_shm_addr.ok_or("target SHM not initialized")? as usize;
    let write = |off: usize, bytes: &[u8]| -> Result<(), Box<dyn std::error::Error>> {
      self.write_bytes_to_target(base + off, bytes)
    };
    let read = |off: usize, bytes: &mut [u8]| -> Result<(), Box<dyn std::error::Error>> {
      self.read_bytes_from_target(base + off, bytes)
    };

    let seq_off = std::mem::offset_of!(SharedMem, tracer_seq);
    let mut seq_bytes = [0u8; 4];
    read(seq_off, &mut seq_bytes)?;
    let seq = u32::from_ne_bytes(seq_bytes).wrapping_add(1);
    write(seq_off, &seq.to_ne_bytes())?;
    write(std::mem::offset_of!(SharedMem, tracer_ctl), &ctl.to_ne_bytes())?;

    let ack_off = std::mem::offset_of!(SharedMem, tracer_ack);
    let state_off = std::mem::offset_of!(SharedMem, tracer_state);
    let errno_off = std::mem::offset_of!(SharedMem, tracer_errno);
    let deadline = std::time::Instant::now() + std::time::Duration::from_millis(3_000);
    loop {
      let mut ack = [0u8; 4];
      read(ack_off, &mut ack)?;
      if u32::from_ne_bytes(ack) == seq {
        break;
      }
      if std::time::Instant::now() > deadline {
        write(std::mem::offset_of!(SharedMem, tracer_ctl), &TR_CTL_IDLE.to_ne_bytes())?;
        let mut state = [0u8; 4];
        let mut err = [0u8; 4];
        let mut stage = [0u8; 4];
        let mut skipped = [0u8; 4];
        let mut n = [0u8; 4];
        let mut first_tid = [0u8; 4];
        let mut fork_ret = [0u8; 4];
        let mut wait_ret0 = [0u8; 4];
        let mut child_reaped = [0u8; 4];
        let mut child_status = [0u8; 4];
        let _ = read(state_off, &mut state);
        let _ = read(errno_off, &mut err);
        let _ = read(std::mem::offset_of!(SharedMem, tracer_stage), &mut stage);
        let _ = read(std::mem::offset_of!(SharedMem, tracer_skipped), &mut skipped);
        let _ = read(std::mem::offset_of!(SharedMem, tracer_n), &mut n);
        let _ = read(std::mem::offset_of!(SharedMem, tracer_first_tid), &mut first_tid);
        let _ = read(std::mem::offset_of!(SharedMem, tracer_fork_ret), &mut fork_ret);
        let _ = read(std::mem::offset_of!(SharedMem, tracer_wait_ret0), &mut wait_ret0);
        let _ = read(std::mem::offset_of!(SharedMem, tracer_child_reaped), &mut child_reaped);
        let _ = read(std::mem::offset_of!(SharedMem, tracer_child_status), &mut child_status);
        return Err(format!(
          "probe tracer round timed out (ctl={ctl} seq={seq} state={} errno={} stage={} skipped={} n={} first_tid={} fork_ret={} wait_ret0={} child_reaped={} child_status={})",
          u32::from_ne_bytes(state),
          u32::from_ne_bytes(err),
          u32::from_ne_bytes(stage),
          u32::from_ne_bytes(skipped),
          u32::from_ne_bytes(n),
          u32::from_ne_bytes(first_tid),
          u32::from_ne_bytes(fork_ret),
          u32::from_ne_bytes(wait_ret0),
          u32::from_ne_bytes(child_reaped),
          u32::from_ne_bytes(child_status)
        )
        .into());
      }
      std::thread::sleep(std::time::Duration::from_millis(1));
    }

    let mut state = [0u8; 4];
    let mut err = [0u8; 4];
    let mut verified = [0u8; 4];
    let mut seen = [0u8; 4];
    let mut raw_tid = [0u8; 4];
    let mut stage = [0u8; 4];
    let mut skipped = [0u8; 4];
    let mut n = [0u8; 4];
    let mut first_tid = [0u8; 4];
    read(state_off, &mut state)?;
    let _ = read(errno_off, &mut err);
    let _ = read(std::mem::offset_of!(SharedMem, tracer_verified), &mut verified);
    let _ = read(std::mem::offset_of!(SharedMem, tracer_seen), &mut seen);
    let _ = read(std::mem::offset_of!(SharedMem, tracer_raw_tid), &mut raw_tid);
    let _ = read(std::mem::offset_of!(SharedMem, tracer_stage), &mut stage);
    let _ = read(std::mem::offset_of!(SharedMem, tracer_skipped), &mut skipped);
    let _ = read(std::mem::offset_of!(SharedMem, tracer_n), &mut n);
    let _ = read(std::mem::offset_of!(SharedMem, tracer_first_tid), &mut first_tid);
    write(std::mem::offset_of!(SharedMem, tracer_ctl), &TR_CTL_IDLE.to_ne_bytes())?;

    let result = TracerRoundResult {
      state: u32::from_ne_bytes(state),
      errno: u32::from_ne_bytes(err),
      verified: u32::from_ne_bytes(verified),
      seen: u32::from_ne_bytes(seen),
      raw_tid: u32::from_ne_bytes(raw_tid),
      stage: u32::from_ne_bytes(stage),
      skipped: u32::from_ne_bytes(skipped),
      n: u32::from_ne_bytes(n),
      first_tid: u32::from_ne_bytes(first_tid),
    };
    if result.state != TR_STATE_OK {
      return Err(format!(
        "probe tracer round failed (ctl={ctl} state={} errno={} seen={} verified={} raw_tid={})",
        result.state, result.errno, result.seen, result.verified, result.raw_tid
      )
      .into());
    }
    Ok(result)
  }

  #[cfg(target_os = "linux")]
  fn read_hw_slots_via_tracer(&self) -> Result<Vec<crate::hw_watchpoints::HardwareSlot>, Box<dyn std::error::Error>> {
    if self.status == ProcessStatus::Paused {
      return Err("cannot read live debug registers while the target is parked".into());
    }
    let base = self.target_shm_addr.ok_or("target SHM not initialized")? as usize;
    self.write_bytes_to_target(base + std::mem::offset_of!(SharedMem, hw_read_valid), &0u32.to_ne_bytes())?;
    let round = self.run_tracer_round(TR_CTL_READ)?;
    if round.seen == 0 {
      return Err(format!("probe tracer got an empty thread manifest while reading debug registers (errno={})", round.errno).into());
    }
    let mut read_u32 = |off: usize| -> Result<u32, Box<dyn std::error::Error>> {
      let mut bytes = [0u8; 4];
      self.read_bytes_from_target(base + off, &mut bytes)?;
      Ok(u32::from_ne_bytes(bytes))
    };
    let lo = [
      read_u32(std::mem::offset_of!(SharedMem, hw_read_dr0_lo))?,
      read_u32(std::mem::offset_of!(SharedMem, hw_read_dr1_lo))?,
      read_u32(std::mem::offset_of!(SharedMem, hw_read_dr2_lo))?,
      read_u32(std::mem::offset_of!(SharedMem, hw_read_dr3_lo))?,
    ];
    let hi = [
      read_u32(std::mem::offset_of!(SharedMem, hw_read_dr0_hi))?,
      read_u32(std::mem::offset_of!(SharedMem, hw_read_dr1_hi))?,
      read_u32(std::mem::offset_of!(SharedMem, hw_read_dr2_hi))?,
      read_u32(std::mem::offset_of!(SharedMem, hw_read_dr3_hi))?,
    ];
    let dr7_lo = read_u32(std::mem::offset_of!(SharedMem, hw_read_dr7_lo))?;
    let dr7_hi = read_u32(std::mem::offset_of!(SharedMem, hw_read_dr7_hi))?;
    let valid = read_u32(std::mem::offset_of!(SharedMem, hw_read_valid))?;
    let tid = read_u32(std::mem::offset_of!(SharedMem, hw_read_tid))?;
    eprintln!("[dbg] hw read: verified={}/{} valid={} tid={} errno={} stage={}", round.verified, round.seen, valid, tid, round.errno, round.stage);
    if valid == 0 {
      return Ok(Vec::new());
    }
    let dr = [
      u64::from(lo[0]) | (u64::from(hi[0]) << 32),
      u64::from(lo[1]) | (u64::from(hi[1]) << 32),
      u64::from(lo[2]) | (u64::from(hi[2]) << 32),
      u64::from(lo[3]) | (u64::from(hi[3]) << 32),
    ];
    let dr7 = u64::from(dr7_lo) | (u64::from(dr7_hi) << 32);
    Ok(crate::hw_watchpoints::decode_slots(dr, dr7, self.bitness.unwrap_or(64) == 32))
  }

  /// Program DR0–DR3/DR7 from an (up-to-4) list of `(address, size, condition)`
  /// breakpoints, in slot order.  An empty list clears every thread's debug
  /// registers.
  ///
  /// This is the single arming mechanism in Internal mode.  The host posts the
  /// DR image into SHM and asks the probe's service thread to fork a short-lived
  /// tracer child that SEIZE→POKEUSER→DETACHes every thread.  No long-term ptrace
  /// is held: a DR fault arrives in-target as SIGTRAP, and the probe converts it
  /// into EXC_WATCHPOINT_HIT with a full SHM context capture.
  #[cfg(target_os = "linux")]
  fn configure_hw_watchpoints(&mut self, armed: &[(u64, u8, HwCondition)], _leave_running: bool) -> Result<(), Box<dyn std::error::Error>> {
    let is32 = self.bitness.unwrap_or(64) == 32;
    let mut img = crate::hw_watchpoints::DrImage::new(is32);
    for (i, (addr, size, cond)) in armed.iter().take(4).enumerate() {
      img.arm(i, *addr, *size, *cond);
    }
    let (dr, dr7) = img.finish();

    let base = self.target_shm_addr.ok_or("target SHM not initialized")? as usize;

    let dr_off = std::mem::offset_of!(SharedMem, dr0);
    for (i, value) in dr.iter().enumerate() {
      self.write_bytes_to_target(base + dr_off + i * 8, &value.to_ne_bytes())?;
    }
    self.write_bytes_to_target(base + std::mem::offset_of!(SharedMem, dr7), &dr7.to_ne_bytes())?;

    // A parked target cannot complete a tracer round at all: park loops mask
    // SIGIO (the park is entered FROM that handler), and the in-kernel stragglers
    // block it outright, so no thread ever runs PR_SET_PTRACER for the child.
    // The child would retry SEIZE ~200 ms per thread and the service thread
    // would stay stuck in waitpid past the host's ack deadline, freezing bulk
    // I/O for seconds.  Stage the DR image in SHM and mark it pending instead;
    // resume() applies it after the drain, with every thread grantable again.
    if self.status == ProcessStatus::Paused {
      self.hw_needs_arm = true;
      eprintln!(
        "[dbg] arm hw wp: deferred while paused (armed={} dr7={:#x}); resume will apply",
        armed.len(), dr7
      );
      return Ok(());
    }
    self.hw_needs_arm = false;

    let ctl = if armed.is_empty() { TR_CTL_CLEAR } else { TR_CTL_ARM };
    let round = self.run_tracer_round(ctl)?;
    let errno_val = round.errno;
    let verified_val = round.verified;
    let seen_val = round.seen;
    let raw_tid_val = round.raw_tid;
    let stage_val = round.stage;
    let skipped_val = round.skipped;
    let n_val = round.n;
    let first_tid_val = round.first_tid;
    // An empty manifest (`seen=0`) is the silent-success bug this guard exists
    // to catch: the child armed nothing yet reported OK.  Partial verification
    // is possible when a thread exits or blocks during the round; surface it
    // as a warning so a partially-armed watchpoint is never silent.
    if !armed.is_empty() && seen_val == 0 {
      return Err(format!(
        "probe tracer got an empty thread manifest (ctl={ctl} seen=0 raw_tid={raw_tid_val} errno={errno_val})"
      )
      .into());
    }
    if verified_val < seen_val {
      eprintln!(
        "[dbg] arm hw wp: partial arming verified={verified_val}/{seen_val} raw_tid={raw_tid_val} errno={errno_val} skipped={skipped_val} n={n_val} first_tid={first_tid_val} stage={stage_val}"
      );
    }

    self.rebuild_hw_slots();
    if armed.is_empty() {
      self.last_capture_rip.clear();
    }
    eprintln!(
      "[dbg] arm hw wp: armed={} dr7={:#x} verified={}/{} raw_tid={} skipped={} n={} first_tid={} stage={} (probe tracer)",
      armed.len(), dr7, verified_val, seen_val, raw_tid_val, skipped_val, n_val, first_tid_val, stage_val
    );
    Ok(())
  }

  /// Rebuild `hw_slots` to mirror the enabled hardware breakpoints in DR-slot
  /// order (slot i <-> DRi, matching the `armed` list that
  /// `configure_hw_watchpoints` programs).  The trap handler attributes a DR
  /// fault to `hw_slots[slot]`, so this MUST stay in sync with what is armed —
  /// particularly across a disable→enable, where the disable teardown clears
  /// the slots but the re-arm does not go through `place_hw_bp` again.  Without
  /// this, a re-armed watchpoint traps on a `None` slot, is mis-handled without
  /// RFLAGS.RF, and livelocks on the trapped store (target appears paused and
  /// "stays disabled").
  #[cfg(target_os = "linux")]
  fn rebuild_hw_slots(&mut self) {
    let mut slots = [None, None, None, None];
    let mut i = 0usize;
    for bp in self.breakpoints.iter() {
      if bp.bp_type == BpType::Hardware && bp.enabled {
        if i < 4 {
          slots[i] = Some(bp.id);
        }
        i += 1;
      }
    }
    self.hw_slots = slots;
  }

  /// Collect the currently-armed hardware breakpoints/watchpoints (enabled HW
  /// breakpoints, at most DR slot count) and program them via the probe's
  /// short-lived tracer child (see `configure_hw_watchpoints`).  `leave_running`
  /// is retained for call-site symmetry; the arm never stops threads, and
  /// pause()/resume() layer their own cooperative freeze on top.
  #[cfg(target_os = "linux")]
  fn arm_hw_watchpoints(&mut self, leave_running: bool) -> Result<(), Box<dyn std::error::Error>> {
    self.rebuild_hw_slots();
    let armed: Vec<(u64, u8, HwCondition)> = self.breakpoints.iter().filter(|b| b.bp_type == BpType::Hardware && b.enabled).take(4).map(|b| (b.address as u64, b.size, b.hw_condition.unwrap_or(HwCondition::Execute))).collect();
    self.configure_hw_watchpoints(&armed, leave_running)
  }

  /// Apply a DR image staged while the target was Paused.  This is the single
  /// owner for the deferred rearm used by resume(), step_in() and detach.  A
  /// staged clear is as important as a staged arm: leaving a removed return
  /// breakpoint in the target's DRs makes the next step trap on the stale
  /// address with no matching host breakpoint.  Only a staged change triggers a
  /// round: re-arming merely because a watchpoint is enabled costs one
  /// fork/SEIZE/POKEUSER/DETACH sweep per stepped instruction.
  #[cfg(target_os = "linux")]
  fn apply_pending_hw_arm(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    if !self.hw_needs_arm {
      return Ok(());
    }
    let paused = self.status == ProcessStatus::Paused;
    if paused {
      self.status = ProcessStatus::Running;
    }
    let result = self.arm_hw_watchpoints(true);
    if paused {
      self.status = ProcessStatus::Paused;
    }
    if result.is_err() {
      self.hw_needs_arm = true;
    }
    result
  }

  /// Zero every thread's debug registers and detach the resident tracers
  /// (detach / teardown).
  #[cfg(target_os = "linux")]
  fn clear_hw_watchpoints(&mut self) -> Result<(), Box<dyn std::error::Error>> { self.configure_hw_watchpoints(&[], false) }

  #[cfg(target_os = "linux")]
  fn live_hw_slots(tid: i32, is32: bool) -> Vec<crate::hw_watchpoints::HardwareSlot> {
    let mut dr = [0u64; 4];
    let mut ok = true;
    for (slot, value) in dr.iter_mut().enumerate() {
      match crate::hw_threads::peek_debug_reg(tid, slot) {
        Ok(v) => *value = v,
        Err(e) => {
          eprintln!("[dbg] attach: DR{slot} read on tid={tid} failed: {e}");
          ok = false;
        }
      }
    }
    let dr7 = match crate::hw_threads::peek_debug_reg(tid, 7) {
      Ok(v) => v,
      Err(e) => {
        eprintln!("[dbg] attach: DR7 read on tid={tid} failed: {e}");
        ok = false;
        0
      }
    };
    if !ok {
      return Vec::new();
    }
    crate::hw_watchpoints::decode_slots(dr, dr7, is32)
  }
  // ── Attach / Detach ──────────────────────────────────────────────────

  /// Complete the shared tail of attach (initial context capture, debugger_ready
  /// handshake, status fields) used by both the fresh-inject and adopt paths.
  #[cfg(target_os = "linux")]
  fn finish_attach(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    // Capture initial register context via ptrace.
    // Attaching to a thread pauses it and lets us read registers directly —
    // not via a signal-handler capture (which would interfere with Wine's own
    // signal usage, e.g. its SIGUSR1 thread-control path).
    eprintln!("[dbg] attach: capturing initial context via ptrace...");
    {
      use nix::sys::ptrace;
      use nix::unistd::Pid;
      let tids = get_thread_tids(pid).unwrap_or_default();
      let mut captured = false;
      let mut dr_adopted = false;
      for &tid in &tids {
        let cpid = Pid::from_raw(tid);
        if let Err(e) = ptrace::attach(cpid) {
          eprintln!("[dbg] attach: ptrace attach to tid={} failed: {}", tid, e);
          continue;
        }
        // Wait for the attach to stop the thread.
        let _ = nix::sys::wait::waitpid(cpid, None);
        match ptrace::getregs(cpid) {
          Ok(regs) => {
            // Write registers into the local SHM context buffer in the same
            // order as probe::capture_context:
            //   RAX RBX RCX RDX RSI RDI RBP RSP
            //   R8 R9 R10 R11 R12 R13 R14 R15
            //   RIP EFL
            if let Some(ref mut shared) = self.shared {
              // On a 32-bit target a compat PTRACE_GETREGS sign-extends
              // EIP/ESP/etc. into the 64-bit regs fields; mask them down so the
              // context shows a 32-bit (zero-extended) memory view, matching
              // probe::capture_context on i386.
              let is32 = crate::process_bitness(&common::Process::Unix(pid)).unwrap_or(64) == 32;
              let mask = if is32 { 0xFFFF_FFFFu64 } else { u64::MAX };
              let order: [u64; 18] = [
                regs.rax & mask,
                regs.rbx & mask,
                regs.rcx & mask,
                regs.rdx & mask,
                regs.rsi & mask,
                regs.rdi & mask,
                regs.rbp & mask,
                regs.rsp & mask,
                regs.r8 & mask,
                regs.r9 & mask,
                regs.r10 & mask,
                regs.r11 & mask,
                regs.r12 & mask,
                regs.r13 & mask,
                regs.r14 & mask,
                regs.r15 & mask,
                regs.rip & mask,
                regs.eflags & mask,
              ];
              let mut offset = 0usize;
              for &val in &order {
                let bytes = val.to_ne_bytes();
                let copy_len = bytes.len().min(shared.context.len() - offset);
                shared.context[offset..offset + copy_len].copy_from_slice(&bytes[..copy_len]);
                offset += copy_len;
              }
              shared.context_size = offset as u32;
              shared.faulting_tid = tid as u64;
              // NOTE: do NOT write exception_code/exception_address here. That
              // would be synced to the target over the top of the init
              // handler's pending event, leaving a phantom ProcessStopped right
              // after attach. The initial context registers are visible via
              // regs/context regardless; the code stays in the mutation-side on
              // first pause.
            }
            match crate::fpu::read_fpu_state(tid) {
              Ok(fpu) => {
                self.fpu_cache = Some(fpu);
              }
              Err(e) => {
                eprintln!("[dbg] attach: ptrace fpu read on tid={} failed: {}", tid, e);
              }
            }
            if !dr_adopted {
              let is32 = crate::process_bitness(&common::Process::Unix(pid)).unwrap_or(64) == 32;
              let decoded = Self::live_hw_slots(tid, is32);
              if !decoded.is_empty() {
                dr_adopted = true;
                let count = self.adopt_live_hw_slots(&decoded);
                eprintln!("[dbg] attach: adopted {count} live hardware slot(s) from tid={tid}");
              }
            }
            eprintln!(
              "[dbg] attach: context captured from tid={} (context_size={})",
              tid,
              self.shared.as_ref().map_or(0, |s| s.context_size)
            );
            captured = true;
          }
          Err(e) => {
            eprintln!("[dbg] attach: ptrace getregs on tid={} failed: {}", tid, e);
          }
        }
        // Detach so the thread resumes normal execution.
        ptrace::detach(cpid, None).ok();
        if captured {
          break;
        }
      }
      if !captured {
        eprintln!("[dbg] attach: WARNING: could not capture initial context from any thread");
      }
    }

    // Enable the debugger-ready flag so the signal handler captures context
    // for all signals (instead of chaining to old handlers).  Must be done
    // after the initial ptrace context capture.  Also re-arm `alive` here:
    // adopting a resident probe whose previous host detached cleanly finds it
    // parked in the service thread's idle loop (`alive` cleared by `detach`),
    // and this is the single transition that marks a live session — it resumes
    // full service (parking, maps) and re-enables the handler's ack spin.  A
    // fresh inject already has `alive` set by the shellcode; setting it again
    // is a harmless no-op.
    if let Some(ref mut shared) = self.shared {
      shared.debugger_ready = 1;
      shared.alive.store(true, Ordering::Release);
    }
    let _ = self.sync_to_target();

    // Settle leftover init-phase event machinery. The init thread's terminating
    // INT3 (and any Wine int3 during the attach window) may have left an
    // event_ready pending with a still-spinning handler that was racing the
    // debugger_ready toggle. That window used to surface a phantom
    // ProcessStopped (with that bogus capture's regs) right after attach. Its
    // captures are already EXC_INIT-tagged and suppressed by try_wait; clearing
    // the flags here is belt-and-suspenders so no stale event survives into the
    // event loop.
    let _ = self.sync_from_target();
    if let Some(ref mut shared) = self.shared {
      shared.event_ready.store(false, Ordering::Release);
      shared.ack.store(false, Ordering::Release);
    }
    let _ = self.sync_to_target();
    eprintln!("[dbg] attach: debugger_ready set, event loop active");

    self.status = ProcessStatus::Paused;
    self.bitness = Some(crate::process_bitness(&common::Process::Unix(pid)).unwrap_or(64));
    self.endianness = Some(crate::process_endianness(&common::Process::Unix(pid)).unwrap_or(common::Endian::machine()));

    // Populate the process-global SHM state and register the internal-mode
    // bulk I/O provider so mm::read / mm::write route through the probe.
    #[cfg(target_os = "linux")]
    self.register_provider(pid);

    // Prime the process-wide wine-bitness cache on the worker thread so the
    // main-thread render path never pays the expensive MZ scan cost.
    self.prime_wine_bitness();

    // Learn the untraced bulk-I/O service thread's tid so pause() can freeze
    // every other thread while leaving it running (reads/writes must keep
    // completing against the frozen target).  The service thread publishes its
    // tid into SHM on its first iteration; cross-check it against /proc/pid/task
    // so a stale/zero value can never make us freeze the wrong set.
    #[cfg(target_os = "linux")]
    {
      let st = self.shared.as_ref().and_then(|s| (s.service_tid != 0).then_some(s.service_tid as i32));
      let valid = st.map_or(false, |tid| get_thread_tids(pid).map_or(false, |t| t.contains(&tid)));
      self.service_thread = if valid { st } else { None };
      eprintln!(
        "[dbg] attach: service_thread={:?} (tid {})",
        self.service_thread,
        self.service_thread.map_or(-1, |t| t)
      );
    }

    // Lazy crash-trace marker: capture target liveness + SHM heartbeat right
    // after provider registration so a sporadic attach-time death is visible
    // (was the target already dead here, or did it die later in the event loop?).
    #[cfg(target_os = "linux")]
    {
      let alive_flag = self.shared.as_ref().map(|s| s.alive.load(Ordering::Acquire));
      let hb = self.shared.as_ref().map(|s| s.heartbeat.load(Ordering::Acquire));
      let proc_state = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok();
      let state = proc_state.and_then(|s| s.split_whitespace().nth(2).map(|c| c.to_string())).unwrap_or_else(|| "?/gone".into());
      eprintln!("[dbg] post-register: alive={:?} heartbeat={:?} pid_state={:?}", alive_flag, hb, state);
    }

    // Probe-published maps: the service thread populated the SHM maps area
    // in-target before its poll loop started.  Wait for the snapshot so the
    // first region query never falls back to a host `/proc/pid/maps` read.
    #[cfg(target_os = "linux")]
    match self.wait_for_maps_snapshot(std::time::Duration::from_secs(3)) {
      Ok(()) => {
        let count = self.shared.as_ref().map(|s| s.maps_count).unwrap_or(0);
        eprintln!(
          "[dbg] attach: probe maps snapshot ready ({} regions, gen={})",
          count,
          self.shared.as_ref().map(|s| s.maps_gen).unwrap_or(0)
        );
      }
      Err(e) => eprintln!("[dbg] attach: WARNING: {}", e),
    }
    Ok(())
  }
  /// Attach on Windows/macOS completes once the SHM mapping exists and the
  /// injected probe has picked it up; there is no ptrace context capture to do.
  #[cfg(not(target_os = "linux"))]
  fn finish_attach(&mut self, _pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    self.shared.as_ref().ok_or("local SHM not created")?;
    Ok(())
  }

  pub fn attach(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    let attach_result = self.attach_impl(pid);
    if attach_result.is_err() {
      self.pid = None;
    }
    attach_result
  }

  /// Adopt a resident probe: briefly ptrace-attach to read the probe's SHM
  /// memfd fd number (`shm_fd` cell), pidfd_getfd a dup while the ptrace
  /// relationship still satisfies `ptrace_may_access`, detach, and return the
  /// host-side fd for mmap.  No long-term tracing — this is the only attach
  /// window the adopt path ever opens.
  #[cfg(target_os = "linux")]
  fn adopt_probe(&self, pid: i32, shm_addr: u64) -> Result<i32, Box<dyn std::error::Error>> {
    use nix::sys::ptrace;
    use nix::sys::uio::{RemoteIoVec, process_vm_readv};
    use nix::unistd::Pid;

    ptrace::attach(Pid::from_raw(pid)).map_err(|e| format!("adopt: ptrace attach failed: {}", e))?;
    let result = (|| -> Result<i32, Box<dyn std::error::Error>> {
      let mut fd_bytes = [0u8; 4];
      let mut local = [std::io::IoSliceMut::new(&mut fd_bytes)];
      let remote = [RemoteIoVec { base: (shm_addr as usize) + SHM_FD_OFF, len: 4 }];
      let n = process_vm_readv(Pid::from_raw(pid), &mut local, &remote).map_err(|e| format!("adopt: process_vm_readv shm_fd: {}", e))?;
      if n != 4 {
        return Err("adopt: short shm_fd read".into());
      }
      let target_fd = u32::from_ne_bytes(fd_bytes);
      unsafe {
        let pfd = libc::syscall(libc::SYS_pidfd_open, pid as libc::pid_t, 0);
        if pfd < 0 {
          return Err(format!("adopt: pidfd_open errno={}", -pfd).into());
        }
        let got = libc::syscall(libc::SYS_pidfd_getfd, pfd, target_fd as libc::c_int, 0);
        let errno = if got < 0 { -got as i32 } else { 0 };
        libc::close(pfd as libc::c_int);
        if errno != 0 {
          return Err(format!("adopt: pidfd_getfd(fd={}) errno={}", target_fd, errno).into());
        }
        eprintln!("[dbg] adopt_probe: target shm_fd={} -> host fd={}", target_fd, got as i32);
        Ok(got as i32)
      }
    })();
    if let Err(e) = ptrace::detach(Pid::from_raw(pid), None) {
      eprintln!("[dbg] adopt_probe: ptrace detach (non-fatal): {}", e);
    }
    result
  }

  fn fresh_inject_and_attach(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    // A target that has `exec`'d but not finished mapping its C library and
    // loader is the one failure worth waiting out: the process is alive and will
    // become injectable on its own.  Every other failure -- including anything
    // after the probe was mapped -- is final, because retrying it would repeat a
    // side effect in the target (a second injection, more leaked clone
    // children) for no chance of a different result.
    const READY_WAIT: std::time::Duration = std::time::Duration::from_secs(10);
    let deadline = std::time::Instant::now() + READY_WAIT;
    let mut attempt = 0u32;
    loop {
      attempt += 1;
      self.inject_layout = None;
      self.target_shm_addr = None;
      let outcome = (|| -> Result<(), Box<dyn std::error::Error>> {
        #[cfg(target_os = "linux")]
        injector::InjectionManager::target_ready(pid)?;
        self.inject_library(pid)?;
        // The shellcode ran, so the header is mapped, but a raw-clone child
        // that never executed means the target was stopped between `clone` and
        // the child's first instruction.  Retrying would clone two more
        // permanently-stopped threads per attempt, so this is fatal.
        if self.inject_layout.is_some_and(|l| !l.service_spawned) {
          return Err(Box::new(FatalAttach(
            "the probe was mapped but its bulk-I/O service thread never started (the target is stopped or frozen); not retrying — the injection left no extra threads behind".into(),
          )));
        }
        #[cfg(target_os = "linux")]
        {
          let shm_fd = self.inject_layout.map(|l| l.shm_fd).ok_or("injection produced no SHM memfd fd")?;
          eprintln!(
            "[dbg] attach: attempt {attempt}: library injected (target_shm={:#?}), mapping shared SHM memfd (fd={})...",
            self.target_shm_addr, shm_fd
          );
          self.create_shm(pid, shm_fd)?;
        }
        #[cfg(not(target_os = "linux"))]
        self.create_shm(pid)?;
        eprintln!("[dbg] attach: attempt {attempt}: shared SHM mapped, waiting for handshake...");
        self.wait_for_handshake()?;
        self.selftest_bulk_io(pid)?;
        self.finish_attach(pid)
      })();
      match outcome {
        Ok(()) => return Ok(()),
        Err(e) => {
          let not_ready = e.downcast_ref::<injector::NotReady>().is_some();
          if not_ready {
            if std::time::Instant::now() < deadline {
              let backoff = std::time::Duration::from_millis((100 * u64::from(attempt)).min(500));
              eprintln!(
                "[dbg] attach: attempt {attempt}: pid={pid} is not ready yet ({e}); waiting for it to finish starting"
              );
              std::thread::sleep(backoff);
              continue;
            }
            eprintln!("[dbg] attach: pid={pid} never became injectable within {}s ({e})", READY_WAIT.as_secs());
            return Err(format!("the target did not finish starting within {}s ({e})", READY_WAIT.as_secs()).into());
          }
          if matches!(e.downcast_ref::<FatalAttach>(), Some(_)) {
            eprintln!("[dbg] attach: attempt {attempt} failed fatally ({e}); not retrying");
          }
          return Err(e);
        }
      }
    }
  }

  /// Reconnect to one resident probe: dup its SHM memfd, map it, handshake, and
  /// prove the service thread with the bulk self-test — except on a frozen
  /// target, where the service thread cannot run by definition and the round
  /// trip would time out against a perfectly healthy probe.  The connection
  /// itself needs no target execution, which is why a group-stopped probe is
  /// still adoptable.
  #[cfg(target_os = "linux")]
  fn adopt_and_connect(&mut self, pid: i32, shm_addr: u64, frozen: bool) -> Result<(), Box<dyn std::error::Error>> {
    self.target_shm_addr = Some(shm_addr);
    let host_fd = self.adopt_probe(pid, shm_addr)?;
    self.create_shm(pid, host_fd)?;
    eprintln!("[dbg] attach: adopted probe at {:#x}, shared SHM mapped (fd={}), waiting for handshake...", shm_addr, host_fd);
    self.wait_for_handshake()?;
    if frozen {
      eprintln!(
        "[dbg] attach: bulk-I/O self-test skipped — target state {:?} is a stopped group; reads/writes resume when the target runs",
        proc_state_char(pid)
      );
      return Ok(());
    }
    self.selftest_bulk_io(pid)
  }

  /// Tombstone every probe in `probes` except `keep` (and never the probe this
  /// session is mapped to).  Failing to retire one is reported but does not
  /// fail the attach: the connected probe is healthy and the survivor is
  /// offered — and retired — on the next attach, since ranking puts the newest
  /// probe first.
  #[cfg(target_os = "linux")]
  fn retire_probes(&self, probes: &[ResidentProbe], pid: i32, keep: Option<u64>) {
    for p in probes {
      if p.addr == 0 || Some(p.addr) == keep || Some(p.addr) == self.target_shm_addr {
        continue;
      }
      if let Err(e) = retire_resident_probe(pid, p.addr) {
        eprintln!("[dbg] attach: WARNING: could not retire probe at {:#x}: {} (it stays resident and will be offered again on the next attach)", p.addr, e);
      }
    }
  }

  fn attach_impl(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    if self.pid.is_some() {
      return Err("Already attached".into());
    }
    self.pid = Some(pid);
    #[cfg(target_os = "linux")]
    {
      self.inject_layout = None;
    }
    let choice = std::mem::replace(&mut self.resident_choice, ResidentChoice::Auto);
    eprintln!(
      "[dbg] attach: pid={}, SharedMem size_of = {} (host view sizes the target allocation), state={:?}, resident choice={:?}",
      pid,
      SharedMem::SHM_SIZE,
      proc_state_char(pid),
      choice
    );

    #[cfg(target_os = "linux")]
    {
      // A stopped *group* (`T`) cannot execute the injected shellcode's clone
      // children, so injecting is pointless and leaks permanently stopped
      // threads.  Reconnecting is fine — it needs no target execution.
      let frozen = proc_state_char(pid) == 'T';
      let probes = match scan_resident_probes(pid) {
        Ok(p) => p,
        Err(e) => {
          eprintln!("[dbg] attach: probe scan failed ({}); treating the target as probe-free", e);
          Vec::new()
        }
      };
      let ranked = rank_probes(probes, pid);
      let mut attempted: Vec<u64> = Vec::new();

      let chosen = match choice {
        ResidentChoice::Reconnect(addr) => ranked.iter().find(|p| p.addr == addr).copied(),
        ResidentChoice::ReplaceAll => None,
        ResidentChoice::Auto => ranked.first().copied(),
      };
      if let Some(p) = chosen {
        if choice == ResidentChoice::Reconnect(p.addr) && !p.healthy(pid) {
          return Err(format!(
            "the selected probe at {:#x} is not healthy (version={:#x}, install_ok={}, svc_stage={}, service_tid={})",
            p.addr, p.version, p.install_ok, p.svc_stage, p.service_tid
          )
          .into());
        }
        if p.healthy(pid) {
          eprintln!(
            "[dbg] attach: reconnecting to resident probe at {:#x} (version={:#x}, injected {:?}, {} other probe(s) resident, target state={:?})",
            p.addr,
            p.version,
            p.injected_at.map(|t| t.elapsed().map(|e| format!("{}s ago", e.as_secs())).unwrap_or_else(|_| "in the future".into())),
            ranked.len().saturating_sub(1),
            proc_state_char(pid)
          );
          match self.adopt_and_connect(pid, p.addr, frozen) {
            Ok(()) => {
              self.retire_probes(&ranked, pid, Some(p.addr));
              return self.finish_attach(pid);
            }
            Err(e) => {
              eprintln!("[dbg] attach: probe at {:#x} failed its round trip ({}); retiring it as corrupt", p.addr, e);
              let _ = retire_resident_probe(pid, p.addr);
              attempted.push(p.addr);
              self.cleanup();
              self.pid = Some(pid);
              if frozen {
                return Err(format!("the resident probe at {:#x} is unusable ({e}) and the target is signal-stopped, so no fresh copy can be injected; resume it or restart the game, then attach again", p.addr).into());
              }
            }
          }
        } else {
          eprintln!(
            "[dbg] attach: probe at {:#x} is not adoptable (version={:#x}, install_ok={}, svc_stage={}, service_tid={})",
            p.addr, p.version, p.install_ok, p.svc_stage, p.service_tid
          );
        }
      }

      if frozen {
        return Err(format!(
          "target {pid} is signal-stopped (SIGSTOP group-stop); a fresh probe cannot be injected into a stopped group. Resume it (SIGCONT) or restart the game, then attach again"
        )
        .into());
      }

      // Fresh injection keeps every existing probe alive until the new one has
      // proven itself, so a failed injection can still fall back to a healthy
      // resident probe instead of leaving the target with nothing.
      eprintln!("[dbg] attach: injecting a fresh probe copy...");
      return match self.fresh_inject_and_attach(pid) {
        Ok(()) => {
          self.retire_probes(&ranked, pid, None);
          Ok(())
        }
        Err(e) => {
          if let Some(addr) = self.target_shm_addr.take() {
            let _ = retire_resident_probe(pid, addr);
          }
          self.cleanup();
          self.pid = Some(pid);
          let fallback = ranked.iter().copied().find(|p| p.healthy(pid) && !attempted.contains(&p.addr));
          match fallback {
            Some(p) => {
              eprintln!("[dbg] attach: fresh injection failed ({}); falling back to the resident probe at {:#x}", e, p.addr);
              match self.adopt_and_connect(pid, p.addr, frozen) {
                Ok(()) => {
                  self.retire_probes(&ranked, pid, Some(p.addr));
                  self.finish_attach(pid)
                }
                Err(e2) => Err(format!("fresh injection failed ({e}); reconnecting to the resident probe at {:#x} also failed ({e2})", p.addr).into()),
              }
            }
            None => Err(e),
          }
        }
      };
    }

    // Every other platform has no resident probe to reconnect to.
    #[cfg(not(target_os = "linux"))]
    {
      eprintln!("[dbg] attach: injecting a fresh probe copy (with retry)...");
      self.fresh_inject_and_attach(pid)
    }
  }

  pub fn run(&mut self, _path: &str, _args: &[&str]) -> Result<(), Box<dyn std::error::Error>> { Err("run not yet implemented for internal backend".into()) }

  pub fn detach(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    // A dead target has no live debug registers to zero and cannot service the
    // probe's tracer round, so both rounds below are pointless and the clear
    // burns its full timeout.  Derive deadness from the existing ground-truth
    // owner; off Linux there is no SHM tracer round to skip.
    #[cfg(target_os = "linux")]
    let target_dead = matches!(self.ground_truth(), crate::GroundTruth::Dead);
    #[cfg(not(target_os = "linux"))]
    let target_dead = false;

    // The final clear below is a real tracer round, which cannot complete while
    // threads are parked.  Thaw first (reusing resume's single drain owner) so
    // every thread can grant the child again before we zero its DRs.
    if !target_dead && self.status == ProcessStatus::Paused {
      if let Err(e) = self.resume() {
        eprintln!("[dbg] detach: resume before hw clear failed: {e}");
      }
    }
    // Zero every thread's debug registers so nothing armed leaks behind.  When
    // this runs it MUST precede any `alive` teardown: in probe-watchpoint mode
    // the clear round is executed by the target's service thread (it polls
    // `tracer_ctl` on its 200µs loop), and a dead `alive` flag makes it break
    // out before it can service the request.  Nothing armed → nothing to zero;
    // a dead target → no registers that can outlive it.  Both skip the round
    // (a timed-out round can kill the target).
    #[cfg(target_os = "linux")]
    {
      let has_hw = self.breakpoints.iter().any(|b| b.bp_type == BpType::Hardware && b.enabled);
      if target_dead {
        if has_hw {
          eprintln!("[dbg] detach: target dead; skipping hw watchpoint clear");
        }
      } else if has_hw {
        if let Err(e) = self.clear_hw_watchpoints() {
          eprintln!("[dbg] detach: failed to clear hw watchpoints: {}", e);
        }
      }
    }
    if let Some(ref mut shared) = self.shared {
      shared.ack.store(true, Ordering::Release);
      shared.control = CTRL_CONTINUE; // unblock any spinning handler
      // Clear `alive` on every platform: it is the "a host is attached"
      // signal the probe's exception handler consults to release its
      // `spin_for_ack` promptly once we are gone (otherwise a post-detach
      // captured fault would spin the target for the 15 s heartbeat-stall
      // window).  It is deliberately NOT a request for the service thread to
      // exit any more: that thread idles on `!alive` instead of breaking, so a
      // later Muramasa can re-adopt the resident probe (see `io_thread_x86_64`).
      shared.alive.store(false, Ordering::Release);
      // Release any cooperatively parked thread so a paused target never stays
      // frozen behind a detach.  Do NOT zero parked_count — same reason as
      // resume: the probe balances its own counter; the host writing 0 races
      // fetch_sub.
      shared.park_control = 0;
    }
    // Write all three fields to target in one sync
    let _ = self.sync_to_target();
    // Release any ptrace-pinned stragglers (see pause): a paused target must
    // never stay frozen behind a detach, and the kernel-auto-detach safety net
    // only covers OUR death — a clean detach releases them explicitly.
    if !self.park_hold.is_empty() {
      eprintln!("[dbg] detach: detaching {} ptrace-held straggler(s)", self.park_hold.len());
      for &t in &self.park_hold {
        ptrace_release_tid(t);
      }
      self.park_hold.clear();
    }
    // Release cooperatively parked threads: clearing `park_control` lets every
    // park loop drain itself (the service thread fast-wakes them in-target on
    // the 1→0 transition), so a paused target never stays frozen behind a
    // detach — harmless if it was already running.
    // cleanup() drops the global SHM state + unregisters the internal-mode
    // provider (under SHM_LIFE_LOCK) so mm::read/write stop routing through this
    // (now-dead) backend, then unmaps the region.
    self.cleanup();
    self.pid = None;
    self.status = ProcessStatus::Dead;
    self.breakpoints.clear();
    self.memory_edits.clear();
    self.hooks.clear();
    Ok(())
  }

  /// End the target from *inside* it.
  ///
  /// Internal mode may not deliver a host `kill`/`tgkill` after attach, so the
  /// request travels the same in-target channel every read and write does: the
  /// probe's untraced service thread picks `IO_OP_TERMINATE` off its 200 µs
  /// loop and runs `exit_group` in its own address space, which tears down every
  /// thread of the target.  The probe acknowledges the request before making
  /// the syscall, so an `Ok` here means the target is running its own exit; the
  /// process's disappearance is the outcome the caller observes through the
  /// process manager.  A request the probe never acknowledged is an error and
  /// leaves the session fully intact (still attached, provider still
  /// registered) so the caller can report it and retry.
  pub fn terminate(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "linux")]
    {
      if let Err(e) = internal_terminate() {
        eprintln!("[dbg] terminate: posting IO_OP_TERMINATE failed: {e}");
        return Err(e);
      }
      // Acknowledged, so `exit_group` is running.  This pause only keeps the
      // host from unmapping the region while the target may still be touching
      // it; "did the process actually die" is the caller's question, asked
      // through the process manager.
      std::thread::sleep(std::time::Duration::from_millis(150));
    }
    self.cleanup();
    self.pid = None;
    self.status = ProcessStatus::Dead;
    self.breakpoints.clear();
    self.memory_edits.clear();
    self.hooks.clear();
    Ok(())
  }

  /// Populate the global SHM state and register the standalone bulk I/O provider
  /// with the mm dispatch so Internal-mode reads/writes reach the probe.
  #[cfg(target_os = "linux")]
  fn register_provider(&mut self, pid: i32) {
    let Some(target_shm_addr) = self.target_shm_addr else {
      eprintln!("[dbg] register_provider: no target_shm_addr, skipping provider registration");
      return;
    };
    let Some(region) = self.shared.as_ref() else {
      eprintln!("[dbg] register_provider: no local SHM, skipping provider registration");
      return;
    };
    {
      let mut guard = match SHM_STATE.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
      };
      *guard = Some(ShmState { pid, target_shm_addr, local_shm: region.ptr });
    }
    mm::register_internal_provider(mm::InternalProvider { read: internal_read, read_multi: Some(internal_read_multi), write: internal_write, maps: internal_maps, max_read: IO_BUF_SZ, refresh_maps: Some(refresh_maps_provider) });
    io_stall_clear();
    mm::set_internal_self_ranges(self.self_ranges(pid, target_shm_addr));
    eprintln!(
      "[dbg] register_provider: internal bulk-I/O provider registered (pid={}, shm={:#x})",
      pid, target_shm_addr
    );
  }

  /// Address spans inside the target that belong to the injected probe and must
  /// be excluded from scans. Returns (start, end) end-exclusive pairs, matching
  /// what the scanner's `subtract_ranges` consumes. Exact layout when freshly
  /// injected; otherwise re-derived from `/proc/pid/maps`: the anonymous region
  /// containing the SHM, plus a lone anonymous `rwxp` region (the probe's
  /// contiguous RWX mapping).
  #[cfg(target_os = "linux")]
  fn self_ranges(&self, pid: i32, shm_addr: u64) -> Vec<(usize, usize)> {
    if let Some(l) = self.inject_layout {
      let lib_end = l.lib_base as usize + l.lib_size;
      let shm_end = l.shm_base as usize + l.shm_size;
      return vec![(l.lib_base as usize, lib_end), (l.shm_base as usize, shm_end)];
    }
    let maps = std::fs::read_to_string(format!("/proc/{}/maps", pid)).ok();
    let mut out: Vec<(usize, usize)> = Vec::new();
    if let Some(maps) = maps {
      let mut rwxxp: Vec<(usize, usize)> = Vec::new();
      for line in maps.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        // Anonymous mappings have no trailing pathname token (5 fields).
        if parts.len() < 5 {
          continue;
        }
        let range = parts[0];
        let Some(mid) = range.find('-') else {
          continue;
        };
        let Ok(lo) = usize::from_str_radix(&range[..mid], 16) else {
          continue;
        };
        let Ok(hi) = usize::from_str_radix(&range[mid + 1..], 16) else {
          continue;
        };
        let anon = parts[4] == "0";
        if anon {
          if parts[1].contains('x') && parts[1].contains('w') {
            rwxxp.push((lo, hi));
          }
          if (shm_addr as usize) >= lo && (shm_addr as usize) < hi {
            out.push((lo, hi));
          }
        }
      }
      if rwxxp.len() == 1 {
        out.push(rwxxp[0]);
      } else if !rwxxp.is_empty() {
        eprintln!("[dbg] adopt: {} anon rwxp regions found, skipping probe-lib exclusion", rwxxp.len());
      }
    }
    out
  }

#[cfg(target_os = "linux")]
  /// Best-effort diagnostic for an unexpected target death: surface its final
  /// wait status (exit code / fatal signal) and any kernel oops/segfault line
  /// from the journal, so the caller can identify which thread died. Returns the
  /// reaped exit code, or a negative signal number, or `None` if unwaitable.
  fn log_target_death(&mut self, pid: i32) -> Option<i32> {
    // The probe may have first-wins-recorded the fatal fault into SHM before
    // chaining, and the local mirror still holds it even after the process is
    // reaped. Surface it first — it is the most precise origin available.
    let mut code = self.report_shm_fault();
    let mut status: i32 = 0;
    let reaped = unsafe {
      let r = libc::waitpid(pid, &mut status, libc::WNOHANG | libc::__WALL);
      r > 0
    };
    code = if reaped && libc::WIFSIGNALED(status) {
      let sig = libc::WTERMSIG(status);
      eprintln!("[dbg] death: {} terminated by signal {} (core_dumped={})", pid, sig, libc::WCOREDUMP(status));
      Some(-(sig as i32))
    } else if reaped && libc::WIFEXITED(status) {
      let c = libc::WEXITSTATUS(status);
      eprintln!("[dbg] death: {} exited with code {}", pid, c);
      Some(c)
    } else {
      // We are usually not the target's parent (wineserver/init is), so waitpid
      // reaps nothing. A still-parked zombie exposes its wait status via
      // /proc/<pid>/stat field 52 (exit_code) until the parent reaps it.
      match std::fs::read_to_string(format!("/proc/{}/stat", pid)) {
        Ok(stat) => {
          if let Some(end) = stat.rfind(')') {
            let tail = stat[end + 1..].trim();
            match tail.split_whitespace().nth(49).and_then(|f| f.parse::<u32>().ok()) {
              Some(st) if (st & 0x7f) == 0 => {
                let c = (st >> 8) & 0xff;
                eprintln!("[dbg] death: {} exited with code {} (from /proc/{}/stat field 52)", pid, c, pid);
                Some(c as i32)
              }
              Some(st) => {
                let sig = st & 0x7f;
                let core = (st >> 7) & 1;
                eprintln!(
                  "[dbg] death: {} terminated by signal {} (core_dumped={}) (from /proc/{}/stat field 52)",
                  pid, sig, core, pid
                );
                Some(-(sig as i32))
              }
              None => {
                eprintln!("[dbg] death: {} no reapable wait status (parent is not us?)", pid);
                None
              }
            }
          } else {
            eprintln!("[dbg] death: {} no reapable wait status (parent is not us?)", pid);
            None
          }
        }
        Err(_) => {
          eprintln!("[dbg] death: {} no reapable wait status (parent is not us?)", pid);
          None
        }
      }
    };
    // Prefer the wait-status-derived code; keep the SHM record's as fallback.
    if code.is_none() {
      code = self.report_shm_fault();
    }

    // Target comm (best-effort) for matching kernel dmesg fault lines, which
    // tag the *crashing thread's* tid as `<comm>[<tid>]:` — matching by the
    // attached pid alone misses thread crashes.  Linux truncates comm to 15
    // chars; `/proc/<pid>/comm` stays readable for a zombie even though this
    // host is not the target's parent, so it is available in the common window.
    let target_comm = std::fs::read_to_string(format!("/proc/{}/comm", pid))
      .ok()
      .map(|s| s.trim().to_lowercase())
      .filter(|s| !s.is_empty());

    // systemd-coredump records every fatal signal in the journal (accessible
    // even when dmesg is restricted), tagging the process name and signal. Parse
    // it for the authoritative death cause and the faulting stack trace.
    // The signal line is journaled ~1-2 s after the crash (coredump processing),
    // so retry a few times instead of racing a one-shot.
    //
    // Linux truncates comm to 15 chars, so the dropped _COMM for systemd-coredump
    // is "systemd-coredum"; match the stable SYSLOG_IDENTIFIER instead.
    for _attempt in 0..3 {
      if let Ok(out) = std::process::Command::new("journalctl").args(["-o", "cat", "SYSLOG_IDENTIFIER=systemd-coredump", "--since=30s ago"]).output() {
        let text = String::from_utf8_lossy(&out.stdout);
        let mut in_trace = false;
        let mut trace_shown = 0;
        let mut found_pid = false;
        for line in text.lines() {
          if in_trace {
            let l = line.trim_start();
            if l.starts_with('#') && l.contains("0x") {
              eprintln!("[dbg] death: journal: {}", line.trim());
              trace_shown += 1;
              if trace_shown >= 12 {
                in_trace = false;
              }
              continue;
            }
            in_trace = false;
          }
          if line.contains(&pid.to_string()) && line.contains("terminated abnormally") {
            found_pid = true;
            eprintln!("[dbg] death: journal: {}", line.trim());
            // "Process 1543754 (target.exe) ... terminated abnormally with
            // signal 11/SEGV, processing..." → leading number after "signal ".
            if code.is_none() {
              let clean = line.trim();
              if let Some(idx) = clean.find("signal ") {
                if let Some(sig) = clean[idx + 7..].split(|c: char| !c.is_ascii_digit()).next().and_then(|s| s.parse::<i32>().ok()) {
                  if sig > 0 {
                    code = Some(-sig);
                  }
                }
              }
            }
          }
          if line.contains("Stack trace of thread") && line.contains(&pid.to_string()) {
            eprintln!("[dbg] death: journal: {}", line.trim());
            in_trace = true;
          }
        }
        if found_pid {
          break;
        }
      } else {
        eprintln!("[dbg] death: journalctl unavailable (systemd journal hidden?)");
        std::thread::sleep(std::time::Duration::from_secs(1));
      }
      std::thread::sleep(std::time::Duration::from_secs(1));
    }

    // The probe's fatal-fault recorder emits a `[mrm] fatal` line to stderr,
    // which the target's launcher forwards into the journal.  Parse
    // it for fault_tid/fault_rip/fault_addr — it survives even when the SHM
    // mirror was never re-synced after the µs-short fault→death window.
    if let Ok(out) = std::process::Command::new("journalctl").args(["-o", "cat", "--since=30s ago"]).output() {
      let text = String::from_utf8_lossy(&out.stdout);
      for line in text.lines() {
        if line.contains("[mrm] fatal") {
          eprintln!("[dbg] death: probe: {}", line.trim());
        }
      }
    }

    // Kernel oops/segfault lines via dmesg (only reachable when not restricted);
    // on dmesg-restricted systems this prints the block message and returns.
    if let Ok(out) = std::process::Command::new("dmesg").arg("-T").output() {
      if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        eprintln!("[dbg] death: dmesg blocked/unavailable: {}", err.trim());
        return code;
      }
      let text = String::from_utf8_lossy(&out.stdout);
      for line in text.lines().rev().take(400) {
        let hay = line.to_lowercase();
        let hit = hay.contains("segfault") || hay.contains("general protection") || hay.contains("fatal exception") || hay.contains("kernel oops");
        let mentions = hay.contains("wine") || line.contains(&pid.to_string())
          || target_comm.as_deref().map_or(false, |c| hay.contains(c));
        if hit && (mentions || self.service_thread.map_or(false, |t| line.contains(&t.to_string()))) {
          eprintln!("[dbg] death: dmesg: {}", line.trim());
        }
      }
    } else {
      eprintln!("[dbg] death: dmesg unavailable (permissions?) — enable coredumps or check kernel log manually");
    }
    code
  }

  /// Report the probe-side fatal-fault SHM record (best-effort, once per attach)
  /// and return its decoded exit status: `Some(-signal)` when recorded.
  #[cfg(target_os = "linux")]
  fn report_shm_fault(&mut self) -> Option<i32> {
    let Some(ref shared) = self.shared else { return None };
    let rec = unsafe { &*shared.ptr };
    if rec.fault_recorded == 0 {
      return None;
    }
    self.log_fault_record();
    Some(-(rec.fault_sig as i32))
  }
  /// No probe-fault recorder off Linux; the SHM fault fields are never written
  /// there, so there is nothing to decode.
  #[cfg(not(target_os = "linux"))]
  fn report_shm_fault(&mut self) -> Option<i32> {
    let _ = self;
    None
  }

  // ── Breakpoints ───────────────────────────────────────────────────────

  fn alloc_bp_id(&mut self) -> u64 {
    let id = self.next_id;
    self.next_id += 1;
    id
  }

  pub fn place_bp(&mut self, address: usize) -> Result<u64, Box<dyn std::error::Error>> { self.place_sw_bp(address) }

  pub fn place_sw_bp(&mut self, address: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let id = self.alloc_bp_id();
    self.breakpoints.push(Breakpoint {
      id,
      address,
      bp_type: crate::BpType::Software,
      size: 1,
      condition: None,
      enabled: true,
      hit_count: 0,
      hit_tallies: std::collections::HashMap::new(),
      hw_condition: None,
      original_byte: 0,
      perf_fd: None,
      watchpoint: false,
      orphan: false,
      hits: Vec::new(),
    });
    Ok(id)
  }

  pub fn place_hw_bp(&mut self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    // Pure-internal mode cannot read DR6 (Ring 3 has no debug-register access),
    // so a trap is attributed by address-range match alone.  Two hardware
    // watchpoints on overlapping ranges would be indistinguishable — refuse to
    // arm them rather than silently mis-attribute every hit.
    let sz = size.max(1) as usize;
    let range = address..address + sz;
    if let Some(existing) = self.breakpoints.iter().find(|b| b.bp_type == BpType::Hardware && b.enabled && !(b.address >= range.end || range.start >= b.address + b.size.max(1) as usize)) {
      return Err(
        format!(
          "watchpoint at {:#x} range {:#x}..{:#x} overlaps existing hardware watchpoint {} at {:#x} (size {}); \
         overlapping hardware watchpoints cannot be attributed in pure-internal mode (no DR6)",
          address, range.start, range.end, existing.id, existing.address, existing.size
        )
        .into(),
      );
    }
    let slot = self.hw_slots.iter().position(|s| s.is_none()).ok_or("no free hardware watchpoint slots (max 4)")?;
    let id = self.alloc_bp_id();
    self.breakpoints.push(Breakpoint {
      id,
      address,
      bp_type: BpType::Hardware,
      size,
      condition: None,
      enabled: true,
      hit_count: 0,
      hit_tallies: std::collections::HashMap::new(),
      hw_condition: Some(condition),
      original_byte: 0,
      perf_fd: None,
      watchpoint: false,
      orphan: false,
      hits: Vec::new(),
    });
    self.hw_slots[slot] = Some(id);
    if let Some(ref mut shared) = self.shared {
      match slot {
        0 => shared.dr0 = address as u64,
        1 => shared.dr1 = address as u64,
        2 => shared.dr2 = address as u64,
        _ => shared.dr3 = address as u64,
      }
    }
    // The SHM dr0-3 fields above are inert compat; the REAL per-thread DRs are
    // programmed by the probe's tracer child so the watchpoint actually traps
    // (arm-and-detach keeps no long-term ptrace).
    #[cfg(target_os = "linux")]
    {
      let armed: Vec<(u64, u8, HwCondition)> = self.breakpoints.iter().filter(|b| b.bp_type == BpType::Hardware && b.enabled).take(4).map(|b| (b.address as u64, b.size, b.hw_condition.unwrap_or(HwCondition::Execute))).collect();
      if let Err(e) = self.configure_hw_watchpoints(&armed, self.status != ProcessStatus::Paused) {
        self.breakpoints.retain(|b| b.id != id);
        self.hw_slots[slot] = None;
        return Err(e);
      }
    }
    let _ = self.sync_to_target();
    Ok(id)
  }

  pub fn place_hw_wp(&mut self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    let id = self.place_hw_bp(address, size, condition)?;
    if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == id) {
      bp.watchpoint = true;
    }
    Ok(id)
  }

  pub fn place_hw_pb(&mut self, address: usize, condition: HwCondition, _count: u64) -> Result<u64, Box<dyn std::error::Error>> { self.place_hw_bp(address, 0, condition) }

  pub fn get_hw_pb_count(&self, _bp_id: u64) -> Result<u64, Box<dyn std::error::Error>> { Ok(self.breakpoints.iter().filter(|b| b.bp_type == crate::BpType::Hardware).count() as u64) }

  pub fn place_conditional_bp(&mut self, address: usize, condition: &str) -> Result<u64, Box<dyn std::error::Error>> {
    let id = self.place_sw_bp(address)?;
    if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == id) {
      bp.condition = Some(condition.to_string());
    }
    Ok(id)
  }

  pub fn remove_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    self.breakpoints.retain(|b| b.id != id);
    if let Some(slot) = self.hw_slots.iter().position(|s| *s == Some(id)) {
      self.hw_slots[slot] = None;
    }
    #[cfg(target_os = "linux")]
    self.rearm_internal_hw_if_needed()?;
    Ok(())
  }
  pub fn enable_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == id) {
      bp.enabled = true;
    }
    #[cfg(target_os = "linux")]
    self.rearm_internal_hw_if_needed()?;
    Ok(())
  }
  pub fn disable_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == id) {
      bp.enabled = false;
    }
    #[cfg(target_os = "linux")]
    self.rearm_internal_hw_if_needed()?;
    Ok(())
  }

  /// Rebuild the DR image after remove/enable/disable via the probe's tracer
  /// child.  IF there are no enabled hardware breakpoints left, everything is
  /// cleared; otherwise they are re-armed.
  #[cfg(target_os = "linux")]
  fn rearm_internal_hw_if_needed(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let has_hw = self.breakpoints.iter().any(|b| b.bp_type == BpType::Hardware);
    if !has_hw {
      return self.clear_hw_watchpoints();
    }
    self.rebuild_hw_slots();
    let armed: Vec<(u64, u8, HwCondition)> = self.breakpoints.iter().filter(|b| b.bp_type == BpType::Hardware && b.enabled).take(4).map(|b| (b.address as u64, b.size, b.hw_condition.unwrap_or(HwCondition::Execute))).collect();
    self.configure_hw_watchpoints(&armed, self.status != ProcessStatus::Paused)
  }

  pub fn set_breakpoints(&mut self, bps: Vec<Breakpoint>) {
    let highest = bps.iter().map(|b| b.id).max().unwrap_or(0);
    self.next_id = self.next_id.max(highest + 1);
    self.breakpoints = bps;
  }

  // ── Registers ─────────────────────────────────────────────────────────

  pub fn registers(&self) -> Result<Registers, Box<dyn std::error::Error>> {
    let shared = self.shared.as_ref().ok_or("not attached")?;
    let ctx_size = shared.context_size as usize;
    if ctx_size < 144 {
      return Err("no context available".into());
    }
    let ctx = &shared.context;
    macro_rules! r {
      ($off:expr) => {
        u64::from_ne_bytes(ctx[$off..$off + 8].try_into().unwrap())
      };
    }
    // Signal handler writes: RAX, RBX, RCX, RDX, RSI, RDI, RBP, RSP,
    // R8, R9, R10, R11, R12, R13, R14, R15, RIP, RFLAGS (18 × 8 = 144)
    Ok(Registers {
      rax: r!(0),
      rbx: r!(8),
      rcx: r!(16),
      rdx: r!(24),
      rsi: r!(32),
      rdi: r!(40),
      rbp: r!(48),
      rsp: r!(56),
      r8: r!(64),
      r9: r!(72),
      r10: r!(80),
      r11: r!(88),
      r12: r!(96),
      r13: r!(104),
      r14: r!(112),
      r15: r!(120),
      rip: r!(128),
      eflags: r!(136),
      cs: 0,
      ss: 0,
      ds: 0,
      es: 0,
      fs: 0,
      gs: 0,
      fs_base: 0,
      gs_base: 0,
    })
  }

  pub fn set_registers(&mut self, _regs: &Registers) -> Result<(), Box<dyn std::error::Error>> { Ok(()) }
  pub fn set_rip(&mut self, address: u64) -> Result<u64, Box<dyn std::error::Error>> { Ok(address) }
  pub fn fpu_state(&self) -> Result<FpuState, Box<dyn std::error::Error>> {
    // Prefer the probe's signal-frame capture (works while the target runs);
    // fall back to the attach-time ptrace capture so FPU is always present
    // before the probe has taken a trap.
    if let Some(shared) = self.shared.as_ref() {
      let size = shared.fpu_size as usize;
      if size != 0 && size <= shared.fpu.len() {
        let data = &shared.fpu[..size];
        return Ok(crate::fpu::parse_shm_fpu(data, shared.fpu_is_xsave != 0));
      }
    }
    self.fpu_cache.clone().ok_or("no fpu context available".into())
  }
  pub fn set_fpu_state(&mut self, _state: &FpuState) -> Result<(), Box<dyn std::error::Error>> { Ok(()) }

  /// Instruction bytes the probe captured in-target at the last trap RIP.
  /// Empty until the first trap; a host bulk-I/O read is the fallback, but that
  /// channel cannot be serviced while the trapping handler spins for its ack.
  pub fn trap_code_bytes(&self) -> Vec<u8> {
    self.shared.as_ref().map_or(Vec::new(), |s| {
      let n = (s.trap_code_len as usize).min(s.trap_code.len());
      s.trap_code[..n].to_vec()
    })
  }

  pub fn trap_code_before_bytes(&self) -> Vec<u8> {
    self.shared.as_ref().map_or(Vec::new(), |s| {
      let n = (s.trap_code_before_len as usize).min(s.trap_code_before.len());
      s.trap_code_before[..n].to_vec()
    })
  }

  // ── Memory ────────────────────────────────────────────────────────────

  pub fn read_memory(&self, address: usize, length: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("not attached")?;
    mm::read(&common::Process::Unix(pid), address, length)
  }

  pub fn read_mem(&self, address: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> { self.read_memory(address, len) }

  pub fn write_bytes(&mut self, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("not attached")?;
    mm::write(&common::Process::Unix(pid), address, bytes)
  }

  pub fn write_value(&mut self, address: u64, view: HexViewType, value: &str) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = parse_value_as_bytes_e(value, view, self.endianness())?;
    self.write_bytes(address as usize, &bytes)
  }

  pub fn pop_memory_edit(&mut self) -> Option<MemoryEdit> { self.memory_edits.pop() }
  pub fn add_memory_edit(&mut self, edit: MemoryEdit) { self.memory_edits.push(edit); }
  pub fn remove_memory_edit(&mut self, index: usize) -> Option<MemoryEdit> { if index < self.memory_edits.len() { Some(self.memory_edits.remove(index)) } else { None } }

  pub fn undo_last_write(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(edit) = self.memory_edits.pop() {
      let pid = self.pid.ok_or("not attached")?;
      mm::write(&common::Process::Unix(pid), edit.address, &edit.original_bytes)?;
    }
    Ok(())
  }

  pub fn undo_write(&mut self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
    if index < self.memory_edits.len() {
      let edit = self.memory_edits.remove(index);
      let pid = self.pid.ok_or("not attached")?;
      mm::write(&common::Process::Unix(pid), edit.address, &edit.original_bytes)?;
    }
    Ok(())
  }

  // ── Disassembly ───────────────────────────────────────────────────────

  #[cfg(target_os = "linux")]
  fn wine_pe_bits_cache() -> &'static std::sync::RwLock<std::collections::HashMap<i32, (std::time::Instant, Option<u32>)>> { WINE_PE_BITS_CACHE.get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new())) }

  #[cfg(target_os = "linux")]
  fn wine_bitness_scan(pid: i32) -> Option<u32> {
    let now = std::time::Instant::now();
    {
      let g = Self::wine_pe_bits_cache().read().ok()?;
      if let Some((at, bits)) = g.get(&pid) {
        if now.duration_since(*at) < std::time::Duration::from_secs(10) {
          return *bits;
        }
      }
    }
    let bits = crate::check_wine_pe_bitness(pid);
    {
      let mut w = Self::wine_pe_bits_cache().write().ok()?;
      if w.len() > 64 {
        w.clear();
      }
      w.insert(pid, (now, bits));
    }
    bits
  }
  #[cfg(not(target_os = "linux"))]
  fn wine_bitness_scan(_pid: i32) -> Option<u32> { None }

  /// Prime the cached wine-bitness scan during attach (worker thread), so the
  /// first main-thread row resolve after attach never pays the MZ scan cost.
  #[cfg(target_os = "linux")]
  fn prime_wine_bitness(&self) {
    if let Some(pid) = self.pid {
      let _ = Self::wine_bitness_scan(pid);
    }
  }
  #[cfg(not(target_os = "linux"))]
  fn prime_wine_bitness(&self) {}

  fn resolve_decode_bitness(&self, pid: i32, address: u64) -> Result<u32, Box<dyn std::error::Error>> {
    let image = crate::image_bitness(&common::Process::Unix(pid), address)?;
    let bitness = if let Some(b) = image {
      b
    } else if self.bitness != Some(32) {
      Self::wine_bitness_scan(pid).or(self.bitness).unwrap_or(64)
    } else {
      self.bitness.unwrap_or(64)
    };
    if image.is_none() {
      static LOGGED: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
      if LOGGED.swap(pid, std::sync::atomic::Ordering::Relaxed) != pid {
        eprintln!(
          "[disasm][diag] pid={} addr={:#x} image_bitness=None self.bitness={:?} chosen={}",
          pid, address, self.bitness, bitness
        );
      }
    }
    Ok(bitness)
  }

  pub fn disassemble(&self, address: u64, count: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> { self.disassemble_with_syntax(address, count, self.default_syntax) }

  pub fn disassemble_with_syntax(&self, address: u64, count: usize, syntax: DisasmSyntax) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("not attached")?;
    let bitness = self.resolve_decode_bitness(pid, address)?;
    let read_len = count.saturating_mul(15);
    let bytes = mm::read(&common::Process::Unix(pid), address as usize, read_len)?;

    let mut result = Vec::with_capacity(count);
    let mut decoder = Decoder::new(bitness, &bytes, DecoderOptions::NONE);
    decoder.set_ip(address);

    let mut formatter: FormatterKind = match syntax {
      DisasmSyntax::GHD => {
        let mut f = IntelFormatter::new();
        f.options_mut().set_hex_prefix("0x");
        f.options_mut().set_hex_suffix("");
        FormatterKind::GHD(f)
      }
      DisasmSyntax::Gas => FormatterKind::Gas(GasFormatter::new()),
      DisasmSyntax::Intel => FormatterKind::Intel(IntelFormatter::new()),
      DisasmSyntax::Nasm => FormatterKind::Nasm(NasmFormatter::new()),
    };

    for _ in 0..count {
      if !decoder.can_decode() {
        break;
      }
      let instr = decoder.decode();
      let start = instr.ip();
      let offset = (start - address) as usize;
      let len = instr.len() as usize;
      if offset + len > bytes.len() {
        break;
      }
      let instr_bytes = bytes[offset..offset + len].to_vec();
      let mut token_out = TokenOutput(Vec::new());
      formatter.format(&instr, &mut token_out);
      let tokens = token_out.0;

      let op_count = instr.op_count();
      let mut op_kinds = Vec::with_capacity(op_count as usize);
      let mut op_registers = Vec::with_capacity(op_count as usize);
      for i in 0..op_count {
        op_kinds.push(instr.op_kind(i));
        op_registers.push(instr.op_register(i));
      }

      let is_ip_rel = instr.is_ip_rel_memory_operand();
      result.push(DisassembledInstr {
        address: start,
        bytes: instr_bytes,
        tokens,
        code: instr.code(),
        flow_control: instr.flow_control(),
        condition_code: instr.condition_code(),
        op_count,
        op_kinds,
        op_registers,
        immediate: if op_count > 0 && (instr.op_kind(0) == OpKind::Immediate8 || instr.op_kind(0) == OpKind::Immediate16 || instr.op_kind(0) == OpKind::Immediate32 || instr.op_kind(0) == OpKind::Immediate64 || instr.op_kind(0) == OpKind::Immediate8to16 || instr.op_kind(0) == OpKind::Immediate8to32 || instr.op_kind(0) == OpKind::Immediate8to64 || instr.op_kind(0) == OpKind::Immediate32to64) {
          Some(instr.immediate(0))
        } else {
          None
        },
        near_branch_target: match instr.flow_control() {
          FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call => Some(instr.near_branch_target()),
          _ => None,
        },
        stack_pointer_increment: instr.stack_pointer_increment(),
        is_privileged: instr.is_privileged(),
        is_stack_instruction: instr.is_stack_instruction(),
        has_rep_prefix: instr.has_rep_prefix(),
        has_repne_prefix: instr.has_repne_prefix(),
        has_lock_prefix: instr.has_lock_prefix(),
        encoding: instr.encoding(),
        rflags_read: instr.rflags_read(),
        rflags_written: instr.rflags_written(),
        memory_segment: instr.memory_segment(),
        memory_size: instr.memory_size(),
        is_ip_relative: is_ip_rel,
        ip_rel_address: if is_ip_rel { Some(instr.ip_rel_memory_address()) } else { None },
      });
    }
    Ok(result)
  }

  pub fn disassemble_around(&self, address: u64, instr_before: usize, instr_after: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> { self.disassemble_around_with_syntax(address, instr_before, instr_after, self.default_syntax) }

  pub fn disassemble_around_with_syntax(&self, address: u64, instr_before: usize, instr_after: usize, syntax: DisasmSyntax) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("not attached")?;
    let bitness = self.resolve_decode_bitness(pid, address)?;
    let max_instr_len: u64 = 15;
    let read_start = (address as usize).saturating_sub((instr_before + 1) as usize * max_instr_len as usize);
    let read_end = address as usize + (instr_after + 1) as usize * max_instr_len as usize;
    let read_len = read_end - read_start;
    let bytes = mm::read(&common::Process::Unix(pid), read_start, read_len)?;
    if bytes.is_empty() {
      return Ok(Vec::new());
    }

    // Anchor on the real instruction stream: walk backward from `address` with
    // the longest-terminating rule so the slices are genuine assembly, not
    // spurious tail-byte decodes (see lib::disassemble_around_anchored).
    Ok(crate::disassemble_around_anchored(
      &bytes,
      read_start as u64,
      address,
      bitness,
      syntax,
      instr_before,
      instr_after,
    ))
  }

  pub fn hex_dump(&self, address: u64, length: usize, format: HexFormat, view: HexViewType) -> Result<Vec<HexLine>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("not attached")?;
    let bytes = mm::read(&common::Process::Unix(pid), address as usize, length)?;
    let endian = self.endianness();
    let mut lines = Vec::new();
    for chunk in bytes.chunks(16) {
      let line_addr = address + (lines.len() as u64 * 16);
      let cells: Vec<HexCell> = chunk.iter().enumerate().map(|(j, &b)| HexCell { address: line_addr + j as u64, byte: b }).collect();
      let text = match format {
        HexFormat::Ascii => chunk.iter().map(|&b| if b.is_ascii_graphic() || b == b' ' { b as char } else { '.' }).collect(),
        HexFormat::Utf8 => String::from_utf8_lossy(chunk).to_string(),
        HexFormat::None => String::new(),
      };
      let values = hex_values_from_bytes_e(chunk, view, endian);
      lines.push(HexLine { address: line_addr, cells, text, values });
    }
    Ok(lines)
  }

  pub fn assemble(&self, code: &str, address: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let bitness = self.bitness.unwrap_or(64);
    let mut a = CodeAssembler::new(bitness)?;
    for line in code.split(';').map(|s| s.trim()).filter(|s| !s.is_empty()) {
      assemble_line(&mut a, line)?;
    }
    Ok(a.assemble(address)?)
  }

  pub fn read_stack(&self, _count: usize) -> Result<Vec<(u64, u64)>, Box<dyn std::error::Error>> { Err("read_stack not yet implemented for internal backend".into()) }

  // ── Allocations ───────────────────────────────────────────────────────

  /// In-target private mmap: the probe runs the syscall in its own address
  /// space (= the target's), so the mapping appears exactly as an
  /// `mm::allocate` would, with every syscall inside the target.
  pub fn allocate(&mut self, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
    eprintln!("[dbg::InternalDbg] allocate(size={}) — posting IO_OP_MMAP", size);
    let r = internal_mem_op(IO_OP_MMAP, 0, size as u64)?;
    // Unconditional: the raw return is the one value that separates "mmap
    // failed" from "this was never an mmap", and it is only interesting when
    // something has already gone wrong, which is exactly when we read it.
    eprintln!("[dbg::InternalDbg] allocate: stage={} raw={:#x} code={:#x} addr={:#x}", r.stage, r.raw, r.code, r.addr);
    if let Some(msg) = r.failure("internal allocate") {
      return Err(msg.into());
    }
    if r.addr == 0 {
      return Err("internal allocate: probe reported success with a null address".into());
    }
    let addr = r.addr;
    self.allocations_list.push((addr, size));
    self.refresh_maps(std::time::Duration::from_secs(3)).ok();
    eprintln!("[dbg::InternalDbg] allocate -> {:#x} (len {})", addr, size);
    Ok(addr)
  }

  /// `allocate` with the result within reach of `target_addr` of a 5-byte jump.
  ///
  /// "Near" is not decoration: every code-injection script allocates a cave and
  /// then writes a short jump into it, and `E9 rel32` cannot encode a
  /// displacement outside ±2 GB. So this either returns something that jump can
  /// reach, or returns an error -- and never an address that merely came back
  /// from mmap, which is what a bare hint gives.
  ///
  /// The hint goes to the probe as a *request*, not a decision: there is no
  /// MAP_FIXED here (that would clobber whatever is already mapped), so the
  /// kernel may put the mapping anywhere. Two consequences shape the loop. The
  /// hint has to be masked to a page without throwing away the address's high
  /// half -- a 32-bit mask turns a 64-bit module into a low hint, mmap takes it,
  /// and the caller is handed a cave 100 TB away that no short jump can reach.
  /// And the answer has to be measured, not assumed: each hint is tried, the
  /// result checked against [`NEAR_REACH`], and a mapping that landed too far is
  /// handed straight back rather than leaked.
  pub fn allocate_near(&mut self, size: usize, target_addr: u64) -> Result<u64, Box<dyn std::error::Error>> {
    let target_page = target_addr & PAGE_MASK;
    let hints = near_hints(target_page);
    let mut refused: Option<String> = None;
    for hint in &hints {
      eprintln!("[dbg::InternalDbg] allocate_near(size={}, target={:#x}, hint={:#x})", size, target_addr, hint);
      let r = match internal_mem_op(IO_OP_MMAP, *hint, size as u64) {
        Ok(r) => r,
        // A dead channel is not this hint's fault and no later hint will do
        // better, so it stops here rather than being retried into the dark.
        Err(e) => return Err(e),
      };
      eprintln!("[dbg::InternalDbg] allocate_near: stage={} raw={:#x} code={:#x} addr={:#x}", r.stage, r.raw, r.code, r.addr);
      if let Some(msg) = r.failure("internal allocate_near") {
        eprintln!("[dbg::InternalDbg] allocate_near: hint {:#x} refused: {}", hint, msg);
        refused = Some(msg);
        continue;
      }
      if r.addr == 0 {
        refused = Some("internal allocate_near: probe reported success with a null address".into());
        continue;
      }
      let addr = r.addr;
      let distance = addr.abs_diff(target_page);
      if distance > NEAR_REACH {
        // Too far for the short jump every injection script writes. Give the
        // pages back before trying the next hint: this mapping is not on
        // `allocations_list`, so nothing else would ever unmap it.
        eprintln!("[dbg::InternalDbg] allocate_near: hint {:#x} landed {:#x} from the target ({:#x}) — out of short-jump reach, unmapping and trying the next hint", hint, distance, addr);
        let _ = internal_mem_op(IO_OP_MUNMAP, addr, size as u64);
        continue;
      }
      self.allocations_list.push((addr, size));
      self.refresh_maps(std::time::Duration::from_secs(3)).ok();
      eprintln!("[dbg::InternalDbg] allocate_near -> {:#x} (len {}, {:#x} from the target)", addr, size, distance);
      return Ok(addr);
    }
    Err(format!("internal allocate_near: no hint within {:#x} of {:#x} produced a mapping a 5-byte jump can reach ({} hint(s) tried{})", NEAR_REACH, target_page, hints.len(), match refused { Some(m) => format!("; last refusal: {m}"), None => String::new() }).into())
  }

  pub fn deallocate(&mut self, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
    // Tracked allocation: drop it from the list, keep the caller's size so
    // munmap unmaps exactly the original extent.
    if let Some(idx) = self.allocations_list.iter().position(|(a, _)| *a == address) {
      let (_, sz) = self.allocations_list.remove(idx);
      let sz = if size > 0 { size } else { sz };
      let r = internal_mem_op(IO_OP_MUNMAP, address, sz as u64)?;
      if let Some(msg) = r.failure("internal deallocate") {
        return Err(msg.into());
      }
      self.refresh_maps(std::time::Duration::from_secs(3)).ok();
      return Ok(());
    }
    // Not tracked in this clone (e.g. DISABLE after the ENABLE clone's pool
    // wasn't merged).  munmap the given extent directly.
    let sz = if size > 0 {
      size
    } else {
      return Err("internal deallocate: unknown size for untracked allocation — pass size".into());
    };
    let r = internal_mem_op(IO_OP_MUNMAP, address, sz as u64)?;
    if let Some(msg) = r.failure("internal deallocate") {
      return Err(msg.into());
    }
    self.refresh_maps(std::time::Duration::from_secs(3)).ok();
    Ok(())
  }

  pub fn free_allocation(&mut self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
    let (addr, _) = self.allocations_list.get(index).copied().ok_or("Allocation index out of range")?;
    let (_, sz) = self.allocations_list.remove(index);
    let r = internal_mem_op(IO_OP_MUNMAP, addr, sz as u64)?;
    if let Some(msg) = r.failure("internal free_allocation") {
      return Err(msg.into());
    }
    self.refresh_maps(std::time::Duration::from_secs(3)).ok();
    Ok(())
  }

  pub fn free_allocations(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    for (addr, sz) in std::mem::take(&mut self.allocations_list) {
      let r = internal_mem_op(IO_OP_MUNMAP, addr, sz as u64)?;
      if let Some(msg) = r.failure(&format!("internal free_allocations (munmap of {:#x})", addr)) {
        return Err(msg.into());
      }
    }
    self.refresh_maps(std::time::Duration::from_secs(3)).ok();
    Ok(())
  }

  // ── Hooks ─────────────────────────────────────────────────────────────

  pub fn place_hook(&mut self, _info: HookInfo) -> Result<(), Box<dyn std::error::Error>> { Err("not yet implemented".into()) }
  pub fn remove_hook(&mut self, _lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> { Err("not yet implemented".into()) }
  pub fn enable_hook(&mut self, _lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> { Err("not yet implemented".into()) }
  pub fn disable_hook(&mut self, _lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> { Err("not yet implemented".into()) }
  pub fn get_hook(&self, _lookup: &HookLookup) -> Option<HookInfo> { None }

  // ── Navigation ────────────────────────────────────────────────────────

  pub fn push_nav(&mut self, pane: NavPane, addr: u64, label: String) { self.nav.get_mut(pane).push(addr, label); }
  pub fn nav_back(&mut self, pane: NavPane) -> Option<u64> { self.nav.get_mut(pane).back() }
  pub fn nav_forward(&mut self, pane: NavPane) -> Option<u64> { self.nav.get_mut(pane).forward() }

  // ── Typed writes ──────────────────────────────────────────────────────

  pub fn write_u8(&mut self, address: usize, value: u8) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &[value]) }
  pub fn write_u16(&mut self, address: usize, value: u16) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_u32(&mut self, address: usize, value: u32) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_u64(&mut self, address: usize, value: u64) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_f32(&mut self, address: usize, value: f32) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_f64(&mut self, address: usize, value: f64) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_ptr(&mut self, address: usize, value: usize) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }

  // ── Execution ─────────────────────────────────────────────────────────

  fn release_trap_spinner(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let install = self.pending_swbp_install.take();
    let restore = self.pending_swbp_restore.take();
    if let Some(ref mut shared) = self.shared {
      if spinner_awaiting_ack(shared.trap_phase, shared.spin_exit) {
        if let Some((addr, original)) = install {
          shared.trace_sw_bp_addr_lo = addr as u32;
          shared.trace_sw_bp_addr_hi = (addr >> 32) as u32;
          shared.trace_sw_bp_original = original as u32;
          shared.trace_sw_bp_install = 1;
          shared.trace_sw_bp_restore = 0;
          shared.trace_sw_bp_active = 0;
        } else if let Some((addr, original)) = restore {
          shared.trace_sw_bp_addr_lo = addr as u32;
          shared.trace_sw_bp_addr_hi = (addr >> 32) as u32;
          shared.trace_sw_bp_original = original as u32;
          shared.trace_sw_bp_install = 0;
          shared.trace_sw_bp_restore = 1;
        }
        shared.control = CTRL_CONTINUE;
        shared.ack.store(true, Ordering::Release);
      }
    }
    self.sync_to_target()
  }

  fn restore_trace_swbp(&mut self, addr: u64, original: u8) -> Result<(), Box<dyn std::error::Error>> {
    let spinner = self.shared.as_ref().is_some_and(|s| spinner_awaiting_ack(s.trap_phase, s.spin_exit));
    if spinner {
      self.pending_swbp_restore = Some((addr, original));
      self.release_trap_spinner()?;
      return Ok(());
    }
    self.write_bytes(addr as usize, &[original])?;
    if let Some(ref mut shared) = self.shared {
      shared.trace_sw_bp_install = 0;
      shared.trace_sw_bp_restore = 0;
      shared.trace_sw_bp_active = 0;
    }
    self.sync_to_target()
  }

  pub fn resume(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("not attached")?;
    if !is_process_alive(pid) {
      self.status = ProcessStatus::Dead;
      self.pid = None;
      self.cleanup();
      return Err("process is dead".into());
    }
    // Idempotency guard: resume() is the single choke point every caller goes
    // through, and several callers do not check whether the process is already
    // running.  A second resume on a running process would re-poke threads
    // redundantly; treat it as a safe no-op.
    if self.status == ProcessStatus::Running {
      // ...unless the group is kernel-stopped: then the cached status is a
      // leftover and returning Ok would report a Running that answers nothing.
      #[cfg(target_os = "linux")]
      let group_stopped = matches!(proc_state_char(pid), 'T' | 't');
      #[cfg(not(target_os = "linux"))]
      let group_stopped = false;
      if !group_stopped {
        eprintln!("[dbg] resume: already Running, no-op (prev_status={:?}, pid={})", self.status, pid);
        return Ok(());
      }
      eprintln!("[dbg] resume: status says Running but the group is signal-stopped — verifying");
    }
    eprintln!("[dbg] resume: proc. resume START (pid={}, status_before={:?})", pid, self.status);
    if let Some(ref mut shared) = self.shared {
      shared.control = CTRL_CONTINUE; // CTRL_CONTINUE
      shared.ack.store(false, Ordering::Release);
      // Release any cooperatively parked thread (see pause): clear the park
      // flag so every park loop sees the word mismatch and exits on its next
      // 50 ms re-check.  Do NOT zero parked_count here — the probe balances
      // its own fetch_add/fetch_sub; the host zeroing it races those atomic
      // RMW ops (different process, same memfd MAP_SHARED) and underflows
      // the counter to u32::MAX, which the drain loop can never resolve.
      shared.park_control = 0;
    }
    // Push park_control=0 to the target with a targeted 4-byte write: vastly
    // faster than the full-struct mirror sync and leaves the probe's live SHM
    // fields (heartbeat, io channel, context, …) untouched.  Must land before
    // the park loops' next re-check so they see the mismatch immediately.
    let shm_addr = self.target_shm_addr.ok_or("target SHM not initialized")?;
    let park_off = std::mem::offset_of!(SharedMem, park_control);
    if let Err(e) = self.write_bytes_to_target((shm_addr as usize) + park_off, &0u32.to_ne_bytes()) {
      let msg = e.to_string();
      if msg.contains("ESRCH") || msg.contains("No such process") {
        self.status = ProcessStatus::Dead;
        self.pid = None;
        self.cleanup();
        return Err("process is dead".into());
      }
      return Err(e);
    }
    // Diagnostics: verify the flip actually landed (the parked threads either
    // see it and exit, or are NOT running the park loop / read a different
    // word — the readback splits those two cases).
    {
      let mut rb = [0u8; 4];
      match self.read_bytes_from_target((shm_addr as usize) + park_off, &mut rb) {
        Ok(()) => {
          eprintln!(
            "[dbg] resume: park_control readback = {} (target_shm_addr={:#x} park_off={:#x})",
            u32::from_ne_bytes(rb),
            shm_addr,
            park_off
          );
        }
        Err(e) => eprintln!("[dbg] resume: park_control readback FAILED: {}", e),
      }
      let alt_off = std::mem::offset_of!(SharedMem, alt_slot);
      let mut rb2 = [0u8; 4];
      match self.read_bytes_from_target((shm_addr as usize) + alt_off, &mut rb2) {
        Ok(()) => eprintln!("[dbg] resume: alt_slot readback = {}", u32::from_ne_bytes(rb2)),
        Err(e) => eprintln!("[dbg] resume: alt_slot readback FAILED: {}", e),
      }
    }
    // Release any ptrace-pinned stragglers (see pause): those threads were
    // stopped at the kernel level via PTRACE_SEIZE+INTERRUPT and never entered
    // the park loop (`parked_count` untouched), so they resume only when we
    // DETACH — do it now, in parallel with the cooperative drain below.  They
    // continue inside their futex exactly as a cooperative park level does.
    if !self.park_hold.is_empty() {
      eprintln!("[dbg] resume: detaching {} ptrace-held straggler(s)", self.park_hold.len());
      for &t in &self.park_hold {
        ptrace_release_tid(t);
      }
      self.park_hold.clear();
    }
    // Release every cooperatively parked thread.  Each park level now
    // self-checks `park_control` every 50 ms and self-bails at its 60 s probe
    // deadline, and there is no wake poke on the 1→0 transition (a delivered
    // SIGIO is SA_RESTARTed back into the sleep and would corrupt a fallback
    // parker's stack-held timespec), so the drain is at most one 50 ms poll
    // behind; the count will NOT climb on its own.  Poll `parked_count` until
    // 0.  The 60 s probe deadline is the
    // ultimate backstop, so on a genuine drain failure we NEVER plough ahead
    // and let the target run half-frozen (that is what produced the NULL-call
    // crash) — we surface an error instead; the probe will self-unpark the
    // threads and the next resume becomes a clean no-op.
    #[cfg(target_os = "linux")]
    {
      let parked_off = std::mem::offset_of!(SharedMem, parked_count);
      let deadline = std::time::Instant::now() + std::time::Duration::from_millis(12000);
      let mut last_dump = std::time::Instant::now();
      let mut last_alive = std::time::Instant::now();
      loop {
        let mut word = [0u8; 4];
        match self.read_bytes_from_target((shm_addr as usize) + parked_off, &mut word) {
          Ok(()) => {
            let parked = u32::from_ne_bytes(word);
            if parked == 0 {
              eprintln!("[dbg] resume: parked_count drained (0 parks left)");
              break;
            }
            eprintln!("[dbg] resume: {}/threads still parked, awaiting self-drain...", parked);
            // Liveness probe: the SHM memfd outlives the target, so a dead
            // process still "answers" the parked_count poll and this loop
            // would otherwise spin the full 12 s on a stale count (observed:
            // 205431's empty eip dumps #3-#5 prove the target died ~6 s in).
            // Probe /proc every 250 ms and abort immediately on death.
            if std::time::Instant::now() >= last_alive + std::time::Duration::from_millis(250) {
              last_alive = std::time::Instant::now();
              if !proc_live(pid) {
                eprintln!("[dbg] resume: TARGET DIED during drain (stale parked_count={}) — aborting drain immediately", parked);
                return Err("target died during resume drain (not a drain stall)".into());
              }
            }
          }
          Err(e) => {
            eprintln!("[dbg] resume: park poll read failed: {}", e);
            break;
          }
        }
        // Every 2 s of stuck: where holds the remaining parked threads?  The
        // /proc syscall dump gives each thread's current eip/syscall.  Also
        // re-read park_control to catch a word that reverts to 1 after our
        // write.
        if std::time::Instant::now() >= last_dump + std::time::Duration::from_secs(2) {
          last_dump = std::time::Instant::now();
          let mut pcrb = [0u8; 4];
          let pcnow = match self.read_bytes_from_target((shm_addr as usize) + park_off, &mut pcrb) {
            Ok(()) => format!("{}", u32::from_ne_bytes(pcrb)),
            Err(_) => "read-fail".to_string(),
          };
          let sc = dump_thread_syscalls(pid);
          eprintln!("[dbg] resume: thread eip dump (park_control={}):{}", pcnow, sc);
        }
        if std::time::Instant::now() >= deadline {
          eprintln!("[dbg] resume: ERROR parked_count did not drain in 12 s — NOT continuing running (probe threads self-unpark at their 60 s deadline)");
          return Err("parked threads did not drain; probe will self-unpark at its 60 s deadline".into());
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
      }
    }
    // Release threads stopped by a cooperative park — the drain above already
    // returned `parked_count == 0`, so nothing further is needed here.
    // Claiming Running is a promise the probe must keep: prove the target
    // actually services bulk I/O again with one tiny round trip.  A SIGSTOP
    // group-stop cannot be released by `park_control=0`, and the drain above
    // only proves the host could read a counter through its own mapping — both
    // "succeed" on a frozen target.  On failure leave the status untouched so
    // the UI keeps reporting Paused instead of a target that answers nothing.
    #[cfg(target_os = "linux")]
    {
      let spinner = self.shared.as_ref().is_some_and(|s| spinner_awaiting_ack(s.trap_phase, s.spin_exit));
      io_stall_clear();
      if !spinner {
        if let Err(e) = internal_read(pid, shm_addr as usize, std::mem::size_of::<u32>()) {
          eprintln!("[dbg] resume: probe is NOT servicing bulk I/O ({}); target is signal-stopped — staying Paused", e);
          return Err(format!("target is stopped and not servicing the probe ({})", e).into());
        }
      }
    }
    // Claim Running BEFORE the re-arm: configure_hw_watchpoints defers any
    // round while the status is Paused, and the park drain above is the exact
    // point where grants become possible again.
    self.status = ProcessStatus::Running;
    // Apply a DR image staged during the freeze now that threads are grantable.
    // The staged image can be a CLEAR — a removed watchpoint must not stay armed
    // after resume.  Unchanged breakpoints need no round: the target's DRs still
    // hold the image the last round programmed.
    #[cfg(target_os = "linux")]
    if let Err(e) = self.apply_pending_hw_arm() {
      eprintln!("[dbg] resume: re-arm hw watchpoints failed: {}", e);
    }
    self.release_trap_spinner()?;
    eprintln!("[dbg] resume: proc. resume DONE (pid={}, status_now=Running)", pid);
    Ok(())
  }

  pub fn pause(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("not attached")?;
    // Check if process is still alive
    if !is_process_alive(pid) {
      self.status = ProcessStatus::Dead;
      self.pid = None;
      self.cleanup();
      return Err("process is dead".into());
    }
    // Idempotency guard: pause() is the single choke point every caller goes
    // through, and several callers do not check whether the process is already
    // paused.  A second pause on an already-paused process would re-flip the
    // park word and re-arm watchpoints redundantly; treat it as a safe no-op.
    if self.status == ProcessStatus::Paused {
      return Ok(());
    }
    if self.service_thread.is_none() {
      eprintln!("[dbg] pause: no bulk-I/O service thread discovered — refusing to freeze the probe (would deadlock the SHM read path)");
      return Err("internal probe service thread unknown — cannot pause safely".into());
    }
    eprintln!(
      "[dbg] pause: proc. pause START (pid={}, status_before={:?}, service_thread={:?})",
      pid, self.status, self.service_thread
    );
    // Defensive: if a previous pause left ptrace-pinned stragglers behind (a
    // resume/detach that never ran — e.g. a scan worker that died), release
    // them before starting a fresh freeze; a stuck tracer is exactly the
    // "target frozen behind a dead tracer" case we designed against.
    if !self.park_hold.is_empty() {
      eprintln!("[dbg] pause: releasing {} stale ptrace-held straggler(s)", self.park_hold.len());
      for &t in &self.park_hold {
        ptrace_release_tid(t);
      }
      self.park_hold.clear();
    }
    // Re-arm hardware watchpoints FIRST so a paused target has DRs live across
    // the freeze (the probe's tracer child applies them; the cooperative park
    // below then freezes every app thread, leaving the bulk-I/O service thread
    // running so reads/writes keep completing).  Only when something is armed —
    // an empty arm is a full tracer-child CLEAR round, and a timed-out round
    // leaves the tracer child attached long enough for its exit to kill the
    // target process (PTRACE_O_EXITKILL).  An empty target keeps DRs zeroed, so
    // the round adds nothing.
    #[cfg(target_os = "linux")]
    {
      let has_hw = self.breakpoints.iter().any(|b| b.bp_type == BpType::Hardware && b.enabled);
      if has_hw {
        if let Err(e) = self.arm_hw_watchpoints(true) {
          eprintln!("[dbg] pause: arm hw watchpoints failed: {}", e);
        }
      }
    }

    // Freeze every app thread, leaving the raw-clone bulk-I/O service thread
    // running so reads/writes keep completing against the paused target.
    //
    // Cooperative park, identical on both bitnesses: set `park_control`, and
    // the target's OWN service thread (see probe `service_park_pokes`)
    // enumerates /proc/self/task in-target, publishes the non-service count as
    // `parked_expected`, and delivers a tid-directed SIGIO to each non-service
    // thread so its handler parks it on its alt-stack window.  The host only
    // flips the word and waits on the two SHM counters — no /proc reads, no
    // host kill/tgkill, no SIGSTOP.
    #[cfg(target_os = "linux")]
    {
      let shm_addr = self.target_shm_addr.ok_or("target SHM not initialized")?;
      let park_off = std::mem::offset_of!(SharedMem, park_control);
      if let Some(ref mut shared) = self.shared {
        shared.park_control = 1;
        // Do NOT write parked_count=0 into the target: the probe's
        // service_park_pokes publishes parked_expected, and the host waits
        // for parked_count to reach that number.  The probe's own
        // fetch_add/fetch_sub balance the counter; the host writing 0 into
        // the shared memfd races those atomic ops and underflows the count.
      }
      // Write only park_control=1 (4 bytes).  park_control sits at its struct
      // offset; the next field is parked_count (AtomicU32), so a 4-byte write
      //精准命中 park_control without clobbering parked_count.
      self.write_bytes_to_target((shm_addr as usize) + park_off, &1u32.to_ne_bytes())?;
      // Synchronise the live target SHM so `parked_expected`/`parked_count`
      // read back the service thread's published state, then wait for the
      // in-target enumeration to publish the expected count.
      let expected_deadline = std::time::Instant::now() + std::time::Duration::from_millis(1500);
      let mut expected = 0u32;
      loop {
        let mut word = [0u8; 4];
        match self.read_bytes_from_target((shm_addr as usize) + std::mem::offset_of!(SharedMem, parked_expected), &mut word) {
          Ok(()) => expected = u32::from_ne_bytes(word),
          Err(e) => {
            eprintln!("[dbg] pause: parked_expected poll read failed: {}", e);
            expected = 0;
          }
        }
        if expected != 0 && expected != 0xfeed_f001 {
          break;
        }
        if std::time::Instant::now() >= expected_deadline {
          eprintln!("[dbg] pause: parked_expected never published ({expected}) — continuing paused");
          break;
        }
        std::thread::sleep(std::time::Duration::from_micros(50));
      }
      eprintln!("[dbg] pause: parking {expected} thread(s) (service_thread={:?})", self.service_thread);
      // Wine targets with ~100 threads need more than 4 s to park: every
      // thread is poked one at a time by the raw-clone service thread, and
      // stragglers blocked in ntdll only park on a re-poke (every ~250 ms).
      let deadline = std::time::Instant::now() + std::time::Duration::from_millis(8000);
      // Saturation fast-path: the poll above ONLY breaks early when EVERY
      // expected thread has cooperatively parked, so threads whose SIGIO can
      // never deliver — masked in a kernel futex (the ntdll/Wine sleep case,
      // SigBlk=SIGIO + SigPnd=SIGIO) — force the full 8 s deadline even though
      // the process is already frozen within milliseconds.  Those stragglers
      // are POKED, not parked: the service thread re-pokes every ~250 ms, so a
      // handler that can still park shows up as a fresh `parked_count` at least
      // once per re-poke.  Once the count stops advancing for 1.5 s while some
      // threads ARE parked, the remainder are un-pokable and the strong freeze
      // below (ptrace holds) is the only path — take it NOW instead of burning
      // the deadline, so a scan starts seconds earlier on an equally-frozen
      // target.  The service thread re-pokes every ~250 ms, so 600 ms of zero
      // progress (≥2 poke rounds) proves the remainder are un-pokable.  The
      // straggler snapshot must be populated before breaking: with no
      // snapshot, the strong-freeze fallback would see an empty list and
      // revert the whole park (unfreezing the target just before the scan).
      let no_progress_win = std::time::Duration::from_millis(600);
      let mut last_progress = std::time::Instant::now();
      let mut last_parked = 0u32;
      let mut parked = 0u32;
      loop {
        let mut word = [0u8; 4];
        match self.read_bytes_from_target((shm_addr as usize) + std::mem::offset_of!(SharedMem, parked_count), &mut word) {
          Ok(()) => parked = u32::from_ne_bytes(word),
          Err(e) => {
            eprintln!("[dbg] pause: park poll read failed: {}", e);
            parked = 0;
          }
        }
        if expected != 0 && parked >= expected {
          break;
        }
        if parked != last_parked {
          last_parked = parked;
          last_progress = std::time::Instant::now();
        } else if parked > 0 && std::time::Instant::now() - last_progress >= no_progress_win {
          // Count stalled with threads parked: the rest are SIGIO-un-pokable.
          // Only cut the wait short if the service thread has published the
          // straggler list the strong-freeze fallback needs.
          let mut hdr = [0u8; 4];
          let n_off = std::mem::offset_of!(SharedMem, park_stragglers_n);
          let n = match self.read_bytes_from_target((shm_addr as usize) + n_off, &mut hdr) {
            Ok(()) => u32::from_ne_bytes(hdr).min(64),
            Err(_) => 0,
          };
          if n > 0 {
            eprintln!("[dbg] pause: parked_count stalled at {parked}/{expected} ({n} unparked straggler(s) un-pokable) — skipping to strong freeze");
            break;
          }
        }
        if std::time::Instant::now() >= deadline {
          break;
        }
        std::thread::sleep(std::time::Duration::from_micros(50));
      }
      eprintln!("[dbg] pause: parked {parked}/{expected} (service left running: {})", self.service_thread.is_some());
      // A pause that does not freeze EVERY app thread must not report success:
      // the unparked stragglers keep receiving ~250 ms SIGIO re-pokes, and a
      // caller that then hammers the same service thread with bulk I/O (a
      // parked scan) drives those pokes into the frame-corruption path
      // (delivered SIGIO frame's `pretcode` word clobbered → handler `ret`
      // lands on the trampoline's `ud2` → SIGILL in the target).  Revert the
      // park, drain the parked threads, and fail loudly so the caller proceeds
      // unparked instead of crashing the target — UNLESS enough of the target
      // is genuinely frozen (below): ptrace-pinned stragglers + blocked-in-
      // kernel stragglers ARE frozen, so with those the re-pokes get latched
      // off (park_no_repoke) and the pause is accepted as fully frozen.
      if expected == 0 || parked < expected {
        eprintln!("[dbg] pause: parked {parked}/{expected} after deadline");
        // Name the stragglers.  The service thread's last (re-)poke round left
        // the tids that still had PARKED_TAB clear in the SHM snapshot; read
        // them from the live target and report where each is blocked so a
        // partial park can be diagnosed from the log alone.
        let mut stragglers: Vec<u32> = Vec::new();
        {
          let n_off = std::mem::offset_of!(SharedMem, park_stragglers_n);
          let arr_off = std::mem::offset_of!(SharedMem, park_stragglers);
          let mut hdr = [0u8; 4];
          let mut n = 0u32;
          if self.read_bytes_from_target((shm_addr as usize) + n_off, &mut hdr).is_ok() {
            n = u32::from_ne_bytes(hdr).min(64);
          }
          if n > 0 {
            let mut buf = vec![0u8; n as usize * 4];
            match self.read_bytes_from_target((shm_addr as usize) + arr_off, &mut buf) {
              Ok(()) => {
                let mut line = String::new();
                for c in buf.chunks_exact(4) {
                  let tid = u32::from_ne_bytes([c[0], c[1], c[2], c[3]]);
                  stragglers.push(tid);
                  line.push_str(&tid_park_state(pid, tid as i32));
                }
                eprintln!("[dbg] pause: straggler tids (n={}):{}", n, line);
              }
              Err(e) => eprintln!("[dbg] pause: straggler snapshot read failed: {}", e),
            }
          } else {
            eprintln!("[dbg] pause: straggler snapshot empty (service thread had not re-poked yet)");
          }
        }
        // A partial park is only acceptable if we can make the target fully
        // frozen.  Try the STRONG freeze first: pin each unparked straggler
        // with host-side ptrace (PTRACE_SEIZE + PTRACE_INTERRUPT) so it
        // provably cannot execute for the whole scan — a "true park" even for
        // threads whose SIGIO poke can never deliver (SIGIO blocked).  Any
        // straggler that cannot be pinned (EPERM/ESRCH/hold timeout) is then
        // accepted only if it is effectively frozen anyway (asleep in-kernel,
        // state S/D, poke queued behind a blocked mask).  In both cases the
        // ~250 ms re-poke storm is BOTH worthless and dangerous (it drives
        // nested-SIGIO frame corruption → trampoline ud2 → SIGILL), so latch
        // park_no_repoke and let the caller scan a fully-frozen target.
        let mut held: Vec<i32> = Vec::new();
        for &t in &stragglers {
          // An effectively-frozen straggler (S/D in-kernel with the poke
          // queued behind a blocked mask) already cannot execute mid-scan,
          // and may be asleep inside the probe's own handler (e.g. the
          // mid-freeze deferral sleep).  Ptrace-pinning such a thread inside
          // its own signal handler corrupts the resume (trampoline-ud2 +
          // re-fault storm, then SIGSEGV death); skip the pin and let the
          // frozen_ok accept path below count it as blocked-in-kernel.
          if tid_is_effectively_frozen(pid, t as i32) {
            continue;
          }
          if ptrace_hold_tid(pid, t as i32) {
            held.push(t as i32);
          }
        }
        let mut frozen_ok = expected != 0 && !stragglers.is_empty();
        if frozen_ok {
          for &t in &stragglers {
            if !held.contains(&(t as i32)) && !tid_is_effectively_frozen(pid, t as i32) {
              frozen_ok = false;
              break;
            }
          }
        }
        if frozen_ok {
          self.park_hold = held;
          eprintln!("[dbg] pause: accepted {parked}/{expected} fully frozen ({} sigio-parked, {} ptrace-held, {} blocked-in-kernel straggler(s)); disabling re-pokes; scanning parked", parked, self.park_hold.len(), stragglers.len().saturating_sub(self.park_hold.len()));
          if let Some(ref mut shared) = self.shared {
            shared.park_no_repoke = 1;
          }
          let nroff = std::mem::offset_of!(SharedMem, park_no_repoke);
          let _ = self.write_bytes_to_target((shm_addr as usize) + nroff, &1u32.to_ne_bytes());
        } else {
          // Release anything we pinned before falling back to running.
          for &t in &held {
            ptrace_release_tid(t);
          }
          eprintln!("[dbg] pause: parked {parked}/{expected} after deadline — reverting to running (never scan a partially-parked process)");
          // Clear the park word.  Same precise 4-byte write as the set path so
          // the target's atomic ops on the adjacent `parked_count` are never
          // clobbered; also fix the host-side view.
          if let Some(ref mut shared) = self.shared {
            shared.park_control = 0;
          }
          let _ = self.write_bytes_to_target((shm_addr as usize) + park_off, &0u32.to_ne_bytes());
          // Each parked loop self-checks `park_control` at ≤50 ms granularity, so
          // give them a short bounded window to drain before the caller
          // continues.  Reads are direct-SHM (parked_count lives in the memfd),
          // so this never starves the service thread.
          let drain = std::time::Instant::now() + std::time::Duration::from_millis(500);
          while std::time::Instant::now() < drain {
            let mut word = [0u8; 4];
            let cur = match self.read_bytes_from_target((shm_addr as usize) + std::mem::offset_of!(SharedMem, parked_count), &mut word) {
              Ok(()) => u32::from_ne_bytes(word),
              Err(_) => 0,
            };
            if cur == 0 {
              break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
          }
          return Err(format!("could not pause all threads ({parked}/{expected} parked); target left running instead").into());
        }
      }
    }
    self.status = ProcessStatus::Paused;
    eprintln!("[dbg] pause: proc. pause DONE (pid={}, status_now=Paused)", pid);
    Ok(())
  }

  // ── Probe-published memory maps (P3) ────────────────────────────────
  //
  // Region queries come from the SHM maps area that the target's service
  // thread populated in-target (attach-time snapshot + on-demand refresh).
  // The host never reads `/proc/<pid>/maps` after attach.

  /// Wait until the service thread has published at least one maps snapshot.
  fn wait_for_maps_snapshot(&self, deadline: std::time::Duration) -> Result<(), Box<dyn std::error::Error>> {
    let end = std::time::Instant::now() + deadline;
    loop {
      if let Some(ref shared) = self.shared {
        if shared.maps_gen != 0 && shared.maps_status != 1 {
          return Ok(());
        }
      }
      if std::time::Instant::now() >= end {
        return Err("maps snapshot never published by the service thread".into());
      }
      std::thread::sleep(std::time::Duration::from_millis(5));
    }
  }

  /// Block until the probe is not mid-publish (`maps_status` cleared), so a
  /// read never observes a partially-rewritten table.
  fn wait_maps_idle(&self) {
    let end = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while std::time::Instant::now() < end {
      let busy = self.shared.as_ref().map(|s| s.maps_status == 1).unwrap_or(false);
      if !busy {
        return;
      }
      std::thread::sleep(std::time::Duration::from_millis(1));
    }
  }

  /// Ask the service thread to re-enumerate the target's mappings in-target
  /// and wait for the new snapshot (`maps_gen` advance).  Returns the new gen.
  pub fn refresh_maps(&mut self, timeout: std::time::Duration) -> Result<u32, Box<dyn std::error::Error>> {
    self.pid.ok_or("not attached")?;
    let before = self.shared.as_ref().map(|s| s.maps_gen).unwrap_or(0);
    if let Some(ref mut shared) = self.shared {
      shared.maps_req = 1;
    }
    let end = std::time::Instant::now() + timeout;
    loop {
      let cur_gen = self.shared.as_ref().map(|s| s.maps_gen).unwrap_or(0);
      if cur_gen.wrapping_sub(before) >= 1 {
        return Ok(cur_gen);
      }
      if std::time::Instant::now() >= end {
        return Err(format!("maps refresh timed out (gen stayed {before})").into());
      }
      std::thread::sleep(std::time::Duration::from_millis(5));
    }
  }

  /// Build `mm::MemoryMap`s from the SHM maps area.  `group == Used` returns
  /// just the live entries; `All`/`Free` additionally synthesise the gaps to
  /// the user-space ceiling — mirroring `mm::maps` so callers swap seamlessly.
  pub fn maps_internal(&self, group: mm::MapsGroup) -> std::io::Result<std::collections::VecDeque<mm::MemoryMap>> {
    let Some(ref shared) = self.shared else {
      return Err(std::io::Error::new(std::io::ErrorKind::NotConnected, "internal SHM not mapped"));
    };
    self.wait_maps_idle();
    decode_shm_maps(shared.as_region_ref(), group)
  }

  pub fn step_in(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("not attached")?;
    if !is_process_alive(pid) {
      self.status = ProcessStatus::Dead;
      self.pid = None;
      self.cleanup();
      return Err("process is dead".into());
    }
    // A trapped target spins in its signal handler, so a staged DR clear can
    // be applied here just as resume() applies it.  Without this, a single
    // step after a step-over re-traps on the removed return breakpoint forever.
    #[cfg(target_os = "linux")]
    self.apply_pending_hw_arm()?;
    if let Some(ref mut shared) = self.shared {
      shared.control = CTRL_STEP; // CTRL_STEP
      shared.ack.store(true, Ordering::Release);
    }
    if let Err(e) = self.sync_to_target() {
      let msg = e.to_string();
      if msg.contains("ESRCH") || msg.contains("No such process") {
        self.status = ProcessStatus::Dead;
        self.pid = None;
        self.cleanup();
        return Err("process is dead".into());
      }
      return Err(e);
    }
    // Signal handler reads ack → sets Trap Flag → returns → target single-steps →
    // SIGTRAP → handler fires again → captures context → spins
    // Now poll for the new event
    let event = self.wait_for_event()?;
    self.status = ProcessStatus::Paused;
    Ok(event)
  }

  pub fn step_over(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> { self.step_in() }
  pub fn step_over_bp_if_needed(&mut self) -> Result<(), Box<dyn std::error::Error>> { Ok(()) }

  /// Ack the current event with CTRL_CHAIN — tell the signal handler to call
  /// the old (pre-debugger) handler for this signal.  Used for Wine exceptions
  /// (SIGSEGV, SIGTRAP from debug output, etc.) that should be handled by Wine.
  pub fn pass_to_old_handler(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(ref mut shared) = self.shared {
      shared.ack.store(true, Ordering::Release);
      shared.control = CTRL_CHAIN; // CTRL_CHAIN
    }
    self.sync_to_target()?;
    // No SIGCONT needed: the target is never kernel-stopped; pausing is fully
    // cooperative (park_control), and a chain just releases the spinning
    // handler.
    self.status = ProcessStatus::Running;
    Ok(())
  }

  // ── Events ────────────────────────────────────────────────────────────

  /// Turn a probe hardware-trap event into a debug event.
  ///
  /// A data watchpoint traps BEFORE the faulting instruction stores, and the
  /// kernel leaves it for the debugger to suppress exactly one re-trap with
  /// the RFLAGS.RF resume flag (the probe sets bit 16 on CTRL_CONTINUE).  So:
  ///
  ///  * watchpoints  → record a hit, then auto-continue so the write lands
  ///    and the target never halts.  Registers are snapshotted once, on the
  ///    first hit (the probe captures the full context every trap regardless;
  ///    storing a full copy per hit would just pile up).
  ///  * plain hardware watchpoints → stop for inspection; the user's later
  ///    resume (also CTRL_CONTINUE) carries RF so the access completes too.
  ///
  /// Match is by address range ([address, address+size)) against the armed
  /// hardware watchpoints — si_addr for a data trap is the accessed address —
  /// falling back to the sole armed watchpoint if any, else we just continue
  /// so an unmatched trap can never freeze the target.
  fn handle_hw_trap(&mut self, addr: u64) -> Result<Option<DebugEvent>, Box<dyn std::error::Error>> {
    let idx = self.breakpoints.iter().position(|b| {
      if b.bp_type != BpType::Hardware || !b.enabled {
        return false;
      }
      let a = b.address as u64;
      (addr >= a && addr < a + b.size.max(1) as u64) || addr == a
    });
    let idx = match idx {
      Some(i) => Some(i),
      None => {
        let sole: Vec<_> = self.breakpoints.iter().enumerate().filter(|(_, b)| b.bp_type == BpType::Hardware && b.enabled).collect();
        if sole.len() == 1 { Some(sole[0].0) } else { None }
      }
    };
    let Some(i) = idx else {
      eprintln!("[dbg] hw trap at {:#x} matched no armed hardware watchpoint — continuing", addr);
      match self.read_hw_slots_via_tracer() {
        Ok(decoded) => {
          let adopted = self.adopt_live_hw_slots(&decoded);
          if adopted > 0 {
            eprintln!("[dbg] adopted {adopted} hardware slot(s) from the unmatched trap");
          }
        }
        Err(e) => eprintln!("[dbg] live hardware-slot read failed: {e}"),
      }
      if let Some(ref mut shared) = self.shared {
        shared.ack.store(true, Ordering::Release);
        shared.control = CTRL_CONTINUE; // CTRL_CONTINUE
      }
      let _ = self.sync_to_target();
      return Ok(None);
    };

    let bp_id = self.breakpoints[i].id;
    let watchpoint = self.breakpoints[i].watchpoint;
    eprintln!(
      "[dbg] hw trap addr={:#x} matched bp_id={} watchpoint={} addr={:#x} size={}",
      addr, bp_id, watchpoint, self.breakpoints[i].address, self.breakpoints[i].size
    );

    if watchpoint {
      // Capture every hit, not just the first: repeated traps at the same RIP
      // are what the watchpoint window renders (it selects the latest hit at
      // the selected RIP), so a first-hit-only snapshot would leave the panel
      // showing zeroed registers.  `registers()` only reads the local SHM
      // mirror, so this is a cheap copy on each trap.
      let captured = self.registers().ok();
      let rip = captured.as_ref().map(|r| r.rip).unwrap_or_else(|| {
        let ctx = self.shared.as_ref().map_or([0u8; 8], |s| s.context[128..136].try_into().unwrap_or([0u8; 8]));
        u64::from_ne_bytes(ctx)
      });
      let hit = WatchpointHit {
        rip,
        registers: captured.unwrap_or_default(),
        fpu: self.fpu_state().ok(),
        code_bytes: self.trap_code_bytes(),
        code_before: self.trap_code_before_bytes(),
        timestamp: std::time::Instant::now(),
      };
      let bp = &mut self.breakpoints[i];
      crate::hw_watchpoints::tally(bp, rip);
      crate::hw_watchpoints::push_hit(bp, hit);
    } else {
      self.breakpoints[i].hit_count += 1;
    }

    if watchpoint {
      // Auto-resume: unblock the spinning handler; the probe's continue path
      // sets RFLAGS.RF so the write lands instead of faulting again.
      if let Some(ref mut shared) = self.shared {
        shared.ack.store(true, Ordering::Release);
        shared.control = CTRL_CONTINUE; // CTRL_CONTINUE
      }
      let _ = self.sync_to_target();
      Ok(Some(DebugEvent::WatchpointHit { bp_id, address: 0 }))
    } else {
      // Stay paused so the user can inspect; resume() sets RF via the probe.
      self.status = ProcessStatus::Paused;
      Ok(Some(DebugEvent::HwBreakpointHit { bp_id, address: 0 }))
    }
  }

  fn handle_trace_sw_bp_trap(&mut self, addr: u64) -> Result<Option<DebugEvent>, Box<dyn std::error::Error>> {
    let idx = self.breakpoints.iter().position(|b| {
      b.bp_type == BpType::Software && b.enabled && (b.address as u64 == addr || b.address as u64 == addr.wrapping_sub(1))
    });
    let Some(i) = idx else {
      if let Some(ref mut shared) = self.shared {
        shared.ack.store(true, Ordering::Release);
        shared.control = CTRL_CONTINUE;
      }
      let _ = self.sync_to_target();
      return Ok(None);
    };
    let bp_id = self.breakpoints[i].id;
    let address = self.breakpoints[i].address;
    let rip = self.registers().ok().map(|r| r.rip).unwrap_or(addr);
    self.breakpoints[i].hit_count += 1;
    self.status = ProcessStatus::Paused;
    eprintln!("[dbg] sw trap addr={:#x} matched bp_id={} rip={:#x}", addr, bp_id, rip);
    Ok(Some(DebugEvent::BreakpointHit { bp_id, address }))
  }

  pub fn try_wait_for_event(&mut self) -> Result<Option<DebugEvent>, Box<dyn std::error::Error>> {
    // Sync target SHM state into local mirror
    match self.sync_from_target() {
      Ok(()) => {}
      Err(e) => {
        let msg = e.to_string();
        if msg.contains("ESRCH") || msg.contains("No such process") {
          let pid = self.pid.unwrap_or(0);
          if !is_process_alive(pid) {
            eprintln!("[dbg] try_wait_for_event: process {} is dead, returning ProcessExited", pid);
            // Off Linux there is no wait status, /proc, journal or dmesg to
            // correlate with, so the death reason stays unknown.
            #[cfg(target_os = "linux")]
            let exit_code = self.log_target_death(pid).unwrap_or(-1);
            #[cfg(not(target_os = "linux"))]
            let exit_code: i32 = -1;
            self.status = ProcessStatus::Dead;
            self.pid = None;
            self.cleanup();
            return Ok(Some(DebugEvent::ProcessExited { pid, exit_code }));
          }
          // Process exists but process_vm_readv fails (namespace issue?) — skip this cycle
          return Ok(None);
        }
        return Err(e);
      }
    }

    // Probe trap diagnostics: log the first observed SIGTRAP (count, si_code,
    // tid) on the watchpoint path so a "no hit" has a drainable tell — did ANY
    // debug exception fire, and how did the probe classify it?
    #[cfg(target_os = "linux")]
    if let (Some(pid), Some(shm_addr)) = (self.pid, self.target_shm_addr) {
      let tr_off = std::mem::offset_of!(SharedMem, trap_count);
      let mut tb = [0u8; 12];
      if self.read_bytes_from_target(shm_addr as usize + tr_off, &mut tb).is_ok() {
        let t = (
          u32::from_ne_bytes(tb[0..4].try_into().unwrap()),
          u32::from_ne_bytes(tb[4..8].try_into().unwrap()),
          u32::from_ne_bytes(tb[8..12].try_into().unwrap()),
        );
        if t.0 != 0 && t != self.diag_last_trap {
          self.diag_last_trap = t;
          eprintln!("[dbg] trap diag: count={} si_code={:#x} tid={} (pid={})", t.0, t.1, t.2, pid);
          // Read the live event handshake fields DIRECTLY from the target (this
          // bypasses the possibly-stale local mirror synced at the top of this
          // call) so we can see exactly what the probe set for a trap that did
          // not surface.  event_ready/ack are atomic-bool; exception_code is a
          // u32; exception_address a u64; trap_phase/spin_exit are the
          // handler's stage + spin-release reason (see shm_abi).
          let er_off = std::mem::offset_of!(SharedMem, event_ready);
          let ack_off = std::mem::offset_of!(SharedMem, ack);
          let ec_off = std::mem::offset_of!(SharedMem, exception_code);
          let ea_off = std::mem::offset_of!(SharedMem, exception_address);
          let tp_off = std::mem::offset_of!(SharedMem, trap_phase);
          let se_off = std::mem::offset_of!(SharedMem, spin_exit);
          let mut eb = [0u8; 1];
          let mut ab = [0u8; 1];
          let mut ecb = [0u8; 4];
          let mut eab = [0u8; 8];
          let mut tpb = [0u8; 4];
          let mut seb = [0u8; 4];
          let re = self.read_bytes_from_target(shm_addr as usize + er_off, &mut eb).is_ok();
          let ra = self.read_bytes_from_target(shm_addr as usize + ack_off, &mut ab).is_ok();
          let rce = self.read_bytes_from_target(shm_addr as usize + ec_off, &mut ecb).is_ok();
          let rca = self.read_bytes_from_target(shm_addr as usize + ea_off, &mut eab).is_ok();
          let rtp = self.read_bytes_from_target(shm_addr as usize + tp_off, &mut tpb).is_ok();
          let rse = self.read_bytes_from_target(shm_addr as usize + se_off, &mut seb).is_ok();
          eprintln!(
            "[dbg] trap state: event_ready={:?} ack={:?} code={:?} addr={:?} phase={:?} spin_exit={:?} (rd_er={} rd_ack={} rd_code={} rd_addr={} rd_phase={} rd_spin={})",
            if re { Some(eb[0] != 0) } else { None },
            if ra { Some(ab[0] != 0) } else { None },
            if rce { Some(u32::from_ne_bytes(ecb)) } else { None },
            if rca { Some(u64::from_ne_bytes(eab)) } else { None },
            if rtp { Some(u32::from_ne_bytes(tpb)) } else { None },
            if rse { Some(u32::from_ne_bytes(seb)) } else { None },
            re,
            ra,
            rce,
            rca,
            rtp,
            rse,
          );
        }
      }
    }
    self.log_fault_record();

    // A fatal fault in the SERVICE THREAD kills the probe: internal mode
    // cannot service another op, so every future I/O would just spin out its
    // timeout.  Surface the death NOW (one-shot) so the worker detaches
    // promptly instead of stacking 2s-timeout failures behind a queued detach.
    // Non-service-thread faults are left alone — the target may still recover
    // or take its own death path.
    if let Some(ref shared) = self.shared {
      let rec = unsafe { &*shared.ptr };
      let svc_rec = rec.service_tid;
      let svc_host = self.service_thread.unwrap_or(0) as u32;
      let svc = if svc_rec != 0 { svc_rec } else { svc_host };
      if rec.fault_recorded != 0 && rec.fault_tid != 0 && svc != 0 && rec.fault_tid == svc {
        let pid = self.pid.unwrap_or(0);
        eprintln!(
          "[dbg] service thread faulted (phase {}), probe dead — emitting ProcessExited (pid {})",
          rec.fault_phase, pid
        );
        self.status = ProcessStatus::Dead;
        self.pid = None;
        self.cleanup();
        return Ok(Some(DebugEvent::ProcessExited { pid, exit_code: -1 }));
      }
    }

    let (code, addr) = {
      let shared = match self.shared.as_ref() {
        Some(s) => s,
        None => return Ok(None),
      };
      if !shared.event_ready.load(Ordering::Acquire) {
        return Ok(None);
      }
      let code = shared.exception_code;
      let addr = shared.exception_address;
      (code, addr)
    };

    // Clear event_ready in local mirror and sync back.
    // Do NOT ack here — the signal handler stays spinning (target paused).
    // ack is only set by resume(), step_in(), or the step-over spinner release.
    {
      if let Some(ref mut shared) = self.shared {
        shared.event_ready.store(false, Ordering::Release);
      }
    }
    let _ = self.sync_to_target();

    match code {
      0xCE00_0000 => Ok(Some(DebugEvent::ProcessStopped { addr })),
      0xCE00_0001 => {
        self.status = ProcessStatus::Dead;
        Ok(Some(DebugEvent::ProcessExited { pid: self.pid.unwrap_or(0), exit_code: 0 }))
      }
      // Hardware watchpoint / watchpoint hit (DR0-3 armed & tripped in the
      // probe).  watchpoints auto-continue; plain hw watchpoints stay stopped.
      EXC_WATCHPOINT_HIT => self.handle_hw_trap(addr),
      EXC_TRACE_SW_BREAKPOINT => self.handle_trace_sw_bp_trap(addr),
      // Init-phase captures (init thread's terminating INT3, Wine int3s
      // during the attach window while debugger_ready==0). The probe tags
      // these with EXC_INIT so we can suppress them — they are internal
      // bookkeeping (rip+1 skip already applied at capture time), not
      // user-facing stops.
      0xCE00_0003 => Ok(None),
      _ => {
        self.status = ProcessStatus::Paused;
        Ok(Some(DebugEvent::ProcessStopped { addr }))
      }
    }
  }

  pub fn wait_for_event(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let mut polls = 0u32;
    loop {
      if let Some(event) = self.try_wait_for_event()? {
        return Ok(event);
      }
      if std::time::Instant::now() > deadline {
        return Err("wait_for_event timed out".into());
      }
      event_poll_pause(polls);
      polls = polls.saturating_add(1);
    }
  }

  pub fn wait_for_event_timeout(&mut self, timeout: std::time::Duration) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let deadline = std::time::Instant::now() + timeout;
    let mut polls = 0u32;
    loop {
      if let Some(event) = self.try_wait_for_event()? {
        return Ok(event);
      }
      if std::time::Instant::now() > deadline {
        return Err("wait_for_event_timeout".into());
      }
      event_poll_pause(polls);
      polls = polls.saturating_add(1);
    }
  }

  // ── Tracing ───────────────────────────────────────────────────────────

  fn trace_regs(&self) -> Result<Registers, Box<dyn std::error::Error>> {
    self.registers()
  }

  fn trace_fpu(&self) -> Result<FpuState, Box<dyn std::error::Error>> {
    self.fpu_state()
  }

  fn trace_step(&mut self) -> Result<(), String> {
    match self.step_in() {
      Ok(DebugEvent::ProcessExited { pid, exit_code }) => Err(format!("process exited pid={pid} exit_code={exit_code}")),
      Ok(DebugEvent::ProcessSignaled { pid, signal }) => Err(format!("process signaled pid={pid} signal={signal}")),
      Ok(_) => Ok(()),
      Err(e) => Err(e.to_string()),
    }
  }

  fn trace_step_over(
    &mut self,
    call_address: u64,
    return_address: u64,
    instr_len: usize,
    mode: TraceBreakpointMode,
    timeout_ms: u64,
  ) -> Result<(), String> {
    let mut swbp: Option<(u64, u8)> = None;
    let bp_id = match mode {
      TraceBreakpointMode::Hardware => self
        .place_hw_bp(return_address as usize, 1, HwCondition::Execute)
        .map_err(|e| format!("step-over: place hardware return breakpoint: {e}"))?,
      TraceBreakpointMode::Software => {
        let original = trace::trace_sw_return_byte(&self.trap_code_bytes(), instr_len)
          .map_err(|e| format!("step-over: {e} (return=0x{return_address:x})"))?;
        let id = self.place_sw_bp(return_address as usize).map_err(|e| format!("step-over: place software return breakpoint: {e}"))?;
        if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == id) {
          bp.original_byte = original;
        }
        self.pending_swbp_install = Some((return_address, original));
        swbp = Some((return_address, original));
        eprintln!("[trace] step-over: sw install return=0x{return_address:x} original=0x{original:02x} bp_id={id}");
        id
      }
    };
    let mode_name = match mode {
      TraceBreakpointMode::Hardware => "hw",
      TraceBreakpointMode::Software => "sw",
    };
    eprintln!("[trace] step-over: mode={mode_name} return=0x{return_address:x} bp_id={bp_id}");
    let result = {
      let resume_result = self.resume().map_err(|e| format!("step-over: resume: {e}"));
      if let Err(e) = resume_result {
        Err(e)
      } else {
        self.status = ProcessStatus::Running;
        let deadline = (timeout_ms > 0).then(|| std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms));
        let mut polls = 0u32;
        loop {
          let hit = match self.try_wait_for_event() {
            Ok(Some(DebugEvent::HwBreakpointHit { bp_id: hit_id, .. })) => mode == TraceBreakpointMode::Hardware && hit_id == bp_id,
            Ok(Some(DebugEvent::BreakpointHit { bp_id: hit_id, .. })) => mode == TraceBreakpointMode::Software && hit_id == bp_id,
            other => {
              match other {
                Ok(Some(DebugEvent::ProcessExited { pid, exit_code })) => break Err(format!("process exited pid={pid} exit_code={exit_code}")),
                Ok(Some(DebugEvent::ProcessSignaled { pid, signal })) => break Err(format!("process signaled pid={pid} signal={signal}")),
                Ok(Some(_)) => {
                  if let Err(e) = self.release_trap_spinner().map_err(|e| format!("step-over: release trap: {e}")) {
                    break Err(e);
                  }
                  self.status = ProcessStatus::Running;
                }
                Ok(None) => {
                  if deadline.is_some_and(|d| std::time::Instant::now() > d) {
                    break Err(trace_step_over_timeout_error(call_address, return_address, timeout_ms));
                  }
                  event_poll_pause(polls);
                  polls = polls.saturating_add(1);
                }
                Err(e) => break Err(format!("step-over: wait for event: {e}")),
              }
              false
            }
          };
          if hit {
            self.status = ProcessStatus::Paused;
            break Ok(());
          }
        }
      }
    };
    self.remove_bp(bp_id).ok();
    if result.is_err() {
      if let Some((addr, original)) = swbp {
        if let Err(e) = self.restore_trace_swbp(addr, original) {
          eprintln!("[trace] step-over: restore software breakpoint at 0x{addr:x} failed: {e}");
        }
      }
    }
    result
  }

  fn trace_advance(
    &mut self,
    kind: &trace::TraceEntryKind,
    rip: u64,
    len: usize,
    step_into: bool,
    mode: TraceBreakpointMode,
    timeout_ms: u64,
  ) -> Result<(), String> {
    if !matches!(kind, trace::TraceEntryKind::Call { .. }) || step_into {
      return self.trace_step();
    }
    let mut return_address = rip.wrapping_add(len as u64);
    if self.bitness == Some(32) {
      return_address &= 0xFFFF_FFFF;
    }
    self.trace_step_over(rip, return_address, len, mode, timeout_ms)
  }

  pub fn start_trace(&mut self, config: TraceConfig) -> Result<(), Box<dyn std::error::Error>> {
    self.pid.ok_or("Not attached")?;
    if self.status != ProcessStatus::Paused {
      self.pause()?;
    }
    let regs = self.registers()?;
    let start_rip = config.start_address.unwrap_or(regs.rip);
    let mut state = TraceState {
      active: true,
      entries: Vec::new(),
      start_module: None,
      start_condition_met: config.start_condition.is_none(),
      current_depth: 0,
      start_rip,
      stop_requested: false,
    };
    if config.single_module || config.skip_system_modules {
      let maps = self.maps_internal(mm::MapsGroup::Used).unwrap_or_default();
      let views = trace::ModuleViewCache::from_views(trace_map_views(maps.iter()));
      if let Some(m) = views.module_range(start_rip) {
        state.start_module = Some((m.base, m.end));
      }
    }
    let stop_flag = Arc::new(AtomicBool::new(false));
    self.trace_stop_flag = Some(Arc::clone(&stop_flag));
    self.trace_state = Some(state);
    Ok(())
  }

  pub fn stop_trace_request(&self) {
    if let Some(flag) = &self.trace_stop_flag {
      flag.store(true, Ordering::Relaxed);
    }
  }

  pub fn take_trace_entries(&mut self) -> Vec<TraceEntry> {
    if let Some(mut state) = self.trace_state.take() {
      state.active = false;
      self.trace_stop_flag = None;
      state.entries
    } else {
      Vec::new()
    }
  }

  pub fn take_probe_diagnostics(&self) -> Vec<ProbeDiagnostic> {
    let Some(region) = self.shared.as_ref() else { return Vec::new() };
    let shm = region.as_region_ref();
    if shm.magic != SHM_MAGIC || shm.version < INTERNAL_VERSION {
      return Vec::new();
    }
    let prod = shm.diag_prod.load(Ordering::Acquire);
    let cons = shm.diag_cons.load(Ordering::Relaxed);
    let pending = prod.wrapping_sub(cons).min(DIAG_RING_CAP as u32);
    let mut out = Vec::new();
    for i in 0..pending {
      let expected = cons.wrapping_add(1).wrapping_add(i);
      let slot = &shm.diag_entries[(cons.wrapping_add(i) as usize) & (DIAG_RING_CAP - 1)];
      if slot.seq.load(Ordering::Acquire) != expected {
        break;
      }
      let len = slot.len as usize;
      if len == 0 || len > DIAG_MSG_LEN {
        break;
      }
      out.push(ProbeDiagnostic {
        seq: expected,
        tid: slot.tid,
        text: String::from_utf8_lossy(&slot.msg[..len]).into_owned(),
      });
    }
    if !out.is_empty() {
      shm.diag_cons.store(cons.wrapping_add(out.len() as u32), Ordering::Release);
    }
    out
  }

  pub fn run_trace_with_config(&mut self, config: TraceConfig, progress_tx: Option<crossbeam::channel::Sender<Vec<TraceEntry>>>, status_tx: Option<crossbeam::channel::Sender<String>>) -> Result<Vec<TraceEntry>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let bitness = self.bitness.unwrap_or(64);
    let status_before = self.status;
    if self.status != ProcessStatus::Paused {
      self.pause()?;
    }
    let regs = self.registers()?;
    let mut current_rip = regs.rip;
    let bp_mode = match config.breakpoint_mode {
      TraceBreakpointMode::Hardware => "hw",
      TraceBreakpointMode::Software => "sw",
    };
    eprintln!(
      "[trace] start: mode=Internal bp_mode={bp_mode} pid={pid} bitness={bitness} status_before={status_before:?} rip=0x{current_rip:x} start_addr={:?} max_steps={} start_cond={:?} stop_cond={:?} single_module={} skip_system={} step_over_rep={} step_over_syscall={} deref={} capture_fpu={} delay={} pause_after_finish={}",
      config.start_address.map(|a| format!("0x{a:x}")),
      config.step_count,
      config.start_condition,
      config.stop_condition,
      config.single_module,
      config.skip_system_modules,
      config.step_over_rep,
      config.step_over_syscall,
      config.dereference_pointers,
      config.capture_fpu,
      config.delay,
      config.pause_after_finish,
    );
    let maps = self.maps_internal(mm::MapsGroup::Used).unwrap_or_default();
    let raw_views = trace_map_views(maps.iter());
    let map_views = trace::ModuleViewCache::from_views(raw_views.iter().cloned());

    let waiting_for_start_bp = if let Some(addr) = config.start_address {
      if current_rip != addr {
        if let Some(ref tx) = status_tx {
          let _ = tx.send("waiting".into());
        }
        let bp_id = self.place_hw_bp(addr as usize, 1, HwCondition::Execute)?;
        eprintln!("[trace] placing HW BP at 0x{addr:x} (current rip=0x{current_rip:x}) bp_id={bp_id}");
        Some((bp_id, addr))
      } else {
        None
      }
    } else {
      None
    };

    let stop_flag = self.trace_stop_flag.take().unwrap_or_else(|| Arc::new(AtomicBool::new(false)));
    self.trace_stop_flag = Some(Arc::clone(&stop_flag));
    let mut state = TraceState {
      active: true,
      entries: Vec::with_capacity(config.step_count as usize),
      start_module: None,
      start_condition_met: config.start_condition.is_none(),
      current_depth: 0,
      start_rip: config.start_address.unwrap_or(current_rip),
      stop_requested: false,
    };
    let start_module_range = if config.single_module || config.skip_system_modules {
      map_views.module_range(state.start_rip)
    } else {
      None
    };
    let trusted_range = if config.skip_system_modules && start_module_range.is_none() {
      trace::executable_view_range(&raw_views, state.start_rip)
    } else {
      None
    };
    let map_views = map_views.with_trusted_start(trusted_range);
    if let Some((base, end)) = trusted_range {
      eprintln!("[trace] using start-address executable range 0x{base:x}-0x{end:x} as native scope (no named module range)");
    }
    state.start_module = start_module_range.as_ref().map(|m| (m.base, m.end)).or(trusted_range);
    eprintln!(
      "[trace] filters: maps={} start_module={:?} start_module_path={:?} single_module={} skip_system={}",
      map_views.len(),
      state.start_module.map(|(base, end)| format!("0x{base:x}-0x{end:x}")),
      start_module_range.as_ref().map(|m| m.path.as_str()),
      config.single_module,
      config.skip_system_modules,
    );
    self.trace_state = Some(state);

    if let Some((bp_id, target_addr)) = waiting_for_start_bp {
      eprintln!("[trace] resuming to wait for HW BP at 0x{target_addr:x}");
      self.resume()?;
      self.status = ProcessStatus::Running;
      let mut polls = 0u32;
      loop {
        if stop_flag.load(Ordering::Relaxed) {
          eprintln!("[trace] stop requested while waiting for start BP");
          self.pause()?;
          self.remove_bp(bp_id).ok();
          break;
        }
        match self.try_wait_for_event()? {
          Some(DebugEvent::HwBreakpointHit { bp_id: hit_id, .. }) if hit_id == bp_id => {
            eprintln!("[trace] HW BP hit at 0x{target_addr:x} — starting trace");
            self.status = ProcessStatus::Paused;
            self.remove_bp(bp_id).ok();
            break;
          }
          Some(DebugEvent::ProcessExited { .. }) | Some(DebugEvent::ProcessSignaled { .. }) => {
            eprintln!("[trace] process died while waiting for start BP");
            self.remove_bp(bp_id).ok();
            eprintln!("[trace] done: step_count=0 entries=0 skipped=0 reason=process died while waiting for start BP");
            return Ok(self.take_trace_entries());
          }
          Some(_) => {
            self.resume()?;
            self.status = ProcessStatus::Running;
          }
          None => {
            event_poll_pause(polls);
            polls = polls.saturating_add(1);
          }
        }
      }
      let post_rip = self.trace_regs()?.rip;
      current_rip = post_rip;
      eprintln!("[trace] post-BP rip=0x{current_rip:x}");
    }

    if let Some(ref tx) = status_tx {
      let _ = tx.send("tracing".into());
    }

    let mut step_count: u64 = 0;
    let mut skipped_steps: u64 = 0;
    let mut current_depth: i32 = 0;
    let mut call_stack = trace::TraceCallStack::default();
    let mut start_condition_met = config.start_condition.is_none();
    let mut last_flushed: usize = 0;
    let mut delay_logged = false;
    let mut break_reason = String::from("unknown");
    macro_rules! break_trace {
      ($($arg:tt)*) => {{
        break_reason = format!($($arg)*);
        eprintln!("[trace] break: {}", break_reason);
        break;
      }};
    }
    let max_steps = config.step_count;
    let trace_start = std::time::Instant::now();
    eprintln!("[trace] loop entered: rip=0x{current_rip:x} max_steps={max_steps}");

    loop {
      if stop_flag.load(Ordering::Relaxed) {
        break_trace!("stop_flag set");
      }
      if !self.is_attached() {
        break_trace!("not attached");
      }
      let entry_count = self.trace_state.as_ref().map_or(0usize, |s| s.entries.len());
      if entry_count >= max_steps as usize {
        break_trace!("entry limit reached ({entry_count} >= {max_steps})");
      }
      if step_count >= max_steps.saturating_mul(2) {
        break_trace!("safety limit reached ({step_count} >= {})", max_steps.saturating_mul(2));
      }

      let regs = match self.trace_regs() {
        Ok(r) => r,
        Err(e) => break_trace!("registers failed: {e}"),
      };
      let rip = regs.rip;
      // Prefer the bytes the probe captured in-target at this trap.  A bulk-I/O
      // read cannot be serviced while the trapping handler is spinning for the
      // host ack (the startup HW-BP hit aborted the trace here with 0 entries).
      let captured = self.trap_code_bytes();
      let bytes = if captured.is_empty() {
        match self.read_memory(rip as usize, 15) {
          Ok(b) => b,
          Err(e) => break_trace!("read_memory failed at 0x{rip:x}: {e}"),
        }
      } else {
        captured
      };
      let Some(decoded) = trace::decode_info(&bytes, rip, bitness) else {
        break_trace!("decode_info failed at 0x{rip:x}");
      };

      let mut kind = trace::classify_trace_instruction(&decoded, &regs, &config, current_depth);
      if let trace::TraceEntryKind::Ret { return_to } = &mut kind {
        let ptr_size = if bitness == 32 { 4 } else { 8 };
        if let Ok(stack_bytes) = self.read_memory(regs.rsp as usize, ptr_size) {
          if stack_bytes.len() == ptr_size {
            *return_to = if ptr_size == 4 {
              u32::from_le_bytes(stack_bytes[..4].try_into().unwrap()) as u64
            } else {
              u64::from_le_bytes(stack_bytes[..8].try_into().unwrap())
            };
          }
        }
      }
      let entry_depth = current_depth;
      let step_into_call = trace::should_step_into_call(&kind, &config, current_depth);
      let parent_address = call_stack.parent_address();
      let record_now = config.delay == 0 || trace_start.elapsed().as_secs() >= config.delay;
      macro_rules! skip_step {
        () => {{
          call_stack.observe(None, rip, decoded.len, entry_depth, &kind);
          trace::update_trace_depth(&kind, &mut current_depth);
          skipped_steps += 1;
          step_count += 1;
          if let Err(e) = self.trace_advance(&kind, rip, decoded.len, step_into_call, config.breakpoint_mode, config.step_over_timeout_ms) {
            break_trace!("step failed while skipping: {e}");
          }
          continue;
        }};
      }

      if !start_condition_met {
        if let Some(ref cond) = config.start_condition {
          let met = {
            let read_mem = |addr: u64, len: usize| self.read_memory(addr as usize, len).ok();
            trace::evaluate_trace_condition(&regs, cond, &read_mem)
          };
          if met {
            eprintln!("[trace] start condition met at 0x{rip:x} step={step_count}");
            start_condition_met = true;
            if let Some(state) = &mut self.trace_state {
              state.start_condition_met = true;
            }
          } else {
            skip_step!();
          }
        }
      }

      if let Some(ref cond) = config.stop_condition {
        let stop = {
          let read_mem = |addr: u64, len: usize| self.read_memory(addr as usize, len).ok();
          trace::evaluate_trace_condition(&regs, cond, &read_mem)
        };
        if stop {
          break_trace!("stop condition matched at 0x{rip:x} step={step_count}");
        }
      }

      if let Some((base, end)) = self.trace_state.as_ref().and_then(|s| s.start_module) {
        if config.single_module && (rip < base || rip >= end) {
          skip_step!();
        }
      }

      if config.skip_system_modules && !map_views.is_native_addr(rip) {
        skip_step!();
      }

      let record_index = if record_now { Some(entry_count) } else { None };
      call_stack.observe(record_index, rip, decoded.len, entry_depth, &kind);
      trace::update_trace_depth(&kind, &mut current_depth);
      let fpu = if config.capture_fpu { self.trace_fpu().ok() } else { None };
      let entry = {
        let read_mem = |addr: u64, len: usize| self.read_memory(addr as usize, len).ok();
        trace::build_trace_entry(&decoded, &bytes, &regs, kind.clone(), fpu, entry_depth, parent_address, config.dereference_pointers, &read_mem)
      };

      if record_now && !delay_logged && config.delay > 0 {
        eprintln!("[trace] delay elapsed at step={step_count} elapsed_secs={}", trace_start.elapsed().as_secs());
        delay_logged = true;
      }
      if record_now {
        if let Some(state) = &mut self.trace_state {
          state.entries.push(entry);
          if let Some(ref tx) = progress_tx {
            let len = state.entries.len();
            if len.saturating_sub(last_flushed) >= 25 {
              let batch = state.entries[last_flushed..].to_vec();
              last_flushed = len;
              eprintln!("[trace] progress flush: entries={len}");
              let _ = tx.try_send(batch);
            }
          }
        }
      } else {
        skipped_steps += 1;
      }

      step_count += 1;
      if let Err(e) = self.trace_advance(&kind, rip, decoded.len, step_into_call, config.breakpoint_mode, config.step_over_timeout_ms) {
        break_trace!("step failed: {e}");
      }
    }

    let normal_finish = break_reason.starts_with("entry limit reached") || break_reason == "stop_flag set";
    if !normal_finish {
      if let Some(ref tx) = status_tx {
        let _ = tx.send(trace::trace_stop_message(&break_reason));
      }
    }

    if let Some(ref tx) = progress_tx {
      if let Some(state) = &self.trace_state {
        let len = state.entries.len();
        if len > last_flushed {
          let batch = state.entries[last_flushed..].to_vec();
          eprintln!("[trace] final progress flush: entries={len}");
          let _ = tx.try_send(batch);
        }
      }
    }

    eprintln!(
      "[trace] done: step_count={step_count} entries={} skipped={skipped_steps} elapsed_ms={} reason={break_reason}",
      self.trace_state.as_ref().map_or(0, |s| s.entries.len()),
      trace_start.elapsed().as_millis(),
    );
    let has_other_hw = self.breakpoints.iter().any(|b| b.bp_type == crate::BpType::Hardware && b.enabled);
    if has_other_hw {
      if let Err(e) = self.rearm_internal_hw_if_needed() {
        eprintln!("[trace] re-arm hardware watchpoints after trace failed: {e}");
      }
    } else if !config.pause_after_finish {
      if let Err(e) = self.clear_hw_watchpoints() {
        eprintln!("[trace] clear hardware watchpoints after trace failed: {e}");
      }
    }
    let entries = self.take_trace_entries();
    if config.pause_after_finish {
      self.status = ProcessStatus::Paused;
    } else {
      self.resume()?;
    }
    Ok(entries)
  }
}

#[cfg(target_os = "macos")]
mod posix_shm {
  use super::*;
  pub fn create(pid: i32, this: &mut InternalDbg) -> Result<(), Box<dyn std::error::Error>> {
    use std::os::unix::io::RawFd;
    let name = format!("/muramasa_internal_{}", pid);
    let c_name = std::ffi::CString::new(name.clone()).unwrap();
    let fd: RawFd = unsafe { libc::shm_open(c_name.as_ptr() as *const _, libc::O_RDWR | libc::O_CREAT | libc::O_EXCL, 0o600) };
    if fd < 0 {
      return Err(format!("shm_open failed: {}", std::io::Error::last_os_error()).into());
    }
    let size = SharedMem::SHM_SIZE;
    if unsafe { libc::ftruncate(fd, size as libc::off_t) } < 0 {
      unsafe {
        libc::close(fd);
        libc::shm_unlink(c_name.as_ptr() as *const _);
      }
      return Err("ftruncate failed".into());
    }
    let ptr = unsafe { libc::mmap(std::ptr::null_mut(), size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
    if ptr == libc::MAP_FAILED {
      unsafe {
        libc::close(fd);
        libc::shm_unlink(c_name.as_ptr() as *const _);
      }
      return Err("mmap failed".into());
    }
    unsafe {
      std::ptr::write_bytes(ptr as *mut u8, 0, size);
    }
    {
      let shared = unsafe { &mut *(ptr as *mut SharedMem) };
      shared.magic = SHM_MAGIC;
      shared.version = INTERNAL_VERSION;
      shared.alive.store(true, Ordering::Release);
    }
    this.shared = Some(SharedRegion { ptr: ptr as *mut SharedMem, size, fd, name });
    Ok(())
  }
}

// ── Internal-mode bulk I/O: standalone provider fns ──────────────────────────
//
// These are registered as `mm::InternalProvider { read, write }` during
// `InternalDbg::finish_attach`.  They access the target's SHM via the global
// `SHM_STATE` (populated on attach, cleared on detach).
//
// Protocol: write request header into the local SHM mirror, `process_vm_writev`
// the changed fields into the target's SHM, signal SIGIO, poll `io_done` via a
// small `process_vm_readv`, then extract the result.

/// Resolve the PROT_* bits (READ=1|WRITE=2|EXEC=4) of the probe-published
/// region containing `addr`, straight from the SHM maps table.  Never touches
/// `/proc`.
///
/// This is the host's *view*, so it is a hint: republished on the host's
/// schedule, and possibly older than the target's last `mmap` or `mprotect`.
/// It answers the two policy questions the host owns -- is this address mapped
/// at all, and is an executable page about to be patched -- and it is never the
/// authority on the protection to restore.  That is the probe's, out of its own
/// `/proc/self/maps` read at write time, because a restore has to match the
/// pages as they are now.
#[cfg(target_os = "linux")]
fn shm_region_prot_at(shared: &SharedMem, addr: usize) -> Result<u32, Box<dyn std::error::Error>> {
  let count = shared.maps_count.min(MAPS_MAX as u32) as usize;
  let target = addr as u64;
  for i in 0..count {
    let w = &shared.maps_table[i * 8..i * 8 + 8];
    let start = (w[1] as u64) << 32 | w[0] as u64;
    let end = (w[3] as u64) << 32 | w[2] as u64;
    if target >= start && target < end {
      let perms = w[6].to_le_bytes();
      let mut prot = 0u32;
      if perms[0] == b'r' {
        prot |= 1;
      }
      if perms[1] == b'w' {
        prot |= 2;
      }
      if perms[2] == b'x' {
        prot |= 4;
      }
      return Ok(prot);
    }
  }
  Err(format!("internal_write: address {:#x} is outside every mapped region — nothing to mprotect", addr).into())
}

fn decode_shm_maps(shared: &SharedMem, group: mm::MapsGroup) -> std::io::Result<std::collections::VecDeque<mm::MemoryMap>> {
  use std::collections::VecDeque;
  // Linux mmap(2) bit values (PROT_* / MAP_*), kept as the same numbers
  // mm::os::linux::parse_line ORs in so the resulting MemoryMap flags are
  // identical whether the entry came from the host or the probe.
  const PROT_READ: i32 = 0x1;
  const PROT_WRITE: i32 = 0x2;
  const PROT_EXEC: i32 = 0x4;
  const MAP_SHARED: i32 = 0x1;
  const MAP_PRIVATE: i32 = 0x2;
  const MAP_ANONYMOUS: i32 = 0x20;
  let count = shared.maps_count as usize;
  let mut out: VecDeque<mm::MemoryMap> = VecDeque::new();
  let mut last_end: u64 = 0;
  // Helper to push a shaded entry for All/Free gap synthesis (mirrors mm).
  let mut push_free = |out: &mut VecDeque<mm::MemoryMap>, lo: u64, hi: u64| {
    if lo >= hi {
      return;
    }
    let mut free = mm::MemoryMap::default();
    free.address = (lo as usize, hi as usize);
    free.mapped = false;
    out.push_back(free);
  };
  for i in 0..count.min(shm_abi::MAPS_MAX) {
    let w = &shared.maps_table[i * 8..i * 8 + 8];
    let start = (w[1] as u64) << 32 | w[0] as u64;
    let end = (w[3] as u64) << 32 | w[2] as u64;
    let offset = (w[5] as u64) << 32 | w[4] as u64;
    let perms = w[6].to_le_bytes();
    let perms_s = format!("{}{}{}{}", perms[0] as char, perms[1] as char, perms[2] as char, perms[3] as char);
    let pathname = if w[7] != u32::MAX {
      let po = w[7] as usize;
      let blob = &shared.maps_paths;
      if po < blob.len() {
        let mut endp = po;
        while endp < blob.len() && blob[endp] != 0 {
          endp += 1;
        }
        Some(String::from_utf8_lossy(&blob[po..endp]).into_owned())
      } else {
        None
      }
    } else {
      None
    };
    // Derive the same bit-signature mm::parse_line would: PROT bits from
    // r/w/x, PRIVATE/SHARED from p/s, MAP_ANONYMOUS when pathless.
    let mut flags: i32 = 0;
    for (ch, bit) in [('r', PROT_READ), ('w', PROT_WRITE), ('x', PROT_EXEC)] {
      if perms_s.contains(ch) {
        flags |= bit;
      }
    }
    if perms_s.contains('p') {
      flags |= MAP_PRIVATE;
    } else if perms_s.contains('s') {
      flags |= MAP_SHARED;
    }
    if pathname.is_none() {
      flags |= MAP_ANONYMOUS;
    }
    let map = mm::MemoryMap::new(
      (start as usize, end as usize),
      perms_s.clone(),
      offset as usize,
      String::new(),
      0,
      pathname,
      flags,
      true,
    );
    match group {
      mm::MapsGroup::All | mm::MapsGroup::Free => {
        if start > last_end {
          push_free(&mut out, last_end, start);
        }
        last_end = end;
        if group == mm::MapsGroup::All {
          out.push_back(map);
        }
      }
      mm::MapsGroup::Used => {
        out.push_back(map);
      }
    }
  }
  if group == mm::MapsGroup::All || group == mm::MapsGroup::Free {
    const USER_SPACE_END: u64 = 0x7FFF_FFFF_FFFF;
    if last_end < USER_SPACE_END {
      push_free(&mut out, last_end, USER_SPACE_END);
    }
  }
  Ok(out)
}

/// Standalone maps provider: serve the probe-published SHM snapshot through
/// the `mm::InternalProvider` registry so any thread (not just the attached
/// `InternalDbg` instance) can query maps without touching `/proc`.
fn internal_maps(pid: i32, group: mm::MapsGroup) -> std::io::Result<std::collections::VecDeque<mm::MemoryMap>> {
  let _life = SHM_LIFE_LOCK.read().map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("SHM_LIFE_LOCK read: {}", e)))?;
  let state = {
    let guard = SHM_STATE.lock().map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, format!("SHM_STATE lock: {}", e)))?;
    *guard.as_ref().ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotConnected, "SHM_STATE not populated (not attached?)"))?
  };
  if state.pid != pid {
    return Err(std::io::Error::new(
      std::io::ErrorKind::NotConnected,
      format!("internal maps: pid {} != attached {}", pid, state.pid),
    ));
  }
  let shm = unsafe { &*(state.local_shm) };
  // Mirrors InternalDbg::maps_internal's idle guard; the snapshot must be
  // quiescent (status != busy) before it is decoded.
  if unsafe { (*state.local_shm).maps_status == 1 } {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while unsafe { (*state.local_shm).maps_status == 1 } {
      if std::time::Instant::now() >= deadline {
        return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "internal maps: snapshot still busy"));
      }
      std::thread::sleep(std::time::Duration::from_millis(2));
    }
  }
  decode_shm_maps(shm, group)
}

/// The live shared-memory region, for callers that are not the attached
/// `InternalDbg` instance.
///
/// Takes `SHM_LIFE_LOCK` for reading so the mapping cannot be torn down
/// underneath the returned reference: detach takes it for writing before
/// nulling `SHM_STATE` and dropping the region.  Without that, a UI thread
/// polling the overlay could be reading a region the detach path has already
/// unmapped -- which on Linux is a segfault rather than an error.
///
/// The returned guard must be held for as long as the reference is used.  That
/// is why this returns the pair rather than a bare `&SharedMem`.
pub fn overlay_region() -> Result<(std::sync::RwLockReadGuard<'static, ()>, &'static mut SharedMem), String> {
  let life = SHM_LIFE_LOCK
    .read()
    .map_err(|e| format!("SHM_LIFE_LOCK read: {}", e))?;
  let state = {
    let guard = SHM_STATE.lock().map_err(|e| format!("SHM_STATE lock: {}", e))?;
    *guard.as_ref().ok_or("SHM_STATE not populated (not attached?)")?
  };
  // SAFETY: `local_shm` is the host's own mapping of the region, kept alive by
  // the write half of `SHM_LIFE_LOCK` that we are holding here, and `Deref`
  // below hands out exactly this kind of reference already.
  Ok((life, unsafe { &mut *(state.local_shm) }))
}

/// Standalone maps refresh provider: flip `maps_req` and wait for the probe to
/// advance `maps_gen`.  Registered like `internal_maps` so any thread can
/// refresh the probe-published snapshot.
pub fn refresh_maps_provider(pid: i32, timeout: std::time::Duration) -> Result<u32, Box<dyn std::error::Error>> {
  let _life = SHM_LIFE_LOCK.read().map_err(|e| format!("SHM_LIFE_LOCK read: {}", e))?;
  let state = {
    let guard = SHM_STATE.lock().map_err(|e| format!("SHM_STATE lock: {}", e))?;
    *guard.as_ref().ok_or("SHM_STATE not populated (not attached?)")?
  };
  if state.pid != pid {
    return Err(format!("refresh maps: pid {} != attached {}", pid, state.pid).into());
  }
  let shm = unsafe { &mut *(state.local_shm) };
  let before = shm.maps_gen;
  shm.maps_req = 1;
  let deadline = std::time::Instant::now() + timeout;
  loop {
    std::thread::sleep(std::time::Duration::from_millis(2));
    let cur_gen = shm.maps_gen;
    if cur_gen == before.wrapping_add(1) {
      break;
    }
    if std::time::Instant::now() >= deadline {
      return Err(format!("maps refresh timed out (gen stayed {})", shm.maps_gen).into());
    }
  }
  Ok(shm.maps_gen)
}

#[cfg(target_os = "linux")]
fn internal_read(pid: i32, addr: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  // Hold the lifetime guard for the ENTIRE operation (not just the snapshot):
  // teardown on detach/process-exit must not munmap the SHM while we deref it.
  let _life = SHM_LIFE_LOCK.read().map_err(|e| format!("SHM_LIFE_LOCK read: {}", e))?;

  // Single-flight the shared SHM channel (see SHM_OP_LOCK).  Taken AFTER the
  // lifetime guard: readers may briefly block on the op lock while holding the
  // lifetime read-lock, but detach (which wants the lifetime write-lock) never
  // waits on the op lock, so there is no lock-order cycle.
  let _op_guard = SHM_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());

  if len > IO_BUF_SZ {
    return Err(format!("internal_read: len {} exceeds IO_BUF_SZ {}", len, IO_BUF_SZ).into());
  }
  let state = {
    let guard = SHM_STATE.lock().map_err(|e| format!("SHM_STATE lock: {}", e))?;
    *guard.as_ref().ok_or("SHM_STATE not populated (not attached?)")?
  };
  let shm = state.local_shm;

  // No SIGIO poke: the service thread polls io_pending on its own loop, which
  // shortens its sleep immediately after servicing a request.  The service
  // thread responds in tens of microseconds once awake, so a 20 ms cap
  // is generous headroom that still keeps the single-flight SHM_OP_LOCK hold
  // short.  The old 300 ms cap caused catastrophic scan stalls: each
  // unreadable chunk in read_salvaged's recursive splitting generated 255
  // internal_read calls × 300 ms = 76 s of dead time per chunk.
  if let BulkWait::Timeout = bulk_post_wait(shm, IO_OP_READ, addr as u64, len as u64, std::time::Duration::from_millis(20)) {
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
      eprintln!(
        "[dbg] internal_read: bulk I/O TIMED OUT (pid={}, addr={:#x}, len={}) — target not servicing SIGIO",
        pid, addr, len
      );
    }
    return Err("internal_read: bulk I/O timed out (target running?)".into());
  }

  // Check io_code for probe-side errors.
  let io_code = unsafe { (*shm).io_code };
  if io_code != 0 {
    return Err(format!("internal_read: probe returned errno {}", io_code).into());
  }

  // Read the data payload straight off the shared page.
  let data = unsafe {
    let p = std::ptr::addr_of!((*shm).io_data) as *const u8;
    std::slice::from_raw_parts(p, len).to_vec()
  };

  static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
  if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
    eprintln!("[dbg] internal_read: bulk I/O OK (pid={}, addr={:#x}, len={})", pid, addr, len);
  }
  Ok(data)
}

/// Outcome of a posted request that the host waited on.
enum BulkWait {
  Done,
  Timeout,
}

struct IoStats {
  ops: AtomicU64,
  timeouts: AtomicU64,
  stalls: AtomicU64,
  clears: AtomicU64,
  single_ops: AtomicU64,
  multi_ops: AtomicU64,
  probe_errors: AtomicU64,
  total_us: AtomicU64,
  max_us: AtomicU64,
  poll_total: AtomicU64,
  poll_max: AtomicU64,
}

static IO_STATS: IoStats = IoStats {
  ops: AtomicU64::new(0),
  timeouts: AtomicU64::new(0),
  stalls: AtomicU64::new(0),
  clears: AtomicU64::new(0),
  single_ops: AtomicU64::new(0),
  multi_ops: AtomicU64::new(0),
  probe_errors: AtomicU64::new(0),
  total_us: AtomicU64::new(0),
  max_us: AtomicU64::new(0),
  poll_total: AtomicU64::new(0),
  poll_max: AtomicU64::new(0),
};

fn io_stats_record(elapsed: std::time::Duration, polls: u32, timed_out: bool, op: u32, code: u32) {
  let us = elapsed.as_micros() as u64;
  let ops = IO_STATS.ops.fetch_add(1, Ordering::Relaxed) + 1;
  IO_STATS.total_us.fetch_add(us, Ordering::Relaxed);
  IO_STATS.max_us.fetch_max(us, Ordering::Relaxed);
  IO_STATS.poll_total.fetch_add(polls as u64, Ordering::Relaxed);
  IO_STATS.poll_max.fetch_max(polls as u64, Ordering::Relaxed);
  match op {
    IO_OP_READ => { IO_STATS.single_ops.fetch_add(1, Ordering::Relaxed); }
    IO_OP_READ_MULTI => { IO_STATS.multi_ops.fetch_add(1, Ordering::Relaxed); }
    _ => {}
  }
  if code != 0 {
    IO_STATS.probe_errors.fetch_add(1, Ordering::Relaxed);
  }
  if timed_out {
    IO_STATS.timeouts.fetch_add(1, Ordering::Relaxed);
  }
  if ops % 512 == 0 {
    let total_us = IO_STATS.total_us.load(Ordering::Relaxed);
    eprintln!(
      "[dbg] internal I/O stats: ops={} single={} multi={} avg_us={} max_us={} polls_avg={} polls_max={} timeouts={} stalls={} clears={} errors={}",
      ops,
      IO_STATS.single_ops.load(Ordering::Relaxed),
      IO_STATS.multi_ops.load(Ordering::Relaxed),
      total_us / ops,
      IO_STATS.max_us.load(Ordering::Relaxed),
      IO_STATS.poll_total.load(Ordering::Relaxed) / ops,
      IO_STATS.poll_max.load(Ordering::Relaxed),
      IO_STATS.timeouts.load(Ordering::Relaxed),
      IO_STATS.stalls.load(Ordering::Relaxed),
      IO_STATS.clears.load(Ordering::Relaxed),
      IO_STATS.probe_errors.load(Ordering::Relaxed)
    );
  }
}

fn io_wait_done(shm: *mut SharedMem, deadline: std::time::Instant) -> bool {
  let mut spins = 0u32;
  loop {
    if unsafe { (*shm).io_done.load(Ordering::Acquire) } {
      return true;
    }
    if spins < 64 {
      std::hint::spin_loop();
      spins += 1;
    } else {
      std::thread::sleep(std::time::Duration::from_micros(20));
    }
    if std::time::Instant::now() >= deadline {
      return false;
    }
  }
}

/// How long a bulk-I/O timeout silences the channel before one real retry.
///
/// A timeout means the probe's service thread is not running (a signal-stopped
/// target, or one whose service thread never started) — NOT that a single
/// address is unreadable, which is reported through `io_code`.  Without this
/// latch every unreadable-render fallback burns a full 20 ms backstop per
/// address; a 256-step disassembly scan then blocks its caller for ~5 s (and
/// the GTK thread with it).  While latched, requests fail immediately; one
/// request per window still probes for real, so recovery is automatic and
/// costs a single backstop.
const IO_STALL_COOLDOWN: std::time::Duration = std::time::Duration::from_millis(200);

/// Deadline of the current stall window (`None` = channel is trusted).
static IO_STALL_UNTIL: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// True while the channel is considered stalled.  Expired windows are cleared
/// so exactly one request pays the real backstop per cooldown.
fn io_stall_active() -> bool {
  let mut guard = IO_STALL_UNTIL.lock().unwrap_or_else(|e| e.into_inner());
  match *guard {
    Some(until) if std::time::Instant::now() < until => true,
    Some(_) => {
      *guard = None;
      false
    }
    None => false,
  }
}

fn io_stall_mark(shm: *mut SharedMem, polls_at_post: u32) {
  let mut guard = IO_STALL_UNTIL.lock().unwrap_or_else(|e| e.into_inner());
  let now = std::time::Instant::now();
  let already = matches!(*guard, Some(until) if now < until);
  *guard = Some(now + IO_STALL_COOLDOWN);
  if !already {
    IO_STATS.stalls.fetch_add(1, Ordering::Relaxed);
    if !shm.is_null() {
      unsafe {
        let s = &*shm;
        eprintln!(
          "[dbg] bulk I/O stall snapshot: svc_polls={}->{} svc_stage={} fault_phase={} heartbeat={} io_seq={} io_op={} io_len={} io_code={} io_pending={} io_done={} park_control={} parked_count={} alive={} tracer_ctl={} tracer_state={} tracer_pid={} tracer_seq={} tracer_ack={} tracer_stage={} tracer_fork_ret={} tracer_wait_ret0={} tracer_child_reaped={} tracer_child_status={} tracer_errno={}",
          polls_at_post,
          s.svc_polls.load(Ordering::Relaxed),
          s.svc_stage.load(Ordering::Relaxed),
          core::ptr::read_volatile(core::ptr::addr_of!(s.fault_phase)),
          s.heartbeat.load(Ordering::Relaxed),
          s.io_seq,
          s.io_op,
          s.io_len,
          s.io_code,
          s.io_pending.load(Ordering::Relaxed),
          s.io_done.load(Ordering::Relaxed),
          core::ptr::read_volatile(core::ptr::addr_of!(s.park_control)),
          s.parked_count.load(Ordering::Relaxed),
          s.alive.load(Ordering::Relaxed),
          s.tracer_ctl,
          s.tracer_state,
          s.tracer_pid,
          s.tracer_seq,
          s.tracer_ack,
          s.tracer_stage,
          s.tracer_fork_ret,
          s.tracer_wait_ret0,
          s.tracer_child_reaped,
          s.tracer_child_status,
          s.tracer_errno
        );
      }
    }
    eprintln!(
      "[dbg] bulk I/O: probe service thread is not answering — silencing the channel for {} ms (one real retry per window)",
      IO_STALL_COOLDOWN.as_millis()
    );
  }
}

fn io_stall_clear() {
  let mut guard = IO_STALL_UNTIL.lock().unwrap_or_else(|e| e.into_inner());
  if guard.take().is_some() {
    IO_STATS.clears.fetch_add(1, Ordering::Relaxed);
    eprintln!("[dbg] bulk I/O: probe service thread answers again — stall cleared");
  }
}

/// Post one request on the single-slot bulk-I/O channel and spin until the
/// probe answers (or `timeout` passes).
///
/// Owns the poll-serviced request/ack protocol: the provider-side reads post
/// through here, so the field order, the "publish `io_pending` last" rule and
/// the liveness backstop exist in one place.  (The attach-time debugger path
/// is a different protocol — it pokes SIGIO and waits on `io_done` itself.)
/// The caller owns `SHM_OP_LOCK` for the whole round trip.
fn bulk_post_wait(shm: *mut SharedMem, op: u32, io_addr: u64, io_len: u64, timeout: std::time::Duration) -> BulkWait {
  if io_stall_active() {
    io_stats_record(std::time::Duration::ZERO, 0, true, op, 0);
    return BulkWait::Timeout;
  }
  let polls_at_post = unsafe { (*shm).svc_polls.load(Ordering::Relaxed) };
  unsafe {
    (*shm).io_magic = IO_MAGIC;
    (*shm).io_seq = (*shm).io_seq.wrapping_add(1);
    (*shm).io_op = op;
    (*shm).io_code = 0;
    (*shm).io_addr = io_addr;
    (*shm).io_len = io_len;
    (*shm).io_done.store(false, Ordering::Release);
    (*shm).io_pending.store(true, Ordering::Release);
  }

  let started = std::time::Instant::now();
  if io_wait_done(shm, started + timeout) {
    let polls = unsafe { (*shm).svc_polls.load(Ordering::Relaxed) }.wrapping_sub(polls_at_post);
    let code = unsafe { (*shm).io_code };
    io_stats_record(started.elapsed(), polls, false, op, code);
    io_stall_clear();
    return BulkWait::Done;
  }
  let polls = unsafe { (*shm).svc_polls.load(Ordering::Relaxed) }.wrapping_sub(polls_at_post);
  io_stats_record(started.elapsed(), polls, true, op, 0);
  // Withdraw the abandoned request so a service thread that only wakes
  // later cannot answer it into the next, unrelated one.
  unsafe { (*shm).io_pending.store(false, Ordering::Release) };
  io_stall_mark(shm, polls_at_post);
  BulkWait::Timeout
}

/// Upper bound on the ranges one `IO_OP_READ_MULTI` request carries.  The
/// table itself would allow tens of thousands, but a chunk has to come back
/// well inside the liveness deadline, and a rescan hands us 512 at a time.
const MULTI_MAX_RANGES: usize = 4096;

/// First index (exclusive) of the ranges that fit one `io_data` request.
///
/// Sizing is exact — table plus every answer — so the probe never has to
/// reject a range for lack of room.  Always takes at least one range; a range
/// too large for the channel is handled by the caller with a single-range
/// read, which reports the size limit properly.
fn multi_chunk_end(ranges: &[(usize, usize)], start: usize) -> usize {
  let mut end = start;
  let mut bytes = shm_abi::io_multi::HDR_SZ;
  while end < ranges.len() && end - start < MULTI_MAX_RANGES {
    let next = bytes + shm_abi::io_multi::ENTRY_SZ + ranges[end].1;
    if next > IO_BUF_SZ {
      break;
    }
    bytes = next;
    end += 1;
  }
  if end == start { start + 1 } else { end }
}

/// Why a multi-range chunk published nothing.
enum MultiFail {
  /// The probe does not know `IO_OP_READ_MULTI` (a resident probe from an
  /// older build): serve the chunk range by range instead of failing the read.
  Unsupported,
  Fatal(Box<dyn std::error::Error>),
}

/// Serve one chunk of ranges with a single `IO_OP_READ_MULTI` round trip.
fn internal_read_multi_chunk(ranges: &[(usize, usize)], start: usize, end: usize) -> Result<Vec<Result<Vec<u8>, Box<dyn std::error::Error>>>, MultiFail> {
  let _life = SHM_LIFE_LOCK.read().map_err(|e| MultiFail::Fatal(format!("SHM_LIFE_LOCK read: {}", e).into()))?;
  let _op_guard = SHM_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
  let state = {
    let guard = SHM_STATE.lock().map_err(|e| MultiFail::Fatal(format!("SHM_STATE lock: {}", e).into()))?;
    *guard.as_ref().ok_or_else(|| MultiFail::Fatal("SHM_STATE not populated (not attached?)".into()))?
  };
  let shm = state.local_shm;

  let table: Vec<(u64, u32)> = ranges[start..end].iter().map(|&(a, l)| (a as u64, l as u32)).collect();
  if unsafe { shm_abi::io_multi::write_request(&mut (*shm).io_data, &table) } == 0 {
    return Err(MultiFail::Fatal(format!("internal_read_multi: {} ranges do not fit the channel", table.len()).into()));
  }

  let count = end - start;
  let timeout = std::time::Duration::from_millis(20 + (count / 512) as u64);
  if let BulkWait::Timeout = bulk_post_wait(shm, IO_OP_READ_MULTI, 0, 0, timeout) {
    return Err(MultiFail::Fatal(format!("internal_read_multi: bulk I/O timed out on a {} range chunk (target running?)", count).into()));
  }

  let io_code = unsafe { (*shm).io_code };
  if io_code == 22 {
    return Err(MultiFail::Unsupported);
  }
  if io_code != 0 {
    return Err(MultiFail::Fatal(format!("internal_read_multi: probe returned errno {}", io_code).into()));
  }

  let mut out = Vec::with_capacity(count);
  for (k, &(addr, len)) in ranges[start..end].iter().enumerate() {
    let (offset, code, copied) = unsafe { shm_abi::io_multi::read_result(&(*shm).io_data, k) };
    if code != 0 {
      out.push(Err(format!("internal_read_multi: probe returned errno {} @ {:#x}", code, addr).into()));
      continue;
    }
    let offset = offset as usize;
    let copied = copied as usize;
    if copied != len || offset < shm_abi::io_multi::table_end(count) || offset + copied > IO_BUF_SZ {
      out.push(Err(format!("internal_read_multi: malformed answer for @ {:#x} (offset {}, {} of {} bytes)", addr, offset, copied, len).into()));
      continue;
    }
    let data = unsafe { (&(*shm).io_data)[offset..offset + copied].to_vec() };
    out.push(Ok(data));
  }

  static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
  if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
    eprintln!("[dbg] internal_read_multi: batched read OK ({} ranges in one round trip)", count);
  }
  Ok(out)
}

/// Batched Internal read: several discontiguous ranges in one channel round
/// trip (`shm_abi::io_multi`), instead of one post/ack per address.
///
/// The single-range op costs a full round trip (~290 µs measured against a
/// frozen-or-running Wine target), so a 1.1 M-address rescan took 318 s.  The
/// same rescan here is a few thousand round trips at most: `ms` batches 512
/// addresses per call and the whole batch is one request.
///
/// A probe that predates the op answers EINVAL; the chunk then falls back to
/// single-range reads, so an already-resident probe keeps working (slower)
/// rather than failing.  Ranges longer than the channel are read one at a
/// time for the same reason.
fn internal_read_multi(pid: i32, ranges: &[(usize, usize)]) -> Vec<Result<Vec<u8>, Box<dyn std::error::Error>>> {
  let mut out = Vec::with_capacity(ranges.len());
  let mut legacy = false;
  let mut start = 0;

  while start < ranges.len() {
    if shm_abi::io_multi::table_end(1) + ranges[start].1 > IO_BUF_SZ {
      out.push(internal_read(pid, ranges[start].0, ranges[start].1));
      start += 1;
      continue;
    }

    let end = multi_chunk_end(ranges, start);
    if legacy {
      for &(a, l) in &ranges[start..end] {
        out.push(internal_read(pid, a, l));
      }
      start = end;
      continue;
    }

    match internal_read_multi_chunk(ranges, start, end) {
      Ok(mut chunk) => out.append(&mut chunk),
      Err(MultiFail::Unsupported) => {
        static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
          eprintln!(
            "[dbg] internal_read_multi: the resident probe predates IO_OP_READ_MULTI — falling back to one channel round trip per address (restart the target to load the current probe)"
          );
        }
        legacy = true;
        for &(a, l) in &ranges[start..end] {
          out.push(internal_read(pid, a, l));
        }
      }
      Err(MultiFail::Fatal(e)) => {
        let msg = e.to_string();
        for _ in start..end {
          out.push(Err(msg.clone().into()));
        }
      }
    }
    start = end;
  }

  out
}

/// Post a single-slot SHM request that carries no payload (mmap/munmap) and
/// wait for `io_done`.  Request fields: `io_addr` = hint (mmap) / address
/// (munmap), `io_len` = size.  Returns `(io_code, alloc_addr64)` where
/// `alloc_addr64` = (alloc_addr_hi << 32) | alloc_addr (0 on failure).  Same
/// lock order as `internal_write` (lifetime guard then op lock) and the same
/// no-SIGIO-poke wait: the service thread picks `io_pending` up on its loop.
/// One posted bulk-I/O op's reply, with the diagnostics the probe records.
///
/// `code` and `addr` are what the op is judged on.  `stage` and `raw` exist so
/// that a failure can say *why* rather than only *that*: the probe records how
/// far it got and what the syscall actually returned, and without them a
/// non-answer and a bad answer are the same value.
struct MemOpResult {
  code: u32,
  addr: u64,
  stage: u32,
  raw: u64,
}

impl MemOpResult {
  /// `None` when the op succeeded, otherwise a sentence naming which of the
  /// three genuinely different failures it was.  They need different fixes, so
  /// they must not collapse into a single "returned 0".
  fn failure(&self, what: &str) -> Option<String> {
    if self.code == 0 {
      return None;
    }
    Some(if self.code == IO_RESULT_POISON {
      format!(
        "{what}: the probe set io_done without writing a result (stage={}, raw={:#x}) — the bulk-I/O channel is dead, or the injected probe's ABI does not match this build (host speaks v{:#x})",
        self.stage, self.raw, INTERNAL_VERSION
      )
    } else if self.code == IO_ERR_NO_BASE {
      format!("{what}: the in-target mmap syscall returned {:#x}, which cannot be a mapping base (stage={})", self.raw, self.stage)
    } else {
      format!("{what}: probe returned errno {}", self.code)
    })
  }
}

fn internal_mem_op(op: u32, io_addr: u64, io_len: u64) -> Result<MemOpResult, Box<dyn std::error::Error>> {
  let _life = SHM_LIFE_LOCK.read().map_err(|e| format!("SHM_LIFE_LOCK read: {}", e))?;
  let _op_guard = SHM_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
  let state = {
    let guard = SHM_STATE.lock().map_err(|e| format!("SHM_STATE lock: {}", e))?;
    *guard.as_ref().ok_or("SHM_STATE not populated (not attached?)")?
  };
  let shm = state.local_shm;

  unsafe {
    (*shm).io_magic = IO_MAGIC;
    (*shm).io_seq = (*shm).io_seq.wrapping_add(1);
    (*shm).io_op = op;
    // Poison, not zero.  Zero-init made "the probe never answered" byte-for-byte
    // identical to "the probe answered 0", and since a real `mmap` can never
    // return 0, the ambiguous case was the only case that ever showed up.
    (*shm).io_code = IO_RESULT_POISON;
    (*shm).io_addr = io_addr;
    (*shm).io_len = io_len;
    (*shm).alloc_addr = IO_RESULT_POISON;
    (*shm).alloc_addr_hi = IO_RESULT_POISON;
    (*shm).io_mmap_stage = MMAP_STAGE_UNREACHED;
    (*shm).io_mmap_raw_lo = IO_RESULT_POISON;
    (*shm).io_mmap_raw_hi = IO_RESULT_POISON;
    (*shm).io_done.store(false, Ordering::Release);
    (*shm).io_pending.store(true, Ordering::Release);
  }

  let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
  loop {
    std::thread::sleep(std::time::Duration::from_micros(20));
    if unsafe { (*shm).io_done.load(Ordering::Acquire) } {
      break;
    }
    if std::time::Instant::now() >= deadline {
      return Err("internal_mem_op: bulk I/O timed out (target not servicing SIGIO)".into());
    }
  }

  let io_code = unsafe { (*shm).io_code };
  let lo = unsafe { (*shm).alloc_addr };
  let hi = unsafe { (*shm).alloc_addr_hi };
  let stage = unsafe { (*shm).io_mmap_stage };
  let raw = unsafe { (*shm).io_mmap_raw_lo };
  let raw_hi = unsafe { (*shm).io_mmap_raw_hi };
  Ok(MemOpResult {
    code: io_code,
    addr: ((hi as u64) << 32) | lo as u64,
    stage,
    raw: ((raw_hi as u64) << 32) | raw as u64,
  })
}

/// How long one `IO_OP_TERMINATE` post waits for the probe's acknowledgement
/// before it is posted again.  The service loop polls the slot every 200 µs, so
/// a live channel acknowledges in the first window; the window only exists so a
/// request posted while the loop is inside another round is re-published.
#[cfg(target_os = "linux")]
const TERMINATE_ACK_WINDOW: std::time::Duration = std::time::Duration::from_millis(150);

/// Total budget for one terminate, reposts included.  Exceeding it means the
/// service thread is not running its loop at all (wedged, parked, or gone), so
/// the request cannot be delivered by this channel and the caller has to report
/// the target as still alive rather than pretend it ended.
#[cfg(target_os = "linux")]
const TERMINATE_BUDGET: std::time::Duration = std::time::Duration::from_secs(2);

/// Post `IO_OP_TERMINATE` and wait for the probe to acknowledge it.
///
/// The acknowledgement proves delivery: the probe stores `io_done` *before* it
/// makes the in-target `exit_group`, so `Ok` means the target is executing its
/// own exit (the process's disappearance is the outcome, observed by the
/// caller).  A request that is never acknowledged is reported with the service
/// loop's poll counter and stage, which is the only evidence of *why* it was not
/// picked up.  Shares the single-flight channel guards with `internal_mem_op`
/// so a concurrent read or write cannot interleave a second request into the
/// same slot.
#[cfg(target_os = "linux")]
fn internal_terminate() -> Result<(), Box<dyn std::error::Error>> {
  let _life = SHM_LIFE_LOCK.read().map_err(|e| format!("SHM_LIFE_LOCK read: {}", e))?;
  let _op_guard = SHM_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
  let state = {
    let guard = SHM_STATE.lock().map_err(|e| format!("SHM_STATE lock: {}", e))?;
    *guard.as_ref().ok_or("SHM_STATE not populated (not attached?)")?
  };
  let shm = state.local_shm;

  let polls_at_post = unsafe { (*shm).svc_polls.load(Ordering::Relaxed) };
  let deadline = std::time::Instant::now() + TERMINATE_BUDGET;
  loop {
    unsafe {
      (*shm).io_magic = IO_MAGIC;
      (*shm).io_seq = (*shm).io_seq.wrapping_add(1);
      (*shm).io_op = IO_OP_TERMINATE;
      (*shm).io_code = 0;
      (*shm).io_addr = 0;
      (*shm).io_len = 0;
      (*shm).io_done.store(false, Ordering::Release);
      (*shm).io_pending.store(true, Ordering::Release);
    }
    let window = std::time::Instant::now() + TERMINATE_ACK_WINDOW;
    loop {
      std::thread::sleep(std::time::Duration::from_micros(20));
      if unsafe { (*shm).io_done.load(Ordering::Acquire) } {
        return Ok(());
      }
      if std::time::Instant::now() >= window {
        break;
      }
    }
    if std::time::Instant::now() >= deadline {
      break;
    }
  }

  // Deliberately left posted: a service thread that only wakes up later must
  // still honour the terminate.
  let polls_now = unsafe { (*shm).svc_polls.load(Ordering::Relaxed) };
  let stage = unsafe { (*shm).svc_stage.load(Ordering::Relaxed) };
  let phase = unsafe { (*shm).fault_phase };
  let service_tid = unsafe { (*shm).service_tid };
  Err(
    format!(
      "the probe did not acknowledge the terminate within {:.1}s, so the target is still running (service thread {} polled {} times, svc_stage={}, fault_phase={})",
      TERMINATE_BUDGET.as_secs_f64(),
      if service_tid == 0 { "(unknown tid)".to_string() } else { format!("tid={}", service_tid) },
      polls_now.wrapping_sub(polls_at_post),
      stage,
      phase
    )
    .into(),
  )
}

#[cfg(target_os = "linux")]
fn internal_write(pid: i32, addr: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  // Hold the lifetime guard for the ENTIRE operation (see internal_read).
  let _life = SHM_LIFE_LOCK.read().map_err(|e| format!("SHM_LIFE_LOCK read: {}", e))?;

  // Single-flight the shared SHM channel (see SHM_OP_LOCK); same acquisition
  // order as internal_read (lifetime guard, then op lock).
  let _op_guard = SHM_OP_LOCK.lock().unwrap_or_else(|e| e.into_inner());

  if bytes.len() > IO_BUF_SZ {
    return Err(format!("internal_write: len {} exceeds IO_BUF_SZ {}", bytes.len(), IO_BUF_SZ).into());
  }
  let state = {
    let guard = SHM_STATE.lock().map_err(|e| format!("SHM_STATE lock: {}", e))?;
    *guard.as_ref().ok_or("SHM_STATE not populated (not attached?)")?
  };
  let shm = state.local_shm;

  // ── Build request directly in the shared SHM ───────────────────────────
  unsafe {
    (*shm).io_magic = IO_MAGIC;
    (*shm).io_seq = (*shm).io_seq.wrapping_add(1);
    (*shm).io_op = IO_OP_WRITE;
    (*shm).io_code = 0;
    (*shm).io_addr = addr as u64;
    (*shm).io_len = bytes.len() as u64;
    let data_off = std::mem::offset_of!(SharedMem, io_data);
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), (shm as *mut u8).add(data_off), bytes.len());
    (*shm).io_done.store(false, Ordering::Release);
    (*shm).io_pending.store(true, Ordering::Release);
  }

  // No SIGIO poke: the service thread picks io_pending up on its own loop.
  // Poll io_done on the shared page.
  let started = std::time::Instant::now();
  if !io_wait_done(shm, started + std::time::Duration::from_millis(2000)) {
    static LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !LOGGED.swap(true, std::sync::atomic::Ordering::Relaxed) {
      eprintln!(
        "[dbg] internal_write: bulk I/O TIMED OUT (pid={}, addr={:#x}, len={}) — target not servicing SIGIO",
        pid,
        addr,
        bytes.len()
      );
    }
    return Err("internal_write: bulk I/O timed out (target running?)".into());
  }

  let io_code = unsafe { (*shm).io_code };
  if io_code != 0 {
    // EFAULT: the target page is mapped but read-only (code/text, read-only
    // data).  Re-post as an in-target mprotect-write (lift → copy → restore),
    // keeping every syscall inside the target.  No host-side ptrace/pvm.
    if io_code == 14 && !bytes.is_empty() {
      return retry_mprotect_write_provider(shm, addr);
    }
    return Err(format!("internal_write: probe returned errno {}", io_code).into());
  }
  Ok(())
}

/// Warn but allow a code-page (PROT_EXEC) patch regardless of freeze state.
/// The probe's mprotect-write already saves the current protection, lifts the
/// covered pages to writable, copies, and restores — so the write itself is
/// safe for the page's contents.  Pausing is a best-effort hazard reduction,
/// not a precondition: writing asm while the target runs is supported.
/// Data pages (no PROT_EXEC) need no freeze and are unaffected.
#[cfg(target_os = "linux")]
fn guard_parked_for_exec_patch(shm: *mut SharedMem, addr: usize, prot: u32) -> Result<(), Box<dyn std::error::Error>> {
  if (prot & 4) == 0 {
    // no PROT_EXEC — not a code page; the plain write path covers data.
    return Ok(());
  }
  let shared = unsafe { &*shm };
  let expected = shared.parked_expected;
  let parked = shared.parked_count.load(Ordering::Acquire);
  if expected == 0 || expected == 0xfeed_f001 {
    eprintln!(
      "[dbg] guard_parked_for_exec_patch: codepage patch @{:#x} while target not paused — proceeding; probe saves/restores protection",
      addr
    );
  } else if parked < expected {
    eprintln!(
      "[dbg] guard_parked_for_exec_patch: codepage patch @{:#x} at partial freeze (parked {parked}/{expected}) — proceeding; probe saves/restores protection",
      addr
    );
  }
  Ok(())
}

/// Re-post the failed write as an in-target mprotect-write (used by the
/// standalone `internal_write` provider; `io_addr/io_len/io_data` still hold
/// the original payload).  The probe lifts → copies → restores the pages
/// itself; the host resolves the region's prot bits only to fail fast on an
/// unmapped address and to decide whether an executable page is being patched,
/// and never writes them into the region.
#[cfg(target_os = "linux")]
fn retry_mprotect_write_provider(shm: *mut SharedMem, addr: usize) -> Result<(), Box<dyn std::error::Error>> {
  let prot = shm_region_prot_at(unsafe { &*shm }, addr)?;
  guard_parked_for_exec_patch(shm, addr, prot)?;
  unsafe {
    (*shm).io_op = IO_OP_MPROTECT_WRITE;
    (*shm).io_code = 0;
    (*shm).io_done.store(false, Ordering::Release);
    (*shm).io_pending.store(true, Ordering::Release);
  }
  let deadline = std::time::Instant::now() + std::time::Duration::from_millis(2000);
  loop {
    std::thread::sleep(std::time::Duration::from_micros(20));
    if unsafe { (*shm).io_done.load(Ordering::Acquire) } {
      break;
    }
    if std::time::Instant::now() >= deadline {
      return Err("internal_write: mprotect-write bulk I/O timed out".into());
    }
  }
  let io_code = unsafe { (*shm).io_code };
  if io_code != 0 {
    return Err(format!("internal_write: probe returned errno {}", io_code).into());
  }
  eprintln!("[dbg] internal_write: read-only target page @{:#x} — mprotect-write applied", addr);
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The bug this guards: a 32-bit page mask on a 64-bit module address. The
  /// low half of the address is not a nearby page, it is a hint tens of
  /// terabytes away, and mmap honours it -- handing back a cave no short jump
  /// can reach.
  #[test]
  fn near_hints_keep_the_targets_own_high_bits() {    let target = 0x6FFF_F7C8_0FB0u64;
    let hints = near_hints(target & PAGE_MASK);
    assert_eq!(hints[0], 0x6FFF_F7C8_0000, "the target's own page must lead");
    assert!(
      hints.iter().all(|h| *h > 0x0000_0000_F7C8_0000),
      "no hint may be the 32-bit truncation: {:?}",
      hints
    );
  }

  #[test]
  fn near_hints_are_page_aligned_in_range_and_unique() {
    let hints = near_hints(0x6FFF_F7C8_0000);
    assert!(hints.len() > 1, "a ladder implies more than one hint");
    for (i, hint) in hints.iter().enumerate() {
      assert_eq!(hint & !PAGE_MASK, 0, "hint {:#x} is not page aligned", hint);
      assert!(
        (NEAR_HINT_FLOOR..=NEAR_HINT_CEIL).contains(hint),
        "hint {:#x} is out of the usable range",
        hint
      );
      assert!(!hints[..i].contains(hint), "hint {:#x} repeated", hint);
    }
  }

  /// Outwards, not inwards: the first hint is the target itself and each later
  /// one is further from it than the last.
  #[test]
  fn near_hints_walk_away_from_the_target() {
    let target = 0x6FFF_F7C8_0000u64;
    let distances: Vec<u64> = near_hints(target).iter().map(|h| h.abs_diff(target)).collect();
    assert_eq!(distances[0], 0);
    assert!(
      distances.windows(2).all(|w| w[0] <= w[1]),
      "hints should get no closer as they are tried: {:?}",
      distances
    );
    assert!(
      near_hints(target).iter().any(|h| *h > target) && near_hints(target).iter().any(|h| *h < target),
      "the ladder must try both directions, or a target at the top of the map has nowhere to go"
    );
  }

  /// A target at either end of the address space must not underflow the ladder
  /// into a wrapped (huge) hint, and must not panic.
  #[test]
  fn near_hints_survive_the_ends_of_the_address_space() {
    for target in [0x1000u64, 0x1_0000, 0x7FFF_FFFF_F000, 0x7FFF_FFFF_FFFF_F000] {
      for hint in near_hints(target) {
        assert!(
          (NEAR_HINT_FLOOR..=NEAR_HINT_CEIL).contains(&hint),
          "target {:#x} produced out-of-range hint {:#x}",
          target,
          hint
        );
      }
    }
  }

  /// The acceptance window is the jump encoding's, not a guess: `E9 rel32` is a
  /// signed 32-bit displacement, and an allocation outside it cannot be the
  /// target of the short jump an injection script writes.
  #[test]
  fn near_reach_is_the_rel32_displacement() {
    assert_eq!(NEAR_REACH, 0x8000_0000);
    assert_eq!(i64::from(NEAR_REACH as i32), -(0x8000_0000i64));
  }

  /// A resident probe with the fields the scan decodes.
  #[cfg(target_os = "linux")]
  fn resident(addr: u64, version: u32, install_ok: u32, svc_stage: u32, service_tid: u32, injected_at: Option<std::time::SystemTime>) -> ResidentProbe {
    ResidentProbe { addr, version, install_ok, svc_stage, service_tid, injected_at }
  }

  /// Our own pid + a live tid, so `healthy`'s "/proc task exists" check has a
  /// thread that is definitely there to find.
  #[cfg(target_os = "linux")]
  fn self_and_live_tid() -> (i32, u32) {
    (std::process::id() as i32, unsafe { libc::syscall(libc::SYS_gettid) } as u32)
  }

  /// Adoptability is integrity, not liveness: a fully installed probe whose
  /// service thread exists is healthy even though it is not running right now
  /// (that is precisely the frozen-target case that used to be misread as a
  /// dead probe).  Every integrity cell missing flips it to corrupt, and a
  /// foreign ABI is never healthy.
  #[cfg(target_os = "linux")]
  #[test]
  fn probe_health_is_integrity_not_liveness() {
    let (pid, tid) = self_and_live_tid();
    let good = resident(0x1000, INTERNAL_VERSION, 1, 3, tid, None);
    assert!(good.healthy(pid), "installed probe with a live service thread is adoptable");

    let mut uninstalled = good;
    uninstalled.install_ok = 0;
    assert!(!uninstalled.healthy(pid), "a half-installed probe is corrupt");

    let mut no_service = good;
    no_service.svc_stage = 0;
    assert!(!no_service.healthy(pid), "a probe whose service thread never started is corrupt");

    let mut foreign = good;
    foreign.version = INTERNAL_VERSION.wrapping_add(1);
    assert!(!foreign.healthy(pid), "a foreign ABI is never adoptable");

    let mut gone = good;
    gone.service_tid = u32::MAX - 1;
    assert!(!gone.healthy(pid), "a probe whose service thread exited can never service I/O");
  }

  /// Ranking is "latest version, healthiest, newest injection": the UI's
  /// recommendation and `ResidentChoice::Auto` must agree, or the dialog would
  /// offer a probe that attach then refuses.
  #[cfg(target_os = "linux")]
  #[test]
  fn ranking_prefers_same_version_health_and_recency() {
    let (pid, tid) = self_and_live_tid();
    let now = std::time::SystemTime::now();
    let secs = |n: u64| now.checked_sub(std::time::Duration::from_secs(n));
    let older = resident(0x1000, INTERNAL_VERSION, 1, 3, tid, secs(600));
    let newer = resident(0x2000, INTERNAL_VERSION, 1, 3, tid, secs(5));
    let foreign = resident(0x3000, INTERNAL_VERSION.wrapping_add(1), 1, 3, tid, secs(0));
    let degraded = resident(0x4000, INTERNAL_VERSION, 0, 0, tid, secs(0));

    let ranked = rank_probes(vec![foreign, degraded, older, newer], pid);
    let order: Vec<u64> = ranked.iter().map(|p| p.addr).collect();
    assert_eq!(order, vec![0x2000, 0x1000, 0x4000, 0x3000]);
  }

  /// Every range is carried by exactly one chunk, chunks stay in caller order,
  /// and no chunk ever asks the channel for more bytes than it has.
  #[test]
  fn multi_chunks_cover_every_range_and_fit_the_channel() {
    let ranges: Vec<(usize, usize)> = (0..10_000).map(|i| (0x1000 * i, 4)).collect();
    let mut start = 0;
    let mut covered = 0;
    while start < ranges.len() {
      let end = multi_chunk_end(&ranges, start);
      assert!(end > start, "a chunk must always make progress");
      let table: Vec<(u64, u32)> = ranges[start..end].iter().map(|&(a, l)| (a as u64, l as u32)).collect();
      let bytes = shm_abi::io_multi::request_bytes(&table);
      assert!(bytes <= IO_BUF_SZ, "chunk {}..{} needs {} bytes, channel holds {}", start, end, bytes, IO_BUF_SZ);
      assert!(table.len() <= MULTI_MAX_RANGES);
      covered += end - start;
      start = end;
    }
    assert_eq!(covered, ranges.len(), "every range must be read exactly once");
  }

  /// A range larger than the whole channel still gets its own chunk, so the
  /// caller can hand it to the single-range read and get the size error
  /// instead of a silently short answer.
  #[test]
  fn a_range_too_big_for_the_channel_gets_its_own_chunk() {
    let ranges = [(0x1000usize, 8usize), (0x2000, IO_BUF_SZ)];
    assert_eq!(multi_chunk_end(&ranges, 0), 1);
    assert_eq!(multi_chunk_end(&ranges, 1), 2);
  }

  /// The stall latch: a timed-out channel fails fast for the cooldown, then
  /// lets exactly one request through to re-probe, and any success clears it.
  #[test]
  fn a_bulk_io_timeout_silences_the_channel_for_one_cooldown() {
    io_stall_clear();
    assert!(!io_stall_active(), "a cleared latch must not silence anything");
    io_stall_mark(std::ptr::null_mut(), 0);
    assert!(io_stall_active(), "the first request after a timeout is swallowed");
    std::thread::sleep(IO_STALL_COOLDOWN + std::time::Duration::from_millis(10));
    assert!(!io_stall_active(), "the window must expire so one real retry happens");
    assert!(!io_stall_active(), "an expired window stays clear until the next timeout");
    io_stall_mark(std::ptr::null_mut(), 0);
    io_stall_clear();
    assert!(!io_stall_active(), "a successful round trip must clear the latch");
  }

  #[test]
  fn tracing_requires_an_attached_target() {
    let mut dbg = InternalDbg::new();
    assert!(dbg.start_trace(TraceConfig::default()).is_err());
    assert!(dbg.run_trace_with_config(TraceConfig::default(), None, None).is_err());
  }

  #[test]
  fn resume_releases_only_a_spinning_handler() {
    assert!(spinner_awaiting_ack(2, 0));
    assert!(!spinner_awaiting_ack(2, 1));
    assert!(!spinner_awaiting_ack(1, 0));
    assert!(!spinner_awaiting_ack(3, 0));
    assert!(!spinner_awaiting_ack(0, 0));
  }

  fn sw_bp(id: u64) -> Breakpoint {
    Breakpoint {
      id,
      address: 0x1000 + id as usize,
      bp_type: BpType::Software,
      size: 1,
      condition: None,
      enabled: true,
      hit_count: 0,
      hit_tallies: std::collections::HashMap::new(),
      hw_condition: None,
      original_byte: 0,
      perf_fd: None,
      watchpoint: false,
      orphan: false,
      hits: Vec::new(),
    }
  }

  #[test]
  fn breakpoint_ids_are_never_recycled() {
    let mut dbg = InternalDbg::new();
    let first = dbg.place_sw_bp(0x1000).unwrap();
    dbg.set_breakpoints(Vec::new());
    let second = dbg.place_sw_bp(0x2000).unwrap();
    assert_ne!(first, second, "removing all breakpoints must not recycle ids");
    assert!(second > first);
  }

  #[test]
  fn imported_breakpoints_advance_the_id_source() {
    let mut dbg = InternalDbg::new();
    dbg.set_breakpoints(vec![sw_bp(10)]);
    assert_eq!(dbg.place_sw_bp(0x2000).unwrap(), 11);
  }
}
