//! Resident multi-threaded hardware-watchpoint machinery (Linux).
//!
//! Hardware debug registers (DR0–DR3/DR7) are per-thread on x86: a data
//! watchpoint only traps on the thread that actively executes the access.
//! To catch writes/reads from *any* thread of the target, the tracer must
//! program the same DR0–DR3/DR7 image into every live thread and keep those
//! threads ptrace-attached, so each DR fault surfaces as a SIGTRAP stop that
//! the tracer can classify, record and resume-with-RF locally — never
//! delivered into the target (delivering signals into the target is exactly
//! what the probe-based path can't do on Linux).
//!
//! This module is backend-agnostic: `StdDbg` (resident) and `InternalDbg`
//! both drive it.

use nix::sys::ptrace;
use nix::unistd::Pid;

const DR_OFFSET: usize = 848;
const DR7_SLOT: usize = 7;

/// All live thread ids of a process, read from /proc/pid/task.
pub fn enumerate_tids(pid: i32) -> Vec<i32> {
  std::fs::read_dir(format!("/proc/{pid}/task"))
    .map(|rd| {
      rd.filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str().map(|s| s.to_string()))
        .filter_map(|s| s.parse::<i32>().ok())
        .collect()
    })
    .unwrap_or_default()
}

/// Current kernel state letter of a thread (/proc/tid/stat), if readable.
fn state(tid: i32) -> Option<char> {
  let stat = std::fs::read_to_string(format!("/proc/{tid}/stat")).ok()?;
  let end = stat.rfind(')')?;
  stat[end + 1..].trim_start().chars().next()
}

/// True when the thread is in a ptrace-stop (kernel state `t`).
pub fn is_ptrace_stopped(tid: i32) -> bool {
  state(tid) == Some('t')
}

/// Outcome of waiting for a thread to reach a ptrace-stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopOutcome {
  /// Thread reached a reapable ptrace-stop (or was already in state `t`).
  Stopped,
  /// Thread exited while waiting — nothing left to stop.
  Exited,
  /// Thread remained running for the whole timeout.
  TimedOut,
}

/// Block until `tid` reports a ptrace stop event (reaping it via waitpid), up
/// to `timeout`.  This is the reliable way to bring an already-attached thread
/// to a ptrace-stop before PTRACE_DETACH / clearing its DRs — a fixed-sleep
/// heuristic cannot, and attaching a thread that is not demonstrably stopped
/// requires stopping (not detaching) it first.
pub fn wait_for_stop(tid: i32, timeout: std::time::Duration) -> StopOutcome {
  let deadline = std::time::Instant::now() + timeout;
  loop {
    // Always reap the stop event; a bare /proc state of `t` can be observed
    // before waitpid has the status ready, and returning without reaping
    // leaves a stale event that the pump would later misclassify.
    if let Some((r, status)) = waitpid_wnohang(tid) {
      if r == tid {
        if nix::libc::WIFSTOPPED(status) {
          return StopOutcome::Stopped;
        }
        if nix::libc::WIFEXITED(status) || nix::libc::WIFSIGNALED(status) {
          return StopOutcome::Exited;
        }
      }
    }
    if state(tid).is_none() {
      return StopOutcome::Exited;
    }
    if std::time::Instant::now() > deadline {
      return StopOutcome::TimedOut;
    }
    std::thread::sleep(std::time::Duration::from_millis(5));
  }
}

/// Read a thread's kernel state char from /proc/tid/stat (R, S, D, t, Z, ...).
pub fn proc_state_char(tid: i32) -> Option<char> {
  state(tid)
}

/// Read the /proc/tid/wchan (symbol/address the thread is blocked on) for
/// diagnosing threads that won't reach a ptrace-stop.
pub fn proc_wchan(tid: i32) -> String {
  std::fs::read_to_string(format!("/proc/{tid}/wchan")).unwrap_or_default().trim().to_string()
}

/// Read the /proc/tid/status `State:` line (includes the state char + detail).
pub fn proc_status_state(tid: i32) -> String {
  std::fs::read_to_string(format!("/proc/{tid}/status"))
    .unwrap_or_default()
    .lines()
    .find(|l| l.starts_with("State:"))
    .map(|l| l.trim().to_string())
    .unwrap_or_default()
}

/// si_code of the PTRACE_EVENT_STOP produced by PTRACE_INTERRUPT.  This lets
/// the event pump tell our own deliberate pauses apart from signal-delivery
/// stops (Wine's first-chance exceptions) that must be auto-continued.
pub const PTRACE_EVENT_STOP_CODE: i32 = (128 << 8) | 5;

/// Attach to a thread with `PTRACE_SEIZE` and bring it to an initial stop via
/// `PTRACE_INTERRUPT`.
///
/// Unlike `PTRACE_ATTACH`, SEIZE lets the tracer later stop the thread
/// individually with `PTRACE_INTERRUPT` — a per-thread stop that does NOT
/// require a whole-group-stop rendezvous.  SIGSTOP is always a group-stop, so
/// when another thread of the process is in an uninterruptible state the group
/// never completes and NO worker ever reaches `t`; SEIZE+INTERRUPT avoids that
/// entirely.  Options (TRACECLONE/TRACESYSGOOD) are set at seize time.
pub fn seize_and_wait(tid: i32) -> Result<bool, String> {
  let cpid = Pid::from_raw(tid);
  let opts = ptrace::Options::PTRACE_O_TRACECLONE | ptrace::Options::PTRACE_O_TRACESYSGOOD;
  if let Err(e) = ptrace::seize(cpid, opts) {
    return Err(format!("seize tid={tid} failed: {e}"));
  }
  interrupt_and_wait(tid, std::time::Duration::from_secs(3))
}

/// PTRACE_INTERRUPT a thread and reap its PTRACE_EVENT_STOP.  The stop is
/// reaped here so it cannot surface later as a spurious event in the pump.
pub fn interrupt_and_wait(tid: i32, timeout: std::time::Duration) -> Result<bool, String> {
  if let Err(e) = ptrace::interrupt(Pid::from_raw(tid)) {
    return Err(format!("interrupt tid={tid} failed: {e}"));
  }
  match wait_for_stop(tid, timeout) {
    StopOutcome::Stopped => Ok(true),
    StopOutcome::Exited => Ok(false),
    StopOutcome::TimedOut => Err(format!("interrupt tid={tid}: timed out waiting for stop")),
  }
}

/// Issue `PTRACE_INTERRUPT` to one thread: it stops individually (a
/// PTRACE_EVENT_STOP) without any group-stop rendezvous, so a sibling thread in
/// an uninterruptible state cannot block it.  Requires the thread be SEIZEd.
pub fn interrupt_tid(tid: i32) -> Result<(), String> {
  ptrace::interrupt(Pid::from_raw(tid)).map_err(|e| format!("PTRACE_INTERRUPT tid={tid} failed: {e}"))
}

/// Continue a stopped thread, delivering `signal` to it.  Used for
/// signal-delivery stops (e.g. Wine's first-chance exceptions) so the target
/// keeps running instead of parking at the first exception.
pub fn cont_with_signal(tid: i32, signal: i32) -> Result<(), String> {
  let rc = unsafe { nix::libc::ptrace(nix::libc::PTRACE_CONT, tid, std::ptr::null_mut::<nix::libc::c_void>(), signal as *mut nix::libc::c_void) };
  if rc == -1 { Err(format!("PTRACE_CONT tid={tid} signal={signal} failed: {}", std::io::Error::last_os_error())) } else { Ok(()) }
}

pub fn cont_if_stopped(tid: i32) -> Result<(), nix::errno::Errno> {
  if !is_ptrace_stopped(tid) {
    return Ok(());
  }
  match ptrace::cont(Pid::from_raw(tid), None) {
    Ok(()) => Ok(()),
    Err(nix::errno::Errno::ESRCH) => Ok(()),
    Err(e) => Err(e),
  }
}

/// Set trace options on an already-attached (or clone-reported) tracee so
/// syscall-stops are distinguishable and thread clones report as events.
pub fn set_options(tid: i32) -> Result<(), String> {
  ptrace::setoptions(
    Pid::from_raw(tid),
    ptrace::Options::PTRACE_O_TRACESYSGOOD | ptrace::Options::PTRACE_O_TRACECLONE,
  )
  .map_err(|e| format!("setoptions tid={tid} failed: {e}"))
}

/// `waitpid(tid, WUNTRACED | WCONTINUED | WNOHANG | __WALL)`.
pub fn waitpid_wnohang(tid: i32) -> Option<(i32, i32)> {
  let mut status: i32 = 0;
  let ret = unsafe {
    nix::libc::waitpid(tid, &mut status, nix::libc::WUNTRACED | nix::libc::WCONTINUED | nix::libc::WNOHANG)
  };
  if ret > 0 { Some((ret as i32, status)) } else { None }
}

/// Program one thread's DR0–DR3 then DR7 (DR7 last re-arms the kernel's
/// perf-backed breakpoints from our addresses; a busted slot aborts the set).
pub fn program_drs(tid: i32, dr: [u64; 4], dr7: u64) -> Result<(), String> {
  for i in 0..4 {
    poke_debug_reg(tid, i, dr[i])?;
  }
  poke_debug_reg(tid, DR7_SLOT, dr7)
}

/// Zero one thread's debug registers (i.e. arms nothing).
pub fn clear_drs(tid: i32) -> Result<(), String> {
  for i in 0..4 {
    let _ = poke_debug_reg(tid, i, 0);
  }
  poke_debug_reg(tid, DR7_SLOT, 0)
}

fn poke_debug_reg(tid: i32, slot: usize, value: u64) -> Result<(), String> {
  let addr = (DR_OFFSET + slot * 8) as *mut nix::libc::c_void;
  let rc = unsafe { nix::libc::ptrace(nix::libc::PTRACE_POKEUSER, tid, addr, value as *mut nix::libc::c_void) };
  if rc != 0 {
    return Err(format!("ptrace POKEUSER tid={tid} dr{slot}=0x{value:x} failed: {}", std::io::Error::last_os_error()));
  }
  Ok(())
}

pub fn peek_debug_reg(tid: i32, slot: usize) -> Result<u64, String> {
  let addr = (DR_OFFSET + slot * 8) as *mut nix::libc::c_void;
  let rc = unsafe { nix::libc::ptrace(nix::libc::PTRACE_PEEKUSER, tid, addr, std::ptr::null_mut::<nix::libc::c_void>()) };
  if rc == -1 {
    return Err(format!("ptrace PEEKUSER tid={tid} dr{slot} failed: {}", std::io::Error::last_os_error()));
  }
  Ok(rc as u64)
}

/// Clear DR6 (the sticky status register) so a consumed trap doesn't re-arm.
/// DR0–DR3/DR7 are left untouched.
pub fn clear_dr6(tid: i32) -> Result<(), String> {
  poke_debug_reg(tid, 6, 0)
}

/// Resume a stopped thread without injecting a signal.
pub fn cont(tid: i32) {
  let _ = ptrace::cont(Pid::from_raw(tid), None);
}

pub fn single_step(tid: i32) -> Result<(), String> {
  single_step_with_signal(tid, 0)
}

pub fn single_step_with_signal(tid: i32, signal: i32) -> Result<(), String> {
  let rc = unsafe {
    nix::libc::ptrace(
      nix::libc::PTRACE_SINGLESTEP,
      tid as nix::libc::pid_t,
      std::ptr::null_mut::<nix::libc::c_void>(),
      signal as *mut nix::libc::c_void,
    )
  };
  if rc == -1 {
    Err(format!("PTRACE_SINGLESTEP tid={tid} signal={signal} failed: {}", std::io::Error::last_os_error()))
  } else {
    Ok(())
  }
}

/// Detach a previously attached thread.
pub fn detach(tid: i32) {
  let _ = ptrace::detach(Pid::from_raw(tid), None);
}

/// `si_code` of a stopped thread's most recent event (via PTRACE_GETSIGINFO).
pub fn siginfo_code(tid: i32) -> Option<i32> {
  ptrace::getsiginfo(Pid::from_raw(tid)).ok().map(|i| i.si_code)
}

/// Child tid produced by a PTRACE_EVENT_CLONE/VFORK/FORK stop.
pub fn event_msg(tid: i32) -> Option<u64> {
  let mut msg: u64 = 0;
  let rc = unsafe {
    nix::libc::ptrace(
      nix::libc::PTRACE_GETEVENTMSG,
      tid,
      std::ptr::null_mut::<nix::libc::c_void>(),
      &mut msg as *mut u64 as *mut nix::libc::c_void,
    )
  };
  if rc != 0 { None } else { Some(msg) }
}

/// Signal-stop code for a PTRACE_EVENT_CLONE stop.
pub const EVENT_CLONE_STOP_CODE: i32 = (nix::libc::PTRACE_EVENT_CLONE << 8) | nix::libc::SIGTRAP;

/// Read a thread's general registers (compat-aware: on a 32-bit target the
/// kernel sign-extends the low 32 bits of EIP/ESP/etc. into the fields).
pub fn read_regs(tid: i32) -> Result<nix::libc::user_regs_struct, String> {
  ptrace::getregs(Pid::from_raw(tid)).map_err(|e| format!("getregs tid={tid} failed: {e}"))
}

/// Read a thread's FPU/SSE state (XSAVE first, legacy fxstate fallback) while
/// it is ptrace-stopped.
pub fn read_fpu(tid: i32) -> Result<crate::FpuState, String> {
  crate::fpu::read_fpu_state(tid).map_err(|e| format!("read_fpu tid={tid} failed: {e}"))
}

/// Set a thread's registers (used to set RFLAGS.RF so the watched access
/// completes exactly once).
pub fn write_regs(tid: i32, regs: nix::libc::user_regs_struct) -> Result<(), String> {
  ptrace::setregs(Pid::from_raw(tid), regs).map_err(|e| format!("setregs tid={tid} failed: {e}"))
}

pub fn cont_signal(tid: i32, signal: i32) {
  unsafe {
    nix::libc::ptrace(
      nix::libc::PTRACE_CONT,
      tid as nix::libc::pid_t,
      std::ptr::null_mut::<nix::libc::c_void>(),
      signal as *mut nix::libc::c_void,
    );
  }
}

pub fn read_debug_registers(tid: i32) -> Result<[u64; 8], String> {
  let mut regs = [0u64; 8];
  for slot in [0, 1, 2, 3, 6, 7] {
    regs[slot] = peek_debug_reg(tid, slot)?;
  }
  Ok(regs)
}

pub fn write_debug_registers(tid: i32, regs: &[u64; 8]) -> Result<(), String> {
  for slot in [0, 1, 2, 3, 6, 7] {
    poke_debug_reg(tid, slot, regs[slot])?;
  }
  Ok(())
}