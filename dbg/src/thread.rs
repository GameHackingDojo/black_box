use std::time::Duration;

use crossbeam::channel::{Receiver, Sender, TryRecvError};

use crate::os::Accessor;
use crate::trace::{TraceConfig, TraceEntry};
use crate::{Breakpoint, DebugEvent, DisasmSyntax, DisassembledInstr, FpuState, HexFormat, HexLine, HexViewType, HookInfo, HookLookup, HwCondition, ProcessStatus, ProbeDiagnostic, Registers, WatchpointHit};

/// Unwind‑safe wrapper so we can send a reply even when the inner operation panics.
fn with_panic_reply<T: Send + 'static>(tx: Sender<Result<T, String>>, f: impl FnOnce() -> Result<T, Box<dyn std::error::Error>>) {
  let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || f())) {
    Ok(Ok(val)) => Ok(val),
    Ok(Err(e)) => Err(e.to_string()),
    Err(panic) => {
      let msg = if let Some(s) = panic.downcast_ref::<&str>() {
        format!("[dbg_thread] panicked: {s}")
      } else if let Some(s) = panic.downcast_ref::<String>() {
        format!("[dbg_thread] panicked: {s}")
      } else {
        "[dbg_thread] panicked (unknown)".into()
      };
      eprintln!("{msg}");
      Err(msg)
    }
  };
  let _ = tx.send(result);
}

// ---------------------------------------------------------------------------
// Command / reply channels
// ---------------------------------------------------------------------------

type CmdResult<T> = Result<T, String>;

/// Commands sent to the debugger thread.
pub enum DbgCmd {
  /// Attach to a pid. The debugger thread calls `PTRACE_ATTACH` and
  /// blocking `waitpid` so that *it* becomes the tracer, not the caller.
  Attach(i32, Sender<CmdResult<()>>),
  Resume(Sender<CmdResult<()>>),
  Pause(Sender<CmdResult<()>>),
  /// End the debugee, per the active operation mode (see `Accessor::terminate`).
  Terminate(Sender<CmdResult<()>>),
  StepIn(Sender<CmdResult<DebugEvent>>),
  StepOver(Sender<CmdResult<DebugEvent>>),
  StepOut(Sender<CmdResult<DebugEvent>>),
  PlaceBp(usize, Sender<CmdResult<u64>>),
  RemoveBp(u64, Sender<CmdResult<()>>),
  EnableBp(u64, Sender<CmdResult<()>>),
  DisableBp(u64, Sender<CmdResult<()>>),
  PlaceHwBp(usize, u8, HwCondition, Sender<CmdResult<u64>>),
  PlaceHwWp(usize, u8, HwCondition, Sender<CmdResult<u64>>),
  PlaceHwPb(usize, HwCondition, u64, Sender<CmdResult<u64>>),
  /// Captured hits of one watchpoint, optionally clearing them as they are
  /// taken.  Chain discovery polls this instead of consuming `DebugEvent`s,
  /// because the backends auto-continue watchpoint traps.
  WatchpointHits(u64, bool, Sender<CmdResult<Vec<WatchpointHit>>>),
  GetRegs(Sender<CmdResult<Registers>>),
  SetRegs(Registers, Sender<CmdResult<()>>),
  SetRip(u64, Sender<CmdResult<u64>>),
  FpuState(Sender<CmdResult<FpuState>>),
  /// The address the *target* mapped the shared-memory region at.
  ///
  /// Not the same number as the host's own mapping of the same region: the two
  /// share the memfd, so they share the bytes, but each has its own virtual
  /// address for them.  Anything the host hands the target as a pointer has to
  /// be translated into this one first.
  TargetShmAddr(Sender<CmdResult<u64>>),
  ReadMemory(usize, usize, Sender<CmdResult<Vec<u8>>>),
  WriteMemory(usize, Vec<u8>, Sender<CmdResult<()>>),
  Disassemble(u64, usize, Sender<CmdResult<Vec<DisassembledInstr>>>),
  HexDump(u64, usize, HexFormat, HexViewType, Sender<CmdResult<Vec<HexLine>>>),
  Assemble(String, u64, Sender<CmdResult<Vec<u8>>>),
  Allocate(usize, Sender<CmdResult<u64>>),
  AllocateNear(usize, u64, Sender<CmdResult<u64>>),
  Deallocate(u64, usize, Sender<CmdResult<()>>),
  FreeAllocation(usize, Sender<CmdResult<()>>),
  FreeAll(Sender<CmdResult<()>>),
  Allocations(Sender<Vec<(u64, usize)>>),
  PlaceHook(HookInfo, Sender<CmdResult<()>>),
  RemoveHook(HookLookup, Sender<CmdResult<()>>),
  EnableHook(HookLookup, Sender<CmdResult<()>>),
  DisableHook(HookLookup, Sender<CmdResult<()>>),
  GetHook(HookLookup, Sender<CmdResult<Option<HookInfo>>>),
  Hooks(Sender<Vec<HookInfo>>),
  Status(Sender<CmdResult<ProcessStatus>>),
  /// Derived live target state (SHM memfd + /proc), for pollers that want
  /// ground truth rather than the cached API-outcome status.
  GroundTruth(Sender<CmdResult<crate::GroundTruth>>),
  SetSyntax(DisasmSyntax, Sender<CmdResult<()>>),
  GetBreakpoints(Sender<CmdResult<Vec<Breakpoint>>>),
  /// Lower every breakpoint's enabled flag locally at target death.  No target
  /// I/O: the debugger thread's list must not stay armed for a later attach.
  DisableAllBreakpoints(Sender<CmdResult<()>>),
  /// Replace the internal backend (e.g. after attaching to a new process).
  SetDbg(Accessor),
  /// Take the internal backend out (e.g. on detach).
  TakeDbg(Sender<Accessor>),
  /// Start an instruction trace (non-blocking setup).
  StartTrace(TraceConfig, Sender<CmdResult<()>>),
  /// Run an instruction trace (blocking — runs the full trace loop).
  RunTrace(
    TraceConfig,
    Sender<CmdResult<Vec<TraceEntry>>>,
    Option<crossbeam::channel::Sender<Vec<TraceEntry>>>,
    Option<crossbeam::channel::Sender<String>>,
  ),
  /// Stop a running trace.
  StopTrace(Sender<CmdResult<Vec<TraceEntry>>>),
  TakeProbeDiagnostics(Sender<Vec<ProbeDiagnostic>>),
  Stop,
}

/// Handle held by the worker thread to send commands to the debugger thread.
///
/// Events are delivered through a separate [`Receiver<DebugEvent>`] stored
/// in [`AppState`] so that cloning the handle for [`Host::with_handle`]
/// does not race on event delivery.
#[derive(Clone)]
pub struct DbgHandle {
  cmd_tx: Sender<DbgCmd>,
}

impl DbgHandle {
  pub fn new(cmd_tx: Sender<DbgCmd>) -> Self { Self { cmd_tx } }

  // ── Commands ────────────────────────────────────────────────────────

  pub fn resume(&self) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Resume(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn pause(&self) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Pause(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  /// End the debugee.  The debugger thread routes this to the active backend's
  /// own terminate (host `kill` for Std, an in-target `exit_group` for
  /// Internal), so no caller has to know which mode is in force.
  pub fn terminate(&self) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Terminate(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn step_in(&self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::StepIn(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn step_over(&self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::StepOver(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn step_out(&self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::StepOut(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn place_bp(&self, address: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::PlaceBp(address, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn remove_bp(&self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::RemoveBp(id, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn enable_bp(&self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::EnableBp(id, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn disable_bp(&self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::DisableBp(id, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn place_hw_bp(&self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::PlaceHwBp(address, size, condition, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn place_hw_wp(&self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::PlaceHwWp(address, size, condition, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn place_hw_pb(&self, address: usize, condition: HwCondition, count: u64) -> Result<u64, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::PlaceHwPb(address, condition, count, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  /// Hits captured for watchpoint `id`.  With `clear`, the caller takes them:
  /// the debugger thread empties the FIFO before replying, so every trap is
  /// reported exactly once across successive polls.
  pub fn watchpoint_hits(&self, id: u64, clear: bool) -> Result<Vec<WatchpointHit>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::WatchpointHits(id, clear, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn registers(&self) -> Result<Registers, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::GetRegs(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn set_registers(&self, regs: &Registers) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::SetRegs(regs.clone(), tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn set_rip(&self, address: u64) -> Result<u64, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::SetRip(address, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn fpu_state(&self) -> Result<FpuState, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::FpuState(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  /// Where the *target* mapped the shared-memory region.
  ///
  /// The host has its own mapping of the same memfd, and the two are different
  /// addresses, so an overlay injected into the target has to be handed this one
  /// — a pointer built from the host's mapping would land somewhere else
  /// entirely, in the target's address space, at whatever happens to live there.
  pub fn target_shm_addr(&self) -> Result<u64, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self
      .cmd_tx
      .send(DbgCmd::TargetShmAddr(tx))
      .map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn read_memory(&self, address: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::ReadMemory(address, len, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn write_memory(&self, address: usize, bytes: Vec<u8>) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::WriteMemory(address, bytes, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv_timeout(Duration::from_secs(15)).map_err(|e| format!("debugger reply timeout (write_memory 0x{address:x}): {e}"))?.map_err(|e| e.into())
  }

  pub fn disassemble(&self, address: u64, count: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Disassemble(address, count, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn hex_dump(&self, address: u64, length: usize, format: HexFormat, view: HexViewType) -> Result<Vec<HexLine>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::HexDump(address, length, format, view, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn allocate(&self, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
    eprintln!("[DbgHandle] allocate(size={}) — sending cmd", size);
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Allocate(size, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    eprintln!("[DbgHandle] allocate(size={}) — waiting for reply", size);
    let result = rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into());
    eprintln!(
      "[DbgHandle] allocate(size={}) — got reply: {:?}",
      size,
      result.as_ref().map(|a| format!("{:#x}", a))
    );
    result
  }

  pub fn allocate_near(&self, size: usize, target_addr: u64) -> Result<u64, Box<dyn std::error::Error>> {
    eprintln!("[DbgHandle] allocate_near(size={}, target={:#x}) — sending cmd", size, target_addr);
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::AllocateNear(size, target_addr, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    eprintln!("[DbgHandle] allocate_near(size={}, target={:#x}) — waiting for reply", size, target_addr);
    let result = rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into());
    eprintln!(
      "[DbgHandle] allocate_near(size={}, target={:#x}) — got reply: {:?}",
      size,
      target_addr,
      result.as_ref().map(|a| format!("{:#x}", a))
    );
    result
  }

  pub fn deallocate(&self, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
    eprintln!("[DbgHandle] deallocate(addr={:#x}, size={}) — sending cmd", address, size);
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Deallocate(address, size, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    eprintln!("[DbgHandle] deallocate(addr={:#x}) — waiting for reply", address);
    let result = rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into());
    eprintln!("[DbgHandle] deallocate(addr={:#x}) — got reply: {:?}", address, result);
    result
  }

  pub fn free_allocation(&self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::FreeAllocation(index, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn free_allocations(&self) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::FreeAll(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn allocations(&self) -> Result<Vec<(u64, usize)>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Allocations(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    Ok(rx.recv().map_err(|e| format!("debugger reply closed: {e}"))?)
  }

  pub fn place_hook(&self, info: HookInfo) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::PlaceHook(info, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn remove_hook(&self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::RemoveHook(lookup, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn enable_hook(&self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::EnableHook(lookup, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn disable_hook(&self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::DisableHook(lookup, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn get_hook(&self, lookup: HookLookup) -> Result<Option<HookInfo>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::GetHook(lookup, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn assemble(&self, code: &str, address: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Assemble(code.to_owned(), address, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn hooks(&self) -> Result<Vec<HookInfo>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Hooks(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    Ok(rx.recv().map_err(|e| format!("debugger reply closed: {e}"))?)
  }

  pub fn status(&self) -> Result<ProcessStatus, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Status(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  /// Derived live target state (SHM memfd + /proc), independent of
  /// pause()/resume() bookkeeping — the state the UI indicator should
  /// mirror.  Cheap: two /proc reads plus a few aligned loads from the
  /// shared mapping, on the debugger thread.
  pub fn ground_truth(&self) -> Result<crate::GroundTruth, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::GroundTruth(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn set_syntax(&self, syntax: DisasmSyntax) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::SetSyntax(syntax, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn breakpoints(&self) -> Result<Vec<Breakpoint>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::GetBreakpoints(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  /// Attach to a process.  The actual `PTRACE_ATTACH` + `waitpid` runs
  /// on the debugger thread so that *it* becomes the tracer.
  pub fn attach(&self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::Attach(pid, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn set_dbg(&self, dbg: Accessor) { let _ = self.cmd_tx.send(DbgCmd::SetDbg(dbg)); }

  pub fn start_trace(&self, config: TraceConfig) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::StartTrace(config, tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn run_trace(&self, config: TraceConfig, progress_tx: Option<crossbeam::channel::Sender<Vec<TraceEntry>>>, status_tx: Option<crossbeam::channel::Sender<String>>) -> Result<Vec<TraceEntry>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::RunTrace(config, tx, progress_tx, status_tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn stop_trace(&self) -> Result<Vec<TraceEntry>, Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::StopTrace(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv().map_err(|e| format!("debugger reply channel closed: {e}"))?.map_err(|e| e.into())
  }

  pub fn take_probe_diagnostics(&self) -> Vec<ProbeDiagnostic> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    if self.cmd_tx.send(DbgCmd::TakeProbeDiagnostics(tx)).is_err() {
      return Vec::new();
    }
    rx.recv_timeout(Duration::from_millis(10)).unwrap_or_default()
  }

  pub fn disable_all_breakpoints(&self) -> Result<(), Box<dyn std::error::Error>> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::DisableAllBreakpoints(tx)).map_err(|e| format!("debugger channel closed: {e}"))?;
    rx.recv_timeout(Duration::from_millis(100)).map_err(|e| format!("debugger reply timeout: {e}"))?.map_err(|e| e.into())
  }

  pub fn take_dbg(&self) -> Option<Accessor> {
    let (tx, rx) = crossbeam::channel::bounded(1);
    self.cmd_tx.send(DbgCmd::TakeDbg(tx)).ok()?;
    rx.recv().ok()
  }

  /// Stop the debugger thread.
  pub fn stop(&self) { let _ = self.cmd_tx.send(DbgCmd::Stop); }
}

// ---------------------------------------------------------------------------
// Debugger thread
// ---------------------------------------------------------------------------

/// Run the debugger event loop on the current thread.
///
/// Spawn this as a dedicated thread:
///
/// ```ignore
/// std::thread::spawn(move || run_debugger_thread(dbg, cmd_rx, event_tx));
/// ```
pub fn run_debugger_thread(mut dbg: Accessor, cmd_rx: Receiver<DbgCmd>, event_tx: Sender<DebugEvent>) {
  // Dedup latch: several threads can capture (a SIGTRAP handshake) while the
  // process is being observed, so the "event_ready" flag can flip more than
  // once before resume(). Forward only the FIRST ProcessStopped since the
  // process left the paused state; otherwise the UI receives duplicate stop
  // events and thinks the process stayed stuck. Reset whenever the process is
  // Running (a resume).
  let mut last_was_stop = false;
  'outer: loop {
    // Set when this pass actually handled events. A still-full queue means the
    // target is frozen waiting to be continued, so the idle sleep is skipped.
    let mut drained = false;
    // 1. Poll for ptrace events from the target.
    // Skip polling while a trace is active -- the trace owns the ptrace event
    // channel.
    if last_was_stop && dbg.status() != crate::ProcessStatus::Paused {
      last_was_stop = false;
    }
    for event in dbg.drain_pending_events() {
      if event_tx.send(event).is_err() {
        break 'outer;
      }
    }
    if dbg.is_attached() && !dbg.is_tracing() {
      // Drain everything already queued rather than taking one event per pass.
      // Windows keeps every thread of the debuggee frozen for as long as an
      // event stays uncontinued, so the old one-event-then-sleep-10ms pump
      // capped the target at roughly 100 events per second. A target raising
      // first-chance exceptions faster than that spent most of its life
      // stopped and ran at a visibly reduced speed. `try_wait_for_event`
      // returns as soon as an event carries UI meaning, so the drain cannot
      // live behind it. The bound keeps commands and the heartbeat reachable.
      for _ in 0..64 {
        match dbg.try_wait_for_event() {
          Ok(Some(event)) => {
            drained = true;
            let is_dead = matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. });
            if let DebugEvent::ProcessStopped { addr } = event {
              if last_was_stop {
                // Duplicate stop from a multi-thread pause -- suppress it.
                continue 'outer;
              }
              last_was_stop = true;
              let e = DebugEvent::ProcessStopped { addr };
              if event_tx.send(e).is_err() {
                break 'outer;
              }
            } else {
              if event_tx.send(event).is_err() {
                break 'outer;
              }
            }
            if is_dead {
              // Process exited; the worker will tell us to stop or set a new
              // Accessor.
              break;
            }
          }
          Ok(None) => break,
          Err(e) => {
            eprintln!("[dbg_thread] poll_event error: {e}");
            // Don't skip command processing -- the worker may have sent
            // TakeDbg or Stop that we need to handle even if the ptrace
            // event poll is wedged.
            std::thread::sleep(Duration::from_millis(200));
            break;
          }
        }
      }
    }

    // 2. Process pending commands from the worker thread.
    loop {
      match cmd_rx.try_recv() {
        Ok(cmd) => {
          if handle_cmd(&mut dbg, cmd) {
            break 'outer;
          }
        }
        Err(TryRecvError::Empty) => break,
        Err(TryRecvError::Disconnected) => {
          eprintln!("[dbg_thread] cmd channel disconnected, exiting");
          return;
        }
      }
    }

    // 3. Brief sleep to avoid busy-waiting. Except if no longer attached, sleep longer.
    if !dbg.is_attached() {
      std::thread::sleep(Duration::from_millis(200));
    } else {
      // Keep the target-side heartbeat alive so a probe handler spinning for
      // ack can distinguish a live debugger from a crashed one.
      dbg.pump_heartbeat();
      if drained {
        // The queue was still handing up events when the drain gave out, so
        // another one is probably pending right now and the target is frozen
        // until it is continued. Come straight back instead of idling 10ms.
        continue;
      }
      std::thread::sleep(Duration::from_millis(10));
    }
  }
}

fn handle_cmd(dbg: &mut Accessor, cmd: DbgCmd) -> bool {
  match cmd {
    DbgCmd::Attach(pid, tx) => {
      let _ = tx.send(dbg.attach(pid).map_err(|e| e.to_string()));
    }
    DbgCmd::Resume(tx) => {
      let _ = tx.send(dbg.resume().map_err(|e| e.to_string()));
    }
    DbgCmd::Pause(tx) => {
      let _ = tx.send(dbg.pause().map_err(|e| e.to_string()));
    }
    DbgCmd::Terminate(tx) => {
      let _ = tx.send(dbg.terminate().map_err(|e| e.to_string()));
    }
    DbgCmd::StepIn(tx) => {
      let _ = tx.send(dbg.step_in().map_err(|e| e.to_string()));
    }
    DbgCmd::StepOver(tx) => {
      let _ = tx.send(dbg.step_over().map_err(|e| e.to_string()));
    }
    DbgCmd::StepOut(tx) => {
      let _ = tx.send(dbg.step_out().map_err(|e| e.to_string()));
    }
    DbgCmd::PlaceBp(addr, tx) => {
      let _ = tx.send(dbg.place_bp(addr).map_err(|e| e.to_string()));
    }
    DbgCmd::RemoveBp(id, tx) => {
      let _ = tx.send(dbg.remove_bp(id).map_err(|e| e.to_string()));
    }
    DbgCmd::EnableBp(id, tx) => {
      let _ = tx.send(dbg.enable_bp(id).map_err(|e| e.to_string()));
    }
    DbgCmd::DisableBp(id, tx) => {
      let _ = tx.send(dbg.disable_bp(id).map_err(|e| e.to_string()));
    }
    DbgCmd::PlaceHwBp(addr, size, cond, tx) => {
      let _ = tx.send(dbg.place_hw_bp(addr, size, cond).map_err(|e| e.to_string()));
    }
    DbgCmd::PlaceHwWp(addr, size, cond, tx) => {
      let _ = tx.send(dbg.place_hw_wp(addr, size, cond).map_err(|e| e.to_string()));
    }
    DbgCmd::PlaceHwPb(addr, cond, count, tx) => {
      let _ = tx.send(dbg.place_hw_pb(addr, cond, count).map_err(|e| e.to_string()));
    }
    DbgCmd::WatchpointHits(id, clear, tx) => {
      let hits = dbg.breakpoints().iter().find(|b| b.id == id).map(|b| b.hits.clone()).unwrap_or_default();
      if clear && !hits.is_empty() {
        let mut bps = dbg.breakpoints().to_vec();
        if let Some(bp) = bps.iter_mut().find(|b| b.id == id) {
          bp.hits.clear();
        }
        dbg.set_breakpoints(bps);
      }
      let _ = tx.send(Ok(hits));
    }
    DbgCmd::GetRegs(tx) => {
      let _ = tx.send(dbg.registers().map_err(|e| e.to_string()));
    }
    DbgCmd::SetRegs(regs, tx) => {
      let _ = tx.send(dbg.set_registers(&regs).map_err(|e| e.to_string()));
    }
    DbgCmd::SetRip(addr, tx) => {
      let _ = tx.send(dbg.set_rip(addr).map_err(|e| e.to_string()));
    }
    DbgCmd::FpuState(tx) => {
      let _ = tx.send(dbg.fpu_state().map_err(|e| e.to_string()));
    }
    DbgCmd::TargetShmAddr(tx) => {
      let _ = tx.send(dbg.target_shm_addr().ok_or_else(|| "no target-side shared mapping (external or kernel backend)".to_string()));
    }
    DbgCmd::ReadMemory(addr, len, tx) => {
      let _ = tx.send(dbg.read_memory(addr, len).map_err(|e| e.to_string()));
    }
    DbgCmd::WriteMemory(addr, bytes, tx) => {
      eprintln!("[dbg_thread] WriteMemory addr=0x{addr:x} len={}", bytes.len());
      let _ = tx.send(dbg.write_bytes(addr, &bytes).map_err(|e| e.to_string()));
      eprintln!("[dbg_thread] WriteMemory done addr=0x{addr:x} len={}", bytes.len());
    }
    DbgCmd::Disassemble(addr, count, tx) => {
      let _ = tx.send(dbg.disassemble(addr, count).map_err(|e| e.to_string()));
    }
    DbgCmd::HexDump(addr, len, fmt, view, tx) => {
      let _ = tx.send(dbg.hex_dump(addr, len, fmt, view).map_err(|e| e.to_string()));
    }
    DbgCmd::Assemble(code, addr, tx) => {
      let _ = tx.send(dbg.assemble(&code, addr).map_err(|e| e.to_string()));
    }
    DbgCmd::Allocate(size, tx) => {
      eprintln!("[dbg_thread] Allocate(size={}) — entering", size);
      with_panic_reply(tx, || dbg.allocate(size));
      eprintln!("[dbg_thread] Allocate(size={}) — done", size);
    }
    DbgCmd::AllocateNear(size, target, tx) => {
      eprintln!("[dbg_thread] AllocateNear(size={}, target={:#x}) — entering", size, target);
      with_panic_reply(tx, || dbg.allocate_near(size, target));
      eprintln!("[dbg_thread] AllocateNear(size={}, target={:#x}) — done", size, target);
    }
    DbgCmd::Deallocate(addr, size, tx) => {
      eprintln!("[dbg_thread] Deallocate(addr={:#x}, size={}) — entering", addr, size);
      let result = dbg.deallocate(addr, size).map_err(|e| e.to_string());
      eprintln!("[dbg_thread] Deallocate(addr={:#x}) — result: {:?}", addr, result);
      let _ = tx.send(result);
      eprintln!("[dbg_thread] Deallocate(addr={:#x}) — reply sent", addr);
    }
    DbgCmd::FreeAllocation(idx, tx) => {
      let _ = tx.send(dbg.free_allocation(idx).map_err(|e| e.to_string()));
    }
    DbgCmd::FreeAll(tx) => {
      let _ = tx.send(dbg.free_allocations().map_err(|e| e.to_string()));
    }
    DbgCmd::Allocations(tx) => {
      let _ = tx.send(dbg.allocations().to_vec());
    }
    DbgCmd::PlaceHook(info, tx) => {
      let _ = tx.send(dbg.place_hook(info).map_err(|e| e.to_string()));
    }
    DbgCmd::RemoveHook(lookup, tx) => {
      let _ = tx.send(dbg.remove_hook(lookup).map_err(|e| e.to_string()));
    }
    DbgCmd::EnableHook(lookup, tx) => {
      let _ = tx.send(dbg.enable_hook(lookup).map_err(|e| e.to_string()));
    }
    DbgCmd::DisableHook(lookup, tx) => {
      let _ = tx.send(dbg.disable_hook(lookup).map_err(|e| e.to_string()));
    }
    DbgCmd::GetHook(lookup, tx) => {
      let _ = tx.send(Ok(dbg.get_hook(&lookup)));
    }
    DbgCmd::Hooks(tx) => {
      let _ = tx.send(dbg.hooks().to_vec());
    }
    DbgCmd::Status(tx) => {
      let _ = tx.send(Ok(dbg.status()));
    }
    DbgCmd::GroundTruth(tx) => {
      let _ = tx.send(Ok(dbg.ground_truth()));
    }
    DbgCmd::SetSyntax(syntax, tx) => {
      dbg.set_syntax(syntax);
      let _ = tx.send(Ok(()));
    }
    DbgCmd::GetBreakpoints(tx) => {
      let _ = tx.send(Ok(dbg.breakpoints().to_vec()));
    }
    DbgCmd::DisableAllBreakpoints(tx) => {
      dbg.disable_all_breakpoints();
      let _ = tx.send(Ok(()));
    }
    DbgCmd::SetDbg(new_dbg) => {
      *dbg = new_dbg;
    }
    DbgCmd::TakeDbg(tx) => {
      eprintln!("[dbg_thread] TakeDbg: detaching");
      let _ = dbg.detach();
      eprintln!("[dbg_thread] TakeDbg: taking dbg");
      let taken = std::mem::take(dbg);
      eprintln!("[dbg_thread] TakeDbg: sending back");
      let _ = tx.send(taken);
      eprintln!("[dbg_thread] TakeDbg: done");
    }
    DbgCmd::Stop => {
      // Break out of the event loop unconditionally, regardless of whether
      // every DbgHandle sender has been dropped.  The worker sends Stop right
      // after TakeDbg so a lingering handle clone can never hold the loop open
      // and wedge the worker's thread.join() forever.
      eprintln!("[dbg_thread] Stop: exiting loop");
      return true;
    }
    DbgCmd::StartTrace(config, tx) => {
      let _ = tx.send(dbg.start_trace(config).map_err(|e| e.to_string()));
    }
    DbgCmd::RunTrace(config, tx, progress_tx, status_tx) => {
      let _ = tx.send(dbg.run_trace_with_config(config, progress_tx, status_tx).map_err(|e| e.to_string()));
    }
    DbgCmd::StopTrace(tx) => {
      dbg.stop_trace_request();
      let entries = dbg.take_trace_entries();
      let _ = tx.send(Ok(entries));
    }
    DbgCmd::TakeProbeDiagnostics(tx) => {
      let _ = tx.send(dbg.take_probe_diagnostics());
    }
  }
  false
}
