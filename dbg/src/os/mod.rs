#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "linux")]
pub use self::linux::StdDbg;
#[cfg(target_os = "linux")]
pub use self::linux::{check_wine_pe_bitness, image_bitness, process_bitness, process_endianness};

#[cfg(target_os = "windows")]
pub mod windows;
#[cfg(target_os = "windows")]
pub use self::windows::StdDbg;
#[cfg(target_os = "windows")]
pub use self::windows::{image_bitness, process_bitness, process_endianness};

#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(target_os = "macos")]
pub use self::macos::StdDbg;
#[cfg(target_os = "macos")]
pub use self::macos::{image_bitness, process_bitness, process_endianness};

use iced_x86::{Decoder, DecoderOptions, Mnemonic};
use std::error::Error;

use crate::nav::NavPane;
use crate::trace::{TraceConfig, TraceEntry};
use crate::{BpType, Breakpoint, DebugEvent, DisasmSyntax, DisassembledInstr, FpuState, HexFormat, HexLine, HexViewType, HookInfo, HookLookup, HwCondition, MemoryEdit, ProcessStatus, ProbeDiagnostic, Registers};

// ── Operation mode (user-facing kind) ────────────────────────────────────
//
// The universal operation mode lives in `common::OperationMode` and selects how
// target access is performed (External/Internal/Kernel). `Accessor` (below) is
// the concrete per-mode handle constructed from it via `From<OperationMode>`.

pub use common::OperationMode;

// ── Accessor enum ─────────────────────────────────────────────────

pub enum Accessor {
  Std(StdDbg),
  Internal(crate::internal::InternalDbg),
  Kernel(crate::kernel::KernelDbg),
}

impl Default for Accessor {
  fn default() -> Self { Self::Std(StdDbg::default()) }
}

impl From<OperationMode> for Accessor {
  fn from(kind: OperationMode) -> Self {
    match kind {
      OperationMode::External => Self::Std(StdDbg::default()),
      OperationMode::Internal => Self::Internal(crate::internal::InternalDbg::new()),
      OperationMode::Kernel => Self::Kernel(crate::kernel::KernelDbg::new()),
    }
  }
}

const STEP_OUT_STACK_SLOTS: usize = 128;
const STEP_OUT_MAX_CALL_LEN: usize = 15;

fn pointer_size(bitness: u32) -> u64 {
  if bitness == 32 { 4 } else { 8 }
}

fn read_pointer<F>(address: u64, bitness: u32, read: &F) -> Option<u64>
where
  F: Fn(usize, usize) -> Result<Vec<u8>, Box<dyn Error>>,
{
  let width = pointer_size(bitness) as usize;
  let bytes = read(address as usize, width).ok()?;
  if bytes.len() != width { return None; }
  let mut raw = [0u8; 8];
  raw[..width].copy_from_slice(&bytes);
  Some(u64::from_le_bytes(raw))
}

fn call_ends_at(bytes: &[u8], bitness: u32, end: u64) -> bool {
  if bytes.is_empty() || bytes.len() > STEP_OUT_MAX_CALL_LEN { return false; }
  let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
  decoder.set_ip(end.wrapping_sub(bytes.len() as u64));
  if !decoder.can_decode() { return false; }
  let instr = decoder.decode();
  instr.mnemonic() == Mnemonic::Call && instr.ip().wrapping_add(instr.len() as u64) == end
}

fn is_call_return<F>(candidate: u64, bitness: u32, read: &F) -> bool
where
  F: Fn(usize, usize) -> Result<Vec<u8>, Box<dyn Error>>,
{
  if candidate == 0 { return false; }
  for len in 1..=STEP_OUT_MAX_CALL_LEN {
    if candidate < len as u64 { break; }
    let Ok(bytes) = read((candidate - len as u64) as usize, len) else { continue };
    if bytes.len() == len && call_ends_at(&bytes, bitness, candidate) { return true; }
  }
  false
}

fn resolve_return_address<F>(regs: &Registers, bitness: u32, read: &F) -> Result<u64, Box<dyn Error>>
where
  F: Fn(usize, usize) -> Result<Vec<u8>, Box<dyn Error>>,
{
  let width = pointer_size(bitness);
  let mask = if width == 4 { u32::MAX as u64 } else { u64::MAX };

  let frame = regs.rbp & mask;
  if frame != 0 {
    if let Some(candidate) = read_pointer((frame + width) & mask, bitness, read) {
      let candidate = candidate & mask;
      if is_call_return(candidate, bitness, read) { return Ok(candidate); }
    }
  }

  let stack = regs.rsp & mask;
  for slot in 0..STEP_OUT_STACK_SLOTS {
    let Some(candidate) = read_pointer((stack + slot as u64 * width) & mask, bitness, read) else { continue };
    let candidate = candidate & mask;
    if is_call_return(candidate, bitness, read) { return Ok(candidate); }
  }

  Err("could not determine the return address for step out".into())
}

impl Accessor {
  pub fn kind(&self) -> OperationMode {
    match self {
      Self::Std(_) => OperationMode::External,
      Self::Internal(_) => OperationMode::Internal,
      Self::Kernel(_) => OperationMode::Kernel,
    }
  }
  pub fn name(&self) -> &'static str {
    match self {
      Self::Std(_) => "External",
      Self::Internal(_) => "Internal",
      Self::Kernel(_) => "Kernel",
    }
  }

  pub fn pid(&self) -> Option<i32> {
    match self {
      Self::Std(d) => d.pid(),
      Self::Internal(d) => d.pid(),
      Self::Kernel(d) => d.pid(),
    }
  }
  pub fn is_attached(&self) -> bool {
    match self {
      Self::Std(d) => d.is_attached(),
      Self::Internal(d) => d.is_attached(),
      Self::Kernel(d) => d.is_attached(),
    }
  }
  pub fn status(&self) -> ProcessStatus {
    match self {
      Self::Std(d) => d.status(),
      Self::Internal(d) => d.status(),
      Self::Kernel(d) => d.status(),
    }
  }
  pub fn ground_truth(&self) -> crate::GroundTruth {
    match self {
      Self::Std(d) => d.ground_truth(),
      Self::Internal(d) => d.ground_truth(),
      Self::Kernel(d) => d.ground_truth(),
    }
  }
  pub fn bitness(&self) -> Option<u32> {
    match self {
      Self::Std(d) => d.bitness(),
      Self::Internal(d) => d.bitness(),
      Self::Kernel(d) => d.bitness(),
    }
  }
  pub fn resolved_bitness_for(&self, pid: i32, address: u64) -> Result<u32, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.resolved_bitness_for(pid, address),
      Self::Internal(d) => d.resolved_bitness_for(pid, address),
      Self::Kernel(_) => Ok(self.bitness().unwrap_or(64)),
    }
  }
  pub fn endianness(&self) -> common::Endian {
    match self {
      Self::Std(d) => d.endianness(),
      Self::Internal(d) => d.endianness(),
      Self::Kernel(d) => d.endianness(),
    }
  }
  pub fn breakpoints(&self) -> &[Breakpoint] {
    match self {
      Self::Std(d) => d.breakpoints(),
      Self::Internal(d) => d.breakpoints(),
      Self::Kernel(d) => d.breakpoints(),
    }
  }
  pub fn bp_list(&self) -> &[Breakpoint] {
    match self {
      Self::Std(d) => d.bp_list(),
      Self::Internal(d) => d.bp_list(),
      Self::Kernel(d) => d.bp_list(),
    }
  }
  pub fn drain_pending_events(&mut self) -> Vec<crate::DebugEvent> {
    match self {
      Self::Std(d) => d.drain_pending_events(),
      Self::Internal(d) => d.drain_pending_events(),
      Self::Kernel(d) => d.drain_pending_events(),
    }
  }
  pub fn set_syntax(&mut self, syntax: DisasmSyntax) {
    match self {
      Self::Std(d) => d.set_syntax(syntax),
      Self::Internal(d) => d.set_syntax(syntax),
      Self::Kernel(d) => d.set_syntax(syntax),
    }
  }
  pub fn syntax(&self) -> DisasmSyntax {
    match self {
      Self::Std(d) => d.syntax(),
      Self::Internal(d) => d.syntax(),
      Self::Kernel(d) => d.syntax(),
    }
  }
  pub fn sync_pid(&mut self, pid: Option<i32>) {
    match self {
      Self::Std(d) => d.sync_pid(pid),
      Self::Internal(d) => d.sync_pid(pid),
      Self::Kernel(d) => d.sync_pid(pid),
    }
  }
  pub fn sync_endianness(&mut self, endian: common::Endian) {
    match self {
      Self::Std(d) => d.sync_endianness(endian),
      Self::Internal(d) => d.sync_endianness(endian),
      Self::Kernel(d) => d.sync_endianness(endian),
    }
  }
  /// Declare what the next Internal-mode attach should do about probes already
  /// resident in the target.  No-op for the host-reading modes, which keep no
  /// resident probe.
  pub fn set_resident_choice(&mut self, choice: crate::internal::ResidentChoice) {
    match self {
      Self::Std(_) => {}
      Self::Internal(d) => d.set_resident_choice(choice),
      Self::Kernel(_) => {}
    }
  }
  pub fn pump_heartbeat(&mut self) {
    match self {
      Self::Std(_) => {}
      Self::Internal(d) => d.pump_heartbeat(),
      Self::Kernel(_) => {}
    }
  }
  /// Mode-routed memory-map listing.  Internal mode serves the probe-published
  /// SHM snapshot (host never reads `/proc/<pid>/maps`); Std/Kernel read the
  /// host view via `mm`.
  pub fn maps(&mut self, group: mm::MapsGroup) -> Result<std::collections::VecDeque<mm::MemoryMap>, std::io::Error> {
    match self {
      Self::Std(d) => {
        let pid = d.pid().ok_or(std::io::Error::new(std::io::ErrorKind::NotConnected, "not attached"))?;
        mm::maps(&common::Process::Unix(pid), group)
      }
      Self::Internal(d) => {
        // Route through `mm::maps` so identical to the scanner: the mode-routed
        // provider serves the probe-published SHM snapshot from any thread,
        // and `Self::Std`/`Self::Kernel` fall back to the host `/proc` view.
        let pid = d.pid().ok_or(std::io::Error::new(std::io::ErrorKind::NotConnected, "not attached"))?;
        mm::maps(&common::Process::Unix(pid), group)
      }
      Self::Kernel(d) => {
        let pid = d.pid().ok_or(std::io::Error::new(std::io::ErrorKind::NotConnected, "not attached"))?;
        mm::maps(&common::Process::Unix(pid), group)
      }
    }
  }
  /// On-demand probe-published maps refresh (Internal mode only; no-op for the
  /// host-read modes).
  pub fn refresh_maps(&mut self, timeout: std::time::Duration) -> Result<u32, Box<dyn std::error::Error>> {
    match self {
      Self::Std(_) => Err("refresh_maps not supported in Std mode".into()),
      Self::Internal(d) => {
        let pid = d.pid().ok_or("not attached")?;
        crate::internal::refresh_maps_provider(pid, timeout)
      }
      Self::Kernel(_) => Err("refresh_maps not supported in Kernel mode".into()),
    }
  }
  pub fn attach(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.attach(pid),
      Self::Internal(d) => d.attach(pid),
      Self::Kernel(d) => d.attach(pid),
    }
  }
  pub fn run(&mut self, path: &str, args: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.run(path, args),
      Self::Internal(d) => d.run(path, args),
      Self::Kernel(d) => d.run(path, args),
    }
  }
  /// Lower every breakpoint's `enabled` flag without touching the target.
  ///
  /// Breakpoints describe a session, not a process: an enabled watchpoint must
  /// never be carried into a later attach to a different target.  This is the
  /// single owner for that state change; target-side clearing stays with each
  /// mode's own detach path.
  pub fn disable_all_breakpoints(&mut self) {
    if !self.breakpoints().iter().any(|b| b.enabled) {
      return;
    }
    let mut bps = self.breakpoints().to_vec();
    for bp in &mut bps {
      bp.enabled = false;
    }
    self.set_breakpoints(bps);
  }

  pub fn detach(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    self.disable_all_breakpoints();
    match self {
      Self::Std(d) => d.detach(),
      Self::Internal(d) => d.detach(),
      Self::Kernel(d) => d.detach(),
    }
  }
  pub fn place_bp(&mut self, address: usize) -> Result<u64, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.place_bp(address),
      Self::Internal(d) => d.place_bp(address),
      Self::Kernel(d) => d.place_bp(address),
    }
  }
  pub fn place_sw_bp(&mut self, address: usize) -> Result<u64, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.place_sw_bp(address),
      Self::Internal(d) => d.place_sw_bp(address),
      Self::Kernel(d) => d.place_sw_bp(address),
    }
  }
  pub fn place_hw_bp(&mut self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.place_hw_bp(address, size, condition),
      Self::Internal(d) => d.place_hw_bp(address, size, condition),
      Self::Kernel(d) => d.place_hw_bp(address, size, condition),
    }
  }
  pub fn place_hw_wp(&mut self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.place_hw_wp(address, size, condition),
      Self::Internal(d) => d.place_hw_wp(address, size, condition),
      Self::Kernel(d) => d.place_hw_wp(address, size, condition),
    }
  }
  pub fn place_hw_pb(&mut self, address: usize, condition: HwCondition, count: u64) -> Result<u64, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.place_hw_pb(address, condition, count),
      Self::Internal(d) => d.place_hw_pb(address, condition, count),
      Self::Kernel(d) => d.place_hw_pb(address, condition, count),
    }
  }
  pub fn get_hw_pb_count(&self, bp_id: u64) -> Result<u64, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.get_hw_pb_count(bp_id),
      Self::Internal(d) => d.get_hw_pb_count(bp_id),
      Self::Kernel(d) => d.get_hw_pb_count(bp_id),
    }
  }
  pub fn place_conditional_bp(&mut self, address: usize, condition: &str) -> Result<u64, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.place_conditional_bp(address, condition),
      Self::Internal(d) => d.place_conditional_bp(address, condition),
      Self::Kernel(d) => d.place_conditional_bp(address, condition),
    }
  }
  pub fn remove_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.remove_bp(id),
      Self::Internal(d) => d.remove_bp(id),
      Self::Kernel(d) => d.remove_bp(id),
    }
  }
  pub fn enable_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.enable_bp(id),
      Self::Internal(d) => d.enable_bp(id),
      Self::Kernel(d) => d.enable_bp(id),
    }
  }
  pub fn disable_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.disable_bp(id),
      Self::Internal(d) => d.disable_bp(id),
      Self::Kernel(d) => d.disable_bp(id),
    }
  }
  pub fn registers(&self) -> Result<Registers, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.registers(),
      Self::Internal(d) => d.registers(),
      Self::Kernel(d) => d.registers(),
    }
  }
  pub fn set_registers(&mut self, regs: &Registers) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.set_registers(regs),
      Self::Internal(d) => d.set_registers(regs),
      Self::Kernel(d) => d.set_registers(regs),
    }
  }
  pub fn set_rip(&mut self, address: u64) -> Result<u64, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.set_rip(address),
      Self::Internal(d) => d.set_rip(address),
      Self::Kernel(d) => d.set_rip(address),
    }
  }
  pub fn fpu_state(&self) -> Result<FpuState, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.fpu_state(),
      Self::Internal(d) => d.fpu_state(),
      Self::Kernel(d) => d.fpu_state(),
    }
  }
  /// Where the *target* mapped the shared-memory region, when this accessor has
  /// one to report.
  ///
  /// `None` for the backends with no target-side mapping: the external backend
  /// has the host poking the target directly and never builds a shared region,
  /// so there is no target address to convert into.
  pub fn target_shm_addr(&self) -> Option<u64> {
    match self {
      Self::Internal(d) => d.target_shm_addr(),
      Self::Std(_) | Self::Kernel(_) => None,
    }
  }
  pub fn set_fpu_state(&mut self, state: &FpuState) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.set_fpu_state(state),
      Self::Internal(d) => d.set_fpu_state(state),
      Self::Kernel(d) => d.set_fpu_state(state),
    }
  }
  pub fn read_memory(&self, address: usize, length: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.read_memory(address, length),
      Self::Internal(d) => d.read_memory(address, length),
      Self::Kernel(d) => d.read_memory(address, length),
    }
  }
  pub fn read_mem(&self, address: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.read_mem(address, len),
      Self::Internal(d) => d.read_mem(address, len),
      Self::Kernel(d) => d.read_mem(address, len),
    }
  }
  pub fn write_bytes(&mut self, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.write_bytes(address, bytes),
      Self::Internal(d) => d.write_bytes(address, bytes),
      Self::Kernel(d) => d.write_bytes(address, bytes),
    }
  }
  pub fn write_value(&mut self, address: u64, view: HexViewType, value: &str) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.write_value(address, view, value),
      Self::Internal(d) => d.write_value(address, view, value),
      Self::Kernel(d) => d.write_value(address, view, value),
    }
  }
  pub fn memory_edits(&self) -> &[MemoryEdit] {
    match self {
      Self::Std(d) => d.memory_edits(),
      Self::Internal(d) => d.memory_edits(),
      Self::Kernel(d) => d.memory_edits(),
    }
  }
  pub fn pop_memory_edit(&mut self) -> Option<MemoryEdit> {
    match self {
      Self::Std(d) => d.pop_memory_edit(),
      Self::Internal(d) => d.pop_memory_edit(),
      Self::Kernel(d) => d.pop_memory_edit(),
    }
  }
  pub fn add_memory_edit(&mut self, edit: MemoryEdit) {
    match self {
      Self::Std(d) => d.add_memory_edit(edit),
      Self::Internal(d) => d.add_memory_edit(edit),
      Self::Kernel(d) => d.add_memory_edit(edit),
    }
  }
  pub fn remove_memory_edit(&mut self, index: usize) -> Option<MemoryEdit> {
    match self {
      Self::Std(d) => d.remove_memory_edit(index),
      Self::Internal(d) => d.remove_memory_edit(index),
      Self::Kernel(d) => d.remove_memory_edit(index),
    }
  }
  pub fn set_breakpoints(&mut self, bps: Vec<Breakpoint>) {
    match self {
      Self::Std(d) => d.set_breakpoints(bps),
      Self::Internal(d) => d.set_breakpoints(bps),
      Self::Kernel(d) => d.set_breakpoints(bps),
    }
  }
  pub fn undo_last_write(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.undo_last_write(),
      Self::Internal(d) => d.undo_last_write(),
      Self::Kernel(d) => d.undo_last_write(),
    }
  }
  pub fn undo_write(&mut self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.undo_write(index),
      Self::Internal(d) => d.undo_write(index),
      Self::Kernel(d) => d.undo_write(index),
    }
  }
  pub fn disassemble(&self, address: u64, count: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.disassemble(address, count),
      Self::Internal(d) => d.disassemble(address, count),
      Self::Kernel(d) => d.disassemble(address, count),
    }
  }
  pub fn disassemble_with_syntax(&self, address: u64, count: usize, syntax: DisasmSyntax) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.disassemble_with_syntax(address, count, syntax),
      Self::Internal(d) => d.disassemble_with_syntax(address, count, syntax),
      Self::Kernel(d) => d.disassemble_with_syntax(address, count, syntax),
    }
  }
  pub fn disassemble_around(&self, address: u64, instr_before: usize, instr_after: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.disassemble_around(address, instr_before, instr_after),
      Self::Internal(d) => d.disassemble_around(address, instr_before, instr_after),
      Self::Kernel(d) => d.disassemble_around(address, instr_before, instr_after),
    }
  }
  pub fn disassemble_around_with_syntax(&self, address: u64, instr_before: usize, instr_after: usize, syntax: DisasmSyntax) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.disassemble_around_with_syntax(address, instr_before, instr_after, syntax),
      Self::Internal(d) => d.disassemble_around_with_syntax(address, instr_before, instr_after, syntax),
      Self::Kernel(d) => d.disassemble_around_with_syntax(address, instr_before, instr_after, syntax),
    }
  }
  pub fn hex_dump(&self, address: u64, length: usize, format: HexFormat, view: HexViewType) -> Result<Vec<HexLine>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.hex_dump(address, length, format, view),
      Self::Internal(d) => d.hex_dump(address, length, format, view),
      Self::Kernel(d) => d.hex_dump(address, length, format, view),
    }
  }
  pub fn assemble(&self, code: &str, address: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.assemble(code, address),
      Self::Internal(d) => d.assemble(code, address),
      Self::Kernel(d) => d.assemble(code, address),
    }
  }
  pub fn read_stack(&self, count: usize) -> Result<Vec<(u64, u64)>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.read_stack(count),
      Self::Internal(d) => d.read_stack(count),
      Self::Kernel(d) => d.read_stack(count),
    }
  }
  pub fn current_address(&self) -> u64 {
    match self {
      Self::Std(d) => d.current_address(),
      Self::Internal(d) => d.current_address(),
      Self::Kernel(d) => d.current_address(),
    }
  }
  pub fn go_to_address(&mut self, address: u64) {
    match self {
      Self::Std(d) => d.go_to_address(address),
      Self::Internal(d) => d.go_to_address(address),
      Self::Kernel(d) => d.go_to_address(address),
    }
  }
  pub fn write_u8(&mut self, address: usize, value: u8) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.write_u8(address, value),
      Self::Internal(d) => d.write_u8(address, value),
      Self::Kernel(d) => d.write_u8(address, value),
    }
  }
  pub fn write_u16(&mut self, address: usize, value: u16) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.write_u16(address, value),
      Self::Internal(d) => d.write_u16(address, value),
      Self::Kernel(d) => d.write_u16(address, value),
    }
  }
  pub fn write_u32(&mut self, address: usize, value: u32) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.write_u32(address, value),
      Self::Internal(d) => d.write_u32(address, value),
      Self::Kernel(d) => d.write_u32(address, value),
    }
  }
  pub fn write_u64(&mut self, address: usize, value: u64) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.write_u64(address, value),
      Self::Internal(d) => d.write_u64(address, value),
      Self::Kernel(d) => d.write_u64(address, value),
    }
  }
  pub fn write_f32(&mut self, address: usize, value: f32) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.write_f32(address, value),
      Self::Internal(d) => d.write_f32(address, value),
      Self::Kernel(d) => d.write_f32(address, value),
    }
  }
  pub fn write_f64(&mut self, address: usize, value: f64) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.write_f64(address, value),
      Self::Internal(d) => d.write_f64(address, value),
      Self::Kernel(d) => d.write_f64(address, value),
    }
  }
  pub fn write_ptr(&mut self, address: usize, value: usize) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.write_ptr(address, value),
      Self::Internal(d) => d.write_ptr(address, value),
      Self::Kernel(d) => d.write_ptr(address, value),
    }
  }
  pub fn push_nav(&mut self, pane: NavPane, addr: u64, label: String) {
    match self {
      Self::Std(d) => d.push_nav(pane, addr, label),
      Self::Internal(d) => d.push_nav(pane, addr, label),
      Self::Kernel(d) => d.push_nav(pane, addr, label),
    }
  }
  pub fn seed_nav(&mut self, pane: NavPane, addr: u64, label: String) {
    if self.nav_history(pane).is_empty() {
      self.push_nav(pane, addr, label);
    }
  }
  pub fn nav_back(&mut self, pane: NavPane) -> Option<u64> {
    match self {
      Self::Std(d) => d.nav_back(pane),
      Self::Internal(d) => d.nav_back(pane),
      Self::Kernel(d) => d.nav_back(pane),
    }
  }
  pub fn nav_forward(&mut self, pane: NavPane) -> Option<u64> {
    match self {
      Self::Std(d) => d.nav_forward(pane),
      Self::Internal(d) => d.nav_forward(pane),
      Self::Kernel(d) => d.nav_forward(pane),
    }
  }
  pub fn nav_history(&self, pane: NavPane) -> &[(u64, String)] {
    match self {
      Self::Std(d) => d.nav_history(pane),
      Self::Internal(d) => d.nav_history(pane),
      Self::Kernel(d) => d.nav_history(pane),
    }
  }
  pub fn nav_index(&self, pane: NavPane) -> usize {
    match self {
      Self::Std(d) => d.nav_index(pane),
      Self::Internal(d) => d.nav_index(pane),
      Self::Kernel(d) => d.nav_index(pane),
    }
  }
  pub fn nav_can_back(&self, pane: NavPane) -> bool {
    match self {
      Self::Std(d) => d.nav_can_back(pane),
      Self::Internal(d) => d.nav_can_back(pane),
      Self::Kernel(d) => d.nav_can_back(pane),
    }
  }
  pub fn nav_can_forward(&self, pane: NavPane) -> bool {
    match self {
      Self::Std(d) => d.nav_can_forward(pane),
      Self::Internal(d) => d.nav_can_forward(pane),
      Self::Kernel(d) => d.nav_can_forward(pane),
    }
  }
  pub fn allocate(&mut self, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.allocate(size),
      Self::Internal(d) => d.allocate(size),
      Self::Kernel(d) => d.allocate(size),
    }
  }
  pub fn allocate_near(&mut self, size: usize, target_addr: u64) -> Result<u64, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.allocate_near(size, target_addr),
      Self::Internal(d) => d.allocate_near(size, target_addr),
      Self::Kernel(d) => d.allocate_near(size, target_addr),
    }
  }
  pub fn deallocate(&mut self, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.deallocate(address, size),
      Self::Internal(d) => d.deallocate(address, size),
      Self::Kernel(d) => d.deallocate(address, size),
    }
  }
  pub fn allocations(&self) -> &[(u64, usize)] {
    match self {
      Self::Std(d) => d.allocations(),
      Self::Internal(d) => d.allocations(),
      Self::Kernel(d) => d.allocations(),
    }
  }
  pub fn free_allocation(&mut self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.free_allocation(index),
      Self::Internal(d) => d.free_allocation(index),
      Self::Kernel(d) => d.free_allocation(index),
    }
  }
  pub fn free_allocations(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.free_allocations(),
      Self::Internal(d) => d.free_allocations(),
      Self::Kernel(d) => d.free_allocations(),
    }
  }
  pub fn place_hook(&mut self, info: HookInfo) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.place_hook(info),
      Self::Internal(d) => d.place_hook(info),
      Self::Kernel(d) => d.place_hook(info),
    }
  }
  pub fn remove_hook(&mut self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.remove_hook(lookup),
      Self::Internal(d) => d.remove_hook(lookup),
      Self::Kernel(d) => d.remove_hook(lookup),
    }
  }
  pub fn enable_hook(&mut self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.enable_hook(lookup),
      Self::Internal(d) => d.enable_hook(lookup),
      Self::Kernel(d) => d.enable_hook(lookup),
    }
  }
  pub fn disable_hook(&mut self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.disable_hook(lookup),
      Self::Internal(d) => d.disable_hook(lookup),
      Self::Kernel(d) => d.disable_hook(lookup),
    }
  }
  pub fn get_hook(&self, lookup: &HookLookup) -> Option<HookInfo> {
    match self {
      Self::Std(d) => d.get_hook(lookup),
      Self::Internal(d) => d.get_hook(lookup),
      Self::Kernel(d) => d.get_hook(lookup),
    }
  }
  pub fn hooks(&self) -> &[HookInfo] {
    match self {
      Self::Std(d) => d.hooks(),
      Self::Internal(d) => d.hooks(),
      Self::Kernel(d) => d.hooks(),
    }
  }
  pub fn step_in(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.step_in(),
      Self::Internal(d) => d.step_in(),
      Self::Kernel(d) => d.step_in(),
    }
  }
  pub fn step_over(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.step_over(),
      Self::Internal(d) => d.step_over(),
      Self::Kernel(d) => d.step_over(),
    }
  }
  pub fn step_over_current_bp(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.step_over_bp_if_needed(),
      Self::Internal(d) => d.step_over_bp_if_needed(),
      Self::Kernel(d) => d.step_over_bp_if_needed(),
    }
  }
  pub fn step_out(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    self.step_over_current_bp()?;

    let return_address = {
      let bitness = self.bitness().unwrap_or(64);
      let regs = self.registers()?;
      resolve_return_address(&regs, bitness, &|address, length| self.read_memory(address, length))?
    };

    let breakpoint_exists = self.breakpoints().iter().any(|bp| {
      bp.enabled && !bp.watchpoint && bp.address as u64 == return_address
        && (bp.bp_type == BpType::Software || matches!(bp.hw_condition, Some(HwCondition::Execute | HwCondition::ExecuteCount)))
    });
    let temp_bp = if breakpoint_exists {
      None
    } else if matches!(self.kind(), OperationMode::Internal) {
      Some(self.place_hw_bp(return_address as usize, 1, HwCondition::Execute)?)
    } else {
      Some(self.place_sw_bp(return_address as usize)?)
    };

    let mut result = self.resume().and_then(|_| self.wait_for_event());
    if let Some(id) = temp_bp {
      if let Err(e) = self.remove_bp(id) {
        if result.is_ok() { result = Err(e); }
      }
    }
    result
  }
  pub fn wait_for_event(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.wait_for_event(),
      Self::Internal(d) => d.wait_for_event(),
      Self::Kernel(d) => d.wait_for_event(),
    }
  }
  pub fn wait_for_event_timeout(&mut self, timeout: std::time::Duration) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.wait_for_event_timeout(timeout),
      Self::Internal(d) => d.wait_for_event_timeout(timeout),
      Self::Kernel(d) => d.wait_for_event_timeout(timeout),
    }
  }
  pub fn try_wait_for_event(&mut self) -> Result<Option<DebugEvent>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.try_wait_for_event(),
      Self::Internal(d) => d.try_wait_for_event(),
      Self::Kernel(d) => d.try_wait_for_event(),
    }
  }
  pub fn resume(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.resume(),
      Self::Internal(d) => d.resume(),
      Self::Kernel(d) => d.resume(),
    }
  }
  pub fn pause(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.pause(),
      Self::Internal(d) => d.pause(),
      Self::Kernel(d) => d.pause(),
    }
  }
  /// End the debugee, with one mechanism per operation mode.
  ///
  /// Internal mode may not use a host `kill`/`tgkill` after attach (the
  /// stealth rule), so its terminate is an in-target `exit_group` issued
  /// through the probe's bulk-I/O channel; the probe acknowledges the request
  /// before it runs the syscall, so an error from Internal means the target was
  /// left alive.  Std mode owns the process (or holds it under ptrace) and kills
  /// it directly.  Either way the caller owns the question "is it actually
  /// gone", which the process manager answers.  Kernel mode is a placeholder,
  /// like its other operations.
  pub fn terminate(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.terminate(),
      Self::Internal(d) => d.terminate(),
      Self::Kernel(d) => d.terminate(),
    }
  }
  pub fn start_trace(&mut self, config: TraceConfig) -> Result<(), Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.start_trace(config),
      Self::Internal(d) => d.start_trace(config),
      Self::Kernel(d) => d.start_trace(config),
    }
  }
  pub fn stop_trace_request(&self) {
    match self {
      Self::Std(d) => d.stop_trace_request(),
      Self::Internal(d) => d.stop_trace_request(),
      Self::Kernel(d) => d.stop_trace_request(),
    }
  }
  pub fn take_trace_entries(&mut self) -> Vec<TraceEntry> {
    match self {
      Self::Std(d) => d.take_trace_entries(),
      Self::Internal(d) => d.take_trace_entries(),
      Self::Kernel(d) => d.take_trace_entries(),
    }
  }
  pub fn take_probe_diagnostics(&self) -> Vec<ProbeDiagnostic> {
    match self {
      Self::Std(_) | Self::Kernel(_) => Vec::new(),
      Self::Internal(d) => d.take_probe_diagnostics(),
    }
  }
  pub fn trace_entries(&self) -> &[TraceEntry] {
    match self {
      Self::Std(d) => d.trace_entries(),
      Self::Internal(d) => d.trace_entries(),
      Self::Kernel(d) => d.trace_entries(),
    }
  }
  pub fn is_tracing(&self) -> bool {
    match self {
      Self::Std(d) => d.is_tracing(),
      Self::Internal(d) => d.is_tracing(),
      Self::Kernel(d) => d.is_tracing(),
    }
  }
  pub fn run_trace_with_config(&mut self, config: TraceConfig, progress_tx: Option<crossbeam::channel::Sender<Vec<TraceEntry>>>, status_tx: Option<crossbeam::channel::Sender<String>>) -> Result<Vec<TraceEntry>, Box<dyn std::error::Error>> {
    match self {
      Self::Std(d) => d.run_trace_with_config(config, progress_tx, status_tx),
      Self::Internal(d) => d.run_trace_with_config(config, progress_tx, status_tx),
      Self::Kernel(d) => d.run_trace_with_config(config, progress_tx, status_tx),
    }
  }
}

#[cfg(test)]
mod step_out_tests {
  use super::*;
  use std::collections::HashMap;

  fn memory(bytes: &[(usize, &[u8])]) -> HashMap<usize, u8> {
    let mut out = HashMap::new();
    for (base, data) in bytes {
      for (i, b) in data.iter().enumerate() { out.insert(base + i, *b); }
    }
    out
  }

  fn reader(mem: &HashMap<usize, u8>) -> impl Fn(usize, usize) -> Result<Vec<u8>, Box<dyn Error>> + '_ {
    move |address, length| {
      let bytes: Option<Vec<u8>> = (0..length).map(|i| mem.get(&(address + i)).copied()).collect();
      bytes.ok_or_else(|| "unreadable".into())
    }
  }

  #[test]
  fn step_out_reads_the_x64_frame_pointer_return_address() {
    let ret = 0x1005u64;
    let mut mem = memory(&[(0x1000, &[0xE8, 0, 0, 0, 0])]);
    for (i, b) in ret.to_le_bytes().iter().enumerate() { mem.insert(0x2008 + i, *b); }
    let regs = Registers { rbp: 0x2000, rsp: 0x3000, ..Default::default() };
    let read = reader(&mem);
    assert_eq!(resolve_return_address(&regs, 64, &read).unwrap(), ret);
  }

  #[test]
  fn step_out_reads_the_x86_frame_pointer_return_address() {
    let ret = 0x1005u32;
    let mut mem = memory(&[(0x1000, &[0xE8, 0, 0, 0, 0])]);
    for (i, b) in ret.to_le_bytes().iter().enumerate() { mem.insert(0x2004 + i, *b); }
    let regs = Registers { rbp: 0x2000, rsp: 0x3000, ..Default::default() };
    let read = reader(&mem);
    assert_eq!(resolve_return_address(&regs, 32, &read).unwrap(), ret as u64);
  }

  #[test]
  fn step_out_scans_the_stack_when_no_frame_pointer_is_available() {
    let ret = 0x1005u64;
    let mut mem = memory(&[(0x1000, &[0xE8, 0, 0, 0, 0]), (0x3000, &0xDEAD_BEEFu64.to_le_bytes())]);
    for (i, b) in ret.to_le_bytes().iter().enumerate() { mem.insert(0x3008 + i, *b); }
    let regs = Registers { rbp: 0, rsp: 0x3000, ..Default::default() };
    let read = reader(&mem);
    assert_eq!(resolve_return_address(&regs, 64, &read).unwrap(), ret);
  }

  #[test]
  fn step_out_refuses_when_no_call_site_can_be_found() {
    let mem = memory(&[(0x2000, &0x1005u64.to_le_bytes())]);
    let regs = Registers { rbp: 0x1FF8, rsp: 0x3000, ..Default::default() };
    let read = reader(&mem);
    assert!(resolve_return_address(&regs, 64, &read).is_err());
  }
}

#[cfg(test)]
mod breakpoint_session_tests {
  use super::*;
  use std::collections::HashMap;

  fn bp(id: u64, enabled: bool) -> Breakpoint {
    Breakpoint {
      id,
      address: 0x1000 + id as usize,
      bp_type: BpType::Hardware,
      size: 4,
      condition: None,
      enabled,
      hit_count: 7,
      hit_tallies: HashMap::new(),
      hw_condition: Some(HwCondition::Write),
      original_byte: 0,
      perf_fd: None,
      watchpoint: true,
      orphan: false,
      hits: Vec::new(),
    }
  }

  #[test]
  fn disabling_all_breakpoints_preserves_every_entry_but_lowers_enabled() {
    let mut dbg = Accessor::default();
    dbg.set_breakpoints(vec![bp(1, true), bp(2, false)]);
    dbg.disable_all_breakpoints();
    let bps = dbg.breakpoints();
    assert_eq!(bps.len(), 2, "breakpoints are disabled, not removed");
    assert!(bps.iter().all(|b| !b.enabled), "no enabled watchpoint can survive");
    assert_eq!(bps[0].address, 0x1001, "entry identity is preserved");
    assert_eq!(bps[0].hit_count, 7, "captured state is preserved");
    assert_eq!(bps[0].hw_condition, Some(HwCondition::Write));
  }
}
