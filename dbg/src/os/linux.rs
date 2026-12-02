use nix::sys::ptrace;
use nix::unistd::{ForkResult, Pid, execvp, fork};
use std::ffi::CString;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Formatter, GasFormatter, IntelFormatter, NasmFormatter, OpKind, code_asm::CodeAssembler};

use crate::nav::{NavHistories, NavPane};
use crate::trace::{DerefValue, TraceBreakpointMode, TraceConfig, TraceEntry, TraceEntryKind, TraceState, classify_trace_instruction, evaluate_trace_condition, resolve_memory_operands, should_step_into_call, trace_step_over_timeout_error};
use crate::{BpType, Breakpoint, DebugEvent, DisasmSyntax, DisassembledInstr, FormatterKind, FpuState, HexCell, HexFormat, HexLine, HexViewType, HookInfo, HookLookup, HookType, HwCondition, INT3, MemoryEdit, ProcessStatus, Registers, TokenOutput, WatchpointHit, assemble_line, bp_type_for_condition, decode_instruction, hex_values_from_bytes, hex_values_from_bytes_e, hw_bp_length_for_size, is_counting_condition, parse_u64, parse_value_as_bytes, parse_value_as_bytes_e};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

// Offsets into `struct user` for PTRACE_PEEKUSER / PTRACE_POKEUSER on x86_64.
// u_debugreg[0] lives at offset 848; the kernel maps n = (offset - 848) / 8 to
// debug-register indices: 0..3 → DR0-DR3, 6 → DR6, 7 → DR7, 4-5 → -EIO.
const DR_OFFSET: usize = 848;
const DR_SIZE: usize = 8;
const DR7_SLOT: usize = 7;

const NT_X86_XSTATE: i32 = 0x202;
const NT_PRFPREG: i32 = 2;

#[allow(non_upper_case_globals)]
const PERF_TYPE_BREAKPOINT: u32 = 5;

fn pid2nix(pid: i32) -> Pid { Pid::from_raw(pid) }

fn get_regs(pid: i32) -> Result<nix::libc::user_regs_struct, Box<dyn std::error::Error>> { Ok(ptrace::getregs(pid2nix(pid))?) }

fn set_regs(pid: i32, regs: nix::libc::user_regs_struct) -> Result<(), Box<dyn std::error::Error>> { Ok(ptrace::setregs(pid2nix(pid), regs)?) }

fn get_debug_reg(pid: i32, slot: usize) -> Result<u64, Box<dyn std::error::Error>> {
  let offset = (DR_OFFSET + slot * DR_SIZE) as *mut nix::libc::c_void;
  ptrace::read_user(pid2nix(pid), offset).map(|v| v as u64).map_err(|e| format!("PTRACE_PEEKUSER(pid={pid}, offset={}, slot={slot}) failed: {e}", offset as usize).into())
}

fn set_debug_reg(pid: i32, slot: usize, value: u64) -> Result<(), Box<dyn std::error::Error>> {
  let offset = (DR_OFFSET + slot * DR_SIZE) as *mut nix::libc::c_void;
  ptrace::write_user(pid2nix(pid), offset, value as i64).map_err(|e| format!("PTRACE_POKEUSER(pid={pid}, offset={}, slot={slot}, val=0x{value:x}) failed: {e}", offset as usize).into())
}

fn live_hw_slots(pid: i32, is32: bool) -> Vec<crate::hw_watchpoints::HardwareSlot> {
  let mut dr = [0u64; 4];
  let mut ok = true;
  for (slot, value) in dr.iter_mut().enumerate() {
    match get_debug_reg(pid, slot) {
      Ok(v) => *value = v,
      Err(e) => {
        eprintln!("[Accessor] DR{slot} read failed: {e}");
        ok = false;
      }
    }
  }
  let dr7 = match get_debug_reg(pid, DR7_SLOT) {
    Ok(v) => v,
    Err(e) => {
      eprintln!("[Accessor] DR7 read failed: {e}");
      ok = false;
      0
    }
  };
  if !ok {
    return Vec::new();
  }
  crate::hw_watchpoints::decode_slots(dr, dr7, is32)
}

fn proc(pid: i32) -> common::Process { common::Process::Unix(pid) }

fn read_process_mem(pid: i32, addr: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> { mm::read(&proc(pid), addr, len) }

fn read_pe_bitness(path: &str) -> Option<u32> {
  let mut f = std::fs::File::open(path).ok()?;
  let mut dos = [0u8; 0x40];
  std::io::Read::read_exact(&mut f, &mut dos).ok()?;
  if &dos[..2] != b"MZ" {
    return None;
  }
  let pe_off = u32::from_le_bytes([dos[0x3C], dos[0x3D], dos[0x3E], dos[0x3F]]);
  std::io::Seek::seek(&mut f, std::io::SeekFrom::Start(pe_off as u64)).ok()?;
  let mut sig = [0u8; 6];
  std::io::Read::read_exact(&mut f, &mut sig).ok()?;
  if &sig[..4] != b"PE\0\0" {
    return None;
  }
  let machine = u16::from_le_bytes([sig[4], sig[5]]);
  match machine {
    0x014C => Some(32), // IMAGE_FILE_MACHINE_I386
    0x8664 => Some(64), // IMAGE_FILE_MACHINE_AMD64
    _ => None,
  }
}

/// Read a PE image's machine bitness from the target's memory at its image base.
fn pe_bitness_at(pid: i32, base: u64) -> Option<u32> {
  let buf = read_process_mem(pid, base as usize, 0x40).ok()?;
  if &buf[..2] != b"MZ" {
    return None;
  }
  let pe_off = u32::from_le_bytes([buf[0x3C], buf[0x3D], buf[0x3E], buf[0x3F]]);
  if pe_off > 0x1000 {
    return None;
  }
  let sig = read_process_mem(pid, (base + pe_off as u64) as usize, 6).ok()?;
  if &sig[..4] != b"PE\0\0" {
    return None;
  }
  let machine = u16::from_le_bytes([sig[4], sig[5]]);
  match machine {
    0x014C => Some(32), // IMAGE_FILE_MACHINE_I386
    0x8664 => Some(64), // IMAGE_FILE_MACHINE_AMD64
    _ => None,
  }
}

/// The backing pathname of the mapping region containing `address`, rejoined
/// from whitespace tokens so spaced paths ("Spaced Target/...") survive,
/// or `None` when `address` is unmapped or lies in an anonymous region.
fn maps_path_at(maps: &str, address: u64) -> Option<String> {
  for line in maps.lines() {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 5 {
      continue;
    }
    let range: Vec<&str> = parts[0].split('-').collect();
    if range.len() != 2 {
      continue;
    }
    let start = u64::from_str_radix(range[0], 16).ok()?;
    let end = u64::from_str_radix(range[1], 16).ok()?;
    if start <= address && address < end {
      return if parts.len() >= 6 { Some(parts[5..].join(" ")) } else { None };
    }
  }
  None
}

/// WoW64-aware bitness-ordering rule for a MZ scan: any I386 image wins over
/// x86-64 because the 64-bit helper images (wow64cpu.dll, ...) are typically
/// mapped below the actual 32-bit target exe.
fn resolve_wine_bitness(scan: &[Option<u32>]) -> Option<u32> {
  if scan.iter().copied().any(|b| b == Some(32)) {
    return Some(32);
  }
  scan.iter().copied().flatten().find(|&b| b == 64)
}

/// The mapped image bitness (32/64) for the module containing `address`, or
/// `None` when the address isn't inside a mapped PE image.  In WoW64 processes
/// both 32- and 64-bit PE images are resident, so decoding must follow the
/// containing image, never the process-wide bitness alone.
pub fn image_bitness(proc: &common::Process, address: u64) -> Result<Option<u32>, Box<dyn std::error::Error>> {
  let pid = proc.get();
  let maps = std::fs::read_to_string(format!("/proc/{}/maps", pid))?;
  let Some(path) = maps_path_at(&maps, address) else { return Ok(None) };
  // The MZ/PE header of an image lives at the lowest start of its region group.
  let mut base = 0u64;
  for line in maps.lines() {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 6 {
      continue;
    }
    if parts[5..].join(" ") != path {
      continue;
    }
    let range: Vec<&str> = parts[0].split('-').collect();
    if range.len() != 2 {
      continue;
    }
    if let Ok(start) = u64::from_str_radix(range[0], 16) {
      if start < base || base == 0 {
        base = start;
      }
    }
  }
  if base == 0 {
    return Ok(None);
  }
  Ok(pe_bitness_at(pid, base))
}

pub fn check_wine_pe_bitness(pid: i32) -> Option<u32> {
  let maps = std::fs::read_to_string(format!("/proc/{}/maps", pid)).ok()?;
  // Pass 1: check file-backed .exe mappings (fast path when WINE shows the path).
  // The path is re-joined from the whitespace tokens because Wine install dirs
  // routinely contain spaces (e.g. "Spaced Target").
  for line in maps.lines() {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 6 {
      continue;
    }
    let path = parts[5..].join(" ");
    if path.starts_with('[') {
      continue;
    }
    if !path.to_lowercase().ends_with(".exe") {
      continue;
    }
    if let Some(bits) = read_pe_bitness(&path) {
      return Some(bits);
    }
  }
  // Pass 2: scan process memory for MZ headers (catches WINE anonymous PE
  // mappings).  In WoW64 the lowest mapped image is frequently a x86-64 helper
  // (wow64cpu.dll), so a first-match scan would misreport a 32-bit target as
  // 64-bit.  Prefer any I386 image over x86-64 and only fall back to 64 when
  // no 32-bit PE exists anywhere.
  let mut scan = Vec::new();
  for line in maps.lines() {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 2 {
      continue;
    }
    let range: Vec<&str> = parts[0].split('-').collect();
    if range.len() != 2 {
      continue;
    }
    let start = u64::from_str_radix(range[0], 16).ok()?;
    let end = u64::from_str_radix(range[1], 16).ok()?;
    let perms = parts[1];
    if !perms.contains('r') || end - start < 0x1000 {
      continue;
    }
    if parts.len() >= 6 {
      match parts[5] {
        "[vvar]" | "[vdso]" | "[vsyscall]" | "[stack]" | "[heap]" => continue,
        _ => {}
      }
    }
    scan.push(pe_bitness_at(pid, start));
  }
  if let Some(bits) = resolve_wine_bitness(&scan) {
    return Some(bits);
  }
  eprintln!("[dbg::wine_pe] no PE header found (this is normal for non-WINE processes)");
  None
}

pub fn process_bitness(proc: &common::Process) -> Result<u32, Box<dyn std::error::Error>> {
  let pid = proc.get();
  let mut file = std::fs::File::open(format!("/proc/{}/exe", pid))?;
  let mut hdr = [0u8; 5];
  std::io::Read::read_exact(&mut file, &mut hdr)?;
  if &hdr[..4] != b"\x7fELF" {
    return Err("not an ELF binary".into());
  }
  match hdr[4] {
    1 => Ok(32),
    2 => {
      if let Some(pe_bits) = check_wine_pe_bitness(pid) {
        return Ok(pe_bits);
      }
      Ok(64)
    }
    c => Err(format!("unknown ELF class byte: {}", c).into()),
  }
}

/// Byte order of the target process, read from its ELF header's `EI_DATA` byte.
pub fn process_endianness(proc: &common::Process) -> Result<common::Endian, Box<dyn std::error::Error>> {
  let pid = proc.get();
  let mut file = std::fs::File::open(format!("/proc/{}/exe", pid))?;
  let mut hdr = [0u8; 6];
  std::io::Read::read_exact(&mut file, &mut hdr)?;
  if &hdr[..4] != b"\x7fELF" {
    return Err("not an ELF binary".into());
  }
  match hdr[5] {
    1 => Ok(common::Endian::Little),
    2 => Ok(common::Endian::Big),
    c => Err(format!("unknown ELF data byte: {}", c).into()),
  }
}

fn read_word(pid: i32, addr: usize) -> Result<u64, Box<dyn std::error::Error>> { ptrace::read(pid2nix(pid), addr as *mut nix::libc::c_void).map(|v| v as u64).map_err(|e| format!("PTRACE_PEEKDATA(pid={pid}, addr=0x{addr:x}) failed: {e}").into()) }

fn write_word(pid: i32, addr: usize, data: u64) -> Result<(), Box<dyn std::error::Error>> { ptrace::write(pid2nix(pid), addr as *mut nix::libc::c_void, data as i64).map_err(|e| format!("PTRACE_POKEDATA(pid={pid}, addr=0x{addr:x}, val=0x{data:x}) failed: {e}").into()) }

fn evaluate_condition(regs: &nix::libc::user_regs_struct, condition: &str) -> bool {
  let condition = condition.trim();
  if condition.is_empty() {
    return true;
  }

  let parts: Vec<&str> = condition.split_whitespace().collect();
  if parts.len() != 3 {
    return true;
  }

  let reg_val = match parts[0].to_lowercase().as_str() {
    "rax" => regs.rax,
    "rbx" => regs.rbx,
    "rcx" => regs.rcx,
    "rdx" => regs.rdx,
    "rsi" => regs.rsi,
    "rdi" => regs.rdi,
    "rbp" => regs.rbp,
    "rsp" => regs.rsp,
    "rip" => regs.rip,
    "r8" => regs.r8,
    "r9" => regs.r9,
    "r10" => regs.r10,
    "r11" => regs.r11,
    "r12" => regs.r12,
    "r13" => regs.r13,
    "r14" => regs.r14,
    "r15" => regs.r15,
    "eflags" => regs.eflags,
    _ => return true,
  };

  let rhs = match parse_u64(parts[2]) {
    Some(v) => v,
    None => return true,
  };

  match parts[1] {
    "==" | "=" => reg_val == rhs,
    "!=" | "<>" => reg_val != rhs,
    "<" => reg_val < rhs,
    "<=" => reg_val <= rhs,
    ">" => reg_val > rhs,
    ">=" => reg_val >= rhs,
    _ => true,
  }
}

#[repr(C)]
struct PerfEventAttr {
  type_: u32,
  size: u32,
  config: u64,
  sample_period: u64,
  sample_type: u64,
  read_format: u64,
  disabled: u64,
  wakeup_events: u32,
  bp_type: u32,
  config1: u64,
  config2: u64,
}

impl PerfEventAttr {
  fn new() -> Self {
    PerfEventAttr {
      size: std::mem::size_of::<PerfEventAttr>() as u32,
      type_: 0,
      config: 0,
      sample_period: 0,
      sample_type: 0,
      read_format: 0,
      disabled: 0,
      wakeup_events: 0,
      bp_type: 0,
      config1: 0,
      config2: 0,
    }
  }

  fn set_exclude_kernel(&mut self, val: bool) {
    if val {
      self.disabled |= 1 << 5;
    } else {
      self.disabled &= !(1 << 5);
    }
  }

  fn set_disabled_flag(&mut self, val: bool) {
    if val {
      self.disabled |= 1;
    } else {
      self.disabled &= !1u64;
    }
  }
}

#[cfg(target_arch = "x86_64")]
const SYS_PERF_EVENT_OPEN: i64 = 298;
#[cfg(target_arch = "aarch64")]
const SYS_PERF_EVENT_OPEN: i64 = 241;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const SYS_PERF_EVENT_OPEN: i64 = 298;

fn perf_event_open(attr: &mut PerfEventAttr, pid: i32, cpu: i32, group_fd: i32, flags: u32) -> Result<i32, Box<dyn std::error::Error>> {
  let ret = unsafe { nix::libc::syscall(SYS_PERF_EVENT_OPEN, attr, pid, cpu, group_fd, flags) as i32 };
  if ret < 0 { Err(std::io::Error::last_os_error().into()) } else { Ok(ret) }
}

#[derive(Clone, Default)]
pub struct StdDbg {
  pid: Option<i32>,
  /// Every ptrace-attached thread of the target (leader first).  Kept attached
  /// for the whole session so hardware watchpoints trap on *any* thread.
  threads: Vec<i32>,
  bitness: Option<u32>,
  endianness: Option<common::Endian>,
  status: ProcessStatus,
  breakpoints: Vec<Breakpoint>,
  hw_slots: [Option<u64>; 4],
  thread_hw_bps: std::collections::HashMap<u64, i32>,
  next_id: u64,
  last_bp_hit: Option<u64>,
  memory_edits: Vec<MemoryEdit>,
  nav: NavHistories,
  current_address: u64,
  default_syntax: DisasmSyntax,
  pool: mm::MemoryPool,
  hooks: Vec<HookInfo>,
  /// Exit event consumed by a blocking waitpid (e.g. inside pause()) that
  /// hasn't been forwarded to the worker thread yet.  Set by pause() when
  /// it detects WIFEXITED/WIFSIGNALED; cleared by try_wait_for_event().
  pending_exit: Option<DebugEvent>,
  pending_events: Vec<DebugEvent>,
  /// Active trace state — set while a trace is running.
  trace_state: Option<TraceState>,
  /// Shared flag to request trace stop from another thread.
  trace_stop_flag: Option<Arc<AtomicBool>>,
  trace_tid: Option<i32>,
  trace_freeze_others: bool,
  /// Last non-SIGTRAP stop signal — must be injected into PTRACE_SINGLESTEP
  /// so the pending signal is delivered to the tracee instead of suppressed.
  last_stop_signal: i32,
  step_pending: bool,
  /// Watchpoints auto-resume (RF + ptrace::cont) on every trap by design.  When
  /// the user pauses, this suspends that auto-resume so the tracee stays
  /// stopped: the storm ends and "pause" truly pauses the watchpoint operation
  /// until an explicit resume() clears it.
  wp_suspended: bool,
  /// Process-wide Wine PE bitness resolved once per attach.  `resolve_decode_bitness`
  /// falls back to a full process-wide MZ scan (`check_wine_pe_bitness`) for rows
  /// outside any file-backed module (Wine anonymous PE mappings, JIT, scratch);
  /// caching it kills the per-row, per-50ms-refresh re-scan that otherwise floods
  /// the internal bulk-I/O service with thousands of requests.
  wine_pe_bits: OnceLock<u32>,
}

impl StdDbg {
  pub fn new() -> Self {
    StdDbg {
      pid: None,
      threads: Vec::new(),
      bitness: None,
      endianness: None,
      status: ProcessStatus::Dead,
      breakpoints: Vec::new(),
      hw_slots: [None, None, None, None],
      thread_hw_bps: std::collections::HashMap::new(),
      next_id: 1,
      last_bp_hit: None,
      memory_edits: Vec::new(),
      current_address: 0,
      default_syntax: DisasmSyntax::Gas,
      pool: mm::MemoryPool::new(),
      hooks: Vec::new(),
      nav: NavHistories::new(),
      pending_exit: None,
      pending_events: Vec::new(),
      trace_state: None,
      trace_stop_flag: None,
      trace_tid: None,
      trace_freeze_others: false,
      last_stop_signal: 0,
      step_pending: false,
      wp_suspended: false,
      wine_pe_bits: OnceLock::new(),
    }
  }

  pub fn set_syntax(&mut self, syntax: DisasmSyntax) { self.default_syntax = syntax; }

  pub fn syntax(&self) -> DisasmSyntax { self.default_syntax }

  pub fn sync_pid(&mut self, pid: Option<i32>) { self.pid = pid; }

  /// Set the process byte order directly (e.g. synced from a UI-side attach
  /// where the shared `Accessor` didn't run `attach()` itself).
  pub fn sync_endianness(&mut self, endian: common::Endian) { self.endianness = Some(endian); }

  pub fn pid(&self) -> Option<i32> { self.pid }

  pub fn bitness(&self) -> Option<u32> { self.bitness }

  /// Byte order of the attached process (detected from its ELF/PE header).
  pub fn endianness(&self) -> common::Endian { self.endianness.unwrap_or(common::Endian::machine()) }

  pub fn breakpoints(&self) -> &[Breakpoint] { &self.breakpoints }

  pub fn drain_pending_events(&mut self) -> Vec<DebugEvent> { std::mem::take(&mut self.pending_events) }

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

  pub fn is_attached(&self) -> bool { self.pid.is_some() }

  pub fn status(&self) -> ProcessStatus { self.status }

  /// Live state from `/proc` plus the backend's own stop state.  StdDbg
  /// pauses via a real ptrace stop, so `Paused` here is a true freeze; there
  /// is no cooperative-park drift to detect in this backend.
  pub fn ground_truth(&self) -> crate::GroundTruth {
    match self.pid {
      None => crate::GroundTruth::Unknown,
      Some(pid) if !crate::internal::proc_live(pid) => crate::GroundTruth::Dead,
      Some(_) => match self.status {
        ProcessStatus::Paused => crate::GroundTruth::Paused,
        ProcessStatus::Dead => crate::GroundTruth::Dead,
        _ => crate::GroundTruth::Running,
      },
    }
  }

  pub fn attach(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    if self.pid.is_some() {
      return Err("Already attached to a process".into());
    }
    let nix_pid = pid2nix(pid);

    // SEIZE the leader: attaches WITHOUT sending SIGSTOP, so there is no
    // group-stop to release later.  PTRACE_INTERRUPT brings it to an
    // individual PTRACE_EVENT_STOP which we reap here.  TRACECLONE keeps new
    // threads traced; TRACESYSGOOD makes syscall stops distinguishable.
    let opts = ptrace::Options::PTRACE_O_TRACECLONE | ptrace::Options::PTRACE_O_TRACESYSGOOD;
    if let Err(e) = ptrace::seize(nix_pid, opts) {
      return Err(format!("PTRACE_SEIZE failed: {e}").into());
    }
    if let Err(e) = crate::hw_threads::interrupt_and_wait(pid, std::time::Duration::from_secs(3)) {
      ptrace::detach(nix_pid, None).ok();
      return Err(e.into());
    }
    if crate::hw_threads::proc_state_char(pid).is_none() {
      ptrace::detach(nix_pid, None).ok();
      return Err("leader exited during attach".into());
    }

    let is32 = process_bitness(&proc(pid)).unwrap_or(64) == 32;
    let mut dr_adopted = false;
    let adopted = self.adopt_live_hw_slots(&live_hw_slots(pid, is32));
    if adopted > 0 {
      dr_adopted = true;
      eprintln!("[Accessor::attach] adopted {adopted} live hardware slot(s) from leader");
    }

    for slot in 0..4 {
      let _ = set_debug_reg(pid, slot, 0);
    }
    let _ = set_debug_reg(pid, DR7_SLOT, 0);

    // SEIZE + INTERRUPT every sibling thread and clear its debug registers so
    // hardware watchpoints can trap on accesses executed by any thread.  The
    // leader is kept first so exit detection is stable.
    let mut tids = crate::hw_threads::enumerate_tids(pid);
    tids.retain(|t| *t != pid);
    tids.sort_unstable();
    let mut threads = vec![pid];
    for tid in tids {
      match crate::hw_threads::seize_and_wait(tid) {
        Ok(false) => eprintln!("[Accessor::attach] sibling tid={tid} exited during attach"),
        Ok(true) => {
          if !dr_adopted {
            let adopted = self.adopt_live_hw_slots(&live_hw_slots(tid, is32));
            if adopted > 0 {
              dr_adopted = true;
              eprintln!("[Accessor::attach] adopted {adopted} live hardware slot(s) from tid={tid}");
            }
          }
          let _ = crate::hw_threads::clear_drs(tid);
          threads.push(tid);
        }
        Err(e) => eprintln!("[Accessor::attach] sibling tid={tid} skipped: {e}"),
      }
    }
    self.threads = threads;

    self.pid = Some(pid);
    self.bitness = Some(process_bitness(&proc(pid)).unwrap_or(64));
    self.endianness = process_endianness(&common::Process::Unix(pid)).ok();
    self.status = ProcessStatus::Paused;
    eprintln!("[Accessor::attach] SEIZE pid={pid} threads={:?}", self.threads);
    Ok(())
  }

  pub fn run(&mut self, path: &str, args: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    if self.pid.is_some() {
      return Err("Already attached to a process".into());
    }

    match unsafe { fork()? } {
      ForkResult::Child => {
        ptrace::traceme()?;
        let cpath = CString::new(path).unwrap();
        let mut cargs: Vec<CString> = Vec::with_capacity(args.len() + 1);
        cargs.push(CString::new(path).unwrap());
        for a in args {
          cargs.push(CString::new(*a).unwrap());
        }
        let _ = execvp(&cpath, &cargs);
        unsafe { nix::libc::_exit(1) }
      }
      ForkResult::Parent { child } => {
        let pid = child.as_raw();
        self.pid = Some(pid);
        self.threads = vec![pid];
        self.bitness = Some(process_bitness(&proc(pid)).unwrap_or(64));
        self.endianness = process_endianness(&common::Process::Unix(pid)).ok();
        let mut status: i32 = 0;
        unsafe {
          nix::libc::waitpid(pid, &mut status, nix::libc::WUNTRACED);
        }
        if !nix::libc::WIFSTOPPED(status) {
          self.pid = None;
          return Err("Child process failed to start".into());
        }
        self.status = ProcessStatus::Paused;
        self.current_address = 0;
        Ok(())
      }
    }
  }

  pub fn detach(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached to any process")?;

    let bp_ids: Vec<u64> = self.breakpoints.iter().map(|b| b.id).collect();
    for id in bp_ids {
      self.remove_bp(id)?;
    }

    // PTRACE_DETACH requires each tracee be in a ptrace-stop.  With SEIZE
    // there is no group-stop to release; INTERRUPT any running thread to
    // bring it to an individual PTRACE_EVENT_STOP first.
    for tid in self.threads.clone() {
      if crate::hw_threads::proc_state_char(tid) != Some('t') {
        let _ = crate::hw_threads::interrupt_tid(tid);
      }
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    for tid in self.threads.clone() {
      loop {
        if crate::hw_threads::is_ptrace_stopped(tid) || crate::hw_threads::proc_state_char(tid).is_none() {
          break;
        }
        if crate::hw_threads::waitpid_wnohang(tid).is_some() {
          break;
        }
        if std::time::Instant::now() > deadline {
          eprintln!("[Accessor::detach] tid={tid} did not reach ptrace-stop");
          break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
      }
    }

    // Clear debug registers and detach every thread.
    for tid in self.threads.clone() {
      let _ = crate::hw_threads::clear_drs(tid);
      if let Err(e) = ptrace::detach(pid2nix(tid), None) {
        eprintln!("[Accessor::detach] detach tid={tid} failed: {e}");
      }
    }
    self.threads.clear();

    self.pid = None;
    self.status = ProcessStatus::Dead;
    self.hw_slots = [None, None, None, None];
    self.thread_hw_bps.clear();
    self.last_bp_hit = None;
    self.trace_tid = None;
    self.trace_freeze_others = false;
    Ok(())
  }

  /// Pause the target if it is currently running and return `true`
  /// so the caller can restore the original state.
  fn ensure_paused(&mut self) -> Result<bool, Box<dyn std::error::Error>> {
    let was_running = self.status != ProcessStatus::Paused;
    if was_running {
      self.pause()?;
    }
    Ok(was_running)
  }

  fn restore_pause(&mut self, was_running: bool) -> Result<(), Box<dyn std::error::Error>> {
    if was_running {
      self.resume()?;
    }
    Ok(())
  }

  pub fn place_bp(&mut self, address: usize) -> Result<u64, Box<dyn std::error::Error>> { self.place_sw_bp(address) }

  pub fn place_sw_bp(&mut self, address: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let was_running = self.ensure_paused()?;
    let result = self.place_sw_bp_inner(pid, address);
    self.restore_pause(was_running)?;
    result
  }

  fn place_sw_bp_inner(&mut self, pid: i32, address: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let word = read_word(pid, address)?;
    let original_byte = (word & 0xFF) as u8;

    let modified = (word & !0xFF) | INT3 as u64;
    write_word(pid, address, modified)?;

    let id = self.next_id;
    self.next_id += 1;

    self.breakpoints.push(Breakpoint {
      id,
      address,
      bp_type: BpType::Software,
      size: 1,
      condition: None,
      enabled: true,
      hit_count: 0,
      hit_tallies: std::collections::HashMap::new(),
      hw_condition: None,
      original_byte,
      perf_fd: None,
      watchpoint: false,
      orphan: false,
      hits: Vec::new(),
    });

    Ok(id)
  }

  pub fn place_hw_bp(&mut self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let was_running = self.ensure_paused()?;
    let result = self.place_hw_bp_inner(pid, address, size, condition);
    self.restore_pause(was_running)?;
    result
  }

  pub fn place_hw_wp(&mut self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let was_running = self.ensure_paused()?;
    let id = self.place_hw_bp_inner(pid, address, size, condition)?;
    if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == id) {
      bp.watchpoint = true;
    }
    self.restore_pause(was_running)?;
    Ok(id)
  }

  fn place_hw_bp_inner(&mut self, _pid: i32, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    self.place_hw_bp_scoped(address, size, condition, None)
  }

  fn place_hw_bp_for_thread(&mut self, tid: i32, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    self.place_hw_bp_scoped(address, size, condition, Some(tid))
  }

  fn place_hw_bp_scoped(&mut self, address: usize, size: u8, condition: HwCondition, tid: Option<i32>) -> Result<u64, Box<dyn std::error::Error>> {
    let slot = self.hw_slots.iter().position(|s| s.is_none()).ok_or("No free hardware breakpoint slots (max 4)")?;

    if is_counting_condition(condition) {
      return Err("Use place_hw_pb for counting breakpoints".into());
    }

    // IA-32 / Intel-64 architecture constraints for debug registers:
    //   - Execution breakpoints MUST have LEN=00 (1 byte).
    //   - Valid sizes: 1, 2, 4, 8 bytes (data breakpoints only).
    let valid_sizes = [1, 2, 4, 8];
    if !valid_sizes.contains(&size) {
      return Err(format!("Invalid HW breakpoint size {size} — must be 1, 2, 4, or 8").into());
    }
    if condition == HwCondition::Execute && size != 1 {
      return Err(format!("Execution breakpoints require size=1, got {size}").into());
    }

    let id = self.next_id;
    self.next_id += 1;
    self.hw_slots[slot] = Some(id);
    if let Some(tid) = tid {
      self.thread_hw_bps.insert(id, tid);
    }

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

    match tid {
      Some(tid) => self.rearm_hw_threads(&[tid])?,
      None => self.rearm_hw_all()?,
    }

    Ok(id)
  }

  const PERF_EVENT_IOC_ENABLE: u64 = 0x2400;
  const PERF_EVENT_IOC_DISABLE: u64 = 0x2401;
  const PERF_EVENT_IOC_RESET: u64 = 0x2403;
  const PERF_FLAG_FD_CLOEXEC: u32 = 0x8;

  /// Derive the full DR0–DR3/DR7 image from the current hardware-breakpoint
  /// state so every thread can be programmed identically.  Counting (perf)
  /// breakpoints and disabled slots occupy no debug register.
  fn dr_image(&self) -> ([u64; 4], u64) {
    self.dr_image_for(None)
  }

  fn dr_image_for(&self, tid: Option<i32>) -> ([u64; 4], u64) {
    let is32 = self.bitness.unwrap_or(64) == 32;
    let mut img = crate::hw_watchpoints::DrImage::new(is32);
    for slot in 0..4 {
      let Some(bp_id) = self.hw_slots[slot] else { continue };
      if let Some(&owner) = self.thread_hw_bps.get(&bp_id) {
        if tid != Some(owner) {
          continue;
        }
      }
      let Some(bp) = self.breakpoints.iter().find(|b| b.id == bp_id) else { continue };
      if !bp.enabled {
        continue;
      }
      let condition = bp.hw_condition.unwrap_or(HwCondition::Execute);
      if is_counting_condition(condition) {
        continue;
      }
      img.arm(slot, bp.address as u64, bp.size, condition);
    }
    img.finish()
  }

  /// Write the current DR image into all attached threads (leader included).
  /// Threads that exited since the last arm (normal thread churn) are pruned
  /// first so a dead tid can't abort the re-arm.
  fn live_tid(&self) -> i32 {
    let leader = match self.pid {
      Some(pid) => pid,
      None => return 0,
    };
    let readable = |tid: i32| {
      !matches!(crate::hw_threads::proc_state_char(tid), None | Some('Z') | Some('X') | Some('x'))
        && get_regs(tid).is_ok()
    };
    if readable(leader) {
      return leader;
    }
    self.threads.iter().copied().find(|&tid| readable(tid)).unwrap_or(leader)
  }

  fn active_tid(&self) -> i32 {
    self.trace_tid.unwrap_or_else(|| self.live_tid())
  }

  fn trace_freeze_others(&self) -> bool {
    self.trace_freeze_others && self.is_tracing()
  }

  fn resume_other_threads(&self, tid: i32) {
    for other in self.threads.clone() {
      if other == tid {
        continue;
      }
      if let Err(e) = crate::hw_threads::cont_if_stopped(other) {
        eprintln!("[trace] resume other tid={other} failed: {e}");
      }
    }
  }

  fn stop_trace_tid(&self, tid: i32) -> Option<(i32, i32)> {
    if !crate::hw_threads::is_ptrace_stopped(tid) {
      let _ = crate::hw_threads::interrupt_tid(tid);
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let mut reaped = None;
    loop {
      if reaped.is_none() {
        reaped = crate::hw_threads::waitpid_wnohang(tid);
      }
      if crate::hw_threads::is_ptrace_stopped(tid) || crate::hw_threads::proc_state_char(tid).is_none() {
        break;
      }
      if std::time::Instant::now() >= deadline {
        break;
      }
      std::thread::sleep(std::time::Duration::from_millis(5));
    }
    reaped
  }

  fn prune_dead_threads(&mut self) {
    let leader = self.pid.unwrap_or(0);
    let dead: Vec<i32> = self
      .threads
      .iter()
      .copied()
      .filter(|&tid| {
        if tid == leader {
          return false;
        }
        matches!(crate::hw_threads::proc_state_char(tid), None | Some('Z') | Some('X') | Some('x'))
      })
      .collect();
    if !dead.is_empty() {
      eprintln!("[Accessor] pruning {} dead thread(s): {:?}", dead.len(), dead);
      self.threads.retain(|t| !dead.contains(t));
    }
  }

  fn sync_threads(&mut self) {
    self.prune_dead_threads();
    let Some(leader) = self.pid else { return };
    for tid in crate::hw_threads::enumerate_tids(leader) {
      if tid == leader || self.threads.contains(&tid) {
        continue;
      }
      if matches!(crate::hw_threads::proc_state_char(tid), None | Some('Z') | Some('X') | Some('x')) {
        continue;
      }
      if !crate::hw_threads::is_ptrace_stopped(tid) {
        if let Err(e) = crate::hw_threads::seize_and_wait(tid) {
          eprintln!("[Accessor] sync seize tid={tid} skipped: {e}");
          continue;
        }
      }
      let _ = crate::hw_threads::clear_drs(tid);
      self.threads.push(tid);
      eprintln!("[Accessor] synced new tid={tid}");
    }
  }

  fn rearm_hw_all(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    self.sync_threads();
    let tids = self.threads.clone();
    self.rearm_hw_threads(&tids)
  }

  fn rearm_hw_threads(&mut self, tids: &[i32]) -> Result<(), Box<dyn std::error::Error>> {
    for &tid in tids {
      let (dr, dr7) = self.dr_image_for(Some(tid));
      // A thread may have just exited (zombies still have a /proc entry until
      // reaped); POKEUSER then fails with ESRCH.  That is normal thread churn
      // and must not abort the re-arm of the remaining threads.
      if let Err(e) = crate::hw_threads::program_drs(tid, dr, dr7) {
        eprintln!("[Accessor] arm tid={tid}: {e} (skipping)");
      }
    }
    Ok(())
  }

  pub fn place_hw_pb(&mut self, address: usize, condition: HwCondition, _count: u64) -> Result<u64, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;

    if !is_counting_condition(condition) {
      return Err("Use place_hw_bp for non-counting hardware breakpoints".into());
    }

    let mut attr = PerfEventAttr::new();
    attr.type_ = PERF_TYPE_BREAKPOINT;
    attr.config = 0; // must be 0 for PERF_TYPE_BREAKPOINT
    attr.config1 = address as u64; // bp_addr
    attr.config2 = hw_bp_length_for_size(4); // bp_len
    attr.bp_type = bp_type_for_condition(condition);
    attr.sample_period = 1;
    attr.set_disabled_flag(true); // start disabled, enable via ioctl
    attr.set_exclude_kernel(true);

    let fd = match perf_event_open(&mut attr, pid, -1, -1, Self::PERF_FLAG_FD_CLOEXEC) {
      Ok(fd) => fd,
      Err(e) => {
        let errno = e.downcast_ref::<std::io::Error>().and_then(|io| io.raw_os_error());
        if errno == Some(nix::libc::EACCES) || errno == Some(nix::libc::EPERM) {
          // perf_event_paranoid blocks the free-running counter in this
          // environment.  Degrade to a resident DR-slot breakpoint with
          // matching access semantics: the trap path counts each hit itself,
          // so the counting feature still "works", just without its own
          // perf counter state.
          eprintln!("[Accessor] perf_event_open denied ({e}); degrading counting breakpoint to a resident DR breakpoint");
          let (degraded, size) = match condition {
            HwCondition::WriteCount => (HwCondition::Write, 4),
            HwCondition::ReadCount => (HwCondition::Read, 4),
            HwCondition::ExecuteCount => (HwCondition::Execute, 1),
            _ => (condition, 4),
          };
          return self.place_hw_bp(address, size, degraded);
        }
        return Err(format!("perf_event_open(pid={pid}, addr=0x{address:x}, cond={condition:?}) failed: {e}").into());
      }
    };

    let reset_cmd = Self::PERF_EVENT_IOC_RESET as nix::libc::c_ulong;
    let enable_cmd = Self::PERF_EVENT_IOC_ENABLE as nix::libc::c_ulong;
    let r = unsafe { nix::libc::ioctl(fd, reset_cmd, 0) };
    if r != 0 {
      let e = std::io::Error::last_os_error();
      return Err(format!("PERF_EVENT_IOC_RESET(pid={pid}, fd={fd}) failed: {e}").into());
    }
    let r = unsafe { nix::libc::ioctl(fd, enable_cmd, 0) };
    if r != 0 {
      let e = std::io::Error::last_os_error();
      unsafe {
        nix::libc::close(fd);
      }
      return Err(format!("PERF_EVENT_IOC_ENABLE(pid={pid}, fd={fd}) failed: {e}").into());
    }

    let id = self.next_id;
    self.next_id += 1;

    self.breakpoints.push(Breakpoint {
      id,
      address,
      bp_type: BpType::Hardware,
      size: 4,
      condition: None,
      enabled: true,
      hit_count: 0,
      hit_tallies: std::collections::HashMap::new(),
      hw_condition: Some(condition),
      original_byte: 0,
      perf_fd: Some(fd),
      watchpoint: false,
      orphan: false,
      hits: Vec::new(),
    });

    Ok(id)
  }

  pub fn get_hw_pb_count(&self, _bp_id: u64) -> Result<u64, Box<dyn std::error::Error>> { Err("Perf event fd tracking not yet implemented; read the fd directly from /proc/self/fd/".into()) }

  pub fn place_conditional_bp(&mut self, address: usize, condition: &str) -> Result<u64, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let id = self.place_sw_bp_inner(pid, address)?;

    if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == id) {
      bp.condition = Some(condition.to_string());
    }

    Ok(id)
  }

  pub fn remove_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;

    let idx = self.breakpoints.iter().position(|b| b.id == id).ok_or("Breakpoint not found")?;

    let needs_ptrace = {
      let bp = &self.breakpoints[idx];
      bp.enabled
    };

    let was_running = if needs_ptrace { self.ensure_paused()? } else { false };

    let bp = &self.breakpoints[idx];

    match bp.bp_type {
      BpType::Software => {
        if bp.enabled {
          let word = read_word(pid, bp.address)?;
          let restored = (word & !0xFF) | bp.original_byte as u64;
          write_word(pid, bp.address, restored)?;
        }
      }
      BpType::Hardware => {
        if bp.enabled {
          let _slot = self.hw_slots.iter().position(|s| *s == Some(id));
          if let Some(slot) = _slot {
            self.hw_slots[slot] = None;
          }
          self.thread_hw_bps.remove(&id);
        }
      }
    }

    self.breakpoints.remove(idx);
    if needs_ptrace {
      self.rearm_hw_all()?;
      self.restore_pause(was_running)?;
    }
    Ok(())
  }

  fn remove_temp_hw_bp(&mut self, id: u64, tid: i32) -> Result<(), Box<dyn std::error::Error>> {
    self.pid.ok_or("Not attached")?;
    let idx = self.breakpoints.iter().position(|b| b.id == id).ok_or("Breakpoint not found")?;
    if self.breakpoints[idx].bp_type != BpType::Hardware {
      return Err("Not a hardware breakpoint".into());
    }
    if self.breakpoints[idx].enabled {
      if let Some(slot) = self.hw_slots.iter().position(|s| *s == Some(id)) {
        self.hw_slots[slot] = None;
      }
    }
    self.thread_hw_bps.remove(&id);
    self.breakpoints.remove(idx);
    self.rearm_hw_threads(&[tid])
  }

  pub fn bp_list(&self) -> &[Breakpoint] { &self.breakpoints }

  pub fn registers(&self) -> Result<Registers, Box<dyn std::error::Error>> {
    self.pid.ok_or("Not attached")?;
    let r = get_regs(self.active_tid())?;
    Ok(Registers {
      rax: r.rax as u64,
      rbx: r.rbx as u64,
      rcx: r.rcx as u64,
      rdx: r.rdx as u64,
      rsi: r.rsi as u64,
      rdi: r.rdi as u64,
      rbp: r.rbp as u64,
      rsp: r.rsp as u64,
      r8: r.r8 as u64,
      r9: r.r9 as u64,
      r10: r.r10 as u64,
      r11: r.r11 as u64,
      r12: r.r12 as u64,
      r13: r.r13 as u64,
      r14: r.r14 as u64,
      r15: r.r15 as u64,
      rip: r.rip as u64,
      eflags: r.eflags as u64,
      cs: r.cs as u64,
      ss: r.ss as u64,
      ds: r.ds as u64,
      es: r.es as u64,
      fs: r.fs as u64,
      gs: r.gs as u64,
      fs_base: r.fs_base as u64,
      gs_base: r.gs_base as u64,
    })
  }

  pub fn read_memory(&self, address: usize, length: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    read_process_mem(pid, address, length)
  }

  pub fn disassemble(&self, address: u64, count: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> { self.disassemble_with_syntax(address, count, self.default_syntax) }

  /// The bitness of the code at `address`, which is the image's bitness and not
  /// necessarily the process's: a Wine WoW64 process is 64-bit while the 32-bit
  /// game mapped into it is decoded as 32-bit.
  pub fn resolved_bitness_for(&self, pid: i32, address: u64) -> Result<u32, Box<dyn std::error::Error>> { self.resolve_decode_bitness(pid, address) }

  fn resolve_decode_bitness(&self, pid: i32, address: u64) -> Result<u32, Box<dyn std::error::Error>> {
    let image = image_bitness(&common::Process::Unix(pid), address)?;
    let bitness = if let Some(b) = image {
      b
    } else if self.bitness != Some(32) {
      *self.wine_pe_bits.get_or_init(|| check_wine_pe_bitness(pid).or(self.bitness).unwrap_or(64))
    } else {
      self.bitness.unwrap_or(64)
    };
    if image.is_none() {
      static LOGGED: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);
      if LOGGED.swap(pid, std::sync::atomic::Ordering::Relaxed) != pid {
        eprintln!("[disasm][diag] pid={} addr={:#x} image_bitness=None self.bitness={:?} chosen={}", pid, address, self.bitness, bitness);
      }
    }
    Ok(bitness)
  }

  pub fn disassemble_with_syntax(&self, address: u64, count: usize, syntax: DisasmSyntax) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let bitness = self.resolve_decode_bitness(pid, address)?;
    let read_len = count.saturating_mul(15);
    let bytes = read_process_mem(pid, address as usize, read_len)?;

    let mut result = Vec::with_capacity(count);
    let mut decoder = Decoder::new(bitness, &bytes, DecoderOptions::NONE);
    decoder.set_ip(address);

    let mut formatter = match syntax {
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
    let pid = self.pid.ok_or("Not attached")?;
    let bitness = self.resolve_decode_bitness(pid, address)?;
    let max_instr_len: u64 = 15;
    let read_start = (address as usize).saturating_sub((instr_before + 1) as usize * max_instr_len as usize);
    let read_end = address as usize + (instr_after + 1) as usize * max_instr_len as usize;
    let read_len = read_end - read_start;
    let buf = read_process_mem(pid, read_start, read_len)?;
    if buf.is_empty() {
      return Ok(Vec::new());
    }

    // Anchor on the real instruction stream: walk backward from `address` with
    // the longest-terminating rule so the slices are genuine assembly, not
    // spurious tail-byte decodes (see lib::disassemble_around_anchored).
    Ok(crate::disassemble_around_anchored(&buf, read_start as u64, address, bitness, syntax, instr_before, instr_after))
  }

  pub fn hex_dump(&self, address: u64, length: usize, format: HexFormat, view: HexViewType) -> Result<Vec<HexLine>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let bytes = read_process_mem(pid, address as usize, length)?;
    let mut lines = Vec::new();

    for chunk in bytes.chunks(16) {
      let line_addr = address + (lines.len() as u64 * 16);

      let cells: Vec<HexCell> = chunk.iter().enumerate().map(|(j, &b)| HexCell { address: line_addr + j as u64, byte: b }).collect();

      let text = match format {
        HexFormat::Ascii => chunk.iter().map(|&b| if b.is_ascii_graphic() || b == b' ' { b as char } else { '.' }).collect(),
        HexFormat::Utf8 => String::from_utf8_lossy(chunk).to_string(),
        HexFormat::None => String::new(),
      };

      let values = hex_values_from_bytes_e(chunk, view, self.endianness());

      lines.push(HexLine { address: line_addr, cells, text, values });
    }

    Ok(lines)
  }

  pub fn write_value(&mut self, address: u64, view: HexViewType, value: &str) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let bytes = parse_value_as_bytes_e(value, view, self.endianness())?;
    let addr = address as usize;
    let original = read_process_mem(pid, addr, bytes.len())?;
    mm::write(&proc(pid), addr, &bytes)?;
    self.memory_edits.push(MemoryEdit { address: addr, original_bytes: original, new_bytes: bytes });
    Ok(())
  }

  pub fn memory_edits(&self) -> &[MemoryEdit] { &self.memory_edits }
  pub fn pop_memory_edit(&mut self) -> Option<MemoryEdit> { self.memory_edits.pop() }
  pub fn add_memory_edit(&mut self, edit: MemoryEdit) { self.memory_edits.push(edit); }
  pub fn remove_memory_edit(&mut self, index: usize) -> Option<MemoryEdit> { if index < self.memory_edits.len() { Some(self.memory_edits.remove(index)) } else { None } }
  pub fn set_breakpoints(&mut self, bps: Vec<Breakpoint>) { self.breakpoints = bps; }

  pub fn read_mem(&self, address: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    mm::read(&proc(pid), address, len)
  }

  pub fn write_bytes(&mut self, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    eprintln!("[dbg::write_bytes] pid={pid} addr=0x{address:x} len={} status={:?}", bytes.len(), self.status);
    let original = read_process_mem(pid, address, bytes.len())?;
    let was_running = self.ensure_paused()?;
    eprintln!("[dbg::write_bytes] paused (was_running={was_running}), calling mm::write");
    let r = mm::write(&proc(pid), address, bytes);
    eprintln!("[dbg::write_bytes] mm::write result={:?}, restoring pause", r.as_ref().map_err(|e| e.to_string()));
    self.restore_pause(was_running)?;
    eprintln!("[dbg::write_bytes] restore_pause done, checking r");
    r?;
    self.memory_edits.push(MemoryEdit { address, original_bytes: original, new_bytes: bytes.to_vec() });
    eprintln!("[dbg::write_bytes] SUCCESS pid={pid} addr=0x{address:x} len={}", bytes.len());
    Ok(())
  }

  pub fn undo_last_write(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let edit = self.memory_edits.pop().ok_or("No edits to undo")?;
    let pid = self.pid.ok_or("Not attached")?;
    mm::write(&proc(pid), edit.address, &edit.original_bytes)?;
    Ok(())
  }

  pub fn undo_write(&mut self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
    let edit = self.memory_edits.get(index).ok_or("Invalid edit index")?;
    let pid = self.pid.ok_or("Not attached")?;
    mm::write(&proc(pid), edit.address, &edit.original_bytes)?;
    if index + 1 == self.memory_edits.len() {
      self.memory_edits.pop();
    } else {
      self.memory_edits.remove(index);
    }
    Ok(())
  }

  pub fn assemble(&self, code: &str, address: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let bitness = crate::os::process_bitness(&common::Process::Unix(pid))?;
    let mut a = CodeAssembler::new(bitness)?;
    for line in code.split(';').map(|s| s.trim()).filter(|s| !s.is_empty()) {
      assemble_line(&mut a, line)?;
    }
    if bitness == 64 {
      if let Some(res) = crate::rip_fix_absolute_memory(&a, address) {
        return res;
      }
    }
    Ok(a.assemble(address)?)
  }

  pub fn read_stack(&self, count: usize) -> Result<Vec<(u64, u64)>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let regs = get_regs(pid)?;
    let rsp = regs.rsp as u64;

    let bytes = read_process_mem(pid, rsp as usize, count * 8)?;
    let mut result = Vec::with_capacity(count);

    for i in 0..count {
      let addr = rsp + (i as u64 * 8);
      let mut arr = [0u8; 8];
      arr.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
      let val = u64::from_ne_bytes(arr);
      result.push((addr, val));
    }

    Ok(result)
  }

  pub fn current_address(&self) -> u64 { self.current_address }

  pub fn go_to_address(&mut self, address: u64) { self.current_address = address; }

  // ── typed writes with edit tracking ──

  pub fn write_u8(&mut self, address: usize, value: u8) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_u16(&mut self, address: usize, value: u16) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_u32(&mut self, address: usize, value: u32) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_u64(&mut self, address: usize, value: u64) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_f32(&mut self, address: usize, value: f32) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_f64(&mut self, address: usize, value: f64) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_ptr(&mut self, address: usize, value: usize) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }

  // ── navigation history ──

  pub fn push_nav(&mut self, pane: NavPane, addr: u64, label: String) { self.nav.get_mut(pane).push(addr, label); }
  pub fn nav_back(&mut self, pane: NavPane) -> Option<u64> { self.nav.get_mut(pane).back() }
  pub fn nav_forward(&mut self, pane: NavPane) -> Option<u64> { self.nav.get_mut(pane).forward() }
  pub fn nav_history(&self, pane: NavPane) -> &[(u64, String)] { self.nav.get(pane).entries() }
  pub fn nav_index(&self, pane: NavPane) -> usize { self.nav.get(pane).index() }
  pub fn nav_can_back(&self, pane: NavPane) -> bool { self.nav.get(pane).can_back() }
  pub fn nav_can_forward(&self, pane: NavPane) -> bool { self.nav.get(pane).can_forward() }

  pub fn set_rip(&mut self, address: u64) -> Result<u64, Box<dyn std::error::Error>> {
    self.pid.ok_or("Not attached")?;
    let tid = self.active_tid();
    let mut r = get_regs(tid)?;
    let old = r.rip;
    r.rip = address;
    set_regs(tid, r)?;
    Ok(old)
  }

  pub fn set_registers(&mut self, regs: &Registers) -> Result<(), Box<dyn std::error::Error>> {
    self.pid.ok_or("Not attached")?;
    let tid = self.active_tid();
    let mut r = get_regs(tid)?;
    r.rax = regs.rax;
    r.rbx = regs.rbx;
    r.rcx = regs.rcx;
    r.rdx = regs.rdx;
    r.rsi = regs.rsi;
    r.rdi = regs.rdi;
    r.rbp = regs.rbp;
    r.rsp = regs.rsp;
    r.r8 = regs.r8;
    r.r9 = regs.r9;
    r.r10 = regs.r10;
    r.r11 = regs.r11;
    r.r12 = regs.r12;
    r.r13 = regs.r13;
    r.r14 = regs.r14;
    r.r15 = regs.r15;
    r.rip = regs.rip;
    r.eflags = regs.eflags;
    r.cs = regs.cs;
    r.ss = regs.ss;
    r.ds = regs.ds;
    r.es = regs.es;
    r.fs = regs.fs;
    r.gs = regs.gs;
    r.fs_base = regs.fs_base;
    r.gs_base = regs.gs_base;
    set_regs(tid, r)?;
    Ok(())
  }

  pub fn fpu_state(&self) -> Result<FpuState, Box<dyn std::error::Error>> {
    self.pid.ok_or("Not attached")?;
    crate::fpu::read_fpu_state(self.active_tid())
  }

  pub fn set_fpu_state(&mut self, state: &FpuState) -> Result<(), Box<dyn std::error::Error>> {
    self.pid.ok_or("Not attached")?;
    let tid = self.active_tid();

    let mut buf = vec![0u8; 8192];
    let mut iov = nix::libc::iovec { iov_base: buf.as_mut_ptr() as *mut nix::libc::c_void, iov_len: buf.len() };
    let ret = unsafe { nix::libc::ptrace(nix::libc::PTRACE_GETREGSET, tid, NT_X86_XSTATE, &mut iov as *mut nix::libc::iovec) };
    if ret >= 0 {
      buf.truncate(iov.iov_len);

      // MXCSR at bytes 24-28
      if buf.len() >= 28 {
        buf[24..28].copy_from_slice(&state.mxcsr.to_ne_bytes());
      }
      // XMM registers at bytes 160-415 (16 regs × 16 bytes)
      for i in 0..16 {
        let off = 160 + i * 16;
        if off + 16 <= buf.len() {
          buf[off..off + 16].copy_from_slice(&state.xmm[i]);
        }
      }

      if buf.len() >= 528 {
        let xstate_bv = u64::from_ne_bytes(buf[512..520].try_into().unwrap());
        let xcomp_bv = u64::from_ne_bytes(buf[520..528].try_into().unwrap());
        let compacted = (xcomp_bv >> 63) != 0;
        let layout = crate::fpu::XsaveLayout::new();

        // YMM upper halves (bit 2)
        if xstate_bv & (1 << 2) != 0 {
          let ymm_off = if compacted { crate::fpu::compacted_offset(xstate_bv, 2) } else { layout.ymm_hi128 };
          if let Some(base) = ymm_off {
            for i in 0..16 {
              let off = base + i * 16;
              if off + 16 <= buf.len() {
                buf[off..off + 16].copy_from_slice(&state.ymm[i][16..32]);
              }
            }
          }
        }

        // Opmask registers (bit 5)
        if xstate_bv & (1 << 5) != 0 {
          let k_off = if compacted { crate::fpu::compacted_offset(xstate_bv, 5) } else { layout.opmask };
          if let Some(base) = k_off {
            for i in 0..8 {
              let off = base + i * 8;
              if off + 8 <= buf.len() {
                buf[off..off + 8].copy_from_slice(&state.opmask[i].to_ne_bytes());
              }
            }
          }
        }

        // ZMM upper halves (bit 6)
        if xstate_bv & (1 << 6) != 0 {
          let zmm_off = if compacted { crate::fpu::compacted_offset(xstate_bv, 6) } else { layout.zmm_hi256 };
          if let Some(base) = zmm_off {
            for i in 0..16 {
              let off = base + i * 32;
              if off + 32 <= buf.len() {
                buf[off..off + 32].copy_from_slice(&state.zmm[i][32..64]);
              }
            }
          }
        }

        // hi16 ZMM registers (bit 7)
        if xstate_bv & (1 << 7) != 0 {
          let hi_off = if compacted { crate::fpu::compacted_offset(xstate_bv, 7) } else { layout.hi16_zmm };
          if let Some(base) = hi_off {
            for i in 0..16 {
              let off = base + i * 64;
              if off + 64 <= buf.len() {
                buf[off..off + 64].copy_from_slice(&state.zmm[i + 16]);
              }
            }
          }
        }
      }

      let mut write_iov = nix::libc::iovec { iov_base: buf.as_ptr() as *mut nix::libc::c_void, iov_len: buf.len() };
      let wret = unsafe { nix::libc::ptrace(nix::libc::PTRACE_SETREGSET, tid, NT_X86_XSTATE, &mut write_iov as *mut nix::libc::iovec) };
      if wret < 0 {
        return Err("Failed to write XSAVE state".into());
      }
      Ok(())
    } else {
      // Fallback: write legacy FPU + XMM via NT_PRFPREG
      let mut fp: nix::libc::user_fpregs_struct = unsafe { std::mem::zeroed() };
      let mut fiov = nix::libc::iovec {
        iov_base: &mut fp as *mut _ as *mut nix::libc::c_void,
        iov_len: std::mem::size_of::<nix::libc::user_fpregs_struct>(),
      };
      let fret = unsafe { nix::libc::ptrace(nix::libc::PTRACE_GETREGSET, tid, NT_PRFPREG, &mut fiov as *mut nix::libc::iovec) };
      if fret < 0 {
        return Err("Failed to read legacy FPU state".into());
      }
      fp.mxcsr = state.mxcsr;
      for i in 0..16 {
        let base = i * 4;
        for j in 0..4 {
          fp.xmm_space[base + j] = u32::from_ne_bytes(state.xmm[i][j * 4..(j + 1) * 4].try_into().unwrap());
        }
      }
      let mut write_fiov = nix::libc::iovec {
        iov_base: &mut fp as *mut _ as *mut nix::libc::c_void,
        iov_len: std::mem::size_of::<nix::libc::user_fpregs_struct>(),
      };
      let wret = unsafe { nix::libc::ptrace(nix::libc::PTRACE_SETREGSET, tid, NT_PRFPREG, &mut write_fiov as *mut nix::libc::iovec) };
      if wret < 0 {
        return Err("Failed to write legacy FPU state".into());
      }
      Ok(())
    }
  }

  pub fn enable_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;

    let idx = self.breakpoints.iter().position(|b| b.id == id).ok_or("Breakpoint not found")?;

    if self.breakpoints[idx].enabled {
      return Ok(());
    }

    let bp_type = self.breakpoints[idx].bp_type;
    let address = self.breakpoints[idx].address;
    let hw_condition = self.breakpoints[idx].hw_condition;

    let was_running = self.ensure_paused()?;

    match bp_type {
      BpType::Software => {
        let word = read_word(pid, address)?;
        let modified = (word & !0xFF) | INT3 as u64;
        write_word(pid, address, modified)?;
        self.breakpoints[idx].enabled = true;
      }
      BpType::Hardware => {
        let cond = hw_condition.unwrap_or(HwCondition::Execute);
        if !is_counting_condition(cond) {
          let slot = self.hw_slots.iter().position(|s| s.is_none()).ok_or("No free hardware breakpoint slots")?;
          self.hw_slots[slot] = Some(id);
          self.breakpoints[idx].enabled = true;
          self.rearm_hw_all()?;
        }
      }
    }

    self.restore_pause(was_running)?;
    Ok(())
  }

  pub fn disable_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;

    let idx = self.breakpoints.iter().position(|b| b.id == id).ok_or("Breakpoint not found")?;

    if !self.breakpoints[idx].enabled {
      return Ok(());
    }

    let bp_type = self.breakpoints[idx].bp_type;
    let address = self.breakpoints[idx].address;
    let original_byte = self.breakpoints[idx].original_byte;
    let hw_condition = self.breakpoints[idx].hw_condition;

    let was_running = self.ensure_paused()?;

    match bp_type {
      BpType::Software => {
        let word = read_word(pid, address)?;
        let restored = (word & !0xFF) | original_byte as u64;
        write_word(pid, address, restored)?;
        self.breakpoints[idx].enabled = false;
      }
      BpType::Hardware => {
        let cond = hw_condition.unwrap_or(HwCondition::Execute);
        if !is_counting_condition(cond) {
          let slot = self.hw_slots.iter().position(|s| *s == Some(id));
          if let Some(slot) = slot {
            self.hw_slots[slot] = None;
          }
          self.breakpoints[idx].enabled = false;
          self.rearm_hw_all()?;
        }
      }
    }

    self.restore_pause(was_running)?;
    Ok(())
  }

  /// End the debugee.
  ///
  /// The Std backend either owns the process (when it was started through
  /// `run`) or holds it under ptrace, so a host `SIGKILL` is the direct
  /// mechanism -- it reaches every thread at once, which is what "terminate the
  /// process" means, and does not depend on which thread happens to be stopped.
  /// `PTRACE_KILL` is deliberately not used: it only kills the traced thread.
  pub fn terminate(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    unsafe {
      nix::libc::kill(pid, nix::libc::SIGKILL);
    }
    // Reap it if it is our own child (started through `run`); a process we
    // merely attached to is reaped by its real parent, and `waitpid` here
    // returns `ECHILD`.  A short bounded wait lets an immediate relaunch see
    // the old pid gone instead of racing it.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
      let mut status: i32 = 0;
      let ret = unsafe { nix::libc::waitpid(pid, &mut status, nix::libc::WNOHANG) };
      if ret == pid {
        break;
      }
      if ret < 0 {
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(nix::libc::ECHILD) {
          break;
        }
      }
      if std::time::Instant::now() >= deadline {
        break;
      }
      std::thread::sleep(std::time::Duration::from_millis(10));
    }
    self.pid = None;
    self.status = ProcessStatus::Dead;
    Ok(())
  }

  fn continue_target(&mut self, force: bool) -> Result<(), Box<dyn std::error::Error>> {
    self.pid.ok_or("Not attached")?;

    // Let watchpoint traps auto-resume again; a trap suspended at pause time
    // (kept stopped) re-fires through the normal RF path on the next cont.
    self.wp_suspended = false;

    if force {
      if let Err(e) = self.step_over_bp_if_needed() {
        eprintln!("[Accessor::resume] step-over cleanup failed (forced): {e}");
      }
    } else {
      self.step_over_bp_if_needed()?;
    }

    let live = self.live_tid();
    let states: Vec<(i32, Option<char>)> = self.threads.iter().copied().map(|tid| (tid, crate::hw_threads::proc_state_char(tid))).collect();
    eprintln!("[Accessor::resume] live_tid={live} states={states:?}");

    // With SEIZE there is no group-stop: PTRACE_CONT alone resumes each
    // thread, and no SIGCONT is needed (or wanted — it would produce bogus
    // WIFCONTINUED events).
    for tid in self.threads.clone() {
      if tid == live { continue; }
      if let Err(e) = crate::hw_threads::cont_if_stopped(tid) {
        if !force { eprintln!("[Accessor::resume] cont tid={tid} failed: {e}"); }
      }
    }

    if let Err(e) = crate::hw_threads::cont_if_stopped(live) {
      if force {
        eprintln!("[Accessor::resume] PTRACE_CONT failed (forced): {e}");
      } else {
        return Err(e.into());
      }
    }
    self.status = ProcessStatus::Running;
    Ok(())
  }

  pub fn resume(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    self.continue_target(false)
  }

  fn stop_threads_except(&mut self, except: Option<i32>) -> Option<(i32, i32)> {
    let leader = self.pid?;
    let threads: Vec<i32> = self
      .threads
      .iter()
      .copied()
      .filter(|&tid| Some(tid) != except)
      .collect();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    for tid in &threads {
      if crate::hw_threads::proc_state_char(*tid) != Some('t') {
        let _ = crate::hw_threads::interrupt_tid(*tid);
      }
    }
    let mut leader_exit = None;
    for tid in &threads {
      loop {
        match crate::hw_threads::waitpid_wnohang(*tid) {
          Some((r, status)) if r == *tid => {
            if nix::libc::WIFEXITED(status) || nix::libc::WIFSIGNALED(status) {
              if *tid == leader && leader_exit.is_none() {
                leader_exit = Some((*tid, status));
              }
              break;
            }
            break;
          }
          _ => {
            if crate::hw_threads::is_ptrace_stopped(*tid) || crate::hw_threads::proc_state_char(*tid).is_none() {
              break;
            }
            if std::time::Instant::now() > deadline {
              eprintln!("[Accessor] tid={tid} did not reach ptrace-stop");
              break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
          }
        }
      }
    }
    leader_exit
  }

  pub fn pause(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    // Set BEFORE interrupting: any watchpoint trap handled during the stop
    // window must not auto-resume (that would un-pause the storm).
    self.wp_suspended = true;
    eprintln!("[Accessor::pause] pid={} status={:?}", pid, self.status);

    if let Ok(stat) = std::fs::read_to_string(format!("/proc/{}/stat", pid)) {
      if let Some(end) = stat.rfind(')') {
        let state = stat[end + 1..].trim();
        eprintln!("[Accessor::pause] /proc/{}/stat state: {:?}", pid, state);
        if state.starts_with('t') {
          eprintln!("[Accessor::pause] already in ptrace-stop, status -> Paused");
          self.status = ProcessStatus::Paused;
          return Ok(());
        }
        if state.starts_with('Z') || state.starts_with('X') {
          eprintln!("[Accessor::pause] process is dead (state={:?})", state);
          self.pid = None;
          self.status = ProcessStatus::Dead;
          return Err("process is dead".into());
        }
      }
    } else {
      eprintln!("[Accessor::pause] cannot read /proc/{}/stat, marking dead", pid);
      self.pid = None;
      self.status = ProcessStatus::Dead;
      return Err("process is gone".into());
    }

    if let Some((exit_pid, status)) = self.stop_threads_except(None) {
      self.pid = None;
      self.status = ProcessStatus::Dead;
      self.pending_exit = if nix::libc::WIFEXITED(status) {
        Some(DebugEvent::ProcessExited { pid: exit_pid, exit_code: nix::libc::WEXITSTATUS(status) })
      } else {
        Some(DebugEvent::ProcessSignaled { pid: exit_pid, signal: nix::libc::WTERMSIG(status) })
      };
      return Err("process exited during pause".into());
    }
    self.status = ProcessStatus::Paused;
    Ok(())
  }

  pub fn allocate(&mut self, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    eprintln!("[Accessor::allocate] size={} pid={} status={:?}", size, pid, self.status);
    if self.status != ProcessStatus::Paused {
      eprintln!("[Accessor::allocate] calling pause()");
      self.pause()?;
      eprintln!("[Accessor::allocate] pause() ok, status now {:?}", self.status);
    }
    let r = self.pool.allocate(pid, size);
    eprintln!("[Accessor::allocate] pool.allocate result: {:?}", r.as_ref().map(|a| format!("{:#x}", a)));
    r
  }

  /// Allocate `size` bytes near `target_addr` (±2 GB), so relative
  /// jumps/calls from that area can reach the allocation.
  pub fn allocate_near(&mut self, size: usize, target_addr: u64) -> Result<u64, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    eprintln!("[Accessor::allocate_near] size={} target={:#x} pid={} status={:?}", size, target_addr, pid, self.status);
    if self.status != ProcessStatus::Paused {
      eprintln!("[Accessor::allocate_near] calling pause()");
      self.pause()?;
      eprintln!("[Accessor::allocate_near] pause() ok, status now {:?}", self.status);
    }
    let r = self.pool.allocate_near(pid, size, target_addr);
    eprintln!("[Accessor::allocate_near] pool.allocate_near result: {:?}", r.as_ref().map(|a| format!("{:#x}", a)));
    r
  }

  /// Look up the size of the VMA containing `address` from `/proc/pid/maps`.
  fn find_vma_size(pid: i32, address: usize) -> Result<usize, Box<dyn std::error::Error>> {
    let maps = std::fs::read_to_string(format!("/proc/{pid}/maps")).map_err(|e| format!("failed to read /proc/{pid}/maps: {e}"))?;
    for line in maps.lines() {
      let mut parts = line.split_whitespace();
      let range = match parts.next() {
        Some(r) => r,
        None => continue,
      };
      let mut addrs = range.split('-');
      let start = usize::from_str_radix(addrs.next().ok_or("bad map entry")?, 16)?;
      let end = usize::from_str_radix(addrs.next().ok_or("bad map entry")?, 16)?;
      if address >= start && address < end {
        return Ok(end - start);
      }
    }
    Err(format!("address {:#x} not found in /proc/{pid}/maps", address).into())
  }

  pub fn deallocate(&mut self, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    if self.status != ProcessStatus::Paused {
      self.pause()?;
    }
    match self.pool.deallocate(pid, address) {
      Ok(()) => return Ok(()),
      Err(_) => {}
    }
    // Address not tracked in pool — direct munmap.
    // This happens on DISABLE when the ENABLE script's Accessor clone handled
    // the original allocation but the clone's pool was not merged.
    let actual_size = if size > 0 { size } else { Self::find_vma_size(pid, address as usize)? };
    let proc = common::Process::Unix(pid);
    mm::deallocate_paused(&proc, address, actual_size)
  }

  /// Return a reference to the tracked allocation list.
  pub fn allocations(&self) -> &[(u64, usize)] { self.pool.allocations() }

  /// Free a single tracked allocation by its index in the list.
  pub fn free_allocation(&mut self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
    let (addr, _) = self.pool.allocations().get(index).copied().ok_or("Allocation index out of range")?;
    let pid = self.pid.ok_or("Not attached")?;
    self.pool.deallocate(pid, addr)
  }

  /// Free all tracked allocations via munmap, then remove them from the list.
  pub fn free_allocations(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let pid = match self.pid {
      Some(p) => p,
      None => return Ok(()),
    };
    self.pool.free_all(pid);
    Ok(())
  }

  /// Merge another Accessor's pool state into this one.
  ///
  /// Used after a script's Accessor clone has allocated/freed memory so the
  /// global Accessor stays in sync and subsequent scripts (e.g. DISABLE) can
  /// find their allocations.
  pub fn merge_pool(&mut self, other: &mut Self) { self.pool.merge(&mut other.pool); }

  /// Encode a 5-byte near relative jmp (E9 + rel32) from `from` to `to`.
  fn encode_near_jmp(from: u64, to: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let rel = (to as i64).wrapping_sub(from as i64).wrapping_sub(5);
    if rel > i32::MAX as i64 || rel < i32::MIN as i64 {
      return Err(format!("Near jmp from 0x{from:x} to 0x{to:x} out of range (±2GB)").into());
    }
    let mut code = vec![0xE9];
    code.extend_from_slice(&(rel as i32).to_le_bytes());
    Ok(code)
  }

  /// Encode a 12-byte far jmp (mov rax, imm64; jmp rax).
  fn encode_far_jmp(to: u64) -> Vec<u8> {
    let mut code = vec![0x48, 0xB8]; // movabs rax, imm64
    code.extend_from_slice(&to.to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
    code
  }

  /// Find a hook by name, address, or index.
  fn find_hook(&self, lookup: &HookLookup) -> Result<(usize, &HookInfo), Box<dyn std::error::Error>> {
    match lookup {
      HookLookup::Name(name) => self.hooks.iter().enumerate().find(|(_, h)| h.name == *name).ok_or_else(|| format!("Hook '{}' not found", name).into()),
      HookLookup::Address(addr) => self.hooks.iter().enumerate().find(|(_, h)| h.address == *addr).ok_or_else(|| format!("Hook at 0x{addr:x} not found").into()),
      HookLookup::Index(idx) => self.hooks.get(*idx).map(|h| (*idx, h)).ok_or_else(|| format!("Hook index {idx} out of range").into()),
    }
  }

  fn find_hook_index(&self, lookup: &HookLookup) -> Result<usize, Box<dyn std::error::Error>> {
    match lookup {
      HookLookup::Name(name) => self.hooks.iter().position(|h| h.name == *name).ok_or_else(|| format!("Hook '{}' not found", name).into()),
      HookLookup::Address(addr) => self.hooks.iter().position(|h| h.address == *addr).ok_or_else(|| format!("Hook at 0x{addr:x} not found").into()),
      HookLookup::Index(idx) => {
        if *idx >= self.hooks.len() {
          return Err(format!("Hook index {idx} out of range").into());
        }
        Ok::<usize, Box<dyn std::error::Error>>(*idx)
      }
    }
  }

  pub fn place_hook(&mut self, mut info: HookInfo) -> Result<(), Box<dyn std::error::Error>> {
    if self.hooks.iter().any(|h| h.address == info.address) {
      return Err(format!("Hook already exists at address 0x{:x}", info.address).into());
    }
    if info.typ == HookType::Detour && self.hooks.iter().any(|h| h.name == info.name) {
      return Err(format!("Hook with name '{}' already exists", info.name).into());
    }

    let pid = self.pid.ok_or("Not attached")?;
    if self.status != ProcessStatus::Paused {
      self.pause()?;
    }
    let proc = common::Process::Unix(pid);

    let code_bytes = self.assemble(&info.assembly, info.address as u64)?;

    match info.typ {
      HookType::Patch => {
        let org = mm::read(&proc, info.address, code_bytes.len())?;
        info.org_bytes = org;
        mm::write(&proc, info.address, &code_bytes)?;
        info.jmp_size = 0;
        info.jumping_address = info.address;
        info.trampoline_size = 0;
      }
      HookType::Detour | HookType::DetourNoOrg => {
        let jmp_size: usize = 5;
        let org = mm::read(&proc, info.address, jmp_size)?;
        info.org_bytes = org.clone();

        let mut trampoline = code_bytes.clone();

        if info.typ == HookType::Detour {
          trampoline.extend_from_slice(&org);
        }

        let ret_addr = (info.address + jmp_size) as u64;
        let trampoline_size = trampoline.len() + 12; // reserve room for far jmp
        let trampoline_addr = mm::allocate_near(&proc, info.address as u64, trampoline_size)?;

        let rel = (trampoline_addr as i64).wrapping_sub(info.address as i64).wrapping_sub(5);
        if rel > i32::MAX as i64 || rel < i32::MIN as i64 {
          let jmp_to_trampoline = Self::encode_far_jmp(trampoline_addr);
          let trampoline_jmp_back = Self::encode_far_jmp(ret_addr);
          trampoline.extend_from_slice(&trampoline_jmp_back);
          mm::write(&proc, trampoline_addr as usize, &trampoline)?;
          mm::write(&proc, info.address, &jmp_to_trampoline)?;
          info.jmp_size = jmp_to_trampoline.len();
        } else {
          let jmp_to_trampoline = Self::encode_near_jmp(info.address as u64, trampoline_addr)?;
          let trampoline_jmp_back = Self::encode_near_jmp(trampoline_addr + trampoline.len() as u64, ret_addr)?;
          trampoline.extend_from_slice(&trampoline_jmp_back);
          mm::write(&proc, trampoline_addr as usize, &trampoline)?;
          mm::write(&proc, info.address, &jmp_to_trampoline)?;
          info.jmp_size = jmp_size;
        }

        info.jumping_address = trampoline_addr as usize;
        info.trampoline_size = trampoline_size as usize;
      }
    }

    info.enabled = true;
    self.hooks.push(info);
    Ok(())
  }

  pub fn remove_hook(&mut self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    let idx = self.find_hook_index(&lookup)?;
    let info = self.hooks[idx].clone();
    if info.enabled {
      self.disable_hook_inner(&info)?;
    }
    if info.trampoline_size > 0 {
      let pid = self.pid.ok_or("Not attached")?;
      let proc = common::Process::Unix(pid);
      let _ = mm::deallocate_paused(&proc, info.jumping_address as u64, info.trampoline_size);
    }
    self.hooks.remove(idx);
    Ok(())
  }

  fn enable_hook_inner(&self, info: &HookInfo) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let proc = common::Process::Unix(pid);

    match info.typ {
      HookType::Patch => {
        let code_bytes = self.assemble(&info.assembly, info.address as u64)?;
        mm::write(&proc, info.address, &code_bytes)?;
      }
      HookType::Detour | HookType::DetourNoOrg => {
        let jmp_addr = info.jumping_address as u64;
        if info.jmp_size <= 5 {
          let jmp = Self::encode_near_jmp(info.address as u64, jmp_addr)?;
          mm::write(&proc, info.address, &jmp)?;
        } else {
          let jmp = Self::encode_far_jmp(jmp_addr);
          mm::write(&proc, info.address, &jmp)?;
        }
      }
    }
    Ok(())
  }

  fn disable_hook_inner(&self, info: &HookInfo) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let proc = common::Process::Unix(pid);
    mm::write(&proc, info.address, &info.org_bytes)?;
    Ok(())
  }

  pub fn enable_hook(&mut self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    let idx = self.find_hook_index(&lookup)?;
    if self.hooks[idx].enabled {
      return Ok(());
    }
    let info = self.hooks[idx].clone();
    self.enable_hook_inner(&info)?;
    self.hooks[idx].enabled = true;
    Ok(())
  }

  pub fn disable_hook(&mut self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    let idx = self.find_hook_index(&lookup)?;
    if !self.hooks[idx].enabled {
      return Ok(());
    }
    let info = self.hooks[idx].clone();
    self.disable_hook_inner(&info)?;
    self.hooks[idx].enabled = false;
    Ok(())
  }

  pub fn get_hook(&self, lookup: &HookLookup) -> Option<HookInfo> { self.find_hook(lookup).ok().map(|(_, h)| h.clone()) }

  pub fn hooks(&self) -> &[HookInfo] { &self.hooks }

  pub fn step_in(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;

    self.step_over_bp_if_needed()?;

    ptrace::step(pid2nix(pid), None)?;
    self.status = ProcessStatus::Running;
    self.step_pending = true;
    let result = self.wait_for_event();
    self.step_pending = false;
    let event = result?;
    if !matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
      self.status = ProcessStatus::Paused;
    }
    Ok(event)
  }

  pub fn step_over(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    self.step_over_with_mode_timeout(TraceBreakpointMode::Software, 0)
  }

  pub fn step_over_with_mode(&mut self, mode: TraceBreakpointMode) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    self.step_over_with_mode_timeout(mode, 0)
  }

  fn step_over_settle(&mut self, expected_tid: i32, stop_expected: bool) {
    if self.trace_freeze_others() {
      let except = if stop_expected { None } else { Some(expected_tid) };
      let _ = self.stop_threads_except(except);
    } else if stop_expected {
      let _ = self.stop_trace_tid(expected_tid);
    }
    if self.pid.is_some() {
      self.status = ProcessStatus::Paused;
    }
  }

  fn wait_for_step_over_return(
    &mut self,
    expected_tid: i32,
    expected_bp_id: u64,
    mode: TraceBreakpointMode,
    call_address: u64,
    return_address: u64,
    timeout_ms: u64,
  ) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let freeze = self.trace_freeze_others();
    eprintln!("[trace] step-over: resume tid={expected_tid} bp_id={expected_bp_id} mode={mode:?} freeze_others={freeze}");
    if let Err(e) = crate::hw_threads::cont_if_stopped(expected_tid) {
      return Err(e.into());
    }
    let deadline = (timeout_ms > 0).then(|| std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms));
    loop {
      match self.try_wait_for_event_with_tid()? {
        Some((tid, event)) => {
          let hit = tid == expected_tid
            && match (&event, mode) {
              (DebugEvent::HwBreakpointHit { bp_id, .. }, TraceBreakpointMode::Hardware) => *bp_id == expected_bp_id,
              (DebugEvent::BreakpointHit { bp_id, .. }, TraceBreakpointMode::Software) => *bp_id == expected_bp_id,
              _ => false,
            };
          if hit {
            self.step_over_settle(expected_tid, false);
            eprintln!("[trace] step-over return hit: tid={tid} bp_id={expected_bp_id} event={event:?}");
            return Ok(event);
          }
          if matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
            self.step_over_settle(expected_tid, true);
            return Err(format!("process exited during step-over: {event:?}").into());
          }
          let foreign_sw_hit = tid != expected_tid
            && mode == TraceBreakpointMode::Software
            && matches!(&event, DebugEvent::BreakpointHit { .. } | DebugEvent::ConditionFailed { .. });
          eprintln!("[trace] step-over: ignore event tid={tid} event={event:?}");
          if !foreign_sw_hit {
            if tid == expected_tid {
              if matches!(&event, DebugEvent::ProcessStopped { .. }) {
                self.last_stop_signal = 0;
              }
              if let Err(e) = crate::hw_threads::cont_if_stopped(tid) {
                eprintln!("[trace] step-over: resume tid={tid} failed: {e}");
              }
            } else {
              self.resume_foreign_trace_thread(tid, &event);
            }
            continue;
          }

          let reaped = if crate::hw_threads::is_ptrace_stopped(expected_tid) {
            None
          } else {
            self.stop_trace_tid(expected_tid)
          };
          self.resume_foreign_trace_thread(tid, &event);
          let pending = match reaped {
            Some((ret, status)) if ret == expected_tid => Some(self.parse_status(expected_tid, status)?),
            _ => self.try_wait_for_tid_event(expected_tid)?,
          };
          if let Some(pending) = pending {
            if matches!(&pending, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
              self.step_over_settle(expected_tid, true);
              return Err(format!("process exited during step-over: {pending:?}").into());
            }
            let pending_hit = matches!(&pending, DebugEvent::BreakpointHit { bp_id, .. } if *bp_id == expected_bp_id);
            if pending_hit {
              self.step_over_settle(expected_tid, false);
              eprintln!("[trace] step-over return hit after foreign tid={tid}");
              return Ok(pending);
            }
            if matches!(&pending, DebugEvent::ProcessStopped { .. }) {
              self.last_stop_signal = 0;
            }
          }
          if let Err(e) = crate::hw_threads::cont_if_stopped(expected_tid) {
            eprintln!("[trace] step-over: resume trace tid={expected_tid} failed: {e}");
          }
        }
        None => {
          if deadline.is_some_and(|d| std::time::Instant::now() > d) {
            self.step_over_settle(expected_tid, true);
            return Err(trace_step_over_timeout_error(call_address, return_address, timeout_ms).into());
          }
          std::thread::sleep(std::time::Duration::from_millis(5));
        }
      }
    }
  }

  fn step_over_call_for_tid(
    &mut self,
    mode: TraceBreakpointMode,
    timeout_ms: u64,
    tid: i32,
    call_address: u64,
    return_address: u64,
  ) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let leader = self.pid.ok_or("Not attached")?;
    eprintln!("[trace] step-over: call=0x{call_address:x} return=0x{return_address:x} mode={mode:?} tid={tid} timeout_ms={timeout_ms}");
    match mode {
      TraceBreakpointMode::Software => {
        let temp_id = self.place_sw_bp_inner(leader, return_address as usize)?;
        let wait_result = self.wait_for_step_over_return(tid, temp_id, mode, call_address, return_address, timeout_ms);

        let cleanup = (|| -> Result<(), Box<dyn std::error::Error>> {
          let remove_idx = self.breakpoints.iter().position(|b| b.id == temp_id);
          if let Some(idx) = remove_idx {
            let bp = &self.breakpoints[idx];
            let word = read_word(leader, bp.address)?;
            let restored = (word & !0xFF) | bp.original_byte as u64;
            write_word(leader, bp.address, restored)?;
            self.breakpoints.remove(idx);
          }
          Ok(())
        })();

        match wait_result {
          Ok(event) => {
            cleanup?;
            Ok(event)
          }
          Err(e) => {
            if let Err(ce) = cleanup {
              eprintln!("[trace] step-over: software breakpoint cleanup failed: {ce}");
            }
            Err(e)
          }
        }
      }
      TraceBreakpointMode::Hardware => {
        let temp_id = self.place_hw_bp_for_thread(tid, return_address as usize, 1, HwCondition::Execute)?;
        let wait_result = self.wait_for_step_over_return(tid, temp_id, mode, call_address, return_address, timeout_ms);
        match self.remove_temp_hw_bp(temp_id, tid) {
          Ok(()) => wait_result,
          Err(e) => {
            eprintln!("[trace] step-over: hardware breakpoint cleanup failed: {e}");
            wait_result
          }
        }
      }
    }
  }

  fn step_instruction_for_tid(&mut self, tid: i32) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    ptrace::step(pid2nix(tid), None)?;
    self.status = ProcessStatus::Running;
    self.step_pending = true;
    let result = self.wait_for_trace_tid_event(tid);
    self.step_pending = false;
    let event = result?;
    if !matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
      self.status = ProcessStatus::Paused;
    }
    Ok(event)
  }

  pub fn step_over_with_mode_timeout(&mut self, mode: TraceBreakpointMode, timeout_ms: u64) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let tid = self.active_tid();

    self.step_over_bp_if_needed()?;

    let regs = get_regs(tid)?;
    let rip = regs.rip;

    let bytes = read_process_mem(pid, rip as usize, 15)?;
    let bitness = self.resolved_bitness_for(pid, rip)?;
    let (instr_len, is_call) = decode_instruction(&bytes, rip, bitness);

    if is_call {
      self.step_over_call_for_tid(mode, timeout_ms, tid, rip, rip + instr_len as u64)
    } else {
      self.step_instruction_for_tid(tid)
    }
  }

  pub fn step_over_bp_if_needed(&mut self) -> Result<(), Box<dyn std::error::Error>> {
    let bp_id = match self.last_bp_hit.take() {
      Some(id) => id,
      None => return Ok(()),
    };

    let (address, original_byte) = {
      let bp = self.breakpoints.iter().find(|b| b.id == bp_id);
      match bp {
        Some(b) if b.bp_type == BpType::Software && b.enabled => (b.address, b.original_byte),
        _ => {
          eprintln!("[dbg::step_over_bp] bp_id={bp_id} not found or not enabled SW BP, skipping");
          return Ok(());
        }
      }
    };

    if self.pid.is_none() {
      return Ok(());
    }
    match get_regs(self.active_tid()) {
      Ok(regs) if regs.rip.saturating_sub(1) == address as u64 => {
        eprintln!("[dbg::step_over_bp] bp_id={bp_id} addr=0x{address:x} RIP=0x{:x} → stepping over", regs.rip);
      }
      Ok(regs) => {
        eprintln!("[dbg::step_over_bp] stale last_bp_hit id={bp_id} addr=0x{address:x}: current RIP=0x{:x}, skipping", regs.rip);
        return Ok(());
      }
      Err(e) => {
        eprintln!("[dbg::step_over_bp] get_regs failed: {e}, skipping");
        return Ok(());
      }
    }

    self.step_over_bp(address, original_byte)
  }

  fn step_over_bp(&mut self, address: usize, original_byte: u8) -> Result<(), Box<dyn std::error::Error>> {
    let tid = self.active_tid();
    self.step_over_bp_for_tid(address, original_byte, tid)
  }

  fn step_over_bp_for_tid(&mut self, address: usize, original_byte: u8, tid: i32) -> Result<(), Box<dyn std::error::Error>> {
    self.pid.ok_or("Not attached")?;

    let word = read_word(tid, address)?;
    let restored = (word & !0xFF) | original_byte as u64;
    write_word(tid, address, restored)?;

    let mut regs = get_regs(tid)?;
    let hit_rip = regs.rip;
    regs.rip -= 1;
    set_regs(tid, regs.clone())?;

    if let Err(e) = ptrace::step(pid2nix(tid), None) {
      regs.rip = hit_rip;
      let _ = set_regs(tid, regs);
      if let Ok(current) = read_word(tid, address) {
        let _ = write_word(tid, address, (current & !0xFF) | INT3 as u64);
      }
      return Err(e.into());
    }

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    let mut status: i32 = 0;
    loop {
      let ret = unsafe { nix::libc::waitpid(tid, &mut status, nix::libc::WUNTRACED | nix::libc::WNOHANG) };
      if ret > 0 {
        break;
      }
      if ret == 0 {
        if std::time::Instant::now() > deadline {
          eprintln!("[bp] process {tid} timed out during step_over");
          return Err("step_over timed out waiting for single-step stop".into());
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
        continue;
      }
      let err = std::io::Error::last_os_error();
      if err.raw_os_error() == Some(nix::libc::ECHILD) {
        self.pid = None;
        self.status = ProcessStatus::Dead;
        return Err("process exited (ECHILD) during step_over".into());
      }
      return Err(err.into());
    }

    if nix::libc::WIFEXITED(status) {
      eprintln!("[bp] process {tid} exited during step_over (exit code {})", nix::libc::WEXITSTATUS(status));
      self.status = ProcessStatus::Dead;
      return Ok(());
    }
    if nix::libc::WIFSIGNALED(status) {
      let sig = nix::libc::WTERMSIG(status);
      eprintln!("[bp] process {tid} killed by signal {sig} during step_over");
      self.status = ProcessStatus::Dead;
      return Ok(());
    }

    let word = read_word(tid, address)?;
    let bp_set = (word & !0xFF) | INT3 as u64;
    write_word(tid, address, bp_set)?;

    Ok(())
  }

  /// Non-blocking waitpid over every attached thread (leader first).  Returns
  /// the (tid, status) of the first thread with a pending event.
  fn wait_any_tid(&self) -> Option<(i32, i32)> {
    for &tid in &self.threads {
      if let Some((ret, status)) = crate::hw_threads::waitpid_wnohang(tid) {
        if ret == tid {
          return Some((tid, status));
        }
      }
    }
    None
  }

  fn try_wait_for_tid_event(&mut self, tid: i32) -> Result<Option<DebugEvent>, Box<dyn std::error::Error>> {
    if let Some((ret, status)) = crate::hw_threads::waitpid_wnohang(tid) {
      if ret == tid {
        return Ok(Some(self.parse_status(tid, status)?));
      }
    }
    Ok(None)
  }

  fn try_wait_for_event_with_tid(&mut self) -> Result<Option<(i32, DebugEvent)>, Box<dyn std::error::Error>> {
    if let Some(ev) = self.pending_exit.take() {
      let tid = self.pid.unwrap_or(0);
      return Ok(Some((tid, ev)));
    }

    let pid = match self.pid {
      Some(pid) => pid,
      None => return Ok(None),
    };

    if let Some((tid, status)) = self.wait_any_tid() {
      let event = self.parse_status(tid, status)?;
      return Ok(Some((tid, event)));
    }

    if std::fs::metadata(format!("/proc/{pid}")).is_err() {
      eprintln!("[try_wait_for_event] pid={pid} no /proc entry — process reaped");
      self.pid = None;
      self.status = ProcessStatus::Dead;
      return Ok(Some((pid, DebugEvent::ProcessExited { pid, exit_code: -1 })));
    }
    Ok(None)
  }

  pub fn wait_for_event_timeout(&mut self, timeout: std::time::Duration) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    if self.pending_exit.is_none() {
      self.pid.ok_or("Not attached")?;
    }
    let deadline = std::time::Instant::now() + timeout;
    loop {
      if let Some((_, event)) = self.try_wait_for_event_with_tid()? {
        return Ok(event);
      }
      if std::time::Instant::now() > deadline {
        return Err("wait_for_event timed out".into());
      }
      std::thread::sleep(std::time::Duration::from_millis(5));
    }
  }

  pub fn wait_for_event(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> { self.wait_for_event_timeout(std::time::Duration::from_secs(3)) }

  pub fn try_wait_for_event(&mut self) -> Result<Option<DebugEvent>, Box<dyn std::error::Error>> {
    Ok(self.try_wait_for_event_with_tid()?.map(|(_, event)| event))
  }

  fn resume_foreign_trace_thread(&mut self, tid: i32, event: &DebugEvent) {
    let sw_bp_id = match event {
      DebugEvent::BreakpointHit { bp_id, .. } | DebugEvent::ConditionFailed { bp_id, .. } => Some(*bp_id),
      _ => None,
    };
    if let Some(bp_id) = sw_bp_id {
      if self.last_bp_hit == Some(bp_id) {
        let bp_info = self.breakpoints.iter()
          .find(|b| b.id == bp_id && b.bp_type == BpType::Software && b.enabled)
          .map(|b| (b.address, b.original_byte));
        match bp_info {
          Some((address, original_byte)) => match self.step_over_bp_for_tid(address, original_byte, tid) {
            Ok(()) => self.last_bp_hit = None,
            Err(e) => eprintln!("[trace] foreign tid={tid} breakpoint step-over failed: {e}"),
          },
          None => self.last_bp_hit = None,
        }
      }
    }
    if !self.trace_freeze_others() {
      if let Err(e) = crate::hw_threads::cont_if_stopped(tid) {
        eprintln!("[trace] foreign tid={tid} resume failed: {e}");
      }
    }
  }

  fn wait_for_trace_tid_event(&mut self, tid: i32) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    const PTRACE_EVENT_EXIT_CODE: i32 = 0x505;
    loop {
      if let Some((event_tid, status)) = self.wait_any_tid() {
        if event_tid == tid {
          if nix::libc::WIFSTOPPED(status) && nix::libc::WSTOPSIG(status) == nix::libc::SIGTRAP {
            if let Some(code) = crate::hw_threads::siginfo_code(tid) {
              if code == crate::hw_threads::PTRACE_EVENT_STOP_CODE {
                crate::hw_threads::cont(tid);
                continue;
              }
              if code == crate::hw_threads::EVENT_CLONE_STOP_CODE {
                let event = self.handle_clone_event(tid)?;
                if matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
                  return Ok(event);
                }
                continue;
              }
              if code == PTRACE_EVENT_EXIT_CODE {
                crate::hw_threads::cont(tid);
                continue;
              }
            }
          }
          return self.parse_status(tid, status);
        }

        let event = self.parse_status(event_tid, status)?;
        if matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
          return Ok(event);
        }
        self.resume_foreign_trace_thread(event_tid, &event);
      }
      if std::time::Instant::now() > deadline {
        return Err(format!("wait for trace tid={tid} timed out").into());
      }
      std::thread::sleep(std::time::Duration::from_millis(5));
    }
  }

  fn parse_status(&mut self, pid: i32, status: i32) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    if nix::libc::WIFEXITED(status) {
      // A sibling thread may exit on its own (normal thread churn) without the
      // process dying; only a leader exit ends the session.
      if pid != self.pid.unwrap_or(pid) {
        self.threads.retain(|t| *t != pid);
        if self.trace_tid == Some(pid) {
          self.trace_tid = None;
          self.status = ProcessStatus::Paused;
          return Ok(DebugEvent::ProcessExited { pid, exit_code: nix::libc::WEXITSTATUS(status) });
        }
        return Ok(DebugEvent::StepComplete);
      }
      self.pid = None;
      self.status = ProcessStatus::Dead;
      return Ok(DebugEvent::ProcessExited { pid, exit_code: nix::libc::WEXITSTATUS(status) });
    }

    if nix::libc::WIFSIGNALED(status) {
      if pid != self.pid.unwrap_or(pid) {
        self.threads.retain(|t| *t != pid);
        if self.trace_tid == Some(pid) {
          self.trace_tid = None;
          self.status = ProcessStatus::Paused;
          return Ok(DebugEvent::ProcessSignaled { pid, signal: nix::libc::WTERMSIG(status) });
        }
        return Ok(DebugEvent::StepComplete);
      }
      self.pid = None;
      self.status = ProcessStatus::Dead;
      return Ok(DebugEvent::ProcessSignaled { pid, signal: nix::libc::WTERMSIG(status) });
    }

    if nix::libc::WIFCONTINUED(status) {
      // A continue is not a stop.  Reporting it as ProcessStopped made the
      // worker mark the process paused right after every resume.
      return Ok(DebugEvent::StepComplete);
    }

    if nix::libc::WIFSTOPPED(status) {
      let stop_signal = nix::libc::WSTOPSIG(status);

      // A stop on a sibling thread is handled against that thread directly;
      // only the leader carries the process-wide event semantics.
      if pid != self.pid.unwrap_or(pid) {
        return self.parse_sibling_stop(stop_signal, pid);
      }

      if stop_signal == nix::libc::SIGTRAP {
        const PTRACE_EVENT_EXIT_CODE: i32 = 0x505;
        const PTRACE_EVENT_CLONE_CODE: i32 = 0x305;
        if let Ok(siginfo) = ptrace::getsiginfo(pid2nix(pid)) {
          // PTRACE_INTERRUPT's own stop — pause()/attach() already set the
          // status and reaped their stops; a stray one here is benign.
          if siginfo.si_code == crate::hw_threads::PTRACE_EVENT_STOP_CODE {
            if !self.is_tracing() && matches!(self.status, ProcessStatus::Paused) {
              return Ok(DebugEvent::StepComplete);
            }
            let _ = ptrace::cont(pid2nix(pid), None);
            return Ok(DebugEvent::StepComplete);
          }
          if siginfo.si_code == PTRACE_EVENT_CLONE_CODE {
            return self.handle_clone_event(pid);
          }
          if siginfo.si_code == PTRACE_EVENT_EXIT_CODE {
            // Resume the process to let it finish exiting.
            let _ = ptrace::cont(pid2nix(pid), None);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
            let mut xstatus: i32 = 0;
            let ret = loop {
              let r = unsafe { nix::libc::waitpid(pid, &mut xstatus, nix::libc::WNOHANG) };
              if r > 0 { break r; }
              if r == 0 {
                if std::time::Instant::now() > deadline { break 0; }
                std::thread::sleep(std::time::Duration::from_millis(5));
                continue;
              }
              break r;
            };
            if ret > 0 && nix::libc::WIFEXITED(xstatus) {
              self.pid = None;
              self.status = ProcessStatus::Dead;
              return Ok(DebugEvent::ProcessExited { pid, exit_code: nix::libc::WEXITSTATUS(xstatus) });
            }
            if ret > 0 && nix::libc::WIFSIGNALED(xstatus) {
              self.pid = None;
              self.status = ProcessStatus::Dead;
              return Ok(DebugEvent::ProcessSignaled { pid, signal: nix::libc::WTERMSIG(xstatus) });
            }
            self.pid = None;
            self.status = ProcessStatus::Dead;
            return Ok(DebugEvent::ProcessExited { pid, exit_code: -1 });
          }
        }

        let event = self.handle_sigtrap(pid)?;
        // Breakpoint hits leave the process paused for inspection; benign
        // step-completes do not (the target keeps running).
        if matches!(event, DebugEvent::BreakpointHit { .. } | DebugEvent::HwBreakpointHit { .. } | DebugEvent::ConditionFailed { .. }) {
          if self.trace_freeze_others() {
            let _ = self.stop_threads_except(Some(pid));
          }
          self.status = ProcessStatus::Paused;
        }
        return Ok(event);
      }

      if self.is_tracing() && self.trace_tid.map_or(true, |tid| tid == pid) {
        // Trace owns the event channel: remember the signal so PTRACE_SINGLESTEP
        // can inject it, and report the stop so the trace loop can skip sync
        // faults or deliver it at the right point.
        self.last_stop_signal = stop_signal;
        self.status = ProcessStatus::Paused;
        let addr = self.registers().map(|r| r.rip).unwrap_or(0);
        return Ok(DebugEvent::ProcessStopped { addr });
      }
      if self.is_tracing() {
        match stop_signal {
          nix::libc::SIGSTOP | nix::libc::SIGCONT => crate::hw_threads::cont(pid),
          _ => {
            if let Err(e) = crate::hw_threads::cont_with_signal(pid, stop_signal) {
              eprintln!("[Accessor] deliver trace signal tid={pid} failed: {e}");
              crate::hw_threads::cont(pid);
            }
          }
        }
        return Ok(DebugEvent::StepComplete);
      }

      // Outside a trace, a signal-delivery-stop (e.g. Wine's first-chance
      // exceptions) must be delivered and continued, or the target parks at
      // the first exception.  SIGSTOP/SIGCONT are job-control, not faults.
      let signal = match stop_signal {
        nix::libc::SIGSTOP | nix::libc::SIGCONT => 0,
        _ => stop_signal,
      };
      if self.step_pending {
        eprintln!("[Accessor] signal-stop sig={stop_signal} tid={pid} during step — re-arming single-step");
        self.last_stop_signal = 0;
        if let Err(e) = crate::hw_threads::single_step_with_signal(pid, signal) {
          eprintln!("[Accessor] re-arm single-step tid={pid} failed: {e}");
          let _ = ptrace::cont(pid2nix(pid), None);
        }
        return Ok(DebugEvent::StepComplete);
      }
      eprintln!("[Accessor] signal-stop sig={stop_signal} tid={pid} — delivering and continuing");
      if let Err(e) = crate::hw_threads::cont_with_signal(pid, signal) {
        eprintln!("[Accessor] deliver signal tid={pid} failed: {e}");
        let _ = ptrace::cont(pid2nix(pid), None);
      }
      return Ok(DebugEvent::StepComplete);
    }

    Err("Unknown process status".into())
  }

  /// Handle a ptrace stop reported on a *sibling* thread (not the leader).
  /// Sibling stops are watched for (a) hardware-watchpoint SIGTRAPs, which are
  /// the whole reason threads stay attached, and (b) PTRACE_EVENT_CLONE stops,
  /// which let a freshly-created thread inherit the current debug-register
  /// image.  Everything else is resumed quietly so the process keeps running.
  fn parse_sibling_stop(&mut self, stop_signal: i32, tid: i32) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    if stop_signal == nix::libc::SIGTRAP {
      match crate::hw_threads::siginfo_code(tid) {
        Some(code) if code == crate::hw_threads::PTRACE_EVENT_STOP_CODE => {
          if !self.is_tracing() && matches!(self.status, ProcessStatus::Paused) {
            return Ok(DebugEvent::StepComplete);
          }
          crate::hw_threads::cont(tid);
          return Ok(DebugEvent::StepComplete);
        }
        Some(4) => {
          let event = self.handle_sigtrap(tid)?;
          if matches!(event, DebugEvent::BreakpointHit { .. } | DebugEvent::HwBreakpointHit { .. } | DebugEvent::ConditionFailed { .. }) {
            if self.trace_freeze_others() {
              let _ = self.stop_threads_except(Some(tid));
            }
            self.status = ProcessStatus::Paused;
          }
          return Ok(event);
        }
        Some(code) if code == crate::hw_threads::EVENT_CLONE_STOP_CODE => {
          return self.handle_clone_event(tid);
        }
        _ => {
          if self.is_tracing() && self.trace_tid == Some(tid) {
            return self.handle_sigtrap(tid);
          }
          crate::hw_threads::cont(tid);
          return Ok(DebugEvent::StepComplete);
        }
      }
    }
    if stop_signal == nix::libc::SIGSTOP {
      // No SIGSTOP is sent by External mode any more (SEIZE + INTERRUPT).  A
      // stale one is benign: the thread is already stopped, leave it that way.
      return Ok(DebugEvent::StepComplete);
    }
    if self.is_tracing() {
      if self.trace_tid == Some(tid) {
        self.last_stop_signal = stop_signal;
        self.status = ProcessStatus::Paused;
        let addr = self.registers().map(|r| r.rip).unwrap_or(0);
        return Ok(DebugEvent::ProcessStopped { addr });
      } else {
        match stop_signal {
          nix::libc::SIGSTOP | nix::libc::SIGCONT => crate::hw_threads::cont(tid),
          _ => {
            if let Err(e) = crate::hw_threads::cont_with_signal(tid, stop_signal) {
              eprintln!("[Accessor] deliver trace signal tid={tid} failed: {e}");
              crate::hw_threads::cont(tid);
            }
          }
        }
      }
      return Ok(DebugEvent::StepComplete);
    }
    // Signal-delivery-stop on a sibling: deliver the signal so Wine's
    // exception handling works and the target keeps running.
    match stop_signal {
      nix::libc::SIGSTOP | nix::libc::SIGCONT => crate::hw_threads::cont(tid),
      _ => {
        if let Err(e) = crate::hw_threads::cont_with_signal(tid, stop_signal) {
          eprintln!("[Accessor] deliver signal tid={tid} failed: {e}");
          crate::hw_threads::cont(tid);
        }
      }
    }
    Ok(DebugEvent::StepComplete)
  }

  /// Handle a PTRACE_EVENT_CLONE stop: with SEIZE + PTRACE_O_TRACECLONE the
  /// child is already traced by us and sits at a PTRACE_EVENT_STOP.  Reap it,
  /// arm the debug-register image so it inherits active watchpoints, then
  /// resume both the child and the thread that cloned it.
  fn handle_clone_event(&mut self, eventing_tid: i32) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let Some(new_tid) = crate::hw_threads::event_msg(eventing_tid).map(|t| t as i32) else {
      let freeze = self.trace_freeze_others();
      let trace_tid = self.trace_tid;
      eprintln!("[Accessor] clone event without child tid from tid={eventing_tid} freeze={freeze}");
      if !freeze || Some(eventing_tid) == trace_tid {
        crate::hw_threads::cont(eventing_tid);
      } else {
        self.status = ProcessStatus::Paused;
      }
      return Ok(DebugEvent::StepComplete);
    };
    let freeze = self.trace_freeze_others();
    let trace_tid = self.trace_tid;
    eprintln!("[Accessor] clone event: new tid={new_tid} from tid={eventing_tid} freeze={freeze}");
    // The auto-seized child stops at PTRACE_EVENT_STOP; reap it here.
    let _ = crate::hw_threads::waitpid_wnohang(new_tid);
    if !self.threads.contains(&new_tid) {
      self.threads.push(new_tid);
    }
    let (dr, dr7) = self.dr_image();
    if let Err(e) = crate::hw_threads::program_drs(new_tid, dr, dr7) {
      eprintln!("[Accessor] arm new tid={new_tid} failed: {e}");
    }
    if !freeze {
      crate::hw_threads::cont(new_tid);
    }
    if !freeze || Some(eventing_tid) == trace_tid {
      crate::hw_threads::cont(eventing_tid);
    } else {
      self.status = ProcessStatus::Paused;
    }
    Ok(DebugEvent::StepComplete)
  }

  fn handle_sigtrap(&mut self, pid: i32) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let siginfo = match ptrace::getsiginfo(pid2nix(pid)) {
      Ok(info) => info,
      Err(_) => {
        return Ok(DebugEvent::StepComplete);
      }
    };

    let si_code = siginfo.si_code;

    match si_code {
      1 => {
        let regs = get_regs(pid)?;
        let bp_addr = (regs.rip - 1) as usize;

        if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.address == bp_addr && b.bp_type == BpType::Software && b.enabled) {
          bp.hit_count += 1;
          self.last_bp_hit = Some(bp.id);

          if let Some(ref condition) = bp.condition {
            if !evaluate_condition(&regs, condition) {
              return Ok(DebugEvent::ConditionFailed { bp_id: bp.id, address: bp_addr });
            }
          }

          return Ok(DebugEvent::BreakpointHit { bp_id: bp.id, address: bp_addr });
        }

        Ok(DebugEvent::StepComplete)
      }
      4 => {
        let dr6 = get_debug_reg(pid, 6)?;
        // DR6 bits 0-3 correspond to DR0-DR3 respectively (the slot that triggered)
        let slot = dr6.trailing_zeros() as usize;
        // Clear sticky DR6 bits so they don't persist across traps
        let _ = set_debug_reg(pid, 6, 0);

        if slot > 3 {
          return Ok(DebugEvent::StepComplete);
        }

        let watchpoint_id = self.hw_slots[slot].and_then(|bp_id| {
          let b = self.breakpoints.iter().find(|b| b.id == bp_id && b.enabled)?;
          if b.watchpoint { Some(bp_id) } else { None }
        });

        if let Some(bp_id) = watchpoint_id {
          let r = get_regs(pid)?;
          let rip = r.rip;
          if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == bp_id && b.enabled) {
            crate::hw_watchpoints::tally(bp, rip);
          }
          // Suspended (user paused): count the hit and leave the thread
          // stopped — it is part of the freeze and resume()'s cont re-runs it
          // into a normal trap.  No capture/event while paused.
          if self.wp_suspended {
            self.status = ProcessStatus::Paused;
            return Ok(DebugEvent::StepComplete);
          }
          // Capture EVERY watchpoint trap (not just the first per RIP): the UI
          // aggregates per-location counts and the worker throttles its own
          // sync/log, so a hot store site just grows the count instead of
          // flooding.  Skips code_bytes to minimize per-hit overhead.
          let fpu = crate::fpu::read_fpu_state(pid).ok();
          let regs = Registers {
            rax: r.rax,
            rbx: r.rbx,
            rcx: r.rcx,
            rdx: r.rdx,
            rsi: r.rsi,
            rdi: r.rdi,
            rbp: r.rbp,
            rsp: r.rsp,
            r8: r.r8,
            r9: r.r9,
            r10: r.r10,
            r11: r.r11,
            r12: r.r12,
            r13: r.r13,
            r14: r.r14,
            r15: r.r15,
            rip,
            eflags: r.eflags,
            cs: r.cs,
            ss: r.ss,
            ds: r.ds,
            es: r.es,
            fs: r.fs,
            gs: r.gs,
            fs_base: r.fs_base,
            gs_base: r.gs_base,
          };
          let hit = WatchpointHit { rip, registers: regs, fpu, code_bytes: Vec::new(), code_before: Vec::new(), timestamp: std::time::Instant::now() };
          if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == bp_id) {
            crate::hw_watchpoints::push_hit(bp, hit);
          }
          // RF (Resume Flag) suppresses the debug exception from re-firing on
          // the trapping instruction, so the watched store lands instead of
          // looping on the same DR trap.  Empirically required for
          // data-watchpoint watchpoints (see probe_trace walker e2e).
          if r.eflags & 0x10000 == 0 {
            let mut modr = r;
            crate::hw_watchpoints::set_rf(&mut modr);
            let _ = set_regs(pid, modr);
          }
          ptrace::cont(pid2nix(pid), None)?;
          return Ok(DebugEvent::WatchpointHit { bp_id, address: 0 });
        }

        if let Some(bp_id) = self.hw_slots[slot] {
          if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == bp_id && b.enabled) {
            bp.hit_count += 1;
            return Ok(DebugEvent::HwBreakpointHit { bp_id: bp.id, address: bp.address });
          }
        }

        let is32 = self.bitness == Some(32);
        let adopted = self.adopt_live_hw_slots(&live_hw_slots(pid, is32));
        if adopted > 0 {
          eprintln!("[Accessor] adopted {adopted} hardware slot(s) from an unmatched trap");
        }
        Ok(DebugEvent::StepComplete)
      }
      _ => Ok(DebugEvent::StepComplete),
    }
  }

  // ── Instruction tracing ──────────────────────────────────────────────

  pub fn start_trace(&mut self, config: TraceConfig) -> Result<(), Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    if self.status != ProcessStatus::Paused {
      self.pause()?;
    }
    let regs = self.registers()?;
    let start_rip = regs.rip;

    let mut state = TraceState {
      active: true,
      entries: Vec::new(),
      start_module: None,
      start_condition_met: config.start_condition.is_none(),
      current_depth: 0,
      start_rip,
      stop_requested: false,
    };

    // Determine start module bounds if filtering is enabled
    if config.single_module || config.skip_system_modules {
      if let Ok(views) = crate::trace::ModuleViewCache::load(pid) {
        if let Some(m) = views.module_range(start_rip) {
          state.start_module = Some((m.base, m.end));
        }
      }
    }

    let stop_flag = Arc::new(AtomicBool::new(false));
    self.trace_stop_flag = Some(Arc::clone(&stop_flag));
    self.trace_tid = Some(self.active_tid());
    self.trace_freeze_others = config.freeze_other_threads;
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
      self.trace_tid = None;
      self.trace_freeze_others = false;
      state.entries
    } else {
      Vec::new()
    }
  }

  pub fn trace_entries(&self) -> &[TraceEntry] {
    match &self.trace_state {
      Some(s) => &s.entries,
      None => &[],
    }
  }

  pub fn is_tracing(&self) -> bool { self.trace_state.as_ref().map_or(false, |s| s.active) }

  /// Returns true for synchronous fault signals that cannot be delivered
  /// via PTRACE_CONT (the faulting instruction would re-execute and fault
  /// again, creating an infinite loop or hanging the process).
  fn is_sync_fault(signal: i32) -> bool { signal == nix::libc::SIGSEGV || signal == nix::libc::SIGILL || signal == nix::libc::SIGBUS || signal == nix::libc::SIGFPE }

  /// After a PTRACE_SINGLESTEP returns a non-SIGTRAP stop (e.g. SIGALRM,
  /// SIGUSR1), the pending signal interrupted the tracee BEFORE it could
  /// execute the single-stepped instruction.  We must deliver that signal
  /// to the tracee via PTRACE_CONT so the handler runs.  The kernel saved
  /// EFLAGS (with TF) in the signal frame; after the handler returns via
  /// sigreturn TF is restored, the original instruction executes, and the
  /// single-step trap fires → SIGTRAP → StepComplete.
  ///
  /// Synchronous faults (SIGSEGV, SIGILL, etc.) are skipped — the caller
  /// must advance RIP past the faulting instruction before calling this.
  ///
  /// Loops in case multiple non-SIGTRAP signals stack up.
  fn deliver_pending_signal_after_step(&mut self, tid: i32) -> Result<DebugEvent, Box<dyn std::error::Error>> {
    let nix_pid = pid2nix(tid);
    let mut signal = std::mem::take(&mut self.last_stop_signal);
    let mut event = DebugEvent::Paused;
    for attempt in 0..10 {
      if signal == 0 || signal == nix::libc::SIGTRAP || signal == nix::libc::SIGSTOP {
        break;
      }
      if Self::is_sync_fault(signal) {
        eprintln!("[trace] sync fault signal={signal} — skipping delivery (caller advances RIP)");
        break;
      }
      eprintln!("[trace] delivering pending signal {signal} via PTRACE_CONT (attempt {attempt})");
      let ret = unsafe { nix::libc::ptrace(nix::libc::PTRACE_CONT, nix_pid, 0, signal) };
      if ret == -1 {
        return Err(std::io::Error::last_os_error().into());
      }
      self.status = ProcessStatus::Running;
      event = self.wait_for_trace_tid_event(tid)?;
      self.status = ProcessStatus::Paused;
      if matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
        return Ok(event);
      }
      // After delivering, we should get StepComplete (TF fires after handler).
      // If another signal arrived first, deliver that one too.
      signal = std::mem::take(&mut self.last_stop_signal);
    }
    Ok(event)
  }

  /// Run the instruction trace with the given config. Blocking call.
  pub fn run_trace_with_config(&mut self, config: TraceConfig, progress_tx: Option<crossbeam::channel::Sender<Vec<TraceEntry>>>, status_tx: Option<crossbeam::channel::Sender<String>>) -> Result<Vec<TraceEntry>, Box<dyn std::error::Error>> {
    let pid = self.pid.ok_or("Not attached")?;
    let status_before = self.status;
    if self.status != ProcessStatus::Paused {
      if let Err(e) = self.pause() {
        eprintln!("[trace] error at initial pause: {e}");
        self.prune_dead_threads();
        if self.pid == Some(pid) && self.status != ProcessStatus::Dead {
          if let Err(resume_err) = self.continue_target(true) {
            eprintln!("[trace] forced resume after pause failure failed: {resume_err}");
          }
        }
        return Err(e);
      }
    }

    macro_rules! trace_try {
      ($label:expr, $expr:expr) => {{
        match $expr {
          Ok(value) => value,
          Err(err) => {
            eprintln!("[trace] error at {}: {err}", $label);
            return Err(err.into());
          }
        }
      }};
    }

    let outcome: Result<Vec<TraceEntry>, Box<dyn std::error::Error>> = (|| {
    // Clear any stale breakpoint-hit state so step_over_bp_if_needed
    // doesn't interfere with the trace stepping.
    self.last_bp_hit = None;
    let mut stop_reason: Option<String> = None;
    macro_rules! stop_trace {
      ($reason:expr) => {{
        let reason = $reason.to_string();
        eprintln!("[trace] break: {reason}");
        if stop_reason.is_none() {
          stop_reason = Some(reason);
        }
        break;
      }};
    }

    // Detect process bitness (32 vs 64) so iced-x86 decodes correctly.
    let bitness = process_bitness(&common::Process::Unix(pid)).unwrap_or(64);
    let raw_views = if config.single_module || config.skip_system_modules {
      crate::trace::load_module_views(pid).unwrap_or_default()
    } else {
      Vec::new()
    };
    let mut module_views = if config.single_module || config.skip_system_modules {
      let views = crate::trace::ModuleViewCache::from_views(raw_views.iter().cloned());
      eprintln!("[trace] map views loaded: {}", views.len());
      views
    } else {
      crate::trace::ModuleViewCache::default()
    };
    let bp_mode = match config.breakpoint_mode {
      TraceBreakpointMode::Hardware => "hw",
      TraceBreakpointMode::Software => "sw",
    };

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_flag_ref = Arc::clone(&stop_flag);

    let regs = trace_try!("initial registers", self.registers());

    // If start_address is specified and we're not already there, place a HW
    // execution breakpoint and wait for execution to naturally reach it.
    let waiting_for_start_bp = if let Some(addr) = config.start_address {
      let current_rip = regs.rip;
      if current_rip != addr as u64 {
        if let Some(ref tx) = status_tx {
          let _ = tx.send("waiting".into());
        }
        eprintln!("[trace] placing HW BP at 0x{addr:x} (current rip=0x{current_rip:x})");
        let bp_id = trace_try!("place start HW BP", self.place_hw_bp_inner(pid, addr as usize, 1, HwCondition::Execute));
        Some((bp_id, addr))
      } else {
        None
      }
    } else {
      None
    };

    let regs = trace_try!("registers after start BP placement", self.registers());
    let current_rip = regs.rip;
    eprintln!("[trace] start: mode=External bp_mode={bp_mode} pid={pid} bitness={bitness} status_before={status_before:?} rip=0x{current_rip:x} start_addr={:?} max_steps={} start_cond={:?} stop_cond={:?} single_module={} skip_system={} step_over_rep={} step_over_syscall={} deref={} capture_fpu={} freeze_others={} delay={} pause_after_finish={} step_over_timeout_ms={}", config.start_address, config.step_count, config.start_condition, config.stop_condition, config.single_module, config.skip_system_modules, config.step_over_rep, config.step_over_syscall, config.dereference_pointers, config.capture_fpu, config.freeze_other_threads, config.delay, config.pause_after_finish, config.step_over_timeout_ms);

    let mut state = TraceState {
      active: true,
      entries: Vec::with_capacity(config.step_count as usize),
      start_module: None,
      start_condition_met: config.start_condition.is_none(),
      current_depth: 0,
      start_rip: config.start_address.unwrap_or(current_rip),
      stop_requested: false,
    };

    if config.single_module || config.skip_system_modules {
      let module_addr = config.start_address.unwrap_or(current_rip);
      let start_module_range = module_views.module_range(module_addr);
      let trusted_range = if config.skip_system_modules && start_module_range.is_none() {
        crate::trace::executable_view_range(&raw_views, module_addr)
      } else {
        None
      };
      module_views = module_views.with_trusted_start(trusted_range);
      if let Some((base, end)) = trusted_range {
        eprintln!("[trace] using start-address executable range 0x{base:x}-0x{end:x} as native scope (no named module range)");
      }
      state.start_module = start_module_range.map(|m| (m.base, m.end)).or(trusted_range);
    }

    self.trace_stop_flag = Some(stop_flag);
    self.trace_freeze_others = config.freeze_other_threads;
    self.trace_state = Some(state);

    // Wait for the HW breakpoint to fire before entering the step loop.
    // Polls indefinitely — no timeout.
    if let Some((bp_id, target_addr)) = waiting_for_start_bp {
      eprintln!("[trace] resuming to wait for HW BP at 0x{target_addr:x}");
      trace_try!("resume to start BP", self.resume());
      self.status = ProcessStatus::Running;
      loop {
        if stop_flag_ref.load(Ordering::Relaxed) {
          eprintln!("[trace] stop requested while waiting for start BP");
          trace_try!("pause while waiting for start BP", self.pause());
          self.remove_bp(bp_id).ok();
          break;
        }
        match trace_try!("wait for start BP", self.try_wait_for_event_with_tid()) {
          Some((hit_tid, event)) => {
            self.status = ProcessStatus::Paused;
            match event {
              DebugEvent::HwBreakpointHit { bp_id: hit_id, .. } if hit_id == bp_id => {
                eprintln!("[trace] HW BP hit at 0x{target_addr:x} tid={hit_tid} — starting trace");
                self.trace_tid = Some(hit_tid);
                self.remove_bp(bp_id).ok();
                break;
              }
              DebugEvent::HwBreakpointHit { .. } => {
                trace_try!("resume after unrelated HW BP", self.resume());
                self.status = ProcessStatus::Running;
              }
              DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. } => {
                self.remove_bp(bp_id).ok();
                eprintln!("[trace] process died while waiting for start BP");
                let entries = self.take_trace_entries();
                return Ok(entries);
              }
              DebugEvent::ProcessStopped { .. } => {
                if Self::is_sync_fault(self.last_stop_signal) {
                  if let Ok(mut fault_regs) = get_regs(hit_tid) {
                    let rip = fault_regs.rip;
                    eprintln!("[trace] fault at 0x{rip:x} while waiting for start BP — skipping");
                    fault_regs.rip = rip.wrapping_add(1);
                    trace_try!("skip fault while waiting for start BP", set_regs(hit_tid, fault_regs));
                  }
                  self.last_stop_signal = 0;
                } else {
                  let _ = self.deliver_pending_signal_after_step(hit_tid);
                  self.last_stop_signal = 0;
                }
                trace_try!("resume after stop while waiting for start BP", self.resume());
                self.status = ProcessStatus::Running;
              }
              _ => {
                trace_try!("resume after event while waiting for start BP", self.resume());
                self.status = ProcessStatus::Running;
              }
            }
          }
          None => {
            std::thread::sleep(std::time::Duration::from_millis(10));
          }
        }
      }
      let regs = trace_try!("registers after start BP", self.registers());
      eprintln!("[trace] post-BP rip=0x{:x}", regs.rip);
    } else {
      self.trace_tid = Some(self.active_tid());
    }

    let trace_tid = self.trace_tid.ok_or("No trace thread selected")?;
    eprintln!("[trace] thread policy: tid={trace_tid} freeze_others={}", config.freeze_other_threads);
    if !config.freeze_other_threads {
      self.resume_other_threads(trace_tid);
    }

    if let Some(ref tx) = status_tx {
      let _ = tx.send("tracing".into());
    }

    let mut step_count: u64 = 0;
    let max_steps = config.step_count;
    let mut current_depth: i32 = 0;
    let mut call_stack = crate::trace::TraceCallStack::default();
    let mut start_condition_met = config.start_condition.is_none();
    let mut last_flushed: usize = 0;
    let mut last_fault_addr: u64 = 0;
    let mut consecutive_faults: u32 = 0;
    const MAX_CONSECUTIVE_FAULTS: u32 = 3;
    let trace_start = std::time::Instant::now();
    let delay_secs = config.delay;

    loop {
      if stop_flag_ref.load(Ordering::Relaxed) {
        stop_trace!("stop requested");
      }
      if !self.is_attached() {
        stop_trace!("not attached");
      }
      let entry_count = self.trace_state.as_ref().map_or(0usize, |s| s.entries.len());
      if entry_count >= max_steps as usize {
        stop_trace!(format!("entry limit reached ({entry_count} >= {max_steps})"));
      }
      if step_count >= max_steps * 2 {
        stop_trace!(format!("safety limit reached ({step_count} >= {})", max_steps * 2));
      }
      let nix_pid = pid2nix(trace_tid);

      // Read registers at current RIP (before stepping)
      let regs = trace_try!("step registers", self.registers());
      let rip = regs.rip;

      // Decode instruction at current RIP
      let bytes = match self.read_memory(rip as usize, 15) {
        Ok(b) => b,
        Err(e) => {
          stop_trace!(format!("read_memory failed at 0x{rip:x}: {e}"));
        }
      };
      let decoded = match crate::trace::decode_info(&bytes, rip, bitness) {
        Some(info) => info,
        None => {
          stop_trace!(format!("decode_info failed at 0x{rip:x}"));
        }
      };
      let instr_len = decoded.len;
      let fc = decoded.fc;
      let instr_bytes = bytes[..instr_len].to_vec();
      let entry_depth = current_depth;
      let kind = classify_trace_instruction(&decoded, &regs, &config, entry_depth);
      let step_into_call = should_step_into_call(&kind, &config, entry_depth);
      let step_over_call = matches!(kind, TraceEntryKind::Call { .. }) && !step_into_call;
      let mut return_address = rip.wrapping_add(instr_len as u64);
      if bitness == 32 {
        return_address &= 0xFFFF_FFFF;
      }
      macro_rules! finish_step_over_call {
        () => {{
          eprintln!("[trace] step-over call=0x{rip:x} return=0x{return_address:x} mode={bp_mode} timeout_ms={}", config.step_over_timeout_ms);
          let event = match self.step_over_call_for_tid(config.breakpoint_mode, config.step_over_timeout_ms, trace_tid, rip, return_address) {
            Ok(event) => {
              eprintln!("[trace] step-over ok: call=0x{rip:x} return=0x{return_address:x} event={event:?}");
              event
            }
            Err(e) => {
              eprintln!("[trace] step-over failed: call=0x{rip:x} return=0x{return_address:x} {e}");
              stop_trace!(format!("step failed: {e}"));
            }
          };
          if matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
            stop_trace!("process exited during step-over");
          }
          if self.last_bp_hit.take().is_some() {
            let post_regs = trace_try!("post-step-over registers", self.registers());
            if post_regs.rip == return_address.wrapping_add(1) {
              trace_try!("rewind after step-over BP", self.set_rip(return_address));
            }
          }
          self.status = ProcessStatus::Paused;
        }};
      }
      macro_rules! skip_step {
        () => {{
          call_stack.observe(None, rip, instr_len, entry_depth, &kind);
          crate::trace::update_trace_depth(&kind, &mut current_depth);
          step_count += 1;
          if step_over_call {
            finish_step_over_call!();
            continue;
          }
          trace_try!("step-over BP cleanup", self.step_over_bp_if_needed());
          let ret = unsafe { nix::libc::ptrace(nix::libc::PTRACE_SINGLESTEP, nix_pid, 0, 0) };
          if ret == -1 {
            stop_trace!("PTRACE_SINGLESTEP failed during skip step");
          }
          self.status = ProcessStatus::Running;
          let mut event = trace_try!("wait after skip step", self.wait_for_trace_tid_event(trace_tid));
          if matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
            stop_trace!("process exited during skip step");
          }
          self.status = ProcessStatus::Paused;
          if matches!(event, DebugEvent::ProcessStopped { .. }) {
            if Self::is_sync_fault(self.last_stop_signal) {
              let skip_rip = rip.wrapping_add(instr_len as u64);
              consecutive_faults += 1;
              if rip == last_fault_addr && consecutive_faults >= MAX_CONSECUTIVE_FAULTS {
                stop_trace!(format!("{consecutive_faults} consecutive faults at 0x{rip:x}"));
              }
              last_fault_addr = rip;
              eprintln!("[trace] sync fault signal={}, skipping 0x{rip:x} → 0x{skip_rip:x}", self.last_stop_signal);
              trace_try!("skip sync fault during skip step", self.set_rip(skip_rip));
              step_count = step_count.saturating_sub(1);
            } else {
              consecutive_faults = 0;
              last_fault_addr = 0;
              event = trace_try!("deliver signal during skip step", self.deliver_pending_signal_after_step(trace_tid));
              if matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
                stop_trace!("process exited during skip-step signal delivery");
              }
            }
          } else {
            consecutive_faults = 0;
            last_fault_addr = 0;
          }
          continue;
        }};
      }

      if step_count < 5 || step_count % 1000 == 0 {
        eprintln!("[trace] step={step_count} rip=0x{rip:x} len={instr_len} fc={fc:?}");
      }

      // Evaluate conditions and build the entry
      {
        // Evaluate start condition
        if !start_condition_met {
          if let Some(ref cond) = config.start_condition {
            let read_mem = |addr: u64, len: usize| -> Option<Vec<u8>> { self.read_memory(addr as usize, len).ok() };
            if evaluate_trace_condition(&regs, cond, &read_mem) {
              start_condition_met = true;
              if let Some(state) = &mut self.trace_state {
                state.start_condition_met = true;
              }
            } else {
              skip_step!();
            }
          }
        }

        // Check stop condition
        if let Some(ref cond) = config.stop_condition {
          let read_mem = |addr: u64, len: usize| -> Option<Vec<u8>> { self.read_memory(addr as usize, len).ok() };
          if evaluate_trace_condition(&regs, cond, &read_mem) {
            stop_trace!("stop condition met");
          }
        }

        // Module filtering
        let start_module = self.trace_state.as_ref().and_then(|s| s.start_module);
        if let Some((mod_base, mod_end)) = start_module {
          if config.single_module && (rip < mod_base || rip >= mod_end) {
            skip_step!();
          }
        }
        if config.skip_system_modules {
          if module_views.maybe_refresh(
            pid,
            rip,
            std::time::Duration::from_millis(250),
            std::time::Duration::from_millis(500),
          ) {
            eprintln!("[trace] refreshed maps: views={}", module_views.len());
          }
          if !module_views.is_native_addr(rip) {
            skip_step!();
          }
        }

        let record_now = delay_secs == 0 || trace_start.elapsed().as_secs() >= delay_secs;
        let entry_count = self.trace_state.as_ref().map_or(0usize, |s| s.entries.len());
        let parent_address = call_stack.parent_address();
        call_stack.observe(record_now.then_some(entry_count), rip, instr_len, entry_depth, &kind);
        crate::trace::update_trace_depth(&kind, &mut current_depth);

        // Build disassembly tokens (reuses already-decoded iced instruction)
        let mut token_out = TokenOutput(Vec::new());
        let mut formatter = FormatterKind::GHD({
          let mut f = IntelFormatter::new();
          f.options_mut().set_hex_prefix("0x");
          f.options_mut().set_hex_suffix("");
          f
        });
        formatter.format(&decoded.iced_instr, &mut token_out);
        let tokens = token_out.0;
        let disasm_text: String = tokens.iter().map(|t| t.text.as_str()).collect();

        // Dereference memory operands (reuses already-decoded iced instruction)
        let mut dereferenced = Vec::new();
        if config.dereference_pointers {
          let mem_ops = resolve_memory_operands(decoded.iced_instr.op_count(), &decoded.op_kinds, &tokens, &regs);
          for (_, addr, operand_text) in mem_ops {
            let read_size = match decoded.iced_instr.memory_size() {
              iced_x86::MemorySize::Int8 | iced_x86::MemorySize::UInt8 => 1,
              iced_x86::MemorySize::Int16 | iced_x86::MemorySize::UInt16 => 2,
              iced_x86::MemorySize::Int32 | iced_x86::MemorySize::UInt32 => 4,
              iced_x86::MemorySize::Int64 | iced_x86::MemorySize::UInt64 => 8,
              _ => 4,
            };
            if let Ok(mem_bytes) = self.read_memory(addr as usize, read_size) {
              let value_text = mem_bytes.iter().map(|b| format!("{:02X}", b)).collect::<Vec<_>>().join(" ");
              dereferenced.push(DerefValue { operand_text, resolved_address: addr, value: mem_bytes, value_text });
            }
          }
        }

        let entry_fpu = if config.capture_fpu { self.fpu_state().ok() } else { None };

        let entry = TraceEntry {
          address: rip,
          bytes: instr_bytes,
          tokens,
          disasm_text,
          registers: regs,
          fpu: entry_fpu,
          depth: entry_depth,
          kind,
          dereferenced,
          parent_address,
        };

        // Delay: skip recording until `delay_secs` have elapsed since trace start.
        if delay_secs > 0 && trace_start.elapsed().as_secs() < delay_secs {
          // Still stepping, just not recording this entry.
        } else if let Some(state) = &mut self.trace_state {
          state.entries.push(entry);
          if let Some(ref tx) = progress_tx {
            let len = state.entries.len();
            if len - last_flushed >= 25 {
              let batch: Vec<TraceEntry> = state.entries[last_flushed..].to_vec();
              last_flushed = len;
              let _ = tx.try_send(batch);
              eprintln!("[trace] progress flush: entries={len}");
            }
          }
        }
      }

      // Step one instruction
      step_count += 1;
      if step_over_call {
        finish_step_over_call!();
        continue;
      }

      // If the previous PTRACE_SINGLESTEP hit a software breakpoint (INT3),
      // step_over_bp_if_needed restores the original byte and does its own
      // PTRACE_SINGLESTEP to execute the real instruction. In that case we
      // must NOT do another PTRACE_SINGLESTEP here — that would execute a
      // second instruction per iteration, corrupting the trace.
      let had_bp_hit = self.last_bp_hit.is_some();
      trace_try!("step-over BP cleanup", self.step_over_bp_if_needed());

      if had_bp_hit {
        eprintln!("[trace] step={step_count} bp_step_over: popped INT3 entry, rip advanced by step_over_bp");
        if let Some(state) = &mut self.trace_state {
          state.entries.pop();
        }
        self.status = ProcessStatus::Paused;
        continue;
      }

      let ret = unsafe { nix::libc::ptrace(nix::libc::PTRACE_SINGLESTEP, nix_pid, 0, 0) };
      if ret == -1 {
        stop_trace!(format!("PTRACE_SINGLESTEP failed at 0x{rip:x}: {}", std::io::Error::last_os_error()));
      }
      self.status = ProcessStatus::Running;
      let mut event = trace_try!("wait after single step", self.wait_for_trace_tid_event(trace_tid));
      if step_count < 5 || step_count % 1000 == 0 {
        let post_rip = self.registers().map(|r| r.rip).unwrap_or(0);
        eprintln!("[trace] step={step_count} event={event:?} post_rip=0x{post_rip:x}");
      }
      if matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
        stop_trace!(format!("process died at step={step_count} rip=0x{rip:x}: {event:?}"));
      }
      self.status = ProcessStatus::Paused;

      // If a non-SIGTRAP signal stopped the process, the instruction hasn't
      // executed yet — the signal interrupted before it could run.  Deliver
      // the signal via PTRACE_CONT so the handler runs to completion.  The
      // kernel saved EFLAGS (with TF) in the signal frame; after sigreturn
      // TF is restored, the original instruction executes, and the single-
      // step trap fires → SIGTRAP → StepComplete.
      if matches!(event, DebugEvent::ProcessStopped { .. }) {
        if Self::is_sync_fault(self.last_stop_signal) {
          let skip_rip = rip.wrapping_add(instr_len as u64);
          consecutive_faults += 1;
          if rip == last_fault_addr && consecutive_faults >= MAX_CONSECUTIVE_FAULTS {
            stop_trace!(format!("{consecutive_faults} consecutive faults at 0x{rip:x}"));
          }
          last_fault_addr = rip;
          eprintln!("[trace] sync fault signal={}, skipping 0x{rip:x} → 0x{skip_rip:x} (consecutive={consecutive_faults})", self.last_stop_signal);
          trace_try!("skip sync fault", self.set_rip(skip_rip));
          step_count = step_count.saturating_sub(1);
        } else {
          consecutive_faults = 0;
          last_fault_addr = 0;
          event = trace_try!("deliver signal after step", self.deliver_pending_signal_after_step(trace_tid));
          if matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
            stop_trace!("process exited during signal delivery");
          }
        }
      } else {
        consecutive_faults = 0;
        last_fault_addr = 0;
      }
    }

    let entries_count = self.trace_state.as_ref().map_or(0, |s| s.entries.len());
    let skipped_steps = step_count.saturating_sub(entries_count as u64);
    eprintln!("[trace] done: step_count={step_count} entries={entries_count} skipped={skipped_steps} elapsed_ms={} reason={}", trace_start.elapsed().as_millis(), stop_reason.as_deref().unwrap_or("unknown"));

    // Flush remaining entries via progress channel
    if let Some(ref tx) = progress_tx {
      if let Some(state) = &self.trace_state {
        let len = state.entries.len();
        if len > last_flushed {
          let batch: Vec<TraceEntry> = state.entries[last_flushed..].to_vec();
          let _ = tx.try_send(batch);
        }
      }
    }

    if let (Some(tx), Some(reason)) = (status_tx.as_ref(), stop_reason.as_ref()) {
      let _ = tx.send(crate::trace::trace_stop_message(reason));
    }

    // Collect results
    let entries = self.take_trace_entries();
    if config.pause_after_finish {
      if config.freeze_other_threads {
        self.status = ProcessStatus::Paused;
      } else {
        trace_try!("final pause", self.pause());
      }
    } else {
      trace_try!("final resume", self.resume());
    }
    Ok(entries)
    })();

    match outcome {
      Ok(entries) => Ok(entries),
      Err(err) => {
        if let Some(ref tx) = progress_tx {
          if let Some(state) = &self.trace_state {
            if !state.entries.is_empty() {
              let _ = tx.try_send(state.entries.clone());
            }
          }
        }
        self.take_trace_entries();
        if self.pid == Some(pid) && self.status != ProcessStatus::Dead {
          self.prune_dead_threads();
          if config.pause_after_finish {
            if config.freeze_other_threads {
              self.status = ProcessStatus::Paused;
            } else if let Err(pause_err) = self.pause() {
              eprintln!("[trace] forced pause failed: {pause_err}");
            }
          } else if let Err(resume_err) = self.continue_target(true) {
            eprintln!("[trace] forced resume failed: {resume_err}");
          }
        }
        Err(err)
      }
    }
  }
}

#[cfg(test)]
mod wine_bitness_tests {
  use super::*;
  use iced_x86::Instruction;

  // Spaced-path maps excerpt (path contains spaces — exactly the case the old
  // `parts[5]` parse failed on).
  const SPACED_MAPS: &str = "\
567f1000-56800000 ---p 00000000 00:00 0
56800000-568d0000 r-xp 00000000 08:00 12345 /opt/Programs/Spaced Target/data/spaced_target.exe
568d0000-56900000 r--p 000d0000 08:00 12345 /opt/Programs/Spaced Target/data/spaced_target.exe
";

  // WoW64 layout: the 64-bit helper maps lowest, the I386 target above it.
  const WOW64_MAPS: &str = "\
00110000-00120000 r-xp 00000000 08:00 1111 /usr/lib/wine/wow64cpu.dll
00400000-00410000 r-xp 00000000 08:00 2222 /opt/Programs/Spaced Target/data/spaced_target.exe
7f000000-7f001000 r-xp 00000000 08:00 3333 /usr/lib/wine/ntdll.so
";

  #[test]
  fn maps_path_at_rejoins_spaced_paths() {
    let path = maps_path_at(SPACED_MAPS, 0x568d1000).unwrap();
    assert_eq!(path, "/opt/Programs/Spaced Target/data/spaced_target.exe");
  }

  #[test]
  fn maps_path_at_hits_private_region_of_packed_image() {
    // `address` sits inside the second region of the image; the path still
    // resolves so the MZ base can be found at the group's lowest start (0x56800000).
    let p = maps_path_at(SPACED_MAPS, 0x568e0000).unwrap();
    assert_eq!(p, "/opt/Programs/Spaced Target/data/spaced_target.exe");
  }

  #[test]
  fn maps_path_at_returns_none_outside_mappings() {
    assert_eq!(maps_path_at(SPACED_MAPS, 0x7fff_0000_0000), None);
  }

  #[test]
  fn resolve_wine_bitness_prefers_i386_over_x8664_helpers() {
    // wow64cpu.dll (64) is scanned *before* the 32-bit exe in memory order.
    let scan = [Some(64), Some(64), Some(32), None];
    assert_eq!(resolve_wine_bitness(&scan), Some(32));
  }

  #[test]
  fn resolve_wine_bitness_genuine_64bit_wine_falls_back_to_64() {
    let scan = [Some(64), Some(64), None, Some(64)];
    assert_eq!(resolve_wine_bitness(&scan), Some(64));
  }

  #[test]
  fn resolve_wine_bitness_no_pe_means_none() {
    assert_eq!(resolve_wine_bitness(&[None, None]), None);
  }

  #[test]
  fn wow64_layout_chooses_the_target_image_for_contained_address() {
    // The containing region belongs to the target image (whose group base is
    // 0x400000), not the lower wow64cpu.dll.  The map *structure* is what
    // selects the image; this guards the ordering/grouping logic.
    let p = maps_path_at(WOW64_MAPS, 0x00400800).unwrap();
    assert_eq!(p, "/opt/Programs/Spaced Target/data/spaced_target.exe");
    assert!(maps_path_at(WOW64_MAPS, 0x400800).unwrap().contains("spaced_target.exe"));
  }

  fn decode_one(bytes: &[u8], bitness: u32, address: u64) -> Instruction {
    let mut d = Decoder::new(bitness, bytes, DecoderOptions::NONE);
    d.set_ip(address);
    d.decode()
  }

  #[test]
  fn wow64_dump_tail_decodes_as_32bit() {
    // Live bytes read from a 32-bit image at +0x4E03A6 (base 0x400000, real 0x8E03A6).
    let dump = [0x00, 0x39, 0x1D, 0xC0, 0x6C, 0xA2, 0x00, 0x75, 0x0C, 0x68, 0x6E, 0x07, 0x8E, 0x00, 0xFF, 0x15, 0x70, 0x92, 0x93, 0x00, 0x59, 0xE8, 0x9C, 0x03, 0x00, 0x00, 0x68, 0x90, 0x0A, 0x9C, 0x00, 0x68, 0x8C, 0x0A, 0x9C, 0x00, 0xE8, 0x87, 0x03, 0x00, 0x00];

    // 00 39 → add [ecx], bh  (32-bit: 1-byte operand-size group)
    let i = decode_one(&dump[0..2], 32, 0x8E03A6);
    assert_eq!(i.mnemonic(), iced_x86::Mnemonic::Add);

    // 1D C0 6C A2 00 → sbb eax, 0xA26CC0 (imm32)
    let i = decode_one(&dump[2..7], 32, 0x8E03A8);
    assert_eq!(i.mnemonic(), iced_x86::Mnemonic::Sbb);

    // 75 0C → jne rel8
    let i = decode_one(&dump[7..9], 32, 0x8E03AD);
    assert_eq!(i.mnemonic(), iced_x86::Mnemonic::Jne);

    // FF 15 70 92 93 00 → call dword ptr [0x939270]  (absolute, NOT rip-relative)
    let i = decode_one(&dump[14..20], 32, 0x8E03B4);
    assert_eq!(i.mnemonic(), iced_x86::Mnemonic::Call);
    assert_eq!(i.memory_size(), iced_x86::MemorySize::DwordOffset);
    assert!(!i.is_ip_rel_memory_operand());
  }

  #[test]
  fn a1_row_is_32bit_moffs_mov_not_64bit() {
    // A1 AC AF A6 00 at 0x8E03CD:
    //   32-bit:  mov eax, [0x00A6AFAC]   (len 5)
    //   64-bit:  mov rax, moffs64        (would need 8+ bytes)
    let bytes = [0xA1, 0xAC, 0xAF, 0xA6, 0x00];
    let mut d = Decoder::new(32, &bytes, DecoderOptions::NONE);
    d.set_ip(0x8E03CD);
    assert_eq!(d.can_decode(), true);
    let i = d.decode();
    assert_eq!(i.mnemonic(), iced_x86::Mnemonic::Mov);
    assert_eq!(i.len(), 5);
    assert_eq!(i.op0_register(), iced_x86::Register::EAX);
    assert_eq!(i.memory_displacement64(), 0x00A6AFAC);
  }

  #[test]
  fn ff35_row_is_32bit_dword_push_not_64bit_qword() {
    // FF 35 A8 AF A6 00 at 0x8E03DB:
    //   32-bit: push dword ptr [0x00A6AFA8]
    //   64-bit: push qword ptr [rip+disp32]  (qword, ip-relative)
    let bytes = [0xFF, 0x35, 0xA8, 0xAF, 0xA6, 0x00];
    let i32 = decode_one(&bytes, 32, 0x8E03DB);
    assert_eq!(i32.mnemonic(), iced_x86::Mnemonic::Push);
    assert_eq!(i32.memory_size(), iced_x86::MemorySize::UInt32);
    assert_eq!(i32.memory_displacement64(), 0x00A6AFA8);

    let i64 = decode_one(&bytes, 64, 0x8E03DB);
    assert_eq!(i64.mnemonic(), iced_x86::Mnemonic::Push);
    assert_eq!(i64.memory_size(), iced_x86::MemorySize::UInt64);
    assert!(i64.is_ip_rel_memory_operand());
  }
}
