use crate::nav::{NavHistories, NavPane};
use crate::trace::{TraceConfig, TraceEntry};
use crate::{Breakpoint, DebugEvent, DisasmSyntax, DisassembledInstr, FpuState, HookInfo, HookLookup, HwCondition, MemoryEdit, ProcessStatus, Registers};

pub struct KernelDbg {
  pid: Option<i32>,
  bitness: Option<u32>,
  endianness: Option<common::Endian>,
  status: ProcessStatus,
  breakpoints: Vec<Breakpoint>,
  memory_edits: Vec<MemoryEdit>,
  nav: NavHistories,
  current_address: u64,
  default_syntax: DisasmSyntax,
  hooks: Vec<HookInfo>,
}

impl KernelDbg {
  pub fn new() -> Self {
    Self {
      pid: None,
      bitness: None,
      endianness: None,
      status: ProcessStatus::Dead,
      breakpoints: Vec::new(),
      memory_edits: Vec::new(),
      nav: NavHistories::new(),
      current_address: 0,
      default_syntax: DisasmSyntax::Intel,
      hooks: Vec::new(),
    }
  }

  pub fn pid(&self) -> Option<i32> { self.pid }
  pub fn is_attached(&self) -> bool { self.pid.is_some() }
  pub fn status(&self) -> ProcessStatus { self.status }

  /// Live state from `/proc` plus the cached status (the kernel backend has
  /// no park bookkeeping; its stop state is whatever pause/resume reported).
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
  pub fn bitness(&self) -> Option<u32> { self.bitness }
  pub fn endianness(&self) -> common::Endian { self.endianness.unwrap_or(common::Endian::machine()) }
  pub fn breakpoints(&self) -> &[Breakpoint] { &self.breakpoints }
  pub fn drain_pending_events(&mut self) -> Vec<DebugEvent> { Vec::new() }
  pub fn bp_list(&self) -> &[Breakpoint] { &self.breakpoints }
  pub fn set_syntax(&mut self, syntax: DisasmSyntax) { self.default_syntax = syntax; }
  pub fn syntax(&self) -> DisasmSyntax { self.default_syntax }
  pub fn sync_pid(&mut self, pid: Option<i32>) { self.pid = pid; }
  pub fn sync_endianness(&mut self, endian: common::Endian) { self.endianness = Some(endian); }
  pub fn memory_edits(&self) -> &[MemoryEdit] { &self.memory_edits }
  pub fn current_address(&self) -> u64 { self.current_address }
  pub fn go_to_address(&mut self, address: u64) { self.current_address = address; }
  pub fn nav_history(&self, pane: NavPane) -> &[(u64, String)] { self.nav.get(pane).entries() }
  pub fn nav_index(&self, pane: NavPane) -> usize { self.nav.get(pane).index() }
  pub fn nav_can_back(&self, pane: NavPane) -> bool { self.nav.get(pane).can_back() }
  pub fn nav_can_forward(&self, pane: NavPane) -> bool { self.nav.get(pane).can_forward() }
  pub fn hooks(&self) -> &[HookInfo] { &self.hooks }

  pub fn attach(&mut self, _pid: i32) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn run(&mut self, _path: &str, _args: &[&str]) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn detach(&mut self) -> Result<(), Box<dyn std::error::Error>> { Ok(()) }

  pub fn place_bp(&mut self, _address: usize) -> Result<u64, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn place_sw_bp(&mut self, _address: usize) -> Result<u64, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn place_hw_bp(&mut self, _address: usize, _size: u8, _condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn place_hw_wp(&mut self, _address: usize, _size: u8, _condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn place_hw_pb(&mut self, _address: usize, _condition: HwCondition, _count: u64) -> Result<u64, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn get_hw_pb_count(&self, _bp_id: u64) -> Result<u64, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn place_conditional_bp(&mut self, _address: usize, _condition: &str) -> Result<u64, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn remove_bp(&mut self, _id: u64) -> Result<(), Box<dyn std::error::Error>> { Ok(()) }
  pub fn enable_bp(&mut self, _id: u64) -> Result<(), Box<dyn std::error::Error>> { Ok(()) }
  pub fn disable_bp(&mut self, _id: u64) -> Result<(), Box<dyn std::error::Error>> { Ok(()) }
  pub fn set_breakpoints(&mut self, bps: Vec<Breakpoint>) { self.breakpoints = bps; }

  pub fn registers(&self) -> Result<Registers, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn set_registers(&mut self, _regs: &Registers) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn set_rip(&mut self, _address: u64) -> Result<u64, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn fpu_state(&self) -> Result<FpuState, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn set_fpu_state(&mut self, _state: &FpuState) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }

  pub fn read_memory(&self, _address: usize, _length: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn read_mem(&self, _address: usize, _len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn write_bytes(&mut self, _address: usize, _bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn write_value(&mut self, _address: u64, _view: crate::HexViewType, _value: &str) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn pop_memory_edit(&mut self) -> Option<MemoryEdit> { self.memory_edits.pop() }
  pub fn add_memory_edit(&mut self, edit: MemoryEdit) { self.memory_edits.push(edit); }
  pub fn remove_memory_edit(&mut self, index: usize) -> Option<MemoryEdit> { if index < self.memory_edits.len() { Some(self.memory_edits.remove(index)) } else { None } }
  pub fn undo_last_write(&mut self) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn undo_write(&mut self, _index: usize) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }

  pub fn disassemble(&self, _address: u64, _count: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn disassemble_with_syntax(&self, _address: u64, _count: usize, _syntax: DisasmSyntax) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn disassemble_around(&self, _address: u64, _before: usize, _after: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn disassemble_around_with_syntax(&self, _address: u64, _before: usize, _after: usize, _syntax: DisasmSyntax) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }

  pub fn hex_dump(&self, _address: u64, _length: usize, _format: crate::HexFormat, _view: crate::HexViewType) -> Result<Vec<crate::HexLine>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn assemble(&self, _code: &str, _address: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn read_stack(&self, _count: usize) -> Result<Vec<(u64, u64)>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }

  pub fn allocate(&mut self, _size: usize) -> Result<u64, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn allocate_near(&mut self, _size: usize, _target_addr: u64) -> Result<u64, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn deallocate(&mut self, _address: u64, _size: usize) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn allocations(&self) -> &[(u64, usize)] { &[] }
  pub fn free_allocation(&mut self, _index: usize) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn free_allocations(&mut self) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }

  pub fn place_hook(&mut self, _info: HookInfo) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn remove_hook(&mut self, _lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn enable_hook(&mut self, _lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn disable_hook(&mut self, _lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn get_hook(&self, _lookup: &HookLookup) -> Option<HookInfo> { None }

  pub fn push_nav(&mut self, pane: NavPane, addr: u64, label: String) { self.nav.get_mut(pane).push(addr, label); }
  pub fn nav_back(&mut self, pane: NavPane) -> Option<u64> { self.nav.get_mut(pane).back() }
  pub fn nav_forward(&mut self, pane: NavPane) -> Option<u64> { self.nav.get_mut(pane).forward() }

  pub fn write_u8(&mut self, address: usize, value: u8) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &[value]) }
  pub fn write_u16(&mut self, address: usize, value: u16) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_u32(&mut self, address: usize, value: u32) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_u64(&mut self, address: usize, value: u64) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_f32(&mut self, address: usize, value: f32) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_f64(&mut self, address: usize, value: f64) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
  pub fn write_ptr(&mut self, address: usize, value: usize) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }

  pub fn resume(&mut self) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn pause(&mut self) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn terminate(&mut self) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn step_in(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn step_over(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn step_over_bp_if_needed(&mut self) -> Result<(), Box<dyn std::error::Error>> { Ok(()) }
  pub fn try_wait_for_event(&mut self) -> Result<Option<DebugEvent>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn wait_for_event(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn wait_for_event_timeout(&mut self, _timeout: std::time::Duration) -> Result<DebugEvent, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }

  pub fn start_trace(&mut self, _config: TraceConfig) -> Result<(), Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
  pub fn stop_trace_request(&self) {}
  pub fn take_trace_entries(&mut self) -> Vec<TraceEntry> { Vec::new() }
  pub fn trace_entries(&self) -> &[TraceEntry] { &[] }
  pub fn is_tracing(&self) -> bool { false }
  pub fn run_trace_with_config(&mut self, _config: TraceConfig, _progress_tx: Option<crossbeam::channel::Sender<Vec<TraceEntry>>>, _status_tx: Option<crossbeam::channel::Sender<String>>) -> Result<Vec<TraceEntry>, Box<dyn std::error::Error>> { Err("kernel backend not yet implemented".into()) }
}
