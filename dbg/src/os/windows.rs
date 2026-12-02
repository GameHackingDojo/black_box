use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Formatter, GasFormatter, IntelFormatter, NasmFormatter, OpKind, code_asm::CodeAssembler};

use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::Diagnostics::Debug::{
    ContinueDebugEvent, DebugActiveProcess, DebugActiveProcessStop, DebugBreakProcess,
    DebugSetProcessKillOnExit,
    CONTEXT_ALL_AMD64, CONTEXT_ALL_X86, CONTEXT_CONTROL_AMD64, CONTEXT_CONTROL_X86,
    CONTEXT_DEBUG_REGISTERS_AMD64, CONTEXT_DEBUG_REGISTERS_X86, CONTEXT, CONTEXT_FLAGS,
    GetThreadContext, SetThreadContext,
};
use windows::Win32::System::Threading::{
    GetCurrentProcess, OpenProcess, OpenThread, ResumeThread, SuspendThread, TerminateProcess,
    PROCESS_ALL_ACCESS, PROCESS_QUERY_LIMITED_INFORMATION, THREAD_ALL_ACCESS,
    THREAD_GET_CONTEXT, THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME,
};

use ntapi::ntzwapi::{ZwReadVirtualMemory, ZwWriteVirtualMemory};

use crate::nav::{NavHistories, NavPane};
use crate::{
    assemble_line, bp_type_for_condition, decode_instruction, hex_values_from_bytes,
    hex_values_from_bytes_e, hw_bp_length_for_size, is_counting_condition, parse_u64,
    parse_value_as_bytes, parse_value_as_bytes_e, BpType, Breakpoint, DebugEvent, DisasmSyntax,
    DisassembledInstr, FormatterKind, FpuState, HexCell, HexFormat, HexLine, HexViewType,
    HookInfo, HookLookup, HookType, HwCondition, INT3, MemoryEdit, ProcessStatus, Registers,
    TokenOutput, WatchpointHit,
};
use crate::trace::{
    DerefValue, TraceBreakpointMode, TraceConfig, TraceEntry, TraceEntryKind, TraceState,
    classify_trace_instruction, evaluate_trace_condition, resolve_memory_operands,
    should_step_into_call, trace_step_over_timeout_error,
};

// The `windows` crate splits the CONTEXT flag constants per architecture; these
// aliases keep every call site below arch-agnostic.
#[cfg(target_arch = "x86")]
const CONTEXT_ALL: CONTEXT_FLAGS = CONTEXT_ALL_X86;
#[cfg(target_arch = "x86")]
const CONTEXT_DEBUG_REGISTERS: CONTEXT_FLAGS = CONTEXT_DEBUG_REGISTERS_X86;
#[cfg(not(target_arch = "x86"))]
const CONTEXT_ALL: CONTEXT_FLAGS = CONTEXT_ALL_AMD64;
#[cfg(not(target_arch = "x86"))]
const CONTEXT_DEBUG_REGISTERS: CONTEXT_FLAGS = CONTEXT_DEBUG_REGISTERS_AMD64;
#[cfg(target_arch = "x86")]
const CONTEXT_CONTROL: CONTEXT_FLAGS = CONTEXT_CONTROL_X86;
#[cfg(not(target_arch = "x86"))]
const CONTEXT_CONTROL: CONTEXT_FLAGS = CONTEXT_CONTROL_AMD64;
// ── Raw FFI ────────────────────────────────────────────────────────────

const EXCEPTION_DEBUG_EVENT_CODE: u32 = 1;
const CREATE_THREAD_DEBUG_EVENT_CODE: u32 = 2;
const CREATE_PROCESS_DEBUG_EVENT_CODE: u32 = 3;
const EXIT_THREAD_DEBUG_EVENT_CODE: u32 = 4;
const EXIT_PROCESS_DEBUG_EVENT_CODE: u32 = 5;
const LOAD_DLL_DEBUG_EVENT_CODE: u32 = 6;
const UNLOAD_DLL_DEBUG_EVENT_CODE: u32 = 7;
const OUTPUT_DEBUG_STRING_EVENT_CODE: u32 = 8;
const RIP_EVENT_CODE: u32 = 9;

const EXCEPTION_BREAKPOINT_CODE: u32 = 0x80000003;
const EXCEPTION_SINGLE_STEP_CODE: u32 = 0x80000004;

const DBG_CONTINUE: windows::Win32::Foundation::NTSTATUS = windows::Win32::Foundation::NTSTATUS(0x00010002u32 as i32);
const DBG_EXCEPTION_NOT_HANDLED: windows::Win32::Foundation::NTSTATUS = windows::Win32::Foundation::NTSTATUS(0x80010001u32 as i32);

#[repr(C)]
struct RawDebugEvent {
    event_code: u32,
    process_id: u32,
    thread_id: u32,
    u: RawDebugEventUnion,
}

#[repr(C)]
union RawDebugEventUnion {
    exception: RawExceptionDebugInfo,
    /// First pointer-sized field of the `LOAD_DLL`/`CREATE_PROCESS` debug info:
    /// the module file handle the debugger must close (or it leaks one per
    /// module load).
    file: *mut c_void,
    /// `EXIT_PROCESS` debug info exit code (offset 0).
    exit_code: u32,
    _pad: [u8; 160],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawExceptionDebugInfo {
    exception_record: RawExceptionRecord,
    first_chance: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawExceptionRecord {
    code: u32,
    flags: u32,
    record: *mut RawExceptionRecord,
    address: *mut c_void,
    number_parameters: u32,
    _reserved: u32,
    exception_information: [u64; 15],
}

#[repr(C)]
struct ThreadEntry32 {
    size: u32,
    usage: u32,
    thread_id: u32,
    owner_process_id: u32,
    base_pri: i32,
    delta_pri: i32,
    flags: u32,
}

const TH32CS_SNAPTHREAD: u32 = 0x00000004;

unsafe extern "system" {
    fn WaitForDebugEvent(lpDebugEvent: *mut RawDebugEvent, dwMilliseconds: u32) -> i32;
    fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut c_void;
    fn Thread32First(h_snapshot: *mut c_void, lpte: *mut ThreadEntry32) -> i32;
    fn Thread32Next(h_snapshot: *mut c_void, lpte: *mut ThreadEntry32) -> i32;
}

// ── Helpers ─────────────────────────────────────────────────────────────

fn proc_handle(h: HANDLE) -> common::Process { common::Process::Windows(h.0) }

fn open_process_full(pid: i32) -> Result<HANDLE, Box<dyn std::error::Error>> {
    unsafe { OpenProcess(PROCESS_ALL_ACCESS, false, pid as u32) }
        .map_err(|e| format!("OpenProcess({pid}) failed: {e}").into())
}

fn get_thread_ids(pid: i32) -> Vec<u32> {
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == -1isize as *mut c_void {
            return Vec::new();
        }
        let mut entry = ThreadEntry32 { size: std::mem::size_of::<ThreadEntry32>() as u32, usage: 0, thread_id: 0, owner_process_id: 0, base_pri: 0, delta_pri: 0, flags: 0 };
        let mut ids = Vec::new();
        if Thread32First(snap, &mut entry) != 0 {
            loop {
                if entry.owner_process_id == pid as u32 {
                    ids.push(entry.thread_id);
                }
                if Thread32Next(snap, &mut entry) == 0 { break; }
            }
        }
        CloseHandle(HANDLE(snap)).ok();
        ids
    }
}

fn open_thread_full(tid: u32) -> Result<HANDLE, Box<dyn std::error::Error>> {
    unsafe { OpenThread(THREAD_ALL_ACCESS, false, tid) }
        .map_err(|e| format!("OpenThread({tid}) failed: {e}").into())
}

fn suspend_thread_handle(tid: u32) -> Result<(), Box<dyn std::error::Error>> {
    let h = open_thread_full(tid)?;
    let r = unsafe { SuspendThread(h) };
    unsafe { CloseHandle(h).ok(); }
    if r == u32::MAX { return Err(format!("SuspendThread({tid}) failed").into()); }
    Ok(())
}

fn resume_thread_handle(tid: u32) -> Result<(), Box<dyn std::error::Error>> {
    let h = open_thread_full(tid)?;
    let r = unsafe { ResumeThread(h) };
    unsafe { CloseHandle(h).ok(); }
    if r == u32::MAX { return Err(format!("ResumeThread({tid}) failed").into()); }
    Ok(())
}

fn suspend_all(pid: i32, threads: &[u32]) {
    for &tid in threads {
        let _ = suspend_thread_handle(tid);
    }
}

fn resume_all(_pid: i32, threads: &[u32]) {
    for &tid in threads {
        let _ = resume_thread_handle(tid);
    }
}

fn nt_handle(h: HANDLE) -> *mut ntapi::winapi::ctypes::c_void {
    h.0 as *mut ntapi::winapi::ctypes::c_void
}

fn read_mem_raw(handle: HANDLE, addr: usize, buf: &mut [u8]) -> Result<(), Box<dyn std::error::Error>> {
    let mut bytes_read = 0usize;
    let status = unsafe {
        ZwReadVirtualMemory(nt_handle(handle), addr as *mut ntapi::winapi::ctypes::c_void, buf.as_mut_ptr() as *mut ntapi::winapi::ctypes::c_void, buf.len(), &mut bytes_read)
    };
    if status < 0 { return Err(format!("ZwReadVirtualMemory(addr=0x{addr:x}) failed: status=0x{status:x}").into()); }
    Ok(())
}

fn write_mem_raw(handle: HANDLE, addr: usize, buf: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let mut bytes_written = 0usize;
    let status = unsafe {
        ZwWriteVirtualMemory(nt_handle(handle), addr as *mut ntapi::winapi::ctypes::c_void, buf.as_ptr() as *mut ntapi::winapi::ctypes::c_void, buf.len(), &mut bytes_written)
    };
    if status < 0 { return Err(format!("ZwWriteVirtualMemory(addr=0x{addr:x}) failed: status=0x{status:x}").into()); }
    Ok(())
}

fn read_word_raw(handle: HANDLE, addr: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let mut buf = [0u8; 8];
    read_mem_raw(handle, addr, &mut buf)?;
    Ok(u64::from_ne_bytes(buf))
}

fn write_word_raw(handle: HANDLE, addr: usize, data: u64) -> Result<(), Box<dyn std::error::Error>> {
    write_mem_raw(handle, addr, &data.to_ne_bytes())
}

fn read_process_mem(handle: HANDLE, addr: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut buf = vec![0u8; len];
    read_mem_raw(handle, addr, &mut buf)?;
    Ok(buf)
}

/// The Win32 `CONTEXT` structure is declared `DECLSPEC_ALIGN(16)` on x86_64,
/// but the `windows` crate exposes it as plain `#[repr(C)]` (only 8-byte
/// alignment).  Handing an address that is 8-mod-16 to `GetThreadContext` or
/// `SetThreadContext` fails with `ERROR_NOACCESS` (998), so every context
/// buffer must go through this explicitly 16-byte-aligned wrapper.  Without it
/// the failure is layout-dependent: it appears or disappears depending on how
/// the compiler happens to place the stack slot.
#[repr(C, align(16))]
struct AlignedContext(CONTEXT);

fn get_context_full(_handle: HANDLE, tid: u32) -> Result<CONTEXT, Box<dyn std::error::Error>> {
    let h = open_thread_full(tid)?;
    let mut aligned = AlignedContext(unsafe { std::mem::zeroed() });
    aligned.0.ContextFlags = CONTEXT_ALL;
    let r = unsafe { GetThreadContext(h, &mut aligned.0) };
    unsafe { CloseHandle(h).ok(); }
    if let Err(e) = r { return Err(format!("GetThreadContext(tid={tid}) failed: {e}").into()); }
    Ok(aligned.0)
}

fn set_context_full(_handle: HANDLE, tid: u32, ctx: &CONTEXT) -> Result<(), Box<dyn std::error::Error>> {
    let h = open_thread_full(tid)?;
    let aligned = AlignedContext(*ctx);
    let r = unsafe { SetThreadContext(h, &aligned.0) };
    unsafe { CloseHandle(h).ok(); }
    if let Err(e) = r { return Err(format!("SetThreadContext(tid={tid}) failed: {e}").into()); }
    Ok(())
}

fn get_debug_reg(_handle: HANDLE, tid: u32, slot: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let mut aligned = AlignedContext(unsafe { std::mem::zeroed() });
    aligned.0.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    let h = open_thread_full(tid)?;
    let r = unsafe { GetThreadContext(h, &mut aligned.0) };
    unsafe { CloseHandle(h).ok(); }
    if let Err(e) = r { return Err(format!("GetThreadContext(DR, tid={tid}) failed: {e}").into()); }
    let ctx = &aligned.0;
    Ok(match slot {
        0 => ctx.Dr0,
        1 => ctx.Dr1,
        2 => ctx.Dr2,
        3 => ctx.Dr3,
        6 => ctx.Dr6,
        7 => ctx.Dr7,
        _ => 0,
    })
}

fn set_debug_reg(_handle: HANDLE, tid: u32, slot: usize, value: u64) -> Result<(), Box<dyn std::error::Error>> {
    let h = open_thread_full(tid)?;
    let mut aligned = AlignedContext(unsafe { std::mem::zeroed() });
    aligned.0.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    let r = unsafe { GetThreadContext(h, &mut aligned.0) };
    if let Err(e) = r { unsafe { CloseHandle(h).ok(); } return Err(format!("GetThreadContext(DR, tid={tid}) failed: {e}").into()); }
    match slot {
        0 => aligned.0.Dr0 = value,
        1 => aligned.0.Dr1 = value,
        2 => aligned.0.Dr2 = value,
        3 => aligned.0.Dr3 = value,
        6 => aligned.0.Dr6 = value,
        7 => aligned.0.Dr7 = value,
        _ => {}
    }
    let r = unsafe { SetThreadContext(h, &aligned.0) };
    unsafe { CloseHandle(h).ok(); }
    if let Err(e) = r { return Err(format!("SetContext(DR, tid={tid}) failed: {e}").into()); }
    Ok(())
}

/// Program the whole DR0-DR3/DR7 image in ONE `SetThreadContext`.  One call is
/// ~5x cheaper than read-modify-writing each register, and it avoids the
/// intermediate state where DR7 already enables a slot whose address has not
/// been written yet.  `ContextFlags` gates the write to the debug registers.
fn set_debug_regs(tid: u32, dr0: u64, dr1: u64, dr2: u64, dr3: u64, dr7: u64) -> Result<(), Box<dyn std::error::Error>> {
    let h = open_thread_full(tid)?;
    let mut aligned = AlignedContext(unsafe { std::mem::zeroed() });
    aligned.0.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    aligned.0.Dr0 = dr0;
    aligned.0.Dr1 = dr1;
    aligned.0.Dr2 = dr2;
    aligned.0.Dr3 = dr3;
    aligned.0.Dr6 = 0; // drop any stale status bits
    aligned.0.Dr7 = dr7;
    let r = unsafe { SetThreadContext(h, &aligned.0) };
    unsafe { CloseHandle(h).ok(); }
    if let Err(e) = r { return Err(format!("SetThreadContext(DR, tid={tid}) failed: {e}").into()); }
    Ok(())
}

/// Clear `EFLAGS.TF` with a `CONTEXT_CONTROL`-only get/set.  A `CONTEXT_ALL`
/// write also rewrites DR6, and on this platform that ZEROES the debug-status
/// bits that identify which hardware breakpoint fired -- so trap-flag handling
/// must stay away from the debug registers.
fn clear_trap_flag(tid: u32) -> Result<(), Box<dyn std::error::Error>> {
    let h = open_thread_full(tid)?;
    let mut aligned = AlignedContext(unsafe { std::mem::zeroed() });
    aligned.0.ContextFlags = CONTEXT_CONTROL;
    let r = unsafe { GetThreadContext(h, &mut aligned.0) };
    if r.is_err() { unsafe { CloseHandle(h).ok(); } return Err(format!("GetThreadContext(control, tid={tid}) failed: {r:?}").into()); }
    aligned.0.EFlags &= !0x100;
    let r = unsafe { SetThreadContext(h, &aligned.0) };
    unsafe { CloseHandle(h).ok(); }
    if let Err(e) = r { return Err(format!("SetThreadContext(control, tid={tid}) failed: {e}").into()); }
    Ok(())
}

fn evaluate_condition(ctx: &CONTEXT, condition: &str) -> bool {
    let condition = condition.trim();
    if condition.is_empty() { return true; }
    let parts: Vec<&str> = condition.split_whitespace().collect();
    if parts.len() != 3 { return true; }
    let reg_val = match parts[0].to_lowercase().as_str() {
        "rax" => ctx.Rax,
        "rbx" => ctx.Rbx,
        "rcx" => ctx.Rcx,
        "rdx" => ctx.Rdx,
        "rsi" => ctx.Rsi,
        "rdi" => ctx.Rdi,
        "rbp" => ctx.Rbp,
        "rsp" => ctx.Rsp,
        "rip" => ctx.Rip,
        "r8" => ctx.R8,
        "r9" => ctx.R9,
        "r10" => ctx.R10,
        "r11" => ctx.R11,
        "r12" => ctx.R12,
        "r13" => ctx.R13,
        "r14" => ctx.R14,
        "r15" => ctx.R15,
        "eflags" => ctx.EFlags as u64,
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

fn ctx_to_regs(ctx: &CONTEXT) -> Registers {
    Registers {
        rax: ctx.Rax, rbx: ctx.Rbx, rcx: ctx.Rcx, rdx: ctx.Rdx,
        rsi: ctx.Rsi, rdi: ctx.Rdi, rbp: ctx.Rbp, rsp: ctx.Rsp,
        r8: ctx.R8, r9: ctx.R9, r10: ctx.R10, r11: ctx.R11,
        r12: ctx.R12, r13: ctx.R13, r14: ctx.R14, r15: ctx.R15,
        rip: ctx.Rip, eflags: ctx.EFlags as u64,
        cs: ctx.SegCs as u64, ss: ctx.SegSs as u64, ds: ctx.SegDs as u64,
        es: ctx.SegEs as u64, fs: ctx.SegFs as u64, gs: ctx.SegGs as u64,
        fs_base: 0, gs_base: 0,
    }
}

fn regs_to_ctx(ctx: &mut CONTEXT, regs: &Registers) {
    ctx.Rax = regs.rax; ctx.Rbx = regs.rbx; ctx.Rcx = regs.rcx; ctx.Rdx = regs.rdx;
    ctx.Rsi = regs.rsi; ctx.Rdi = regs.rdi; ctx.Rbp = regs.rbp; ctx.Rsp = regs.rsp;
    ctx.R8 = regs.r8; ctx.R9 = regs.r9; ctx.R10 = regs.r10; ctx.R11 = regs.r11;
    ctx.R12 = regs.r12; ctx.R13 = regs.r13; ctx.R14 = regs.r14; ctx.R15 = regs.r15;
    ctx.Rip = regs.rip; ctx.EFlags = regs.eflags as u32;
}

// ── process_bitness / process_endianness (kept from stub) ──────────────

pub fn process_bitness(proc: &common::Process) -> Result<u32, Box<dyn std::error::Error>> {
    use windows::Win32::System::Threading::IsWow64Process;

    let mut sys_info: std::mem::MaybeUninit<windows::Win32::System::SystemInformation::SYSTEM_INFO> = std::mem::MaybeUninit::uninit();
    unsafe { windows::Win32::System::SystemInformation::GetNativeSystemInfo(sys_info.as_mut_ptr()) };
    let sys_info = unsafe { sys_info.assume_init() };
    let arch = unsafe { sys_info.Anonymous.Anonymous.wProcessorArchitecture };
    if arch.0 == 0 { return Ok(32); }

    // `Process::pid` resolves both a real handle and a pid-only `Unix(pid)`
    // target; never reinterpret a handle as a pid.
    let pid = proc.pid();
    if pid <= 0 { return Err(format!("invalid pid {pid}").into()); }
    let mut wow64 = windows::core::BOOL(0);
    let h = unsafe { OpenProcess(PROCESS_ALL_ACCESS, false, pid as u32) }
        .map_err(|e| format!("OpenProcess({pid}) failed: {e}"))?;
    let ret = unsafe { IsWow64Process(h, &mut wow64) };
    unsafe { CloseHandle(h).ok(); }
    if ret.is_err() { return Err("IsWow64Process failed".into()); }
    Ok(if wow64.as_bool() { 32 } else { 64 })
}

pub fn process_endianness(_proc: &common::Process) -> Result<common::Endian, Box<dyn std::error::Error>> {
    Ok(common::Endian::Little)
}

pub fn image_bitness(_proc: &common::Process, _address: u64) -> Result<Option<u32>, Box<dyn std::error::Error>> {
    Ok(None)
}

// ── StdDbg struct ────────────────────────────────────────────────────────

#[derive(Default)]
pub struct StdDbg {
    pid: Option<i32>,
    handle: Option<HANDLE>,
    thread_ids: Vec<u32>,
    bitness: Option<u32>,
    endianness: Option<common::Endian>,
    status: ProcessStatus,
    breakpoints: Vec<Breakpoint>,
    hw_slots: [Option<u64>; 4],
    /// Bumped whenever the DR image changes.  A thread records the version it
    /// was last programmed with, so `rearm_hw_all` can skip unchanged threads
    /// instead of doing context round-trips on every resume().
    dr_version: u64,
    armed_threads: std::collections::HashMap<u32, u64>,
    next_id: u64,
    last_bp_hit: Option<u64>,
    memory_edits: Vec<MemoryEdit>,
    nav: NavHistories,
    current_address: u64,
    default_syntax: DisasmSyntax,
    pool: mm::MemoryPool,
    hooks: Vec<HookInfo>,
    pending_exit: Option<DebugEvent>,
    trace_state: Option<TraceState>,
    trace_stop_flag: Option<Arc<AtomicBool>>,
    last_stop_signal: i32,
}
// `HANDLE` is a bare kernel-object pointer, so it is not auto-`Send`. A `StdDbg`
// is still owned by exactly one thread at a time (the debugger thread, moved
// between channels), which is the same argument the internal backend already
// makes for its shared-memory mapping.
unsafe impl Send for StdDbg {}
unsafe impl Sync for StdDbg {}
impl Drop for StdDbg {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() { unsafe { CloseHandle(h).ok(); } }
    }
}

impl StdDbg {
    pub fn new() -> Self {
        StdDbg {
            pid: None, handle: None, thread_ids: Vec::new(),
            bitness: None, endianness: None, status: ProcessStatus::Dead,
            breakpoints: Vec::new(), hw_slots: [None, None, None, None],
            dr_version: 0, armed_threads: std::collections::HashMap::new(),
            next_id: 1, last_bp_hit: None, memory_edits: Vec::new(),
            current_address: 0, default_syntax: DisasmSyntax::Gas,
            pool: mm::MemoryPool::new(), hooks: Vec::new(),
            nav: NavHistories::new(), pending_exit: None,
            trace_state: None, trace_stop_flag: None, last_stop_signal: 0,
        }
    }

    pub fn set_syntax(&mut self, syntax: DisasmSyntax) { self.default_syntax = syntax; }
    pub fn syntax(&self) -> DisasmSyntax { self.default_syntax }
    /// Mirror the debug session's target onto this `Accessor`.
    ///
    /// The UI-facing `Accessor` is a *separate* `StdDbg` from the one moved
    /// into the debugger thread, so it never inherits the thread's process
    /// handle.  Every Windows memory op needs a handle, so acquire our own
    /// here (released on detach) — the same per-target-handle model `mm`'s
    /// Windows backend uses.  Linux/macOS resolve reads through `self.pid`
    /// and need no handle.
    pub fn sync_pid(&mut self, pid: Option<i32>) {
        if pid != self.pid {
            if let Some(h) = self.handle.take() { unsafe { CloseHandle(h).ok(); } }
        }
        self.pid = pid;
        if self.handle.is_none() {
            if let Some(p) = pid { self.handle = open_process_full(p).ok(); }
        }
    }
    pub fn sync_endianness(&mut self, endian: common::Endian) { self.endianness = Some(endian); }
    pub fn pid(&self) -> Option<i32> { self.pid }
    pub fn bitness(&self) -> Option<u32> { self.bitness }
    /// A Windows process cannot mix image bitnesses, so the process bitness is
    /// the answer for every address it can decode.
    pub fn resolved_bitness_for(&self, _pid: i32, _address: u64) -> Result<u32, Box<dyn std::error::Error>> { Ok(self.bitness.unwrap_or(64)) }
    pub fn endianness(&self) -> common::Endian { self.endianness.unwrap_or(common::Endian::machine()) }
    pub fn breakpoints(&self) -> &[Breakpoint] { &self.breakpoints }
    pub fn drain_pending_events(&mut self) -> Vec<DebugEvent> { Vec::new() }
    pub fn is_attached(&self) -> bool { self.pid.is_some() }
    pub fn status(&self) -> ProcessStatus { self.status }

    fn h(&self) -> Result<HANDLE, Box<dyn std::error::Error>> {
        self.handle.ok_or("Not attached (no handle)".into())
    }

    fn refresh_threads(&mut self) {
        if let Some(pid) = self.pid {
            self.thread_ids = get_thread_ids(pid);
        }
    }

    /// Build the DR0-DR3 + DR7 image for the current hardware breakpoint set.
    fn dr_image(&self) -> ([u64; 4], u64) {
        let is32 = self.bitness.unwrap_or(64) == 32;
        let mut img = crate::hw_watchpoints::DrImage::new(is32);
        for (slot, bp_id) in self.hw_slots.iter().enumerate() {
            let id = match bp_id { Some(id) => *id, None => continue };
            let bp = match self.breakpoints.iter().find(|b| b.id == id && b.enabled) { Some(bp) => bp, None => continue };
            let cond = match bp.hw_condition { Some(c) => c, None => continue };
            if is_counting_condition(cond) { continue; }
            img.arm(slot, bp.address as u64, bp.size, cond);
        }
        img.finish()
    }

    /// Program the current DR image into one thread.
    fn program_drs(&self, tid: u32) -> Result<(), Box<dyn std::error::Error>> {
        let (dr, dr7) = self.dr_image();
        set_debug_regs(tid, dr[0], dr[1], dr[2], dr[3], dr7)
    }

    /// Signal that the DR image changed; every thread must be reprogrammed.
    fn invalidate_dr_image(&mut self) {
        self.dr_version = self.dr_version.wrapping_add(1);
    }

    /// Program every thread whose recorded DR version is stale.  DR0-DR3/DR7
    /// are per-thread, so a hardware watchpoint must be armed on each thread,
    /// but threads already carrying the current image are skipped -- otherwise
    /// every resume() would storm the target with context round-trips and
    /// stutter it.  New threads have no recorded version and are armed here.
    fn rearm_hw_all(&mut self) {
        let known: std::collections::HashSet<u32> = self.thread_ids.iter().copied().collect();
        self.armed_threads.retain(|tid, _| known.contains(tid));
        if self.h().is_err() { return; }
        // Nothing armed and nothing was ever armed on this target: leave the
        // debug registers alone so a title that uses DRs itself is undisturbed.
        // Once a watchpoint has been installed, an empty image (after the last
        // one is removed/disabled) still has to be written to clear the target.
        if self.hw_slots.iter().all(|s| s.is_none()) && self.armed_threads.is_empty() {
            return;
        }
        let tids = self.thread_ids.clone();
        let ver = self.dr_version;
        for tid in tids {
            if self.armed_threads.get(&tid).copied() == Some(ver) { continue; }
            if let Err(e) = self.program_drs(tid) {
                // A thread may have exited since the snapshot: normal churn.
                eprintln!("[Accessor] rearm tid={tid}: {e} (skipping)");
            } else {
                self.armed_threads.insert(tid, ver);
            }
        }
    }

    /// Force the current DR image (possibly empty) onto every thread, ignoring
    /// the version cache.  Used on detach: leaving DR7 enabled in the target
    /// makes it raise an unhandled #DB on the next watched access and crash.
    fn clear_hw_all(&mut self) {
        if self.h().is_err() { return; }
        let tids = self.thread_ids.clone();
        let (dr, dr7) = self.dr_image();
        for tid in tids {
            let _ = set_debug_regs(tid, dr[0], dr[1], dr[2], dr[3], dr7);
        }
        self.armed_threads.clear();
    }

  /// Live state from the debugger's own stop bookkeeping.  Windows has no
  /// `/proc` to cross-check against, so a dead process is only observable once
  /// the debug event loop reports it; until then `self.status` is the truth.
  pub fn ground_truth(&self) -> crate::GroundTruth {
    match self.pid {
      None => crate::GroundTruth::Unknown,
      Some(_) => match self.status {
        ProcessStatus::Paused => crate::GroundTruth::Paused,
        ProcessStatus::Dead => crate::GroundTruth::Dead,
        _ => crate::GroundTruth::Running,
      },
    }
  }

  /// Launch `path` under the debugger and attach to it.  Mirrors the Linux
  /// backend: the child is created suspended with `DEBUG_PROCESS` so the very
  /// first event is the `CREATE_PROCESS` the event loop needs.
  pub fn run(&mut self, path: &str, args: &[&str]) -> Result<(), Box<dyn std::error::Error>> {
    if self.pid.is_some() {
      return Err("Already attached to a process".into());
    }

    const DEBUG_PROCESS: u32 = 0x00000001;
    const CREATE_NO_WINDOW: u32 = 0x08000000;

    use std::os::windows::process::CommandExt;
    let mut cmd = std::process::Command::new(path);
    cmd.args(args).creation_flags(DEBUG_PROCESS | CREATE_NO_WINDOW);

    let child = cmd.spawn().map_err(|e| format!("spawn({path}) failed: {e}"))?;
    let pid = child.id() as i32;
    // The event loop drives the child from here; drop our handle so it does not
    // linger as a second owner of the process handle.
    drop(child);

    let h = open_process_full(pid)?;
    let ret = unsafe { DebugActiveProcess(pid as u32) };
    if ret.is_err() {
      unsafe { CloseHandle(h).ok(); }
      return Err(format!("DebugActiveProcess({pid}) failed").into());
    }
    // See `attach`: do not take a launched debuggee down when we exit.
    unsafe { DebugSetProcessKillOnExit(false).ok(); }
    self.pid = Some(pid);
    self.handle = Some(h);
    self.status = ProcessStatus::Running;
    Ok(())
  }
    pub fn attach(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
        if self.pid.is_some() { return Err("Already attached to a process".into()); }

        let h = open_process_full(pid)?;
        let ret = unsafe { DebugActiveProcess(pid as u32) };
        if ret.is_err() {
            unsafe { CloseHandle(h).ok(); }
            return Err(format!("DebugActiveProcess({pid}) failed").into());
        }
        // Windows kills every debuggee when the debugger thread that attached
        // terminates, unless this is disabled.  A debugger that is merely
        // closed must leave the target running; `detach()` still performs a clean
        // `DebugActiveProcessStop`, so this is only the safety net.
        unsafe { DebugSetProcessKillOnExit(false).ok(); }

        // Drain initial debug events
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            let mut evt: RawDebugEvent = unsafe { std::mem::zeroed() };
            let r = unsafe { WaitForDebugEvent(&mut evt, 50) };
            if r == 0 {
                if std::time::Instant::now() > deadline { break; }
                continue;
            }
            let code = evt.event_code;
            let tid = evt.thread_id;
            // CREATE_PROCESS / LOAD_DLL own a file handle on the module image;
            // closing it keeps repeated attaches from leaking handles.
            if code == CREATE_PROCESS_DEBUG_EVENT_CODE || code == LOAD_DLL_DEBUG_EVENT_CODE {
                let file = unsafe { evt.u.file };
                if !file.is_null() { unsafe { CloseHandle(HANDLE(file)).ok(); } }
            }
            unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }
            if code == EXCEPTION_DEBUG_EVENT_CODE { break; }
            if std::time::Instant::now() > deadline { break; }
        }

        let threads = get_thread_ids(pid);
        suspend_all(pid, &threads);

        self.pid = Some(pid);
        self.handle = Some(h);
        self.thread_ids = threads;
        self.bitness = process_bitness(&common::Process::Windows(h.0)).ok();
        self.endianness = process_endianness(&common::Process::Windows(h.0)).ok();
        self.status = ProcessStatus::Paused;
        Ok(())
    }

    pub fn detach(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;

        // Freeze every thread so the debug-register / trap-flag writes and the
        // event drain below are stable and cannot race with a fresh #DB.
        self.refresh_threads();
        let tids = self.thread_ids.clone();
        suspend_all(pid, &tids);

        // Restore every patched software-breakpoint byte before continuing, so a
        // thread stopped on an INT3 does not re-execute it during the drain.
        if let Some(h) = self.handle {
            for bp in &self.breakpoints {
                if bp.bp_type == BpType::Software && bp.enabled {
                    if let Ok(word) = read_word_raw(h, bp.address) {
                        let restored = (word & !0xFF) | bp.original_byte as u64;
                        let _ = write_word_raw(h, bp.address, restored);
                    }
                }
            }
        }

        // Wipe DR0-DR3/DR7 and EFLAGS.TF on every thread even when the set is
        // already empty.  A leftover enabled DR7 (or a stale trap flag) makes the
        // target take an unhandled #DB / STATUS_SINGLE_STEP once we are gone and
        // crash.  Context writes still reach suspended, debug-stopped threads.
        self.hw_slots = [None, None, None, None];
        self.clear_hw_all();
        for &tid in &tids {
            clear_trap_flag(tid).ok();
        }

        // Continue every debug event the target already raised.  Detaching with
        // pending events leaves a thread stopped on a breakpoint it can no
        // longer explain, which the kernel turns into an unhandled exception
        // (the crash-after-close report).
        loop {
            let mut evt: RawDebugEvent = unsafe { std::mem::zeroed() };
            let r = unsafe { WaitForDebugEvent(&mut evt, 0) };
            if r == 0 { break; }
            if evt.event_code == EXIT_PROCESS_DEBUG_EVENT_CODE { break; }
            unsafe { ContinueDebugEvent(evt.process_id, evt.thread_id, DBG_CONTINUE); }
        }

        resume_all(pid, &tids);
        unsafe { DebugActiveProcessStop(pid as u32); }
        if let Some(h) = self.handle.take() { unsafe { CloseHandle(h).ok(); } }
        self.pid = None;
        self.thread_ids.clear();
        self.armed_threads.clear();
        self.status = ProcessStatus::Dead;
        self.hw_slots = [None, None, None, None];
        self.last_bp_hit = None;
        self.breakpoints.clear();
        Ok(())
    }

    fn ensure_paused(&mut self) -> Result<bool, Box<dyn std::error::Error>> {
        let was_running = self.status != ProcessStatus::Paused;
        if was_running { self.pause()?; }
        Ok(was_running)
    }

    fn restore_pause(&mut self, was_running: bool) -> Result<(), Box<dyn std::error::Error>> {
        if was_running { self.resume()?; }
        Ok(())
    }

    pub fn place_bp(&mut self, address: usize) -> Result<u64, Box<dyn std::error::Error>> { self.place_sw_bp(address) }

    pub fn place_sw_bp(&mut self, address: usize) -> Result<u64, Box<dyn std::error::Error>> {
        let _ = self.pid.ok_or("Not attached")?;
        let was_running = self.ensure_paused()?;
        let result = self.place_sw_bp_inner(address);
        self.restore_pause(was_running)?;
        result
    }

    fn place_sw_bp_inner(&mut self, address: usize) -> Result<u64, Box<dyn std::error::Error>> {
        let h = self.h()?;
        let original = read_word_raw(h, address)?;
        let original_byte = (original & 0xFF) as u8;
        let modified = (original & !0xFF) | INT3 as u64;
        write_word_raw(h, address, modified)?;

        let id = self.next_id;
        self.next_id += 1;
        self.breakpoints.push(Breakpoint {
            id, address, bp_type: BpType::Software, size: 1, condition: None,
            enabled: true, hit_count: 0, hit_tallies: std::collections::HashMap::new(), hw_condition: None, original_byte,
            perf_fd: None, watchpoint: false, orphan: false, hits: Vec::new(),
        });
        Ok(id)
    }

    pub fn place_hw_bp(&mut self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
        let _ = self.pid.ok_or("Not attached")?;
        let was_running = self.ensure_paused()?;
        let result = self.place_hw_bp_inner(address, size, condition);
        self.restore_pause(was_running)?;
        result
    }

    pub fn place_hw_wp(&mut self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
        let _ = self.pid.ok_or("Not attached")?;
        let was_running = self.ensure_paused()?;
        let id = self.place_hw_bp_inner(address, size, condition)?;
        if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == id) { bp.watchpoint = true; }
        self.restore_pause(was_running)?;
        Ok(id)
    }

    fn place_hw_bp_inner(&mut self, address: usize, size: u8, condition: HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
        let slot = self.hw_slots.iter().position(|s| s.is_none()).ok_or("No free hardware breakpoint slots (max 4)")?;
        if is_counting_condition(condition) { return Err("Use place_hw_pb for counting breakpoints".into()); }
        let valid_sizes = [1, 2, 4, 8];
        if !valid_sizes.contains(&size) { return Err(format!("Invalid HW breakpoint size {size}").into()); }
        if condition == HwCondition::Execute && size != 1 { return Err(format!("Execution breakpoints require size=1").into()); }

        let id = self.next_id;
        self.next_id += 1;
        self.hw_slots[slot] = Some(id);
        self.breakpoints.push(Breakpoint {
            id, address, bp_type: BpType::Hardware, size, condition: None,
            enabled: true, hit_count: 0, hit_tallies: std::collections::HashMap::new(), hw_condition: Some(condition),
            original_byte: 0, perf_fd: None, watchpoint: false, orphan: false, hits: Vec::new(),
        });
        // Data breakpoints (DR0-DR3/DR7) are per-thread: program the full image
        // on every thread, not just the first, or stores on any other thread
        // never trap.
        self.invalidate_dr_image();
        self.rearm_hw_all();
        Ok(id)
    }

    pub fn place_hw_pb(&mut self, _address: usize, _condition: HwCondition, _count: u64) -> Result<u64, Box<dyn std::error::Error>> {
        Err("Hardware performance breakpoints not supported on Windows".into())
    }

    pub fn get_hw_pb_count(&self, _bp_id: u64) -> Result<u64, Box<dyn std::error::Error>> {
        Err("Hardware performance breakpoints not supported on Windows".into())
    }

    pub fn place_conditional_bp(&mut self, address: usize, condition: &str) -> Result<u64, Box<dyn std::error::Error>> {
        let id = self.place_sw_bp_inner(address)?;
        if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == id) { bp.condition = Some(condition.to_string()); }
        Ok(id)
    }

    pub fn remove_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
        let idx = self.breakpoints.iter().position(|b| b.id == id).ok_or("Breakpoint not found")?;
        let needs_action = self.breakpoints[idx].enabled;
        let was_running = if needs_action { self.ensure_paused()? } else { false };
        let bp = &self.breakpoints[idx];

        match bp.bp_type {
            BpType::Software => {
                if bp.enabled {
                    let h = self.h()?;
                    let word = read_word_raw(h, bp.address)?;
                    let restored = (word & !0xFF) | bp.original_byte as u64;
                    write_word_raw(h, bp.address, restored)?;
                }
            }
            BpType::Hardware => {
                if bp.enabled && !is_counting_condition(bp.hw_condition.unwrap_or(HwCondition::Execute)) {
                    let slot = self.hw_slots.iter().position(|s| *s == Some(id)).ok_or("Hardware breakpoint slot not found")?;
                    self.hw_slots[slot] = None;
                }
            }
        }
        self.breakpoints.remove(idx);
        // Rewrite the DR image on every thread so the cleared slot takes effect
        // everywhere (the bp is already out of `hw_slots`).  This must run even
        // when the set is now empty: dropping the last watchpoint has to write
        // DR7=0, or the target keeps trapping on a debugger-less #DB and dies.
        self.invalidate_dr_image();
        self.rearm_hw_all();
        if needs_action { self.restore_pause(was_running)?; }
        Ok(())
    }

    pub fn bp_list(&self) -> &[Breakpoint] { &self.breakpoints }

    pub fn registers(&self) -> Result<Registers, Box<dyn std::error::Error>> {
        let h = self.h()?;
        let tid = self.thread_ids.first().copied().ok_or("No threads")?;
        let ctx = get_context_full(h, tid)?;
        Ok(ctx_to_regs(&ctx))
    }

    pub fn read_memory(&self, address: usize, length: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let h = self.h()?;
        read_process_mem(h, address, length)
    }

    pub fn disassemble(&self, address: u64, count: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
        self.disassemble_with_syntax(address, count, self.default_syntax)
    }

    pub fn disassemble_with_syntax(&self, address: u64, count: usize, syntax: DisasmSyntax) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
        let h = self.h()?;
        let bitness = self.bitness.unwrap_or(64);
        let read_len = count.saturating_mul(15);
        let bytes = read_process_mem(h, address as usize, read_len)?;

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
            if !decoder.can_decode() { break; }
            let instr = decoder.decode();
            let start = instr.ip();
            let offset = (start - address) as usize;
            let len = instr.len() as usize;
            if offset + len > bytes.len() { break; }
            let instr_bytes = bytes[offset..offset + len].to_vec();
            let mut token_out = TokenOutput(Vec::new());
            formatter.format(&instr, &mut token_out);
            let tokens = token_out.0;

            let op_count = instr.op_count();
            let mut op_kinds = Vec::with_capacity(op_count as usize);
            let mut op_registers = Vec::with_capacity(op_count as usize);
            for i in 0..op_count { op_kinds.push(instr.op_kind(i)); op_registers.push(instr.op_register(i)); }
            let is_ip_rel = instr.is_ip_rel_memory_operand();

            result.push(DisassembledInstr {
                address: start, bytes: instr_bytes, tokens,
                code: instr.code(), flow_control: instr.flow_control(),
                condition_code: instr.condition_code(), op_count, op_kinds, op_registers,
                immediate: if op_count > 0 && matches!(instr.op_kind(0), OpKind::Immediate8 | OpKind::Immediate16 | OpKind::Immediate32 | OpKind::Immediate64 | OpKind::Immediate8to16 | OpKind::Immediate8to32 | OpKind::Immediate8to64 | OpKind::Immediate32to64) { Some(instr.immediate(0)) } else { None },
                near_branch_target: match instr.flow_control() { FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call => Some(instr.near_branch_target()), _ => None },
                stack_pointer_increment: instr.stack_pointer_increment(),
                is_privileged: instr.is_privileged(), is_stack_instruction: instr.is_stack_instruction(),
                has_rep_prefix: instr.has_rep_prefix(), has_repne_prefix: instr.has_repne_prefix(),
                has_lock_prefix: instr.has_lock_prefix(), encoding: instr.encoding(),
                rflags_read: instr.rflags_read(), rflags_written: instr.rflags_written(),
                memory_segment: instr.memory_segment(), memory_size: instr.memory_size(),
                is_ip_relative: is_ip_rel,
                ip_rel_address: if is_ip_rel { Some(instr.ip_rel_memory_address()) } else { None },
            });
        }
        Ok(result)
    }

    pub fn disassemble_around(&self, address: u64, instr_before: usize, instr_after: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
        self.disassemble_around_with_syntax(address, instr_before, instr_after, self.default_syntax)
    }

    fn decode_into(&self, bytes: &[u8], start_addr: u64, bitness: u32, syntax: DisasmSyntax) -> Vec<DisassembledInstr> {
        let mut result = Vec::new();
        let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
        decoder.set_ip(start_addr);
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
        while decoder.can_decode() {
            let instr = decoder.decode();
            let start = instr.ip();
            let offset = (start - start_addr) as usize;
            let len = instr.len() as usize;
            if offset + len > bytes.len() { break; }
            let instr_bytes = bytes[offset..offset + len].to_vec();
            let mut token_out = TokenOutput(Vec::new());
            formatter.format(&instr, &mut token_out);
            let tokens = token_out.0;
            let op_count = instr.op_count();
            let mut op_kinds = Vec::with_capacity(op_count as usize);
            let mut op_registers = Vec::with_capacity(op_count as usize);
            for i in 0..op_count { op_kinds.push(instr.op_kind(i)); op_registers.push(instr.op_register(i)); }
            let is_ip_rel = instr.is_ip_rel_memory_operand();
            result.push(DisassembledInstr {
                address: start, bytes: instr_bytes, tokens,
                code: instr.code(), flow_control: instr.flow_control(),
                condition_code: instr.condition_code(), op_count, op_kinds, op_registers,
                immediate: if op_count > 0 && matches!(instr.op_kind(0), OpKind::Immediate8 | OpKind::Immediate16 | OpKind::Immediate32 | OpKind::Immediate64 | OpKind::Immediate8to16 | OpKind::Immediate8to32 | OpKind::Immediate8to64 | OpKind::Immediate32to64) { Some(instr.immediate(0)) } else { None },
                near_branch_target: match instr.flow_control() { FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call => Some(instr.near_branch_target()), _ => None },
                stack_pointer_increment: instr.stack_pointer_increment(),
                is_privileged: instr.is_privileged(), is_stack_instruction: instr.is_stack_instruction(),
                has_rep_prefix: instr.has_rep_prefix(), has_repne_prefix: instr.has_repne_prefix(),
                has_lock_prefix: instr.has_lock_prefix(), encoding: instr.encoding(),
                rflags_read: instr.rflags_read(), rflags_written: instr.rflags_written(),
                memory_segment: instr.memory_segment(), memory_size: instr.memory_size(),
                is_ip_relative: is_ip_rel,
                ip_rel_address: if is_ip_rel { Some(instr.ip_rel_memory_address()) } else { None },
            });
        }
        result
    }

    pub fn disassemble_around_with_syntax(&self, address: u64, instr_before: usize, instr_after: usize, syntax: DisasmSyntax) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
        let bitness = self.bitness.unwrap_or(64);
        let max_instr_len: u64 = 15;
        let read_start = (address as usize).saturating_sub((instr_before + 1) as usize * max_instr_len as usize);
        let read_end = address as usize + (instr_after + 1) as usize * max_instr_len as usize;
        let read_len = read_end - read_start;
        let buf = self.read_memory(read_start, read_len)?;
        let mut best = Vec::new();
        let mut best_idx = 0usize;
        if buf.is_empty() { return Ok(best); }
        for backtrack in 0..=max_instr_len {
            let start_ip = address.saturating_sub(backtrack);
            let buf_off = (start_ip - read_start as u64) as usize;
            if buf_off >= buf.len() { continue; }
            let slice = &buf[buf_off..];
            let decoded = self.decode_into(slice, start_ip, bitness, syntax);
            if let Some(idx) = decoded.iter().position(|d| d.address == address) {
                if best.is_empty() || idx > best_idx { best = decoded; best_idx = idx; }
            }
        }
        if best.is_empty() {
            let slice = &buf[(address - read_start as u64) as usize..];
            best = self.decode_into(slice, address, bitness, syntax);
        }
        let idx = best.iter().position(|d| d.address == address).unwrap_or(0);
        let lo = idx.saturating_sub(instr_before);
        let hi = (idx + 1 + instr_after).min(best.len());
        Ok(best[lo..hi].to_vec())
    }

    pub fn hex_dump(&self, address: u64, length: usize, format: HexFormat, view: HexViewType) -> Result<Vec<HexLine>, Box<dyn std::error::Error>> {
        let bytes = self.read_memory(address as usize, length)?;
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
        let bytes = parse_value_as_bytes_e(value, view, self.endianness())?;
        let addr = address as usize;
        let original = self.read_memory(addr, bytes.len())?;
        let h = self.h()?;
        write_mem_raw(h, addr, &bytes)?;
        self.memory_edits.push(MemoryEdit { address: addr, original_bytes: original, new_bytes: bytes });
        Ok(())
    }

    pub fn memory_edits(&self) -> &[MemoryEdit] { &self.memory_edits }
    pub fn pop_memory_edit(&mut self) -> Option<MemoryEdit> { self.memory_edits.pop() }
    pub fn add_memory_edit(&mut self, edit: MemoryEdit) { self.memory_edits.push(edit); }
    pub fn remove_memory_edit(&mut self, index: usize) -> Option<MemoryEdit> {
        if index < self.memory_edits.len() { Some(self.memory_edits.remove(index)) } else { None }
    }
    pub fn set_breakpoints(&mut self, bps: Vec<Breakpoint>) { self.breakpoints = bps; }

    pub fn read_mem(&self, address: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let h = self.h()?;
        mm::read(&proc_handle(h), address, len)
    }

    pub fn write_bytes(&mut self, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
        let h = self.h()?;
        let original = read_process_mem(h, address, bytes.len())?;
        // Deliberately no ensure_paused() here.  Stopping the target around a
        // write is a ptrace requirement: on Linux a write only lands on a
        // stopped tracee.  Windows has no such rule -- VirtualProtectEx and
        // ZwWriteVirtualMemory both operate on a live process -- so pausing was
        // pure cost, and a costly one, because it ran once per write.  Enabling
        // a script wrote the cave, the jump and the nops one at a time, and the
        // target visibly hitched on every single one.  The target now stays
        // running across the whole injection.
        let r = mm::write(&proc_handle(h), address, bytes);
        r?;
        self.memory_edits.push(MemoryEdit { address, original_bytes: original, new_bytes: bytes.to_vec() });
        Ok(())
    }

    pub fn undo_last_write(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let edit = self.memory_edits.pop().ok_or("No edits to undo")?;
        let h = self.h()?;
        mm::write(&proc_handle(h), edit.address, &edit.original_bytes)?;
        Ok(())
    }

    pub fn undo_write(&mut self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
        let edit = self.memory_edits.get(index).ok_or("Invalid edit index")?;
        let h = self.h()?;
        mm::write(&proc_handle(h), edit.address, &edit.original_bytes)?;
        if index + 1 == self.memory_edits.len() { self.memory_edits.pop(); } else { self.memory_edits.remove(index); }
        Ok(())
    }

    pub fn assemble(&self, code: &str, address: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let bitness = self.bitness.unwrap_or(64);
        let mut a = CodeAssembler::new(bitness)?;
        for line in code.split(';').map(|s| s.trim()).filter(|s| !s.is_empty()) {
            assemble_line(&mut a, line)?;
        }
        if bitness == 64 {
            if let Some(res) = crate::rip_fix_absolute_memory(&a, address) { return res; }
        }
        Ok(a.assemble(address)?)
    }

    pub fn read_stack(&self, count: usize) -> Result<Vec<(u64, u64)>, Box<dyn std::error::Error>> {
        let regs = self.registers()?;
        let rsp = regs.rsp;
        let bytes = self.read_memory(rsp as usize, count * 8)?;
        let mut result = Vec::with_capacity(count);
        for i in 0..count {
            let addr = rsp + (i as u64 * 8);
            let mut arr = [0u8; 8];
            arr.copy_from_slice(&bytes[i * 8..(i + 1) * 8]);
            result.push((addr, u64::from_ne_bytes(arr)));
        }
        Ok(result)
    }

    pub fn current_address(&self) -> u64 { self.current_address }
    pub fn go_to_address(&mut self, address: u64) { self.current_address = address; }

    pub fn write_u8(&mut self, address: usize, value: u8) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
    pub fn write_u16(&mut self, address: usize, value: u16) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
    pub fn write_u32(&mut self, address: usize, value: u32) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
    pub fn write_u64(&mut self, address: usize, value: u64) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
    pub fn write_f32(&mut self, address: usize, value: f32) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
    pub fn write_f64(&mut self, address: usize, value: f64) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }
    pub fn write_ptr(&mut self, address: usize, value: usize) -> Result<(), Box<dyn std::error::Error>> { self.write_bytes(address, &value.to_ne_bytes()) }

    pub fn push_nav(&mut self, pane: NavPane, addr: u64, label: String) { self.nav.get_mut(pane).push(addr, label); }
    pub fn nav_back(&mut self, pane: NavPane) -> Option<u64> { self.nav.get_mut(pane).back() }
    pub fn nav_forward(&mut self, pane: NavPane) -> Option<u64> { self.nav.get_mut(pane).forward() }
    pub fn nav_history(&self, pane: NavPane) -> &[(u64, String)] { self.nav.get(pane).entries() }
    pub fn nav_index(&self, pane: NavPane) -> usize { self.nav.get(pane).index() }
    pub fn nav_can_back(&self, pane: NavPane) -> bool { self.nav.get(pane).can_back() }
    pub fn nav_can_forward(&self, pane: NavPane) -> bool { self.nav.get(pane).can_forward() }

    pub fn set_rip(&mut self, address: u64) -> Result<u64, Box<dyn std::error::Error>> {
        let h = self.h()?;
        let tid = self.thread_ids.first().copied().ok_or("No threads")?;
        let mut ctx = get_context_full(h, tid)?;
        let old = ctx.Rip;
        ctx.Rip = address;
        set_context_full(h, tid, &ctx)?;
        Ok(old)
    }

    pub fn set_registers(&mut self, regs: &Registers) -> Result<(), Box<dyn std::error::Error>> {
        let h = self.h()?;
        let tid = self.thread_ids.first().copied().ok_or("No threads")?;
        let mut ctx = get_context_full(h, tid)?;
        regs_to_ctx(&mut ctx, regs);
        set_context_full(h, tid, &ctx)
    }

    pub fn fpu_state(&self) -> Result<FpuState, Box<dyn std::error::Error>> {
        let h = self.h()?;
        let tid = self.thread_ids.first().copied().ok_or("No threads")?;
        let ctx = get_context_full(h, tid)?;
        // Read XMM registers from FltSave area
        // FltSave starts at offset 0x100 in CONTEXT
        // XMM registers are at FltSave + 0xA0 (bytes 160-415 from CONTEXT start)
        let ctx_bytes: &[u8] = unsafe { std::slice::from_raw_parts(&ctx as *const CONTEXT as *const u8, std::mem::size_of::<CONTEXT>()) };
        let flt_base = 0x100usize; // offset of FltSave in CONTEXT
        let xmm_base = flt_base + 0xA0; // offset of XMM registers within FltSave
        let mut xmm = [[0u8; 16]; 16];
        for i in 0..16 {
            let off = xmm_base + i * 16;
            if off + 16 <= ctx_bytes.len() {
                xmm[i].copy_from_slice(&ctx_bytes[off..off + 16]);
            }
        }
        let mxcsr_offset = flt_base + 0x18; // MxCsr in XMM_SAVE_AREA36
        let mxcsr = if mxcsr_offset + 4 <= ctx_bytes.len() {
            u32::from_ne_bytes(ctx_bytes[mxcsr_offset..mxcsr_offset + 4].try_into().unwrap())
        } else { 0 };

        // ST(0)-ST(7) are at FltSave + 0x20 (FloatRegisters area)
        let st_base = flt_base + 0x20;
        let mut st = [[0u8; 10]; 8];
        for i in 0..8 {
            let off = st_base + i * 16;
            if off + 10 <= ctx_bytes.len() { st[i].copy_from_slice(&ctx_bytes[off..off + 10]); }
        }

        Ok(FpuState { mxcsr, st, xmm, ymm: [[0u8; 32]; 16], zmm: [[0u8; 64]; 32], opmask: [0u64; 8] })
    }

    pub fn set_fpu_state(&mut self, _state: &FpuState) -> Result<(), Box<dyn std::error::Error>> {
        // Full XSAVE write is complex on Windows; basic implementation
        Ok(())
    }

    pub fn enable_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
        let idx = self.breakpoints.iter().position(|b| b.id == id).ok_or("Breakpoint not found")?;
        if self.breakpoints[idx].enabled { return Ok(()); }
        let bp_type = self.breakpoints[idx].bp_type;
        let address = self.breakpoints[idx].address;
        let hw_condition = self.breakpoints[idx].hw_condition;
        let was_running = self.ensure_paused()?;
        let h = self.h()?;

        match bp_type {
            BpType::Software => {
                let word = read_word_raw(h, address)?;
                let modified = (word & !0xFF) | INT3 as u64;
                write_word_raw(h, address, modified)?;
                self.breakpoints[idx].enabled = true;
            }
            BpType::Hardware => {
                let cond = hw_condition.unwrap_or(HwCondition::Execute);
                if !is_counting_condition(cond) {
                    let slot = self.hw_slots.iter().position(|s| s.is_none()).ok_or("No free HW BP slots")?;
                    self.hw_slots[slot] = Some(id);
                    self.breakpoints[idx].enabled = true;
                }
            }
        }
        // Put the re-enabled slot back into the image on every thread.
        self.invalidate_dr_image();
        self.rearm_hw_all();
        self.restore_pause(was_running)?;
        Ok(())
    }

    pub fn disable_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
        let idx = self.breakpoints.iter().position(|b| b.id == id).ok_or("Breakpoint not found")?;
        if !self.breakpoints[idx].enabled { return Ok(()); }
        let bp_type = self.breakpoints[idx].bp_type;
        let address = self.breakpoints[idx].address;
        let original_byte = self.breakpoints[idx].original_byte;
        let hw_condition = self.breakpoints[idx].hw_condition;
        let was_running = self.ensure_paused()?;
        let h = self.h()?;

        match bp_type {
            BpType::Software => {
                let word = read_word_raw(h, address)?;
                let restored = (word & !0xFF) | original_byte as u64;
                write_word_raw(h, address, restored)?;
                self.breakpoints[idx].enabled = false;
            }
            BpType::Hardware => {
                let cond = hw_condition.unwrap_or(HwCondition::Execute);
                if !is_counting_condition(cond) {
                    if let Some(slot) = self.hw_slots.iter().position(|s| *s == Some(id)) {
                        self.hw_slots[slot] = None;
                    }
                    self.breakpoints[idx].enabled = false;
                }
            }
        }
        // Rewrite the image so the disabled slot is cleared on every thread.
        self.invalidate_dr_image();
        self.rearm_hw_all();
        self.restore_pause(was_running)?;
        Ok(())
    }

    pub fn resume(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        self.step_over_bp_if_needed()?;
        self.refresh_threads();
        // Threads created while paused have not been armed yet.
        self.rearm_hw_all();
        resume_all(pid, &self.thread_ids);
        self.status = ProcessStatus::Running;
        Ok(())
    }

    /// End the debugee with `TerminateProcess`.
    ///
    /// Windows offers one mechanism that reaches every thread at once, so
    /// unlike Linux there is no per-mode branch here: the same call ends a
    /// debuggee whether it was attached to or started under the debugger.
    pub fn terminate(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        if let Some(h) = self.handle {
            unsafe {
                let _ = TerminateProcess(h, 1);
            }
        }
        self.status = ProcessStatus::Dead;
        Ok(())
    }

    pub fn pause(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        if self.status == ProcessStatus::Paused { return Ok(()); }

        // Try DebugBreakProcess to force a break
        if let Some(h) = self.handle {
            let _ = unsafe { DebugBreakProcess(h) };
        }

        // Wait for the break we just asked for.  This used to be a flat 50ms
        // sleep, which froze the whole target for a fixed 50ms on every call
        // even though the exception normally lands in well under a millisecond.
        // It is not a rare path either: every memory write during a script
        // activation runs ensure_paused(), so an ENABLE section cost a visible
        // freeze per write.  Drain until our breakpoint actually arrives, with
        // a deadline so a swallowed break cannot wedge the call.
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(250);
        let mut saw_break = false;
        loop {
            let mut evt: RawDebugEvent = unsafe { std::mem::zeroed() };
            let r = unsafe { WaitForDebugEvent(&mut evt, 10) };
            if r == 0 {
                if saw_break || std::time::Instant::now() > deadline { break; }
                continue;
            }
            let code = evt.event_code;
            let tid = evt.thread_id;
            match code {
                EXCEPTION_DEBUG_EVENT_CODE => {
                    let exc_code = unsafe { evt.u.exception.exception_record.code };
                    if exc_code == EXCEPTION_BREAKPOINT_CODE || exc_code == EXCEPTION_SINGLE_STEP_CODE {
                        unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }
                        saw_break = true;
                    } else {
                        unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_EXCEPTION_NOT_HANDLED); }
                    }
                }
                EXIT_PROCESS_DEBUG_EVENT_CODE => {
                    self.pid = None;
                    if let Some(h) = self.handle.take() { unsafe { CloseHandle(h).ok(); } }
                    self.status = ProcessStatus::Dead;
                    return Err("process exited during pause".into());
                }
                _ => {
                    unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }
                }
            }
            if saw_break { break; }
        }

        // Suspend all threads
        self.refresh_threads();
        suspend_all(pid, &self.thread_ids);
        self.status = ProcessStatus::Paused;
        Ok(())
    }

    pub fn allocate(&mut self, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        if self.status != ProcessStatus::Paused { self.pause()?; }
        self.pool.allocate(pid, size)
    }

    pub fn allocate_near(&mut self, size: usize, target_addr: u64) -> Result<u64, Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        if self.status != ProcessStatus::Paused { self.pause()?; }
        self.pool.allocate_near(pid, size, target_addr)
    }

    fn find_vma_size(_pid: i32, address: usize) -> Result<usize, Box<dyn std::error::Error>> {
        // Use VirtualQueryEx via mm::maps
        Err(format!("find_vma_size not fully implemented for Windows (address=0x{address:x})").into())
    }

    pub fn deallocate(&mut self, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        if self.status != ProcessStatus::Paused { self.pause()?; }
        if self.pool.deallocate(pid, address).is_ok() { return Ok(()); }
        let actual_size = if size > 0 { size } else { Self::find_vma_size(pid, address as usize)? };
        let proc = common::Process::Windows(self.handle.ok_or("Not attached")?.0);
        mm::deallocate_paused(&proc, address, actual_size)
    }

    pub fn allocations(&self) -> &[(u64, usize)] { self.pool.allocations() }

    pub fn free_allocation(&mut self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
        let (addr, _) = self.pool.allocations().get(index).copied().ok_or("Allocation index out of range")?;
        let pid = self.pid.ok_or("Not attached")?;
        self.pool.deallocate(pid, addr)
    }

    pub fn free_allocations(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let pid = match self.pid { Some(p) => p, None => return Ok(()) };
        self.pool.free_all(pid);
        Ok(())
    }

    pub fn merge_pool(&mut self, other: &mut Self) { self.pool.merge(&mut other.pool); }

    fn encode_near_jmp(from: u64, to: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let rel = (to as i64).wrapping_sub(from as i64).wrapping_sub(5);
        if rel > i32::MAX as i64 || rel < i32::MIN as i64 { return Err(format!("Near jmp out of range").into()); }
        let mut code = vec![0xE9];
        code.extend_from_slice(&(rel as i32).to_le_bytes());
        Ok(code)
    }

    fn encode_far_jmp(to: u64) -> Vec<u8> {
        let mut code = vec![0x48, 0xB8];
        code.extend_from_slice(&to.to_le_bytes());
        code.extend_from_slice(&[0xFF, 0xE0]);
        code
    }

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
            HookLookup::Index(idx) => { if *idx >= self.hooks.len() { return Err(format!("Hook index {idx} out of range").into()); } Ok(*idx) }
        }
    }

    pub fn place_hook(&mut self, mut info: HookInfo) -> Result<(), Box<dyn std::error::Error>> {
        if self.hooks.iter().any(|h| h.address == info.address) { return Err(format!("Hook already exists at 0x{:x}", info.address).into()); }
        if info.typ == HookType::Detour && self.hooks.iter().any(|h| h.name == info.name) { return Err(format!("Hook with name '{}' already exists", info.name).into()); }
        let pid = self.pid.ok_or("Not attached")?;
        if self.status != ProcessStatus::Paused { self.pause()?; }
        let p = common::Process::Windows(self.handle.ok_or("Not attached")?.0);
        let code_bytes = self.assemble(&info.assembly, info.address as u64)?;

        match info.typ {
            HookType::Patch => {
                let org = mm::read(&p, info.address, code_bytes.len())?;
                info.org_bytes = org;
                mm::write(&p, info.address, &code_bytes)?;
                info.jmp_size = 0;
                info.jumping_address = info.address;
                info.trampoline_size = 0;
            }
            HookType::Detour | HookType::DetourNoOrg => {
                let jmp_size: usize = 5;
                let org = mm::read(&p, info.address, jmp_size)?;
                info.org_bytes = org.clone();
                let mut trampoline = code_bytes.clone();
                if info.typ == HookType::Detour { trampoline.extend_from_slice(&org); }
                let ret_addr = (info.address + jmp_size) as u64;
                let trampoline_size = trampoline.len() + 12;
                let trampoline_addr = mm::allocate_near(&p, info.address as u64, trampoline_size)?;
                let rel = (trampoline_addr as i64).wrapping_sub(info.address as i64).wrapping_sub(5);
                if rel > i32::MAX as i64 || rel < i32::MIN as i64 {
                    let jmp_to_trampoline = Self::encode_far_jmp(trampoline_addr);
                    let trampoline_jmp_back = Self::encode_far_jmp(ret_addr);
                    trampoline.extend_from_slice(&trampoline_jmp_back);
                    mm::write(&p, trampoline_addr as usize, &trampoline)?;
                    mm::write(&p, info.address, &jmp_to_trampoline)?;
                    info.jmp_size = jmp_to_trampoline.len();
                } else {
                    let jmp_to_trampoline = Self::encode_near_jmp(info.address as u64, trampoline_addr)?;
                    let trampoline_jmp_back = Self::encode_near_jmp(trampoline_addr + trampoline.len() as u64, ret_addr)?;
                    trampoline.extend_from_slice(&trampoline_jmp_back);
                    mm::write(&p, trampoline_addr as usize, &trampoline)?;
                    mm::write(&p, info.address, &jmp_to_trampoline)?;
                    info.jmp_size = jmp_size;
                }
                info.jumping_address = trampoline_addr as usize;
                info.trampoline_size = trampoline_size;
            }
        }
        info.enabled = true;
        self.hooks.push(info);
        Ok(())
    }

    pub fn remove_hook(&mut self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
        let idx = self.find_hook_index(&lookup)?;
        let info = self.hooks[idx].clone();
        if info.enabled { self.disable_hook_inner(&info)?; }
        if info.trampoline_size > 0 {
            let p = common::Process::Windows(self.handle.ok_or("Not attached")?.0);
            let _ = mm::deallocate_paused(&p, info.jumping_address as u64, info.trampoline_size);
        }
        self.hooks.remove(idx);
        Ok(())
    }

    fn enable_hook_inner(&self, info: &HookInfo) -> Result<(), Box<dyn std::error::Error>> {
        let p = common::Process::Windows(self.handle.ok_or("Not attached")?.0);
        match info.typ {
            HookType::Patch => {
                let code_bytes = self.assemble(&info.assembly, info.address as u64)?;
                mm::write(&p, info.address, &code_bytes)?;
            }
            HookType::Detour | HookType::DetourNoOrg => {
                let jmp_addr = info.jumping_address as u64;
                if info.jmp_size <= 5 {
                    let jmp = Self::encode_near_jmp(info.address as u64, jmp_addr)?;
                    mm::write(&p, info.address, &jmp)?;
                } else {
                    let jmp = Self::encode_far_jmp(jmp_addr);
                    mm::write(&p, info.address, &jmp)?;
                }
            }
        }
        Ok(())
    }

    fn disable_hook_inner(&self, info: &HookInfo) -> Result<(), Box<dyn std::error::Error>> {
        let p = common::Process::Windows(self.handle.ok_or("Not attached")?.0);
        mm::write(&p, info.address, &info.org_bytes)?;
        Ok(())
    }

    pub fn enable_hook(&mut self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
        let idx = self.find_hook_index(&lookup)?;
        if self.hooks[idx].enabled { return Ok(()); }
        let info = self.hooks[idx].clone();
        self.enable_hook_inner(&info)?;
        self.hooks[idx].enabled = true;
        Ok(())
    }

    pub fn disable_hook(&mut self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
        let idx = self.find_hook_index(&lookup)?;
        if !self.hooks[idx].enabled { return Ok(()); }
        let info = self.hooks[idx].clone();
        self.disable_hook_inner(&info)?;
        self.hooks[idx].enabled = false;
        Ok(())
    }

    pub fn get_hook(&self, lookup: &HookLookup) -> Option<HookInfo> { self.find_hook(lookup).ok().map(|(_, h)| h.clone()) }
    pub fn hooks(&self) -> &[HookInfo] { &self.hooks }

    pub fn step_in(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
        let h = self.h()?;
        self.step_over_bp_if_needed()?;
        // Set TF on all threads
        for &tid in &self.thread_ids {
            let mut ctx = get_context_full(h, tid)?;
            ctx.EFlags |= 0x100;
            set_context_full(h, tid, &ctx)?;
        }
        self.refresh_threads();
        resume_all(self.pid.unwrap_or(0), &self.thread_ids);
        self.status = ProcessStatus::Running;
        let event = self.wait_for_event()?;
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

    fn wait_for_step_over_event(&mut self, timeout_ms: u64, call_address: u64, return_address: u64) -> Result<DebugEvent, Box<dyn std::error::Error>> {
        if timeout_ms == 0 {
            loop {
                if let Some(event) = self.try_wait_for_event()? {
                    return Ok(event);
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
        match self.wait_for_event_timeout(std::time::Duration::from_millis(timeout_ms)) {
            Ok(event) => Ok(event),
            Err(e) if e.to_string() == "wait_for_event timed out" => Err(trace_step_over_timeout_error(call_address, return_address, timeout_ms).into()),
            Err(e) => Err(e),
        }
    }

    pub fn step_over_with_mode_timeout(&mut self, mode: TraceBreakpointMode, timeout_ms: u64) -> Result<DebugEvent, Box<dyn std::error::Error>> {
        let h = self.h()?;
        self.step_over_bp_if_needed()?;
        let regs = self.registers()?;
        let rip = regs.rip;
        let bytes = self.read_memory(rip as usize, 15)?;
        let bitness = self.resolved_bitness_for(self.pid.unwrap_or(0), rip)?;
        let (instr_len, is_call) = decode_instruction(&bytes, rip, bitness);

        if is_call {
            let next_addr = (rip + instr_len as u64) as usize;
            match mode {
                TraceBreakpointMode::Software => {
                    let temp_id = self.place_sw_bp_inner(next_addr)?;
                    for &tid in &self.thread_ids {
                        let mut ctx = get_context_full(h, tid)?;
                        ctx.EFlags |= 0x100;
                        set_context_full(h, tid, &ctx)?;
                    }
                    resume_all(self.pid.unwrap_or(0), &self.thread_ids);
                    self.status = ProcessStatus::Running;
                    let wait_result = self.wait_for_step_over_event(timeout_ms, rip, next_addr as u64);
                    if let Ok(ref event) = wait_result {
                        if !matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
                            self.status = ProcessStatus::Paused;
                        }
                    }
                    let cleanup = (|| -> Result<(), Box<dyn std::error::Error>> {
                        let remove_idx = self.breakpoints.iter().position(|b| b.id == temp_id);
                        if let Some(idx) = remove_idx {
                            let bp = &self.breakpoints[idx];
                            let word = read_word_raw(h, bp.address)?;
                            let restored = (word & !0xFF) | bp.original_byte as u64;
                            write_word_raw(h, bp.address, restored)?;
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
                    let temp_id = self.place_hw_bp(next_addr, 1, HwCondition::Execute)?;
                    resume_all(self.pid.unwrap_or(0), &self.thread_ids);
                    self.status = ProcessStatus::Running;
                    let wait_result = self.wait_for_step_over_event(timeout_ms, rip, next_addr as u64);
                    if let Ok(ref event) = wait_result {
                        if !matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
                            self.status = ProcessStatus::Paused;
                        }
                    }
                    self.remove_bp(temp_id).ok();
                    wait_result
                }
            }
        } else {
            for &tid in &self.thread_ids {
                let mut ctx = get_context_full(h, tid)?;
                ctx.EFlags |= 0x100;
                set_context_full(h, tid, &ctx)?;
            }
            resume_all(self.pid.unwrap_or(0), &self.thread_ids);
            self.status = ProcessStatus::Running;
            let event = self.wait_for_event()?;
            if !matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
                self.status = ProcessStatus::Paused;
            }
            Ok(event)
        }
    }

    pub fn step_over_bp_if_needed(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let bp_id = match self.last_bp_hit.take() { Some(id) => id, None => return Ok(()) };
        let (address, original_byte) = {
            let bp = self.breakpoints.iter().find(|b| b.id == bp_id);
            match bp {
                Some(b) if b.bp_type == BpType::Software && b.enabled => (b.address, b.original_byte),
                _ => return Ok(()),
            }
        };
        let regs = self.registers().map_err(|_| "step_over_bp_if_needed: no regs".to_string())?;
        if regs.rip.saturating_sub(1) != address as u64 { return Ok(()); }
        self.step_over_bp(address, original_byte)
    }

    fn step_over_bp(&mut self, address: usize, original_byte: u8) -> Result<(), Box<dyn std::error::Error>> {
        let h = self.h()?;
        let word = read_word_raw(h, address)?;
        let restored = (word & !0xFF) | original_byte as u64;
        write_word_raw(h, address, restored)?;

        // Set RIP back by 1 to re-execute the real instruction
        self.set_rip((address as u64).wrapping_sub(1))?;

        // Single step
        for &tid in &self.thread_ids {
            let mut ctx = get_context_full(h, tid)?;
            ctx.EFlags |= 0x100;
            set_context_full(h, tid, &ctx)?;
        }
        resume_all(self.pid.unwrap_or(0), &self.thread_ids);

        // Wait for the single step
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            let mut evt: RawDebugEvent = unsafe { std::mem::zeroed() };
            let r = unsafe { WaitForDebugEvent(&mut evt, 50) };
            if r != 0 {
                let code = evt.event_code;
                let tid = evt.thread_id;
                if code == EXCEPTION_DEBUG_EVENT_CODE {
                    let exc_code = unsafe { evt.u.exception.exception_record.code };
                    unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }
                    if exc_code == EXCEPTION_SINGLE_STEP_CODE { break; }
                } else if code == EXIT_PROCESS_DEBUG_EVENT_CODE {
                    self.status = ProcessStatus::Dead;
                    return Ok(());
                } else {
                    unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }
                }
            }
            if std::time::Instant::now() > deadline {
                return Err("step_over timed out".into());
            }
        }

        // Re-insert breakpoint
        let word = read_word_raw(h, address)?;
        let bp_set = (word & !0xFF) | INT3 as u64;
        write_word_raw(h, address, bp_set)?;

        Ok(())
    }

    pub fn wait_for_event_timeout(&mut self, timeout: std::time::Duration) -> Result<DebugEvent, Box<dyn std::error::Error>> {
        if let Some(ev) = self.pending_exit.take() { return Ok(ev); }
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let mut evt: RawDebugEvent = unsafe { std::mem::zeroed() };
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            let ms = (remaining.as_millis() as u32).min(100);
            let r = unsafe { WaitForDebugEvent(&mut evt, ms) };
            if r != 0 {
                if let Some(ev) = self.handle_debug_event(&evt)? { return Ok(ev); }
                continue;
            }
            if std::time::Instant::now() > deadline {
                return Err("wait_for_event timed out".into());
            }
        }
    }

    pub fn wait_for_event(&mut self) -> Result<DebugEvent, Box<dyn std::error::Error>> {
        self.wait_for_event_timeout(std::time::Duration::from_secs(3))
    }

    pub fn try_wait_for_event(&mut self) -> Result<Option<DebugEvent>, Box<dyn std::error::Error>> {
        if let Some(ev) = self.pending_exit.take() { return Ok(Some(ev)); }
        let pid = match self.pid { Some(p) => p, None => return Ok(None) };

        // Drain a bounded number of loader/thread bookkeeping events per call so
        // the debugger thread still services commands promptly.  These events
        // (`LOAD_DLL`, `CREATE_THREAD`, `OUTPUT_DEBUG_STRING`, …) carry no UI
        // meaning and previously surfaced as `StepComplete`, making the worker
        // do three blocking round-trips and a GTK refresh each.
        for _ in 0..64 {
            let mut evt: RawDebugEvent = unsafe { std::mem::zeroed() };
            let r = unsafe { WaitForDebugEvent(&mut evt, 0) };
            if r == 0 {
                // Alive check.  The previous version opened the process twice
                // and leaked one handle on every 10ms poll, eventually
                // exhausting the handle table.
                match unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid as u32) } {
                    Ok(h) => unsafe { CloseHandle(h).ok(); },
                    Err(_) => {
                        self.pid = None;
                        self.status = ProcessStatus::Dead;
                        return Ok(Some(DebugEvent::ProcessExited { pid, exit_code: -1 }));
                    }
                }
                return Ok(None);
            }
            if let Some(ev) = self.handle_debug_event(&evt)? { return Ok(Some(ev)); }
        }
        Ok(None)
    }

    fn handle_debug_event(&mut self, evt: &RawDebugEvent) -> Result<Option<DebugEvent>, Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        match evt.event_code {
            EXIT_PROCESS_DEBUG_EVENT_CODE => {
                let exit_code = unsafe { evt.u.exit_code } as i32;
                unsafe { ContinueDebugEvent(evt.process_id, evt.thread_id, DBG_CONTINUE); }
                self.pid = None;
                self.status = ProcessStatus::Dead;
                if let Some(h) = self.handle.take() { unsafe { CloseHandle(h).ok(); } }
                Ok(Some(DebugEvent::ProcessExited { pid, exit_code }))
            }
            EXCEPTION_DEBUG_EVENT_CODE => {
                let exc_code = unsafe { evt.u.exception.exception_record.code };
                match exc_code {
                    EXCEPTION_BREAKPOINT_CODE => {
                        // Software breakpoint
                        let tid = evt.thread_id;
                        let h = self.h()?;
                        let ctx = get_context_full(h, tid).ok();
                        let rip = ctx.as_ref().map(|c| c.Rip).unwrap_or(0);

                        // Check for SW breakpoint hit
                        if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.address as u64 + 1 == rip && b.bp_type == BpType::Software && b.enabled) {
                            bp.hit_count += 1;
                            let bp_id = bp.id;
                            self.last_bp_hit = Some(bp_id);
                            unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }

                            if let Some(ref ctx) = ctx {
                                if let Some(ref condition) = self.breakpoints.iter().find(|b| b.id == bp_id).and_then(|b| b.condition.clone()) {
                                    if !evaluate_condition(ctx, condition) {
                                        return Ok(Some(DebugEvent::ConditionFailed { bp_id, address: rip as usize - 1 }));
                                    }
                                }
                            }
                            return Ok(Some(DebugEvent::BreakpointHit { bp_id, address: rip as usize - 1 }));
                        }

                        // Initial breakpoint or unknown; continue.
                        unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }
                        Ok(Some(DebugEvent::StepComplete))
                    }
                    EXCEPTION_SINGLE_STEP_CODE => {
                        let tid = evt.thread_id;
                        let h = self.h()?;
                        // Read DR6 BEFORE touching the context: the full
                        // CONTEXT_ALL write formerly used to clear TF rewrites
                        // DR6 and zeroes its B0-B3 status bits, which made every
                        // hardware hit look like a plain single-step.
                        let dr6 = get_debug_reg(h, tid, 6).unwrap_or(0);

                        // Check for HW breakpoint via DR6
                        if dr6 & 0xF != 0 {
                            let slot = dr6.trailing_zeros() as usize;
                            set_debug_reg(h, tid, 6, 0).ok();
                            if slot <= 3 {
                                if let Some(bp_id) = self.hw_slots[slot] {
                                    let is_watchpoint = self.breakpoints.iter()
                                        .any(|b| b.id == bp_id && b.enabled && b.watchpoint);
                                    if is_watchpoint {
                                        // Capture like Linux: tally the RIP and store a
                                        // hit so the watchpoint window can show it.
                                        let regs = get_context_full(h, tid).ok().map(|c| ctx_to_regs(&c)).unwrap_or_default();
                                        let rip = regs.rip;
                                        let hit = WatchpointHit {
                                            rip, registers: regs, fpu: None,
                                            code_bytes: Vec::new(), code_before: Vec::new(), timestamp: std::time::Instant::now(),
                                        };
                                        let addr = self.breakpoints.iter().find(|b| b.id == bp_id).map(|b| b.address).unwrap_or(0);
                                        if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == bp_id && b.enabled) {
                                            crate::hw_watchpoints::tally(bp, rip);
                                            crate::hw_watchpoints::push_hit(bp, hit);
                                        }
                                        clear_trap_flag(tid).ok();
                                        unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }
                                        return Ok(Some(DebugEvent::WatchpointHit { bp_id, address: addr }));
                                    }
                                    if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == bp_id && b.enabled) {
                                        bp.hit_count += 1;
                                        let addr = bp.address;
                                        clear_trap_flag(tid).ok();
                                        unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }
                                        return Ok(Some(DebugEvent::HwBreakpointHit { bp_id, address: addr }));
                                    }
                                }
                            }
                        }

                        // Plain single-step (e.g. step_in): clear TF with a
                        // DR-safe control-only write.
                        clear_trap_flag(tid).ok();
                        unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }
                        Ok(Some(DebugEvent::StepComplete))
                    }
                    _ => {
                        // Unhandled exception; pass to application.
                        unsafe { ContinueDebugEvent(evt.process_id, evt.thread_id, DBG_EXCEPTION_NOT_HANDLED); }
                        Ok(Some(DebugEvent::StepComplete))
                    }
                }
            }
            CREATE_THREAD_DEBUG_EVENT_CODE => {
                // A new thread starts suspended at its CREATE_THREAD event, so
                // arm the current DR image on it before it is continued.
                let tid = evt.thread_id;
                if !self.thread_ids.contains(&tid) { self.thread_ids.push(tid); }
                self.rearm_hw_all();
                unsafe { ContinueDebugEvent(evt.process_id, evt.thread_id, DBG_CONTINUE); }
                Ok(None)
            }
            EXIT_THREAD_DEBUG_EVENT_CODE => {
                self.thread_ids.retain(|t| *t != evt.thread_id);
                // Thread ids are reused: drop the cache entry so a future
                // thread that reuses this id still gets armed.
                self.armed_threads.remove(&evt.thread_id);
                unsafe { ContinueDebugEvent(evt.process_id, evt.thread_id, DBG_CONTINUE); }
                Ok(None)
            }
            CREATE_PROCESS_DEBUG_EVENT_CODE | LOAD_DLL_DEBUG_EVENT_CODE => {
                // Close the module file handle the OS hands us, or the debugger
                // leaks one handle per module load.
                let file = unsafe { evt.u.file };
                if !file.is_null() { unsafe { CloseHandle(HANDLE(file)).ok(); } }
                unsafe { ContinueDebugEvent(evt.process_id, evt.thread_id, DBG_CONTINUE); }
                Ok(None)
            }
            _ => {
                // UNLOAD_DLL, OUTPUT_DEBUG_STRING, RIP, ...; continue silently.
                unsafe { ContinueDebugEvent(evt.process_id, evt.thread_id, DBG_CONTINUE); }
                Ok(None)
            }
        }
    }

    // ── Instruction tracing ──────────────────────────────────────────────

    pub fn start_trace(&mut self, config: TraceConfig) -> Result<(), Box<dyn std::error::Error>> {
        if self.pid.is_none() { return Err("Not attached".into()); }
        if self.status != ProcessStatus::Paused { self.pause()?; }
        let regs = self.registers()?;
        let start_rip = regs.rip;
        let mut state = TraceState {
            active: true, entries: Vec::new(), start_module: None,
            start_condition_met: config.start_condition.is_none(),
            current_depth: 0, start_rip, stop_requested: false,
        };
        if config.single_module || config.skip_system_modules {
            // Module filtering not easily available on Windows without psapi; skip for now
        }
        let stop_flag = Arc::new(AtomicBool::new(false));
        self.trace_stop_flag = Some(Arc::clone(&stop_flag));
        self.trace_state = Some(state);
        Ok(())
    }

    pub fn stop_trace_request(&self) {
        if let Some(flag) = &self.trace_stop_flag { flag.store(true, Ordering::Relaxed); }
    }

    pub fn take_trace_entries(&mut self) -> Vec<TraceEntry> {
        if let Some(mut state) = self.trace_state.take() {
            state.active = false;
            self.trace_stop_flag = None;
            state.entries
        } else { Vec::new() }
    }

    pub fn trace_entries(&self) -> &[TraceEntry] {
        match &self.trace_state { Some(s) => &s.entries, None => &[] }
    }

    pub fn is_tracing(&self) -> bool { self.trace_state.as_ref().map_or(false, |s| s.active) }

    pub fn run_trace_with_config(&mut self, config: TraceConfig, progress_tx: Option<crossbeam::channel::Sender<Vec<TraceEntry>>>, status_tx: Option<crossbeam::channel::Sender<String>>) -> Result<Vec<TraceEntry>, Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        if self.status != ProcessStatus::Paused { self.pause()?; }
        self.last_bp_hit = None;
        let mut stop_reason: Option<String> = None;
        let bitness = self.bitness.unwrap_or(64);
        let h = self.h()?;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_flag_ref = Arc::clone(&stop_flag);

        let regs = self.registers()?;
        let current_rip = regs.rip;

        let mut state = TraceState {
            active: true, entries: Vec::with_capacity(config.step_count as usize),
            start_module: None, start_condition_met: config.start_condition.is_none(),
            current_depth: 0, start_rip: config.start_address.unwrap_or(current_rip), stop_requested: false,
        };

        self.trace_stop_flag = Some(stop_flag);
        self.trace_state = Some(state);

        if let Some(ref tx) = status_tx { let _ = tx.send("tracing".into()); }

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
            if stop_flag_ref.load(Ordering::Relaxed) { break; }
            if !self.is_attached() { break; }
            let entry_count = self.trace_state.as_ref().map_or(0usize, |s| s.entries.len());
            if entry_count >= max_steps as usize { break; }
            if step_count >= max_steps * 2 { break; }

            let regs = self.registers()?;
            let rip = regs.rip;

            let bytes = match self.read_memory(rip as usize, 15) {
                Ok(b) => b,
                Err(_) => break,
            };
            let decoded = match crate::trace::decode_info(&bytes, rip, bitness) {
                Some(info) => info,
                None => break,
            };
            let instr_len = decoded.len;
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
                    let event = match self.step_over_with_mode_timeout(config.breakpoint_mode, config.step_over_timeout_ms) {
                        Ok(event) => event,
                        Err(e) => {
                            stop_reason = Some(format!("step failed: {e}"));
                            break;
                        }
                    };
                    if matches!(event, DebugEvent::ProcessExited { .. } | DebugEvent::ProcessSignaled { .. }) {
                        break;
                    }
                    if self.last_bp_hit.take().is_some() {
                        let post_regs = self.registers()?;
                        if post_regs.rip == return_address.wrapping_add(1) {
                            self.set_rip(return_address)?;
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
                    } else {
                        self.step_one_instruction(h)?;
                    }
                    consecutive_faults = 0;
                    continue;
                }};
            }

            // Evaluate conditions and build entry
            {
                if !start_condition_met {
                    if let Some(ref cond) = config.start_condition {
                        let read_mem = |addr: u64, len: usize| -> Option<Vec<u8>> { self.read_memory(addr as usize, len).ok() };
                        if evaluate_trace_condition(&regs, cond, &read_mem) {
                            start_condition_met = true;
                            if let Some(state) = &mut self.trace_state { state.start_condition_met = true; }
                        } else {
                            skip_step!();
                        }
                    }
                }

                if let Some(ref cond) = config.stop_condition {
                    let read_mem = |addr: u64, len: usize| -> Option<Vec<u8>> { self.read_memory(addr as usize, len).ok() };
                    if evaluate_trace_condition(&regs, cond, &read_mem) { break; }
                }

                let record_now = delay_secs == 0 || trace_start.elapsed().as_secs() >= delay_secs;
                let entry_count = self.trace_state.as_ref().map_or(0usize, |s| s.entries.len());
                let parent_address = call_stack.parent_address();
                call_stack.observe(record_now.then_some(entry_count), rip, instr_len, entry_depth, &kind);
                crate::trace::update_trace_depth(&kind, &mut current_depth);

                let mut token_out = TokenOutput(Vec::new());
                let mut formatter: FormatterKind = FormatterKind::GHD({
                    let mut f = IntelFormatter::new();
                    f.options_mut().set_hex_prefix("0x");
                    f.options_mut().set_hex_suffix("");
                    f
                });
                formatter.format(&decoded.iced_instr, &mut token_out);
                let tokens = token_out.0;
                let disasm_text: String = tokens.iter().map(|t| t.text.as_str()).collect();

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
                    address: rip, bytes: instr_bytes, tokens, disasm_text, registers: regs,
                    fpu: entry_fpu, depth: entry_depth, kind, dereferenced, parent_address,
                };

                if delay_secs > 0 && trace_start.elapsed().as_secs() < delay_secs {
                    // Delay period — don't record
                } else if let Some(state) = &mut self.trace_state {
                    state.entries.push(entry);
                    if let Some(ref tx) = progress_tx {
                        let len = state.entries.len();
                        if len - last_flushed >= 25 {
                            let batch: Vec<TraceEntry> = state.entries[last_flushed..].to_vec();
                            last_flushed = len;
                            let _ = tx.try_send(batch);
                        }
                    }
                }
            }

            step_count += 1;
            if step_over_call {
                finish_step_over_call!();
                continue;
            }
            self.step_one_instruction(h)?;

            // Handle faults
            if let Ok(regs) = self.registers() {
                let post_rip = regs.rip;
                if post_rip == last_fault_addr { consecutive_faults += 1; } else { consecutive_faults = 0; }
                last_fault_addr = post_rip;
                if consecutive_faults >= MAX_CONSECUTIVE_FAULTS { break; }
            }
        }

        // Flush
        if let Some(ref tx) = progress_tx {
            if let Some(state) = &self.trace_state {
                let len = state.entries.len();
                if len > last_flushed {
                    let _ = tx.try_send(state.entries[last_flushed..].to_vec());
                }
            }
        }

        if let (Some(tx), Some(reason)) = (status_tx.as_ref(), stop_reason.as_ref()) {
            let _ = tx.send(crate::trace::trace_stop_message(reason));
        }
        let entries = self.take_trace_entries();
        if config.pause_after_finish { self.status = ProcessStatus::Paused; } else { self.resume()?; }
        Ok(entries)
    }

    /// Single-step one instruction by setting TF, continuing, and waiting for EXCEPTION_SINGLE_STEP.
    fn step_one_instruction(&mut self, h: HANDLE) -> Result<(), Box<dyn std::error::Error>> {
        for &tid in &self.thread_ids {
            let mut ctx = get_context_full(h, tid)?;
            ctx.EFlags |= 0x100;
            set_context_full(h, tid, &ctx)?;
        }
        resume_all(self.pid.unwrap_or(0), &self.thread_ids);

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            let mut evt: RawDebugEvent = unsafe { std::mem::zeroed() };
            let r = unsafe { WaitForDebugEvent(&mut evt, 50) };
            if r != 0 {
                let code = evt.event_code;
                let tid = evt.thread_id;
                match code {
                    EXCEPTION_DEBUG_EVENT_CODE => {
                        let exc_code = unsafe { evt.u.exception.exception_record.code };
                        unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); }
                        if exc_code == EXCEPTION_SINGLE_STEP_CODE {
                            // Clear TF
                            if let Ok(mut ctx) = get_context_full(h, tid) {
                                ctx.EFlags &= !0x100;
                                set_context_full(h, tid, &ctx).ok();
                            }
                            return Ok(());
                        }
                    }
                    EXIT_PROCESS_DEBUG_EVENT_CODE => {
                        self.status = ProcessStatus::Dead;
                        return Err("process exited during trace step".into());
                    }
                    _ => { unsafe { ContinueDebugEvent(evt.process_id, tid, DBG_CONTINUE); } }
                }
            }
            if std::time::Instant::now() > deadline { return Err("step timed out".into()); }
        }
    }
}

#[cfg(test)]
mod context_align_tests {
    use super::*;

    /// `GetThreadContext`/`SetThreadContext` require a 16-byte-aligned
    /// `CONTEXT` on x86_64; a plain `CONTEXT` local is only 8-byte aligned and
    /// fails intermittently with `ERROR_NOACCESS` (998).  Regression guard for
    /// the hardware-watchpoint path.
    #[test]
    fn context_buffer_is_16_byte_aligned() {
        assert!(std::mem::align_of::<AlignedContext>() >= 16);
    }
}

#[cfg(test)]
mod hw_dr_image_tests {
    use super::*;

    /// A write watchpoint in slot 0 must produce the correct DR0 address and
    /// DR7 RW/LEN/enable fields.  This is the math the per-thread arming writes
    /// into every thread's debug registers.
    #[test]
    fn dr_image_encodes_write_watchpoint() {
        let mut d = StdDbg::new();
        let id = d.place_hw_bp_inner(0x1000, 4, HwCondition::Write).unwrap();
        assert_eq!(d.hw_slots[0], Some(id));
        let (dr, dr7) = d.dr_image();
        assert_eq!(dr[0], 0x1000);
        assert_eq!(dr7 & 1, 1);                    // L0 enabled
        assert_eq!((dr7 >> 16) & 0b11, 0b01);      // RW0 = write
        assert_eq!((dr7 >> 18) & 0b11, 0b11);      // LEN0 = 4 bytes
    }

    #[test]
    fn dr_image_encodes_read_watchpoint_in_second_slot() {
        let mut d = StdDbg::new();
        let _ = d.place_hw_bp_inner(0x2000, 1, HwCondition::Execute).unwrap();
        let id = d.place_hw_bp_inner(0x3000, 8, HwCondition::Read).unwrap();
        assert_eq!(d.hw_slots[1], Some(id));
        let (dr, dr7) = d.dr_image();
        assert_eq!(dr[1], 0x3000);
        assert_eq!((dr7 >> 2) & 1, 1);             // L1 enabled
        assert_eq!((dr7 >> 20) & 0b11, 0b11);      // RW1 = read/write
        assert_eq!((dr7 >> 22) & 0b11, 0b10);      // LEN1 = 8 bytes
    }

    #[test]
    fn dr_image_excludes_disabled_breakpoints() {
        let mut d = StdDbg::new();
        let id = d.place_hw_bp_inner(0x1000, 1, HwCondition::Execute).unwrap();
        if let Some(bp) = d.breakpoints.iter_mut().find(|b| b.id == id) { bp.enabled = false; }
        let (dr, dr7) = d.dr_image();
        assert_eq!(dr[0], 0);
        assert_eq!(dr7 & 1, 0);
    }
}