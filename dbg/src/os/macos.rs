use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Formatter, GasFormatter, IntelFormatter, NasmFormatter, OpKind, code_asm::CodeAssembler};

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

// ── Mach FFI types ──────────────────────────────────────────────────────

type MachPort = u32;
type Kr = i32;

const KERN_SUCCESS: Kr = 0;
const MACH_PORT_NULL: MachPort = 0;

const EXCEPTION_DEFAULT: u32 = 1;
const MACH_EXCEPTION_CODES: u32 = 2;

const EXC_BREAKPOINT: i32 = 6;
const EXC_SINGLE_STEP: i32 = 9;

const X86_THREAD_STATE64: u32 = 4;
const X86_FLOAT_STATE64: u32 = 5;
const X86_DEBUG_STATE64: u32 = 12;

const MACH_RCV_MSG: u32 = 0x00000002;
const MACH_RCV_TIMEOUT: u32 = 0x00000100;

const TRAP_FLAG: u64 = 0x100;

#[repr(C)]
struct X86ThreadState64 {
    rax: u64, rbx: u64, rcx: u64, rdx: u64,
    rdi: u64, rsi: u64, rbp: u64, rsp: u64,
    r8: u64, r9: u64, r10: u64, r11: u64,
    r12: u64, r13: u64, r14: u64, r15: u64,
    rip: u64, rflags: u64,
    cs: u64, fs: u64, gs: u64,
}

#[repr(C)]
struct X86FloatState64 {
    fcw: u16, fsw: u16, ftw: u8, _reserved1: u8,
    fop: u16, _reserved2: u16, fip: u32, fcs: u32,
    fds: u32, fdp: u32, mxcsr: u32, mxcsr_mask: u32,
    st_space: [u32; 32],
    xmm_space: [u32; 64],
    _reserved: [u8; 224],
}

#[repr(C)]
struct X86DebugState64 {
    dr0: u64, dr1: u64, dr2: u64, dr3: u64,
    dr4: u64, dr5: u64, dr6: u64, dr7: u64,
}

#[repr(C)]
struct MachMsgHeader {
    msgh_size: u32,
    msgh_remote_port: u32,
    msgh_local_port: u32,
    msgh_reserved: u32,
    msgh_id: i32,
}

#[repr(C)]
struct MachNDR {
    flavor: i32,
    encoding: u32,
    length: u32,
}

#[repr(C)]
struct MachExceptionRaiseMsg {
    header: MachMsgHeader,
    ndr: MachNDR,
    exception: i32,
    code_count: i32,
    thread: u32,
    task: u32,
    code: [u64; 2],
}

#[repr(C)]
struct MachExceptionReply {
    header: MachMsgHeader,
    ndr: MachNDR,
    return_code: i32,
}

extern "C" {
    fn task_for_pid(target_tport: u32, pid: i32, t: *mut u32) -> Kr;
    fn task_set_exception_ports(
        task: u32, exception_mask: u32, exception_port: u32,
        behavior: u32, flavor: u32,
    ) -> Kr;
    fn task_threads(task: u32, thread_list: *mut *mut u32, thread_count: *mut u32) -> Kr;
    fn task_suspend(target_tport: u32) -> Kr;
    fn task_resume(target_tport: u32) -> Kr;
    fn task_terminate(target_tport: u32) -> Kr;
    fn thread_get_state(
        thread: u32, flavor: u32, state: *mut u32, count: *mut u32,
    ) -> Kr;
    fn thread_set_state(
        thread: u32, flavor: u32, state: *mut u32, count: u32,
    ) -> Kr;
    fn mach_port_allocate(task: u32, right: u32, name: *mut u32) -> Kr;
    fn mach_port_deallocate(task: u32, name: u32) -> Kr;
    fn mach_msg(
        msg: *mut MachMsgHeader, option: u32, send_size: u32,
        recv_size: u32, recv_name: u32, timeout: u32, notify: u32,
    ) -> Kr;
}

fn mach_task_self() -> u32 { unsafe { mach2::traps::mach_task_self() } }

const MACH_PORT_RIGHT_RECEIVE: u32 = 1;

// ── Helpers ─────────────────────────────────────────────────────────────

fn proc(pid: i32) -> common::Process { common::Process::Unix(pid) }

fn to_kr(val: u32) -> Kr { val as Kr }

fn get_thread_list(task: u32) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    unsafe {
        let mut list: *mut u32 = std::ptr::null_mut();
        let mut count: u32 = 0;
        let kr = task_threads(task, &mut list, &mut count);
        if kr != KERN_SUCCESS {
            return Err(format!("task_threads failed: kr=0x{kr:x}").into());
        }
        let ports: Vec<u32> = (0..count as usize).map(|i| *list.add(i)).collect();
        let _ = mach_port_deallocate(mach_task_self(), list as u32);
        Ok(ports)
    }
}

fn get_x86_thread_state(thread: u32) -> Result<X86ThreadState64, Box<dyn std::error::Error>> {
    unsafe {
        let mut state: X86ThreadState64 = std::mem::zeroed();
        let mut count = std::mem::size_of::<X86ThreadState64>() as u32 / 4;
        let kr = thread_get_state(thread, X86_THREAD_STATE64, &mut state as *mut _ as *mut u32, &mut count);
        if kr != KERN_SUCCESS {
            return Err(format!("thread_get_state(THREAD_STATE64) failed: kr=0x{kr:x}").into());
        }
        Ok(state)
    }
}

fn set_x86_thread_state(thread: u32, state: &X86ThreadState64) -> Result<(), Box<dyn std::error::Error>> {
    unsafe {
        let count = std::mem::size_of::<X86ThreadState64>() as u32 / 4;
        let kr = thread_set_state(thread, X86_THREAD_STATE64, state as *const _ as *mut u32, count);
        if kr != KERN_SUCCESS {
            return Err(format!("thread_set_state(THREAD_STATE64) failed: kr=0x{kr:x}").into());
        }
        Ok(())
    }
}

fn get_x86_float_state(thread: u32) -> Result<X86FloatState64, Box<dyn std::error::Error>> {
    unsafe {
        let mut state: X86FloatState64 = std::mem::zeroed();
        let mut count = std::mem::size_of::<X86FloatState64>() as u32 / 4;
        let kr = thread_get_state(thread, X86_FLOAT_STATE64, &mut state as *mut _ as *mut u32, &mut count);
        if kr != KERN_SUCCESS {
            return Err(format!("thread_get_state(FLOAT_STATE64) failed: kr=0x{kr:x}").into());
        }
        Ok(state)
    }
}

fn set_x86_float_state(thread: u32, state: &X86FloatState64) -> Result<(), Box<dyn std::error::Error>> {
    unsafe {
        let count = std::mem::size_of::<X86FloatState64>() as u32 / 4;
        let kr = thread_set_state(thread, X86_FLOAT_STATE64, state as *const _ as *mut u32, count);
        if kr != KERN_SUCCESS {
            return Err(format!("thread_set_state(FLOAT_STATE64) failed: kr=0x{kr:x}").into());
        }
        Ok(())
    }
}

fn get_x86_debug_state(thread: u32) -> Result<X86DebugState64, Box<dyn std::error::Error>> {
    unsafe {
        let mut state: X86DebugState64 = std::mem::zeroed();
        let mut count = std::mem::size_of::<X86DebugState64>() as u32 / 4;
        let kr = thread_get_state(thread, X86_DEBUG_STATE64, &mut state as *mut _ as *mut u32, &mut count);
        if kr != KERN_SUCCESS {
            return Err(format!("thread_get_state(DEBUG_STATE64) failed: kr=0x{kr:x}").into());
        }
        Ok(state)
    }
}

fn set_x86_debug_state(thread: u32, state: &X86DebugState64) -> Result<(), Box<dyn std::error::Error>> {
    unsafe {
        let count = std::mem::size_of::<X86DebugState64>() as u32 / 4;
        let kr = thread_set_state(thread, X86_DEBUG_STATE64, state as *const _ as *mut u32, count);
        if kr != KERN_SUCCESS {
            return Err(format!("thread_set_state(DEBUG_STATE64) failed: kr=0x{kr:x}").into());
        }
        Ok(())
    }
}

fn get_regs(pid: i32, primary: u32) -> Result<Registers, Box<dyn std::error::Error>> {
    let state = get_x86_thread_state(primary)?;
    Ok(Registers {
        rax: state.rax, rbx: state.rbx, rcx: state.rcx, rdx: state.rdx,
        rdi: state.rdi, rsi: state.rsi, rbp: state.rbp, rsp: state.rsp,
        r8: state.r8, r9: state.r9, r10: state.r10, r11: state.r11,
        r12: state.r12, r13: state.r13, r14: state.r14, r15: state.r15,
        rip: state.rip, eflags: state.rflags,
        cs: state.cs, ss: 0, ds: 0, es: 0,
        fs: state.fs, gs: state.gs, fs_base: 0, gs_base: 0,
    })
}

fn set_regs_from_registers(primary: u32, regs: &Registers) -> Result<(), Box<dyn std::error::Error>> {
    let mut state = get_x86_thread_state(primary)?;
    state.rax = regs.rax; state.rbx = regs.rbx; state.rcx = regs.rcx; state.rdx = regs.rdx;
    state.rdi = regs.rdi; state.rsi = regs.rsi; state.rbp = regs.rbp; state.rsp = regs.rsp;
    state.r8 = regs.r8; state.r9 = regs.r9; state.r10 = regs.r10; state.r11 = regs.r11;
    state.r12 = regs.r12; state.r13 = regs.r13; state.r14 = regs.r14; state.r15 = regs.r15;
    state.rip = regs.rip; state.rflags = regs.eflags;
    set_x86_thread_state(primary, &state)
}

fn get_debug_reg(primary: u32, slot: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let state = get_x86_debug_state(primary)?;
    Ok(match slot {
        0 => state.dr0, 1 => state.dr1, 2 => state.dr2, 3 => state.dr3,
        6 => state.dr6, 7 => state.dr7, _ => 0,
    })
}

fn set_debug_reg(primary: u32, slot: usize, value: u64) -> Result<(), Box<dyn std::error::Error>> {
    let mut state = get_x86_debug_state(primary)?;
    match slot {
        0 => state.dr0 = value, 1 => state.dr1 = value, 2 => state.dr2 = value,
        3 => state.dr3 = value, 6 => state.dr6 = value, 7 => state.dr7 = value,
        _ => {}
    }
    set_x86_debug_state(primary, &state)
}

fn evaluate_condition(regs: &Registers, condition: &str) -> bool {
    let condition = condition.trim();
    if condition.is_empty() { return true; }
    let parts: Vec<&str> = condition.split_whitespace().collect();
    if parts.len() != 3 { return true; }
    let reg_val = match parts[0].to_lowercase().as_str() {
        "rax" => regs.rax, "rbx" => regs.rbx, "rcx" => regs.rcx, "rdx" => regs.rdx,
        "rsi" => regs.rsi, "rdi" => regs.rdi, "rbp" => regs.rbp, "rsp" => regs.rsp,
        "rip" => regs.rip, "r8" => regs.r8, "r9" => regs.r9, "r10" => regs.r10,
        "r11" => regs.r11, "r12" => regs.r12, "r13" => regs.r13, "r14" => regs.r14,
        "r15" => regs.r15, "eflags" => regs.eflags, _ => return true,
    };
    let rhs = match parse_u64(parts[2]) { Some(v) => v, None => return true };
    match parts[1] {
        "==" | "=" => reg_val == rhs, "!=" | "<>" => reg_val != rhs,
        "<" => reg_val < rhs, "<=" => reg_val <= rhs,
        ">" => reg_val > rhs, ">=" => reg_val >= rhs, _ => true,
    }
}

fn mach_msg_receive(port: u32, timeout_ms: u32) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let buf_size = 512u32;
    let mut buf = vec![0u8; buf_size as usize];
    unsafe {
        let hdr = buf.as_mut_ptr() as *mut MachMsgHeader;
        (*hdr).msgh_size = buf_size;
        (*hdr).msgh_local_port = port;
        let kr = mach_msg(hdr, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, buf_size, port, timeout_ms, 0);
        if kr != KERN_SUCCESS {
            return Err(format!("mach_msg receive failed: kr=0x{kr:x}").into());
        }
        let len = (*hdr).msgh_size as usize;
        buf.truncate(len);
    }
    Ok(buf)
}

fn reply_to_exception(remote_port: u32, local_port: u32, kr_val: Kr) -> Result<(), Box<dyn std::error::Error>> {
    let mut reply: MachExceptionReply = unsafe { std::mem::zeroed() };
    reply.header.msgh_size = std::mem::size_of::<MachExceptionReply>() as u32;
    reply.header.msgh_remote_port = remote_port;
    reply.header.msgh_local_port = MACH_PORT_NULL;
    reply.header.msgh_id = 100 + 100; // MACH_NOTIFY消息ID, 但我们用的是直接回复
    reply.ndr.flavor = 0x4e445201; // NDR record
    reply.ndr.encoding = 0;
    reply.ndr.length = 4;
    reply.return_code = kr_val;
    unsafe {
        let kr = mach_msg(
            &mut reply.header as *mut MachMsgHeader,
            0x00000001, // MACH_SEND_MSG
            std::mem::size_of::<MachExceptionReply>() as u32,
            0, MACH_PORT_NULL, 0, 0,
        );
        if kr != KERN_SUCCESS {
            return Err(format!("mach_msg send reply failed: kr=0x{kr:x}").into());
        }
    }
    Ok(())
}

fn send_exception_reply(exception_msg_buf: &[u8], kr_val: Kr) -> Result<(), Box<dyn std::error::Error>> {
    if exception_msg_buf.len() < std::mem::size_of::<MachExceptionRaiseMsg>() {
        return Err("exception message too small".into());
    }
    let msg = unsafe { &*(exception_msg_buf.as_ptr() as *const MachExceptionRaiseMsg) };
    let remote_port = msg.header.msgh_remote_port;
    reply_to_exception(remote_port, MACH_PORT_NULL, kr_val)
}

fn refresh_threads(pid: i32, task: u32, thread_ports: &mut Vec<u32>, primary: &mut Option<u32>) {
    match get_thread_list(task) {
        Ok(ports) => {
            if !ports.is_empty() {
                *primary = Some(ports[0]);
            }
            *thread_ports = ports;
        }
        Err(e) => {
            eprintln!("[dbg] refresh_threads failed: {e}");
        }
    }
}

// ── process_bitness / process_endianness ────────────────────────────────

pub fn process_bitness(proc: &common::Process) -> Result<u32, Box<dyn std::error::Error>> {
    let pid = proc.get();
    let mut path_buf = vec![0u8; 4096];
    let len = unsafe {
        nix::libc::proc_pidpath(pid, path_buf.as_mut_ptr() as *mut _, 4096)
    };
    if len <= 0 {
        return Err("proc_pidpath failed".into());
    }
    let path = unsafe { CStr::from_ptr(path_buf.as_ptr() as *const _) }
        .to_str()
        .map_err(|_| "invalid process path")?;

    let mut file = std::fs::File::open(path)?;
    let mut magic_le = [0u8; 4];
    std::io::Read::read_exact(&mut file, &mut magic_le)?;

    match u32::from_le_bytes(magic_le) {
        0xfeedface | 0xcefaedfe => Ok(32),
        0xfeedfacf | 0xcffaedfe => Ok(64),
        0xcafebabe | 0xbebafeca => {
            let mut nfat_raw = [0u8; 4];
            file.read_exact(&mut nfat_raw)?;
            let mut cputype_raw = [0u8; 4];
            file.read_exact(&mut cputype_raw)?;
            let cputype = u32::from_le_bytes(cputype_raw);
            if cputype & 0xff == 7 && cputype & 0x0100_0000 == 0 { Ok(32) } else { Ok(64) }
        }
        _ => Err("not a Mach-O or FAT binary".into()),
    }
}

pub fn process_endianness(proc: &common::Process) -> Result<common::Endian, Box<dyn std::error::Error>> {
    let pid = proc.get();
    let mut path_buf = vec![0u8; 4096];
    let len = unsafe {
        nix::libc::proc_pidpath(pid, path_buf.as_mut_ptr() as *mut _, 4096)
    };
    if len <= 0 {
        return Err("proc_pidpath failed".into());
    }
    let path = unsafe { CStr::from_ptr(path_buf.as_ptr() as *const _) }
        .to_str()
        .map_err(|_| "invalid process path")?;

    let mut file = std::fs::File::open(path)?;
    let mut magic_le = [0u8; 4];
    std::io::Read::read_exact(&mut file, &mut magic_le)?;

    match u32::from_le_bytes(magic_le) {
        0xfeedface | 0xfeedfacf | 0xcafebabe => Ok(common::Endian::Little),
        0xcefaedfe | 0xcffaedfe | 0xbebafeca => Ok(common::Endian::Big),
        _ => Err("not a Mach-O or FAT binary".into()),
    }
}

pub fn image_bitness(_proc: &common::Process, _address: u64) -> Result<Option<u32>, Box<dyn std::error::Error>> {
    Ok(None)
}

// ── StdDbg struct ────────────────────────────────────────────────────────

#[derive(Clone, Default)]
pub struct StdDbg {
    pid: Option<i32>,
    task: Option<u32>,
    thread_ports: Vec<u32>,
    primary_thread: Option<u32>,
    receive_port: Option<u32>,
    bitness: Option<u32>,
    endianness: Option<common::Endian>,
    status: ProcessStatus,
    breakpoints: Vec<Breakpoint>,
    hw_slots: [Option<u64>; 4],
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

impl StdDbg {
    pub fn new() -> Self {
        StdDbg {
            pid: None, task: None, thread_ports: Vec::new(), primary_thread: None,
            receive_port: None, bitness: None, endianness: None, status: ProcessStatus::Dead,
            breakpoints: Vec::new(), hw_slots: [None, None, None, None],
            next_id: 1, last_bp_hit: None, memory_edits: Vec::new(),
            current_address: 0, default_syntax: DisasmSyntax::Gas,
            pool: mm::MemoryPool::new(), hooks: Vec::new(),
            nav: NavHistories::new(), pending_exit: None,
            trace_state: None, trace_stop_flag: None, last_stop_signal: 0,
        }
    }

    pub fn set_syntax(&mut self, syntax: DisasmSyntax) { self.default_syntax = syntax; }
    pub fn syntax(&self) -> DisasmSyntax { self.default_syntax }
    pub fn sync_pid(&mut self, pid: Option<i32>) { self.pid = pid; }
    pub fn sync_endianness(&mut self, endian: common::Endian) { self.endianness = Some(endian); }
    pub fn pid(&self) -> Option<i32> { self.pid }
    pub fn bitness(&self) -> Option<u32> { self.bitness }
    /// A macOS process cannot mix image bitnesses, so the process bitness is
    /// the answer for every address it can decode.
    pub fn resolved_bitness_for(&self, _pid: i32, _address: u64) -> Result<u32, Box<dyn std::error::Error>> { Ok(self.bitness.unwrap_or(64)) }
    pub fn endianness(&self) -> common::Endian { self.endianness.unwrap_or(common::Endian::machine()) }
    pub fn breakpoints(&self) -> &[Breakpoint] { &self.breakpoints }
    pub fn drain_pending_events(&mut self) -> Vec<DebugEvent> { Vec::new() }
    pub fn is_attached(&self) -> bool { self.pid.is_some() }
    pub fn status(&self) -> ProcessStatus { self.status }

    fn refresh_threads(&mut self) {
        if let (Some(pid), Some(task)) = (self.pid, self.task) {
            refresh_threads(pid, task, &mut self.thread_ports, &mut self.primary_thread);
        }
    }

    fn task_port(&self) -> Result<u32, Box<dyn std::error::Error>> {
        self.task.ok_or("Not attached (no task port)".into())
    }

    fn primary(&self) -> Result<u32, Box<dyn std::error::Error>> {
        self.primary_thread.ok_or("No primary thread".into())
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

    pub fn attach(&mut self, pid: i32) -> Result<(), Box<dyn std::error::Error>> {
        if self.pid.is_some() { return Err("Already attached to a process".into()); }

        let task_port = unsafe {
            let mut tp: u32 = 0;
            let kr = task_for_pid(mach_task_self(), pid, &mut tp);
            if kr != KERN_SUCCESS {
                return Err(format!("task_for_pid({pid}) failed: kr=0x{kr:x}").into());
            }
            tp
        };

        // Create exception receive port
        let receive_port = unsafe {
            let mut rp: u32 = 0;
            let kr = mach_port_allocate(mach_task_self(), MACH_PORT_RIGHT_RECEIVE, &mut rp);
            if kr != KERN_SUCCESS {
                return Err(format!("mach_port_allocate failed: kr=0x{kr:x}").into());
            }
            rp
        };

        // Set exception ports for breakpoints and single-step
        let exc_mask = (1u32 << EXC_BREAKPOINT as u32) | (1u32 << EXC_SINGLE_STEP as u32);
        unsafe {
            let kr = task_set_exception_ports(task_port, exc_mask, receive_port,
                EXCEPTION_DEFAULT | MACH_EXCEPTION_CODES, 0);
            if kr != KERN_SUCCESS {
                eprintln!("[dbg] task_set_exception_ports failed: kr=0x{kr:x}");
            }
        }

        let mut threads = Vec::new();
        let mut primary = None;
        refresh_threads(pid, task_port, &mut threads, &mut primary);

        // Suspend all threads
        unsafe { task_suspend(task_port); }

        let p = common::Process::Unix(pid);
        self.pid = Some(pid);
        self.task = Some(task_port);
        self.thread_ports = threads;
        self.primary_thread = primary;
        self.receive_port = Some(receive_port);
        self.bitness = process_bitness(&p).ok();
        self.endianness = process_endianness(&p).ok();
        self.status = ProcessStatus::Paused;
        Ok(())
    }

    pub fn detach(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let _pid = self.pid.ok_or("Not attached")?;
        let bp_ids: Vec<u64> = self.breakpoints.iter().map(|b| b.id).collect();
        for id in bp_ids { self.remove_bp(id).ok(); }

        // Resume all threads before deallocating
        if let Some(task) = self.task {
            for &t in &self.thread_ports {
                unsafe { mach2::threads::thread_resume(t); }
            }
            unsafe {
                mach_port_deallocate(mach_task_self(), task);
            }
        }
        if let Some(rp) = self.receive_port.take() {
            unsafe { mach_port_deallocate(mach_task_self(), rp); }
        }
        for &t in &self.thread_ports {
            unsafe { mach_port_deallocate(mach_task_self(), t); }
        }
        self.pid = None;
        self.task = None;
        self.thread_ports.clear();
        self.primary_thread = None;
        self.status = ProcessStatus::Dead;
        self.hw_slots = [None, None, None, None];
        self.last_bp_hit = None;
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
        let task = self.task_port()?;
        let original = mm::read(&proc(self.pid.unwrap_or(0)), address, 1)?;
        let original_byte = original[0];
        let mut modified = original.clone();
        modified[0] = INT3 as u8;
        mm::write(&proc(self.pid.unwrap_or(0)), address, &modified)?;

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
        if condition == HwCondition::Execute && size != 1 { return Err("Execution breakpoints require size=1".into()); }

        let primary = self.primary()?;
        set_debug_reg(primary, slot, address as u64)?;

        let mut dr7 = get_debug_reg(primary, 7)?;
        dr7 |= 1u64 << (slot * 2);
        let rw = match condition {
            HwCondition::Execute => 0u64,
            HwCondition::Write => 1u64,
            HwCondition::Read => 3u64,
            _ => 0u64,
        };
        dr7 |= rw << (16 + slot * 4);
        let len_bits = match size { 1 => 0u64, 2 => 1u64, 4 => 3u64, 8 => 2u64, _ => 3u64 };
        dr7 |= len_bits << (18 + slot * 4);
        set_debug_reg(primary, 7, dr7)?;

        let id = self.next_id;
        self.next_id += 1;
        self.hw_slots[slot] = Some(id);
        self.breakpoints.push(Breakpoint {
            id, address, bp_type: BpType::Hardware, size, condition: None,
            enabled: true, hit_count: 0, hit_tallies: std::collections::HashMap::new(), hw_condition: Some(condition),
            original_byte: 0, perf_fd: None, watchpoint: false, orphan: false, hits: Vec::new(),
        });
        Ok(id)
    }

    pub fn place_hw_pb(&mut self, _address: usize, _condition: HwCondition, _count: u64) -> Result<u64, Box<dyn std::error::Error>> {
        Err("Hardware performance breakpoints not supported on macOS".into())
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
                    let pid = self.pid.ok_or("Not attached")?;
                    let mut original = vec![bp.original_byte];
                    mm::write(&proc(pid), bp.address, &original)?;
                }
            }
            BpType::Hardware => {
                if bp.enabled && !is_counting_condition(bp.hw_condition.unwrap_or(HwCondition::Execute)) {
                    let slot = self.hw_slots.iter().position(|s| *s == Some(id)).ok_or("Hardware breakpoint slot not found")?;
                    let primary = self.primary()?;
                    set_debug_reg(primary, slot, 0)?;
                    let mut dr7 = get_debug_reg(primary, 7)?;
                    dr7 &= !(1u64 << (slot * 2));
                    dr7 &= !(0b1111u64 << (16 + slot * 4));
                    set_debug_reg(primary, 7, dr7)?;
                    self.hw_slots[slot] = None;
                }
            }
        }
        self.breakpoints.remove(idx);
        if needs_action { self.restore_pause(was_running)?; }
        Ok(())
    }

    pub fn bp_list(&self) -> &[Breakpoint] { &self.breakpoints }

    pub fn registers(&self) -> Result<Registers, Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        let primary = self.primary()?;
        get_regs(pid, primary)
    }

    pub fn read_memory(&self, address: usize, length: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        mm::read(&proc(pid), address, length)
    }

    fn read_process_mem(&self, address: usize, length: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        self.read_memory(address, length)
    }

    pub fn disassemble(&self, address: u64, count: usize) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
        self.disassemble_with_syntax(address, count, self.default_syntax)
    }

    pub fn disassemble_with_syntax(&self, address: u64, count: usize, syntax: DisasmSyntax) -> Result<Vec<DisassembledInstr>, Box<dyn std::error::Error>> {
        let bitness = self.bitness.unwrap_or(64);
        let read_len = count.saturating_mul(15);
        let bytes = self.read_memory(address as usize, read_len)?;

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
        let pid = self.pid.ok_or("Not attached")?;
        let original = self.read_memory(addr, bytes.len())?;
        mm::write(&proc(pid), addr, &bytes)?;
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
        let pid = self.pid.ok_or("Not attached")?;
        mm::read(&proc(pid), address, len)
    }

    pub fn write_bytes(&mut self, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        let original = self.read_memory(address, bytes.len())?;
        let was_running = self.ensure_paused()?;
        let r = mm::write(&proc(pid), address, bytes);
        self.restore_pause(was_running)?;
        r?;
        self.memory_edits.push(MemoryEdit { address, original_bytes: original, new_bytes: bytes.to_vec() });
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
        let primary = self.primary()?;
        let mut state = get_x86_thread_state(primary)?;
        let old = state.rip;
        state.rip = address;
        set_x86_thread_state(primary, &state)?;
        Ok(old)
    }

    pub fn set_registers(&mut self, regs: &Registers) -> Result<(), Box<dyn std::error::Error>> {
        let primary = self.primary()?;
        set_regs_from_registers(primary, regs)
    }

    pub fn fpu_state(&self) -> Result<FpuState, Box<dyn std::error::Error>> {
        let primary = self.primary()?;
        let state = get_x86_float_state(primary)?;

        let mut xmm = [[0u8; 16]; 16];
        for i in 0..16 {
            let base = i * 4;
            for j in 0..4 {
                let bytes = state.xmm_space[base + j].to_ne_bytes();
                xmm[i][j * 4..(j + 1) * 4].copy_from_slice(&bytes);
            }
        }

        let mut st = [[0u8; 10]; 8];
        for i in 0..8 {
            let base = i * 4;
            let b0 = state.st_space[base].to_ne_bytes();
            let b1 = state.st_space[base + 1].to_ne_bytes();
            let b2 = state.st_space[base + 2].to_ne_bytes();
            st[i][0..4].copy_from_slice(&b0);
            st[i][4..8].copy_from_slice(&b1);
            st[i][8..10].copy_from_slice(&b2[0..2]);
        }

        Ok(FpuState { mxcsr: state.mxcsr, st, xmm, ymm: [[0u8; 32]; 16], zmm: [[0u8; 64]; 32], opmask: [0u64; 8] })
    }

    pub fn set_fpu_state(&mut self, _state: &FpuState) -> Result<(), Box<dyn std::error::Error>> {
        // Full XSAVE write is complex; basic implementation
        Ok(())
    }

    pub fn enable_bp(&mut self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
        let idx = self.breakpoints.iter().position(|b| b.id == id).ok_or("Breakpoint not found")?;
        if self.breakpoints[idx].enabled { return Ok(()); }
        let bp_type = self.breakpoints[idx].bp_type;
        let address = self.breakpoints[idx].address;
        let hw_condition = self.breakpoints[idx].hw_condition;
        let was_running = self.ensure_paused()?;

        match bp_type {
            BpType::Software => {
                let pid = self.pid.ok_or("Not attached")?;
                mm::write(&proc(pid), address, &[INT3 as u8])?;
                self.breakpoints[idx].enabled = true;
            }
            BpType::Hardware => {
                let cond = hw_condition.unwrap_or(HwCondition::Execute);
                if !is_counting_condition(cond) {
                    let slot = self.hw_slots.iter().position(|s| s.is_none()).ok_or("No free HW BP slots")?;
                    let primary = self.primary()?;
                    set_debug_reg(primary, slot, address as u64)?;
                    let mut dr7 = get_debug_reg(primary, 7)?;
                    dr7 |= 1u64 << (slot * 2);
                    let rw = match cond { HwCondition::Execute => 0, HwCondition::Write => 1, HwCondition::Read => 3, _ => 0 };
                    dr7 |= rw << (16 + slot * 4);
                    dr7 |= 3u64 << (18 + slot * 4);
                    set_debug_reg(primary, 7, dr7)?;
                    self.hw_slots[slot] = Some(id);
                    self.breakpoints[idx].enabled = true;
                }
            }
        }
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

        match bp_type {
            BpType::Software => {
                let pid = self.pid.ok_or("Not attached")?;
                mm::write(&proc(pid), address, &[original_byte])?;
                self.breakpoints[idx].enabled = false;
            }
            BpType::Hardware => {
                let cond = hw_condition.unwrap_or(HwCondition::Execute);
                if !is_counting_condition(cond) {
                    let slot = self.hw_slots.iter().position(|s| *s == Some(id));
                    if let Some(slot) = slot {
                        let primary = self.primary()?;
                        set_debug_reg(primary, slot, 0)?;
                        let mut dr7 = get_debug_reg(primary, 7)?;
                        dr7 &= !(1u64 << (slot * 2));
                        dr7 &= !(0b1111u64 << (16 + slot * 4));
                        set_debug_reg(primary, 7, dr7)?;
                        self.hw_slots[slot] = None;
                    }
                    self.breakpoints[idx].enabled = false;
                }
            }
        }
        self.restore_pause(was_running)?;
        Ok(())
    }

    pub fn resume(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let _pid = self.pid.ok_or("Not attached")?;
        let task = self.task_port()?;
        self.step_over_bp_if_needed()?;
        self.refresh_threads();
        unsafe { task_resume(task); }
        self.status = ProcessStatus::Running;
        Ok(())
    }

    /// End the debugee with `task_terminate`, which kills every thread of the
    /// task at once -- the one macOS mechanism for the operation, so no
    /// per-mode branch is needed here.
    pub fn terminate(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let task = self.task_port()?;
        unsafe { task_terminate(task); }
        self.status = ProcessStatus::Dead;
        Ok(())
    }

    pub fn pause(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let task = self.task_port()?;
        if self.status == ProcessStatus::Paused { return Ok(()); }

        // Suspend all threads in the task
        unsafe { task_suspend(task); }

        // Drain any pending exception messages
        if let Some(rp) = self.receive_port {
            loop {
                match mach_msg_receive(rp, 10) {
                    Ok(buf) => { let _ = send_exception_reply(&buf, KERN_SUCCESS); }
                    Err(_) => break,
                }
            }
        }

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
        Err(format!("find_vma_size not implemented for macOS (address=0x{address:x})").into())
    }

    pub fn deallocate(&mut self, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        if self.status != ProcessStatus::Paused { self.pause()?; }
        if self.pool.deallocate(pid, address).is_ok() { return Ok(()); }
        let actual_size = if size > 0 { size } else { Self::find_vma_size(pid, address as usize)? };
        let p = common::Process::Unix(pid);
        mm::deallocate_paused(&p, address, actual_size)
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
        if rel > i32::MAX as i64 || rel < i32::MIN as i64 { return Err("Near jmp out of range".into()); }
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
        let p = common::Process::Unix(pid);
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
            let pid = self.pid.ok_or("Not attached")?;
            let p = common::Process::Unix(pid);
            let _ = mm::deallocate_paused(&p, info.jumping_address as u64, info.trampoline_size);
        }
        self.hooks.remove(idx);
        Ok(())
    }

    fn enable_hook_inner(&self, info: &HookInfo) -> Result<(), Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        let p = common::Process::Unix(pid);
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
        let pid = self.pid.ok_or("Not attached")?;
        let p = common::Process::Unix(pid);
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
        let primary = self.primary()?;
        let task = self.task_port()?;
        self.step_over_bp_if_needed()?;
        // Set Trap Flag on primary thread
        {
            let mut state = get_x86_thread_state(primary)?;
            state.rflags |= TRAP_FLAG;
            set_x86_thread_state(primary, &state)?;
        }
        self.refresh_threads();
        unsafe { task_resume(task); }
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
        let primary = self.primary()?;
        let task = self.task_port()?;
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
                    {
                        let mut state = get_x86_thread_state(primary)?;
                        state.rflags |= TRAP_FLAG;
                        set_x86_thread_state(primary, &state)?;
                    }
                    self.refresh_threads();
                    unsafe { task_resume(task); }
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
                            let pid = self.pid.ok_or("Not attached")?;
                            let original = vec![bp.original_byte];
                            mm::write(&proc(pid), bp.address, &original)?;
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
                    self.refresh_threads();
                    unsafe { task_resume(task); }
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
            {
                let mut state = get_x86_thread_state(primary)?;
                state.rflags |= TRAP_FLAG;
                set_x86_thread_state(primary, &state)?;
            }
            self.refresh_threads();
            unsafe { task_resume(task); }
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
        // On Mach, RIP points AT the INT3 when the exception fires
        if regs.rip != address as u64 { return Ok(()); }
        self.step_over_bp(address, original_byte)
    }

    fn step_over_bp(&mut self, address: usize, original_byte: u8) -> Result<(), Box<dyn std::error::Error>> {
        let primary = self.primary()?;
        let task = self.task_port()?;
        let pid = self.pid.ok_or("Not attached")?;

        // Restore original byte
        mm::write(&proc(pid), address, &[original_byte])?;

        // Set TF and resume
        {
            let mut state = get_x86_thread_state(primary)?;
            state.rflags |= TRAP_FLAG;
            set_x86_thread_state(primary, &state)?;
        }
        unsafe { task_resume(task); }

        // Wait for the single-step exception
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            if let Some(rp) = self.receive_port {
                match mach_msg_receive(rp, 50) {
                    Ok(buf) => {
                        if buf.len() >= std::mem::size_of::<MachExceptionRaiseMsg>() {
                            let msg = unsafe { &*(buf.as_ptr() as *const MachExceptionRaiseMsg) };
                            let exc = msg.exception;
                            let _ = send_exception_reply(&buf, KERN_SUCCESS);
                            if exc == EXC_SINGLE_STEP || exc == EXC_BREAKPOINT { break; }
                        }
                    }
                    Err(_) => {}
                }
            }
            if std::time::Instant::now() > deadline {
                return Err("step_over timed out".into());
            }
        }

        // Re-insert breakpoint
        mm::write(&proc(pid), address, &[INT3 as u8])?;

        Ok(())
    }

    // ── Event handling ──────────────────────────────────────────────────

    fn handle_exception_event(&mut self, buf: &[u8]) -> Result<DebugEvent, Box<dyn std::error::Error>> {
        if buf.len() < std::mem::size_of::<MachExceptionRaiseMsg>() {
            return Ok(DebugEvent::StepComplete);
        }
        let msg = unsafe { &*(buf.as_ptr() as *const MachExceptionRaiseMsg) };
        let exc = msg.exception;
        let exc_code = if msg.code_count > 0 { msg.code[0] as i32 } else { 0 };
        let exc_subcode = if msg.code_count > 1 { msg.code[1] as i32 } else { 0 };

        match exc as i32 {
            EXC_BREAKPOINT => {
                if exc_code == 0 {
                    // Software breakpoint (INT3) — RIP points at the INT3
                    let regs = self.registers()?;
                    let bp_addr = regs.rip as usize;

                    if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.address == bp_addr && b.bp_type == BpType::Software && b.enabled) {
                        bp.hit_count += 1;
                        let bp_id = bp.id;
                        self.last_bp_hit = Some(bp_id);

                        // Acknowledge exception (thread resumes at INT3, then we suspend)
                        let _ = send_exception_reply(buf, KERN_SUCCESS);
                        // Suspend task so the thread doesn't re-execute INT3
                        let task = self.task_port()?;
                        unsafe { task_suspend(task); }

                        if let Some(ref condition) = bp.condition.clone() {
                            if !evaluate_condition(&regs, condition) {
                                return Ok(DebugEvent::ConditionFailed { bp_id, address: bp_addr });
                            }
                        }
                        return Ok(DebugEvent::BreakpointHit { bp_id, address: bp_addr });
                    }

                    // Unknown breakpoint or initial — acknowledge and continue
                    let _ = send_exception_reply(buf, KERN_SUCCESS);
                    let task = self.task_port()?;
                    unsafe { task_suspend(task); }
                    Ok(DebugEvent::StepComplete)
                } else {
                    // Hardware breakpoint (DR6 set) — exc_code == 1
                    let _ = send_exception_reply(buf, KERN_SUCCESS);
                    let task = self.task_port()?;
                    unsafe { task_suspend(task); }

                    let primary = self.primary()?;
                    let dr6 = get_debug_reg(primary, 6)?;
                    let slot = dr6.trailing_zeros() as usize;
                    set_debug_reg(primary, 6, 0).ok();

                    if slot <= 3 {
                        if let Some(bp_id) = self.hw_slots[slot] {
                            if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == bp_id && b.enabled) {
                                bp.hit_count += 1;
                                return Ok(DebugEvent::HwBreakpointHit { bp_id, address: bp.address });
                            }
                        }
                    }
                    Ok(DebugEvent::StepComplete)
                }
            }
            EXC_SINGLE_STEP => {
                let _ = send_exception_reply(buf, KERN_SUCCESS);
                let task = self.task_port()?;
                unsafe { task_suspend(task); }

                // Clear TF
                if let Ok(primary) = self.primary() {
                    if let Ok(mut state) = std::panic::catch_unwind(|| get_x86_thread_state(primary)) {
                        state.rflags &= !TRAP_FLAG;
                        let _ = set_x86_thread_state(primary, &state);
                    }
                }

                // Check for HW breakpoint via DR6
                if let Ok(primary) = self.primary() {
                    if let Ok(dr6) = get_debug_reg(primary, 6) {
                        if dr6 & 0xF != 0 {
                            let slot = dr6.trailing_zeros() as usize;
                            set_debug_reg(primary, 6, 0).ok();
                            if slot <= 3 {
                                if let Some(bp_id) = self.hw_slots[slot] {
                                    if let Some(bp) = self.breakpoints.iter_mut().find(|b| b.id == bp_id && b.enabled) {
                                        bp.hit_count += 1;
                                        return Ok(DebugEvent::HwBreakpointHit { bp_id, address: bp.address });
                                    }
                                }
                            }
                        }
                    }
                }

                Ok(DebugEvent::StepComplete)
            }
            _ => {
                // Unhandled exception — acknowledge and continue
                let _ = send_exception_reply(buf, KERN_SUCCESS);
                let task = self.task_port()?;
                unsafe { task_suspend(task); }
                Ok(DebugEvent::StepComplete)
            }
        }
    }

    pub fn wait_for_event_timeout(&mut self, timeout: std::time::Duration) -> Result<DebugEvent, Box<dyn std::error::Error>> {
        if let Some(ev) = self.pending_exit.take() { return Ok(ev); }

        let rp = match self.receive_port { Some(p) => p, None => return Err("No receive port".into()); };

        let deadline = std::time::Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(std::time::Instant::now());
            let ms = (remaining.as_millis() as u32).min(100).max(1);
            match mach_msg_receive(rp, ms) {
                Ok(buf) => {
                    return self.handle_exception_event(&buf);
                }
                Err(_) => {}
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
        let rp = match self.receive_port { Some(p) => p, None => return Ok(None) };

        match mach_msg_receive(rp, 0) {
            Ok(buf) => {
                let event = self.handle_exception_event(&buf)?;
                Ok(Some(event))
            }
            Err(_) => {
                // No message — check if process is still alive
                if let Some(pid) = self.pid {
                    if unsafe { nix::libc::kill(pid, 0) } != 0 {
                        self.pid = None;
                        self.status = ProcessStatus::Dead;
                        return Ok(Some(DebugEvent::ProcessExited { pid, exit_code: -1 }));
                    }
                }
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
        let state = TraceState {
            active: true, entries: Vec::new(), start_module: None,
            start_condition_met: config.start_condition.is_none(),
            current_depth: 0, start_rip, stop_requested: false,
        };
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

    fn step_one_instruction(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        let primary = self.primary()?;
        let task = self.task_port()?;
        // Set TF
        {
            let mut state = get_x86_thread_state(primary)?;
            state.rflags |= TRAP_FLAG;
            set_x86_thread_state(primary, &state)?;
        }
        unsafe { task_resume(task); }

        let rp = self.receive_port.ok_or("No receive port")?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        loop {
            match mach_msg_receive(rp, 50) {
                Ok(buf) => {
                    if buf.len() >= std::mem::size_of::<MachExceptionRaiseMsg>() {
                        let msg = unsafe { &*(buf.as_ptr() as *const MachExceptionRaiseMsg) };
                        let exc = msg.exception;
                        let _ = send_exception_reply(&buf, KERN_SUCCESS);
                        // Suspend after reply so thread doesn't continue
                        unsafe { task_suspend(task); }
                        if exc == EXC_SINGLE_STEP || exc == EXC_BREAKPOINT {
                            // Clear TF
                            if let Ok(mut state) = std::panic::catch_unwind(|| get_x86_thread_state(primary)) {
                                state.rflags &= !TRAP_FLAG;
                                let _ = set_x86_thread_state(primary, &state);
                            }
                            return Ok(());
                        }
                    }
                }
                Err(_) => {}
            }
            if std::time::Instant::now() > deadline { return Err("step timed out".into()); }
        }
    }

    pub fn run_trace_with_config(&mut self, config: TraceConfig, progress_tx: Option<crossbeam::channel::Sender<Vec<TraceEntry>>>, status_tx: Option<crossbeam::channel::Sender<String>>) -> Result<Vec<TraceEntry>, Box<dyn std::error::Error>> {
        let pid = self.pid.ok_or("Not attached")?;
        if self.status != ProcessStatus::Paused { self.pause()?; }
        self.last_bp_hit = None;
        let mut stop_reason: Option<String> = None;
        let bitness = self.bitness.unwrap_or(64);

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
                        self.step_one_instruction()?;
                    }
                    consecutive_faults = 0;
                    continue;
                }};
            }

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
            self.step_one_instruction()?;

            if let Ok(regs) = self.registers() {
                let post_rip = regs.rip;
                if post_rip == last_fault_addr { consecutive_faults += 1; } else { consecutive_faults = 0; }
                last_fault_addr = post_rip;
                if consecutive_faults >= MAX_CONSECUTIVE_FAULTS { break; }
            }
        }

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
}
