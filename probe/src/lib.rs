// probe — injected library for the Internal debugger backend.
//
// Built as a cdylib (.so / .dll / .dylib).  When the debugger injects this
// library into the target process, the constructor opens the shared-memory
// region, installs signal handlers (Linux) / vectored exception handler
// (Windows) / Mach exception handler (macOS), and starts a heartbeat loop.
//
// The debugger polls `heartbeat` to confirm the handshake, then communicates
// exception events through the shared memory region.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

// Shared memory layout + host/probe protocol constants (single source of truth
// in the shm_abi crate: SharedMem, version, magic, bulk-I/O, control, tracer).
use shm_abi::{CTRL_CHAIN, CTRL_CONTINUE, CTRL_NONE, CTRL_STEP, DIAG_MSG_LEN, DIAG_RING_CAP, EXC_TRACE_SW_BREAKPOINT, EXC_WATCHPOINT_HIT, FAULT_RING_CAP, FAULT_STACK_WORDS, FPU_BUF_SZ, INTERNAL_VERSION, IO_BUF_SZ, IO_MAGIC, IO_OP_MMAP, IO_OP_MPROTECT_WRITE, IO_OP_MUNMAP, IO_OP_READ, IO_OP_READ_MULTI, IO_OP_TERMINATE, IO_OP_WRITE, MAPS_MAX, MAPS_PATH_BUF, MAPS_STATUS_ERROR, MAPS_STATUS_OK, MAPS_STATUS_TRUNCATED, SHM_MAGIC, SharedMem, TR_CTL_ARM, TR_CTL_CLEAR, TR_CTL_IDLE, TR_CTL_READ, TR_STAGE_DONE, TR_STAGE_ENTER, TR_STAGE_LOOP, TR_STAGE_MANIFEST, TR_STATE_BUSY, TR_STATE_FAIL, TR_STATE_IDLE, TR_STATE_OK, is_trace_sw_bp_hit, trace_sw_skip_int3};

// XSAVE header magic1/xword0 (`"SXPF"`); present at offset 512 of the signal
// frame fpstate on x86_64 and i686 alike when the kernel saved full xstate.
pub const FP_XSTATE_MAGIC1: u32 = 0x4650_5853;

// The image's own libc primitives are the single owner `image_libc`: its
// `#[no_mangle]` definitions link into this cdylib and satisfy the PLT slots
// this crate emits, so the probe never depends on a foreign libc layout.
use image_libc as _;

// Raw 6-argument i386 syscall trampoline.  The calling-convention register
// allocator cannot place esi/edi/ebp as inline-asm operands on i686, so the
// argument packing happens inside this stub (LLVM integrated assembler, Intel
// syntax): args arrive on the stack per cdecl, are loaded in syscall order
// (eax=nr, ebx=arg1 … ebp=arg6, i386 `int 0x80` convention), and the callee-
// saved registers (ebx/esi/edi/ebp) are preserved so the ABI contract holds.
// eax is returned unchanged (positive byte count, or negative errno).
#[cfg(all(target_os = "linux", target_arch = "x86"))]
core::arch::global_asm!(
  ".text\n.globl int80x6\n.type int80x6,@function\nint80x6:\n\
     push ebp\npush edi\npush esi\npush ebx\n\
     mov eax, DWORD PTR [esp+20]\n\
     mov ebx, DWORD PTR [esp+24]\n\
     mov ecx, DWORD PTR [esp+28]\n\
     mov edx, DWORD PTR [esp+32]\n\
     mov esi, DWORD PTR [esp+36]\n\
     mov edi, DWORD PTR [esp+40]\n\
     mov ebp, DWORD PTR [esp+44]\n\
     int 0x80\n\
     pop ebx\npop esi\npop edi\npop ebp\n\
     ret\n"
);
#[cfg(all(target_os = "linux", target_arch = "x86"))]
unsafe extern "C" {
  fn int80x6(nr: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, a6: u32) -> i32;
}

// i386 park inside the thread's claimed alternate-stack window.  cdecl args:
// slot_base=[esp+8] (window base in ALTSTACK_POOL), pc=[esp+12] (&park_control),
// dlo=[esp+16], dhi=[esp+20] (64-bit absolute monotonic deadline in ns).
// ESP is swapped to slot_base+0x8000 (mid-window).  The kernel and signal
// handlers only ever write BELOW the current ESP, so the band at
// slot_base+0x8000..0x8050 (old ESP + callee-saved regs, plus the loop's temp
// timespecs) is never clobbered by a nested frame.  The park must NOT sit near
// the window top: a re-poke frame for a thread that already claimed its slot is
// built by the kernel at the TOP of the window (SS_ONSTACK), and a band at
// `slot_base+0xFF00` would write into that frame's fpstate/magic tail, making
// `rt_sigreturn` reject it (SIGILL at trampoline+7).  Works for ANY signal,
// SA_ONSTACK or not.
//
// Park loop (self-draining, no futex): on every iteration re-read the
// `park_control` word — if it is 0 the debugger resumed, exit immediately.  If
// the 60 s absolute deadline has passed (raw CLOCK_MONOTONIC), exit too, so a
// wedged/dead host can never freeze the target forever.  Otherwise sleep 50 ms
// via absolute-deadline `clock_nanosleep` (CLOCK_MONOTONIC, TIMER_ABSTIME) so a
// nested signal can never lose the remainder of the sleep.  No signal delivery
// is required to unpark: the word is re-checked at ≤50 ms granularity, so
// resume drains every park level without a single wake poke.
#[cfg(all(target_os = "linux", target_arch = "x86"))]
core::arch::global_asm!(
  ".text\n.globl park_on_window_asm\n.type park_on_window_asm,@function\npark_on_window_asm:\n\
     push ebp\nmov ebp, esp\n\
     mov eax, DWORD PTR [ebp+8]\nadd eax, 0x8000\n\
     mov edx, esp\nmov esp, eax\n\
     mov DWORD PTR [esp+0x40], edx\n\
     mov DWORD PTR [esp+0x44], ebx\n\
     mov DWORD PTR [esp+0x48], esi\n\
     mov DWORD PTR [esp+0x4C], edi\n\
     mov ebx, DWORD PTR [ebp+12]\n\
     mov esi, DWORD PTR [ebp+16]\n\
     mov edi, DWORD PTR [ebp+20]\n\
     mov DWORD PTR [esp+0x10], esi\n\
     mov DWORD PTR [esp+0x14], edi\n\
     1:\n\
     mov eax, DWORD PTR [ebx]\ntest eax, eax\njz 5f\n\
     mov eax, 265\nmov ebx, 1\nlea ecx, [esp+0x08]\nint 0x80\n\
     mov ebx, DWORD PTR [ebp+12]\n\
     mov eax, DWORD PTR [esp+0x08]\nmov ecx, 1000000000\nmul ecx\n\
     add eax, DWORD PTR [esp+0x0C]\nadc edx, 0\n\
     mov esi, DWORD PTR [esp+0x10]\nmov edi, DWORD PTR [esp+0x14]\n\
     cmp edx, edi\nja 5f\njb 2f\n\
     cmp eax, esi\njae 5f\n\
     2:\n\
     mov eax, DWORD PTR [esp+0x0C]\n\
     add eax, 50000000\n\
     mov ecx, 1000000000\n\
     xor edx, edx\n\
     div ecx\n\
     add eax, DWORD PTR [esp+0x08]\n\
     mov DWORD PTR [esp+0x00], eax\n\
     mov DWORD PTR [esp+0x04], edx\n\
     mov eax, 267\nmov ebx, 1\nmov ecx, 1\nlea edx, [esp+0x00]\nxor esi, esi\nint 0x80\n\
     mov ebx, DWORD PTR [ebp+12]\n\
     jmp 1b\n\
     5:\n\
     mov eax, DWORD PTR [esp+0x44]\nmov ebx, eax\n\
     mov eax, DWORD PTR [esp+0x48]\nmov esi, eax\n\
     mov eax, DWORD PTR [esp+0x4C]\nmov edi, eax\n\
     mov eax, DWORD PTR [esp+0x40]\nmov esp, eax\n\
     pop ebp\nret\n"
);

// x86_64 park inside the thread's claimed alternate-stack window (SysV ABI
// twin of the i386 `park_on_window_asm`).  Args: rdi=slot_base, rsi=pc,
// rdx=dlo, rcx=dhi.  RSP is swapped to slot_base+0x8000 (mid-window); the
// saved-register band at [rsp+0x40..0x50], the deadline slot at [rsp+0x20],
// the clock_gettime scratch at [rsp+0x10..0x20] and the sleep deadline at
// [rsp+0x00..0x10] all sit ABOVE rsp, so a nested signal frame — which the
// kernel builds BELOW the current stack pointer — never clobbers them.  The
// park must NOT sit near the window top: a re-poke frame for a thread that
// already claimed its slot is built by the kernel at the TOP of the window
// (SA_ONSTACK), and a band at `slot_base+0xFF00` would write into that
// frame's fpstate/magic tail, making `rt_sigreturn` reject it (SIGILL at
// trampoline+7).  Same self-draining loop as i386 via libc clock shims
// (absolute TIMER_ABSTIME deadline); the 60 s deadline is persisted at
// [rsp+0x20..0x30] because libc calls clobber caller-saved registers, and
// rbx holds the `park_control` pointer.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
core::arch::global_asm!(
  ".text\n.globl park_on_window_asm\n.type park_on_window_asm,@function\npark_on_window_asm:\n\
     mov rax, rsp\n\
     mov r8, rdx\n\
     mov r9, rcx\n\
     lea rcx, [rdi + 0x8000]\n\
     mov [rcx + 0x40], rax\n\
     mov [rcx + 0x48], rbx\n\
     mov qword ptr [rcx + 0x20], r8\n\
     mov qword ptr [rcx + 0x28], r9\n\
     mov rbx, rsi\n\
     mov rsp, rcx\n\
     1:\n\
     mov eax, DWORD PTR [rbx]\ntest eax, eax\njz 5f\n\
     mov edi, 1\n\
     lea rsi, [rsp + 0x10]\n\
     call clock_gettime@PLT\n\
     mov rax, qword ptr [rsp + 0x10]\nimul rax, rax, 1000000000\n\
     add rax, qword ptr [rsp + 0x18]\n\
     mov r10, qword ptr [rsp + 0x20]\n\
     mov r9, qword ptr [rsp + 0x28]\n\
     shl r9, 32\nor r9, r10\n\
     cmp rax, r9\njae 5f\n\
     2:\n\
     add rax, 50000000\n\
     xor edx, edx\n\
     mov rcx, 1000000000\n\
     div rcx\n\
     mov qword ptr [rsp + 0x00], rax\n\
     mov qword ptr [rsp + 0x08], rdx\n\
     mov edi, 1\n\
     mov esi, 1\n\
     lea rdx, [rsp + 0x00]\n\
     xor ecx, ecx\n\
     call clock_nanosleep@PLT\n\
     jmp 1b\n\
     5:\n\
     mov rcx, rsp\nmov rsp, [rcx + 0x40]\n\
     mov rbx, [rcx + 0x48]\n\
     ret\n"
);
#[cfg(all(target_os = "linux", target_arch = "x86"))]
unsafe extern "C" {
  fn park_on_window_asm(slot_base: u32, pc: u32, dlo: u32, dhi: u32);
}
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
unsafe extern "C" {
  fn park_on_window_asm(slot_base: u64, pc: u64, dlo: u64, dhi: u64);
}

// i386 `___tls_get_addr` accessor shim.  std's panic machinery
// (`panic_count::increase`) touches the `LOCAL_PANIC_COUNT` thread-local with
// no fast path available, which lowers to `call ___tls_get_addr@plt`.  The
// injector routes that GOT slot to THIS stub because (a) the x86_64 host's
// dlsym cannot resolve the i386-only name `___tls_get_addr`, and even a valid
// copy would read a DTV the raw-clone service thread never had.  Per the i386
// GD ABI the caller puts the `tls_index*` in `%eax` ({ti_module, ti_offset});
// the stub ignores the module, and returns a deterministic zeroed 8-byte slot
// from `PROBE_TLS_ARENA` keyed by `ti_offset & 0x3ff` (never written, so each
// Cell starts as count=0/in_panic_hook=false and a real panic can reach the
// SHM-recording hook instead of jumping through a null GOT slot).  The arena is
// reached via `probe_tls_arena@GOT(%ebx)` — a linker-resolved GOT32 reference;
// i386 GD call sites always carry ebx = GOT base, and no text relocation is
// produced (lld rejects R_386_32 text relocs in shared objects).
#[cfg(all(target_os = "linux", target_arch = "x86"))]
#[unsafe(no_mangle)]
pub static mut PROBE_TLS_ARENA: [u8; 8192] = [0; 8192];

#[cfg(all(target_os = "linux", target_arch = "x86"))]
core::arch::global_asm!(
  ".text\n.p2align 2\n\
.globl probe_tls_get_addr\n.type probe_tls_get_addr,@function\n\
probe_tls_get_addr:\n\
     mov ecx, dword ptr [eax + 4]\n\
     and ecx, 0x3ff\n\
     shl ecx, 3\n\
     mov eax, dword ptr [ebx + PROBE_TLS_ARENA@GOT]\n\
     add eax, ecx\n\
     ret\n\
.size probe_tls_get_addr, .-probe_tls_get_addr\n"
);

// Offset of u_debugreg within `struct user` (PTRACE_POKEUSER offset) — the
// per-arch debug register array.
//  - x86_64 struct user.u_debugreg is `u64[8]`: stride 8, DR7 @ +56.
//  - i386  struct user.u_debugreg is  `int[8]`: stride 4, DR7 @ +28.
//   (i386 struct user is only 284 bytes; using the x86 stride-8/DR7=+56 layout
//    there would poke DR7 at offset 308, past the struct, and PTRACE_POKEUSER
//    rejects it with EIO — errno 5.)
#[cfg(target_arch = "x86_64")]
const U_DEBUGREG: u64 = 848;
#[cfg(target_arch = "x86")]
const U_DEBUGREG: u64 = 252;
#[cfg(target_arch = "x86_64")]
const U_DR_STEP: u64 = 8;
#[cfg(target_arch = "x86")]
const U_DR_STEP: u64 = 4;
#[cfg(target_arch = "x86_64")]
const U_DR7_OFF: u64 = 56;
#[cfg(target_arch = "x86")]
const U_DR7_OFF: u64 = 28;

/// Offset of old_handlers within SharedMem.
/// 6 slots × 128 bytes each (kernel struct sigaction ~24 bytes, padded to 128).
/// Slot 5 (SIGUSR1) is reserved for ABI stability and never written — we no
/// longer install over Wine's SIGUSR1 handler.
const OLD_HANDLERS_OFFSET: usize = 5248;

// Exception codes
const EXC_NONE: u32 = 0;
const EXC_BREAKPOINT: u32 = 0xCE00_0000;
const EXC_ACCESS_VIOLATION: u32 = 0xCE00_0002;
// Init-phase capture (debugger_ready == 0).  Internal bookkeeping: the init
// thread's terminating INT3 and any Wine int3 during the attach window are
// captured with this code so the debugger can suppress them (they are not
// user-facing stops) while still doing the rip+1 skip.
const EXC_INIT: u32 = 0xCE00_0003;
const EXC_ILLEGAL_INSTRUCTION: u32 = 0xCE00_0004;
const EXC_DIVIDE_BY_ZERO: u32 = 0xCE00_0005;

const RFLAGS_TF: u64 = 0x100;
const RFLAGS_RF: u64 = 0x1_0000;

#[inline]
fn continue_rflags(si_code: i32, rflags: u64) -> u64 {
  let mut flags = rflags & !RFLAGS_TF;
  if si_code == libc::TRAP_HWBKPT {
    flags |= RFLAGS_RF;
  }
  flags
}

static ALIVE: AtomicBool = AtomicBool::new(true);

#[unsafe(no_mangle)]
static mut SHM_PTR: Option<*mut SharedMem> = None;

// Test-only: disarm the panic hook's `exit_group` so a test can drive the
// recording path through `catch_unwind` instead of terminating the process.
#[cfg(test)]
static TEST_PANIC_NO_EXIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// ── Linux implementation ─────────────────────────────────────────────────

#[cfg(target_os = "linux")]
pub(crate) mod platform {
  use super::*;

  #[inline]
  fn trace_sw_bp_addr(shared: &SharedMem) -> u64 {
    ((shared.trace_sw_bp_addr_hi as u64) << 32) | shared.trace_sw_bp_addr_lo as u64
  }

  #[inline]
  unsafe fn write_trace_sw_bp_byte(shared: &mut SharedMem, addr: u64, byte: u8) -> i32 {
    shared.io_data[0] = byte;
    unsafe { mprotect_write(shared, addr as usize, 1) }
  }

  // ── Architecture-specific register index mapping ──
  // Maps logical register names (used by the debugger) to the correct
  // gregs array index for each architecture.
  #[cfg(target_arch = "x86_64")]
  mod arch_regs {
    pub const REG_RAX: usize = libc::REG_RAX as usize;
    pub const REG_RBX: usize = libc::REG_RBX as usize;
    pub const REG_RCX: usize = libc::REG_RCX as usize;
    pub const REG_RDX: usize = libc::REG_RDX as usize;
    pub const REG_RSI: usize = libc::REG_RSI as usize;
    pub const REG_RDI: usize = libc::REG_RDI as usize;
    pub const REG_RBP: usize = libc::REG_RBP as usize;
    pub const REG_RSP: usize = libc::REG_RSP as usize;
    pub const REG_R8: usize = libc::REG_R8 as usize;
    pub const REG_R9: usize = libc::REG_R9 as usize;
    pub const REG_R10: usize = libc::REG_R10 as usize;
    pub const REG_R11: usize = libc::REG_R11 as usize;
    pub const REG_R12: usize = libc::REG_R12 as usize;
    pub const REG_R13: usize = libc::REG_R13 as usize;
    pub const REG_R14: usize = libc::REG_R14 as usize;
    pub const REG_R15: usize = libc::REG_R15 as usize;
    pub const REG_RIP: usize = libc::REG_RIP as usize;
    pub const REG_EFL: usize = libc::REG_EFL as usize;
    pub const HASExtendedRegs: bool = true;

    #[inline]
    pub unsafe fn reg_val(p: *const libc::greg_t) -> u64 { unsafe { *p as u64 } }

    #[inline]
    pub unsafe fn set_reg(p: *const libc::greg_t, v: u64) {
      unsafe {
        *(p as *mut u64) = v;
      }
    }

    #[inline]
    pub unsafe fn fpstate_ptr(uctx: *const libc::ucontext_t) -> *const u8 { unsafe { (*uctx).uc_mcontext.fpregs as *const u8 } }
  }

  #[cfg(target_arch = "x86")]
  mod arch_regs {
    // i386 gregs layout — only general-purpose + EIP + EFLAGS
    pub const REG_RAX: usize = libc::REG_EAX as usize;
    pub const REG_RBX: usize = libc::REG_EBX as usize;
    pub const REG_RCX: usize = libc::REG_ECX as usize;
    pub const REG_RDX: usize = libc::REG_EDX as usize;
    pub const REG_RSI: usize = libc::REG_ESI as usize;
    pub const REG_RDI: usize = libc::REG_EDI as usize;
    pub const REG_RBP: usize = libc::REG_EBP as usize;
    pub const REG_RSP: usize = libc::REG_ESP as usize;
    // R8–R15 do not exist on i386; capture_context zeros them.
    pub const REG_R8: usize = 0;
    pub const REG_R9: usize = 0;
    pub const REG_R10: usize = 0;
    pub const REG_R11: usize = 0;
    pub const REG_R12: usize = 0;
    pub const REG_R13: usize = 0;
    pub const REG_R14: usize = 0;
    pub const REG_R15: usize = 0;
    pub const REG_RIP: usize = libc::REG_EIP as usize;
    pub const REG_EFL: usize = libc::REG_EFL as usize;
    pub const HASExtendedRegs: bool = false;

    // i386 gregs are signed 32-bit (`greg_t = c_int`); naive `as u64` would
    // sign-extend negative EIP/ESP etc., producing 0xFFFF_FFFF_xxxxxxxx
    // pseudo-addresses in the debugger's 64-bit view. Zero-extend instead.
    #[inline]
    pub unsafe fn reg_val(p: *const libc::greg_t) -> u64 { unsafe { (*p as u32) as u64 } }

    #[inline]
    pub unsafe fn set_reg(p: *const libc::greg_t, v: u64) {
      // Write back into the 4-byte greg slot (an 8-byte write would
      // clobber the adjacent slot — e.g. CS when patching EIP).
      unsafe {
        *(p as *mut u32) = v as u32;
      }
    }

    #[inline]
    pub unsafe fn fpstate_ptr(uctx: *const libc::ucontext_t) -> *const u8 { unsafe { (*uctx).uc_mcontext.fpregs as *const u8 } }
  }

  unsafe fn restore_trace_sw_bp(shared: &mut SharedMem, addr: u64, original: u8, ctrl: u32) -> bool {
    shared.trace_sw_bp_addr_lo = addr as u32;
    shared.trace_sw_bp_addr_hi = (addr >> 32) as u32;
    shared.trace_sw_bp_original = original as u32;
    shared.trace_sw_bp_install = 0;
    shared.trace_sw_bp_restore = 0;
    shared.trace_sw_bp_active = 0;
    let r = unsafe { write_trace_sw_bp_byte(shared, addr, original) };
    if r == 1 {
      unsafe { siglog_swbp(b"hit-restore", addr, addr, original, ctrl) };
      true
    } else {
      siglog(b"[mrm] swbp restore failed\n");
      false
    }
  }

  unsafe fn apply_trace_sw_bp(shared: &mut SharedMem, ctrl: u32) {
    let bp_addr = trace_sw_bp_addr(shared);
    if shared.trace_sw_bp_install != 0 {
      let r = unsafe { write_trace_sw_bp_byte(shared, bp_addr, 0xCC) };
      shared.trace_sw_bp_install = 0;
      if r == 1 {
        shared.trace_sw_bp_active = 1;
        unsafe { siglog_swbp(b"install", bp_addr, bp_addr, shared.trace_sw_bp_original as u8, ctrl) };
      } else {
        siglog(b"[mrm] swbp install failed\n");
      }
    } else if shared.trace_sw_bp_restore != 0 {
      let orig = shared.trace_sw_bp_original as u8;
      let r = unsafe { write_trace_sw_bp_byte(shared, bp_addr, orig) };
      shared.trace_sw_bp_restore = 0;
      if r == 1 {
        shared.trace_sw_bp_active = 0;
        unsafe { siglog_swbp(b"restore", bp_addr, bp_addr, orig, ctrl) };
      } else {
        siglog(b"[mrm] swbp restore failed\n");
      }
    }
  }

  #[ctor::ctor]
  fn __muramasa_ctor() {
    // The probe's library constructor starts the target-side machinery.
    // When the probe is linked into a host-side binary (tests/tools), that
    // must not happen — gate it behind an explicit env opt-in so only the
    // in-target cdylib path (never sets the var) auto-starts.
    #[cfg(target_os = "linux")]
    {
      let no_ctor = std::env::var("PROBE_CTOR_SKIP").map(|v| v == "1").unwrap_or(false);
      if no_ctor {
        return;
      }
    }
    // Any Rust panic that reaches std's default path on the TLS-less probe
    // threads would read the uninitialized `HOOK` static (manual mapping
    // never runs std's constructor) and jump to EIP 0 with no trace.  Grab
    // the panic instead: record location + message into SHM, then terminate
    // the whole target via raw exit_group.
    std::panic::set_hook(Box::new(capture_panic));
    unsafe {
      libc::pthread_create(std::ptr::null_mut(), std::ptr::null(), muramasa_entry, std::ptr::null_mut());
    }
  }

  /// Tiny fixed-buffer fmt sink (no alloc, no TLS) — safe on the service
  /// thread.  Truncation surfaces as Err, which `core::fmt::write` tolerates.
  struct FmtSink {
    buf: [u8; 192],
    len: usize,
  }
  impl core::fmt::Write for FmtSink {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
      let free = self.buf.len().saturating_sub(self.len);
      let n = s.len().min(free);
      self.buf[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
      self.len += n;
      if n < s.len() { Err(core::fmt::Error) } else { Ok(()) }
    }
  }

  /// Global panic hook: capture file:line + message into the SHM panic
  /// record, echo to stderr, then raw-exit the whole target so the host sees
  /// the death and reads the record back from its own SHM mapping.
  ///
  /// Test builds may disarm the exit (see `TEST_PANIC_NO_EXIT`) so the
  /// recording logic is exercisable via `catch_unwind`.
  pub(crate) fn capture_panic(info: &std::panic::PanicInfo<'_>) {
    let loc = info.location();
    let line = loc.map(|l| l.line()).unwrap_or(0);
    // file + ":" + line + ": " + message into one 192-byte message field
    // (message-only fallback keeps the sitet in view even if path is huge).
    let mut sink = FmtSink { buf: [0u8; 192], len: 0 };
    // Display includes the formatted message (payload_as_str covers 2021+
    // format-payload panics, i.e. bounds checks etc.); truncation is fine.
    let _ = core::fmt::write(&mut sink, format_args!("{}", info));
    let msg_len = sink.len;
    if let Some(p) = unsafe { SHM_PTR } {
      let sh = unsafe { &mut *p };
      sh.panic_path.fill(0);
      if let Some(l) = loc {
        let f = l.file();
        let fb = f.as_bytes();
        let n = fb.len().min(sh.panic_path.len() - 1);
        sh.panic_path[..n].copy_from_slice(&fb[..n]);
      }
      sh.panic_msg.fill(0);
      let n = msg_len.min(sh.panic_msg.len() - 1);
      sh.panic_msg[..n].copy_from_slice(&sink.buf[..n]);
      sh.panic_line = line as u32;
      sh.panic_has = 1;
    }
    let _ = unsafe { svc_write(b"[probe] PANIC: ") };
    if let Some(l) = loc {
      let _ = unsafe { svc_write(l.file().as_bytes()) };
      let _ = unsafe { svc_write(b":") };
    }
    let _ = unsafe { svc_dbg_hex(b"line", line as u64) };
    let _ = unsafe { svc_write(b" msg=") };
    let _ = unsafe { svc_write(&sink.buf[..msg_len]) };
    let _ = unsafe { svc_write(b"\n") };
    #[cfg(test)]
    {
      if crate::TEST_PANIC_NO_EXIT.load(Ordering::Relaxed) {
        return;
      }
    }
    // exit_group the whole target; the SHM (host-mapped) survives and the
    // host reads panic_has + msg on target death.
    #[cfg(target_arch = "x86_64")]
    unsafe {
      let _ = raw_syscall4(231 /* SYS_exit_group */, 137, 0, 0, 0);
    }
    #[cfg(target_arch = "x86")]
    unsafe {
      let _ = int80x6(252 /* SYS_exit_group */, 137, 0, 0, 0, 0, 0);
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
      std::hint::unreachable_unchecked();
    }
    #[cfg(target_arch = "x86")]
    unsafe {
      std::hint::unreachable_unchecked();
    }
  }

  extern "C" fn muramasa_entry(_: *mut libc::c_void) -> *mut libc::c_void {
    init_linux();
    std::ptr::null_mut()
  }

  fn init_linux() {
    // NOTE: In the manual_map path, this function is NEVER called.
    // The shellcode handles all initialization (old handler save, signal
    // handler install, heartbeat=1) via raw rt_sigaction syscalls.
    // This path only runs when the library is loaded via dlopen.
    eprintln!("[probe] init_linux() called (dlopen path)");

    let shared = if let Some(p) = unsafe { SHM_PTR } {
      // SHM_PTR set by injector during manual mapping
      unsafe { &mut *p }
    } else {
      // Fallback: POSIX shm_open (dlopen path)
      let pid = unsafe { libc::getpid() };
      let shm_name = format!("/internal_shm_{}\0", pid);
      let fd = unsafe { libc::shm_open(shm_name.as_ptr() as *const _, libc::O_RDWR, 0o600) };
      if fd < 0 {
        eprintln!("[probe] shm_open failed: {}", std::io::Error::last_os_error());
        return;
      }
      let ptr = unsafe { libc::mmap(std::ptr::null_mut(), SharedMem::SHM_SIZE, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
      if ptr == libc::MAP_FAILED {
        eprintln!("[probe] mmap failed: {}", std::io::Error::last_os_error());
        unsafe { libc::close(fd) };
        return;
      }
      let s = unsafe { &mut *(ptr as *mut SharedMem) };
      if !s.is_valid() {
        eprintln!("[probe] invalid shared memory (magic={:#x}, version={:#x})", s.magic, s.version);
        unsafe {
          libc::munmap(ptr, SharedMem::SHM_SIZE);
          libc::close(fd);
        }
        return;
      }
      unsafe { SHM_PTR = Some(ptr as *mut SharedMem) }
      s
    };

    shared.process_id = unsafe { libc::getpid() } as u32;
    install_signal_handlers();
    heartbeat_loop(shared);

    unsafe {
      SHM_PTR = None;
    }
  }

  fn heartbeat_loop(shared: &mut SharedMem) {
    shared.heartbeat.store(1, Ordering::Release);

    while ALIVE.load(Ordering::Acquire) && shared.alive.load(Ordering::Acquire) {
      let hb = shared.heartbeat.load(Ordering::Relaxed);
      shared.heartbeat.store(hb.wrapping_add(1), Ordering::Release);
      std::thread::sleep(std::time::Duration::from_millis(200));
    }

    restore_signal_handlers(shared);
    shared.heartbeat.store(0, Ordering::Release);
  }

  /// Install our handler for the signals the debugger wants to intercept.
  ///
  /// NOTE: SIGUSR1 is deliberately NOT in this list. Wine's ntdll uses
  /// SIGUSR1 internally for thread control (its thread-stop path, incl.
  /// threads inside __wine_syscall_dispatcher); hijacking it broke Wine and
  /// killed the process on pause. Pausing a target is done cooperatively
  /// (park_control + in-target SIGIO pokes), so we never need to own
  /// SIGUSR1. The old_handlers buffer keeps its SIGUSR1 slot (ABI stability)
  /// but it is never touched.
  fn install_signal_handlers() {
    unsafe {
      let mut sa: libc::sigaction = std::mem::zeroed();
      sa.sa_sigaction = signal_handler as *const () as usize;
      sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART | libc::SA_ONSTACK;
      libc::sigemptyset(&mut sa.sa_mask);

      libc::sigaction(libc::SIGTRAP, &sa, std::ptr::null_mut());
      libc::sigaction(libc::SIGSEGV, &sa, std::ptr::null_mut());
      libc::sigaction(libc::SIGBUS, &sa, std::ptr::null_mut());
      libc::sigaction(libc::SIGILL, &sa, std::ptr::null_mut());
      libc::sigaction(libc::SIGFPE, &sa, std::ptr::null_mut());
      // SIGIO: bulk I/O request service (see service_bulk_io).
      libc::sigaction(libc::SIGIO, &sa, std::ptr::null_mut());
    }
  }

  fn restore_signal_handlers(shared: &SharedMem) {
    unsafe {
      // Our own handlers to restore. SIGUSR1 is intentionally excluded —
      // we never install over Wine's, so there is nothing of ours to
      // restore for it. SIGIO is index 5 (the reserved slot).
      let signals: [libc::c_int; 6] = [libc::SIGTRAP, libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE, libc::SIGIO];
      for (idx, &sig) in signals.iter().enumerate() {
        // Read from kernel-format saved data (NOT glibc struct sigaction)
        let base = shared.old_handlers.as_ptr().add(idx * 128);
        // On i386 kernel sigaction: handler@0 (4 bytes), flags@4 (4 bytes)
        // On x86_64 kernel sigaction: handler@0 (8 bytes), flags@8 (8 bytes)
        #[cfg(target_arch = "x86_64")]
        let handler_fn = *(base as *const usize);
        #[cfg(target_arch = "x86_64")]
        let old_flags = *(base.add(8) as *const usize) as libc::c_int;
        #[cfg(target_arch = "x86")]
        let handler_fn = *(base as *const u32) as usize;
        #[cfg(target_arch = "x86")]
        let old_flags = *(base.add(4) as *const u32) as libc::c_int;

        // Reconstruct a proper libc::sigaction from kernel-format data
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = handler_fn;
        sa.sa_flags = old_flags;
        libc::sigemptyset(&mut sa.sa_mask);

        libc::sigaction(sig, &sa, std::ptr::null_mut());
      }
    }
  }

  /// Map a signal number to its index in the old_handlers array.
  /// Must match the order used by build_init_shellcode.
  fn signal_index(sig: libc::c_int) -> isize {
    match sig {
      libc::SIGTRAP => 0,
      libc::SIGSEGV => 1,
      libc::SIGBUS => 2,
      libc::SIGILL => 3,
      libc::SIGFPE => 4,
      // SIGUSR1: not ours (see install_signal_handlers) — -1 = no chain.
      _ => -1,
    }
  }

  /// Trace-file fd, opened lazily on the first log line from signal-handler
  /// context.  The wrapped target leaves stderr as a readerless pipe (observed:
  /// a `pipe:[…]` with no read ends), so `[mrm]` diagnostics would be lost.
  /// Every diagnostic line is therefore ALSO appended to the host's own
  /// state dir.  open/write/close are POSIX async-signal-safe; the open uses
  /// a raw syscall so it is safe even if the first logger is the TLS-less
  /// service thread.
  static TRACE_FD: core::sync::atomic::AtomicI32 = core::sync::atomic::AtomicI32::new(-1);
  static TRACE_PATH: [u8; 24] = *b"/tmp/muramasa/probe.log\0";

  unsafe fn trace_fd() -> i32 {
    let cur = TRACE_FD.load(core::sync::atomic::Ordering::Relaxed);
    if cur >= 0 {
      return cur;
    }
    let path = TRACE_PATH.as_ptr() as usize;
    // O_WRONLY | O_CREAT | O_APPEND
    const FLAGS: usize = 0x1 | 0x40 | 0x400;
    #[cfg(target_arch = "x86_64")]
    let fd = raw_syscall4(libc::SYS_open as u64, path as u64, FLAGS as u64, 0o600, 0) as i32;
    #[cfg(target_arch = "x86")]
    let fd = raw_syscall4(libc::SYS_open as u32, path as u32, FLAGS as u32, 0o600u32, 0);
    if fd < 0 {
      return -1;
    }
    if TRACE_FD.compare_exchange(-1, fd, core::sync::atomic::Ordering::Relaxed, core::sync::atomic::Ordering::Relaxed).is_err() {
      // Another thread won the slot; keep theirs, close ours.
      #[cfg(target_arch = "x86_64")]
      unsafe {
        raw_syscall4(libc::SYS_close as u64, fd as u64, 0, 0, 0)
      };
      #[cfg(target_arch = "x86")]
      unsafe {
        raw_syscall4(libc::SYS_close as u32, fd as u32, 0, 0, 0)
      };
      return TRACE_FD.load(core::sync::atomic::Ordering::Relaxed);
    }
    fd
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(always)]
  unsafe fn diag_tid() -> u32 {
    proc_thread_self_tid()
  }

  #[cfg(target_arch = "x86")]
  #[inline(always)]
  unsafe fn diag_tid() -> u32 {
    raw_syscall4(224 /* SYS_gettid32 */, 0, 0, 0, 0) as u32
  }

  #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
  #[inline(always)]
  unsafe fn diag_tid() -> u32 {
    0
  }

  unsafe fn ring_diag(msg: &[u8]) -> bool {
    let Some(p) = (unsafe { SHM_PTR }) else { return false };
    let shared = unsafe { &*p };
    if shared.magic != SHM_MAGIC || shared.version < INTERNAL_VERSION {
      return false;
    }
    if msg.is_empty() {
      return true;
    }
    let tid = unsafe { diag_tid() };
    let mut off = 0usize;
    let mut wrote = false;
    while off < msg.len() {
      let mut prod = shared.diag_prod.load(Ordering::Relaxed);
      let seq = loop {
        let cons = shared.diag_cons.load(Ordering::Acquire);
        if prod.wrapping_sub(cons) >= DIAG_RING_CAP as u32 {
          return wrote;
        }
        match shared.diag_prod.compare_exchange_weak(prod, prod.wrapping_add(1), Ordering::AcqRel, Ordering::Relaxed) {
          Ok(_) => break prod.wrapping_add(1),
          Err(cur) => prod = cur,
        }
      };
      let idx = (seq.wrapping_sub(1) as usize) & (DIAG_RING_CAP - 1);
      let entry = unsafe { &mut *core::ptr::addr_of_mut!((*p).diag_entries[idx]) };
      entry.seq.store(0, Ordering::Relaxed);
      let n = core::cmp::min(msg.len() - off, DIAG_MSG_LEN);
      entry.msg[..n].copy_from_slice(&msg[off..off + n]);
      entry.tid = tid;
      entry.len = n as u32;
      entry.seq.store(seq, Ordering::Release);
      off += n;
      wrote = true;
    }
    wrote
  }

  /// Whether the 4 KiB page containing `addr` is mapped.
  ///
  /// Async-signal-safe by construction: one raw `mincore(2)`, which takes no
  /// locks, allocates nothing, and answers `ENOMEM` for an unmapped page rather
  /// than faulting.  It is the cheapest sound way to ask the question from
  /// inside a signal handler, where there is no room for a `/proc/self/maps`
  /// read.
  #[inline(never)]
  unsafe fn page_is_mapped(addr: usize) -> bool {
    let page = addr & !0xFFF;
    let mut residency = 0u8;
    // SAFETY: `mincore` writes exactly one byte to `residency` and reads nothing.
    // An address at or above the user ceiling comes back ENOMEM like any other
    // unmapped page, which is the answer we want.
    unsafe { libc::syscall(libc::SYS_mincore, page, 0x1000usize, core::ptr::addr_of_mut!(residency)) == 0 }
  }

  /// Hex dump of up to 15 instruction bytes at `ip`, clamped to the
  /// containing 4 KiB page.  Rendered as " xx" pairs.
  ///
  /// The clamp is not enough on its own: the page is mapped *because the CPU
  /// was executing there*, which is not the same as it being mapped when this
  /// runs.  A fatal-signal handler is routinely asked about a `rip` that is the
  /// very address the instruction fetch faulted on, and reading there faults a
  /// second time -- which replaces the crash this exists to describe with a
  /// crash whose own backtrace says nothing.  So the page is checked, and an
  /// unreadable one is reported as " ??" instead.
  #[inline(never)]
  unsafe fn insn_bytes(buf: &mut [u8; 48], ip: usize) -> usize {
    if !page_is_mapped(ip) {
      buf[..3].copy_from_slice(b" ??");
      return 3;
    }
    let page_rem = 0x1000usize.wrapping_sub(ip & 0xFFF);
    let n = if page_rem < 15 { page_rem } else { 15 };
    let hex = b"0123456789abcdef";
    let mut pos = 0usize;
    let mut i = 0usize;
    while i < n {
      if pos + 3 > buf.len() {
        break;
      }
      let v = unsafe { core::ptr::read_volatile((ip + i) as *const u8) };
      buf[pos] = b' ';
      buf[pos + 1] = hex[(v >> 4) as usize];
      buf[pos + 2] = hex[(v & 0xF) as usize];
      pos += 3;
      i += 1;
    }
    pos
  }

  /// Async-signal-safe diagnostic logging via raw write(2) to stderr and the
  /// trace file.  Only use from signal handler context. Uses a stack buffer
  /// to avoid heap.
  unsafe fn siglog(msg: &[u8]) {
    if unsafe { ring_diag(msg) } {
      return;
    }
    // The trace file is written FIRST so a line always survives even when the
    // stderr write below cannot be made.  Historically the order was
    // stderr-then-trace, and under Lutris the wrapped target's stderr is a
    // readerless pipe: a plain write(2) to a pipe whose read end is gone
    // raises SIGPIPE, whose default action terminates the process without
    // ever re-entering our handler — the exact `fault_recorded=0`,
    // `process_alive=false` death observed at the end of a successful
    // 32-bit attach (all counters frozen mid-selftest, probe.log never even
    // opened because the dying stderr write preceded it).
    let fd = unsafe { trace_fd() };
    if fd >= 0 {
      unsafe {
        libc::write(fd, msg.as_ptr() as *const libc::c_void, msg.len());
      }
    }
    // Guard the stderr write: a pipe whose read end is closed reports POLLERR
    // (a full-but-open pipe just lacks POLLOUT).  Writing either way would
    // raise SIGPIPE (=> process kill), so skip when not safely writable.
    // `poll` with a zero timeout is asynchronous-signal-safe and takes no
    // locks.  The window between poll and write is a tiny race that only
    // matters if the console closes in that exact instant.
    let mut pfd = libc::pollfd {
      fd: 2,
      events: libc::POLLOUT,
      revents: 0,
    };
    let writable = unsafe { libc::poll(&mut pfd, 1, 0) } > 0
      && pfd.revents & (libc::POLLERR | libc::POLLNVAL) == 0;
    if writable {
      unsafe {
        libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len());
      }
    }
  }

  /// Write a hex number to a buffer. Returns the number of bytes written.
  fn hex_write(buf: &mut [u8; 20], val: usize) -> usize {
    let hex = b"0123456789abcdef";
    let mut tmp = [0u8; 16];
    let mut n = 0;
    let mut v = val;
    if v == 0 {
      tmp[n] = b'0';
      n += 1;
    } else {
      while v > 0 {
        tmp[n] = hex[(v & 0xF) as usize];
        n += 1;
        v >>= 4;
      }
    }
    let mut i = 0;
    while i < n {
      buf[i] = tmp[n - 1 - i];
      i += 1;
    }
    i
  }

  /// Write a decimal number to a buffer. Returns the number of bytes written.
  fn dec_write(buf: &mut [u8; 20], val: u32) -> usize {
    let mut tmp = [0u8; 12];
    let mut n = 0;
    let mut v = val;
    if v == 0 {
      tmp[n] = b'0';
      n += 1;
    } else {
      while v > 0 {
        tmp[n] = b'0' + (v % 10) as u8;
        n += 1;
        v /= 10;
      }
    }
    let mut i = 0;
    while i < n {
      buf[i] = tmp[n - 1 - i];
      i += 1;
    }
    i
  }

  fn map_ref(shared: &SharedMem, value: u64, path: &mut [u8; 160]) -> (u32, u64, usize) {
    let mut found = 0u32;
    let mut file_off = 0u64;
    let mut plen = 0usize;
    let count = (shared.maps_count as usize).min(MAPS_MAX);
    let mut i = 0usize;
    while i < count {
      let b = i * 8;
      let start = shared.maps_table[b] as u64 | ((shared.maps_table[b + 1] as u64) << 32);
      let end = shared.maps_table[b + 2] as u64 | ((shared.maps_table[b + 3] as u64) << 32);
      if value >= start && value < end {
        found = 1;
        let map_off = shared.maps_table[b + 4] as u64 | ((shared.maps_table[b + 5] as u64) << 32);
        file_off = map_off.wrapping_add(value.wrapping_sub(start));
        let poff = shared.maps_table[b + 7] as usize;
        if poff != 0xffff_ffff && poff < MAPS_PATH_BUF {
          while plen < path.len() && poff + plen < MAPS_PATH_BUF {
            let c = shared.maps_paths[poff + plen];
            if c == 0 {
              break;
            }
            path[plen] = c;
            plen += 1;
          }
        }
        break;
      }
      i += 1;
    }
    (found, file_off, plen)
  }

  unsafe fn siglog_swbp(tag: &[u8], rip: u64, bp: u64, orig: u8, ctrl: u32) {
    let mut buf = [0u8; 256];
    let mut pos = 0usize;
    macro_rules! put {
      ($s:expr) => {{
        let s: &[u8] = $s;
        let n = s.len();
        buf[pos..pos + n].copy_from_slice(s);
        pos += n;
      }};
    }
    put!(b"[mrm] swbp ");
    put!(tag);
    put!(b" rip=0x");
    let mut h = [0u8; 20];
    let n = hex_write(&mut h, rip as usize);
    put!(&h[..n]);
    put!(b" bp=0x");
    let n = hex_write(&mut h, bp as usize);
    put!(&h[..n]);
    put!(b" orig=");
    let n = hex_write(&mut h, orig as usize);
    put!(&h[..n]);
    put!(b" ctrl=");
    let n = dec_write(&mut h, ctrl);
    put!(&h[..n]);
    put!(b" bytes=");
    let mut ib = [0u8; 48];
    let n = unsafe { insn_bytes(&mut ib, bp as usize) };
    put!(&ib[..n]);
    put!(b"\n");
    unsafe { siglog(&buf[..pos]) };
  }

  /// Diagnostics-only tracer substep line. Used by the forked tracer child,
  /// which already calls `siglog` on POKE/PEEK failure, so the signal-safe
  /// transport is proven usable there. `val` is either 0 (entering a step) or
  /// the raw syscall result converted to a positive errno.
  unsafe fn tracer_substep_log(tag: &[u8], tid: u32, val: u32) {
    let mut buf = [0u8; 128];
    let mut pos = 0usize;
    macro_rules! put {
      ($s:expr) => {{
        let s: &[u8] = $s;
        let n = s.len();
        buf[pos..pos + n].copy_from_slice(s);
        pos += n;
      }};
    }
    put!(b"[mrm] tracer ");
    put!(tag);
    put!(b" tid=");
    let mut h = [0u8; 20];
    let n = dec_write(&mut h, tid);
    put!(&h[..n]);
    put!(b" val=0x");
    let n = hex_write(&mut h, val as usize);
    put!(&h[..n]);
    put!(b"\n");
    unsafe { siglog(&buf[..pos]) };
  }

  /// Enter the per-tid park latch (see `maybe_park`): returns `Some(guard)`
  /// if this thread was not already parked, `None` on a nested-SIGIO delivery
  /// (the innermost park already owns the freeze).
  fn park_enter(tid: u32) -> Option<u32> {
    unsafe {
      let idx = (tid & 4095) as usize;
      if PARKED_TAB[idx] != 0 {
        return None;
      }
      PARKED_TAB[idx] = 1;
      Some(idx as u32)
    }
  }

  fn park_exit(idx: u32) {
    unsafe {
      PARKED_TAB[idx as usize] = 0;
    }
  }

  /// Diagnostic helper: log who is servicing a bulk-I/O request and the
  /// request state they observe (`shared` ptr, io_addr, io_len).  Raw write,
  /// no heap/TLS — safe from both the SIGIO handler and the service thread.
  #[cfg(target_arch = "x86")]
  fn log_svc_state(who: &[u8], shared: &SharedMem) {
    if !shared.io_pending.load(Ordering::Acquire) {
      return;
    }
    let shm = (shared as *const SharedMem) as usize;
    let mut buf = [0u8; 96];
    let mut pos = 0;
    let mut num = [0u8; 20];
    let mut put = |dst: &mut [u8], p: &mut usize, seg: &[u8]| {
      let n = seg.len();
      dst[*p..*p + n].copy_from_slice(seg);
      *p += n;
    };
    put(&mut buf, &mut pos, b"[mrm] svc ");
    put(&mut buf, &mut pos, who);
    put(&mut buf, &mut pos, b" shm=");
    let nh = hex_write(&mut num, shm);
    put(&mut buf, &mut pos, &num[..nh]);
    put(&mut buf, &mut pos, b" addr=");
    let na = hex_write(&mut num, shared.io_addr as usize);
    put(&mut buf, &mut pos, &num[..na]);
    put(&mut buf, &mut pos, b" len=");
    let nl = dec_write(&mut num, shared.io_len as u32);
    put(&mut buf, &mut pos, &num[..nl]);
    put(&mut buf, &mut pos, b"\n");
    unsafe { siglog(&buf[..pos]) };
  }

  #[cfg(target_arch = "x86_64")]
  fn log_svc_state(_who: &[u8], _shared: &SharedMem) {}

  /// Immediate/rel operand shape for the x86 length decoder below.
  #[derive(Clone, Copy, PartialEq)]
  enum DecImm {
    None,
    I8,
    I16,
    I32or16, // imm32; imm16 under the 0x66 operand-size prefix
    I64W,    // imm64 with REX.W, else imm32 (imm16 under 0x66)
    Rel8,
    Rel32,
    Moffs, // displacement-style address; 8 bytes in 64-bit, 4 under 0x67
    Enter, // ENTER imm16, imm8
  }

  /// Conservative x86 single-pass instruction-length decoder for the
  /// freeze-swallow path in `chain_to_old_handler`.  The fault RIP is a
  /// mapped code address, so up to 15 bytes are read raw (clamped to the
  /// containing 4 KiB page — the CPU never executes an instruction spanning
  /// into an unmapped page, so a short read there just fails the decode).
  /// Length is derived from legacy prefixes, at most one REX in 64-bit mode,
  /// opcode map (one/two/three-byte + VEX2/VEX3), ModRM/SIB/displacement and
  /// the immediate/rel operand.  Returns `None` for anything unrecognized or
  /// unreadable so the caller falls back to today's chain behavior.  All reads
  /// are raw volatile byte loads — no heap, no locks, async-signal-safe.
  fn insn_len_mode(ip: usize, mode64: bool) -> Option<usize> {
    let page_rem = 0x1000usize.wrapping_sub(ip & 0xFFF);
    let n_max = if page_rem < 15 { page_rem } else { 15 };
    if n_max < 1 {
      return None;
    }
    let mut b = [0u8; 15];
    let mut n = 0usize;
    while n < n_max {
      b[n] = unsafe { core::ptr::read_volatile((ip + n) as *const u8) };
      n += 1;
    }
    let have = |p: usize| -> bool { p < n };

    fn one(o: u8) -> (bool, DecImm) {
      match o {
        0x00..=0x03 | 0x08..=0x0B | 0x10..=0x13 | 0x18..=0x1B | 0x20..=0x23 | 0x28..=0x2B | 0x30..=0x33 | 0x38..=0x3B | 0x63 | 0x84..=0x87 | 0x88..=0x8B | 0x8C..=0x8F | 0xC0 | 0xC1 | 0xD0..=0xD3 | 0xD8..=0xDF | 0xFE | 0xFF => (true, DecImm::None),
        0x80 | 0x82 | 0x83 => (true, DecImm::I8),
        0x81 => (true, DecImm::I32or16),
        0x69 => (true, DecImm::I32or16),
        0x6B => (true, DecImm::I8),
        0xC6 => (true, DecImm::I8),
        0xC7 => (true, DecImm::I32or16),
        0xF6 | 0xF7 => (true, DecImm::None), // immediate only for the TEST /0 form
        0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 | 0x3C | 0x6A | 0xA8 | 0xB0..=0xB7 | 0xCD | 0xD4 | 0xD5 => (false, DecImm::I8),
        0x05 | 0x0D | 0x1D | 0x2D | 0x3D | 0x68 | 0xA9 => (false, DecImm::I32or16),
        0xB8..=0xBF => (false, DecImm::I64W),
        0xC2 | 0xCA => (false, DecImm::I16),
        0xC8 => (false, DecImm::Enter),
        0x70..=0x7F | 0xE0..=0xE3 | 0xEB => (false, DecImm::Rel8),
        0xE8 | 0xE9 => (false, DecImm::Rel32),
        0xA0..=0xA3 => (false, DecImm::Moffs),
        _ => (false, DecImm::None),
      }
    }

    fn two(o: u8) -> (bool, DecImm) {
      match o {
        0x05 | 0x06 | 0x07 | 0x08 | 0x09 | 0x0B | 0x0E | 0x30..=0x35 | 0x37 | 0x77 | 0xA2 | 0xA8 | 0xA9 | 0xAA | 0xB9 | 0xC8..=0xCF => (false, DecImm::None),
        0x80..=0x8F => (false, DecImm::Rel32),
        0x0F => (true, DecImm::I8),        // 3DNow
        0xA4 | 0xAC => (true, DecImm::I8), // SHLD/SHRD
        0xBA => (true, DecImm::I8),        // BT/BTC/BTR/BTS
        0xC2 | 0xC4 | 0xC6 => (true, DecImm::I8),
        _ => (true, DecImm::None),
      }
    }

    // Legacy prefixes (0x66/0x67 tracked, group/segment/rep consumed), then
    // at most one REX byte immediately before the opcode.
    let mut p = 0usize;
    let mut o66 = false;
    let mut a67 = false;
    let mut rex_w = false;
    loop {
      if !have(p) {
        return None;
      }
      match b[p] {
        0x66 => o66 = true,
        0x67 => a67 = true,
        0x2E | 0x36 | 0x3E | 0x26 | 0x64 | 0x65 | 0xF0 | 0xF2 | 0xF3 => {}
        0x40..=0x4F if mode64 => {
          rex_w = b[p] & 0x08 == 0x08; // REX byte: 0100 WRXB — W is bit 3
          p += 1;
          break;
        }
        _ => break,
      }
      p += 1;
    }
    if !have(p) {
      return None;
    }
    let op = b[p];
    p += 1;

    // Opcode map + ModRM presence + immediate kind.
    let (has_m, imm): (bool, DecImm);
    let effective_op: u8;
    if op == 0x0F {
      if !have(p) {
        return None;
      }
      let op2 = b[p];
      p += 1;
      if op2 == 0x38 || op2 == 0x3A {
        if !have(p) {
          return None;
        }
        let op3 = b[p];
        p += 1;
        effective_op = op3;
        if op2 == 0x38 {
          (has_m, imm) = if op3 == 0xCC { (true, DecImm::I8) } else { (true, DecImm::None) };
        } else {
          (has_m, imm) = (true, DecImm::I8);
        }
      } else {
        effective_op = op2;
        (has_m, imm) = two(op2);
      }
    } else if op == 0xC4 {
      // VEX3: two more payload bytes, then the opcode.  The 5-bit map
      // select lives in the low bits of the byte following 0xC4.
      if !have(p) || !have(p + 1) || !have(p + 2) {
        return None;
      }
      let map = (b[p] & 0x1F) as u8;
      let vop = b[p + 2];
      p += 3;
      effective_op = vop;
      match map {
        1 => (has_m, imm) = two(vop),
        2 => (has_m, imm) = (true, if vop == 0xCC { DecImm::I8 } else { DecImm::None }),
        3 => (has_m, imm) = (true, DecImm::I8),
        _ => return None,
      }
    } else if op == 0xC5 {
      // VEX2: one payload byte, then the opcode (always the 0F map).
      if !have(p + 1) {
        return None;
      }
      let vop = b[p + 1];
      p += 2;
      effective_op = vop;
      (has_m, imm) = two(vop);
    } else if op == 0x62 {
      return None; // EVEX unsupported
    } else {
      effective_op = op;
      (has_m, imm) = one(op);
    }

    // ModRM, SIB, displacement.
    let mut modrm_byte = 0u8;
    if has_m {
      if !have(p) {
        return None;
      }
      modrm_byte = b[p];
      p += 1;
      let md = (modrm_byte >> 6) & 3;
      let rm = modrm_byte & 7;
      if md != 3 {
        if rm == 4 {
          if !have(p) {
            return None;
          }
          let sib = b[p];
          p += 1;
          if md == 0 && (sib & 7) == 5 {
            if !have(p + 3) {
              return None;
            }
            p += 4;
          }
        } else if md == 0 && rm == 5 {
          if !have(p + 3) {
            return None;
          }
          p += 4;
        }
        if md == 1 {
          if !have(p) {
            return None;
          }
          p += 1;
        } else if md == 2 {
          if !have(p + 3) {
            return None;
          }
          p += 4;
        }
      }
    }

    // Immediate / branch displacement.
    match imm {
      DecImm::None => {}
      DecImm::I8 => p += 1,
      DecImm::I16 => p += 2,
      DecImm::I32or16 => p += if o66 { 2 } else { 4 },
      DecImm::I64W => {
        p += if mode64 && rex_w {
          8
        } else if o66 {
          2
        } else {
          4
        }
      }
      DecImm::Rel8 => p += 1,
      DecImm::Rel32 => p += 4,
      DecImm::Moffs => p += if mode64 {
        if a67 { 4 } else { 8 }
      } else if a67 {
        2
      } else {
        4
      },
      DecImm::Enter => p += 3,
    }
    // F6/F7: the TEST form (modrm.reg == 0) carries an immediate too.
    if (effective_op == 0xF6 || effective_op == 0xF7) && ((modrm_byte >> 3) & 7) == 0 {
      p += if effective_op == 0xF6 {
        1
      } else if o66 {
        2
      } else {
        4
      };
    }

    if p > n {
      return None;
    }
    Some(p)
  }

  #[inline]
  fn insn_len(ip: usize) -> Option<usize> {
    self::insn_len_mode(ip, cfg!(target_arch = "x86_64"))
  }

  /// Read this thread's comm (PR_GET_NAME, TASK_COMM_LEN=16, NUL-padded) into
  /// `out`.  Returns the byte length up to (not including) the NUL.  On error
  /// writes a single '?' — the name is usually non-empty for target threads, so
  /// '?' is clearer than silence.  `prctl` is a thin glibc syscall wrapper
  /// (no locks), so it is safe from the signal handlers that log wedges.
  #[inline(never)]
  unsafe fn thread_comm(out: &mut [u8; 16]) -> usize {
    if libc::prctl(libc::PR_GET_NAME, out.as_mut_ptr() as *mut libc::c_void, 0, 0, 0) != 0 {
      out[0] = b'?';
      return 1;
    }
    let mut n = 0;
    while n < 16 && out[n] != 0 {
      n += 1;
    }
    n
  }

  /// Early swallow of a fault whose saved handler disposition is SIG_DFL (0)
  /// or SIG_IGN (1).  Reached from `signal_handler` BEFORE any chain machinery.
  ///
  /// A default-disposition fault has no old handler to chain to (restore +
  /// re-raise with SIG_DFL would just terminate the process), and the chain
  /// path's ground-truth prologue is the kill site for the NULL-march storm:
  /// the same handler_fn==0 fault is swallowed+skipped cleanly on its 2nd
  /// delivery, but the 3rd chain entry dies between the "non-USR1 non-TRAP ->
  /// chain" siglog and the "chain sig=" diag (observed across runs, both
  /// arches).  Taking the swallow here removes the entire chain prologue from
  /// the default-disposition delivery path.
  #[inline(never)]
  unsafe fn swallow_default_sig(sig: libc::c_int, info: *mut libc::siginfo_t, ctx: *mut libc::c_void, shared: &mut SharedMem) {
    unsafe { self::swallow_fault(sig, info, ctx, shared, FaultSwallowReason::Default) }
  }

  #[inline(never)]
  unsafe fn swallow_fault(sig: libc::c_int, info: *mut libc::siginfo_t, ctx: *mut libc::c_void, shared: &mut SharedMem, reason: FaultSwallowReason) {
    let _ = self::ring_fatal_sig(sig, info, ctx, shared);
    let idx = signal_index(sig);
    let mut handler_fn: usize = 0;
    if idx >= 0 && idx < 6 {
      let base = unsafe { shared.old_handlers.as_ptr().add(idx as usize * 128) };
      #[cfg(target_arch = "x86_64")]
      {
        handler_fn = unsafe { *(base as *const usize) };
      }
      #[cfg(target_arch = "x86")]
      {
        handler_fn = unsafe { *(base as *const u32) as usize };
      }
    }

    let uctx = &*(ctx as *const libc::ucontext_t);
    let gregs_ptr = uctx.uc_mcontext.gregs.as_ptr();
    let rip = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP)) as usize;

    #[cfg(target_arch = "x86_64")]
    let log_now = {
      let s_tid = unsafe { libc::gettid() } as u32;
      let s_idx = (s_tid & 4095) as usize;
      let s_now = unsafe { self::mono_now_ns() } as u64;
      let s_last = unsafe { SWALLOW_LAST_NS[s_idx] };
      if s_last == 0 || s_now.saturating_sub(s_last) > STORM_GAP_NS {
        unsafe {
          SWALLOW_WIN_START_NS[s_idx] = s_now;
        }
        unsafe {
          SWALLOW_WIN_CNT[s_idx] = 1;
        }
      } else {
        unsafe {
          SWALLOW_WIN_CNT[s_idx] = SWALLOW_WIN_CNT[s_idx].wrapping_add(1);
        }
      }
      unsafe {
        SWALLOW_LAST_NS[s_idx] = s_now;
      }
      let s_start = unsafe { SWALLOW_WIN_START_NS[s_idx] };
      let s_cnt = unsafe { SWALLOW_WIN_CNT[s_idx] };
      let sustained = s_now.saturating_sub(s_start) >= STORM_SUSTAIN_NS && s_cnt >= STORM_MIN_FAULTS;

      if sustained && reason.is_default() && shared.service_tid != s_tid {
        let b_idx = (s_tid & 4095) as usize;
        if unsafe { PARKED_TAB[b_idx] == 2 } {
          shared.parked_count.fetch_sub(1, Ordering::SeqCst);
          unsafe {
            PARKED_TAB[b_idx] = 3;
          }
        }
        let mut set: u64 = (1u64 << (libc::SIGILL as u32 - 1)) | (1u64 << (libc::SIGTRAP as u32 - 1)) | (1u64 << (libc::SIGFPE as u32 - 1)) | (1u64 << (libc::SIGSEGV as u32 - 1)) | (1u64 << (libc::SIGBUS as u32 - 1)) | (1u64 << (libc::SIGIO as u32 - 1));
        let _ = libc::syscall(
            libc::SYS_rt_sigprocmask,
            libc::SIG_BLOCK as libc::c_long,
            &set as *const u64 as usize,
            0usize,
            8usize,
        );
        {
          let mut wbuf = [0u8; 192];
          let mut wpos = 0;
          let wtag = b"[mrm] SIG_DFL storm: sustained re-fault loop, wedging thread tid=";
          wbuf[wpos..wpos + wtag.len()].copy_from_slice(wtag);
          wpos += wtag.len();
          let mut wnb = [0u8; 20];
          let wn = dec_write(&mut wnb, s_tid);
          wbuf[wpos..wpos + wn].copy_from_slice(&wnb[..wn]);
          wpos += wn;
          let wtag2 = b" rip=0x";
          wbuf[wpos..wpos + wtag2.len()].copy_from_slice(wtag2);
          wpos += wtag2.len();
          let wh = hex_write(&mut wnb, rip);
          wbuf[wpos..wpos + wh].copy_from_slice(&wnb[..wh]);
          wpos += wh;
          let wtag3 = b" cnt=";
          wbuf[wpos..wpos + wtag3.len()].copy_from_slice(wtag3);
          wpos += wtag3.len();
          let wc = dec_write(&mut wnb, s_cnt);
          wbuf[wpos..wpos + wc].copy_from_slice(&wnb[..wc]);
          wpos += wc;
          let wtag4 = b" name=";
          wbuf[wpos..wpos + wtag4.len()].copy_from_slice(wtag4);
          wpos += wtag4.len();
          let mut wcb = [0u8; 16];
          let wcn = self::thread_comm(&mut wcb);
          wbuf[wpos..wpos + wcn].copy_from_slice(&wcb[..wcn]);
          wpos += wcn;
          wbuf[wpos] = b'\n';
          wpos += 1;
          siglog(&wbuf[..wpos]);
        }
        loop {
          park_nanosleep_us(600_000_000);
        }
      }
      s_cnt == 1 || s_cnt % STORM_LOG_EVERY == 0
    };
    #[cfg(not(target_arch = "x86_64"))]
    let log_now = true;

    if reason.is_default() && handler_fn == 0 && log_now {
      unsafe {
        siglog(b"[mrm] SIG_DFL -> swallow\n");
      }
    }
    match self::insn_len(rip) {
      Some(len) if len >= 1 && len <= 15 => {
        if log_now {
          let mut buf = [0u8; 192];
          let mut pos = 0usize;
          macro_rules! put {
            ($s:expr) => {{
              let s: &[u8] = $s;
              let n = s.len();
              buf[pos..pos + n].copy_from_slice(s);
              pos += n;
            }};
          }
          put!(b"[mrm] ");
          put!(reason.tag());
          put!(b" -> swallow+skip insn len=");
          let mut nbuf = [0u8; 20];
          let nn = dec_write(&mut nbuf, len as u32);
          put!(&nbuf[..nn]);
          put!(b" rip=0x");
          let nh = hex_write(&mut nbuf, rip);
          put!(&nbuf[..nh]);
          put!(b" at:");
          let mut ibuf = [0u8; 48];
          let ib = unsafe { insn_bytes(&mut ibuf, rip) };
          put!(&ibuf[..ib]);
          put!(b"\n");
          unsafe { siglog(&buf[..pos]) };
        }
        arch_regs::set_reg(gregs_ptr.add(arch_regs::REG_RIP), (rip + len) as u64);
      }
      _ => {
        if log_now && !reason.is_default() {
          let mut buf = [0u8; 96];
          let mut pos = 0usize;
          macro_rules! put {
            ($s:expr) => {{
              let s: &[u8] = $s;
              let n = s.len();
              buf[pos..pos + n].copy_from_slice(s);
              pos += n;
            }};
          }
          put!(b"[mrm] ");
          put!(reason.tag());
          put!(b" -> swallow (no decoder) rip=0x");
          let mut nbuf = [0u8; 20];
          let nh = hex_write(&mut nbuf, rip);
          put!(&nbuf[..nh]);
          put!(b"\n");
          unsafe { siglog(&buf[..pos]) };
        }
      }
    }
  }

  #[inline(always)]
  unsafe fn fatal_signal_replays(sig: libc::c_int, info: *mut libc::siginfo_t) -> bool {
    if info.is_null() {
      return false;
    }
    match sig {
      libc::SIGSEGV | libc::SIGBUS | libc::SIGILL | libc::SIGFPE | libc::SIGTRAP => unsafe { (*info).si_code > 0 },
      _ => false,
    }
  }

  /// Chain a signal to the old (pre-debugger) handler saved in SHM.
  ///
  /// Old handlers are saved by the kernel via `rt_sigaction(oact=...)` in the
  /// **kernel's** `struct sigaction` layout, NOT glibc's:
  ///   offset 0:  sa_handler  (usize, function pointer)
  ///   offset 8:  sa_flags    (unsigned long)
  ///   offset 16: sa_restorer (function pointer)
  ///   offset 24: sa_mask     (8 bytes, sigsetsize)
  /// We must NOT cast the saved bytes to `libc::sigaction` — its layout is
  /// `{sa_sigaction@0, sa_mask@8..136, sa_flags@136, sa_restorer@144}`.
  ///
  /// # Safety
  /// Called from signal handler context — only async-signal-safe operations.
  unsafe fn chain_to_old_handler(sig: libc::c_int, info: *mut libc::siginfo_t, ctx: *mut libc::c_void, shared: &mut SharedMem) {
    // Fatal-class chains (SEGV/BUS/ILL/FPE, signal_index 1..=4) go into the
    // post-mortem ring BEFORE the old handler runs: if the chain double-faults
    // inside Wine's ntdll handler and the process dies by a SIG_DFL re-raise,
    // this is the last dispatch the host will ever see.  SIGTRAP (index 0) is
    // Wine's debug-output mechanism and too frequent to keep here.
    let sig_idx = signal_index(sig);
    if sig_idx >= 1 && sig_idx <= 4 {
      let _ = self::ring_fatal_sig(sig, info, ctx, shared);
    }
    let idx = signal_index(sig);
    if idx < 0 || idx >= 6 {
      return;
    }

    let base = unsafe { shared.old_handlers.as_ptr().add(idx as usize * 128) };
    #[cfg(target_arch = "x86_64")]
    let handler_fn = unsafe { *(base as *const usize) };
    #[cfg(target_arch = "x86_64")]
    let old_flags = unsafe { *(base.add(8) as *const usize) };
    #[cfg(target_arch = "x86")]
    let handler_fn = unsafe { *(base as *const u32) as usize };
    #[cfg(target_arch = "x86")]
    let old_flags = unsafe { *(base.add(4) as *const u32) as usize };

    // Diagnostic: log what we're about to chain
    {
      let mut buf = [0u8; 208];
      let mut ibuf = [0u8; 48];
      let mut pos = 0;
      let uctx = &*(ctx as *const libc::ucontext_t);
      let gregs_ptr = uctx.uc_mcontext.gregs.as_ptr();
      let rip = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP)) as usize;
      let tag = b"[mrm] chain sig=";
      buf[pos..pos + tag.len()].copy_from_slice(tag);
      pos += tag.len();
      let sn = sig as u32;
      let mut hbuf = [0u8; 20];
      let hn = dec_write(&mut hbuf, sn);
      buf[pos..pos + hn].copy_from_slice(&hbuf[..hn]);
      pos += hn;
      let tag2 = b" handler=";
      buf[pos..pos + tag2.len()].copy_from_slice(tag2);
      pos += tag2.len();
      let fn2 = hex_write(&mut hbuf, handler_fn);
      buf[pos..pos + fn2].copy_from_slice(&hbuf[..fn2]);
      pos += fn2;
      let tag3 = b" flags=";
      buf[pos..pos + tag3.len()].copy_from_slice(tag3);
      pos += tag3.len();
      let fl = hex_write(&mut hbuf, old_flags);
      buf[pos..pos + fl].copy_from_slice(&hbuf[..fl]);
      pos += fl;
      let tn = libc::gettid() as u32;
      let tag_t = b" tid=";
      buf[pos..pos + tag_t.len()].copy_from_slice(tag_t);
      pos += tag_t.len();
      let nd = dec_write(&mut hbuf, tn);
      buf[pos..pos + nd].copy_from_slice(&hbuf[..nd]);
      pos += nd;
      let pcn = shared.parked_count.load(Ordering::SeqCst);
      let tag_p = b" pcnt=";
      buf[pos..pos + tag_p.len()].copy_from_slice(tag_p);
      pos += tag_p.len();
      let pd = dec_write(&mut hbuf, pcn);
      buf[pos..pos + pd].copy_from_slice(&hbuf[..pd]);
      pos += pd;
      let pctl = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(shared.park_control)) };
      let tag_c = b" pctl=";
      buf[pos..pos + tag_c.len()].copy_from_slice(tag_c);
      pos += tag_c.len();
      let cd = dec_write(&mut hbuf, pctl);
      buf[pos..pos + cd].copy_from_slice(&hbuf[..cd]);
      pos += cd;
      let tag4 = b" rip=0x";
      buf[pos..pos + tag4.len()].copy_from_slice(tag4);
      pos += tag4.len();
      let rh = hex_write(&mut hbuf, rip);
      buf[pos..pos + rh].copy_from_slice(&hbuf[..rh]);
      pos += rh;
      let tag5 = b" at:";
      buf[pos..pos + tag5.len()].copy_from_slice(tag5);
      pos += tag5.len();
      let ib = unsafe { insn_bytes(&mut ibuf, rip) };
      buf[pos..pos + ib].copy_from_slice(&ibuf[..ib]);
      pos += ib;
      buf[pos] = b'\n';
      pos += 1;
      unsafe {
        siglog(&buf[..pos]);
      }
    }

    // ── Sigreturn-recover ground truth ────────────────────────────
    // An rt_sigreturn the kernel rejects falls through the trampoline's
    // `mov eax,15; syscall` into the recover stub, reaching its trailing
    // `ud2`, which raises SIGILL in the probe's own code.  Dump the stub's
    // capture slots here so probe.log shows whether the handler's `ret`
    // popped a clean pretcode (kernel rejected the frame) or a corrupted
    // word (frame desync), and whether the stack slot mutated between stub
    // entry and tail.
    #[cfg(target_arch = "x86_64")]
    if sig == libc::SIGILL {
      let utx_rc = &*(ctx as *const libc::ucontext_t);
      let grp_rc = utx_rc.uc_mcontext.gregs.as_ptr();
      let rip_rc = arch_regs::reg_val(grp_rc.add(arch_regs::REG_RIP)) as usize;
      let tramp = rt_sigreturn_trampoline_addr();
      if rip_rc >= tramp && rip_rc < rt_sigreturn_trampoline_end_addr() {
        unsafe {
          let st = RT_RECOVER_STAGE;
          let hits = RT_TRAMPOLINE_RECOVER_HITS;
          let ew = RT_RECOVER_ENTRY_W;
          let er = RT_RECOVER_ENTRY_RIP;
          let tw = RT_RECOVER_TAIL_W;
          let tr = RT_RECOVER_TAIL_RIP;
          let mut buf = [0u8; 240];
          let mut hbuf = [0u8; 20];
          let mut pos = 0;
          let tag = b"[mrm] sigreturn-recover stage=";
          buf[pos..pos + tag.len()].copy_from_slice(tag);
          pos += tag.len();
          let dn = dec_write(&mut hbuf, st as u32);
          buf[pos..pos + dn].copy_from_slice(&hbuf[..dn]);
          pos += dn;
          let tag = b" hits=";
          buf[pos..pos + tag.len()].copy_from_slice(tag);
          pos += tag.len();
          let dn = dec_write(&mut hbuf, hits as u32);
          buf[pos..pos + dn].copy_from_slice(&hbuf[..dn]);
          pos += dn;
          let tag = b" tramp=0x";
          buf[pos..pos + tag.len()].copy_from_slice(tag);
          pos += tag.len();
          let hn = hex_write(&mut hbuf, tramp);
          buf[pos..pos + hn].copy_from_slice(&hbuf[..hn]);
          pos += hn;
          let tag = b" entry_w=0x";
          buf[pos..pos + tag.len()].copy_from_slice(tag);
          pos += tag.len();
          let hn = hex_write(&mut hbuf, ew as usize);
          buf[pos..pos + hn].copy_from_slice(&hbuf[..hn]);
          pos += hn;
          let tag = b" entry_r=0x";
          buf[pos..pos + tag.len()].copy_from_slice(tag);
          pos += tag.len();
          let hn = hex_write(&mut hbuf, er as usize);
          buf[pos..pos + hn].copy_from_slice(&hbuf[..hn]);
          pos += hn;
          let tag = b" tail_w=0x";
          buf[pos..pos + tag.len()].copy_from_slice(tag);
          pos += tag.len();
          let hn = hex_write(&mut hbuf, tw as usize);
          buf[pos..pos + hn].copy_from_slice(&hbuf[..hn]);
          pos += hn;
          let tag = b" tail_r=0x";
          buf[pos..pos + tag.len()].copy_from_slice(tag);
          pos += tag.len();
          let hn = hex_write(&mut hbuf, tr as usize);
          buf[pos..pos + hn].copy_from_slice(&hbuf[..hn]);
          pos += hn;
          buf[pos] = b'\n';
          pos += 1;
          siglog(&buf[..pos]);
        }
      }
    }

    // ── Freeze-deferred fatal delivery ─────────────────────────────
    //
    // A fatal-class signal (idx 1..=4 = SEGV/BUS/ILL/FPE, NOT SIGTRAP) that
    // fires while the process is frozen (`park_control != 0`) on a
    // non-service thread must NOT restore the old handler and re-raise now:
    // Wine's crash handler runs target code that needs the other threads
    // running, so a mid-freeze delivery wedges the faulting thread R-state
    // in target code forever holding a stranded park credit — "resume DONE"
    // prints after the reconcile CAS but the target stays frozen (observed
    // 09-19: NULL+4 at 0x584 on the park-counted main thread).  Defer here
    // instead: the thread already holds its latch/credit, and this poll
    // reuses `park_nanosleep_us` (PARK_SLEEP_TS .bss signature), so the
    // drain-side live-loop scan counts this thread as genuinely parked and
    // the reconcile CAS observed->0 can never race under its credit.  When
    // `park_control` clears — or the PARK_DEADLINE_NS self-drain deadline
    // expires, matching every other park loop's contract — fall through to
    // the existing restore + latch==2 balance + tgkill re-raise so Wine's
    // crash handling runs with the whole process unfrozen and completes
    // instead of wedging.  SIGTRAP (idx 0) keeps its own immediate chain;
    // the i386 service-thread SEGV cap already bypasses the chain, and an
    // x86_64 service-thread fault chains immediately like today.
    if idx >= 1 && idx <= 4 && unsafe { core::ptr::read_volatile(core::ptr::addr_of!(shared.park_control)) } != 0 && shared.service_tid != unsafe { libc::gettid() } as u32 {
      unsafe {
        siglog(b"[mrm] fatal mid-freeze: deferring chain until resume\n");
      }
      let defer_deadline_ns = unsafe { self::mono_now_ns() } + PARK_DEADLINE_NS;
      let mut resumed = false;
      loop {
        if unsafe { core::ptr::read_volatile(core::ptr::addr_of!(shared.park_control)) } == 0 {
          resumed = true;
          break;
        }
        if unsafe { self::mono_now_ns() } >= defer_deadline_ns {
          break;
        }
        unsafe {
          park_nanosleep_us(PARK_POLL_US);
        }
      }

      // ── Resume-observed swallow ─────────────────────────────────────────
      //
      // The fault itself is freeze-induced: with the other threads stalled
      // mid-update, a pointer the target normally holds non-NULL reads NULL
      // and the load at the fault RIP hits [NULL+4] (the reproducible
      // NULL+4/0x584).  Re-raise into Wine's old handler after resume is
      // pointless — the faulting thread spins ~100% CPU forever in the
      // crash handler while every other thread idles, i.e. "resume DONE"
      // with the target dead.  Instead, when park_control actually cleared
      // (a real resume, not the PARK_DEADLINE_NS self-drain budget), skip
      // the faulting instruction and return straight into target code: the
      // destination register keeps its stale pre-fault value, the world is
      // unfrozen, and the target carries on — the x86-64 length decoder keeps
      // us off the faulting address so it cannot re-fault forever.  The
      // parked credit is balanced + latch sealed to 3 exactly like the
      // chain tail (so the resume drain completes and the park-loop exit
      // never double-decrements), and the old handler stays NOT restored:
      // a later genuine fault still reaches Wine via the chain.  If the
      // instruction cannot be decoded safely (exotic VEX/EVEX/unreadable
      // tail), fall through to the chain — no worse than today.  i386
      // keeps the plain deferred chain (no decoder; the i386 service-thread
      // SEGV cap already bypasses the chain).
      #[cfg(target_arch = "x86_64")]
      if resumed {
        let uctx = &*(ctx as *const libc::ucontext_t);
        let gregs_ptr = uctx.uc_mcontext.gregs.as_ptr();
        let rip = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP)) as usize;
        match self::insn_len(rip) {
          Some(len) if len >= 1 && len <= 15 => {
            {
              let mut buf = [0u8; 128];
              let mut ibuf = [0u8; 48];
              let mut pos = 0;
              let tag = b"[mrm] deferral swallow: skipped insn len=";
              buf[pos..pos + tag.len()].copy_from_slice(tag);
              pos += tag.len();
              let mut nbuf = [0u8; 20];
              let nn = dec_write(&mut nbuf, len as u32);
              buf[pos..pos + nn].copy_from_slice(&nbuf[..nn]);
              pos += nn;
              let tag2 = b" rip=";
              buf[pos..pos + tag2.len()].copy_from_slice(tag2);
              pos += tag2.len();
              let nh = hex_write(&mut nbuf, rip);
              buf[pos..pos + nh].copy_from_slice(&nbuf[..nh]);
              pos += nh;
              let tag3 = b" at:";
              buf[pos..pos + tag3.len()].copy_from_slice(tag3);
              pos += tag3.len();
              let ib = unsafe { insn_bytes(&mut ibuf, rip) };
              buf[pos..pos + ib].copy_from_slice(&ibuf[..ib]);
              pos += ib;
              buf[pos] = b'\n';
              pos += 1;
              siglog(&buf[..pos]);
            }
            // Balance the park credit + seal the latch — identical semantics
            // to the chain tail below (a parked thread leaving for target code
            // must not linger as a phantom "parked").
            let c_tid = unsafe { libc::gettid() } as u32;
            let c_idx = (c_tid & 4095) as usize;
            if unsafe { PARKED_TAB[c_idx] == 2 } {
              shared.parked_count.fetch_sub(1, Ordering::SeqCst);
              unsafe {
                PARKED_TAB[c_idx] = 3;
              }
              unsafe {
                siglog(b"[mrm] deferral swallow: park credit balanced\n");
              }
            } else if unsafe { PARKED_TAB[c_idx] == 3 } {
              unsafe {
                siglog(b"[mrm] deferral swallow: latch already sealed, no-op\n");
              }
            }
            // Skip the faulting instruction; the handler return resumes the
            // context at the following instruction.
            arch_regs::set_reg(gregs_ptr.add(arch_regs::REG_RIP), (rip + len) as u64);
            return;
          }
          _ => {
            let mut buf = [0u8; 128];
            let mut pos = 0;
            let tag = b"[mrm] deferral swallow: cannot decode rip=0x";
            buf[pos..pos + tag.len()].copy_from_slice(tag);
            pos += tag.len();
            let mut hbuf = [0u8; 20];
            let nh = hex_write(&mut hbuf, rip);
            buf[pos..pos + nh].copy_from_slice(&hbuf[..nh]);
            pos += nh;
            let tag2 = b" at:";
            buf[pos..pos + tag2.len()].copy_from_slice(tag2);
            pos += tag2.len();
            let mut ibuf = [0u8; 48];
            let ib = unsafe { insn_bytes(&mut ibuf, rip) };
            buf[pos..pos + ib].copy_from_slice(&ibuf[..ib]);
            pos += ib;
            buf[pos] = b'\n';
            pos += 1;
            unsafe {
              siglog(&buf[..pos]);
            }
          }
        }
      }
      #[cfg(target_arch = "x86")]
      {
        let _ = resumed;
      }
    }

    // NULL (0) = SIG_DFL, 1 = SIG_IGN
    //
    // Do NOT restore SIG_DFL and re-raise.  For signals whose default
    // action is terminate (SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGTRAP,
    // …) that would immediately kill the process.  Instead, silently
    // consume the signal — we intercepted it during a window where the
    // debugger wasn't ready, and Wine either handles it itself or it is
    // a rare kernel-generated fault that is safe to swallow here.  On
    // x86-64, a decodable faulting instruction is SKIPPED (RIP advanced)
    // so a freeze-stale NULL deref (the reproducible NULL+4 in a copy
    // loop) advances instead of returning to the faulting instruction
    // and re-faulting forever (observed: endless SIGSEGV loop, probe.log
    // grew 2.8 GB).  Undecodable → plain swallow, no worse than today.
    // Mid-freeze SIG_DFL faults never reach here: the freeze-deferral
    // gate above already deferred them and skipped at resume.
    if handler_fn <= 1 {
      if handler_fn == 0 {
        unsafe {
          siglog(b"[mrm] SIG_DFL -> swallow\n");
        }
      }
      #[cfg(target_arch = "x86_64")]
      {
        let uctx = &*(ctx as *const libc::ucontext_t);
        let gregs_ptr = uctx.uc_mcontext.gregs.as_ptr();
        let rip = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP)) as usize;
        match self::insn_len(rip) {
          Some(len) if len >= 1 && len <= 15 => {
            let mut buf = [0u8; 128];
            let mut pos = 0;
            let tag = b"[mrm] SIG_DFL -> swallow+skip insn len=";
            buf[pos..pos + tag.len()].copy_from_slice(tag);
            pos += tag.len();
            let mut nbuf = [0u8; 20];
            let nn = dec_write(&mut nbuf, len as u32);
            buf[pos..pos + nn].copy_from_slice(&nbuf[..nn]);
            pos += nn;
            let tag2 = b" rip=0x";
            buf[pos..pos + tag2.len()].copy_from_slice(tag2);
            pos += tag2.len();
            let nh = hex_write(&mut nbuf, rip);
            buf[pos..pos + nh].copy_from_slice(&nbuf[..nh]);
            pos += nh;
            let tag3 = b" at:";
            buf[pos..pos + tag3.len()].copy_from_slice(tag3);
            pos += tag3.len();
            let mut ibuf = [0u8; 48];
            let ib = unsafe { insn_bytes(&mut ibuf, rip) };
            buf[pos..pos + ib].copy_from_slice(&ibuf[..ib]);
            pos += ib;
            buf[pos] = b'\n';
            pos += 1;
            unsafe {
              siglog(&buf[..pos]);
            }
            arch_regs::set_reg(gregs_ptr.add(arch_regs::REG_RIP), (rip + len) as u64);
          }
          _ => {}
        }
      }
      return;
    }

    // Restore the old signal handler disposition via rt_sigaction, then
    // re-raise the signal so the kernel delivers it with a proper signal
    // frame.  Calling old handlers directly as a plain function is unsafe
    // — they expect kernel signal delivery context (sigreturn trampoline,
    // correct ucontext, etc.) and may use longjmp or other mechanisms
    // that corrupt our nested signal handler's stack.
    //
    // old_handlers stores kernel `struct sigaction` bytes (handler@0,
    // flags@8, restorer@16, mask@24) — exactly what rt_sigaction expects.

    // Restore old handler: rt_sigaction(sig, &old_sa, NULL, 8)
    unsafe {
      libc::syscall(
        libc::SYS_rt_sigaction,
        sig as libc::c_long,
        base as *const libc::c_void,      // act = saved old handler (kernel sigaction)
        std::ptr::null::<libc::c_void>(), // oact = NULL
        8usize as libc::c_long,           // sigsetsize = 8
      );
    }

    // A parked thread may be interrupted by this very signal (SIGSEGV is
    // unblockable; SIGBUS/SIGILL/SIGFPE share the chain from `maybe_park`'s
    // SIGIO-handler latch).  Re-raising into the old handler abandons that
    // park forever: the SIGIO handler frame stays latched (`PARKED_TAB`) and
    // `parked_count` keeps its credit, so Muramasa's resume drain stalls on a
    // phantom "1/threads still parked" (observed: the fault tid stuck in
    // state R running the target's crash handler through the whole 12 s drain).
    // Balance the credit now and seal the latch to 3 so the park-loop exit
    // does not double-decrement if the old handler ever returns to it.
    // Latch == 1 (guard set but credit not yet added, mid park-entry) takes
    // no action: either the park completes normally or the credit never
    // existed — nothing to balance either way.
    let c_tid = unsafe { libc::gettid() } as u32;
    let c_idx = (c_tid & 4095) as usize;
    if unsafe { PARKED_TAB[c_idx] == 2 } {
      shared.parked_count.fetch_sub(1, Ordering::SeqCst);
      unsafe {
        PARKED_TAB[c_idx] = 3;
      }
      unsafe {
        siglog(b"[mrm] parked-fault: park credit balanced before chain\n");
      }
    } else if unsafe { PARKED_TAB[c_idx] == 3 } {
      // Already balanced+sealed (a second fatal signal while the old handler
      // is still running): nothing further to release.
      unsafe {
        siglog(b"[mrm] parked-fault: latch already sealed, no-op\n");
      }
    }

    if unsafe { self::fatal_signal_replays(sig, info) } {
      unsafe {
        siglog(b"[mrm] restored old action; replaying synchronous fault\n");
      }
      return;
    }

    unsafe {
      let tid = libc::syscall(libc::SYS_gettid) as libc::c_int;
      let tgid = libc::getpid();
      libc::syscall(libc::SYS_tgkill, tgid as libc::c_long, tid as libc::c_long, sig as libc::c_long);
    }
  }

  /// First-wins record of an unexpected fatal-class signal (SEGV/BUS/ILL/
  /// FPE) into SHM before chaining to the old handler.  The host reads this
  /// from the SHM mirror to identify the killer after the process dies,
  /// since the host is not the target's parent and dmesg is restricted.
  /// Also emits a one-line `[mrm] fatal` record to stderr so it lands in the
  /// journal via the wrapping process — that survives even when the SHM
  /// mirror is never re-synced after the fault (fault and death are µs apart).
  /// Only async-signal-safe operations (raw u32 stores, raw write(2)).
  ///
  /// Upper bound of plausible user-space addresses for diag frame-sanity
  /// checks.  x86_64: canonical user range top (hex 7fff ffff ffff).  i386:
  /// usize::MAX -- any 32-bit value passes the upper bound, and the
  /// `>= 0x1000` low guard does the real filtering there.
  #[cfg(target_arch = "x86_64")]
  const USER_ADDR_TOP: usize = 0x7fff_ffff_ffff;
  #[cfg(target_arch = "x86")]
  const USER_ADDR_TOP: usize = usize::MAX;

  /// Append one fatal-class dispatch to the post-mortem ring
  /// (`SharedMem::fault_ring`).  Never first-wins: it is a wrap-around ring,
  /// so the last `FAULT_RING_CAP` dispatches survive a crash even when the
  /// killer never re-enters our handler (a SIG_DFL re-raise inside Wine's
  /// ntdll double fault, or a SIGPIPE from the diagnostic writer).  Writes
  /// are best-effort plain stores; a nested SIGIO may tear an entry, which a
  /// post-mortem, best-effort dump tolerates.
  unsafe fn ring_fatal_sig(sig: libc::c_int, info: *mut libc::siginfo_t, ctx: *mut libc::c_void, shared: &mut SharedMem) {
    let head = shared.fault_ring_head;
    let pos = (head as usize) & (FAULT_RING_CAP - 1);
    let e = &mut shared.fault_ring[pos];
    let uctx = &*(ctx as *const libc::ucontext_t);
    let gregs_ptr = uctx.uc_mcontext.gregs.as_ptr();
    e.sig = sig as u32;
    e.si_code = (*info).si_code as u32;
    e.rip = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP)) as u32;
    e.addr = (*info).si_addr() as u32;
    e.tid = unsafe { libc::syscall(libc::SYS_gettid) } as u32;
    shared.fault_ring_head = head.wrapping_add(1);
  }

  /// Service-thread faults additionally capture the interrupted stack
  /// pointer and a coarse caller dump (return addresses above ESP) so the
  /// host can locate the crash site inside the probe .so.  The main service
  /// stack is a static `[u8; 0x20000]` window; only addresses inside it are
  /// walked (a fault elsewhere dumps nothing).
  unsafe fn record_fatal_fault(sig: libc::c_int, info: *mut libc::siginfo_t, ctx: *mut libc::c_void, shared: &mut SharedMem) {
    let _ = ring_fatal_sig(sig, info, ctx, shared);
    if shared.fault_recorded != 0 {
      return;
    }
    let uctx = &*(ctx as *const libc::ucontext_t);
    let gregs_ptr = uctx.uc_mcontext.gregs.as_ptr();
    let rip = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP)) as usize;
    let tid = unsafe { libc::syscall(libc::SYS_gettid) } as u32;
    let addr = (*info).si_addr() as usize;
    let sicode = (*info).si_code as u32;
    shared.fault_sig = sig as u32;
    shared.fault_si_code = sicode;
    shared.fault_addr = addr as u32;
    shared.fault_rip = rip as u32;
    shared.fault_tid = tid;
    {
      let mut buf = [0u8; 256];
      let mut pos = 0usize;
      macro_rules! put {
        ($s:expr) => {{
          let s: &[u8] = $s;
          let n = s.len();
          buf[pos..pos + n].copy_from_slice(s);
          pos += n;
        }};
      }
      put!(b"[mrm] faultregs tid=");
      let mut h = [0u8; 20];
      let n = dec_write(&mut h, tid);
      put!(&h[..n]);
      let regs: [(&[u8], usize); 5] = [
        (b" rsi=0x", arch_regs::REG_RSI),
        (b" rdi=0x", arch_regs::REG_RDI),
        (b" rdx=0x", arch_regs::REG_RDX),
        (b" rcx=0x", arch_regs::REG_RCX),
        (b" rsp=0x", arch_regs::REG_RSP),
      ];
      for (name, idx) in regs {
        put!(name);
        let v = arch_regs::reg_val(gregs_ptr.add(idx)) as usize;
        let n = hex_write(&mut h, v);
        put!(&h[..n]);
      }
      put!(b"\n");
      unsafe { siglog(&buf[..pos]) };
    }
    {
      let mut pend_set = [0u8; 128];
      let io_blk = if libc::sigismember(&uctx.uc_sigmask, libc::SIGIO) > 0 { 1u32 } else { 0 };
      let pend_rc = unsafe { libc::syscall(libc::SYS_rt_sigpending, pend_set.as_mut_ptr(), 8usize) };
      let blklo = unsafe { core::ptr::read_unaligned(core::ptr::addr_of!(uctx.uc_sigmask) as *const u64) };
      let pendlo = u64::from_le_bytes([pend_set[0], pend_set[1], pend_set[2], pend_set[3], pend_set[4], pend_set[5], pend_set[6], pend_set[7]]);
      let io_shift = (libc::SIGIO - 1) as u32;
      let io_pend = if pend_rc == 0 { ((pendlo >> io_shift) & 1) as u32 } else { 0 };
      let mut buf = [0u8; 256];
      let mut pos = 0usize;
      macro_rules! put {
        ($s:expr) => {{
          let s: &[u8] = $s;
          let n = s.len();
          buf[pos..pos + n].copy_from_slice(s);
          pos += n;
        }};
      }
      let mut h = [0u8; 20];
      put!(b"[mrm] sigstate tid=");
      let n = dec_write(&mut h, tid);
      put!(&h[..n]);
      put!(b" io_blk=");
      let n = dec_write(&mut h, io_blk);
      put!(&h[..n]);
      put!(b" io_pend=");
      let n = dec_write(&mut h, io_pend);
      put!(&h[..n]);
      put!(b" blkl=0x");
      let n = hex_write(&mut h, (blklo & 0xffff_ffff) as usize);
      put!(&h[..n]);
      put!(b" blkh=0x");
      let n = hex_write(&mut h, (blklo >> 32) as usize);
      put!(&h[..n]);
      put!(b" pendl=0x");
      let n = hex_write(&mut h, (pendlo & 0xffff_ffff) as usize);
      put!(&h[..n]);
      put!(b" pendh=0x");
      let n = hex_write(&mut h, (pendlo >> 32) as usize);
      put!(&h[..n]);
      put!(b" prc=");
      let n = dec_write(&mut h, pend_rc as u32);
      put!(&h[..n]);
      put!(b" tpid=");
      let n = dec_write(&mut h, shared.tracer_pid);
      put!(&h[..n]);
      put!(b" ctl=");
      let n = dec_write(&mut h, shared.tracer_ctl);
      put!(&h[..n]);
      put!(b" tstate=");
      let n = dec_write(&mut h, shared.tracer_state);
      put!(&h[..n]);
      put!(b" first=");
      let n = dec_write(&mut h, shared.tracer_first_tid);
      put!(&h[..n]);
      put!(b"\n");
      unsafe { siglog(&buf[..pos]) };
    }
    {
      let ripv = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP)) as u64;
      let mut path = [0u8; 160];
      let (found, off, plen) = map_ref(shared, ripv, &mut path);
      let mut buf = [0u8; 320];
      let mut pos = 0usize;
      macro_rules! put {
        ($s:expr) => {{
          let s: &[u8] = $s;
          let n = s.len();
          buf[pos..pos + n].copy_from_slice(s);
          pos += n;
        }};
      }
      let mut h = [0u8; 20];
      put!(b"[mrm] faultmap rip=0x");
      let n = hex_write(&mut h, ripv as usize);
      put!(&h[..n]);
      put!(b" off=0x");
      let n = hex_write(&mut h, off as usize);
      put!(&h[..n]);
      put!(b" found=");
      let n = dec_write(&mut h, found);
      put!(&h[..n]);
      put!(b" path=");
      put!(&path[..plen]);
      put!(b"\n");
      unsafe { siglog(&buf[..pos]) };
    }
    {
      let rsp = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RSP)) as usize;
      let word_sz = core::mem::size_of::<usize>();
      let mut idx = 0usize;
      while idx < 48 {
        let addr = rsp.wrapping_add(idx * word_sz);
        if addr < 0x1000 || addr > USER_ADDR_TOP - word_sz {
          break;
        }
        let val = if cfg!(target_arch = "x86_64") {
          unsafe { core::ptr::read_volatile(addr as *const u64) }
        } else {
          unsafe { core::ptr::read_volatile(addr as *const u32) as u64 }
        };
        let mut path = [0u8; 160];
        let (found, off, plen) = map_ref(shared, val, &mut path);
        let mut buf = [0u8; 512];
        let mut pos = 0usize;
        macro_rules! put {
          ($s:expr) => {{
            let s: &[u8] = $s;
            let n = s.len();
            buf[pos..pos + n].copy_from_slice(s);
            pos += n;
          }};
        }
        let mut h = [0u8; 20];
        put!(b"[mrm] faultstk i=");
        let n = dec_write(&mut h, idx as u32);
        put!(&h[..n]);
        put!(b" sp=+0x");
        let n = hex_write(&mut h, idx * word_sz);
        put!(&h[..n]);
        put!(b" val=0x");
        let n = hex_write(&mut h, val as usize);
        put!(&h[..n]);
        put!(b" m=");
        let n = dec_write(&mut h, found);
        put!(&h[..n]);
        put!(b" foff=0x");
        let n = hex_write(&mut h, off as usize);
        put!(&h[..n]);
        put!(b" path=");
        put!(&path[..plen]);
        put!(b"\n");
        unsafe { siglog(&buf[..pos]) };
        idx += 1;
      }
    }
    #[cfg(target_arch = "x86_64")]
    {
      let rsp = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RSP)) as usize;
      let ctx_base = rsp.wrapping_add(0xc8).wrapping_add(8);
      let mut path = [0u8; 160];
      let mut found = 0u32;
      let mut off = 0u64;
      let mut plen = 0usize;
      let mut sysid = 0u32;
      let mut saved_rdx = 0u64;
      let mut saved_rsi = 0u64;
      let mut saved_ret = 0u64;
      if ctx_base >= 0x1000 && ctx_base <= USER_ADDR_TOP - 0x100 {
        saved_ret = unsafe { core::ptr::read_volatile((ctx_base + 0x70) as *const u64) };
        saved_rdx = unsafe { core::ptr::read_volatile((ctx_base + 0x18) as *const u64) };
        saved_rsi = unsafe { core::ptr::read_volatile((ctx_base + 0x20) as *const u64) };
        sysid = unsafe { core::ptr::read_volatile((ctx_base + 0xb0) as *const u32) };
        let m = map_ref(shared, saved_ret, &mut path);
        found = m.0;
        off = m.1;
        plen = m.2;
      }
      let mut buf = [0u8; 512];
      let mut pos = 0usize;
      macro_rules! put {
        ($s:expr) => {{
          let s: &[u8] = $s;
          let n = s.len();
          buf[pos..pos + n].copy_from_slice(s);
          pos += n;
        }};
      }
      let mut h = [0u8; 20];
      put!(b"[mrm] sysccontext tid=");
      let n = dec_write(&mut h, tid);
      put!(&h[..n]);
      put!(b" ctx=0x");
      let n = hex_write(&mut h, ctx_base);
      put!(&h[..n]);
      put!(b" sysid=0x");
      let n = hex_write(&mut h, sysid as usize);
      put!(&h[..n]);
      put!(b" srdx=0x");
      let n = hex_write(&mut h, saved_rdx as usize);
      put!(&h[..n]);
      put!(b" srsi=0x");
      let n = hex_write(&mut h, saved_rsi as usize);
      put!(&h[..n]);
      put!(b" sret=0x");
      let n = hex_write(&mut h, saved_ret as usize);
      put!(&h[..n]);
      put!(b" m=");
      let n = dec_write(&mut h, found);
      put!(&h[..n]);
      put!(b" foff=0x");
      let n = hex_write(&mut h, off as usize);
      put!(&h[..n]);
      put!(b" dbg=");
      let n = dec_write(&mut h, shared.debugger_ready as u32);
      put!(&h[..n]);
      put!(b" tcnt=");
      let n = dec_write(&mut h, shared.trap_count);
      put!(&h[..n]);
      put!(b" ttid=");
      let n = dec_write(&mut h, shared.trap_tid);
      put!(&h[..n]);
      put!(b" exc=0x");
      let n = hex_write(&mut h, shared.exception_code as usize);
      put!(&h[..n]);
      put!(b" path=");
      put!(&path[..plen]);
      put!(b"\n");
      unsafe { siglog(&buf[..pos]) };
    }
    shared.fault_stack_count = 0;
    let svc = shared.service_tid;
    let esp = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RSP)) as usize;
    shared.fault_rsp = esp as u32;
    if svc != 0 && svc == tid {
      let stack_top = core::ptr::addr_of!(IO_THREAD_SERVICE_STACK) as usize;
      let stack_bottom = stack_top + core::mem::size_of::<[u8; 0x20000]>();
      if esp >= stack_top && esp.saturating_add(FAULT_STACK_WORDS * 4) <= stack_bottom {
        let mut p = esp as *const u32;
        let mut n = 0usize;
        while n < FAULT_STACK_WORDS {
          shared.fault_stack[n] = unsafe { p.read_volatile() };
          n += 1;
          p = p.add(1);
        }
        shared.fault_stack_count = n as u32;
      }
    } else if cfg!(target_arch = "x86_64") && sig == libc::SIGILL {
      // Trampoline-ud2 SIGILL diagnostic.  A SIGILL at the trampoline's
      // trailing `ud2` with rsp = frame+8 means the handler's `ret`
      // popped `pretcode` straight onto the `ud2` — i.e. the kernel
      // delivered a frame whose pretcode = trampoline+7 (= handler-9), or
      // something overwrote that word after delivery.  (A rejected
      // `rt_sigreturn` can't produce this: its frame's pretcode field
      // would still read `&trampoline`, but we observe `&trampoline+7` in
      // all crash runs.)  That frame is still intact at `esp - 8`; the
      // SIGILL handler's own frame was built BELOW `esp`.  Encode:
      //   fault_stack[0] = alt-window slot_byte (0 = none) | window_fit<<8
      //   fault_stack[1..15] = frame head as 7 u64 words (pretcode,
      //                        uc_flags, uc_link, uc_stack..., sigmask[0])
      // so the host can tell which stack the frame sat on and whether its
      // contents are a real sigframe vs garbage (bogus rsp at trampoline).
      let frame = esp.wrapping_sub(8);
      let mut info: u32 = 0;
      let bucket = (tid & 4095) as usize;
      if PARKED_TAB[bucket] != 0 {
        info |= 1 << 9;
      }
      if ALT_SLOT_TAB[bucket] != 0 && ALT_SLOT_OWNER[bucket] == tid {
        let slot_byte = ALT_SLOT_TAB[bucket] as u32;
        let pool = core::ptr::addr_of!(ALTSTACK_POOL);
        let p0 = (core::ptr::addr_of!((*pool)[0]) as usize + 0xFFF) & !0xFFF;
        let slot_base = p0 + (slot_byte - 1) as usize * 0x10000;
        let fit = (frame >= slot_base && frame < slot_base + 0x10000) as u32;
        info = slot_byte | (fit << 8) | (info & 0xFF00);
      }
      shared.fault_stack[0] = info;
      // x86_64 rt_sigframe field offsets (kernel struct sigcontext stored
      // in uc_mcontext at F+0x30): pretcode@+0x00, uc_flags@+0x08,
      // uc_stack@+0x18 (ss_sp/ss_flags/ss_size), saved rsp@+0xA8,
      // saved rip@+0xB0, eflags@+0xB8, cs@+0xC0, fpstate ptr@+0xE8.
      // The saved rsp/rip tell us which context rt_sigreturn was about to
      // restore (target code vs inside the probe); fpstate + cs reveal
      // whether the kernel rejected the frame for fpstate/segment sanity.
      let mut n = 1usize;
      if frame >= 0x1000 && frame <= USER_ADDR_TOP {
        let p = frame as *const u64;
        let p32 = frame as *const u32;
        macro_rules! word {
          ($off:expr) => {{ unsafe { p.add($off / 8).read_volatile() } }};
        }
        macro_rules! half {
          ($off:expr) => {{ unsafe { p32.add($off / 4).read_volatile() } }};
        }
        let pretcode = word!(0x00);
        shared.fault_stack[n] = pretcode as u32;
        shared.fault_stack[n + 1] = (pretcode >> 32) as u32;
        n += 2;
        let ucf = half!(0x20);
        shared.fault_stack[n] = half!(0x08); // uc_flags u32
        shared.fault_stack[n + 1] = ucf; // uc_stack.ss_flags u32
        n += 2;
        let rsp = word!(0xA8);
        shared.fault_stack[n] = rsp as u32;
        shared.fault_stack[n + 1] = (rsp >> 32) as u32;
        n += 2;
        let rip = word!(0xB0);
        shared.fault_stack[n] = rip as u32;
        shared.fault_stack[n + 1] = (rip >> 32) as u32;
        n += 2;
        let efl = word!(0xB8);
        shared.fault_stack[n] = efl as u32;
        let cs = half!(0xC0) & 0xffff;
        shared.fault_stack[n + 1] = cs;
        n += 2;
        let fp = word!(0xE8);
        shared.fault_stack[n] = fp as u32;
        shared.fault_stack[n + 1] = (fp >> 32) as u32;
        n += 2;
        let r8 = word!(0x30);
        shared.fault_stack[n] = r8 as u32;
        n += 1;
        let b = (tid & 4095) as usize;
        let ret_frame = esp.wrapping_sub(8);
        let diag_frame = unsafe { DIAG_LAST_FRAME[b] };
        shared.fault_stack[n] = unsafe { DIAG_LAST_STAGE[b] };
        // TEMP-DIAG: encode recover-stub progress so the host's
        // "delta=" field reveals it: low byte = RT_RECOVER_STAGE
        // (1 = ret landed on trampoline+7 and the retry ran, 2 = the
        // retry's rt_sigreturn returned), high bits = hit count.
        #[cfg(target_arch = "x86_64")]
        let rec_pack: u32 = {
          let st = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(RT_RECOVER_STAGE)) };
          let hi = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(RT_TRAMPOLINE_RECOVER_HITS)) };
          (st as u32 & 0xff) | ((hi as u32) << 8)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let rec_pack: u32 = ret_frame.wrapping_sub(diag_frame) as u32;
        shared.fault_stack[n + 1] = rec_pack;
        n += 2;
        // TEMP-DIAG: carry the recover-stub landing captures to the host.
        // Reads the trampoline's own recorded values (see rec_cap_* in shm_abi).
        #[cfg(target_arch = "x86_64")]
        {
          let w0 = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(RT_RECOVER_ENTRY_W)) };
          let r0 = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(RT_RECOVER_ENTRY_RIP)) };
          let w1 = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(RT_RECOVER_TAIL_W)) };
          let r1 = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(RT_RECOVER_TAIL_RIP)) };
          shared.rec_cap_entry_w_lo = w0 as u32;
          shared.rec_cap_entry_w_hi = (w0 >> 32) as u32;
          shared.rec_cap_entry_rip_lo = r0 as u32;
          shared.rec_cap_entry_rip_hi = (r0 >> 32) as u32;
          shared.rec_cap_tail_w_lo = w1 as u32;
          shared.rec_cap_tail_w_hi = (w1 >> 32) as u32;
          shared.rec_cap_tail_rip_lo = r1 as u32;
          shared.rec_cap_tail_rip_hi = (r1 >> 32) as u32;
        }
      }
      shared.fault_stack_count = n as u32;
      // Full-frame copy for the host: [frame-0x20, frame+0x3E0).  Covers
      // pretcode, ucontext (incl. saved rip/fpstate), and the siginfo the
      // kernel wrote right after the ucontext — lets the host name the
      // delivered signal and the two corrupt RIP-sized fields.
      let start = frame.wrapping_sub(0x20);
      let end = frame.saturating_add(0x3E0);
      if start >= 0x1000 && end <= USER_ADDR_TOP {
        let mut len = 0usize;
        let mut p = start as *const u8;
        while len < 0x400 {
          shared.fault_frame[len] = unsafe { p.read_volatile() };
          len += 1;
          p = p.add(1);
        }
        shared.fault_frame_len = len as u32;
      }
      // Read back the live kernel SIGILL & SIGIO sigactions at the
      // moment of this fault, so the host can split "the delivering SIGIO
      // act really carried sa_restorer = the ud2 (handler-9)" from "the
      // frame's pretcode word was overwritten after delivery".  Raw
      // rt_sigaction oact reads — async-signal-safe.
      let ill_rc = unsafe { libc::syscall(libc::SYS_rt_sigaction, libc::SIGILL as libc::c_long, 0usize as libc::c_long, shared.fault_acts.as_mut_ptr() as libc::c_long, core::mem::size_of::<libc::c_long>() as libc::c_long) };
      let io_rc = unsafe { libc::syscall(libc::SYS_rt_sigaction, libc::SIGIO as libc::c_long, 0usize as libc::c_long, shared.fault_acts[32..].as_mut_ptr() as libc::c_long, core::mem::size_of::<libc::c_long>() as libc::c_long) };
      // High word = 0xC0A2 (marker so the host can print even when both
      // rt_sigaction reads succeeded and low bytes are 0).
      shared.fault_acts_rc = 0xC0A2_0000 | ((ill_rc as u32) & 0xff) | (((io_rc as u32) & 0xff) << 8);
    }
    shared.fault_recorded = 1;

    let mut buf = [0u8; 216];
    let mut ibuf = [0u8; 48];
    let mut pos = 0;
    let tag = b"[mrm] fatal sig=";
    buf[pos..pos + tag.len()].copy_from_slice(tag);
    pos += tag.len();
    let mut n = [0u8; 20];
    let nw = dec_write(&mut n, sig as u32);
    buf[pos..pos + nw].copy_from_slice(&n[..nw]);
    pos += nw;
    let tag2 = b" si=";
    buf[pos..pos + tag2.len()].copy_from_slice(tag2);
    pos += tag2.len();
    let nw = dec_write(&mut n, sicode);
    buf[pos..pos + nw].copy_from_slice(&n[..nw]);
    pos += nw;
    let tag3 = b" addr=0x";
    buf[pos..pos + tag3.len()].copy_from_slice(tag3);
    pos += tag3.len();
    let nw = hex_write(&mut n, addr);
    buf[pos..pos + nw].copy_from_slice(&n[..nw]);
    pos += nw;
    let tag4 = b" rip=0x";
    buf[pos..pos + tag4.len()].copy_from_slice(tag4);
    pos += tag4.len();
    let nw = hex_write(&mut n, rip);
    buf[pos..pos + nw].copy_from_slice(&n[..nw]);
    pos += nw;
    let tag5 = b" tid=";
    buf[pos..pos + tag5.len()].copy_from_slice(tag5);
    pos += tag5.len();
    let nw = dec_write(&mut n, tid);
    buf[pos..pos + nw].copy_from_slice(&n[..nw]);
    pos += nw;
    let tag6 = b" svc=";
    buf[pos..pos + tag6.len()].copy_from_slice(tag6);
    pos += tag6.len();
    let nw = dec_write(&mut n, svc);
    buf[pos..pos + nw].copy_from_slice(&n[..nw]);
    pos += nw;
    let tag7 = b" at:";
    buf[pos..pos + tag7.len()].copy_from_slice(tag7);
    pos += tag7.len();
    let ib = unsafe { insn_bytes(&mut ibuf, rip) };
    buf[pos..pos + ib].copy_from_slice(&ibuf[..ib]);
    pos += ib;
    buf[pos] = b'\n';
    pos += 1;
    siglog(&buf[..pos]);
  }

  /// Counter bumped from inside `rt_sigreturn_trampoline` when a frame's
  /// `pretcode` word points at `&trampoline + 7` (the byte right after the
  /// `syscall`) so the handler's `ret` lands there instead of at `+0`.
  #[cfg(target_arch = "x86_64")]
  unsafe extern "C" {
    pub static mut RT_TRAMPOLINE_RECOVER_HITS: u64;
    pub static mut RT_RECOVER_STAGE: u64;
    // TEMP-DIAG: recover-stub landing capture.  Written by the trampoline at
    // stub entry (both the clean +0 fall-through into recovery and the
    // corrupted +N landing) and again right before the trailing `ud2`.
    // `*_W` = the 8-byte word at `[rsp-8]` at that moment: exactly the
    // pretcode the handler's `ret` popped (== the address control landed
    // on).  `*_RIP` = address of the capture instruction (identity/offset
    // marker).  See the SharedMem rec_cap_* comment.
    pub static mut RT_RECOVER_ENTRY_W: u64;
    pub static mut RT_RECOVER_ENTRY_RIP: u64;
    pub static mut RT_RECOVER_TAIL_W: u64;
    pub static mut RT_RECOVER_TAIL_RIP: u64;
    pub static mut RT_SIGRET_ERR1: i64;
    pub static mut RT_SIGRET_ERR2: i64;
  }

  #[cfg(target_arch = "x86_64")]
  #[unsafe(no_mangle)]
  #[used]
  pub static mut RT_TRAMPOLINE_RECOVER_LOGGED: u64 = 0;

  /// `rt_sigreturn` trampoline installed as `sa_restorer`.  The kernel
  /// frame-builder on x86_64 requires `SA_RESTORER` to be set, and when the
  /// handler returns control lands here, which performs `rt_sigreturn` to
  /// resume the interrupted context.
  ///
  /// `syscall` ends at `+7`.  That byte is normally unreachable, but a frame
  /// whose pretcode word holds `&trampoline + 7` makes the handler's `ret`
  /// land directly on it.  It records the event and re-runs the
  /// `mov eax,15; syscall` so the (otherwise valid) frame is still consumed
  /// rather than trapping on the trailing `ud2`.
  #[cfg(target_arch = "x86_64")]
  unsafe extern "C" {
    pub fn rt_sigreturn_trampoline();
    /// One past the last instruction (`ud2`) of [`rt_sigreturn_trampoline`].
    /// A "trapped in the recover stub" window must span the *whole* function:
    /// the terminal `ud2` sits ~0x89 bytes in, so a fixed `+0x80` window misses
    /// the very instruction it exists to catch (the recover blocks grew the
    /// function past `0x80`).
    pub fn rt_sigreturn_trampoline_end();
  }

  #[cfg(target_arch = "x86_64")]
  core::arch::global_asm!(
    ".pushsection .bss",
    ".balign 8",
    ".globl RT_TRAMPOLINE_RECOVER_HITS",
    ".hidden RT_TRAMPOLINE_RECOVER_HITS",
    "RT_TRAMPOLINE_RECOVER_HITS:",
    ".zero 8",
    ".globl RT_RECOVER_STAGE",
    ".hidden RT_RECOVER_STAGE",
    "RT_RECOVER_STAGE:",
    ".zero 8",
    // TEMP-DIAG landing-capture slots (see the SharedMem rec_cap_* comment).
    ".globl RT_RECOVER_ENTRY_W",
    ".hidden RT_RECOVER_ENTRY_W",
    "RT_RECOVER_ENTRY_W:",
    ".zero 8",
    ".globl RT_RECOVER_ENTRY_RIP",
    ".hidden RT_RECOVER_ENTRY_RIP",
    "RT_RECOVER_ENTRY_RIP:",
    ".zero 8",
    ".globl RT_RECOVER_TAIL_W",
    ".hidden RT_RECOVER_TAIL_W",
    "RT_RECOVER_TAIL_W:",
    ".zero 8",
    ".globl RT_RECOVER_TAIL_RIP",
    ".hidden RT_RECOVER_TAIL_RIP",
    "RT_RECOVER_TAIL_RIP:",
    ".zero 8",
    ".globl RT_SIGRET_ERR1",
    ".hidden RT_SIGRET_ERR1",
    "RT_SIGRET_ERR1:",
    ".zero 8",
    ".globl RT_SIGRET_ERR2",
    ".hidden RT_SIGRET_ERR2",
    "RT_SIGRET_ERR2:",
    ".zero 8",
    ".globl SIGRETURN_RESTORE_ADDR",
    ".hidden SIGRETURN_RESTORE_ADDR",
    "SIGRETURN_RESTORE_ADDR:",
    ".zero 8",
    ".popsection",
    ".text",
    ".balign 16",
    ".globl rt_sigreturn_trampoline",
    ".type rt_sigreturn_trampoline,@function",
    "rt_sigreturn_trampoline:",
    "  mov rax, [rip + SIGRETURN_RESTORE_ADDR]",
    "  test rax, rax",
    "  jz .Lraw_sigreturn",
    "  jmp rax",
    ".Lraw_sigreturn:",
    "  mov eax, 15",
    "  syscall",
    // ── Recover-stub ENTRY (also the +0x07 landing target) ──
    // Reached by (a) a corrupted `ret` that lands at `&tramp+7` instead of
    // `&tramp`, and (b) a NORMAL frame whose first rt_sigreturn the kernel
    // rejected (falls through from the `syscall` above).  In both cases the
    // handler's `ret` has already popped 8 bytes, so `[rsp-8]` is exactly the
    // pretcode word it popped (= the address control was redirected to).
    // Record it plus this instruction's own address BEFORE any recovery code
    // runs, so the host can see the landing word as of stub entry.  Only
    // rdx/rcx are clobbered; every live register is still in the sigframe and
    // restored by the retry below.
    "  lea rdx, [rip + .Lrec_entry]",
    ".Lrec_entry:",
    "  lea rcx, [rip + RT_RECOVER_ENTRY_RIP]",
    "  mov qword ptr [rcx], rdx",
    "  mov rdx, [rsp - 8]",
    "  lea rcx, [rip + RT_RECOVER_ENTRY_W]",
    "  mov qword ptr [rcx], rdx",
    "  lea rcx, [rip + RT_SIGRET_ERR1]",
    "  mov qword ptr [rcx], rax",
    "  lea rax, [rip + RT_RECOVER_STAGE]",
    "  mov qword ptr [rax], 1",
    "  lea rax, [rip + RT_TRAMPOLINE_RECOVER_HITS]",
    "  add qword ptr [rax], 1",
    "  mov eax, 15",
    "  syscall",
    "  lea rcx, [rip + RT_SIGRET_ERR2]",
    "  mov qword ptr [rcx], rax",
    "  lea rax, [rip + RT_RECOVER_STAGE]",
    "  mov qword ptr [rax], 2",
    // ── Recover-stub TAIL (immediately before the fatal `ud2`) ──
    // Reached when the retry rt_sigreturn above ALSO failed, or when a
    // corrupt landing enters mid-block and decodes forward to here.  The
    // stack pointer has not moved since entry, so `[rsp-8]` is still the
    // popped pretcode word; re-read it so the host can compare entry vs tail
    // and tell "the ret popped a corrupt word" from "the stack slot was
    // rewritten while the recover block ran".
    "  lea rdx, [rip + .Lrec_tail]",
    ".Lrec_tail:",
    "  lea rcx, [rip + RT_RECOVER_TAIL_RIP]",
    "  mov qword ptr [rcx], rdx",
    "  mov rdx, [rsp - 8]",
    "  lea rcx, [rip + RT_RECOVER_TAIL_W]",
    "  mov qword ptr [rcx], rdx",
    "  ud2",
    ".size rt_sigreturn_trampoline, . - rt_sigreturn_trampoline",
    ".globl rt_sigreturn_trampoline_end",
    ".hidden rt_sigreturn_trampoline_end",
    "rt_sigreturn_trampoline_end:",
  );

  #[cfg(target_arch = "x86_64")]
  #[inline(always)]
  pub fn rt_sigreturn_trampoline_addr() -> usize { rt_sigreturn_trampoline as *const () as usize }

  /// Exclusive upper bound of the trampoline range — see
  /// [`rt_sigreturn_trampoline_end`].  Use this (not `addr + 0x80`) for any
  /// "is the trapped RIP inside the trampoline / recover stub?" test.
  #[cfg(target_arch = "x86_64")]
  #[inline(always)]
  pub fn rt_sigreturn_trampoline_end_addr() -> usize { rt_sigreturn_trampoline_end as *const () as usize }

  #[cfg(target_arch = "x86")]
  #[unsafe(no_mangle)]
  pub extern "C" fn rt_sigreturn_trampoline() -> ! {
    unsafe {
      core::arch::asm!("mov eax, 173", "int 0x80", options(noreturn, nomem, nostack));
    }
    loop {}
  }

  #[cfg(target_arch = "x86")]
  #[inline(always)]
  pub fn rt_sigreturn_trampoline_addr() -> usize { rt_sigreturn_trampoline as *const () as usize }

  /// Signal handler installed via SA_SIGINFO.
  ///
  /// # Safety
  /// Called from the OS signal handler context — only async-signal-safe
  /// operations are permitted (atomics, raw pointer writes).
  #[unsafe(no_mangle)]
  pub unsafe extern "C" fn signal_handler(sig: libc::c_int, info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    unsafe {
      let shared = match SHM_PTR {
        Some(p) => &mut *p,
        None => {
          siglog(b"[mrm] signal_handler: SHM_PTR is NULL\n");
          return;
        }
      };

      // Block SIGIO for the WHOLE handler: a poke delivered mid-handler
      // (fault repair, service I/O, park, chain, or the return into the
      // rt_sigreturn trampoline) builds a nested frame that rewrites the
      // sigreturn pretcode word (the observed trampoline-ud2 SIGILL).  The
      // kernel unblocks SIGIO at rt_sigreturn, so this is temporary and
      // needs no explicit unblock; the park loop self-checks park_control.
      let sigio_set: u64 = 1u64 << (libc::SIGIO as u32 - 1);
      let _ = libc::syscall(libc::SYS_rt_sigprocmask, libc::SIG_BLOCK, &sigio_set as *const u64 as usize, 0usize, 8usize);

      // Put this thread on its alternate signal stack before doing anything
      // else, so a nested delivery while parked deep can build its frame
      // instead of force-killing the process at a stack bottom.  The claimed
      // slot is carried into `maybe_park` so the park uses the window for ANY
      // thread that could claim one — never silently falling back to a
      // platform-stack bottom.
      let altstack_slot = ensure_altstack(shared);

      // Diagnostic: log signal entry.  Only during the attach phase
      // (debugger_ready == 0) or on the service thread — parked Wine threads
      // on the SIGIO park path emit nothing, keeping the common-path
      // prologue tiny for deep-stack deliveries.
      let common_logging = shared.debugger_ready == 0 || libc::gettid() as u32 == shared.service_tid;
      if common_logging {
        {
          let mut buf = [0u8; 64];
          let mut pos = 0;
          let tag = b"[mrm] signal ";
          buf[pos..pos + tag.len()].copy_from_slice(tag);
          pos += tag.len();
          let mut nbuf = [0u8; 20];
          let nn = dec_write(&mut nbuf, sig as u32);
          buf[pos..pos + nn].copy_from_slice(&nbuf[..nn]);
          pos += nn;
          let tag2 = b" dbg_ready=";
          buf[pos..pos + tag2.len()].copy_from_slice(tag2);
          pos += tag2.len();
          buf[pos] = b'0' + shared.debugger_ready;
          pos += 1;
          buf[pos] = b'\n';
          pos += 1;
          siglog(&buf[..pos]);
        }
      }

      // ── Non-USR1 signals ──
      // Only intercept SIGTRAP (breakpoints) for the debugger.
      // All other signals (SIGSEGV, SIGBUS, SIGILL, SIGFPE) must chain to
      // old handlers unconditionally — Wine uses SIGSEGV for its SEH
      // mechanism and SIGTRAP for debug output.  Capturing these and
      // spinning for ack would paralyze every Wine thread and kill the
      // process.
      //
      // SIGUSR1 is NO LONGER installed (Wine's ntdll owns it for thread
      // control); pausing a target is cooperative (park_control), which
      // involves no handler on SIGUSR1. This branch no longer exists; if a
      // SIGUSR1 somehow arrives here it would chain to Wine's saved handler
      // via signal_index → -1 (a no-op), which is unreachable since we never
      // install it.

      // ── SIGIO: bulk I/O request service ──
      // The debugger writes a request into SHM and delivers SIGIO to a
      // running target thread; we copy the data in/out of target memory and
      // set `io_done`.  SIGIO is deliberately not chained: it carries no
      // value for the target's own handling in an injected context.
      if sig == libc::SIGIO {
        svc_write(b"[mrm] SIGIO entered\n"); // TEMP
        if common_logging {
          log_svc_state(b"SIGIO", shared);
        }
        // TEMP-DIAG: stage-instrument the delivered frame's pretcode word.
        diag_pretcode(1, shared, ctx);
        #[cfg(target_arch = "x86_64")]
        {
          let hits = core::ptr::read_volatile(core::ptr::addr_of!(RT_TRAMPOLINE_RECOVER_HITS));
          let last = core::ptr::read_volatile(core::ptr::addr_of!(RT_TRAMPOLINE_RECOVER_LOGGED));
          if hits != 0 && hits != last {
            core::ptr::write_volatile(core::ptr::addr_of_mut!(RT_TRAMPOLINE_RECOVER_LOGGED), hits);
            let mut buf = [0u8; 64];
            let mut pos = 0;
            let tag = b"[mrm] trampoline-recover hits=";
            buf[pos..pos + tag.len()].copy_from_slice(tag);
            pos += tag.len();
            let mut nbuf = [0u8; 20];
            let nn = dec_write(&mut nbuf, hits as u32);
            buf[pos..pos + nn].copy_from_slice(&nbuf[..nn]);
            pos += nn;
            buf[pos] = b'\n';
            pos += 1;
            siglog(&buf[..pos]);
          }
        }
        service_bulk_io(shared);
        diag_pretcode(2, shared, ctx);
        grant_tracer_access(shared);
        diag_pretcode(3, shared, ctx);
        maybe_park(shared, altstack_slot);
        diag_pretcode(4, shared, ctx);
        // TEMP-DIAG: repair the delivered frame's pretcode word as the
        // LAST write before the epilogue, then re-check (stage 5).  stage 4
        // already read it correct (ring empty), so any clobber is after
        // stage 4.  If the crash persists with stage 5 also clean, the
        // write lands in the stage5->`ret` window (i.e. synchronous with
        // the return / kernel); if stage 5 catches a mismatch, the writer
        // is a concurrent party in the stage4->repair window.  If the
        // repair makes the crash vanish, the same concurrent party was the
        // cause.
        {
          let frame = (ctx as usize).wrapping_sub(8);
          if frame >= 0x1000 && frame <= USER_ADDR_TOP {
            let exp = rt_sigreturn_trampoline_addr();
            core::ptr::write_volatile(frame as *mut usize, exp);
            core::sync::atomic::compiler_fence(Ordering::SeqCst);
          }
        }
        diag_pretcode(5, shared, ctx);
        return;
      }

      // ── Service-thread SIGSEGV cap ──
      // The i386 service thread is a raw clone with no Win32 TEB, yet it
      // directly copies scan pages; a fault here is the process killer while
      // the rest of the threads are parked.  Chaining SIGSEGV into Wine's
      // ntdll segv_handler would repoint %fs and double-fault (the reason
      // block_fault_signals existed), so never chain from this thread.
      // Instead: record the fault, restore SIG_DFL for SIGSEGV, and re-raise
      // so the death still lands in the journal/coredump as signal 11 —
      // now with a guaranteed `[mrm] fatal` record of addr/rip/tid=svc.
      // SIGSEGV is left UNBLOCKED by block_fault_signals on this thread so
      // this branch is actually reachable.
      if cfg!(target_arch = "x86") && sig == libc::SIGSEGV && (unsafe { libc::gettid() } as u32) == shared.service_tid {
        record_fatal_fault(sig, info, ctx, shared);
        siglog(b"[mrm] svc SEGV capped -> SIG_DFL reraise (no Wine TEB)\n");
        let dfl: libc::sigaction = std::mem::zeroed();
        libc::syscall(libc::SYS_rt_sigaction, sig as libc::c_long, &dfl as *const libc::sigaction as usize, 0usize, 8usize);
        let tid = unsafe { libc::syscall(libc::SYS_gettid) } as libc::c_int;
        libc::syscall(libc::SYS_tgkill, libc::getpid() as libc::c_long, tid as libc::c_long, sig as libc::c_long);
        return;
      }

      if sig != libc::SIGTRAP {
        record_fatal_fault(sig, info, ctx, shared);
        // ── Trampoline-ud2 SIGILL: frame unrecoverable, wedge the thread ──
        // A SIGILL at the probe's rt_sigreturn trampoline / recover stub (tail
        // `ud2`) means BOTH rt_sigreturn attempts were rejected: the thread's
        // saved frame is garbage and can never be resumed.  Swallowing+skipping
        // (the dfn<=1 path below) walks the `ud2` into the int3 padding ->
        // SIGTRAP chained to Wine -> process death, and chaining an
        // unrecoverable SIGILL is equally fatal.  Instead, park the thread
        // permanently INSIDE this handler: block every further fault/BRKPT/I/O
        // delivery for it, balance any outstanding park credit, then sleep —
        // it never returns to the broken frame and never hits Wine again.
        // Gated to non-service threads: the x86_64 service-thread fault chain
        // keeps its existing behavior exactly.
        #[cfg(target_arch = "x86_64")]
        if sig == libc::SIGILL {
          let my_tid = unsafe { libc::gettid() } as u32;
          if shared.service_tid != my_tid {
            let utx_w = &*(ctx as *const libc::ucontext_t);
            let grp_w = utx_w.uc_mcontext.gregs.as_ptr();
            let rip_w = arch_regs::reg_val(grp_w.add(arch_regs::REG_RIP)) as usize;
            let tramp_w = rt_sigreturn_trampoline_addr();
            if rip_w >= tramp_w && rip_w < rt_sigreturn_trampoline_end_addr() {
              let w_idx = (my_tid & 4095) as usize;
              if unsafe { PARKED_TAB[w_idx] == 2 } {
                shared.parked_count.fetch_sub(1, Ordering::SeqCst);
                unsafe {
                  PARKED_TAB[w_idx] = 3;
                }
              }
              // Block TRAP/ILL/FPE/SEGV/BUS/IO so nothing can re-enter a
              // handler on this broken thread (SIGKILL/SIGSTOP unaffected).
              let mut set: u64 = (1u64 << (libc::SIGILL as u32 - 1)) | (1u64 << (libc::SIGTRAP as u32 - 1)) | (1u64 << (libc::SIGFPE as u32 - 1)) | (1u64 << (libc::SIGSEGV as u32 - 1)) | (1u64 << (libc::SIGBUS as u32 - 1)) | (1u64 << (libc::SIGIO as u32 - 1));
              let _ = libc::syscall(
                  libc::SYS_rt_sigprocmask,
                  libc::SIG_BLOCK as libc::c_long,
                  &set as *const u64 as usize,
                  0usize,
                  8usize,
              );
              {
                let mut wbuf = [0u8; 320];
                let mut wpos = 0;
                let wtag = b"[mrm] trampoline-ud2 SIGILL: frame unrecoverable, re-entering park_wait tid=";
                wbuf[wpos..wpos + wtag.len()].copy_from_slice(wtag);
                wpos += wtag.len();
                let mut wnb = [0u8; 20];
                let wn = dec_write(&mut wnb, my_tid);
                wbuf[wpos..wpos + wn].copy_from_slice(&wnb[..wn]);
                wpos += wn;
                let wtag2 = b" rip=0x";
                wbuf[wpos..wpos + wtag2.len()].copy_from_slice(wtag2);
                wpos += wtag2.len();
                let wh = hex_write(&mut wnb, rip_w);
                wbuf[wpos..wpos + wh].copy_from_slice(&wnb[..wh]);
                wpos += wh;
                let wtag3 = b" name=";
                wbuf[wpos..wpos + wtag3.len()].copy_from_slice(wtag3);
                wpos += wtag3.len();
                let mut wcb = [0u8; 16];
                let wcn = self::thread_comm(&mut wcb);
                wbuf[wpos..wpos + wcn].copy_from_slice(&wcb[..wcn]);
                wpos += wcn;
                let e1 = core::ptr::read_volatile(core::ptr::addr_of!(RT_SIGRET_ERR1));
                let e2 = core::ptr::read_volatile(core::ptr::addr_of!(RT_SIGRET_ERR2));
                let ew1 = core::ptr::read_volatile(core::ptr::addr_of!(RT_RECOVER_ENTRY_W));
                let ew2 = core::ptr::read_volatile(core::ptr::addr_of!(RT_RECOVER_TAIL_W));
                let e1v = if e1 < 0 { (-e1) as usize } else { e1 as usize };
                let e2v = if e2 < 0 { (-e2) as usize } else { e2 as usize };
                let tag_e1 = b" rt1=";
                wbuf[wpos..wpos + tag_e1.len()].copy_from_slice(tag_e1);
                wpos += tag_e1.len();
                let eh = hex_write(&mut wnb, e1v);
                wbuf[wpos..wpos + eh].copy_from_slice(&wnb[..eh]);
                wpos += eh;
                let tag_e2 = b" rt2=";
                wbuf[wpos..wpos + tag_e2.len()].copy_from_slice(tag_e2);
                wpos += tag_e2.len();
                let eh = hex_write(&mut wnb, e2v);
                wbuf[wpos..wpos + eh].copy_from_slice(&wnb[..eh]);
                wpos += eh;
                let tag_e3 = b" ew=0x";
                wbuf[wpos..wpos + tag_e3.len()].copy_from_slice(tag_e3);
                wpos += tag_e3.len();
                let eh = hex_write(&mut wnb, ew1 as usize);
                wbuf[wpos..wpos + eh].copy_from_slice(&wnb[..eh]);
                wpos += eh;
                let tag_e4 = b" tw=0x";
                wbuf[wpos..wpos + tag_e4.len()].copy_from_slice(tag_e4);
                wpos += tag_e4.len();
                let eh = hex_write(&mut wnb, ew2 as usize);
                wbuf[wpos..wpos + eh].copy_from_slice(&wnb[..eh]);
                wpos += eh;
                wbuf[wpos] = b'\n';
                wpos += 1;
                siglog(&wbuf[..wpos]);
              }
              // Layer C2: instead of wedging the thread in a dead loop,
              // rebuild a synthetic kernel-format x86_64 rt_sigframe in the
              // claimed altstack window (or the pool region that backs it —
              // never below a stack that may not extend there) and
              // rt_sigreturn into `park_wait_forever` — a permanent,
              // self-accounting parker the host sees drained like any other.
              // Frame layout (kernel rt_sigframe, sigcontext at F+0x30):
              // pretcode@+0x00, uc_flags@+0x08, uc_link@+0x10,
              // uc_stack@+0x18 (ss_sp/ss_flags/ss_size), saved rsp@+0xA8,
              // saved rip@+0xB0, eflags@+0xB8, cs@+0xC0, gs@+0xC2, fs@+0xC4,
              // ss@+0xC6, err/trapno/oldmask/cr2@+0xC8..+0xE0, fpstate@+0xE8,
              // uc_sigmask@+0x130.  rt_sigreturn derives the frame from rsp-8
              // at the syscall, so re-enter with rsp = F+8.
              let on_win = altstack_slot != 0;
              let slot_base = if on_win {
                let p0 = (core::ptr::addr_of_mut!(ALTSTACK_POOL) as usize + 0xFFF) & !0xFFF;
                p0 + (altstack_slot as usize - 1) * 0x10000
              } else {
                0
              };
              // Build the frame in the claimed window (or the pool region
              // backing it) — never `cur_sp - 0x500`, which can land past a
              // stack mapping into unreadable pages so the kernel's frame
              // copy EFAULTs the rt_sigreturn.
              let fr = if on_win {
                (slot_base + 0x200) & !0xF
              } else {
                let p0 = (core::ptr::addr_of_mut!(ALTSTACK_POOL) as usize + 0xFFF) & !0xFFF;
                (p0 + 0x200) & !0xF
              };
              let fb = fr as *mut u8;
              let mut k = 0usize;
              while k < 0x400 {
                core::ptr::write_volatile(fb.add(k), 0u8);
                k += 1;
              }
              core::ptr::write_volatile((fr + 0x18) as *mut usize, if on_win { slot_base } else { 0 });
              core::ptr::write_volatile((fr + 0x20) as *mut u32, if on_win { 0 } else { libc::SS_DISABLE as u32 });
              core::ptr::write_volatile((fr + 0x28) as *mut usize, if on_win { 0x10000 } else { 0 });
              core::ptr::write_volatile((fr + 0xA8) as *mut usize, fr + 0x300);
              let park_addr = (park_wait_forever as unsafe fn() -> !) as *const () as usize;
              core::ptr::write_volatile((fr + 0xB0) as *mut u64, park_addr as u64);
              core::ptr::write_volatile((fr + 0xB8) as *mut u64, 0x202);
              core::ptr::write_volatile((fr + 0xC0) as *mut u16, 0x33);
              // The kernel's rt_sigreturn reloads the full segment quad at
              // +0xC0 (cs/gs/fs/ss).  The old builder wrote only cs; a zero ss
              // made the kernel reject the frame, landing the thread on the
              // fatal ud2 the compiler emits after this noreturn block.
              core::ptr::write_volatile((fr + 0xC2) as *mut u16, 0u16);
              core::ptr::write_volatile((fr + 0xC4) as *mut u16, 0u16);
              core::ptr::write_volatile((fr + 0xC6) as *mut u16, 0x2bu16);
              core::ptr::write_volatile((fr + 0xE8) as *mut u64, 0);
              core::ptr::write_volatile((fr + 0x130) as *mut u64, set);
              core::sync::atomic::compiler_fence(Ordering::SeqCst);
              // If the kernel rejects the frame anyway, fall into
              // `park_wait_forever` directly (a survivable, self-accounting
              // wedge) instead of dying on the ud2.
              core::arch::asm!(
                  "mov rsp, {f8}",
                  "mov rdi, {park}",
                  "mov eax, 15",
                  "syscall",
                  "jmp rdi",
                  f8 = in(reg) (fr + 8),
                  park = in(reg) park_addr,
                  options(noreturn, nostack),
              );
            }
          }
        }
        // Early SIG_DFL/SIG_IGN swallow — the chain path's diag prologue is
        // the kill site for the default-disposition NULL-march storm (the 3rd
        // chain entry dies between the non-USR1 siglog and the chain sig=
        // diag; the SIG_DFL-skip branch that could save it is only reached
        // past that prologue).  Restricted to fatal-class signals (idx 1..=4)
        // with a non-service thread, so the mid-freeze deferral (thread must
        // stay frozen-parked), the x86_64 service-thread fault chain, and the
        // unknown-signal chain no-op keep their existing behavior exactly.
        let my_tid = unsafe { libc::gettid() } as u32;
        let idx_f = signal_index(sig);
        let mid_freeze = idx_f >= 1 && idx_f <= 4 && unsafe { core::ptr::read_volatile(core::ptr::addr_of!(shared.park_control)) } != 0 && shared.service_tid != my_tid;
        let mut dfn: usize = 0;
        if idx_f >= 0 && idx_f < 6 {
          let base = unsafe { shared.old_handlers.as_ptr().add(idx_f as usize * 128) };
          #[cfg(target_arch = "x86_64")]
          {
            dfn = unsafe { *(base as *const usize) };
          }
          #[cfg(target_arch = "x86")]
          {
            dfn = unsafe { *(base as *const u32) as usize };
          }
        }
        if idx_f >= 1 && idx_f <= 4 && !mid_freeze && dfn <= 1 && shared.service_tid != my_tid {
          swallow_default_sig(sig, info, ctx, shared);
          return;
        }
        siglog(b"[mrm] non-USR1 non-TRAP -> chain\n");
        chain_to_old_handler(sig, info, ctx, shared);
        return;
      }

      // ── SIGTRAP ──
      let si_code = (*info).si_code;
      let uctx = &*(ctx as *const libc::ucontext_t);
      let gregs_ptr = uctx.uc_mcontext.gregs.as_ptr();
      let mut trace_sw_hit = false;
      let mut rip_before = 0u64;
      let mut trace_sw_orig = 0u8;
      let trace_sw_addr = trace_sw_bp_addr(shared);
      // Any SIGTRAP on any thread is recorded here (before classification) so
      // the host can verify a debug exception actually fired — and with which
      // si_code/tid — when it isn't seeing a hit.
      shared.trap_count = shared.trap_count.wrapping_add(1);
      shared.trap_si_code = si_code as u32;
      shared.trap_tid = unsafe { libc::syscall(libc::SYS_gettid) } as u32;
      shared.trap_phase = 1;
      shared.spin_exit = 0;
      if shared.debugger_ready != 0 {
        rip_before = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP));
        if is_trace_sw_bp_hit(si_code, shared.trace_sw_bp_active, rip_before, trace_sw_addr) {
          trace_sw_hit = true;
          trace_sw_orig = shared.trace_sw_bp_original as u8;
          shared.trace_sw_bp_hit = shared.trace_sw_bp_hit.wrapping_add(1);
          unsafe { siglog_swbp(b"hit", rip_before, trace_sw_addr, trace_sw_orig, si_code as u32) };
          if si_code == libc::SI_KERNEL {
            siglog(b"[mrm] swbp hit (si_kernel)\n");
          }
        } else if si_code == libc::TRAP_BRKPT {
          siglog(b"[mrm] SIGTRAP brkpt (wine) -> chain\n");
          chain_to_old_handler(sig, info, ctx, shared);
          return;
        }
      }

      // capture context and spin for ack ──
      siglog(b"[mrm] SIGTRAP -> capture\n");
      if trace_sw_hit {
        arch_regs::set_reg(gregs_ptr.add(arch_regs::REG_RIP), trace_sw_addr);
      }
      capture_context(sig, info, si_code, shared, ctx);
      if trace_sw_hit {
        unsafe { restore_trace_sw_bp(shared, trace_sw_addr, trace_sw_orig, si_code as u32) };
        if shared.trap_code_len > 0 {
          shared.trap_code[0] = trace_sw_orig;
        }
        shared.exception_code = EXC_TRACE_SW_BREAKPOINT;
        shared.exception_address = trace_sw_addr;
      }
      shared.event_ready.store(true, Ordering::Release);
      shared.trap_phase = 2;
      spin_for_ack(shared);

      // ack received
      shared.ack.store(false, Ordering::Release);
      let ctrl = shared.control;
      shared.event_ready.store(false, Ordering::Release);
      shared.trap_phase = 3;
      if trace_sw_hit {
        let rip = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP));
        unsafe { siglog_swbp(b"ack", rip, trace_sw_addr, trace_sw_orig, ctrl) };
      }

      match ctrl {
        CTRL_CONTINUE | CTRL_NONE => {
          unsafe { apply_trace_sw_bp(shared, ctrl) };
          if trace_sw_skip_int3(si_code, trace_sw_hit) {
            let rip = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP)) + 1;
            arch_regs::set_reg(gregs_ptr.add(arch_regs::REG_RIP), rip);
          }
          let rflags = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_EFL));
          let next = continue_rflags(si_code, rflags);
          if next != rflags {
            arch_regs::set_reg(gregs_ptr.add(arch_regs::REG_EFL), next);
          }
        }
        CTRL_STEP => {
          unsafe { apply_trace_sw_bp(shared, ctrl) };
          let rflags = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_EFL));
          arch_regs::set_reg(gregs_ptr.add(arch_regs::REG_EFL), rflags | 0x100);
        }
        CTRL_CHAIN => {
          chain_to_old_handler(sig, info, ctx, shared);
        }
        _ => {}
      }
    }
  }

  /// Service a bulk I/O request posted by the debugger.  Invoked either from
  /// the SIGIO signal handler or by the persistent bulk-I/O service thread
  /// (both poll/trigger off `io_pending`; `service_bulk_io` itself is server
  /// and must remain async-signal-safe / TLS-free).
  ///
  /// The debugger fills `io_op/io_addr/io_len` (+ `io_data` for a write),
  /// sets `io_pending` (and, for the SIGIO path, delivers SIGIO).  Here we
  /// perform a single raw copy between target memory and the SHM `io_data`
  /// buffer, then set `io_done`.  Async-signal-safe only (raw pointer copy,
  /// no heap, no locks).
  ///
  /// # Safety
  /// `addr` is a target-space address; the caller is expected to only post
  /// requests for mapped ranges (the scanner reads from `/proc/<pid>/maps`),
  /// so an unmapped address crashing the handler is outside the contract.
  pub(crate) unsafe fn service_bulk_io(shared: &mut SharedMem) {
    if !shared.io_pending.load(Ordering::Acquire) {
      return;
    }
    let op = shared.io_op;
    let addr = shared.io_addr as usize;
    let len = shared.io_len as usize;

    // Service requests via a raw self-`process_vm` syscall (no libc/TLS —
    // this thread is a manually clone'd thread with NO thread control block;
    // a glibc `memcpy@plt` is an IFUNC that resolves to an SSE/rep-movs
    // path reading `%gs`-relative state and misbehaves here).  Walking our
    // own page tables in the kernel means an unmapped range returns -EFAULT
    // instead of faulting this thread — and a fault here on a Wine target
    // has no Win32 TEB to feed ntdll's segv_handler, double-faulting the
    // whole target.
    if len > IO_BUF_SZ {
      shared.io_code = 7; // E2BIG
    } else if op == IO_OP_READ {
      #[cfg(target_arch = "x86_64")]
      {
        let r = unsafe { raw_pvm_copy(IO_OP_READ, addr, shared.io_data.as_mut_ptr(), len) };
        shared.io_code = if r == len as i32 {
          0
        } else if r < 0 {
          (-r) as u32
        } else {
          14 // EFAULT: partial copy = a page unmapped mid-scan
        };
      }
      #[cfg(target_arch = "x86")]
      {
        let r = unsafe { raw_pvm_copy(IO_OP_READ, addr, shared.io_data.as_mut_ptr(), len) };
        shared.io_code = if r == len as i32 {
          0
        } else if r < 0 {
          (-r) as u32
        } else {
          14 // EFAULT: partial copy = a page unmapped mid-scan
        };
      }
    } else if op == IO_OP_READ_MULTI {
      unsafe { service_read_multi(shared) };
    } else if op == IO_OP_WRITE {
      #[cfg(target_arch = "x86_64")]
      {
        let r = unsafe { raw_pvm_copy(IO_OP_WRITE, addr, shared.io_data.as_mut_ptr(), len) };
        shared.io_code = if r == len as i32 {
          0
        } else if r < 0 {
          (-r) as u32
        } else {
          14 // EFAULT partial
        };
      }
      #[cfg(target_arch = "x86")]
      {
        let r = unsafe { raw_pvm_copy(IO_OP_WRITE, addr, shared.io_data.as_mut_ptr(), len) };
        shared.io_code = if r == len as i32 {
          0
        } else if r < 0 {
          (-r) as u32
        } else {
          14 // EFAULT partial
        };
      }
    } else if op == IO_OP_MPROTECT_WRITE {
      #[cfg(target_arch = "x86_64")]
      {
        let r = unsafe { mprotect_write(shared, addr, len) };
        shared.io_code = if r == len as i32 {
          0
        } else if r < 0 {
          (-r) as u32
        } else {
          14 // EFAULT partial
        };
      }
      #[cfg(target_arch = "x86")]
      {
        let r = unsafe { mprotect_write(shared, addr, len) };
        shared.io_code = if r == len as i32 {
          0
        } else if r < 0 {
          (-r) as u32
        } else {
          14 // EFAULT partial
        };
      }
    } else if op == IO_OP_MMAP {
      // In-target private mmap: request fields io_addr = hint, io_len =
      // size; result base returned in `alloc_addr` (0 + io_code errno on
      // failure).  Ran on the caller's behalf in OUR address space, which
      // IS the target's address space — identical to `mm::allocate` but
      // with every syscall staying inside the target.
      //
      // Mark entry before the syscall, not after: the host poisons this field
      // and reads it back, so a probe that dies *inside* the syscall still
      // reads as "the branch ran" rather than "the channel is dead".  All
      // stores are plain writes through the shared pointer — no libc, no TLS,
      // nothing here that is not async-signal-safe.
      shared.io_mmap_stage = shm_abi::MMAP_STAGE_ENTERED;
      #[cfg(target_arch = "x86_64")]
      {
        let r = unsafe { raw_mmap(shared.io_addr, shared.io_len) };
        // Kernel error window is -4095..-1; any other value (incl.
        // mappings above 2^63-1) is a valid base.
        shared.io_mmap_stage = shm_abi::MMAP_STAGE_RETURNED;
        shared.io_mmap_raw_lo = r as u32;
        shared.io_mmap_raw_hi = ((r as u64) >> 32) as u32;
        if (r as u64) >= 0xFFFF_FFFF_FFFF_F000 {
          shared.io_code = (-r) as u32;
          shared.alloc_addr = 0;
          shared.alloc_addr_hi = 0;
        } else if r == 0 {
          // A successful anonymous mapping is never at 0: `mmap_min_addr` is
          // 0x10000 and a null hint is not honoured.  So a zero here is a
          // syscall that did not behave like mmap, not an address.  Calling it
          // success would hand a null pointer to the script as a buffer.
          shared.io_code = shm_abi::IO_ERR_NO_BASE;
          shared.io_mmap_stage = shm_abi::MMAP_STAGE_REJECTED;
          shared.alloc_addr = 0;
          shared.alloc_addr_hi = 0;
        } else {
          shared.io_code = 0;
          shared.alloc_addr = r as u32;
          shared.alloc_addr_hi = (r as u64 >> 32) as u32;
        }
      }
      #[cfg(target_arch = "x86")]
      {
        let r = unsafe { raw_mmap(shared.io_addr as u32, shared.io_len as u32) };
        // i386 addresses above 0x80000000 are negative as i32 — NOT
        // errors.  Only the kernel errno window (-4095..-1) is an error.
        shared.io_mmap_stage = shm_abi::MMAP_STAGE_RETURNED;
        shared.io_mmap_raw_lo = r as u32;
        shared.io_mmap_raw_hi = ((r as u32 as u64) >> 32) as u32;
        if (r as u32) >= 0xFFFF_F000 {
          shared.io_code = (-r) as u32;
          shared.alloc_addr = 0;
          shared.alloc_addr_hi = 0;
        } else if r == 0 {
          // See the x86_64 branch: 0 is not a possible mapping base, so treat
          // it as a failed syscall rather than a null allocation.
          shared.io_code = shm_abi::IO_ERR_NO_BASE;
          shared.io_mmap_stage = shm_abi::MMAP_STAGE_REJECTED;
          shared.alloc_addr = 0;
          shared.alloc_addr_hi = 0;
        } else {
          shared.io_code = 0;
          shared.alloc_addr = r as u32;
          shared.alloc_addr_hi = 0;
        }
      }
    } else if op == IO_OP_MUNMAP {
      #[cfg(target_arch = "x86_64")]
      {
        let r = unsafe { raw_munmap(shared.io_addr, shared.io_len) };
        shared.io_code = if r < 0 { (-r) as u32 } else { 0 };
      }
      #[cfg(target_arch = "x86")]
      {
        let r = unsafe { raw_munmap(shared.io_addr as u32, shared.io_len as u32) };
        shared.io_code = if r < 0 { (-r) as u32 } else { 0 };
      }
    } else if op == IO_OP_TERMINATE {
      // End the whole target from *inside* it.  Internal mode may not use a
      // host `kill`/`tgkill` after attach, so terminate travels the same
      // in-target bulk-I/O channel every read and write does and the service
      // thread makes the `exit_group` syscall in its own address space.
      //
      // Acknowledge BEFORE the `exit_group`: this thread is the one that dies,
      // so without an ack the host could never tell a delivered terminate from
      // a request the service loop never picked up (a wedged or parked service
      // thread), and would have to guess by watching /proc.  The ack is a
      // store ordered ahead of the syscall, so `io_done` also proves the
      // exit_group is about to run; the host then reads the process's
      // disappearance as the outcome, never a second echo.
      shared.io_pending.store(false, Ordering::Release);
      shared.io_done.store(true, Ordering::Release);
      #[cfg(target_arch = "x86_64")]
      unsafe {
        let _ = raw_syscall4(231 /* SYS_exit_group */, 0, 0, 0, 0);
      }
      #[cfg(target_arch = "x86")]
      unsafe {
        let _ = int80x6(252 /* SYS_exit_group */, 0, 0, 0, 0, 0, 0);
      }
    } else {
      shared.io_code = 22; // EINVAL
    }

    shared.io_pending.store(false, Ordering::Release);
    shared.io_done.store(true, Ordering::Release);
  }

  /// How many ranges one `process_vm_readv` covers inside `IO_OP_READ_MULTI`.
  /// The iovec arrays are built on this thread's stack (the service thread has
  /// no TLS and must not touch statics another signal could re-enter), so the
  /// group stays small: 16 pairs cost 512 bytes of stack and cut the in-target
  /// syscall count by 16× compared with one self-copy per range.
  const MULTI_IOV: usize = 16;

  /// Serve `IO_OP_READ_MULTI`: a whole batch of discontiguous ranges in one
  /// channel round trip (wire format in `shm_abi::io_multi`).
  ///
  /// The probe reads each group of ranges with one batched `process_vm_readv`
  /// (that is the whole point — the single-range op could not amortise either
  /// the round trip or the syscall).  When a group comes back short, every
  /// range in it is re-read on its own, so one unmapped address costs that
  /// address rather than the batch, and the host gets an exact per-range
  /// errno.  Async-signal-safe: raw pointers, stack only.
  ///
  /// # Safety
  /// `shared` must be the mapped SHM of this process, as for `service_bulk_io`.
  unsafe fn service_read_multi(shared: &mut SharedMem) {
    let Some(count) = shm_abi::io_multi::read_count(&shared.io_data) else {
      shared.io_code = 22; // EINVAL: malformed table
      return;
    };
    let table_end = shm_abi::io_multi::table_end(count);
    // One handle on the channel buffer for the whole op.  Raw pointers into it
    // are taken per group, right before the syscall that writes through them,
    // so no borrow is live across that write.
    let buf = shared.io_data.as_mut_slice();
    // Results are packed downwards from the end, away from the request table.
    let mut out = IO_BUF_SZ;
    let mut i = 0;

    while i < count {
      let n = core::cmp::min(MULTI_IOV, count - i);
      let mut pairs: [(usize, usize, usize); MULTI_IOV] = [(0, 0, 0); MULTI_IOV];
      let mut slot: [usize; MULTI_IOV] = [0; MULTI_IOV];
      let mut offset: [usize; MULTI_IOV] = [0; MULTI_IOV];
      let mut length: [usize; MULTI_IOV] = [0; MULTI_IOV];
      let mut code: [u32; MULTI_IOV] = [0; MULTI_IOV];
      let mut filled = 0usize;
      let mut total = 0usize;

      for k in 0..n {
        let (address, len) = shm_abi::io_multi::read_request(buf, i + k);
        let len = len as usize;
        if table_end + len > out {
          // The host sizes batches to fit, so this is a malformed request
          // rather than a normal case: report it per range instead of
          // trampling the table.
          code[k] = 28; // ENOSPC
          continue;
        }
        out -= len;
        slot[filled] = k;
        offset[k] = out;
        length[k] = len;
        total += len;
        pairs[filled] = (buf.as_mut_ptr() as usize + out, address as usize, len);
        filled += 1;
      }

      if filled > 0 {
        let copied = unsafe { raw_pvm_readv_iovecs(&pairs[..filled]) };
        if copied < 0 || copied as usize != total {
          // A short/failed batch says nothing about *which* range failed:
          // redo the group range by range.  Data written so far is simply
          // overwritten by the retry.
          for f in 0..filled {
            let (local, remote, len) = pairs[f];
            let r = unsafe { raw_pvm_copy(IO_OP_READ, remote, local as *mut u8, len) };
            code[slot[f]] = if r == len as i32 {
              0
            } else if r < 0 {
              (-r) as u32
            } else {
              14 // EFAULT: partial copy = a page unmapped mid-rescan
            };
          }
        }
      }

      for k in 0..n {
        if code[k] == 0 {
          shm_abi::io_multi::write_result(buf, i + k, offset[k] as u32, 0, length[k] as u32);
        } else {
          shm_abi::io_multi::write_result(buf, i + k, 0, code[k], 0);
        }
      }

      i += n;
    }

    shared.io_code = 0;
  }

  /// One batched `process_vm_readv` of `pairs` `(local ptr, remote address,
  /// length)`, all inside this process.  Returns the total bytes copied or a
  /// negative errno, exactly like `raw_pvm_copy`.
  ///
  /// # Safety
  /// Every local pointer must be writable for its length; every remote address
  /// is checked by the kernel (an unmapped one yields a short copy, never a
  /// fault on this thread).
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn raw_pvm_readv_iovecs(pairs: &[(usize, usize, usize)]) -> i32 {
    let mut local = [[0u64; 2]; MULTI_IOV];
    let mut remote = [[0u64; 2]; MULTI_IOV];
    let n = core::cmp::min(pairs.len(), MULTI_IOV);
    for (k, &(lp, rp, len)) in pairs[..n].iter().enumerate() {
      local[k] = [lp as u64, len as u64];
      remote[k] = [rp as u64, len as u64];
    }
    if n == 0 {
      return 0;
    }
    let pid: i64;
    core::arch::asm!(
        "syscall",
        inlateout("rax") libc::SYS_getpid as u64 => pid,
        out("rcx") _,
        out("r11") _,
        options(nostack),
    );
    if pid < 0 {
      return pid as i32;
    }
    let ret: i64;
    core::arch::asm!(
        "syscall",
        inlateout("rax") libc::SYS_process_vm_readv as u64 => ret,
        in("rdi") pid as u64,
        in("rsi") local.as_mut_ptr() as u64,
        in("rdx") n as u64,
        in("r10") remote.as_mut_ptr() as u64,
        in("r8") n as u64,
        in("r9") 0u64,
        out("rcx") _,
        out("r11") _,
        options(nostack),
    );
    ret as i32
  }

  /// i686 twin of `raw_pvm_readv_iovecs` (i386 iovec = two `u32`s, syscall
  /// 347, six `int $0x80` arguments).
  ///
  /// # Safety
  /// As for the x86_64 twin.
  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn raw_pvm_readv_iovecs(pairs: &[(usize, usize, usize)]) -> i32 {
    let mut local = [[0u32; 2]; MULTI_IOV];
    let mut remote = [[0u32; 2]; MULTI_IOV];
    let n = core::cmp::min(pairs.len(), MULTI_IOV);
    for (k, &(lp, rp, len)) in pairs[..n].iter().enumerate() {
      local[k] = [lp as u32, len as u32];
      remote[k] = [rp as u32, len as u32];
    }
    if n == 0 {
      return 0;
    }
    let pid = unsafe { int80x6(20, 0, 0, 0, 0, 0, 0) }; // SYS_getpid (i386)
    if pid < 0 {
      return pid;
    }
    unsafe {
      int80x6(
        347, // SYS_process_vm_readv (i386)
        pid as u32,
        local.as_mut_ptr() as u32,
        n as u32,
        remote.as_mut_ptr() as u32,
        n as u32,
        0,
      )
    }
  }

  /// Cooperative pause support.  When `park_control` is set the debugger is
  /// freezing every thread for a paused scan; a NON-service thread that
  /// reaches the SIGIO handler parks itself here instead of returning, so no
  /// ptrace is involved anywhere in the pause path.  The raw-clone bulk-I/O
  /// service thread has no signal handlers and can never reach this function
  /// — it keeps servicing reads/writes against the frozen target, which is
  /// the whole reason the debugger leaves it running.
  ///
  /// Wake-up: the debugger clears `park_control`.  Each park level re-checks
  /// the word every 50 ms and also bails at a 60 s absolute monotonic
  /// deadline, so resume drains every level with NO wake signals at all —
  /// wake pokes are at most a fast-path, never a requirement.  The deadline
  /// is the crash-safety net: if the debugger dies mid-pause the target
  /// resumes on its own instead of freezing forever.
  ///
  /// The service thread never enters here, but the `gettid` check also covers
  /// a stray SIGIO that lands on it.
  ///
  /// First-time alternate-stack install for Wine threads (i386).  Called from
  /// the top of `signal_handler`; a thread claims its `ALTSTACK_POOL` window
  /// exactly once (latched via `ALT_SLOT_TAB`), then every future signal on
  /// it builds its frame on the fresh 64 KiB instead of a stack bottom.
  /// Idempotent and async-signal-safe (raw `int $0x80` only).  The latch is
  /// written only after `sigaltstack` actually returns 0, so a failed install
  /// retries on the next signal instead of burning the slot forever.
  /// Thread id from `/proc/thread-self/stat` (first field).  Wine's syscall
  /// dispatcher forwards `open`/`read`/`close` from probe code — it decodes
  /// raw `SYS_gettid` (186) as Windows `NtPrivilegeCheck` and crashes.  This
  /// is a plain Linux interface on both native targets and Wine, identical
  /// on both bitnesses, with no build-specific constants.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn proc_thread_self_tid() -> u32 {
    const PATH: &[u8] = b"/proc/thread-self/stat\0";
    let fd = libc::open(PATH.as_ptr() as *const libc::c_char, libc::O_RDONLY | libc::O_CLOEXEC);
    if fd < 0 {
      return 0;
    }
    let mut buf = [0u8; 64];
    let n = libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len());
    libc::close(fd);
    if n <= 0 {
      return 0;
    }
    let mut tid: u32 = 0;
    let mut digits = 0usize;
    for &c in &buf[..n as usize] {
      if c == b' ' {
        break;
      }
      if !c.is_ascii_digit() {
        return 0;
      }
      digits += 1;
      if digits > 10 {
        return 0;
      }
      tid = tid.saturating_mul(10).saturating_add((c - b'0') as u32);
    }
    if digits == 0 { 0 } else { tid }
  }

  #[inline(never)]
  unsafe fn ensure_altstack(shared: &SharedMem) -> u32 {
    let tid = {
      #[cfg(target_arch = "x86_64")]
      {
        // Wine redirects the raw SYS_gettid syscall into its Windows
        // dispatcher (NtPrivilegeCheck).  Read the tid through /proc, whose
        // open/read/close syscall numbers Wine forwards.
        proc_thread_self_tid()
      }
      #[cfg(target_arch = "x86")]
      {
        libc::gettid() as u32
      }
    };
    if shared.service_tid != 0 && tid == shared.service_tid {
      return 0;
    }
    let idx = (tid & 4095) as usize;
    if ALT_SLOT_TAB[idx] != 0 {
      // Same thread re-entering (e.g. nested signal delivery): return its
      // own window so the frame lands on the already-installed sigaltstack.
      if ALT_SLOT_OWNER[idx] == tid {
        return ALT_SLOT_TAB[idx] as u32;
      }
      // Genuine collision: a DIFFERENT live thread owns this bucket.
      // Never share a window — two concurrent parkers on one 64 KiB slot
      // clobber each other's saved state (see alt_slot comment).  Fall
      // back to platform-stack park (the documented "skip" path).
      return 0;
    }
    let slot = shared.alt_slot.fetch_add(1, Ordering::SeqCst);
    let tab = core::ptr::addr_of_mut!(ALT_SLOT_TAB);
    if slot >= ALTSTACK_WINDOWS {
      if shared.debugger_ready == 0 {
        let mut buf = [0u8; 96];
        let mut pos = 0;
        let tag = b"[mrm] altstack overflow tid=";
        buf[pos..pos + tag.len()].copy_from_slice(tag);
        pos += tag.len();
        let mut nbuf = [0u8; 20];
        let nn = dec_write(&mut nbuf, tid);
        buf[pos..pos + nn].copy_from_slice(&nbuf[..nn]);
        pos += nn;
        let tag2 = b" slot=";
        buf[pos..pos + tag2.len()].copy_from_slice(tag2);
        pos += tag2.len();
        let nn2 = dec_write(&mut nbuf, slot);
        buf[pos..pos + nn2].copy_from_slice(&nbuf[..nn2]);
        pos += nn2;
        buf[pos] = b'\n';
        pos += 1;
        siglog(&buf[..pos]);
      }
      return 0;
    }
    let pool = core::ptr::addr_of_mut!(ALTSTACK_POOL);
    let p0 = (core::ptr::addr_of_mut!((*pool)[0]) as usize + 0xFFF) & !0xFFF;
    let slot_base = p0 + slot as usize * 0x10000;
    // Per-arch sigaltstack(2) struct + invocation.  Ordinary target threads
    // run full libc, so libc::syscall is fine here (only the TLS-less
    // service thread must avoid libc).
    #[cfg(target_arch = "x86")]
    #[repr(C)]
    struct StackT {
      ss_sp: u32,
      ss_flags: u32,
      ss_size: u32,
    }
    #[cfg(target_arch = "x86_64")]
    #[repr(C)]
    struct StackT {
      ss_sp: u64,
      ss_flags: i32,
      pad: i32,
      ss_size: u64,
    }
    let rc = {
      #[cfg(target_arch = "x86")]
      {
        let st = StackT { ss_sp: slot_base as u32, ss_flags: 0, ss_size: 0x10000 };
        unsafe { int80x6(186, &st as *const _ as u32, 0, 0, 0, 0, 0) as i64 } // sigaltstack
      }
      #[cfg(target_arch = "x86_64")]
      {
        let st = StackT { ss_sp: slot_base as u64, ss_flags: 0, pad: 0, ss_size: 0x10000 };
        unsafe { libc::syscall(libc::SYS_sigaltstack, &st as *const _ as usize, 0usize) as i64 }
      }
    };
    if rc == 0 {
      (*tab)[idx] = slot as u8 + 1;
      ALT_SLOT_OWNER[idx] = tid;
      return slot + 1;
    } else if shared.debugger_ready == 0 {
      let mut buf = [0u8; 96];
      let mut pos = 0;
      let tag = b"[mrm] altstack fail tid=";
      buf[pos..pos + tag.len()].copy_from_slice(tag);
      pos += tag.len();
      let mut nbuf = [0u8; 20];
      let nn = dec_write(&mut nbuf, tid);
      buf[pos..pos + nn].copy_from_slice(&nbuf[..nn]);
      pos += nn;
      let tag2 = b" slot=";
      buf[pos..pos + tag2.len()].copy_from_slice(tag2);
      pos += tag2.len();
      let nn2 = dec_write(&mut nbuf, slot);
      buf[pos..pos + nn2].copy_from_slice(&nbuf[..nn2]);
      pos += nn2;
      let tag3 = b" rc=";
      buf[pos..pos + tag3.len()].copy_from_slice(tag3);
      pos += tag3.len();
      let nn3 = dec_write(&mut nbuf, rc as u32);
      buf[pos..pos + nn3].copy_from_slice(&nbuf[..nn3]);
      pos += nn3;
      buf[pos] = b'\n';
      pos += 1;
      siglog(&buf[..pos]);
    }
    0
  }

  /// i386 park inside a claimed alternate-stack window.  ESP is swapped to
  /// `slot_base+0x8000` (mid-window — NOT the top: a re-poke SIGIO frame for
  /// a thread that already claimed its slot is kernel-built at the top of the
  /// 64 KiB `ALTSTACK_POOL` window via SS_ONSTACK, and a park band at
  /// `slot_base+0xFF00` overwrote that frame's fpstate/magic tail, so
  /// `rt_sigreturn` rejected it → SIGILL at trampoline+7) before the park
  /// loop and restored on exit, so ANY signal delivered
  /// while parked — not just our SA_ONSTACK ones — frames below a roomy ESP
  /// inside the window instead of a Wine stack bottom.  i386 keeps raw
  /// `park_on_window_asm` (int $0x80); x86_64 uses libc clock shims so Wine
  /// never clobbers probe registers during a target-thread park.  The loop
  /// self-drains on `park_control==0` or the 60 s deadline, so no wake poke
  /// is needed to resume.
  #[inline(never)]
  unsafe fn park_on_window(shared: &mut SharedMem, slot_byte: u32) {
    let pool = core::ptr::addr_of_mut!(ALTSTACK_POOL);
    let p0 = (core::ptr::addr_of_mut!((*pool)[0]) as usize + 0xFFF) & !0xFFF;
    let slot_base = p0 + (slot_byte - 1) as usize * 0x10000;
    let pc: usize = &shared.park_control as *const u32 as usize;
    let deadline_ns = self::mono_now_ns() + PARK_DEADLINE_NS;
    let dlo = deadline_ns as u32;
    let dhi = (deadline_ns >> 32) as u32;
    #[cfg(target_arch = "x86")]
    unsafe {
      park_on_window_asm(slot_base as u32, pc as u32, dlo, dhi)
    };
    #[cfg(target_arch = "x86_64")]
    unsafe {
      park_on_window_asm(slot_base as u64, pc as u64, dlo as u64, dhi as u64)
    };
  }

  /// TEMP-DIAG: stage-instrument the kernel-written pretcode word of the
  /// SIGIO frame that is currently on the stack.  `ctx` is the `ucontext*`
  /// the kernel passes as the 3rd SA_SIGINFO argument; it points at
  /// `frame->uc` (= frame + 8, right after `pretcode`), so the frame base is
  /// `ctx - 8` and the pretcode word lives AT the frame base.  (The previous
  /// version read `[rsp]` of the handler's own call stack, which is BELOW the
  /// frame and therefore unrelated — it only ever logged the handler's own
  /// locals.)  A mismatch vs `&rt_sigreturn_trampoline` pins down which
  /// SIGIO-handler stage overwrote the return word.
  #[inline(never)]
  unsafe fn diag_pretcode(stage: u32, shared: &mut SharedMem, ctx: *mut libc::c_void) {
    let frame = (ctx as usize).wrapping_sub(8);
    let w = if frame >= 0x1000 && frame <= USER_ADDR_TOP { unsafe { (frame as *const usize).read_volatile() } } else { 0 };
    let exp = rt_sigreturn_trampoline_addr();
    let tid = libc::gettid() as u32;
    let b = (tid & 4095) as usize;
    unsafe {
      DIAG_LAST_FRAME[b] = frame;
      DIAG_LAST_STAGE[b] = stage;
    }
    // Record into the SHM ring ONLY when the delivered frame's pretcode is
    // already wrong.  With ~111 threads re-poking SIGIO every ~250 ms, a
    // record-every-stage ring would be overwritten instantly; mismatches are
    // (near-)unique, so the ring then accumulates exactly the stages of the
    // corrupting delivery/stages and survives until the crash record is
    // dumped.  Layout: stage@0..4, tid@4..8, frame@8..16, w@16..24,
    // exp@24..32.
    if w != exp {
      let idx = (shared.diag_pc_count & 3) as usize;
      let off = idx * 32;
      shared.diag_pc_count = shared.diag_pc_count.wrapping_add(1);
      let slot = &mut shared.diag_pc_slots[off..off + 32];
      slot[0..4].copy_from_slice(&stage.to_le_bytes());
      slot[4..8].copy_from_slice(&tid.to_le_bytes());
      slot[8..16].copy_from_slice(&(frame as u64).to_le_bytes());
      slot[16..24].copy_from_slice(&(w as u64).to_le_bytes());
      slot[24..32].copy_from_slice(&(exp as u64).to_le_bytes());
      let mut buf = [0u8; 112];
      let mut pos = 0;
      let tag = b"[mrm] pretcode-delta stage=";
      buf[pos..pos + tag.len()].copy_from_slice(tag);
      pos += tag.len();
      let mut nb = [0u8; 20];
      let nn = dec_write(&mut nb, stage);
      buf[pos..pos + nn].copy_from_slice(&nb[..nn]);
      pos += nn;
      let tag1 = b" tid=";
      buf[pos..pos + tag1.len()].copy_from_slice(tag1);
      pos += tag1.len();
      let nn1 = dec_write(&mut nb, tid);
      buf[pos..pos + nn1].copy_from_slice(&nb[..nn1]);
      pos += nn1;
      let tag2 = b" frame=";
      buf[pos..pos + tag2.len()].copy_from_slice(tag2);
      pos += tag2.len();
      let nn2 = hex_write(&mut nb, frame);
      buf[pos..pos + nn2].copy_from_slice(&nb[..nn2]);
      pos += nn2;
      let tag3 = b" w=";
      buf[pos..pos + tag3.len()].copy_from_slice(tag3);
      pos += tag3.len();
      let nn3 = hex_write(&mut nb, w);
      buf[pos..pos + nn3].copy_from_slice(&nb[..nn3]);
      pos += nn3;
      let tag4 = b" exp=";
      buf[pos..pos + tag4.len()].copy_from_slice(tag4);
      pos += tag4.len();
      let nn4 = hex_write(&mut nb, exp);
      buf[pos..pos + nn4].copy_from_slice(&nb[..nn4]);
      pos += nn4;
      buf[pos] = b'\n';
      pos += 1;
      unsafe {
        siglog(&buf[..pos]);
      }
    }
  }

  unsafe fn maybe_park(shared: &mut SharedMem, altstack_slot: u32) {
    if unsafe { core::ptr::read_volatile(core::ptr::addr_of!(shared.park_control)) } == 0 {
      return;
    }
    let my_tid = libc::gettid() as u32;
    if my_tid == shared.service_tid {
      return;
    }
    // Nested-delivery accretion guard.  A thread already inside its park
    // loop has SIGIO unblocked, so a second SIGIO (e.g. the service
    // thread's tid-directed poke on a resume) can land while parked.
    // Every such delivery would stack a NEW park level otherwise:
    // `parked_count` climbs past the real thread count (hundreds), the
    // alt-stack window floods with frames, and resume has to unwind ~50 ms
    // per level.  A thread that is ALREADY in its park loop now simply
    // returns (its parked loop re-checks `park_control` itself), keeping
    // depth exactly one per thread.
    let Some(park_guard) = park_enter(my_tid) else {
      return;
    };
    shared.parked_count.fetch_add(1, Ordering::SeqCst);
    // Mark the latch as counted (2 = guard held AND parked_count credited).
    // The fatal-signal chain path balances this credit and seals the latch
    // to 3 when it re-raises into the old handler (see chain_to_old_handler);
    // the exits below skip the decrement once the latch reads 3.
    unsafe {
      PARKED_TAB[park_guard as usize] = 2;
    }
    // SIGIO stays MASKED for the whole park (kernel default: the delivered
    // signal is masked while its handler runs, no SA_NODEFER).  There is
    // deliberately NO unblock and NO resume wake poke: a tid-directed SIGIO
    // delivered to a thread mid-sleep gets SA_RESTARTed out of the loop and,
    // worse, builds a frame on the thread's current stack — for a stack-
    // parker that frame overlaps the nanosleep timespec (corrupting the
    // restarted sleep into a near-infinite one) and on the recover path it
    // rewrites the sigreturn pretcode word (the observed SIGILL).  The loop
    // self-checks `park_control` at 50 ms granularity — that is the resume.
    // Park on the claimed alternate-stack window (stack-safe), not a Wine
    // stack bottom.  `altstack_slot` comes straight from `ensure_altstack`
    // (run at the top of this very signal delivery), so the park uses the
    // window for ANY thread that could claim one.  Falls back to the
    // platform stack only if no window was obtainable (overflow beyond
    // ALTSTACK_WINDOWS or a sigaltstack failure).
    if altstack_slot != 0 {
      svc_write(b"[mrm] park pre-asm\n"); // TEMP
      park_on_window(shared, altstack_slot);
      svc_write(b"[mrm] park post-asm\n"); // TEMP
      let pc_val = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(shared.park_control)) };
      let cnt = shared.parked_count.load(Ordering::SeqCst);
      let mut buf = [0u8; 96];
      let mut pos = 0;
      let tag = b"[mrm] park-exit w=";
      buf[pos..pos + tag.len()].copy_from_slice(tag);
      pos += tag.len();
      let mut nbuf = [0u8; 20];
      let nn = dec_write(&mut nbuf, pc_val);
      buf[pos..pos + nn].copy_from_slice(&nbuf[..nn]);
      pos += nn;
      let tag2 = b" cnt=";
      buf[pos..pos + tag2.len()].copy_from_slice(tag2);
      pos += tag2.len();
      let nn2 = dec_write(&mut nbuf, cnt);
      buf[pos..pos + nn2].copy_from_slice(&nbuf[..nn2]);
      pos += nn2;
      let tag3 = b" tid=";
      buf[pos..pos + tag3.len()].copy_from_slice(tag3);
      pos += tag3.len();
      let nn3 = dec_write(&mut nbuf, my_tid);
      buf[pos..pos + nn3].copy_from_slice(&nbuf[..nn3]);
      pos += nn3;
      buf[pos] = b'\n';
      pos += 1;
      siglog(&buf[..pos]);
      // If the fatal-signal chain path already balanced this park's credit
      // (latch sealed to 3), don't double-decrement on the way out.
      if unsafe { PARKED_TAB[park_guard as usize] != 3 } {
        shared.parked_count.fetch_sub(1, Ordering::SeqCst);
      }
      park_exit(park_guard);
      return;
    }
    // No window obtainable (overflow beyond ALTSTACK_WINDOWS, a sigaltstack
    // failure, or a `tid & 4095` collision with another live thread): park on
    // the platform stack, still self-draining — poll `park_control` every 50
    // ms and bail at the same 60 s deadline.  The sleep keeps its timespec in
    // probe .bss (`park_nanosleep_us`), not the stack: a nested signal frame
    // is kernel-built BELOW the sleeping thread's rsp, and with the timespec
    // as a stack local the SA_RESTARTed nanosleep re-reads frame garbage and
    // never returns (observed: parked threads pinned in `io_nanosleep_us`
    // through the whole 12 s host drain).
    let deadline_ns = self::mono_now_ns() + PARK_DEADLINE_NS;
    while unsafe { core::ptr::read_volatile(core::ptr::addr_of!(shared.park_control)) } == 1 && self::mono_now_ns() < deadline_ns {
      park_nanosleep_us(PARK_POLL_US);
    }
    // Latch sealed to 3 by the chain path?  Skip the double decrement.
    if unsafe { PARKED_TAB[park_guard as usize] != 3 } {
      shared.parked_count.fetch_sub(1, Ordering::SeqCst);
    }
    park_exit(park_guard);
  }

  /// Permanent parker for threads whose trampoline return is unrecoverable
  /// (Layer C2): entered via the synthetic rt_sigframe's saved rip, so the
  /// thread never returns toward the dead trampoline.  It is a correctly
  /// accounted parker — it latches PARKED_TAB and credits parked_count on
  /// pause and releases on resume exactly like `maybe_park`, so the host's
  /// freeze/drain bookkeeping stays balanced forever (no deadlock, no
  /// stranded credit).  Runs entirely on the synthetic frame's stack.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn park_wait_forever() -> ! {
    unsafe {
      let my_tid = proc_thread_self_tid();
      let idx = (my_tid & 4095) as usize;
      let shared = match SHM_PTR {
        Some(p) => &mut *p,
        None => loop {
          park_nanosleep_us(PARK_POLL_US);
        },
      };
      loop {
        let ctl = core::ptr::read_volatile(core::ptr::addr_of!(shared.park_control));
        if ctl != 0 {
          // Pause: enter the parked accounting exactly once.  Latch 0 (free)
          // or 3 (sealed by a previous release) re-arms the guard; 1/2 are
          // mid-entry or already counted.
          let lat = core::ptr::read_volatile(core::ptr::addr_of!(PARKED_TAB[idx]));
          if lat == 0 || lat == 3 {
            core::ptr::write_volatile(core::ptr::addr_of_mut!(PARKED_TAB[idx]), 1);
            shared.parked_count.fetch_add(1, Ordering::SeqCst);
            core::ptr::write_volatile(core::ptr::addr_of_mut!(PARKED_TAB[idx]), 2);
          }
        } else {
          // Resume: release the credit and un-latch (2 -> 3 -> 0).
          let lat = core::ptr::read_volatile(core::ptr::addr_of!(PARKED_TAB[idx]));
          if lat == 2 {
            core::ptr::write_volatile(core::ptr::addr_of_mut!(PARKED_TAB[idx]), 3);
            shared.parked_count.fetch_sub(1, Ordering::SeqCst);
            core::ptr::write_volatile(core::ptr::addr_of_mut!(PARKED_TAB[idx]), 0);
          } else if lat == 3 {
            core::ptr::write_volatile(core::ptr::addr_of_mut!(PARKED_TAB[idx]), 0);
          }
        }
        park_nanosleep_us(PARK_POLL_US);
      }
    }
  }

  /// Grant the probe-side tracer child permission to ptrace this thread via
  /// `PR_SET_PTRACER`.  Called from the SIGIO handler on every non-service
  /// thread once the service thread has forked a tracer (tracer_pid != 0).
  /// The grant is per-task: each target thread that the child will SEIZE must
  /// individually volunteer itself, otherwise PTRACE_SEIZE returns EPERM.
  ///
  /// # Safety
  /// Async-signal-safe raw syscall; only touches SHM + prctl.
  #[inline(never)]
  unsafe fn grant_tracer_access(shared: &mut SharedMem) {
    let tp = shared.tracer_pid;
    if tp == 0 {
      return;
    }
    if libc::gettid() as u32 == shared.service_tid {
      return;
    }
    // prctl(PR_SET_PTRACER, pid, 0, 0, 0) — allow ONLY this tracer.
    unsafe {
      libc::syscall(libc::SYS_prctl, 0x59616d61 /* PR_SET_PTRACER */ as libc::c_long, tp as libc::c_long, 0 as libc::c_long, 0 as libc::c_long, 0 as libc::c_long);
    }
  }

  // ── Probe-side watchpoint tracer child ─────────────────────────────────
  //
  // The debugger wants hardware watchpoints armed with NO long-term ptrace.
  // Arming a debug register requires ptrace (PTRACE_POKEUSER), so the probe's
  // service thread forks a SHORT-LIVED tracer child that, for every listed
  // thread, SEIZE → INTERRUPT → POKEUSER(DR0-3/DR7) → DETACH, then exits.
  // Once detached, the DRs stay armed; a hardware-watchpoint trap arrives as
  // a NATIVE SIGTRAP that the target thread's OWN probe handler already
  // converts into EXC_WATCHPOINT_HIT (no ptrace needed for the trap itself).
  // The child runs entirely on raw syscalls (no libc/TLS): it is forked from
  // the TLS-less service thread and must not touch the heap or glibc.

  // x86_64 raw syscall (libc::syscall ABI: rax=nr, rdi/rsi/rdx/r10/r8/r9).
  // `inline(never)`: keeps the `syscall` asm opaque to the optimizer so a
  // discarded result can never be DCE'd (a real syscall always has side
  // effects).
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn raw_syscall6(nr: u64, a1: u64, a2: u64, a3: u64, a4: u64, a5: u64, a6: u64) -> i64 {
    let r: i64;
    unsafe {
      core::arch::asm!(
          "syscall",
          inlateout("rax") nr => r,
          in("rdi") a1, in("rsi") a2, in("rdx") a3,
          in("r10") a4, in("r8") a5, in("r9") a6,
          lateout("rcx") _, lateout("r11") _,
          options(nostack),
      );
    }
    r
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(always)]
  unsafe fn raw_syscall4(nr: u64, a1: u64, a2: u64, a3: u64, a4: u64) -> i64 { unsafe { raw_syscall6(nr, a1, a2, a3, a4, 0, 0) } }

  // Raw `mprotect` on the probe's own address space (in-target, no libc/TLS):
  // used to lift a read-only page to writable for a code/text write and then
  // restore its original protection.  Returns 0 on success, negative errno.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn raw_mprotect(addr: usize, len: usize, prot: u32) -> i64 { unsafe { raw_syscall4(libc::SYS_mprotect as u64, addr as u64, len as u64, prot as u64, 0) } }

  // Raw `mmap` on the probe's own address space (in-target): anonymous RWX
  // so injected code/data are directly writable; `hint` is passed through
  // so near-allocations can steer toward a wanted base.  Returns the mapped
  // base address or negative errno (MAP_FAILED = -1).
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn raw_mmap(hint: u64, len: u64) -> i64 {
    unsafe {
      raw_syscall6(
        libc::SYS_mmap as u64,
        hint,
        len,
        7,     // PROT_READ|PROT_WRITE|PROT_EXEC
        0x22,  // MAP_PRIVATE|MAP_ANONYMOUS
        !0u64, // fd = -1
        0,
      )
    }
  }

  // Raw `munmap` on the probe's own address space (in-target).
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn raw_munmap(addr: u64, len: u64) -> i64 { unsafe { raw_syscall4(libc::SYS_munmap as u64, addr, len, 0, 0) } }

  // i386 raw syscall (int 0x80: eax=nr, ebx/ecx/edx/esi/edi/ebp).
  #[cfg(target_arch = "x86")]
  #[inline(always)]
  unsafe fn raw_syscall6(nr: u32, a1: u32, a2: u32, a3: u32, a4: u32, a5: u32, a6: u32) -> i32 {
    let r = unsafe { int80x6(nr, a1, a2, a3, a4, a5, a6) };
    r
  }

  #[cfg(target_arch = "x86")]
  #[inline(always)]
  unsafe fn raw_syscall4(nr: u32, a1: u32, a2: u32, a3: u32, a4: u32) -> i32 { unsafe { int80x6(nr, a1, a2, a3, a4, 0, 0) } }

  // Raw `mprotect` (i386 twin; int 0x80 ebx/ecx/edx = addr/len/prot).
  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn raw_mprotect(addr: usize, len: usize, prot: u32) -> i32 { unsafe { raw_syscall4(libc::SYS_mprotect as u32, addr as u32, len as u32, prot as u32, 0) } }

  // Raw `mmap2` (i386 SYS_mmap2=192): anonymous RWX mapping, `hint` passed
  // through; mmap2's length is page-granular and an anonymous offset is
  // ignored.  Returns the mapped base address or negative errno.
  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn raw_mmap(hint: u32, len: u32) -> i32 {
    unsafe {
      int80x6(
        192, hint, len, 7,          // PROT_READ|PROT_WRITE|PROT_EXEC
        0x22,       // MAP_PRIVATE|MAP_ANONYMOUS
        0xffffffff, // fd = -1
        0,
      ) as i32
    }
  }

  // Raw `munmap` (i386 SYS_munmap=91).
  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn raw_munmap(addr: u32, len: u32) -> i32 { unsafe { raw_syscall4(libc::SYS_munmap as u32, addr, len, 0, 0) } }

  // ptrace request constants (common across arches).
  const PTRACE_SEIZE: u32 = 0x4206;
  const PTRACE_INTERRUPT: u32 = 0x4207;
  const PTRACE_DETACH: u32 = 0x11;
  const PTRACE_POKEUSER: u32 = 0x6;
  const PTRACE_PEEKUSER: u32 = 0x3;

  // Fork the tracer child via raw `clone` (SIGCHLD only, like fork(2)).
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn raw_fork() -> i64 {
    unsafe {
      raw_syscall6(57 /* SYS_clone */, libc::SIGCHLD as u64, 0, 0, 0, 0, 0)
    }
  }

  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn raw_fork() -> i32 {
    unsafe {
      raw_syscall6(120 /* SYS_clone */, libc::SIGCHLD as u32, 0, 0, 0, 0, 0)
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn raw_waitpid(pid: i64, status: *mut i32, options: u32) -> i64 {
    unsafe {
      raw_syscall4(61 /* SYS_wait4 */, pid as u64, status as u64, options as u64, 0)
    }
  }

  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn raw_waitpid(pid: i32, status: *mut i32, options: u32) -> i32 {
    unsafe {
      raw_syscall4(114 /* SYS_wait4 */, pid as u32, status as u32, options as u32, 0)
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn wait_for_tracee_stop(tid: i64, budget: &mut usize) -> bool {
    let mut status: i32 = 0;
    loop {
      let r = unsafe { raw_waitpid(tid, &mut status, 1 | 2) };
      if r == tid {
        return (status & 0xff) == 0x7f;
      }
      if *budget == 0 {
        return false;
      }
      *budget -= 1;
      unsafe { io_nanosleep_us(2000) };
    }
  }

  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn wait_for_tracee_stop(tid: i32, budget: &mut usize) -> bool {
    let mut status: i32 = 0;
    loop {
      let r = unsafe { raw_waitpid(tid, &mut status, 1 | 2) };
      if r == tid {
        return (status & 0xff) == 0x7f;
      }
      if *budget == 0 {
        return false;
      }
      *budget -= 1;
      unsafe { io_nanosleep_us(2000) };
    }
  }

  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn raw_exit(code: u64) -> ! {
    core::arch::asm!("syscall", in("rax") 60u64, in("rdi") code, options(noreturn));
  }

  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn raw_exit(code: u32) -> ! {
    core::arch::asm!("int 0x80", in("eax") 1u32, in("ebx") code, options(noreturn));
  }

  /// Read the SHM pointer + trail fields; the child uses a bare pointer into
  /// the shared region that is valid in the forked process (fork preserves the
  /// mapping).  Raw ptrace wrapper returning raw syscall result.
  #[cfg(target_arch = "x86_64")]
  #[inline(always)]
  unsafe fn raw_ptrace(request: u64, pid: u64, addr: u64, data: u64) -> i64 {
    unsafe {
      raw_syscall4(101 /* SYS_ptrace */, request, pid, addr, data)
    }
  }

  #[cfg(target_arch = "x86")]
  #[inline(always)]
  unsafe fn raw_ptrace(request: u32, pid: u32, addr: u32, data: u32) -> i32 {
    unsafe {
      raw_syscall4(26 /* SYS_ptrace */, request, pid, addr, data)
    }
  }

  /// Body of the tracer child.  `shared` is the SHM pointer (valid in the
  /// forked process).  Arms (or clears) DR0-3/DR7 on every listed thread.
  /// Only raw syscalls — no libc, no heap.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn tracer_child_main(shared: *mut SharedMem, ctl: u32) -> ! {
    let s = &mut *shared;
    // Deepest-progress stage marker + the raw thread_count read, written as
    // the child's FIRST actions (survives a crash or hang anywhere later).
    s.tracer_stage = TR_STAGE_ENTER;
    s.tracer_seen = s.thread_count;
    let clear = ctl == TR_CTL_CLEAR;
    let read = ctl == TR_CTL_READ;
    let dr0 = s.dr0;
    let dr1 = s.dr1;
    let dr2 = s.dr2;
    let dr3 = s.dr3;
    let dr7 = if clear { 0 } else { s.dr7 };
    if read {
      s.hw_read_valid = 0;
      s.hw_read_tid = 0;
    }
    let n = (s.thread_count as usize).min(512);
    // Read the manifest in place: the former 4 KiB stack snapshot of
    // thread_ids corrupted the raw-clone child's 16 KiB service stack
    // (manifest read back correctly host-side, but the child read zeros).
    s.tracer_raw_tid = s.thread_ids[0] as u32;
    let mut first_tid = 0u32;
    let mut k = 0;
    while k < n {
      if s.thread_ids[k] != 0 {
        first_tid = s.thread_ids[k] as u32;
        break;
      }
      k += 1;
    }
    s.tracer_n = n as u32;
    s.tracer_first_tid = first_tid;
    s.tracer_stage = TR_STAGE_MANIFEST;
    let first_tid_dbg = s.thread_ids[0] as u32;
    let mut verified = 0u32;
    let mut skipped = 0u32;
    let mut err = 0u32;
    let mut first_fail_tid = 0u32;
    let mut wait_budget = 1000usize;
    let mut j = 0;
    while j < n {
      let tid = s.thread_ids[j] as u64;
      j += 1;
      if tid == 0 {
        continue;
      }
      s.tracer_stage = TR_STAGE_LOOP;
      let dbg_this = tid as u32 == first_tid_dbg;
      let mut seized = false;
      let mut attempt = 0;
      while attempt < 100 {
        if dbg_this {
          unsafe { tracer_substep_log(b"seize", tid as u32, 0) };
        }
        let r = unsafe {
          raw_ptrace(PTRACE_SEIZE as u64, tid, 0, 0x0000_0008 /* PTRACE_O_TRACECLONE */)
        };
        if dbg_this {
          unsafe { tracer_substep_log(b"seize_r", tid as u32, if r < 0 { (-r) as u32 } else { 0 }) };
        }
        if r == 0 {
          seized = true;
          break;
        }
        if r == -1 || r == -2 {
          unsafe {
            io_nanosleep_us(2000);
          }
          attempt += 1;
        } else {
          if err == 0 && r < 0 {
            err = (-r) as u32;
          }
          break;
        }
      }
      if !seized {
        unsafe { tracer_substep_log(b"seize_fail", tid as u32, err) };
        if first_fail_tid == 0 {
          first_fail_tid = tid as u32;
        }
        skipped += 1;
        continue;
      }
      if dbg_this {
        unsafe { tracer_substep_log(b"interrupt", tid as u32, 0) };
      }
      let _ = unsafe { raw_ptrace(PTRACE_INTERRUPT as u64, tid, 0, 0) };
      if dbg_this {
        unsafe { tracer_substep_log(b"stop_wait", tid as u32, wait_budget as u32) };
      }
      if !unsafe { wait_for_tracee_stop(tid as i64, &mut wait_budget) } {
        let _ = unsafe { raw_ptrace(PTRACE_DETACH as u64, tid, 0, 0) };
        if err == 0 {
          err = libc::ETIMEDOUT as u32;
        }
        if first_fail_tid == 0 {
          first_fail_tid = tid as u32;
        }
        skipped += 1;
        continue;
      }
      if dbg_this {
        unsafe { tracer_substep_log(if read { b"peek_read" } else { b"poke" }, tid as u32, 0) };
      }
      let mut poke_ok = true;
      let mut live = [0i64; 4];
      if read {
        for slot in 0..4 {
          let mut value: i64 = 0;
          let r = unsafe { raw_ptrace(PTRACE_PEEKUSER as u64, tid, U_DEBUGREG + U_DR_STEP * slot, (&mut value as *mut i64) as u64) };
          if r != 0 {
            poke_ok = false;
            if err == 0 && r < 0 {
              err = (-r) as u32;
            }
          }
          live[slot as usize] = value;
        }
      } else {
        let pokes = [(U_DEBUGREG + U_DR_STEP * 0, dr0), (U_DEBUGREG + U_DR_STEP * 1, dr1), (U_DEBUGREG + U_DR_STEP * 2, dr2), (U_DEBUGREG + U_DR_STEP * 3, dr3), (U_DEBUGREG + U_DR7_OFF, dr7)];
        for (addr, val) in pokes {
          let r = unsafe { raw_ptrace(PTRACE_POKEUSER as u64, tid, addr, val) };
          if r != 0 {
            poke_ok = false;
            if err == 0 && r < 0 {
              err = (-r) as u32;
            }
          }
        }
      }
      if !poke_ok {
        if first_fail_tid == 0 {
          first_fail_tid = tid as u32;
        }
        unsafe { siglog(b"[mrm] tracer: debug-register access failed\n") };
      }
      let mut back: i64 = 0;
      let pr = unsafe { raw_ptrace(PTRACE_PEEKUSER as u64, tid, U_DEBUGREG + U_DR7_OFF, (&mut back as *mut i64) as u64) };
      if pr != 0 {
        if first_fail_tid == 0 {
          first_fail_tid = tid as u32;
        }
        unsafe { siglog(b"[mrm] tracer: PEEKUSER failed\n") };
        if err == 0 && pr < 0 {
          err = (-pr) as u32;
        }
      }
      if read && poke_ok && pr == 0 && s.hw_read_valid == 0 && (back as u64) & 0x55 != 0 {
        s.hw_read_dr0_lo = live[0] as u32;
        s.hw_read_dr0_hi = (live[0] >> 32) as u32;
        s.hw_read_dr1_lo = live[1] as u32;
        s.hw_read_dr1_hi = (live[1] >> 32) as u32;
        s.hw_read_dr2_lo = live[2] as u32;
        s.hw_read_dr2_hi = (live[2] >> 32) as u32;
        s.hw_read_dr3_lo = live[3] as u32;
        s.hw_read_dr3_hi = (live[3] >> 32) as u32;
        s.hw_read_dr7_lo = back as u32;
        s.hw_read_dr7_hi = (back >> 32) as u32;
        s.hw_read_tid = tid as u32;
        s.hw_read_valid = 1;
      }
      let confirmed = poke_ok && pr == 0 && (!read || s.hw_read_valid != 0 || (back as u64) & 0x55 == 0) && (!read || back == dr7 as i64 || (back as u64) & 0x55 != 0);
      if read && (back as u64) & 0x55 == 0 {
        verified += 1;
      } else if confirmed {
        verified += 1;
      } else {
        skipped += 1;
      }
      if dbg_this {
        unsafe { tracer_substep_log(b"detach", tid as u32, 0) };
      }
      let _ = unsafe { raw_ptrace(PTRACE_DETACH as u64, tid, 0, 0) };
    }
    if first_fail_tid != 0 {
      s.tracer_raw_tid = first_fail_tid;
    }
    s.tracer_stage = TR_STAGE_DONE;
    s.tracer_verified = verified;
    s.tracer_skipped = skipped;
    s.tracer_errno = err;
    unsafe { raw_exit(0) }
  }

  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn tracer_child_main(shared: *mut SharedMem, ctl: u32) -> ! {
    let s = &mut *shared;
    // Deepest-progress stage marker + the raw thread_count read, written as
    // the child's FIRST actions (survives a crash or hang anywhere later).
    s.tracer_stage = TR_STAGE_ENTER;
    s.tracer_seen = s.thread_count;
    let clear = ctl == TR_CTL_CLEAR;
    let read = ctl == TR_CTL_READ;
    let dr0 = s.dr0 as u32;
    let dr1 = s.dr1 as u32;
    let dr2 = s.dr2 as u32;
    let dr3 = s.dr3 as u32;
    let dr7 = if clear { 0 } else { (s.dr7 & 0xFFFF_FFFF) as u32 };
    if read {
      s.hw_read_valid = 0;
      s.hw_read_tid = 0;
    }
    let n = (s.thread_count as usize).min(512);
    s.tracer_raw_tid = s.thread_ids[0] as u32;
    let mut first_tid = 0u32;
    let mut k = 0;
    while k < n {
      if s.thread_ids[k] != 0 {
        first_tid = s.thread_ids[k] as u32;
        break;
      }
      k += 1;
    }
    s.tracer_n = n as u32;
    s.tracer_first_tid = first_tid;
    s.tracer_stage = TR_STAGE_MANIFEST;
    let first_tid_dbg = s.thread_ids[0] as u32;
    let mut verified = 0u32;
    let mut skipped = 0u32;
    let mut err = 0u32;
    let mut first_fail_tid = 0u32;
    let mut wait_budget = 1000usize;
    let mut j = 0;
    while j < n {
      let tid = s.thread_ids[j] as u32;
      j += 1;
      if tid == 0 {
        continue;
      }
      s.tracer_stage = TR_STAGE_LOOP;
      let dbg_this = tid == first_tid_dbg;
      let mut seized = false;
      let mut attempt = 0;
      while attempt < 100 {
        if dbg_this {
          unsafe { tracer_substep_log(b"seize", tid, 0) };
        }
        let r = unsafe { raw_ptrace(PTRACE_SEIZE, tid, 0, 0x0000_0008) };
        if dbg_this {
          unsafe { tracer_substep_log(b"seize_r", tid, if r < 0 { (-r) as u32 } else { 0 }) };
        }
        if r == 0 {
          seized = true;
          break;
        }
        if r == -1 || r == -2 {
          unsafe {
            io_nanosleep_us(2000);
          }
          attempt += 1;
        } else {
          if err == 0 && r < 0 {
            err = (-r) as u32;
          }
          break;
        }
      }
      if !seized {
        unsafe { tracer_substep_log(b"seize_fail", tid, err) };
        if first_fail_tid == 0 {
          first_fail_tid = tid;
        }
        skipped += 1;
        continue;
      }
      if dbg_this {
        unsafe { tracer_substep_log(b"interrupt", tid, 0) };
      }
      let _ = unsafe { raw_ptrace(PTRACE_INTERRUPT, tid, 0, 0) };
      if dbg_this {
        unsafe { tracer_substep_log(b"stop_wait", tid, wait_budget as u32) };
      }
      if !unsafe { wait_for_tracee_stop(tid as i32, &mut wait_budget) } {
        let _ = unsafe { raw_ptrace(PTRACE_DETACH, tid, 0, 0) };
        if err == 0 {
          err = libc::ETIMEDOUT as u32;
        }
        if first_fail_tid == 0 {
          first_fail_tid = tid;
        }
        skipped += 1;
        continue;
      }
      if dbg_this {
        unsafe { tracer_substep_log(if read { b"peek_read" } else { b"poke" }, tid, 0) };
      }
      let mut poke_ok = true;
      let mut live = [0i32; 4];
      if read {
        for slot in 0..4 {
          let mut value: i32 = 0;
          let r = unsafe { raw_ptrace(PTRACE_PEEKUSER, tid, (U_DEBUGREG + U_DR_STEP * slot) as u32, (&mut value as *mut i32) as u32) };
          if r != 0 {
            poke_ok = false;
            if err == 0 && r < 0 {
              err = (-r) as u32;
            }
          }
          live[slot as usize] = value;
        }
      } else {
        let pokes = [((U_DEBUGREG + U_DR_STEP * 0) as u32, dr0), ((U_DEBUGREG + U_DR_STEP * 1) as u32, dr1), ((U_DEBUGREG + U_DR_STEP * 2) as u32, dr2), ((U_DEBUGREG + U_DR_STEP * 3) as u32, dr3), ((U_DEBUGREG + U_DR7_OFF) as u32, dr7)];
        for (addr, val) in pokes {
          let r = unsafe { raw_ptrace(PTRACE_POKEUSER, tid, addr, val) };
          if r != 0 {
            poke_ok = false;
            if err == 0 && r < 0 {
              err = (-r) as u32;
            }
          }
        }
      }
      if !poke_ok {
        if first_fail_tid == 0 {
          first_fail_tid = tid;
        }
        unsafe { siglog(b"[mrm] tracer: debug-register access failed\n") };
      }
      let mut back: i32 = 0;
      let pr = unsafe { raw_ptrace(PTRACE_PEEKUSER, tid, (U_DEBUGREG + U_DR7_OFF) as u32, (&mut back as *mut i32) as u32) };
      if pr != 0 {
        if first_fail_tid == 0 {
          first_fail_tid = tid;
        }
        unsafe { siglog(b"[mrm] tracer: PEEKUSER failed\n") };
        if err == 0 && pr < 0 {
          err = (-pr) as u32;
        }
      }
      if read && poke_ok && pr == 0 && s.hw_read_valid == 0 && (back as u32) & 0x55 != 0 {
        s.hw_read_dr0_lo = live[0] as u32;
        s.hw_read_dr0_hi = 0;
        s.hw_read_dr1_lo = live[1] as u32;
        s.hw_read_dr1_hi = 0;
        s.hw_read_dr2_lo = live[2] as u32;
        s.hw_read_dr2_hi = 0;
        s.hw_read_dr3_lo = live[3] as u32;
        s.hw_read_dr3_hi = 0;
        s.hw_read_dr7_lo = back as u32;
        s.hw_read_dr7_hi = 0;
        s.hw_read_tid = tid;
        s.hw_read_valid = 1;
      }
      let confirmed = poke_ok && pr == 0 && (!read || s.hw_read_valid != 0 || (back as u32) & 0x55 == 0) && (!read || (back as u32) == dr7 || (back as u32) & 0x55 != 0);
      if read && (back as u32) & 0x55 == 0 {
        verified += 1;
      } else if confirmed {
        verified += 1;
      } else {
        skipped += 1;
      }
      if dbg_this {
        unsafe { tracer_substep_log(b"detach", tid, 0) };
      }
      let _ = unsafe { raw_ptrace(PTRACE_DETACH, tid, 0, 0) };
    }
    if first_fail_tid != 0 {
      s.tracer_raw_tid = first_fail_tid;
    }
    s.tracer_stage = TR_STAGE_DONE;
    s.tracer_verified = verified;
    s.tracer_skipped = skipped;
    s.tracer_errno = err;
    unsafe { raw_exit(0) }
  }

  /// Run one tracer round for an arm, clear, or live read request.
  /// Called from the service thread when it observes a non-zero
  /// `tracer_ctl`.  Forks the child, grants ptrace access to every non-service
  /// thread, waits for the child to finish, then updates SHM state/ack and
  /// clears `tracer_pid`.  Only raw syscalls (this is the TLS-less service
  /// thread).
  #[inline(never)]
  unsafe fn run_tracer_round(shared: *mut SharedMem) {
    let s = &mut *shared;
    let ctl = s.tracer_ctl;
    let seq = s.tracer_seq;
    if ctl == TR_CTL_IDLE {
      return;
    }
    // Claim the round: mark busy and clear the pending control so a
    // re-delivered poke doesn't fork twice.  The debugger re-sets ctl for
    // the next round.
    s.tracer_state = TR_STATE_BUSY;
    s.tracer_ctl = TR_CTL_IDLE;
    let child = unsafe { raw_fork() };
    s.tracer_fork_ret = child as u32;
    if child == 0 {
      // Child: run the arm/clear/read pass and never return.
      unsafe { tracer_child_main(shared, ctl) }
    }
    if child < 0 {
      s.tracer_state = TR_STATE_FAIL;
      s.tracer_ack = seq;
      return;
    }
    // Parent (service thread): record the child pid so SIGIO handlers grant
    // it, then poke every non-service thread to trigger PR_SET_PTRACER.
    let tp = child as u32;
    s.tracer_pid = tp;
    let tgid = unsafe { libc::syscall(libc::SYS_getpid) as u32 };
    // Poke every non-service thread (excluding ourselves).
    for i in 0..s.thread_count.min(512) {
      let tid = s.thread_ids[i as usize] as u32;
      if tid == 0 || tid == s.service_tid {
        continue;
      }
      unsafe {
        libc::syscall(libc::SYS_tgkill, tgid as libc::c_long, tid as libc::c_long, libc::SIGIO as libc::c_long);
      }
      // Yield briefly so the handler can run its grant before we fork-run
      // (the child itself retries SEIZE for a short window anyway).
      unsafe {
        io_nanosleep_us(100);
      }
    }
    // Let the child arm (it shares our SHM and traces).  Wait for it to
    // exit (WUNTRACED = 2) so we can reap and clear tracer_pid.
    let mut status: i32 = 0;
    let mut waited = false;
    let mut timed_out = false;
    let deadline = 2_000_000u64;
    let mut waited_us = 0u64;
    let mut wait_ret0 = 0i64;
    while !waited {
      // WNOHANG is essential: a blocking waitpid lets a child that is grinding
      // through SEIZE retries hold the service thread (and therefore bulk I/O)
      // for far longer than the deadline below, which is only checked between
      // calls.  Poll instead so the budget is real and a failed round ends
      // promptly with TR_STATE_FAIL rather than a silent multi-second stall.
      let r = unsafe {
        raw_waitpid(child, &mut status, 2 | 1 /* WUNTRACED | WNOHANG */)
      };
      if wait_ret0 == 0 {
        wait_ret0 = r as i64;
        s.tracer_wait_ret0 = (r as i64 & 0xFFFF_FFFF) as u32;
      }
      if r == child {
        waited = true;
      } else if r < 0 {
        // ECHILD raced — child already reaped or never traced. Break.
        break;
      } else {
        // Still running (0) or interrupted; retry until the deadline.
        waited_us += 200;
        if waited_us > deadline {
          timed_out = true;
          break;
        }
        unsafe {
          service_bulk_io(s);
          io_nanosleep_us(200);
        }
      }
    }
    // Attempt to reap to avoid a zombie even if the wait above raced.
    // (In a raw-typed thread we don't have a libc SIGCHLD handler; the
    // kernel re-parents the child to init on exit, which reaps it.)
    s.tracer_child_reaped = if waited { 1 } else { 0 };
    s.tracer_child_status = status as u32;
    if timed_out {
      // No grant ever landed (e.g. a round was requested while parked).  Kill
      // the child so it cannot keep retrying SEIZE in the background, and fail
      // the round explicitly so the host never mistakes it for a successful
      // arm.  SIGKILL=9, ETIMEDOUT=110.
      #[cfg(target_arch = "x86_64")]
      let _ = unsafe { raw_syscall4(62 /* SYS_kill */, child as u64, 9, 0, 0) };
      #[cfg(target_arch = "x86")]
      let _ = unsafe { raw_syscall4(37 /* SYS_kill */, child as u32, 9, 0, 0) };
      s.tracer_pid = 0;
      s.tracer_errno = 110;
      s.tracer_state = TR_STATE_FAIL;
      s.tracer_ack = seq;
      return;
    }
    s.tracer_pid = 0;
    s.tracer_state = TR_STATE_OK;
    s.tracer_ack = seq;
  }

  /// Publish the complete target-thread manifest the fork-child tracer needs.
  /// The child reads `thread_count` / `thread_ids` to decide which threads to
  /// SEIZE→POKEUSER→DETACH, and the parent uses the same list for the SIGIO
  /// `PR_SET_PTRACER` grant pokes.  Enumeration is in-target (raw syscalls),
  /// so no host `/proc` read is involved.  The service thread itself is
  /// excluded — it must keep polling SHM while the round runs.
  #[inline(never)]
  unsafe fn svc_publish_tracer_manifest(s: &mut SharedMem) {
    let me: u32 = {
      #[cfg(target_arch = "x86_64")]
      {
        raw_gettid()
      }
      #[cfg(target_arch = "x86")]
      {
        let r = raw_syscall4(224 /* SYS_gettid32 */, 0, 0, 0, 0);
        r as u32
      }
    };
    let mut n: usize = 0;
    unsafe {
      svc_for_each_tid(me, |tid| {
        if n < s.thread_ids.len() {
          s.thread_ids[n] = tid as u64;
          n += 1;
        }
      });
    }
    s.thread_count = n as u32;
  }

  /// Poll the SHM watchpoint-tracer control word; run a tracer round if the
  /// debugger requested one.  Mirrors the `io_pending` service pattern.
  #[inline(never)]
  unsafe fn service_tracerctl(shared: *mut SharedMem) {
    let s = &mut *shared;
    if s.tracer_ctl != TR_CTL_IDLE {
      unsafe {
        svc_publish_tracer_manifest(s);
        run_tracer_round(shared);
      }
    }
  }

  /// Fault-safe bulk copy for the i686 probe via raw `process_vm_readv` /
  /// `process_vm_writev` (i386: 347/348) on the probe's own pid.
  ///
  /// The old path dereferenced target-space `addr` from this thread; a read
  /// at an unmapped/guard address raised SIGSEGV, which the probe handler
  /// then chained into Wine's ntdll `segv_handler`.  That handler's first
  /// instructions repoint `%fs` at a freshly allocated TEB — but this raw
  /// clone has no Win32 TEB, so `mov %eax,%fs` double-faults and kills the
  /// whole target.  (Observed live in a target core at 0xf7c58d3b after
  /// a bulk read at 0x0.)  `process_vm_*` walks the target page tables inside
  /// the kernel and returns -EFAULT instead, letting the host surface a clean
  /// error while the target stays alive.
  ///
  /// Returns bytes copied on success, negative errno on failure.
  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn raw_pvm_copy(op: u32, addr: usize, data: *mut u8, len: usize) -> i32 {
    let local_iov: [u32; 2] = [data as u32, len as u32];
    let remote_iov: [u32; 2] = [addr as u32, len as u32];
    let pid = unsafe { int80x6(20, 0, 0, 0, 0, 0, 0) }; // SYS_getpid (i386)
    if pid < 0 {
      return pid;
    }
    let nr = if op == IO_OP_READ { 347u32 } else { 348u32 };
    PVM_TRACE = [nr, pid as u32, local_iov.as_ptr() as u32, remote_iov.as_ptr() as u32];
    unsafe { int80x6(nr, pid as u32, local_iov.as_ptr() as u32, 1, remote_iov.as_ptr() as u32, 1, 0) }
  }

  /// Raw `process_vm_*` self-copy (x86_64 twin of the i386 `raw_pvm_copy`):
  /// walks our OWN page tables inside the kernel and returns -EFAULT instead
  /// of faulting this TLS-less service thread when the range spans an
  /// unmapped page.  Raw `syscall` instruction only — no libc, no TLS.
  /// Returns bytes copied on success, negative errno on failure.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn raw_pvm_copy(op: u32, addr: usize, data: *mut u8, len: usize) -> i32 {
    let nr = if op == IO_OP_READ { libc::SYS_process_vm_readv } else { libc::SYS_process_vm_writev };
    // Self-copy both directions: the SHM `io_data` is the local iovec
    // source/destination, `addr` the remote one.  readv copies `addr` →
    // `io_data` (fastest for the bulk-read path); writev pushes `io_data`
    // → `addr`.
    let mut local_iov: [u64; 2] = [data as u64, len as u64];
    let mut remote_iov: [u64; 2] = [addr as u64, len as u64];
    let pid: i64;
    core::arch::asm!(
        "syscall",
        inlateout("rax") libc::SYS_getpid as u64 => pid,
        out("rcx") _,
        out("r11") _,
        options(nostack),
    );
    if pid < 0 {
      return pid as i32;
    }
    let ret: i64;
    core::arch::asm!(
        "syscall",
        inlateout("rax") nr as u64 => ret,
        in("rdi") pid as u64,
        in("rsi") local_iov.as_mut_ptr() as u64,
        in("rdx") 1u64,
        in("r10") remote_iov.as_mut_ptr() as u64,
        in("r8") 1u64,
        in("r9") 0u64,
        out("rcx") _,
        out("r11") _,
        options(nostack),
    );
    ret as i32
  }

  /// The mapping the kernel reports holding `addr` right now: its end and its
  /// `PROT_*` bits, read out of this process's own `/proc/self/maps`.
  ///
  /// Fresh and self-read because both of the obvious alternatives are wrong
  /// here.  The host's `maps_table` is the host's view, republished on the
  /// host's schedule, so it can be older than the target's last `mmap` or
  /// `mprotect` -- and [`mprotect_write`] restores the protection it lifted,
  /// so restoring a stale one leaves a page a running target is still using with
  /// the wrong protection.  That is a fault in one of the target's own threads
  /// long after the write returned, which is the worst possible shape for this
  /// bug: nothing about it points back at the write.
  ///
  /// The service thread is the only caller, so the read buffer needs no lock.
  /// Returns `None` when `addr` is in no mapping, or when the maps file cannot
  /// be read -- either way the caller leaves the copy to answer with `EFAULT`.
  #[inline(never)]
  unsafe fn self_vma_at(addr: usize) -> Option<(usize, u32)> {
    const SELF_VMA_BUF_SZ: usize = 0x4000;
    static mut SELF_VMA_BUF: [u8; SELF_VMA_BUF_SZ] = [0u8; SELF_VMA_BUF_SZ];
    let bp = core::ptr::addr_of_mut!(SELF_VMA_BUF) as *mut u8;

    #[cfg(target_arch = "x86_64")]
    let fd = raw_syscall4(2 /* SYS_open */, SVC_MAPS_PATH.as_ptr() as u64, 0 /* O_RDONLY */, 0, 0);
    #[cfg(target_arch = "x86")]
    let fd = raw_syscall4(5 /* SYS_open */, SVC_MAPS_PATH.as_ptr() as u32, 0, 0, 0);
    if fd < 0 {
      return None;
    }

    let mut found: Option<(usize, u32)> = None;
    let mut carry = 0usize;
    'maps: loop {
      #[cfg(target_arch = "x86_64")]
      let n = raw_syscall4(0 /* SYS_read */, fd as u64, (bp as usize + carry) as u64, (SELF_VMA_BUF_SZ - carry) as u64, 0);
      #[cfg(target_arch = "x86")]
      let n = raw_syscall4(3 /* SYS_read */, fd as u32, (bp as usize + carry) as u32, (SELF_VMA_BUF_SZ - carry) as u32, 0);
      if n <= 0 {
        break;
      }
      let used = carry + n as usize;
      let mut start = 0usize;
      {
        let buf = core::slice::from_raw_parts(bp, used);
        loop {
          let Some(nl) = buf[start..used].iter().position(|&c| c == b'\n') else { break };
          let line = &buf[start..start + nl];
          start += nl + 1;
          // "start-end perms ...": sorted by start address, so a start past
          // `addr` proves there is no mapping holding it and ends the search.
          let (vma_start, i) = parse_hex_field(line, 0);
          if vma_start > addr as u64 {
            break 'maps;
          }
          if i >= line.len() || line[i] != b'-' {
            continue;
          }
          let (vma_end, j) = parse_hex_field(line, i + 1);
          if (addr as u64) < vma_end {
            let mut k = j;
            while k < line.len() && (line[k] == b' ' || line[k] == b'\t') {
              k += 1;
            }
            let perms = if k + 4 <= line.len() { &line[k..k + 4] } else { b"----" };
            // The same numbers `PROT_READ|PROT_WRITE|PROT_EXEC` are: a maps
            // file spells them as four characters, and every consumer in this
            // probe wants the bits.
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
            found = Some((vma_end as usize, prot));
            break 'maps;
          }
        }
      }
      // An incomplete last line is carried to the front of the buffer for the
      // next read; a line longer than the whole buffer would never parse, so
      // stop rather than read forever.
      let rest = used - start;
      if rest >= SELF_VMA_BUF_SZ {
        break;
      }
      if rest > 0 {
        core::ptr::copy(bp.add(start), bp, rest);
      }
      carry = rest;
    }

    #[cfg(target_arch = "x86_64")]
    let _ = raw_syscall4(3 /* SYS_close */, fd as u64, 0, 0, 0);
    #[cfg(target_arch = "x86")]
    let _ = raw_syscall4(6 /* SYS_close */, fd as u32, 0, 0, 0);
    found
  }

  /// pvm self-write that lifts a read-only target page in-target first.
  ///
  /// Each run of pages that needs lifting is mprotect'd to add `PROT_WRITE`,
  /// its own part of the payload is copied via raw `process_vm_writev`, and the
  /// run is restored to what the kernel says it had.  No host-side syscall
  /// anywhere, and no host-supplied protection either: the prot bits come from
  /// [`self_vma_at`], read here at write time, because the restore has to be
  /// the protection the pages actually have and not the one the host's maps
  /// snapshot remembers.
  ///
  /// Lifting is per mapping, not per write: a write spanning a read-only page
  /// and the writable page next to it would otherwise be lifted and restored
  /// as one run, and restoring the read-only page's prot over the writable one
  /// takes down a page the target is actively running on.
  ///
  /// Identical on both arches -- the raw syscalls it is built from differ only
  /// in their calling convention, which is already behind `raw_mprotect` /
  /// `raw_pvm_copy` / `raw_syscall4`.
  ///
  /// Returns bytes copied on success, negative errno (matches `raw_pvm_copy`).
  #[inline(never)]
  unsafe fn mprotect_write(shared: &mut SharedMem, addr: usize, len: usize) -> i32 {
    let lo = addr;
    let hi = addr + len;
    let mut copied = 0usize;
    let mut page = lo & !0xFFFusize;
    while page < hi {
      let Some((vma_end, prot)) = (unsafe { self_vma_at(page) }) else { break };
      let run_end = vma_end.min(hi);
      if run_end <= page {
        break;
      }
      let lift = (prot & libc::PROT_WRITE as u32) == 0;
      if lift {
        let r = unsafe { raw_mprotect(page, run_end - page, prot | libc::PROT_WRITE as u32) };
        if r < 0 {
          return r as i32;
        }
      }
      let from = lo.max(page);
      let to = hi.min(run_end);
      let r = if to > from {
        unsafe { raw_pvm_copy(IO_OP_WRITE, from, shared.io_data.as_mut_ptr().add(from - lo), to - from) }
      } else {
        0
      };
      if lift {
        unsafe { raw_mprotect(page, run_end - page, prot) };
      }
      if r < 0 {
        return r;
      }
      // `r` and not the run's width: a copy that stopped short has to come out
      // as a short copy at the end, not as a full one.
      copied += r as usize;
      // A mapping's end is page-aligned, so this is aligned whenever the loop
      // continues -- and it is never masked back, because a write that ends
      // mid-page would loop forever on the same run.
      page = run_end;
    }
    if copied == len {
      len as i32
    } else {
      // Negative, and not the byte count: a partial copy has to be
      // indistinguishable from a short read to the caller's `r == len` test,
      // and a positive errno there would read back as a success of exactly
      // that many bytes.
      -14 /* EFAULT: part of the range is in no mapping, so it was not written */
    }
  }

  /// Raw byte copy bootstrapping note: superseded by `raw_pvm_copy` on both
  /// arches — a direct pointer loop faults the whole process on an unmapped
  /// page.  Kept here as a reference only.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  #[allow(dead_code)]
  unsafe fn raw_copy(dst: *mut u8, src: *const u8, n: usize) {
    let mut d = dst;
    let mut s = src;
    let mut remaining = n;
    while remaining > 0 {
      core::ptr::write_volatile(d, core::ptr::read_volatile(s));
      d = d.add(1);
      s = s.add(1);
      remaining -= 1;
    }
  }

  // ── Bulk-I/O service thread ─────────────────────────────────────────────
  //
  // Wine/multithreaded targets do not reliably run the probe's SIGIO handler:
  // the kernel parks a process- or thread-directed SIGIO on whatever thread it
  // picks, and if that thread is wedged in a futex/ntsync sleep it never
  // returns to user mode, so `io_done` is never set and every host read times
  // out.  Instead of depending on signal delivery, an always-running service
  // thread polls `io_pending` directly and services requests with no signals
  // at all.  The injector spawns it at attach time as an untraced raw `clone`
  // thread.  Avoid TLS-dependent state and heap allocation here: this path is
  // limited to atomics, raw pointer copies, raw syscalls, and the narrow libc
  // wrappers already used for gettid, diagnostics and clock control.

  /// Absolute-deadline `clock_nanosleep` via libc clock shims.
  ///
  /// The timespec lives in `PARK_SLEEP_TS` (probe .bss, keyed `tid & 4095`) —
  /// NOT on the stack.  The service thread's own loop sleep is interruptible by
  /// a nested delivery (it handles SIGIO/SIGUSR1 while a drain is in flight);
  /// the kernel builds that frame BELOW the current rsp, which overwrites a
  /// stack-held timespec, and the SA_RESTARTed syscall then re-reads garbage
  /// and never completes.  A .bss slot is out of every frame zone — same
  /// rationale that already hardens the park-loop sleep.  Slot collisions
  /// (tid&4095) merely share a harmless sleep buffer.  libc shims (not raw
  /// probe-owned syscalls) keep Wine's syscall dispatch from clobbering
  /// caller-saved registers here too.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn io_nanosleep_us(us: u64) {
    // Absolute-deadline sleep (clock_nanosleep, TIMER_ABSTIME): the kernel
    // tracks the expiry internally, so a nested delivery can never make a
    // restarted sleep re-read a corrupted timespec and stall forever.
    let idx = (proc_thread_self_tid() as usize) & 4095;
    let ts = &mut *core::ptr::addr_of_mut!(PARK_SLEEP_TS[idx]);
    let ts_ptr = ts as *mut [u64; 2] as *mut libc::timespec;
    libc::clock_gettime(libc::CLOCK_MONOTONIC, ts_ptr);
    (*ts_ptr).tv_sec += (us / 1_000_000) as libc::time_t;
    (*ts_ptr).tv_nsec += (us % 1_000_000) as libc::c_long * 1_000;
    if (*ts_ptr).tv_nsec >= 1_000_000_000 {
      (*ts_ptr).tv_sec += (*ts_ptr).tv_nsec / 1_000_000_000;
      (*ts_ptr).tv_nsec %= 1_000_000_000;
    }
    libc::clock_nanosleep(
      libc::CLOCK_MONOTONIC,
      1,
      ts_ptr,
      core::ptr::null_mut(),
    );
  }

  /// Per-thread (keyed by `tid & 4095`) timespec slots for the park-loop
  /// sleep.  Parked threads sleeping in the fallback path may take a nested
  /// signal; the kernel builds that frame BELOW the current rsp, so a
  /// timespec held as a stack local is overwritten by the frame and the
  /// SA_RESTARTed nanosleep re-reads garbage and never completes.  Holding it
  /// in .bss keeps it out of every frame zone.  Only the thread matching the
  /// slot's key may write its own slots (same tid-key convention as
  /// `PARKED_TAB`/`ALT_SLOT_TAB`); a slot collision merely shares a harmless
  /// 50 ms sleep buffer between two threads.
  static mut PARK_SLEEP_TS: [[u64; 2]; 4096] = [[0u64; 2]; 4096];

  /// Park-loop absolute-deadline `clock_nanosleep` with the timespec in
  /// `PARK_SLEEP_TS` (probe .bss) instead of the stack, so a nested signal
  /// frame can never corrupt the sleep deadline.  Both park paths and the
  /// service/tracer sleep path use the same libc clock shims; no probe-owned
  /// raw clock syscall remains on a target-thread path.
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn park_nanosleep_us(us: u64) {
    // Absolute-deadline sleep (clock_nanosleep, TIMER_ABSTIME) sharing the
    // io_nanosleep_us deadline logic: now + us as a CLOCK_MONOTONIC deadline
    // so interruption can never lose the remainder of the sleep.
    let idx = (proc_thread_self_tid() as usize) & 4095;
    let ts = &mut *core::ptr::addr_of_mut!(PARK_SLEEP_TS[idx]);
    let ts_ptr = ts as *mut [u64; 2] as *mut libc::timespec;
    libc::clock_gettime(libc::CLOCK_MONOTONIC, ts_ptr);
    (*ts_ptr).tv_sec += (us / 1_000_000) as libc::time_t;
    (*ts_ptr).tv_nsec += (us % 1_000_000) as libc::c_long * 1_000;
    if (*ts_ptr).tv_nsec >= 1_000_000_000 {
      (*ts_ptr).tv_sec += (*ts_ptr).tv_nsec / 1_000_000_000;
      (*ts_ptr).tv_nsec %= 1_000_000_000;
    }
    libc::clock_nanosleep(
      libc::CLOCK_MONOTONIC,
      1,
      ts_ptr,
      core::ptr::null_mut(),
    );
  }

  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn io_nanosleep_us(us: u64) {
    // Same .bss timespec rationale as the x86_64 twin (see above): keep the
    // sleep's restart state out of every signal-frame zone.  Absolute-deadline
    // clock_nanosleep (SYS 267, TIMER_ABSTIME), invoked through the int80x6
    // stub (esi/edi cannot be inline-asm operands on i386), so interruption
    // can never lose the remainder of the sleep.  i386 timespecs are 32-bit
    // fields, so the .bss slot is addressed as two u32s (sec [0], nsec [4]).
    let idx = ((raw_syscall4(224 /* SYS_gettid32 */, 0, 0, 0, 0) as u32) as usize) & 4095;
    let ts = &mut *core::ptr::addr_of_mut!(PARK_SLEEP_TS[idx]);
    let p = ts.as_mut_ptr() as *mut u32;
    raw_syscall4(265 /* SYS_clock_gettime (i386) */, 1 /* CLOCK_MONOTONIC */, p as u32, 0, 0);
    let mut dsec = core::ptr::read_volatile(p) as u64;
    let mut dnsec = core::ptr::read_volatile(p.add(1)) as u64;
    dsec += us / 1_000_000;
    dnsec += (us % 1_000_000) * 1_000;
    if dnsec >= 1_000_000_000 {
      dsec += dnsec / 1_000_000_000;
      dnsec %= 1_000_000_000;
    }
    core::ptr::write_volatile(p, dsec as u32);
    core::ptr::write_volatile(p.add(1), dnsec as u32);
    raw_syscall4(267 /* SYS_clock_nanosleep (i386) */, 1 /* CLOCK_MONOTONIC */, 1 /* TIMER_ABSTIME */, p as u32, 0 /* remain = NULL */);
  }

  /// i386 twin of `park_nanosleep_us` (see the x86_64 one): timespec in
  /// `PARK_SLEEP_TS` probe .bss keyed by `tid & 4095`, raw `int 0x80`
  /// clock_nanosleep (SYS 267, absolute TIMER_ABSTIME deadline).
  /// `raw_gettid` here is the i386 SYS_gettid32 wrapper.
  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn park_nanosleep_us(us: u64) {
    // i386 twin: absolute-deadline clock_nanosleep (SYS 267, TIMER_ABSTIME) via
    // the int80x6 stub (esi/edi cannot be inline-asm operands on i386),
    // timespec in `PARK_SLEEP_TS` probe .bss keyed by `tid & 4095`, raw
    // `int 0x80`.  i386 timespecs are 32-bit fields (sec [0], nsec [4]).
    let idx = ((raw_syscall4(224 /* SYS_gettid32 */, 0, 0, 0, 0) as u32) as usize) & 4095;
    let ts = &mut *core::ptr::addr_of_mut!(PARK_SLEEP_TS[idx]);
    let p = ts.as_mut_ptr() as *mut u32;
    raw_syscall4(265 /* SYS_clock_gettime (i386) */, 1 /* CLOCK_MONOTONIC */, p as u32, 0, 0);
    let mut dsec = core::ptr::read_volatile(p) as u64;
    let mut dnsec = core::ptr::read_volatile(p.add(1)) as u64;
    dsec += us / 1_000_000;
    dnsec += (us % 1_000_000) * 1_000;
    if dnsec >= 1_000_000_000 {
      dsec += dnsec / 1_000_000_000;
      dnsec %= 1_000_000_000;
    }
    core::ptr::write_volatile(p, dsec as u32);
    core::ptr::write_volatile(p.add(1), dnsec as u32);
    raw_syscall4(267 /* SYS_clock_nanosleep (i386) */, 1 /* CLOCK_MONOTONIC */, 1 /* TIMER_ABSTIME */, p as u32, 0 /* remain = NULL */);
  }

  /// Exit only THIS thread via the raw `exit` syscall (never call libc here).
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn io_thread_exit() -> ! {
    core::arch::asm!("syscall", in("rax") 60u64, in("rdi") 0u64, options(noreturn));
  }

  /// Raw `SYS_gettid` for the raw-clone service thread.  The libc `gettid`
  /// wrapper is a glibc call: on x86_64 targets it stalls the thread before
  /// it ever reaches the poll loop (observed live: IO_THREAD_SPAWNED set but
  /// service_tid never written).  This thread must not touch libc — use the
  /// syscall directly.
  #[cfg(target_arch = "x86_64")]
  #[inline(always)]
  unsafe fn raw_gettid() -> u32 {
    let tid: u64;
    core::arch::asm!(
        "syscall",
        inlateout("rax") 186u64 => tid,
        lateout("rcx") _,
        lateout("r11") _,
        options(nostack),
    );
    tid as u32
  }

  // ── In-target park pokes ────────────────────────────────────────────────
  //
  // Cooperative pause needs a SIGIO delivered to every target thread so its
  // own handler parks it.  With the host forbidden from /proc reads and
  // kill(2) against the target after attach, the SERVICE thread does the
  // pokes from inside the process: raw open("/proc/self/task") + getdents64
  // enumeration, then per-thread tgkill(SIGIO).  `parked_expected` is
  // published into SHM so the host can wait for the full drain without ever
  // counting threads itself.

  const SVC_TASK_PATH: &[u8] = b"/proc/self/task\0";
  const SVC_MAPS_PATH: &[u8] = b"/proc/self/maps\0";
  // Test-only override of the maps source (host-side unit tests feed a
  // synthetic >1024-region file to exercise the truncation path).  Plain
  // static, no TLS — never touched in a real target where it stays None and
  // the code path is byte-identical to before.
  #[cfg(test)]
  pub(crate) static TEST_MAPS_PATH: std::sync::Mutex<Option<Vec<u8>>> = std::sync::Mutex::new(None);
  #[cfg(target_arch = "x86_64")]
  const SVC_SIGIO_NR: u32 = 29; // x86_64 SIGIO
  #[cfg(target_arch = "x86")]
  const SVC_SIGIO_NR: u32 = 29; // i386 SIGIO (NOT 23 — that's SIGURG; the park
  // poke must target the probe's installed handler)

  /// Raw write(2) for the TLS-less service thread (no libc).  The trace file
  /// is written FIRST (see `siglog`): diagnostics must survive a dead stderr.
  /// The stderr write is guarded by a RAW `poll` (SYS_poll) so a readerless
  /// console pipe can never raise SIGPIPE and terminate the target — the
  /// `fault_recorded=0`/`fault_ring=0` death signature that a panic's own
  /// report path (and every `[probe]` diag line) would otherwise trigger.
  /// `libc::poll` is deliberately not used: it touches errno/TLS.
  #[cfg(target_arch = "x86_64")]
  unsafe fn svc_write(msg: &[u8]) {
    if unsafe { ring_diag(msg) } {
      return;
    }
    let fd = unsafe { trace_fd() };
    if fd >= 0 {
      let _ = raw_syscall4(1 /* SYS_write */, fd as u64, msg.as_ptr() as u64, msg.len() as u64, 0);
    }
    let mut pfd = [0u8; 8]; // pollfd{fd:i32, events:i16, revents:i16}
    unsafe { core::ptr::write_volatile(pfd.as_mut_ptr().cast::<u32>(), 2u32) }; // fd = 2
    unsafe { core::ptr::write_volatile(pfd.as_mut_ptr().add(4) as *mut u16, 4u16) }; // POLLOUT
    let r = unsafe { raw_syscall4(7 /* SYS_poll */, pfd.as_mut_ptr() as u64, 1, 0, 0) } as i64;
    let revents = unsafe { core::ptr::read_volatile(pfd.as_ptr().add(6) as *const u16) };
    if r > 0 && revents & 0x28 /* POLLERR|POLLNVAL */ == 0 {
      let _ = raw_syscall4(1 /* SYS_write */, 2, msg.as_ptr() as u64, msg.len() as u64, 0);
    }
  }
  #[cfg(target_arch = "x86")]
  unsafe fn svc_write(msg: &[u8]) {
    if unsafe { ring_diag(msg) } {
      return;
    }
    let fd = unsafe { trace_fd() };
    if fd >= 0 {
      let _ = raw_syscall4(4 /* SYS_write */, fd as u32, msg.as_ptr() as u32, msg.len() as u32, 0);
    }
    let mut pfd = [0u8; 8]; // pollfd{fd:i32, events:i16, revents:i16}
    unsafe { core::ptr::write_volatile(pfd.as_mut_ptr().cast::<u32>(), 2u32) };
    unsafe { core::ptr::write_volatile(pfd.as_mut_ptr().add(4) as *mut u16, 4u16) }; // POLLOUT
    let r = unsafe { raw_syscall4(168 /* SYS_poll */, pfd.as_mut_ptr() as u32, 1, 0, 0) } as i64;
    let revents = unsafe { core::ptr::read_volatile(pfd.as_ptr().add(6) as *const u16) };
    if r > 0 && revents & 0x28 /* POLLERR|POLLNVAL */ == 0 {
      let _ = raw_syscall4(4 /* SYS_write */, 2, msg.as_ptr() as u32, msg.len() as u32, 0);
    }
  }

  /// Hex diagnostic to stderr for the TLS-less service thread: "tag=hex\n".
  /// No allocation, no panicking path — pure raw-write.
  unsafe fn svc_dbg_hex(tag: &[u8], v: u64) {
    let mut h = [0u8; 17];
    h[16] = b'\n';
    let hex: [u8; 16] = *b"0123456789abcdef";
    let mut x = v;
    let mut i = 16;
    loop {
      i -= 1;
      h[i] = hex[(x & 0xf) as usize];
      x >>= 4;
      if i == 0 {
        break;
      }
    }
    let _ = svc_write(tag);
    let _ = svc_write(b"=");
    let _ = svc_write(&h);
  }

  /// Parse a leading hex field at `line[i..]`, returning (value, next index).
  /// Pure, no allocation.
  fn parse_hex_field(line: &[u8], mut i: usize) -> (u64, usize) {
    let zero = i;
    let mut v: u64 = 0;
    while i < line.len() {
      let c = line[i];
      let d = match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        b'A'..=b'F' => c - b'A' + 10,
        _ => break,
      };
      v = v.wrapping_mul(16).wrapping_add(d as u64);
      i += 1;
    }
    if i == zero { (0, zero) } else { (v, i) }
  }

  /// Append a NUL-terminated path into the paths blob, returning its offset
  /// or `u32::MAX` (anonymous / no room).
  fn maps_store_path(paths: &mut [u8; MAPS_PATH_BUF], used: &mut usize, path: &[u8]) -> u32 {
    if path.is_empty() {
      return u32::MAX;
    }
    let room = paths.len().saturating_sub(*used);
    let need = path.len().min(255);
    if room < need + 1 {
      return u32::MAX;
    }
    let off = *used;
    paths[off..off + need].copy_from_slice(&path[..need]);
    paths[off + need] = 0;
    *used += need + 1;
    off as u32
  }

  /// Enumerate this process's own memory mappings (raw open/read/parse of
  /// `/proc/self/maps`) and publish them into the SHM maps area.  The host
  /// never reads `/proc/<pid>/maps` — the probe populates the table
  /// in-target (attach-time snapshot + on-demand refresh).  Raw syscalls
  /// only: runs on the TLS-less service thread.  Poisons status on failure.
  #[inline(never)]
  pub(crate) unsafe fn publish_maps(s: &mut SharedMem) {
    // Test builds may redirect the maps source to a synthetic file.
    #[cfg(test)]
    let svc_path: Vec<u8> = {
      let guard = TEST_MAPS_PATH.lock().expect("maps test path mutex");
      match guard.as_deref() {
        Some(p) => {
          let mut v = p.to_vec();
          v.push(0);
          v
        }
        None => SVC_MAPS_PATH.to_vec(),
      }
    };
    #[cfg(not(test))]
    let svc_path: &[u8] = SVC_MAPS_PATH;
    #[cfg(target_arch = "x86_64")]
    let fd = raw_syscall4(2 /* SYS_open */, svc_path.as_ptr() as u64, 0 /* O_RDONLY */, 0, 0);
    #[cfg(target_arch = "x86")]
    let fd = raw_syscall4(5 /* SYS_open */, svc_path.as_ptr() as u32, 0, 0, 0);
    if fd < 0 {
      s.maps_status = MAPS_STATUS_ERROR;
      return;
    }
    s.maps_status = 1; // busy
    let mut count: u32 = 0;
    let mut path_used: usize = 0;
    const MAPS_READ_BUF_SZ: usize = 0x100000;
    static mut MAPS_READ_BUF: [u8; MAPS_READ_BUF_SZ] = [0u8; MAPS_READ_BUF_SZ];
    static MAPS_READ_LOCK: AtomicBool = AtomicBool::new(false);
    while MAPS_READ_LOCK.swap(true, Ordering::Acquire) {
      std::hint::spin_loop();
    }
    let mut truncated: u32 = 0;
    {
      let bp = core::ptr::addr_of_mut!(MAPS_READ_BUF) as *mut u8;
      let mut used: usize = 0;
      loop {
        if used >= MAPS_READ_BUF_SZ {
          truncated = 1;
          break;
        }
        let room = MAPS_READ_BUF_SZ - used;
        #[cfg(target_arch = "x86_64")]
        let n = raw_syscall4(0 /* SYS_read */, fd as u64, (bp as usize + used) as u64, room as u64, 0);
        #[cfg(target_arch = "x86")]
        let n = raw_syscall4(3 /* SYS_read */, fd as u32, (bp as usize + used) as u32, room as u32, 0);
        if n <= 0 {
          break;
        }
        used += n as usize;
      }
      let buf: &[u8] = core::slice::from_raw_parts(bp, used);
      let mut lstart: usize = 0;
      loop {
        let mut le = usize::MAX;
        if lstart < used {
          if let Some(p) = buf[lstart..used].iter().position(|&c| c == b'\n') {
            le = lstart + p;
          }
        }
        if le == usize::MAX {
          break;
        }
        let line = &buf[lstart..le];
        if count < MAPS_MAX as u32 {
          let e0 = &mut s.maps_table[(count as usize) * 8..][..8];
          let (start, mut i) = parse_hex_field(line, 0);
          if i < line.len() && line[i] == b'-' {
            let (end, j) = parse_hex_field(line, i + 1);
            i = j;
            while i < line.len() && (line[i] == b' ' || line[i] == b'\t') {
              i += 1;
            }
            let pl = 4usize.min(line.len().saturating_sub(i));
            let perms = if pl == 4 { &line[i..i + 4] } else { b"----" };
            i += pl;
            while i < line.len() && (line[i] == b' ' || line[i] == b'\t') {
              i += 1;
            }
            let (off, mut i) = parse_hex_field(line, i);
            // Skip the "dev inode" fields between offset and path.
            while i < line.len() && (line[i] == b' ' || line[i] == b'\t') {
              i += 1;
            }
            while i < line.len() && line[i] != b' ' && line[i] != b'\t' {
              i += 1;
            }
            while i < line.len() && (line[i] == b' ' || line[i] == b'\t') {
              i += 1;
            }
            while i < line.len() && line[i] != b' ' && line[i] != b'\t' {
              i += 1;
            }
            while i < line.len() && (line[i] == b' ' || line[i] == b'\t') {
              i += 1;
            }
            let path = &line[i..];
            e0[0] = start as u32;
            e0[1] = (start >> 32) as u32;
            e0[2] = end as u32;
            e0[3] = (end >> 32) as u32;
            e0[4] = off as u32;
            e0[5] = (off >> 32) as u32;
            e0[6] = u32::from_le_bytes([perms[0], perms[1], perms[2], perms[3]]);
            e0[7] = maps_store_path(&mut s.maps_paths, &mut path_used, path);
            count += 1;
          } else {
            truncated = 1;
          }
        } else {
          truncated = 1;
        }
        lstart = le + 1;
      }
    }
    MAPS_READ_LOCK.store(false, Ordering::Release);
    #[cfg(target_arch = "x86_64")]
    let _ = raw_syscall4(3 /* SYS_close */, fd as u64, 0, 0, 0);
    #[cfg(target_arch = "x86")]
    let _ = raw_syscall4(6 /* SYS_close */, fd as u32, 0, 0, 0);
    s.maps_count = count;
    s.maps_status = if truncated != 0 { MAPS_STATUS_TRUNCATED } else { MAPS_STATUS_OK };
  }

  /// Service-loop maps controller: publishes the attach-time snapshot on the
  /// first call, then re-enumerates whenever the host flips `maps_req`.
  /// Called once before the loop (first snapshot) and once per iteration.
  #[inline(never)]
  unsafe fn service_mapsctl(s: &mut SharedMem) {
    if s.maps_req == 0 && s.maps_gen != 0 {
      return;
    }
    publish_maps(s);
    s.maps_req = 0;
    s.maps_gen = s.maps_gen.wrapping_add(1);
  }

  /// Enumerate every thread of this process except the service thread itself
  /// via raw `open` + `getdents64` over `/proc/self/task`.  Raw syscalls only —
  /// this runs on the TLS-less service thread and must not touch libc.
  /// One owner for in-target TID enumeration: park pokes and the HW-debug
  /// tracer manifest both reuse it.  Returns the total number of non-service
  /// threads visited; the visitor decides which ones count.
  #[inline(never)]
  unsafe fn svc_for_each_tid<F: FnMut(u32)>(me: u32, mut visit: F) -> u32 {
    #[cfg(target_arch = "x86_64")]
    let fd = raw_syscall4(2 /* SYS_open */, SVC_TASK_PATH.as_ptr() as u64, 0x10000, 0, 0); // O_RDONLY|O_DIRECTORY
    #[cfg(target_arch = "x86")]
    let fd = raw_syscall4(5 /* SYS_open */, SVC_TASK_PATH.as_ptr() as u32, 0x10000, 0, 0);
    if fd < 0 {
      return 0;
    }
    let mut buf = [0u8; 1024];
    let mut total: u32 = 0;
    loop {
      #[cfg(target_arch = "x86_64")]
      let n = raw_syscall4(217 /* SYS_getdents64 */, fd as u64, buf.as_ptr() as u64, buf.len() as u64, 0);
      #[cfg(target_arch = "x86")]
      let n = raw_syscall4(220 /* SYS_getdents64 */, fd as u32, buf.as_ptr() as u32, buf.len() as u32, 0);
      if n <= 0 {
        break;
      }
      let mut off = 0usize;
      let nb = n as usize;
      while off < nb {
        let lo = unsafe { core::ptr::read_volatile(buf.as_ptr().add(off + 16)) };
        let hi = unsafe { core::ptr::read_volatile(buf.as_ptr().add(off + 17)) };
        let reclen = (lo as usize) | ((hi as usize) << 8);
        if off + 19 > nb || reclen < 19 {
          break;
        }
        let mut tid: u32 = 0;
        let mut is_dig = true;
        let mut name_len = 0usize;
        let mut i = 0usize;
        loop {
          if off + 19 + i >= nb {
            break;
          }
          let c = unsafe { core::ptr::read_volatile(buf.as_ptr().add(off + 19 + i)) };
          if c == 0 {
            break;
          }
          name_len += 1;
          if c < b'0' || c > b'9' {
            is_dig = false;
            break;
          }
          tid = tid * 10 + (c - b'0') as u32;
          i += 1;
        }
        if is_dig && name_len > 0 && tid != 0 && tid != me {
          visit(tid);
          total += 1;
        }
        off += reclen;
      }
    }
    #[cfg(target_arch = "x86_64")]
    let _ = raw_syscall4(3 /* SYS_close */, fd as u64, 0, 0, 0);
    #[cfg(target_arch = "x86")]
    let _ = raw_syscall4(6 /* SYS_close */, fd as u32, 0, 0, 0);
    total
  }

  /// Enumerate every thread of this process except the service thread itself
  /// (raw open + getdents64 over /proc/self/task) and deliver SIGIO to each.
  /// Returns the count of threads poked.  Raw syscalls only — this runs on
  /// the TLS-less service thread and must not touch libc.
  /// Threads ALREADY parked (PARKED_TAB latched) are skipped — their park
  /// loop self-drains, so re-poking them would only add nested SIGIO churn,
  /// and counting them again would corrupt the `parked_expected` total.
  #[inline(never)]
  unsafe fn svc_enumerate_and_poke(s: &mut SharedMem) -> u32 {
    let me: u32 = {
      #[cfg(target_arch = "x86_64")]
      {
        raw_gettid()
      }
      #[cfg(target_arch = "x86")]
      {
        let r = raw_syscall4(224 /* SYS_gettid32 */, 0, 0, 0, 0);
        r as u32
      }
    };
    let tgid: u32 = {
      #[cfg(target_arch = "x86_64")]
      {
        raw_syscall4(39 /* SYS_getpid */, 0, 0, 0, 0) as u32
      }
      #[cfg(target_arch = "x86")]
      {
        raw_syscall4(20 /* SYS_getpid */, 0, 0, 0, 0) as u32
      }
    };
    let mut count: u32 = 0;
    let mut nstragglers: u32 = 0;
    unsafe {
      svc_for_each_tid(me, |tid| {
        let parked_here = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(PARKED_TAB[(tid & 4095) as usize])) } != 0;
        if parked_here {
          return;
        }
        #[cfg(target_arch = "x86_64")]
        let _ = raw_syscall4(234 /* SYS_tgkill */, tgid as u64, tid as u64, SVC_SIGIO_NR as u64, 0);
        #[cfg(target_arch = "x86")]
        let _ = raw_syscall4(270 /* SYS_tgkill */, tgid as u32, tid as u32, SVC_SIGIO_NR as u32, 0);
        if nstragglers < 64 {
          s.park_stragglers[nstragglers as usize] = tid;
          nstragglers += 1;
        }
        count += 1;
      });
    }
    s.park_stragglers_n = nstragglers;
    svc_dbg_hex(b"ret", count as u64);
    count
  }

  /// Service-thread park controller, driven from the service poll loop.
  /// Tracks the `park_control` transitions and pokes threads accordingly:
  ///   0 → 1 (pause): reset `parked_count` to 0 in-target (the host no
  ///     longer writes this — it races `fetch_sub` across processes),
  ///     enumerate once, poke every non-service thread, publish the count
  ///     as `parked_expected` (the TOTAL the host waits for).
  ///   1 → 1 (still paused): re-poke unparked stragglers every ~250 ms while
  ///     `parked_count` < `parked_expected`.  Threads whose SIGIO was blocked
  ///     at the initial poke (Wine threads sleeping in ntdll/dispatcher) get
  ///     a fresh chance each round until they unblock and park.  `parked_expected`
  ///     is NOT re-published on retries — it stays at the initial total.
  ///   1 → 0 (resume): clear `parked_expected`; the park loops' own 50 ms
  ///     `park_control` re-check is the resume — there is deliberately no
  ///     wake poke (a poke at a mid-sleep thread is SA_RESTARTed back into
  ///     the sleep and, worse, corrupts the sigreturn frame).
  ///   same state: do nothing.
  /// Returns the current `park_control` value for the next call.
  #[inline(never)]
  unsafe fn service_park_pokes(s: &mut SharedMem, last_ctl: u32) -> u32 {
    let cur = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(s.park_control)) };
    if cur != 0 && last_ctl == 0 {
      svc_dbg_hex(b"ctl", cur as u64);
      // Reset the host's "no re-poke" latch: a fresh pause starts fresh, so a
      // previous pause's satisfied-park decision cannot leak into a new pause.
      unsafe { core::ptr::write_volatile(core::ptr::addr_of_mut!(s.park_no_repoke), 0) };
      // Zero parked_count in-target BEFORE enumerating/poking so the
      // host's drain loop (which waits for 0 on resume) always sees a
      // clean baseline.  The old host-side store(0) raced this field
      // across the process boundary (both sides write to the same
      // memfd page); doing it here keeps the counter in a single
      // process, eliminating the underflow wrap.
      s.parked_count.store(0, Ordering::SeqCst);
      unsafe { core::ptr::write_volatile(core::ptr::addr_of_mut!(s.parked_expected), 0xfeed_f001) };
      let n = svc_enumerate_and_poke(s);
      unsafe { core::ptr::write_volatile(core::ptr::addr_of_mut!(s.parked_expected), n) };
      PARK_LAST_POKE_NS.store(mono_now_ns() as u64, Ordering::Relaxed);
      svc_dbg_hex(b"n", n as u64);
    }
    if cur != 0 && last_ctl != 0 {
      let expected = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(s.parked_expected)) };
      if expected != 0 && expected != 0xfeed_f001 {
        let parked = s.parked_count.load(Ordering::Relaxed);
        if parked < expected {
          // Host judged the remaining stragglers effectively frozen (blocked
          // in-kernel with SIGIO queued behind a blocked mask, or ptrace-
          // pinned): stop the re-poke stream before it drives nested-SIGIO
          // frame corruption.
          let no_repoke = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(s.park_no_repoke)) } != 0;
          if !no_repoke {
            let now = mono_now_ns() as u64;
            let last = PARK_LAST_POKE_NS.load(Ordering::Relaxed);
            if now.wrapping_sub(last) >= 250_000_000 {
              PARK_LAST_POKE_NS.store(now, Ordering::Relaxed);
              svc_dbg_hex(b"rp", parked as u64);
              let re = svc_enumerate_and_poke(s);
              svc_dbg_hex(b"re", re as u64);
            }
          }
        }
      }
    }
    if cur == 0 && last_ctl != 0 {
      unsafe { core::ptr::write_volatile(core::ptr::addr_of_mut!(s.parked_expected), 0) };
      unsafe { core::ptr::write_volatile(core::ptr::addr_of_mut!(s.park_no_repoke), 0) };
      PARK_LAST_POKE_NS.store(0, Ordering::Relaxed);
      // B2: no wake poke on resume.  The park loops self-check `park_control`
      // every 50 ms, which is the resume; a tid-directed SIGIO fired at a
      // thread mid-sleep is BOTH ineffectual (SA_RESTART restarts the
      // nanosleep out of the loop instead of letting it fall through to the
      // re-check) AND the frame-corruption vector (the kernel builds the poke
      // frame on the sleep's current stack, clobbering the stack-held
      // timespec of fallback parkers into a never-completing sleep, and the
      // recover stub's pretcode rewrite on that nested delivery is the
      // observed `tail_rip+0x19` SIGILL).  Observed with the poke live:
      // 97-98 threads still parked 12 s after the 1→0 flip and the target
      // dying of SIGILL.  Self-drain only.
    }
    cur
  }

  // ── Drain-side park reconciliation ─────────────────────────────────────
  //
  // A crash-storm SIGSEGV can strand park credits: a thread counted its
  // `fetch_add` and latched `PARKED_TAB`, then the fatal fault abandoned the
  // park frame before the park-loop exit decremented it.  If the fault raced
  // past the first-wins chain (after the first chain the probe SIGSEGV
  // handler is permanently restored process-wide, so re-faults never reach it
  // and the chain-time balance can never run again for them), nothing in the
  // probe or the target will ever decrement that credit — `parked_count`
  // stays > 0 forever and Muramasa's resume drain aborts after 12 s
  // (observed: 98→97→96→2 stuck, NULL+4 fault on the main thread while
  // parked).  Those credits are unreachable from the chain, so heal on the
  // DRAIN side.
  //
  // After `park_control` returns to 0 with `parked_count` still > 0, sample
  // every ~250 ms: enumerate `/proc/self/task`, read each latched tid's
  // `/proc/self/task/<tid>/syscall`, and count tids genuinely inside a
  // park-loop syscall (window/fallback nanosleep, or the window deadline
  // clock_gettime, with the timespec pointer inside probe park .bss — an
  // address-verified signature so wine/target nanosleep/clock_gettime can't
  // masquerade as a park loop).  Only after RECON_NEED_STREAK consecutive
  // samples show BOTH zero live park loops AND an unchanged `parked_count`
  // (~1 s of quiescence) does it CAS the observed count to 0 (SeqCst).  A
  // genuine late park-loop exit would show up in a live loop scan or drain
  // on its own (changing the count between samples), so it can never race
  // the CAS into an underflow; and the CAS observed→0 fails harmlessly if
  // the count moved between our load and the compare.  Stale `PARKED_TAB`
  // latches are cleared ONLY on a successful CAS, so a re-pause re-park can
  // relatch those tids fresh.

  const RECON_SAMPLE_NS: u64 = 250_000_000; // sample cadence during resume
  const RECON_NEED_STREAK: u32 = 2; // quiescent samples to trust (~0.75 s; the NULL-march death hits ~1 s)
  static RECON_LAST_SAMPLE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
  static RECON_LAST_COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
  static RECON_STREAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

  /// True when `a` falls inside probe park .bss: the aligned ALTSTACK_POOL
  /// window region (window parkers' timespecs live at slot_base+0x00/+0x10)
  /// or the PARK_SLEEP_TS fallback slot table.  Address-verified
  /// discrimination: the target never references these addresses, so a
  /// matching syscall number with an outside timespec is NOT a park loop.
  unsafe fn recon_in_probe_park_mem(a: usize) -> bool {
    let p0 = (unsafe { core::ptr::addr_of!(ALTSTACK_POOL[0]) } as usize + 0xFFF) & !0xFFF;
    let pool_end = p0 + ALTSTACK_WINDOWS as usize * 0x10000;
    let ts0 = unsafe { core::ptr::addr_of!(PARK_SLEEP_TS[0]) } as usize;
    let ts_end = ts0 + 4096 * 16;
    (a >= p0 && a < pool_end) || (a >= ts0 && a < ts_end)
  }

  /// Parse the next whitespace-separated hex arg (optionally `0x`-prefixed).
  fn recon_hex_arg(line: &[u8], i: &mut usize) -> u64 {
    while *i < line.len() && (line[*i] == b' ' || line[*i] == b'\t') {
      *i += 1;
    }
    if *i + 1 < line.len() && line[*i] == b'0' && (line[*i + 1] == b'x' || line[*i + 1] == b'X') {
      *i += 2;
    }
    let mut v: u64 = 0;
    while *i < line.len() {
      let c = line[*i];
      let d = match c {
        b'0'..=b'9' => c - b'0',
        b'a'..=b'f' => c - b'a' + 10,
        b'A'..=b'F' => c - b'A' + 10,
        _ => break,
      };
      v = v.wrapping_mul(16).wrapping_add(d as u64);
      *i += 1;
    }
    v
  }

  /// Parse a `/proc/self/task/<tid>/syscall` line: returns (nr, arg0, arg1),
  /// or (u64::MAX, 0, 0) when the tid is not in a syscall ("running").
  fn recon_parse_syscall(line: &[u8]) -> (u64, u64, u64) {
    let mut i = 0usize;
    while i < line.len() && (line[i] == b' ' || line[i] == b'\t') {
      i += 1;
    }
    if i >= line.len() || line[i] == b'r' {
      return (u64::MAX, 0, 0);
    }
    let mut nr: u64 = 0;
    let mut saw = false;
    while i < line.len() && line[i].is_ascii_digit() {
      nr = nr.wrapping_mul(10).wrapping_add((line[i] - b'0') as u64);
      i += 1;
      saw = true;
    }
    if !saw {
      return (u64::MAX, 0, 0);
    }
    let a0 = recon_hex_arg(line, &mut i);
    let a1 = recon_hex_arg(line, &mut i);
    (nr, a0, a1)
  }

  /// True when `tid` is currently inside a genuine park-loop syscall.
  /// Reads `/proc/self/task/<tid>/syscall` with raw syscalls (no libc on the
  /// TLS-less service thread).
  #[cfg(target_arch = "x86_64")]
  #[inline(never)]
  unsafe fn recon_tid_in_park_loop(tid: u32) -> bool {
    // "/proc/self/task/<tid>/syscall\0" (16 + <=10 + 9 <= 40 bytes).
    let mut p = [0u8; 40];
    let head = b"/proc/self/task/";
    p[..head.len()].copy_from_slice(head);
    let mut nb = [0u8; 20];
    let nd = dec_write(&mut nb, tid);
    let mut at = head.len();
    p[at..at + nd].copy_from_slice(&nb[..nd]);
    at += nd;
    let tail = b"/syscall\0";
    p[at..at + tail.len()].copy_from_slice(tail);
    let fd = raw_syscall4(2 /* SYS_open */, p.as_ptr() as u64, 0, 0, 0);
    if fd < 0 {
      return false;
    }
    let mut buf = [0u8; 128];
    let r = raw_syscall4(0 /* SYS_read */, fd as u64, buf.as_mut_ptr() as u64, buf.len() as u64, 0);
    let _ = raw_syscall4(3 /* SYS_close */, fd as u64, 0, 0, 0);
    if r <= 0 {
      return false;
    }
    let (nr, a0, a1) = recon_parse_syscall(&buf[..r as usize]);
    if nr == u64::MAX {
      return false;
    }
    // Window park loop: nanosleep(35) ts in probe park .bss, or
    // clock_gettime(228) clk==1 (CLOCK_MONOTONIC) with ts in park .bss;
    // fallback parker: nanosleep(35) ts == &PARK_SLEEP_TS[tid & 4095].
    if nr == 35 && recon_in_probe_park_mem(a0 as usize) {
      return true;
    }
    if nr == 228 && a0 == 1 && recon_in_probe_park_mem(a1 as usize) {
      return true;
    }
    false
  }

  /// i386 twin of `recon_tid_in_park_loop`: nanosleep(162) / clock_gettime(265).
  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn recon_tid_in_park_loop(tid: u32) -> bool {
    let mut p = [0u8; 40];
    let head = b"/proc/self/task/";
    p[..head.len()].copy_from_slice(head);
    let mut nb = [0u8; 20];
    let nd = dec_write(&mut nb, tid);
    let mut at = head.len();
    p[at..at + nd].copy_from_slice(&nb[..nd]);
    at += nd;
    let tail = b"/syscall\0";
    p[at..at + tail.len()].copy_from_slice(tail);
    let fd = raw_syscall4(5 /* SYS_open */, p.as_ptr() as u32, 0, 0, 0);
    if fd < 0 {
      return false;
    }
    let mut buf = [0u8; 128];
    let r = raw_syscall4(3 /* SYS_read */, fd as u32, buf.as_mut_ptr() as u32, buf.len() as u32, 0);
    let _ = raw_syscall4(6 /* SYS_close */, fd as u32, 0, 0, 0);
    if r <= 0 {
      return false;
    }
    let (nr, a0, a1) = recon_parse_syscall(&buf[..r as usize]);
    if nr == u64::MAX {
      return false;
    }
    if nr == 162 && recon_in_probe_park_mem(a0 as usize) {
      return true;
    }
    if nr == 265 && a0 == 1 && recon_in_probe_park_mem(a1 as usize) {
      return true;
    }
    false
  }

  /// Enumerate `/proc/self/task` (raw open + getdents64); for each latched
  /// tid decide "inside a park-loop syscall?" via its syscall file.  Returns
  /// the number of LIVE park loops found.  When `clear` is set, latched tids
  /// NOT in a park loop get their stale `PARKED_TAB` latch cleared (invoked
  /// only after a successful zeroing CAS).
  #[inline(never)]
  unsafe fn recon_scan_park_loops(clear: bool, me: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    let fd = raw_syscall4(2 /* SYS_open */, SVC_TASK_PATH.as_ptr() as u64, 0x10000, 0, 0); // O_RDONLY|O_DIRECTORY
    #[cfg(target_arch = "x86")]
    let fd = raw_syscall4(5 /* SYS_open */, SVC_TASK_PATH.as_ptr() as u32, 0x10000, 0, 0);
    if fd < 0 {
      return 0;
    }
    let mut buf = [0u8; 1024];
    let mut live: u32 = 0;
    loop {
      #[cfg(target_arch = "x86_64")]
      let n = raw_syscall4(217 /* SYS_getdents64 */, fd as u64, buf.as_ptr() as u64, buf.len() as u64, 0);
      #[cfg(target_arch = "x86")]
      let n = raw_syscall4(220 /* SYS_getdents64 */, fd as u32, buf.as_ptr() as u32, buf.len() as u32, 0);
      if n <= 0 {
        break;
      }
      let mut off = 0usize;
      let nb = n as usize;
      while off < nb {
        let lo = unsafe { core::ptr::read_volatile(buf.as_ptr().add(off + 16)) };
        let hi = unsafe { core::ptr::read_volatile(buf.as_ptr().add(off + 17)) };
        let reclen = (lo as usize) | ((hi as usize) << 8);
        if off + 19 > nb || reclen < 19 {
          break;
        }
        let mut tid: u32 = 0;
        let mut is_dig = true;
        let mut name_len = 0usize;
        let mut i = 0usize;
        loop {
          if off + 19 + i >= nb {
            break;
          }
          let c = unsafe { core::ptr::read_volatile(buf.as_ptr().add(off + 19 + i)) };
          if c == 0 {
            break;
          }
          name_len += 1;
          if c < b'0' || c > b'9' {
            is_dig = false;
            break;
          }
          tid = tid * 10 + (c - b'0') as u32;
          i += 1;
        }
        if is_dig && name_len > 0 && tid != 0 && tid != me {
          let idx = (tid & 4095) as usize;
          let latched = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(PARKED_TAB[idx])) } != 0;
          if latched {
            if recon_tid_in_park_loop(tid) {
              live += 1;
            } else if clear {
              unsafe { core::ptr::write_volatile(core::ptr::addr_of_mut!(PARKED_TAB[idx]), 0u8) };
            }
          }
        }
        off += reclen;
      }
    }
    #[cfg(target_arch = "x86_64")]
    let _ = raw_syscall4(3 /* SYS_close */, fd as u64, 0, 0, 0);
    #[cfg(target_arch = "x86")]
    let _ = raw_syscall4(6 /* SYS_close */, fd as u32, 0, 0, 0);
    live
  }

  /// Drain-side self-healing for stranded park credits (see the block above).
  /// Called from both service loops right after `service_park_pokes`.  No-op
  /// unless resume is in progress with a residual `parked_count`.
  #[inline(never)]
  unsafe fn service_park_reconcile(s: &mut SharedMem) {
    let ctl = unsafe { core::ptr::read_volatile(core::ptr::addr_of!(s.park_control)) };
    if ctl != 0 || s.parked_count.load(Ordering::SeqCst) == 0 {
      // Pause in progress or nothing to heal: reset so the next resume starts
      // a fresh streak.
      RECON_LAST_SAMPLE_NS.store(0, Ordering::Relaxed);
      RECON_LAST_COUNT.store(0, Ordering::Relaxed);
      RECON_STREAK.store(0, Ordering::Relaxed);
      return;
    }
    let now = mono_now_ns() as u64;
    let last = RECON_LAST_SAMPLE_NS.load(Ordering::Relaxed);
    if last == 0 {
      // First sample of this resume cycle: seed the baseline so the "unchanged
      // count" comparison restarts clean.  A wide gap to a PREVIOUS sample is
      // intentionally NOT reseeded: on a slow-running service loop (tracer
      // rounds, /proc storms) the old `>= 3*RECON_SAMPLE_NS` re-seed re-armed
      // the streak forever, so the count sat at its stall value with the heal
      // never firing.  Under park_control==0 an unchanged count is stale by
      // definition, and a larger gap only makes the equality MORE trustworthy.
      RECON_LAST_SAMPLE_NS.store(now, Ordering::Relaxed);
      RECON_LAST_COUNT.store(s.parked_count.load(Ordering::SeqCst), Ordering::Relaxed);
      RECON_STREAK.store(0, Ordering::Relaxed);
      return;
    }
    if now.wrapping_sub(last) < RECON_SAMPLE_NS {
      return; // throttled
    }
    RECON_LAST_SAMPLE_NS.store(now, Ordering::Relaxed);
    let me: u32 = {
      #[cfg(target_arch = "x86_64")]
      {
        raw_gettid()
      }
      #[cfg(target_arch = "x86")]
      {
        raw_syscall4(224 /* SYS_gettid32 */, 0, 0, 0, 0) as u32
      }
    };
    let live = recon_scan_park_loops(false, me);
    let cur = s.parked_count.load(Ordering::SeqCst);
    let prev = RECON_LAST_COUNT.load(Ordering::Relaxed);
    // DRAIN-HEAL: the unchanged-count comparison alone proves the drain is
    // stalled, so it must no longer be gated on `live`.  A healthy parked
    // thread re-checks `park_control` within one 50 ms poll of resume and
    // exits, so a count identical across consecutive samples cannot be
    // mid-drain: any genuine exit moves the counter between samples and
    // resets the streak below, and the observed→0 CAS fails harmlessly when
    // the counter moves in flight.  Gating on `live == 0` let a *stuck*
    // parker block the heal forever: a pinned nanosleep (timespec in probe
    // park .bss) matches the address-verified park-loop signature for
    // eternity, so `live` stayed nonzero while `parked_count` sat parked at
    // its stall value (observed: 69/8 stranded credits every resume, with the
    // target dying inside the 12 s half-thawed drain window).  A residual is
    // stale by definition once the count stops moving under park_control==0.
    if cur == prev {
      RECON_STREAK.store(RECON_STREAK.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
    } else {
      RECON_STREAK.store(0, Ordering::Relaxed);
    }
    RECON_LAST_COUNT.store(cur, Ordering::Relaxed);
    if RECON_STREAK.load(Ordering::Relaxed) >= RECON_NEED_STREAK {
      // ~1 s of an unchanged count under park_control==0, regardless of how
      // many residuum threads still sit in address-verified park-loop
      // syscalls: every remaining credit is stranded.  CAS observed→0 so a
      // genuinely late exit (which would have moved the count) never drives
      // the u32 negative.
      let expect = cur;
      if s.parked_count.compare_exchange(expect, 0, Ordering::SeqCst, Ordering::SeqCst).is_ok() {
        let _ = recon_scan_park_loops(true, me);
        RECON_LAST_SAMPLE_NS.store(0, Ordering::Relaxed);
        RECON_LAST_COUNT.store(0, Ordering::Relaxed);
        RECON_STREAK.store(0, Ordering::Relaxed);
        // Diagnostic: low 20 bits = credits healed, high bits = live park-loop
        // syscalls that were pinning the drain (for the host's svc hex log).
        svc_dbg_hex(b"recon", (expect as u64) | ((live as u64) << 20));
      }
    }
  }

  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn io_thread_exit() -> ! {
    core::arch::asm!("int 0x80", in("eax") 1u32, in("ebx") 0u32, options(noreturn));
  }

  /// Entry point of the persistent bulk-I/O service thread, spawned by the
  /// injector via a raw `clone`.  Polls `io_pending` and services requests in
  /// `service_bulk_io` with no signal delivery involved.  Exits itself if the
  /// host marks the SHM dead (host detach).
  #[cfg(target_arch = "x86_64")]
  #[unsafe(no_mangle)]
  pub unsafe extern "C" fn io_thread_x86_64() {
    // Service-loop phase values written to `shared.fault_phase` before
    // every service step, so a fatal fault (or a frozen loop) shows exactly
    // which subm-call was running.  Mirrored in intent by the i386 loop.
    const SVC_PHASE_IO: u32 = 1;
    const SVC_PHASE_TRACER: u32 = 2;
    const SVC_PHASE_PARK: u32 = 3;
    const SVC_PHASE_MAPS: u32 = 4;
    const SVC_PHASE_SLEEP: u32 = 5;
    // The manual-map spawn never runs the library ctors (the injector
    // clones straight into this fn), so the panic hook installed there is
    // inert on this path.  Install it here instead: any panic on this
    // TLS-less thread then records into the SHM panic record and exits
    // cleanly instead of dereferencing the uninitialized std `HOOK` static
    // (EIP 0 crash).  Load-from-relative is fine on this thread (the std
    // TLS bases are valid — panic_count already reads them); the Box is a
    // one-time small allocation.
    let _ = std::panic::set_hook(Box::new(capture_panic));
    let shared: *mut SharedMem = match unsafe { SHM_PTR } {
      Some(p) => p,
      None => return,
    };
    unsafe {
      IO_THREAD_SPAWNED.store(true, Ordering::Release);
      (&mut *shared).svc_stage.store(1, Ordering::Release);
      // Raw gettid ONLY — the libc gettid wrapper stalls this TLS-less
      // thread before it reaches the loop (see raw_gettid).
      (&mut *shared).service_tid = raw_gettid();
      (&mut *shared).svc_stage.store(2, Ordering::Release);
      let mut last_ctl = 0u32;
      let mut idle_streak = 0u32;
      // Attach-time maps snapshot published before the poll loop starts.
      (&mut *shared).fault_phase = SVC_PHASE_MAPS;
      service_mapsctl(&mut *shared);
      loop {
        let s = &mut *shared;
        s.svc_polls.fetch_add(1, Ordering::Relaxed);
        s.svc_stage.store(3, Ordering::Release);
        s.fault_phase = SVC_PHASE_IO;
        let served = s.io_pending.load(Ordering::Acquire);
        if served {
          log_svc_state(b"thread", s);
          service_bulk_io(s);
        }
        s.fault_phase = SVC_PHASE_TRACER;
        service_tracerctl(shared);
        // Do NOT exit when the host detaches.  A service thread that died on
        // detach is what made a cleanly-closed session permanently
        // un-adoptable: the next host found the resident probe, adopted it,
        // and then timed out in the bulk-I/O selftest because nothing was
        // polling.  Idle instead (still bumping `svc_polls`, which the
        // reconnecting host samples to prove this thread is alive) until a host
        // re-attaches and marks us alive again.
        if !s.alive.load(Ordering::Acquire) {
          io_nanosleep_us(1000);
          continue;
        }
        s.fault_phase = SVC_PHASE_PARK;
        last_ctl = service_park_pokes(s, last_ctl);
        service_park_reconcile(s);
        s.fault_phase = SVC_PHASE_MAPS;
        service_mapsctl(&mut *shared);
        idle_streak = if served { 0 } else { idle_streak.saturating_add(1) };
        if idle_streak >= 2 {
          s.fault_phase = SVC_PHASE_SLEEP;
          io_nanosleep_us(if idle_streak < 16 { 50 } else { 200 });
        }
      }
    }
    // The poll loop above never exits: when a host detaches it idles rather
    // than breaking, so the resident probe stays re-adoptable.  `io_thread_exit`
    // is kept as the thread's nominal tail for a future explicit stop signal;
    // today it is unreachable.
    #[allow(unreachable_code)]
    unsafe {
      io_thread_exit();
    }
  }

  /// Alternate signal stack size for the i386 service thread (mmap'd anon).
  #[cfg(target_arch = "x86")]
  const SVC_ALTSTACK_SIZE: u32 = 0x10000;

  /// mmap2 (i386 SYS_mmap2=192): anonymous RW mapping, returns addr or !0.
  #[cfg(target_arch = "x86")]
  unsafe fn raw_mmap_anon(size: u32) -> u32 {
    unsafe {
      int80x6(
        192, 0, size, 3,          // PROT_READ|PROT_WRITE
        0x22,       // MAP_PRIVATE|MAP_ANONYMOUS
        0xffffffff, // fd = -1
        0,
      ) as u32
    }
  }

  #[cfg(target_arch = "x86")]
  #[unsafe(no_mangle)]
  pub unsafe extern "C" fn io_thread_i386() {
    // Service-loop phase values (see io_thread_x86_64).
    const SVC_PHASE_IO: u32 = 1;
    const SVC_PHASE_TRACER: u32 = 2;
    const SVC_PHASE_PARK: u32 = 3;
    const SVC_PHASE_MAPS: u32 = 4;
    const SVC_PHASE_SLEEP: u32 = 5;
    // Same rationale as io_thread_x86_64: the injector clones straight into
    // this entry (no ctors), so make any panic record into SHM + exit
    // instead of dereferencing the uninitialized std `HOOK` (EIP 0).
    let _ = std::panic::set_hook(Box::new(capture_panic));
    let shared: *mut SharedMem = match unsafe { SHM_PTR } {
      Some(p) => p,
      None => return,
    };
    unsafe {
      IO_THREAD_SPAWNED.store(true, Ordering::Release);
      (&mut *shared).service_tid = libc::gettid() as u32;
      // This thread must never enter Wine's ntdll signal handlers (no
      // Win32 TEB exists here — ntdll repoints %fs and double-faults).
      block_fault_signals();
      // Dedicated alternate signal stack: signal frames build on mmap'd
      // space, never the 0x20000 bss stack, so nested or near-bottom
      // deliveries (SA_ONSTACK) can't fault while the kernel pushes a
      // frame at an `int 0x80` boundary.
      let alt = raw_mmap_anon(SVC_ALTSTACK_SIZE);
      if alt != !0u32 {
        #[repr(C)]
        struct StackT {
          ss_sp: u32,
          ss_flags: u32,
          ss_size: u32,
        }
        let st = StackT { ss_sp: alt, ss_flags: 0, ss_size: SVC_ALTSTACK_SIZE };
        let _ = unsafe { int80x6(186, &st as *const _ as u32, 0, 0, 0, 0, 0) }; // sigaltstack
      }
      let mut last_ctl = 0u32;
      let mut idle_streak = 0u32;
      // Attach-time maps snapshot published before the poll loop starts.
      (&mut *shared).fault_phase = SVC_PHASE_MAPS;
      service_mapsctl(&mut *shared);
      loop {
        let s = &mut *shared;
        s.svc_polls.fetch_add(1, Ordering::Relaxed);
        s.svc_stage.store(3, Ordering::Release);
        s.fault_phase = SVC_PHASE_IO;
        let served = s.io_pending.load(Ordering::Acquire);
        if served {
          service_bulk_io(s);
        }
        s.fault_phase = SVC_PHASE_TRACER;
        service_tracerctl(shared);
        // Same as io_thread_x86_64: idle on host detach instead of exiting, so
        // the resident probe stays re-adoptable (see that fn for why).
        if !s.alive.load(Ordering::Acquire) {
          io_nanosleep_us(1000);
          continue;
        }
        s.fault_phase = SVC_PHASE_PARK;
        last_ctl = service_park_pokes(s, last_ctl);
        service_park_reconcile(s);
        s.fault_phase = SVC_PHASE_MAPS;
        service_mapsctl(&mut *shared);
        idle_streak = if served { 0 } else { idle_streak.saturating_add(1) };
        if idle_streak >= 2 {
          s.fault_phase = SVC_PHASE_SLEEP;
          io_nanosleep_us(if idle_streak < 16 { 50 } else { 200 });
        }
      }
    }
    // The poll loop above never exits: when a host detaches it idles rather
    // than breaking, so the resident probe stays re-adoptable.  `io_thread_exit`
    // is kept as the thread's nominal tail for a future explicit stop signal;
    // today it is unreachable.
    #[allow(unreachable_code)]
    unsafe {
      io_thread_exit();
    }
  }

  /// Block fault-class signals on the raw-clone service thread.  A SIGBUS/
  /// SIGILL/SIGFPE/... delivered here would be chained by the probe handler
  /// into Wine's ntdll `segv_handler`, which repoints `%fs` to a new TEB —
  /// but the clone has no Win32 TEB (never created via Wine's thread
  /// machinery), so the selector is invalid and the process dies.  Blocking
  /// these signals here makes any such fault terminate like a normal SEGV
  /// instead of dying inside Wine's handler.  SIGSEGV is deliberately left
  /// UNBLOCKED: a service-thread fault is recorded (`[mrm] fatal` + SHM)
  /// and re-raised with SIG_DFL by the cap branch in `signal_handler`, so
  /// the process still dies as signal 11 but with the killer's addr/rip/tid.
  /// SIGIO is deliberately left unblocked too: it may be delivered to this
  /// thread and must keep servicing bulk requests.
  #[cfg(target_arch = "x86")]
  #[inline(never)]
  unsafe fn block_fault_signals() {
    const SVC_SIGILL: u64 = 4;
    const SVC_SIGTRAP: u64 = 5;
    const SVC_SIGBUS: u64 = 7;
    const SVC_SIGFPE: u64 = 8;
    let set: [u32; 2] = [((1u64 << (SVC_SIGILL - 1)) | (1u64 << (SVC_SIGTRAP - 1)) | (1u64 << (SVC_SIGBUS - 1)) | (1u64 << (SVC_SIGFPE - 1))) as u32, 0];
    // int80x6 gives the full 6-arg i386 `int 0x80` form; rt_sigprocmask uses
    // only the first four (how=0 SIG_BLOCK, set, oldset=NULL, sigsetsize=8).
    let _ = unsafe { int80x6(175, 0, set.as_ptr() as u32, 0, 8, 0, 0) };
  }

  /// Set to true by the service thread on its first iteration.  The injector
  /// reads this before cloning again so re-attaches never stack threads.
  #[unsafe(no_mangle)]
  pub static IO_THREAD_SPAWNED: AtomicBool = AtomicBool::new(false);

  /// Private stack for the bulk-I/O service thread (the clone'd thread has no
  /// TCB and must not use the injecting thread's stack).  Grows down from the
  /// end of this array.  Lives in the probe's .bss, already mapped by the
  /// manual mapper.
  #[unsafe(no_mangle)]
  pub static mut IO_THREAD_SERVICE_STACK: [u8; 0x20000] = [0u8; 0x20000];

  /// Last raw_pvm_copy parameters (i386): [nr, pid, local_iov, remote_iov].
  /// Kept in .bss so a coredump of the target reveals the exact bulk-I/O
  /// request in flight when the service thread died.
  #[cfg(target_arch = "x86")]
  #[unsafe(no_mangle)]
  pub static mut PVM_TRACE: [u32; 4] = [0u32; 4];

  /// Number of 64 KiB alternate-stack windows carved from `ALTSTACK_POOL`.
  /// Heavy targets spawn 100+ concurrent threads with cumulative claims
  /// exceeding 130; 128 windows covers the concurrent peak
  /// with margin.  The pool must fit 128 windows after page-aligning its
  /// `.bss` base, so the array carries one extra window.
  const ALTSTACK_WINDOWS: u32 = 128;

  /// Per-thread alternate signal stacks for the target's threads.
  /// Threads park (cooperative pause) at whatever stack depth the target
  /// left them — often the very bottom of the platform stack.  A nested
  /// signal delivery there runs out of room before the kernel can push a
  /// second frame and the process dies of a forced SIGSEGV.  With SA_ONSTACK
  /// set process-wide, each thread installs one 64 KiB window from this pool
  /// once (latched per tid in `ALT_SLOT_TAB`) so every frame builds on fresh
  /// space instead.  The extra slot covers the unaligned `.bss` base so the
  /// runtime start (page-aligned) can still carve `ALTSTACK_WINDOWS` x 64 KiB
  /// windows.  The park loop itself also runs on these windows (see
  /// `park_on_window`), making every signal delivery stack-safe regardless
  /// of its SA_ONSTACK flag.  Lives in .bss, already covered by the manual
  /// mapper (the map is sized from PT_LOAD memsz).  Grows .bss by ~4.06 MiB.
  #[unsafe(no_mangle)]
  pub static mut ALTSTACK_POOL: [u8; (ALTSTACK_WINDOWS + 1) as usize * 0x10000] = [0u8; (ALTSTACK_WINDOWS + 1) as usize * 0x10000];

  /// Self-draining park constants: the poll loops re-check `park_control`
  /// every 50 ms and give up on their own at a 60 s absolute monotonic
  /// deadline, so neither wake pokes nor signal delivery are required to
  /// resume — a wedged host can never freeze the target forever.
  const PARK_POLL_US: u64 = 50_000;
  const PARK_DEADLINE_NS: i128 = 60_000_000_000;

  /// SIG_DFL swallow-storm fence constants (see `swallow_default_sig`).
  /// A same-thread re-fault window whose swallows are closer together than
  /// STORM_GAP_NS stays one window; once that window is sustained past
  /// STORM_SUSTAIN_NS with at least STORM_MIN_FAULTS swallows, the thread is
  /// wedged.  Per-fault logging inside a window is throttled to every
  /// STORM_LOG_EVERY-th swallow so a storm cannot flood probe.log.
  const STORM_GAP_NS: u64 = 50_000_000;
  const STORM_SUSTAIN_NS: u64 = 1_500_000_000;
  const STORM_MIN_FAULTS: u32 = 64;
  const STORM_LOG_EVERY: u32 = 4096;

  #[derive(Clone, Copy, PartialEq)]
  enum FaultSwallowReason {
    Default,
  }

  impl FaultSwallowReason {
    fn tag(self) -> &'static [u8] {
      match self {
        Self::Default => b"SIG_DFL",
      }
    }

    fn is_default(self) -> bool {
      self == Self::Default
    }
  }

  /// Monotonic ns of the last park poke burst (service thread only).  Used to
  /// re-poke stragglers every ~250 ms while a pause is incomplete.
  static PARK_LAST_POKE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

  /// Per-tid latch of a claimed `ALTSTACK_POOL` slot (0 = never claimed,
  /// otherwise slot+1).  Indexed by `tid & 4095`; when two live threads
  /// share a bucket (tid collision), the second thread returns 0 (platform
  /// stack park) instead of reusing the first thread's window — sharing a
  /// 64 KiB window between two concurrent parkers clobbers the saved RSP
  /// at `[slot+0x8000+0x40]` and the losing thread's `ret` jumps into
  /// garbage on resume, producing SIGILL.
  static mut ALT_SLOT_TAB: [u8; 4096] = [0u8; 4096];
  /// Owning tid for each `ALT_SLOT_TAB` entry (0 = free).  Enables the
  /// collision check: if `ALT_SLOT_TAB[idx] != 0` but the stored owner
  /// differs from the calling tid, the bucket is occupied by a different
  /// live thread → skip (return 0).
  static mut ALT_SLOT_OWNER: [u32; 4096] = [0u32; 4096];

  /// Per-tid latch that a thread is currently INSIDE its park loop (0 = not
  /// parked, 1 = parked).  Read/written only by the thread itself from its
  /// own signal handler, so no atomics needed.  Guard against nested-SIGIO
  /// accretion (see `maybe_park`).  4096 buckets: heavy targets spawn
  /// ~110 live threads, so the 512-bucket table (~11 expected collision
  /// pairs) forced platform-stack parks that could not latch; 4096 keeps a
  /// collision ~40× rarer than the thread count.
  static mut PARKED_TAB: [u8; 4096] = [0u8; 4096];

  /// TEMP-DIAG per-tid (indexed `tid & 4095`) frame address and stage last
  /// observed by `diag_pretcode` inside the SIGIO handler.  The SIGILL path
  /// compares the address its `ret` actually popped from (`esp - 8`) with
  /// this, to separate "the stage checks' frame was overwritten after stage
  /// 4" (delta 0) from "the handler ret'd from a different frame because the
  /// park path corrupted rsp" (delta != 0).
  static mut DIAG_LAST_FRAME: [usize; 4096] = [0usize; 4096];
  static mut DIAG_LAST_STAGE: [u32; 4096] = [0u32; 4096];

  /// SIG_DFL swallow-storm fence per-tid state (indexed `tid & 4095`): the
  /// monotonic ns of the last swallow on this thread, the start ns of the
  /// current sustained re-fault window, and the swallow count within it.
  /// x86_64 only (i386 keeps the plain unconditional swallow).
  #[cfg(target_arch = "x86_64")]
  static mut SWALLOW_LAST_NS: [u64; 4096] = [0u64; 4096];
  #[cfg(target_arch = "x86_64")]
  static mut SWALLOW_WIN_START_NS: [u64; 4096] = [0u64; 4096];
  #[cfg(target_arch = "x86_64")]
  static mut SWALLOW_WIN_CNT: [u32; 4096] = [0u32; 4096];

  /// Capture the current register context from the ucontext into SHM.
  ///
  /// On x86_64: stores all 18 registers (RAX–R15, RIP, EFL) as u64.
  /// On i386: stores 10 registers (EAX–EDI, EBP, ESP, EIP, EFL) zero-
  ///         extended to u64 and fills R8–R15 with zeros to maintain a
  ///         consistent 144-byte context layout for the debugger.
  ///
  /// # Safety
  /// Signal handler context — async-signal-safe only.
  unsafe fn capture_context(sig: libc::c_int, info: *mut libc::siginfo_t, si_code: libc::c_int, shared: &mut SharedMem, ctx: *mut libc::c_void) {
    unsafe {
      let uctx = &*(ctx as *const libc::ucontext_t);
      let gregs_ptr = uctx.uc_mcontext.gregs.as_ptr();
      let mut offset = 0usize;

      macro_rules! write_reg {
        ($idx:expr) => {{
          let val = arch_regs::reg_val(gregs_ptr.add($idx));
          let bytes = val.to_ne_bytes();
          let copy_len = bytes.len().min(shared.context.len() - offset);
          shared.context[offset..offset + copy_len].copy_from_slice(&bytes[..copy_len]);
          offset += copy_len;
        }};
      }

      write_reg!(arch_regs::REG_RAX);
      write_reg!(arch_regs::REG_RBX);
      write_reg!(arch_regs::REG_RCX);
      write_reg!(arch_regs::REG_RDX);
      write_reg!(arch_regs::REG_RSI);
      write_reg!(arch_regs::REG_RDI);
      write_reg!(arch_regs::REG_RBP);
      write_reg!(arch_regs::REG_RSP);
      // R8–R15: exists on x86_64, zero-filled on i386
      if arch_regs::HASExtendedRegs {
        write_reg!(arch_regs::REG_R8);
        write_reg!(arch_regs::REG_R9);
        write_reg!(arch_regs::REG_R10);
        write_reg!(arch_regs::REG_R11);
        write_reg!(arch_regs::REG_R12);
        write_reg!(arch_regs::REG_R13);
        write_reg!(arch_regs::REG_R14);
        write_reg!(arch_regs::REG_R15);
      } else {
        for _ in 0..8 {
          let bytes = 0u64.to_ne_bytes();
          let copy_len = bytes.len().min(shared.context.len() - offset);
          shared.context[offset..offset + copy_len].copy_from_slice(&bytes[..copy_len]);
          offset += copy_len;
        }
      }
      write_reg!(arch_regs::REG_RIP);
      write_reg!(arch_regs::REG_EFL);

      // Capture the instruction bytes at the trap RIP IN-TARGET.  The host's
      // trace consumer decodes from these instead of posting a bulk-I/O read,
      // which the service thread cannot complete while this handler is still
      // spinning for the host's ack — the exact failure that aborted a trace at
      // its first instruction fetch.  Stay inside RIP's page so the raw copy
      // cannot reach an unmapped page: the page is mapped, we execute from it.
      let rip_val = arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP));
      shared.trap_code_len = 0;
      let page_off = (rip_val & 0xfff) as usize;
      let copy_len = shared.trap_code.len().min(4096usize.saturating_sub(page_off));
      if copy_len > 0 {
        unsafe {
          std::ptr::copy_nonoverlapping(rip_val as usize as *const u8, shared.trap_code.as_mut_ptr(), copy_len);
        }
        shared.trap_code_len = copy_len as u32;
      }
      let before_len = page_off.min(shared.trap_code_before.len());
      shared.trap_code_before_len = 0;
      if before_len > 0 {
        let before_start = (rip_val as usize).saturating_sub(before_len);
        unsafe {
          std::ptr::copy_nonoverlapping(before_start as *const u8, shared.trap_code_before.as_mut_ptr(), before_len);
        }
        shared.trap_code_before_len = before_len as u32;
      }

      shared.context_size = offset as u32;
      shared.exception_code = match sig {
        libc::SIGTRAP => {
          if shared.debugger_ready == 0 {
            EXC_INIT
          } else if si_code == libc::TRAP_HWBKPT {
            EXC_WATCHPOINT_HIT
          } else {
            EXC_BREAKPOINT
          }
        }
        libc::SIGSEGV | libc::SIGBUS => EXC_ACCESS_VIOLATION,
        libc::SIGILL => EXC_ILLEGAL_INSTRUCTION,
        libc::SIGFPE => EXC_DIVIDE_BY_ZERO,
        _ => EXC_BREAKPOINT,
      };
      // For a debug-register trap the kernel's si_addr is the address being
      // accessed (data watchpoint) — or on some kernels the instruction
      // pointer.  Either way it identifies WHICH armed slot/fault, and the
      // debugger range-matches it against the armed hardware watchpoints
      // (falling back to a single-armed-watchpoint match).
      shared.exception_address = if sig == libc::SIGSEGV || sig == libc::SIGBUS {
        (*info).si_addr() as u64
      } else if sig == libc::SIGTRAP && si_code == libc::TRAP_HWBKPT {
        (*info).si_addr() as u64
      } else {
        arch_regs::reg_val(gregs_ptr.add(arch_regs::REG_RIP))
      };
      shared.faulting_tid = libc::gettid() as u64;

      let fp = arch_regs::fpstate_ptr(uctx);
      if !fp.is_null() {
        let max = FPU_BUF_SZ.min(shared.fpu.len());
        std::ptr::copy_nonoverlapping(fp, shared.fpu.as_mut_ptr(), max);
        shared.fpu_size = max as u32;
        let is_xsave = max >= 520 && u32::from_ne_bytes([shared.fpu[512], shared.fpu[513], shared.fpu[514], shared.fpu[515]]) == FP_XSTATE_MAGIC1;
        shared.fpu_is_xsave = if is_xsave { 1 } else { 0 };
      } else {
        shared.fpu_size = 0;
        shared.fpu_is_xsave = 0;
      }
    }
  }

  /// How long the debugger may go without advancing `heartbeat` before a
  /// spinning handler concludes the debugger is gone and resumes the process.
  const HEARTBEAT_STALL_NS: i128 = 15_000_000_000;

  /// Spin until shared.ack is set.
  ///
  /// While the debugger is attached (debugger_ready == 1) it also pumps
  /// `heartbeat` every few ms.  If the heartbeat freezes for
  /// [`HEARTBEAT_STALL_NS`] the debugger has crashed or wedged, so we stop
  /// spinning (clear event_ready) and let the target process keep running —
  /// we must not leave the user's process stopped behind a dead debugger.
  /// A clean detach sets `alive = false`, which releases the spin too.
  ///
  /// # Safety
  /// Signal handler context — async-signal-safe only (raw syscalls).
  unsafe fn spin_for_ack(shared: &mut SharedMem) {
    let mut spin = 0u64;
    let mut hb0 = shared.heartbeat.load(Ordering::Acquire);
    // Liveness mode (heartbeat-backed) only once the debugger has attached
    // (debugger_ready == 1).  During the attach/init phase there is no
    // heartbeat pump yet, so fall back to the legacy bounded spin so the
    // init thread can't hang forever.
    let live_mode = shared.debugger_ready != 0;
    // Monotonic deadline (ns) for the liveness check.
    let mut deadline_ns: i128 = i128::MAX;
    if live_mode {
      let ts = unsafe { mono_now_ns() };
      deadline_ns = ts + HEARTBEAT_STALL_NS;
    }
    loop {
      if shared.ack.load(Ordering::Acquire) {
        shared.spin_exit = 1;
        return;
      }
      // Debugger detached (clean path) or the target died — resume and
      // let the process keep running.
      if !shared.alive.load(Ordering::Acquire) {
        shared.event_ready.store(false, Ordering::Release);
        shared.spin_exit = 2;
        return;
      }
      if live_mode {
        if (spin & 0xFFFF) == 0 {
          let hb = shared.heartbeat.load(Ordering::Acquire);
          if hb != hb0 {
            // Debugger is alive and pumping — extend the deadline.
            hb0 = hb;
            let ts = unsafe { mono_now_ns() };
            deadline_ns = ts + HEARTBEAT_STALL_NS;
          } else {
            let now = unsafe { mono_now_ns() };
            if now > deadline_ns {
              // Heartbeat frozen — debugger is gone.  Resume so
              // the user's process keeps running.
              shared.event_ready.store(false, Ordering::Release);
              shared.spin_exit = 3;
              unsafe { siglog(b"[mrm] heartbeat stall -> resume without ack\n") };
              return;
            }
          }
        }
      } else if spin > 100_000_000 {
        // Attach/init phase: no debugger to ack yet — don't hang the
        // init thread.  (Once attached, the heartbeat liveness check
        // above replaces this.)
        shared.event_ready.store(false, Ordering::Release);
        shared.spin_exit = 4;
        return;
      }
      spin += 1;
      std::hint::spin_loop();
    }
  }

  /// Monotonic time in nanoseconds via a raw `clock_gettime` syscall.
  ///
  /// # Safety
  /// Async-signal-safe raw syscall; safe when `ts` is a valid aligned
  /// pointer.
  unsafe fn mono_now_ns() -> i128 {
    unsafe {
      let mut ts: libc::timespec = std::mem::zeroed();
      libc::syscall(libc::SYS_clock_gettime, libc::CLOCK_MONOTONIC, &mut ts as *mut libc::timespec);
      (ts.tv_sec as i128) * 1_000_000_000 + (ts.tv_nsec as i128)
    }
  }

  #[cfg(test)]
  mod fault_delivery_test {
    use super::*;

    #[test]
    fn synchronous_faults_replay_and_async_signals_are_requeued() {
      let mut info: libc::siginfo_t = unsafe { core::mem::zeroed() };
      info.si_code = 1;
      assert!(unsafe { fatal_signal_replays(libc::SIGSEGV, &mut info) });
      assert!(unsafe { fatal_signal_replays(libc::SIGTRAP, &mut info) });
      info.si_code = 0;
      assert!(!unsafe { fatal_signal_replays(libc::SIGSEGV, &mut info) });
      info.si_code = -6;
      assert!(!unsafe { fatal_signal_replays(libc::SIGFPE, &mut info) });
      assert!(!unsafe { fatal_signal_replays(libc::SIGIO, &mut info) });
    }

    #[test]
    fn the_length_decoder_handles_both_modes() {
      #[repr(align(4096))]
      struct Page([u8; 16]);
      let mut page = Page([0u8; 16]);
      page.0[..4].copy_from_slice(&[0x8B, 0x46, 0x04, 0x90]);
      let ip = page.0.as_ptr() as usize;
      assert_eq!(insn_len_mode(ip, true), Some(3));
      assert_eq!(insn_len_mode(ip, false), Some(3));

      page.0[..4].copy_from_slice(&[0x48, 0x8B, 0x46, 0x04]);
      let ip = page.0.as_ptr() as usize;
      assert_eq!(insn_len_mode(ip, true), Some(4));
      assert_eq!(insn_len_mode(ip, false), Some(1));

      page.0[..6].copy_from_slice(&[0xA1, 0x78, 0x56, 0x34, 0x12, 0x90]);
      let ip = page.0.as_ptr() as usize;
      assert_eq!(insn_len_mode(ip, true), Some(9));
      assert_eq!(insn_len_mode(ip, false), Some(5));
    }
  }
}

// ── Windows implementation ───────────────────────────────────────────────

#[cfg(target_os = "windows")]
mod platform {
  use super::*;

  #[unsafe(no_mangle)]
  extern "system" fn DllMain(_hinst: isize, reason: u32, _reserved: *mut core::ffi::c_void) -> i32 {
    match reason {
            1 /* DLL_PROCESS_ATTACH */ => {
                std::thread::spawn(|| init_windows());
                1
            }
            0 /* DLL_PROCESS_DETACH */ => {
                ALIVE.store(false, Ordering::Release);
                1
            }
            _ => 1,
        }
  }

  fn init_windows() {
    // TODO: OpenFileMappingA → MapViewOfFile → validate → VEH → heartbeat
  }
}

// ── macOS implementation ─────────────────────────────────────────────────

#[cfg(target_os = "macos")]
mod platform {
  use super::*;

  #[ctor::ctor]
  fn __muramasa_ctor() {
    unsafe {
      libc::pthread_create(std::ptr::null_mut(), std::ptr::null(), muramasa_entry, std::ptr::null_mut());
    }
  }

  extern "C" fn muramasa_entry(_: *mut libc::c_void) -> *mut libc::c_void {
    // TODO: open shm → Mach exception handler → heartbeat
    std::ptr::null_mut()
  }
}

/// Test-only wrapper: run the maps parser exactly as the service thread does.
#[doc(hidden)]
pub fn publish_maps_test(buf: &mut SharedMem) {
  #[cfg(target_os = "linux")]
  {
    unsafe {
      crate::platform::publish_maps(buf);
    }
  }
}

/// Test-only wrapper: service one posted bulk-I/O request exactly as the
/// service thread does (`io_pending` must already be set).
#[doc(hidden)]
pub fn service_bulk_io_test(buf: &mut SharedMem) {
  #[cfg(target_os = "linux")]
  {
    unsafe {
      crate::platform::service_bulk_io(buf);
    }
  }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod io_multi_test {
  use super::*;
  use shm_abi::io_multi;

  fn shm() -> Box<shm_abi::SharedMem> {
    let mut s = Box::new(unsafe { core::mem::zeroed::<shm_abi::SharedMem>() });
    s.magic = shm_abi::SHM_MAGIC;
    s.version = shm_abi::INTERNAL_VERSION;
    s.alive.store(true, Ordering::Release);
    s
  }

  /// Post one `IO_OP_READ_MULTI` and service it, then decode the answers.
  fn read_multi(s: &mut shm_abi::SharedMem, ranges: &[(u64, u32)]) -> Vec<(u32, Vec<u8>)> {
    io_multi::write_request(&mut s.io_data, ranges);
    s.io_op = IO_OP_READ_MULTI;
    s.io_len = 0;
    s.io_code = 0;
    s.io_done.store(false, Ordering::Release);
    s.io_pending.store(true, Ordering::Release);
    crate::service_bulk_io_test(s);
    assert!(s.io_done.load(Ordering::Acquire), "the op was never answered");
    (0..ranges.len())
      .map(|i| {
        let (off, code, len) = io_multi::read_result(&s.io_data, i);
        let bytes = if code == 0 { s.io_data[off as usize..(off + len) as usize].to_vec() } else { Vec::new() };
        (code, bytes)
      })
      .collect()
  }

  /// The point of the op: many ranges in one round trip, each answered with
  /// exactly its own bytes and in the caller's order.
  #[test]
  fn answers_every_range_in_one_round_trip() {
    let a: Vec<u8> = (0..4u8).collect();
    let b: Vec<u8> = (10..18u8).collect();
    let c: Vec<u8> = (200..232u8).collect();
    let mut s = shm();
    let out = read_multi(
      &mut s,
      &[(a.as_ptr() as u64, 4), (b.as_ptr() as u64, 8), (c.as_ptr() as u64, 32)],
    );
    assert_eq!(s.io_code, 0, "op-level code");
    assert_eq!(out[0], (0, a), "first range");
    assert_eq!(out[1], (0, b), "second range");
    assert_eq!(out[2], (0, c), "third range");
  }

  /// More ranges than one iovec group holds must still all be answered: the
  /// batch is split inside the probe, not dropped.
  #[test]
  fn answers_more_ranges_than_one_iovec_group() {
    let live: Vec<u32> = (0..100u32).map(|i| i.wrapping_mul(0x9E37_79B1)).collect();
    let base = live.as_ptr() as u64;
    let ranges: Vec<(u64, u32)> = (0..100u64).map(|i| (base + i * 4, 4)).collect();
    let mut s = shm();
    let out = read_multi(&mut s, &ranges);
    for (i, (code, bytes)) in out.iter().enumerate() {
      assert_eq!(*code, 0, "range {i} failed");
      assert_eq!(bytes, &live[i].to_ne_bytes(), "range {i} read the wrong bytes");
    }
  }

  /// One dead address must cost that address only — even when it shares an
  /// iovec group with live ones, whose batched call comes back short and is
  /// then redone range by range.
  #[test]
  fn one_unmapped_range_does_not_lose_the_batch() {
    let live: Vec<u32> = (0..8u32).collect();
    let base = live.as_ptr() as u64;
    let mut ranges: Vec<(u64, u32)> = (0..8u64).map(|i| (base + i * 4, 4)).collect();
    ranges.insert(3, (1, 4)); // unmapped
    let mut s = shm();
    let out = read_multi(&mut s, &ranges);
    assert_ne!(out[3].0, 0, "the unmapped range must report an error");
    for (k, (code, bytes)) in out.iter().enumerate() {
      if k == 3 {
        continue;
      }
      let want = if k < 3 { k } else { k - 1 };
      assert_eq!(*code, 0, "range {k} failed");
      assert_eq!(bytes, &live[want].to_ne_bytes(), "range {k} read the wrong bytes");
    }
  }

  /// A table that cannot fit the buffer is refused outright rather than walked
  /// past its end.
  #[test]
  fn malformed_count_is_refused() {
    let mut s = shm();
    s.io_data[0..4].copy_from_slice(&u32::MAX.to_ne_bytes());
    s.io_op = IO_OP_READ_MULTI;
    s.io_len = 0;
    s.io_code = 0;
    s.io_done.store(false, Ordering::Release);
    s.io_pending.store(true, Ordering::Release);
    crate::service_bulk_io_test(&mut s);
    assert_eq!(s.io_code, 22, "a malformed table must answer EINVAL");
    assert!(s.io_done.load(Ordering::Acquire), "a refused op must still ack");
  }

  /// A batch the host sized wrong (payload would run into the table) must be
  /// reported per range, never written over the table.
  #[test]
  fn payload_that_cannot_fit_is_reported_per_range() {
    let big = vec![0xABu8; IO_BUF_SZ - io_multi::table_end(2)];
    let small = [1u8, 2, 3, 4];
    let mut s = shm();
    let out = read_multi(
      &mut s,
      &[(big.as_ptr() as u64, big.len() as u32), (small.as_ptr() as u64, 4)],
    );
    assert_eq!(out[0].0, 0, "the range that fits must be read");
    assert_eq!(out[0].1.len(), big.len());
    assert_eq!(out[1].0, 28, "the range that cannot fit must answer ENOSPC");
  }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
mod snap_test {
  use super::*;

  /// Drive `publish_maps` twice (attach snapshot + refresh, the exact
  /// sequence that crashes the i686 service thread via a panic).  Any panic
  /// reproduces here on the host with its real message + location.
  #[test]
  fn publish_twice() {
    let mut shm = Box::new(unsafe { core::mem::zeroed::<shm_abi::SharedMem>() });
    shm.magic = shm_abi::SHM_MAGIC;
    shm.version = shm_abi::INTERNAL_VERSION;
    shm.alive.store(true, Ordering::Release);
    unsafe {
      crate::platform::publish_maps(&mut shm);
    }
    println!("first publish: gen={} count={} status={}", shm.maps_gen, shm.maps_count, shm.maps_status);
    shm.maps_req = 1;
    unsafe {
      crate::platform::publish_maps(&mut shm);
    }
    println!("second publish: gen={} count={} status={}", shm.maps_gen, shm.maps_count, shm.maps_status);
  }

  /// Feed a synthetic >MAPS_MAX-region maps (Wine-scale, the path that
  /// crashed in-target) through the real parser; the truncation branch
  /// must not panic and must cap the table cleanly.
  #[test]
  fn publish_fat_maps_no_panic() {
    let mut lines = String::new();
    let perms = ["rw-p", "r--p", "r-xp", "r--s"];
    for i in 0..(shm_abi::MAPS_MAX + 400) as u32 {
      let p = perms[(i as usize) % perms.len()];
      // Mix 32-bit wine-style low-mapped addr with 64-bit-high maps.
      let (a, b, o) = if i % 3 == 0 { (i as u64 * 0x1000, i as u64 * 0x1000 + 0x2000, i as u64 * 0x2000) } else { (0x7f0000000000 + i as u64 * 0x1000, 0x7f0000000000 + i as u64 * 0x1000 + 0x4000, 0) };
      let extra = if i % 7 == 0 {
        " [heap]".to_string()
      } else if i % 11 == 0 {
        format!(" /usr/lib/wine/i386-unix/{}.lib", i)
      } else {
        String::new()
      };
      lines.push_str(&format!("{a:012x}-{b:012x} {p} {o:08x} 00:00 0{extra}\n"));
    }
    // A few overlong (>4096-byte cumulative) region lines to exercise the
    // buffer-compaction branch too.
    lines.push_str("00400000-004bf000 r-xp 00000000 08:01 1234 /home/x/.wine/drive_c/windows/system32/target.exe\n");
    let p = "/tmp/opencode/fat_maps.txt";
    std::fs::write(p, lines.as_bytes()).unwrap();
    *crate::platform::TEST_MAPS_PATH.lock().unwrap() = Some(p.as_bytes().to_vec());

    let mut shm = Box::new(unsafe { core::mem::zeroed::<shm_abi::SharedMem>() });
    shm.magic = shm_abi::SHM_MAGIC;
    shm.version = shm_abi::INTERNAL_VERSION;
    shm.alive.store(true, Ordering::Release);
    unsafe {
      crate::platform::publish_maps(&mut shm);
    }
    println!("fat publish: count={} gen={} status={}", shm.maps_count, shm.maps_gen, shm.maps_status);
    assert!(shm.maps_status == 3, ">MAPS_MAX regions must truncate (MAPS_STATUS_TRUNCATED=3), got {}", shm.maps_status);
    let max = shm_abi::MAPS_MAX as u32;
    assert!(shm.maps_count == max, "count malformed: {}", shm.maps_count);
  }

  /// A truncated/short maps line (an overlong line dropped at the 4096-byte
  /// buffer boundary, then its mid-line continuation misparsed as a "line")
  /// must NOT panic the parser — the perms fallback must not advance `i`
  /// past `line.len()`.
  #[test]
  fn publish_short_line_no_panic() {
    // The crash shape: a "line" that is only an address range with nothing
    // after it (exactly what a mid-line fragment becomes), plus an empty
    // line, plus a well-formed anonymous mapping.
    let synthetic = concat!("00400000-00401000 r-xp 00000000 00:00 0\n", "e1128000-e1129000\n", "\n", "7f4c00000000-7f4c00001000 rw-p 00000000 00:00 0\n",);
    let synthetic = concat!("00400000-00401000 r-xp 00000000 00:00 0\n", "e1128000-e1129000\n", "\n", "7f4c00000000-7f4c00001000 rw-p 00000000 00:00 0\n",);
    let synthetic = concat!("00400000-00401000 r-xp 00000000 00:00 0\n", "e1128000-e1129000\n", "\n", "7f4c00000000-7f4c00001000 rw-p 00000000 00:00 0\n",);
    let synthetic = concat!("00400000-00401000 r-xp 00000000 00:00 0\n", "e1128000-e1129000\n", "\n", "7f4c00000000-7f4c00001000 rw-p 00000000 00:00 0\n",);
    let synthetic = concat!("00400000-00401000 r-xp 00000000 00:00 0\n", "e1128000-e1129000\n", "\n", "7f4c00000000-7f4c00001000 rw-p 00000000 00:00 0\n",);
    let synthetic = concat!("00400000-00401000 r-xp 00000000 00:00 0\n", "e1128000-e1129000\n", "\n", "7f4c00000000-7f4c00001000 rw-p 00000000 00:00 0\n",);

    let p = "/tmp/opencode/short_line_maps.txt";
    std::fs::write(p, synthetic.as_bytes()).unwrap();
    *crate::platform::TEST_MAPS_PATH.lock().unwrap() = Some(p.as_bytes().to_vec());

    let mut shm = Box::new(unsafe { core::mem::zeroed::<shm_abi::SharedMem>() });
    shm.magic = shm_abi::SHM_MAGIC;
    shm.version = shm_abi::INTERNAL_VERSION;
    shm.alive.store(true, Ordering::Release);
    unsafe {
      crate::platform::publish_maps(&mut shm);
    }
    println!("short-line publish: count={} gen={} status={}", shm.maps_count, shm.maps_gen, shm.maps_status);
    assert!(shm.maps_status != shm_abi::MAPS_STATUS_ERROR, "publish must not error");
    assert!(shm.maps_count >= 2, "well-formed lines must parse, got {}", shm.maps_count);
  }

  /// Decisive host-side check: run the actual Rust parser against the LIVE
  /// /proc/<pid>/maps file (a 348KB multi-window procfs stream — the same
  /// byte stream the in-target probe reads).  The reference test
  /// `publish_maps_matches_reference` only parses the test process's own
  /// small maps; this one exercises the real long-file compaction path and
  /// compares every published row against an `mm::maps` reference.  Churn
  /// tolerance: the target's mappings may change between publish and the
  /// reference read, shifting everything after a tail delta — so we fail only
  /// when the FIRST mismatch lands in the bulk (before the final 8%).
  #[test]
  fn live_large_maps_parser_clean() {
    let pid = 158074; // the attached target (MUST still be running)
    let target = format!("/proc/{pid}/maps");
    if !std::path::Path::new(&target).exists() {
      eprintln!("live_large_maps: {target} not present, skipping");
      return;
    }
    *crate::platform::TEST_MAPS_PATH.lock().unwrap() = Some(target.as_bytes().to_vec());

    let norm = |m: &mm::MemoryMap| -> String {
      format!("{:x}-{:x} {} {:x} {}", m.address.0, m.address.1, m.perms, m.offset, m.pathname.as_deref().unwrap_or(""))
    };

    let decode = |shm: &SharedMem| -> Vec<String> {
      let count = shm.maps_count as usize;
      let mut out = Vec::new();
      for i in 0..count.min(shm_abi::MAPS_MAX) {
        let w = &shm.maps_table[i * 8..i * 8 + 8];
        let start = (w[1] as u64) << 32 | w[0] as u64;
        let end = (w[3] as u64) << 32 | w[2] as u64;
        let offset = (w[5] as u64) << 32 | w[4] as u64;
        let perms = w[6].to_le_bytes();
        let perms_s = format!("{}{}{}{}", perms[0] as char, perms[1] as char, perms[2] as char, perms[3] as char);
        let path = if w[7] != u32::MAX {
          let po = w[7] as usize;
          let blob = &shm.maps_paths;
          if po < blob.len() {
            let mut e = po;
            while e < blob.len() && blob[e] != 0 {
              e += 1;
            }
            Some(String::from_utf8_lossy(&blob[po..e]).into_owned())
          } else {
            None
          }
        } else {
          None
        };
        out.push(format!("{start:x}-{end:x} {perms_s} {offset:x} {}", path.unwrap_or_default()));
      }
      out
    };

    for iter in 0..20 {
      let mut shm = Box::new(unsafe { core::mem::zeroed::<shm_abi::SharedMem>() });
      shm.magic = shm_abi::SHM_MAGIC;
      shm.version = shm_abi::INTERNAL_VERSION;
      shm.alive.store(true, Ordering::Release);
      unsafe {
        crate::platform::publish_maps(&mut shm);
      }
      let got = decode(&shm);
      let truth: Vec<String> = mm::maps(&common::Process::Unix(pid), mm::MapsGroup::Used)
        .expect("reference parse of live file")
        .into_iter()
        .map(|m| norm(&m))
        .collect();
      let n = got.len().min(truth.len());
      let mut first_mismatch = n;
      for i in 0..n {
        if got[i] != truth[i] {
          first_mismatch = i;
          break;
        }
      }
      let churn_zone = n * 92 / 100;
      println!(
        "live_large_maps iter {iter}: status={} got={} truth={} first_mismatch={first_mismatch} churn_zone={churn_zone}",
        shm.maps_status, got.len(), truth.len()
      );
      if first_mismatch < churn_zone {
        for d in 0..5 {
          println!("  row {}: PUB[{}] REF[{}]", first_mismatch + d, got[first_mismatch + d], truth[first_mismatch + d]);
        }
        panic!("parser emitted mid-file mismatch on the live large file (iter {iter}, first mismatch {first_mismatch})");
      }
    }
  }

  #[test]
  fn multipage_maps_drain_matches_reference() {
    const PAGE: usize = 4096;
    const PAGES: usize = 8000;
    if std::env::var_os("MURAMASA_LIVE_MAPPER").is_some() {
      use std::os::raw::c_void;
      let mut held: Vec<*mut c_void> = Vec::with_capacity(PAGES);
      for i in 0..PAGES {
        let prot = if i % 2 == 0 { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ };
        let p = unsafe { libc::mmap(std::ptr::null_mut(), PAGE, prot, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        assert!(p != libc::MAP_FAILED, "mmap failed");
        held.push(p);
      }
      let _ = &held;
      println!("{}", std::process::id());
      let _ = std::io::Write::flush(&mut std::io::stdout());
      std::thread::sleep(std::time::Duration::from_secs(300));
      std::process::exit(0);
    }
    let exe = std::env::current_exe().expect("current exe");
    let mut child = std::process::Command::new(exe)
      .arg("multipage_maps_drain_matches_reference")
      .arg("--nocapture")
      .env("MURAMASA_LIVE_MAPPER", "1")
      .env("PROBE_CTOR_SKIP", "1")
      .stdout(std::process::Stdio::piped())
      .spawn()
      .expect("spawn");
    use std::io::BufRead;
    let mut rd = std::io::BufReader::new(child.stdout.take().unwrap());
    let mut pid = 0i32;
    loop {
      let mut line = String::new();
      if rd.read_line(&mut line).unwrap() == 0 {
        break;
      }
      if let Ok(v) = line.trim().parse::<i32>() {
        pid = v;
        break;
      }
    }
    assert!(pid > 0, "did not get mapper pid");
    let target = format!("/proc/{pid}/maps");
    let raw = std::fs::read(&target).unwrap();
    assert!(raw.len() > 256 * 1024, "child maps too small: {} B", raw.len());
    *crate::platform::TEST_MAPS_PATH.lock().unwrap() = Some(target.as_bytes().to_vec());
    let mut shm = Box::new(unsafe { core::mem::zeroed::<shm_abi::SharedMem>() });
    shm.magic = shm_abi::SHM_MAGIC;
    shm.version = shm_abi::INTERNAL_VERSION;
    shm.alive.store(true, std::sync::atomic::Ordering::Release);
    unsafe { crate::platform::publish_maps(&mut shm); }
    *crate::platform::TEST_MAPS_PATH.lock().unwrap() = None;
    assert!(shm.maps_status == shm_abi::MAPS_STATUS_OK, "publish status {}", shm.maps_status);
    let count = shm.maps_count as usize;
    assert!(count > PAGES / 2, "expected multi-page drain, got {count}");
    let norm = |m: &mm::MemoryMap| -> String {
      format!("{:x}-{:x} {} {:x} {}", m.address.0, m.address.1, m.perms, m.offset, m.pathname.as_deref().unwrap_or(""))
    };
    let truth: Vec<String> = mm::maps(&common::Process::Unix(pid), mm::MapsGroup::Used)
      .expect("ref parse")
      .into_iter()
      .map(|m| norm(&m))
      .collect();
    assert_eq!(count, truth.len(), "row count");
    for i in 0..count {
      let w = &shm.maps_table[i * 8..i * 8 + 8];
      let start = (w[1] as u64) << 32 | w[0] as u64;
      let end = (w[3] as u64) << 32 | w[2] as u64;
      let offset = (w[5] as u64) << 32 | w[4] as u64;
      let perms = w[6].to_le_bytes();
      let perms_s = format!("{}{}{}{}", perms[0] as char, perms[1] as char, perms[2] as char, perms[3] as char);
      let path = if w[7] != u32::MAX {
        let po = w[7] as usize;
        let mut e = po;
        while e < shm.maps_paths.len() && shm.maps_paths[e] != 0 {
          e += 1;
        }
        Some(String::from_utf8_lossy(&shm.maps_paths[po..e]).into_owned())
      } else {
        None
      };
      let got = format!("{start:x}-{end:x} {perms_s} {offset:x} {}", path.unwrap_or_default());
      assert_eq!(got, truth[i], "row {i}");
    }
    let _ = child.kill();
    let _ = child.wait();
  }

  /// End-to-end sanity of the service-thread panic path: install the hook,
  /// force a bounds-index panic, catch it, and verify the SHM panic record
  /// captured location + message (the anti-EIP-0 diagnostic).
  #[test]
  fn panic_hook_captures_to_shm() {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;
    TEST_PANIC_NO_EXIT.store(true, Ordering::Relaxed);

    let mut shm = Box::new(unsafe { core::mem::zeroed::<shm_abi::SharedMem>() });
    shm.magic = shm_abi::SHM_MAGIC;
    shm.version = shm_abi::INTERNAL_VERSION;
    let shm_ptr: *mut SharedMem = &mut *shm;
    unsafe { SHM_PTR = Some(shm_ptr) };

    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(crate::platform::capture_panic));
    let r = std::panic::catch_unwind(|| {
      let v = vec![1u8, 2, 3];
      let _ = v[99];
    });
    std::panic::set_hook(prev);
    TEST_PANIC_NO_EXIT.store(false, Ordering::Relaxed);
    unsafe { SHM_PTR = None };

    assert!(r.is_err(), "the index panic must still unwind");
    assert_eq!(shm.panic_has, 1, "panic record must be flagged");
    assert!(shm.panic_line != 0, "panic line must be recorded");
    let msg = {
      let mut m = String::new();
      for &b in &shm.panic_msg {
        if b == 0 {
          break;
        }
        m.push(b as char);
      }
      m
    };
    assert!(msg.contains("out of bounds") || msg.contains("bound"), "msg={msg}");
    println!("captured panic at line {}: {}", shm.panic_line, msg);
  }
}

#[cfg(all(test, target_os = "linux"))]
mod continue_flags_test {
  use super::*;

  #[test]
  fn continue_clears_tf_and_adds_rf_only_for_hw_traps() {
    assert_eq!(continue_rflags(libc::TRAP_TRACE, 0x102), 0x2);
    assert_eq!(continue_rflags(libc::TRAP_HWBKPT, 0x102), 0x1_0002);
    assert_eq!(continue_rflags(libc::TRAP_BRKPT, 0x2), 0x2);
  }
}
