//! A `__tls_get_addr` for an image the dynamic loader never saw.
//!
//! # Why this module exists
//!
//! A manually mapped cdylib is invisible to glibc.  The image is copied in by
//! hand, its relocations are applied by the injector, and no `link_map` entry is
//! ever created for it — which means there is no module id for its
//! `thread_local!`s and no DTV slot to hold a block for them.  The consequences
//! are not a link error; they are worse than that.
//!
//! `R_X86_64_DTPMOD64` relocations are simply *not applied* (the injector has no
//! case for them), so every `tls_index` in the image keeps its link-time
//! contents.  For a shared object those slots start at zero, and modid 0 is not
//! a module at all: it is glibc's generation word at the head of every thread's
//! DTV.  So `__tls_get_addr({module: 0, offset: 0x78})` returns
//! `dtv->counter + 0x78` — a pointer a few bytes into address space zero — and
//! the caller reads through it.  The result is not an immediate fault: the
//! address is small, the faulting access is a load, and what shows up is
//! control flow going somewhere impossible a few frames later.
//!
//! Removing this crate's own `thread_local!`s is not a fix.  The sixteen
//! remaining `__tls_get_addr` call sites in the release artifact belong to the
//! statically linked `std`, `core` and `parking_lot`, and they are on paths this
//! code cannot avoid: `catch_unwind` in the hook, `HashMap` inside glow's loader,
//! `RawMutex::lock_slow`'s deadlock check.  Any Rust in an injected image needs
//! this to work.
//!
//! # What the injector does, and what this side does
//!
//! The injector applies `R_X86_64_DTPMOD64` itself, writing [`MODULE_ID`] — a
//! value no real module id can be — into every slot, and then repoints the
//! image's `__tls_get_addr` GOT slot at [`muramasa_tls_get_addr`].  Every call
//! in the image goes through the PLT, so one GOT word covers all sixteen sites.
//! [`muramasa_overlay_tls_configure`] tells the stub how large a block the image
//! needs, which is `PT_TLS.p_memsz` read out of the ELF by the host.
//!
//! The stub then hands out a block per thread, which is all `__tls_get_addr` has
//! ever promised: a thread-private address at a fixed offset inside it.
//!
//! # What this deliberately does not do
//!
//! It does not touch glibc's DTV.  Inserting a slot there means guessing where
//! the loader's free-slot bookkeeping is, and being wrong corrupts a loader
//! invariant for the whole process — a much worse failure than the one being
//! fixed.  Private blocks and a private table have no such blast radius.
//!
//! # The one rule inside this file
//!
//! Nothing here may call anything that can reach `__tls_get_addr` *in this
//! image* again.  Not `malloc` (glibc's `tcache` is thread-local), not a
//! `Mutex` (`lock_slow` reads `thread::current()`), not `Vec` (its allocator is
//! `malloc`).  So: raw `mmap` syscall, raw `fs:0` for the thread pointer, and
//! atomics.  Everything below is written to that constraint, and it is why this
//! is not `unsafe fn`s wrapped around ordinary collections.

use core::ffi::c_void;
use core::sync::atomic::{AtomicUsize, Ordering};

/// The low half of the module-id sentinel, in the width the i386 TLS word uses.
///
/// `R_386_TLS_DTPMOD32` fills a 32-bit `ti_module`, so only the low half of the
/// "MURAMASA" tag fits there.  Exported so the injector writes exactly the value
/// [`muramasa_tls_get_addr`] compares against.
pub const MODULE_ID32: u32 = 0x4d41_5341;

/// The module id the injector writes into every module-id TLS slot.
///
/// "MURAMASA" in ASCII, which is worth the gimmick: this value ends up in a
/// hexdump of a live process at some point, always attached to a bug, and a
/// self-identifying tag is cheaper to recognise than a bare `0x4d5552414d415341`.
///
/// Real module ids are small integers handed out by the loader, so nothing the
/// loader could produce collides with this — which is what makes it safe for
/// [`muramasa_tls_get_addr`] to treat "is this the sentinel?" as proof that the
/// call is ours rather than a real lookup it should forward.
///
/// The width follows the TLS word: `R_X86_64_DTPMOD64` writes eight bytes, so
/// x86-64 keeps the whole tag, while `R_386_TLS_DTPMOD32` writes four and i386
/// keeps [`MODULE_ID32`].  Declared as `usize` so the struct field and this
/// constant agree on both, which is what the comparison in the stub needs.
#[cfg(target_arch = "x86_64")]
pub const MODULE_ID: usize = 0x4d55_5241_4d41_5341;
#[cfg(target_arch = "x86")]
pub const MODULE_ID: usize = MODULE_ID32 as usize;

/// The layout of a `tls_index_t`, as the compiler emits it: two words, module id
/// then offset.  The word is eight bytes on x86-64 and four on i386, which is
/// `usize` on each, so one declaration is the ABI's for both.  Declared rather
/// than imported because it is a private glibc type with no header shipped to a
/// Rust build, and the layout is fixed by the ABI anyway.
#[repr(C)]
pub struct TlsIndex {
  pub module: usize,
  pub offset: usize,
}

/// Page size on the only platform this is compiled for.  `sysconf` is not an
/// option: it is a libc call, and libc calls are exactly what this file may not
/// do (see the module docs).
const PAGE: usize = 0x1000;

// Only the x86-64 `raw_map` spells its `mmap` flags as constants; the i386 shim
// hard-codes them in assembly, where there is no Rust constant to reference.
#[cfg(target_arch = "x86_64")]
const PROT_READ_WRITE: usize = 0x1 | 0x2;
#[cfg(target_arch = "x86_64")]
const MAP_PRIVATE: usize = 0x02;
#[cfg(target_arch = "x86_64")]
const MAP_ANONYMOUS: usize = 0x20;

/// Threads that can have a private TLS block at once.
///
/// A slot is claimed on a thread's first access and never released, because a
/// thread that has exited will not come back and the block is one `mmap` among
/// many.  Sixty-four covers any process worth injecting into; the overflow path
/// below is what happens past it, and it is loud rather than fatal.
const MAX_THREADS: usize = 64;

/// One thread's TLS block.
///
/// `owner` is the thread pointer the block belongs to, or zero for a slot
/// nobody has claimed.  Publishing `owner` before `block` is what lets a lookup
/// that races the allocation fall through to "not ready yet" instead of handing
/// out a block address with nothing behind it.
struct Slot {
  owner: AtomicUsize,
  block: AtomicUsize,
}

const EMPTY_SLOT: Slot = Slot { owner: AtomicUsize::new(0), block: AtomicUsize::new(0) };

static SLOTS: [Slot; MAX_THREADS] = [EMPTY_SLOT; MAX_THREADS];

/// Guards [`SLOTS`].
///
/// A spin lock, and the coarsest possible one, because a `std::sync::Mutex` on
/// this path is a recursion bug: parking its slow path reads `thread::current()`,
/// which reads a thread-local, which comes back here.  This lock is only ever
/// held across an atomic and a syscall, neither of which can call out, so the
/// deadlock it would take to have a problem cannot actually happen.
static LOCK: AtomicUsize = AtomicUsize::new(0);

/// `PT_TLS.p_memsz`, published by the injector before anything else runs.
///
/// Exported by name so the injector can set it with a single `process_vm_writev`
/// instead of calling [`muramasa_overlay_tls_configure`] inside the target.  A
/// plain data write has no ABI, no call frame and no return register to trust,
/// which matters when the target is a Wine/Proton process whose thread state
/// makes a synthetic call less reliable.  The function below is kept as the
/// fallback for hosts that still call it.
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_TLS_BYTES: AtomicUsize = AtomicUsize::new(0);

/// The block handed to threads that arrive after [`SLOTS`] is full, and the
/// guard for creating it.  Shared, so it is only correct for threads that do not
/// use thread-locals concurrently — which is why it also writes a complaint to
/// stderr rather than being a silent fallback.
static OVERFLOW: AtomicUsize = AtomicUsize::new(0);

/// This thread's thread pointer.
///
/// `%fs:0` (x86-64) or `%gs:0` (i386) is the TCB pointer — the one piece of
/// per-thread state the ABI guarantees, and the same value glibc's own
/// `get_thread_tcb()` reads.  Which segment register holds it is the one place
/// the two ABIs differ.  It is read here rather than `pthread_self()` because
/// the latter is a libc call, and because it is a much better table key: unlike
/// a pthread id it is already a pointer, and it is stable for the life of the
/// thread.
#[inline]
fn thread_pointer() -> usize {
  let tp: usize;
  // SAFETY: `mov reg, <segment>:0` reads the first word of the thread control
  // block.  Every Linux thread has one, it is readable from user space on every
  // supported configuration, and it is never zero.
  #[cfg(target_arch = "x86_64")]
  unsafe {
    core::arch::asm!("mov {0}, fs:0", out(reg) tp, options(nostack, preserves_flags))
  };
  #[cfg(target_arch = "x86")]
  unsafe {
    core::arch::asm!("mov {0}, gs:0", out(reg) tp, options(nostack, preserves_flags))
  };
  tp
}

/// An anonymous read-write mapping of at least `bytes`, or null.
///
/// The `syscall` instruction is used directly rather than `libc::mmap` for the
/// reason in the module docs: a libc call may use thread-local state, and this
/// is the function that thread-local state resolves to.
///
/// Anonymous mappings arrive zeroed, which is what a TLS block has to be — a
/// `thread_local!` that is not `const`-initialised is specified to read as zero.
unsafe fn raw_map(bytes: usize) -> *mut u8 {
  let len = (bytes + PAGE - 1) & !(PAGE - 1);

  #[cfg(target_arch = "x86_64")]
  {
    let result: isize;
    // SAFETY: `mmap(2)` with `MAP_ANONYMOUS` ignores `fd` and `offset` and touches
    // no file descriptor; the argument registers are all set, `rax` carries the
    // syscall number in and the return value out, and `syscall` itself clobbers
    // `rcx` and `r11` (both declared) as well as memory (the kernel writes to it).
    unsafe {
      core::arch::asm!(
        "syscall",
        inlateout("rax") 9isize => result, // SYS_mmap
        in("rdi") 0usize,                  // addr: let the kernel choose
        in("rsi") len,
        in("rdx") PROT_READ_WRITE,
        in("r10") MAP_PRIVATE | MAP_ANONYMOUS,
        in("r8") -1isize, // fd: none
        in("r9") 0usize,  // offset: none
        lateout("rcx") _,
        lateout("r11") _,
        options(nostack),
      );
    }
    // A failed `mmap` is a negative errno; a successful one is a page-aligned
    // address, which on x86-64 is never small enough to look negative.
    if result < 0 { core::ptr::null_mut() } else { result as *mut u8 }
  }

  #[cfg(target_arch = "x86")]
  {
    // SAFETY: `muramasa_raw_map_i386` is a leaf assembly routine that issues
    // `mmap2(2)` with `MAP_ANONYMOUS` (so `fd`/`offset` are ignored) and
    // preserves the callee-saved registers, including the PIC base register the
    // caller's PLT sequences rely on.
    let result = unsafe { muramasa_raw_map_i386(len) };
    // The errno *range*, not the sign.  There is no 64-bit address space here to
    // keep `mmap`'s result positive: a target that lays its mappings out high --
    // Wine/Proton does, and a fresh anonymous mapping lands around `0xe07fe000`
    // -- returns a *successful* mapping as a negative `isize`.  A `result < 0`
    // test therefore calls every such mapping a failure and hands back null,
    // which is precisely the fault this module exists to prevent.  A failed
    // `mmap2` is one of the kernel's small negative errnos instead.
    if (-4095..=-1).contains(&result) { core::ptr::null_mut() } else { result as *mut u8 }
  }
}

// `mmap2(2)` for i386: an anonymous read-write mapping, or a negative errno.
// A separate function rather than inline asm because the i386 ABI takes the
// syscall arguments in `ebx`/`esi`/`edi`/`ebp`, and `ebx` is the GOT base a PIC
// cdylib's own code depends on.  Every one of those is saved and restored, so
// the caller's `%ebx` survives.  `__NR_mmap2` (192) takes a page-granular
// offset, which is zero here.
#[cfg(target_arch = "x86")]
unsafe extern "C" {
  fn muramasa_raw_map_i386(len: usize) -> isize;
}

#[cfg(target_arch = "x86")]
core::arch::global_asm!(
  ".globl muramasa_raw_map_i386\n.type muramasa_raw_map_i386,@function\n\
   muramasa_raw_map_i386:\n\
     push ebx\n\
     push esi\n\
     push edi\n\
     push ebp\n\
     mov ecx, dword ptr [esp + 20]\n\
     xor ebx, ebx\n\
     mov edx, 3\n\
     mov esi, 0x22\n\
     mov edi, -1\n\
     xor ebp, ebp\n\
     mov eax, 192\n\
     int 0x80\n\
     pop ebp\n\
     pop edi\n\
     pop esi\n\
     pop ebx\n\
     ret\n\
   .size muramasa_raw_map_i386, .-muramasa_raw_map_i386\n"
);

/// Take [`LOCK`], returning the previous owner so it can be restored.
///
/// Not reentrant, by construction: see the note on [`LOCK`].
fn lock() -> usize {
  loop {
    match LOCK.compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed) {
      Ok(_) => return 0,
      Err(_) => core::hint::spin_loop(),
    }
  }
}

/// Release a lock taken by [`lock`].
fn unlock(previous: usize) {
  LOCK.store(previous, Ordering::Release);
}

/// How many bytes a thread's block needs.
fn block_bytes() -> usize {
  match MURAMASA_OVERLAY_TLS_BYTES.load(Ordering::Acquire) {
    0 => {
      // The injector publishes this before the first constructor runs, so zero
      // means the image was mapped without being told.  A page is enough for
      // any current `std` and costs one mapping, so falling back beats handing
      // back null.
      report(b"overlay: TLS block size unpublished; assuming one page\n");
      PAGE
    }
    n => n,
  }
}

/// Write a fixed ASCII line to stderr with one syscall.
///
/// `eprintln!` reaches thread-local state on its way to the file descriptor, and
/// this file may be the reason that state is broken.
fn report(line: &[u8]) {
  let mut written = 0;
  while written < line.len() {
    // SAFETY: `line[written..]` is initialised, and fd 2 is the process's own
    // inherited stderr.
    let n = unsafe { libc::write(2, line[written..].as_ptr().cast(), line.len() - written) };
    if n <= 0 {
      return;
    }
    written += n as usize;
  }
}

/// The block for the calling thread, allocating one if this is its first access.
fn thread_block(bytes: usize) -> *mut u8 {
  let tp = thread_pointer();
  // Start the probe at a thread-dependent slot so two threads arriving at once
  // contend for different slots rather than the same one.  Correctness does not
  // depend on this — the table is scanned either way — but it keeps the common
  // case to one comparison.
  let start = tp % MAX_THREADS;

  let previous = lock();

  // Already known?
  for step in 0..MAX_THREADS {
    let slot = &SLOTS[(start + step) % MAX_THREADS];
    if slot.owner.load(Ordering::Relaxed) == tp {
      let block = slot.block.load(Ordering::Acquire);
      if block != 0 {
        unlock(previous);
        return block as *mut u8;
      }
    }
  }

  // First sight of this thread: claim a slot, then fill it in.
  for step in 0..MAX_THREADS {
    let slot = &SLOTS[(start + step) % MAX_THREADS];
    if slot.owner.compare_exchange(0, tp, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
      // SAFETY: `raw_map` is a raw syscall wrapper over valid arguments.
      let block = unsafe { raw_map(bytes) };
      if block.is_null() {
        // Out of memory.  Release the slot so a later frame can retry rather
        // than leaving every future access from this thread null.
        slot.owner.store(0, Ordering::Release);
        unlock(previous);
        return core::ptr::null_mut();
      }
      slot.block.store(block as usize, Ordering::Release);
      unlock(previous);
      return block;
    }
  }

  unlock(previous);
  overflow_block(bytes)
}

/// The one block every thread past [`MAX_THREADS`] shares.
///
/// Reached when the table is full.  Returning null would fault inside our own
/// code on the target's thread, killing the target; a shared block is wrong for
/// concurrent use and harmless for the common case of a library mostly doing
/// non-thread-local work by then.  It says so, once, on stderr.
fn overflow_block(bytes: usize) -> *mut u8 {
  let existing = OVERFLOW.load(Ordering::Acquire);
  if existing != 0 {
    return existing as *mut u8;
  }
  let previous = lock();
  let existing = OVERFLOW.load(Ordering::Acquire);
  if existing != 0 {
    unlock(previous);
    return existing as *mut u8;
  }
  report(b"overlay: more TLS threads than the overlay tracks; they now share one block\n");
  // SAFETY: as in `thread_block`.
  let block = unsafe { raw_map(bytes) };
  if !block.is_null() {
    OVERFLOW.store(block as usize, Ordering::Release);
  }
  unlock(previous);
  block
}

// The i386 entry.  glibc's own `__tls_get_addr` takes its `tls_index*` in
// `%rdi` on x86-64, but i386's GD sequence puts it in `%eax`, which is not where
// a C function reads its first argument.  So the exported name is a two-
// instruction shim that moves `%eax` onto the stack and calls the Rust body
// below; on x86-64 the Rust function is the export directly (it already reads
// `%rdi`).
#[cfg(target_arch = "x86")]
core::arch::global_asm!(
  ".globl muramasa_tls_get_addr\n.type muramasa_tls_get_addr,@function\n\
   muramasa_tls_get_addr:\n\
     push eax\n\
     call muramasa_tls_get_addr_impl@PLT\n\
     add esp, 4\n\
     ret\n\
   .size muramasa_tls_get_addr, .-muramasa_tls_get_addr\n"
);

/// The body of the i386 [`muramasa_tls_get_addr`] shim, which has already
/// pushed the `%eax` `tls_index*` as this cdecl call's argument.
#[cfg(target_arch = "x86")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn muramasa_tls_get_addr_impl(index: *mut TlsIndex) -> *mut c_void {
  // SAFETY: the shim hands over the caller's live `tls_index*`.
  unsafe { tls_get_addr(index) }
}

/// Stand-in for glibc's `__tls_get_addr`, for this image's thread-locals.
///
/// Exported for the injector to write into the image's `__tls_get_addr` GOT
/// slot, which is what makes every call site in the image land here.  On x86-64
/// this function is the export and reads its argument in `%rdi` directly; on
/// i386 the exported symbol is the shim above, which forwards here.
///
/// # Safety
///
/// The pointer handed in must be a live `tls_index` — the ABI's `tls_index_t` —
/// that stays alive for the duration of the call.  Every caller is a compiler-
/// generated sequence pointing into this image's own GOT, so that holds by
/// construction; it is the same contract glibc's own function is written to.
#[cfg(target_arch = "x86_64")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn muramasa_tls_get_addr(index: *mut TlsIndex) -> *mut c_void {
  // SAFETY: the caller guarantees `index` is a live `tls_index`.
  unsafe { tls_get_addr(index) }
}

/// The shared body: a block for our sentinel module, a real lookup otherwise.
///
/// # Safety
///
/// `index` must point at a live `tls_index`, as for the exports above.
unsafe fn tls_get_addr(index: *mut TlsIndex) -> *mut c_void {
  // SAFETY: the caller guarantees `index` is a live `tls_index`.
  let (module, offset) = unsafe { ((*index).module, (*index).offset) };

  if module != MODULE_ID {
    // A module id that is not ours.  The injector only installs this stub
    // together with the sentinel rewrite, so every index in the image carries
    // the sentinel and this is unreachable in practice — but forwarding is the
    // honest answer if it ever happens, because a `tls_index` for a real
    // module deserves a real lookup rather than one of our blocks.
    return forward(index);
  }

  // SAFETY: `thread_block` returns either a block of `block_bytes()` bytes, a
  // shared overflow block, or null on allocation failure; `offset` is the
  // linker's offset inside the image's `PT_TLS`, which is what the block was
  // sized to hold.
  unsafe { (thread_block(block_bytes()) as *mut u8).add(offset) as *mut c_void }
}

/// Resolve and call the real `__tls_get_addr`, once, on first need.
///
/// Only reached for a non-sentinel module id.  `dlsym` is safe to call from
/// here: it is a libc call, and libc's own thread-locals resolve through libc's
/// own GOT, not the one this stub replaced.
fn forward(index: *mut TlsIndex) -> *mut c_void {
  use core::sync::atomic::AtomicPtr;
  static REAL: AtomicPtr<c_void> = AtomicPtr::new(core::ptr::null_mut());

  let mut real = REAL.load(Ordering::Acquire);
  if real.is_null() {
    // SAFETY: `b"__tls_get_addr\0"` is a NUL-terminated string literal, which
    // is what `dlsym` wants; the pointer outlives the call because it is a
    // `'static` promoted constant.
    let found = unsafe {
      libc::dlsym(libc::RTLD_DEFAULT, c"__tls_get_addr".as_ptr())
    };
    real = found as *mut c_void;
    REAL.store(real, Ordering::Release);
  }

  if real.is_null() {
    return core::ptr::null_mut();
  }
  // SAFETY: `real` is glibc's `__tls_get_addr`, and `index` is the index the
  // caller passed, which is the one argument it takes.
  unsafe { core::mem::transmute::<_, unsafe extern "C" fn(*mut TlsIndex) -> *mut c_void>(real)(index) }
}

/// Tell the stub how large a TLS block this image needs.
///
/// Exported for the injector to call, for the same reason
/// [`muramasa_tls_get_addr`] is: nothing in Rust references it, so without an
/// external caller the linker would drop it, and without the value every block
/// would be the wrong size.
///
/// It has to run before anything else in the image — before `.init_array`, and
/// before the entry point — because any of those can be the first thing to touch
/// a thread-local.  The injector calls it first for that reason.
///
/// # Safety
///
/// `bytes` must be the image's `PT_TLS.p_memsz`.  Too small and a thread-local
/// at the end of the block writes into whatever follows the mapping; too large
/// and one mapping per thread is wasted.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn muramasa_overlay_tls_configure(bytes: u64) -> i32 {
  MURAMASA_OVERLAY_TLS_BYTES.store(bytes as usize, Ordering::Release);
  // Echo the size back so the injector can log something that came from here.
  // A void function leaves whatever the last call happened to leave in `rax`,
  // and a host that logs that number is logging noise.
  i32::try_from(bytes).unwrap_or(-1)
}
