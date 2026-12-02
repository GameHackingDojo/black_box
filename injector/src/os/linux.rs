use std::ffi::CString;
use std::fs;
use std::io::{BufRead, BufReader};

// ── Simple injection via ptrace + dlopen ─────────────────────────────────

/// Inject a .so library into a running Linux process using ptrace.
/// Tries each thread in the target until one succeeds (Wine/Proton PE threads
/// lack glibc TLS and will SIGSEGV when calling __libc_dlopen_mode).
pub fn inject_so(pid: i32, library_path: &str) -> Result<(), Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  use nix::sys::signal::Signal;
  use nix::sys::wait::{WaitStatus, waitpid};
  use nix::unistd::Pid;

  // ── Prepare: find dlopen address and library path bytes (once) ──
  let dlopen_addr = find_dlopen_in_target(pid)?;
  let c_path = CString::new(library_path).map_err(|_| "Invalid library path (null byte)")?;
  let path_bytes = c_path.as_bytes_with_nul();

  // ── Enumerate all threads ──
  let tids = get_thread_tids(pid)?;

  let mut last_err = String::new();

  for tid in &tids {
    let c_tid = Pid::from_raw(*tid);

    // ── Attach to this specific thread ──
    if let Err(e) = ptrace::attach(c_tid) {
      last_err = format!("ptrace attach tid {}: {}", tid, e);
      continue;
    }
    if let Err(e) = waitpid(c_tid, None) {
      ptrace::detach(c_tid, None).ok();
      last_err = format!("waitpid tid {}: {}", tid, e);
      continue;
    }

    // ── Save registers ──
    let orig_regs = match ptrace::getregs(c_tid) {
      Ok(r) => r,
      Err(e) => {
        ptrace::detach(c_tid, None).ok();
        last_err = format!("getregs tid {}: {}", tid, e);
        continue;
      }
    };

    // ── Write library path to target stack ──
    let stack_ptr = (orig_regs.rsp as usize).wrapping_sub(0x1000) as u64;
    if write_to_process(pid, stack_ptr as usize, path_bytes).is_err() {
      ptrace::setregs(c_tid, orig_regs).ok();
      ptrace::detach(c_tid, None).ok();
      last_err = format!("write path tid {}: stack write failed", tid);
      continue;
    }

    // ── Write int3 for return address, 16-byte aligned ──
    let int3_addr = stack_ptr.wrapping_sub(path_bytes.len() as u64 + 8);
    let int3_addr_aligned = int3_addr & !0xF;
    if write_to_process(pid, int3_addr_aligned as usize, &[0xCC]).is_err() {
      ptrace::setregs(c_tid, orig_regs).ok();
      ptrace::detach(c_tid, None).ok();
      last_err = format!("write int3 tid {}: failed", tid);
      continue;
    }

    // ── Set up registers for __libc_dlopen_mode(path, RTLD_NOW) ──
    let mut new_regs = orig_regs;
    new_regs.rdi = stack_ptr;
    new_regs.rsi = 2; // RTLD_NOW
    new_regs.rip = dlopen_addr;
    new_regs.rsp = int3_addr_aligned - 8;
    if write_to_process(pid, new_regs.rsp as usize, &int3_addr_aligned.to_ne_bytes()).is_err() {
      ptrace::setregs(c_tid, orig_regs).ok();
      ptrace::detach(c_tid, None).ok();
      last_err = format!("write return addr tid {}: failed", tid);
      continue;
    }

    // ── Set registers and continue ──
    if ptrace::setregs(c_tid, new_regs).is_err() {
      ptrace::setregs(c_tid, orig_regs).ok();
      ptrace::detach(c_tid, None).ok();
      last_err = format!("setregs tid {}: failed", tid);
      continue;
    }
    if ptrace::cont(c_tid, None).is_err() {
      ptrace::setregs(c_tid, orig_regs).ok();
      ptrace::detach(c_tid, None).ok();
      last_err = format!("cont tid {}: failed", tid);
      continue;
    }

    // ── Wait for SIGTRAP (int3) or failure ──
    match waitpid(c_tid, None) {
      Ok(WaitStatus::Stopped(_, Signal::SIGTRAP)) => {
        // ── Check dlopen return value (RAX) ──
        let result_regs = ptrace::getregs(c_tid).ok();
        let handle = result_regs.as_ref().map(|r| r.rax).unwrap_or(0);

        // Restore registers and detach regardless of result
        ptrace::setregs(c_tid, orig_regs).ok();
        ptrace::detach(c_tid, None).ok();

        if handle == 0 {
          last_err = format!("tid {}: dlopen returned NULL", tid);
          continue;
        }

        return Ok(());
      }
      Ok(WaitStatus::Stopped(_, Signal::SIGSEGV)) => {
        // Wine PE thread — no glibc TLS. Restore and try next.
        ptrace::setregs(c_tid, orig_regs).ok();
        ptrace::detach(c_tid, None).ok();
        last_err = format!("tid {}: SIGSEGV (Wine PE thread, no glibc TLS)", tid);
        continue;
      }
      Ok(status) => {
        ptrace::setregs(c_tid, orig_regs).ok();
        ptrace::detach(c_tid, None).ok();
        last_err = format!("tid {}: unexpected {:?}", tid, status);
        continue;
      }
      Err(e) => {
        ptrace::setregs(c_tid, orig_regs).ok();
        ptrace::detach(c_tid, None).ok();
        last_err = format!("tid {}: waitpid error: {}", tid, e);
        continue;
      }
    }
  }

  Err(format!("inject_so failed on all {} threads. Last: {}", tids.len(), last_err).into())
}

/// Get all thread IDs for a process from /proc/{pid}/task/.
fn get_thread_tids(pid: i32) -> Result<Vec<i32>, Box<dyn std::error::Error>> {
  let task_dir = format!("/proc/{}/task", pid);
  let mut tids = Vec::new();
  for entry in fs::read_dir(&task_dir).map_err(|e| format!("Failed to read {}: {}", task_dir, e))? {
    let entry = entry.map_err(|e| format!("read_dir entry: {}", e))?;
    if let Some(name) = entry.file_name().to_str() {
      if let Ok(tid) = name.parse::<i32>() {
        tids.push(tid);
      }
    }
  }
  if tids.is_empty() {
    return Err(format!("No threads found in {}", task_dir).into());
  }
  Ok(tids)
}

// ── Manual mapping via ptrace + ELF parsing ──────────────────────────────

/// Manually map an ELF shared library into a running process.
///
/// Maps the image and runs its `.init_array`, and nothing else.  A library that
/// needs to be *told* where the host's shared memory is -- the overlay -- goes
/// through [`manual_map_overlay`] instead, because `manual_map` has no way to
/// hand over a region pointer.
pub fn manual_map(pid: i32, library_bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  let elf = goblin::elf::Elf::parse(library_bytes).map_err(|e| format!("ELF parse error: {}", e))?;
  let c_pid = nix::unistd::Pid::from_raw(pid);

  nix::sys::ptrace::attach(c_pid).map_err(|e| format!("ptrace attach failed: {}", e))?;
  nix::sys::wait::waitpid(c_pid, None).map_err(|e| format!("waitpid failed: {}", e))?;
  let orig_regs = nix::sys::ptrace::getregs(c_pid)?;

  let result = map_and_start(pid, &elf, library_bytes, c_pid, orig_regs);

  nix::sys::ptrace::setregs(c_pid, orig_regs).ok();
  nix::sys::ptrace::detach(c_pid, None).ok();

  result.map(|_| ())
}

/// The part of [`manual_map`] that needs a stopped, attached target.
///
/// Split out so the overlay path maps its image through exactly this code: a
/// second implementation of "allocate, copy the segments, relocate" is a second
/// thing to get subtly wrong, and the two would differ in ways nothing would
/// notice until the overlay drew garbage.
fn map_and_start(
  pid: i32,
  elf: &goblin::elf::Elf,
  library_bytes: &[u8],
  c_pid: nix::unistd::Pid,
  orig_regs: nix::libc::user_regs_struct,
) -> Result<(u64, usize, CallSite), Box<dyn std::error::Error>> {
  if elf.header.e_type != goblin::elf::header::ET_DYN {
    return Err("Not a shared library (ET_DYN expected)".into());
  }

  // ── Calculate total memory needed ──
  let mut max_addr: u64 = 0;
  let mut min_addr: u64 = u64::MAX;
  for ph in &elf.program_headers {
    if ph.p_type == goblin::elf::program_header::PT_LOAD {
      let seg_end = ph.p_vaddr + ph.p_memsz;
      if ph.p_vaddr < min_addr {
        min_addr = ph.p_vaddr;
      }
      if seg_end > max_addr {
        max_addr = seg_end;
      }
    }
  }
  if min_addr == u64::MAX || max_addr == 0 {
    return Err("No PT_LOAD segments found".into());
  }

  let page_size: u64 = 0x1000;
  let map_start = min_addr & !(page_size - 1);
  let map_end = (max_addr + page_size - 1) & !(page_size - 1);
  let map_size = (map_end - map_start) as usize;

  // ── Allocate memory in target via mmap syscall injection ──
  let base_addr = mmap_in_target(pid, map_size, c_pid, orig_regs, 7, 0x22)?;

  // ── Map PT_LOAD segments ──
  for ph in &elf.program_headers {
    if ph.p_type == goblin::elf::program_header::PT_LOAD {
      let seg_offset = ph.p_offset as usize;
      let seg_filesz = ph.p_filesz as usize;
      let seg_memsz = ph.p_memsz as usize;
      let vaddr = base_addr + ph.p_vaddr;

      let mut seg_data = vec![0u8; seg_memsz];
      if seg_filesz > 0 && seg_offset + seg_filesz <= library_bytes.len() {
        let copy_len = seg_filesz.min(seg_memsz);
        seg_data[..copy_len].copy_from_slice(&library_bytes[seg_offset..seg_offset + copy_len]);
      }

      write_to_process(pid, vaddr as usize, &seg_data)?;
    }
  }

  // ── Process relocations ──
  process_relocations(pid, elf, base_addr)?;

  // The call site is built before anything is run in the target, not after: the
  // TLS setup below is the first thing that needs to execute target-side code,
  // and it needs a landing pad that is actually executable.  It is returned rather
  // than dropped so the overlay's entry point can be called through the same one.
  let site = CallSite::new(pid, c_pid, orig_regs, elf.is_64)?;

  // ── Hand the image's thread-locals a resolver ──
  //
  // Both halves are needed and neither is optional.  Interposing after the
  // relocations overwrites a slot they just filled in; configuring before the
  // constructors is because `.init_array` is the first code in the image that
  // can touch a thread-local, and a block size that arrives after the first read
  // is a block size that is wrong.
  if interpose_tls_get_addr(pid, elf, base_addr)? {
    configure_tls(pid, elf, base_addr, &site, c_pid, orig_regs)?;
  }

  // ── Call init functions (.init_array) ──
  call_init_functions(pid, elf, base_addr, &site, c_pid, orig_regs)?;

  Ok((base_addr, map_size, site))
}

// ── Present interception ───────────────────────────────────────────────────
//
// A manually mapped library is invisible to glibc's dynamic linker.  It never
// enters `link_map`, so no lookup in the target can ever resolve *to* it, and
// exporting a function whose name matches something the target calls achieves
// nothing at all -- which is what `LD_PRELOAD` does that manual mapping cannot.
// The binaries this runs against are `BIND_NOW`, so their GOT slots were filled
// in by the loader at startup and there is no lazy-binding path left to steal
// either.
//
// The way in is therefore to rewrite the entries that already exist: find every
// GOT slot in the target that currently holds the address of `glXSwapBuffers`,
// and put our own function there instead.  Our copy then draws the overlay and
// tail-calls the real one, so the target's frame happens exactly as it would
// have without us.

/// Present functions in priority order to try.  We probe the overlay for a matching
/// exported hook and the target for GOT/PLT slots calling that symbol, and pick
/// the first one for which we can both: redirect the target's slots to the
/// overlay's exported hook, so the overlay sees the correct signature.
///
/// The GL/EGL entries lead deliberately.  Only the OpenGL image exports them,
/// and it exports a `vkQueuePresentKHR` too -- a fallback stub, not its render
/// path -- so a Vulkan-first order let that stub shadow the image's real
/// mechanism: the loop found `vkQueuePresentKHR`, patched every slot calling it,
/// and stopped, leaving a GL overlay bound to a Vulkan entry point it can never
/// service.  An image that exports `glXSwapBuffers`/`eglSwapBuffers` is a GL
/// image, and its own entry points are the ones that draw.
const PRESENT_CANDIDATES: &[&str] = &[
  "glXSwapBuffers",
  "eglSwapBuffers",
  "vkQueuePresentKHR",
  "vkQueuePresentKHR2",
  "vkGetInstanceProcAddr",
  "vkGetDeviceProcAddr",
];

/// The overlay's entry point, called with a pointer to its shared-memory half
/// once the image is in place.  Under manual mapping nothing else would run it:
/// `call_init_functions` does reach `.init_array`, but the overlay's own
/// constructor deliberately declines when there is no region to adopt.
const OVERLAY_ENTRY_SYMBOL: &str = "muramasa_overlay_entry";

/// The overlay's exported teardown, called *after* the present hook is restored.
///
/// The order is deliberate and is the other half of the fix described on
/// [`stop_overlay`]: restoring the slots first guarantees that the frame in
/// progress is the last one, so the teardown is called into a target that is no
/// longer handing it work.
const OVERLAY_STOP_SYMBOL: &str = "muramasa_overlay_stop";

/// The overlay's count of frames it is currently executing.
///
/// Read as data rather than called, so that polling it needs neither a hijacked
/// thread nor a stack -- the wait happens while the target runs, not while it is
/// stopped.
const OVERLAY_INFLIGHT_SYMBOL: &str = "MURAMASA_OVERLAY_INFLIGHT";

/// Wine's unix-side present thunk.
///
/// For a Wine/Proton target that renders through DXVK, the loader's exported
/// `vkQueuePresentKHR` is never called: DXVK fetches the entry point once and
/// reaches the host through Wine's generated PE→unix thunk.  That thunk is a
/// real, named function in `winevulkan.so` -- `thunk32_vkQueuePresentKHR` or
/// `thunk64_vkQueuePresentKHR`, prefixed by the *guest* pointer width -- and it
/// is the one place every present goes through.  It takes a single pointer to
/// Wine's argument block, whose first two words are the `VkQueue` and the
/// `VkPresentInfoKHR`.  Only the API name is fixed here; [`find_wine_thunk`]
/// supplies the prefix.
const WINE_PRESENT_THUNK_API: &str = "vkQueuePresentKHR";

/// The overlay's hook for [`WINE_PRESENT_THUNK_API`], with Wine's own
/// signature: one pointer to the argument block.
const OVERLAY_WINE_PRESENT_SYMBOL: &str = "muramasa_overlay_present_wine";

/// The overlay's slot for the trampoline that runs the real Wine present thunk.
///
/// Written as data rather than called, for the same reason the TLS block is: the
/// trampoline is minted by the injector and only the injector knows where it
/// landed, and the overlay has no symbol it could look it up by.
const OVERLAY_REAL_PRESENT_SYMBOL: &str = "MURAMASA_OVERLAY_REAL_PRESENT";

/// The Wine thunk that acquires the next swapchain image every frame.
///
/// The present hook is enough to draw, but the overlay has to be injected into a
/// target that has already created its device and swapchain, so the create calls
/// are long past.  This thunk carries both the `VkDevice` and the
/// `VkSwapchainKHR` on every frame, which is what lets the overlay find the
/// objects it will draw into.
const WINE_ACQUIRE_THUNK_API: &str = "vkAcquireNextImageKHR";

/// The overlay's Wine-signature hook for [`WINE_ACQUIRE_THUNK_API`].
const OVERLAY_WINE_ACQUIRE_SYMBOL: &str = "muramasa_overlay_acquire_wine";

/// The overlay's slot for the trampoline that runs the real acquire thunk.
const OVERLAY_REAL_ACQUIRE_SYMBOL: &str = "MURAMASA_OVERLAY_REAL_ACQUIRE";

/// The Wine thunk that creates a swapchain.
///
/// Its create info is the only place the swapchain format and extent are ever
/// stated -- no Vulkan call reports them for an existing swapchain -- so when the
/// overlay is injected after startup this hook is how it learns them.
const WINE_CREATE_SWAPCHAIN_THUNK_API: &str = "vkCreateSwapchainKHR";

/// The overlay's Wine-signature hook for [`WINE_CREATE_SWAPCHAIN_THUNK_API`].
const OVERLAY_WINE_CREATE_SWAPCHAIN_SYMBOL: &str = "muramasa_overlay_create_swapchain_wine";

/// The overlay's slot for the trampoline that runs the real create-swapchain
/// thunk.
const OVERLAY_REAL_CREATE_SWAPCHAIN_SYMBOL: &str = "MURAMASA_OVERLAY_REAL_CREATE_SWAPCHAIN";

/// The overlay's slot for the trampoline that runs the real `glXSwapBuffers`.
///
/// Published as data for the same reason as the Wine slots above: when the hook
/// is on the *definition* rather than on a GOT slot, the definition's first bytes
/// are the jump to the overlay, so a `dlsym` that finds it resolves back to the
/// hook.  The trampoline is the only copy of the real prologue.
const OVERLAY_REAL_GLX_SYMBOL: &str = "MURAMASA_OVERLAY_REAL_GLX";

/// The overlay's slot for the trampoline that runs the real `eglSwapBuffers`.
const OVERLAY_REAL_EGL_SYMBOL: &str = "MURAMASA_OVERLAY_REAL_EGL";

/// The `.bss` pointer slot Wine caches its GLX swap in.
///
/// `x11drv_surface_swap` presents with `call *pglXSwapBuffers`, and that slot is
/// filled once, at `X11DRV_OpenGLInit`, from `glXGetProcAddressARB`.  Wine never
/// calls the *definition* of `glXSwapBuffers` -- it calls the pointer it cached
/// -- so patching a definition is a hook that is installed and never entered.
/// The slot is the one place every present goes through, and rewriting it is the
/// GL counterpart of the GOT rewrite.
///
/// Only the plain swap is listed.  Wine also caches `pglXSwapBuffersMscOML`, but
/// that entry point takes three more arguments (`msc`, `div_interval`,
/// `remainder`) and the overlay's hook carries `glXSwapBuffers`'s signature, so
/// redirecting it would pass the overlay's two-argument frame a call with five
/// and then invoke the real swap with the same truncated arguments -- it is not
/// the same hook and must not share it.
const WINE_GLX_SWAP_SLOTS: &[&str] = &["pglXSwapBuffers"];

/// GL present entry points a target may reach through a *definition* rather than
/// a GOT slot, each with the overlay's data slot for the trampoline that resumes
/// it.
///
/// A native GL target names `glXSwapBuffers` in its own relocations and the GOT
/// chain catches it.  A Wine/Proton GL target does not: the unix side `dlopen`s
/// the host's `libGL.so.1` and resolves the entry point into a private function
/// pointer, so nothing in the target's GOT names it and Wine has no Vulkan thunk
/// for it -- the GL stack is the host's own library.  The definition in that
/// mapped library is the one place every one of those calls goes through, and
/// patching it is the same hook as a GOT rewrite with the pointer indirection
/// removed.  The overlay's export carries the entry point's own name and
/// signature, so `api` is both what to patch and where to send it.
const GL_PRESENT_APIS: &[(&str, &str)] = &[
  ("glXSwapBuffers", OVERLAY_REAL_GLX_SYMBOL),
  ("eglSwapBuffers", OVERLAY_REAL_EGL_SYMBOL),
];

/// One redirected GOT slot, with what the loader had put in it.
///
/// The original address is kept because writing a new value into a slot is
/// trivial and putting the old one back is impossible unless it was read first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchedSlot {
  /// The GOT entry inside the target, which now points at the injected library.
  pub slot: u64,
  /// The loader's binding for it: the real `libGL` implementation.
  pub original: u64,
  /// Whether the slot is eight bytes wide (x86-64) or four (i386).
  ///
  /// Restoring has to write it back in the same width it was read: an
  /// eight-byte write into a four-byte i386 GOT slot clobbers the slot next to
  /// it, and the target keeps running until it calls through that one.
  pub is_64: bool,
}

/// One function whose prologue was overwritten with a jump, and the trampoline
/// that runs the bytes it replaced.
///
/// GOT rewriting cannot reach a call the target makes through a function pointer
/// it resolved itself -- which is exactly how Wine's Vulkan thunks are reached.
/// For those the entry has to be patched where it is defined, so the original
/// instructions are preserved in a trampoline the overlay calls to present the
/// frame it was handed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InlineHook {
  /// The function's first byte, now a jump to the overlay.
  pub addr: u64,
  /// The bytes that used to be there, so the jump can be taken back out.
  pub original: Vec<u8>,
  /// The trampoline: the original instructions followed by a jump back.
  pub trampoline: u64,
}

/// Everything [`manual_map_overlay`] changed in the target, and everything
/// [`stop_overlay`] needs to undo it.
///
/// A struct rather than just the slot list because the teardown also has to call
/// *into* the overlay, which means knowing where it landed.  The host keeps one
/// of these for the lifetime of an injection; dropping it without calling
/// [`stop_overlay`] leaves the target's present pointing at a library nobody is
/// managing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayInjection {
  /// Where the image was mapped.
  pub base_addr: u64,
  /// One past the last byte of the mapping.
  ///
  /// Needed to answer "is a thread inside the overlay right now", which the
  /// teardown path has to ask before it calls into the overlay -- see
  /// [`stop_overlay`].
  pub end_addr: u64,
  /// Address of the overlay's exported teardown.
  pub stop: u64,
  /// Address of the overlay's in-flight frame count.
  ///
  /// This is the gate the teardown waits on; see [`stop_overlay`] for why an
  /// instruction pointer cannot serve instead.
  pub inflight: u64,
  /// Whether the target -- and therefore the image mapped into it -- is 64-bit.
  ///
  /// Kept on the injection because teardown builds a fresh call site, and the
  /// i386 and x86-64 calling conventions ("push arguments" versus "pass them in
  /// registers") differ: applying the wrong one faults before the callee's first
  /// instruction.
  pub is_64: bool,
  /// The present slots to put back.
  pub patched: Vec<PatchedSlot>,
  /// The functions whose prologues were redirected, with their trampolines.
  pub inline: Vec<InlineHook>,
}

impl OverlayInjection {
  /// Whether an address is inside the overlay's own mapping.
  ///
  /// For reporting, not for deciding: it cannot tell a thread that is out of the
  /// overlay from a thread that is out of the overlay *and* still inside a frame,
  /// which is the distinction the teardown turns on.  See [`stop_overlay`].
  pub fn contains(&self, addr: u64) -> bool {
    addr >= self.base_addr && addr < self.end_addr
  }
}

/// Every file-backed module in the target, with the lowest address it maps at.
///
/// Grouped by exact path, not by basename: `/usr/lib/libGL.so.1` and some
/// vendored `libGL.so.1` are different libraries, and matching on a name is how
/// you end up patching the wrong one.  Anonymous mappings (`[heap]`, `[stack]`,
/// JIT blocks) are skipped -- there is no file to take relocations from.
///
/// Device and pseudo-filesystem mappings are skipped too, and only because they
/// are not: a GL target maps `/dev/dri/renderD128`, `/dev/shm/*` and friends, and
/// those paths start with `/` just like a library's.  Reading one is not a
/// failed read -- reading a DRM node *waits for the driver*, so the injector's
/// scan stops inside the kernel on a call that looks like it should take
/// microseconds.  `metadata` answers it without touching the node, so a mapping
/// that is not a regular file never reaches the ELF parser.
fn mapped_modules(pid: u32) -> Vec<(String, u64)> {
  let mut out = collect_mapped_paths(pid);
  out.retain(|(path, _)| is_readable_regular_file(pid, path));
  out
}

/// Whether `path` is safe (and cheap) to hand to the ELF parser.
///
/// Only stat, never read: the whole point is to find out that a mapping is not
/// something to read *before* reading it.  A DRM node, a pipe, or anything else
/// that answers `stat` with a character or FIFO type can block indefinitely in
/// `read`, and the caller here is a live process with every one of its threads
/// stopped.
///
/// A path is resolved in the target's mount namespace when it does not resolve
/// in this one.  A Steam/Proton target maps `/run/host/usr/lib32/libGL.so.1`, a
/// path that exists only inside its container, so a stat that stopped at the
/// host's own root would reject every module of such a target -- while the read
/// that follows it would have worked, because [`read_module_bytes`] already
/// reads through `/proc/<pid>/root`.
fn is_readable_regular_file(pid: u32, path: &str) -> bool {
  // A mapping of a deleted file appears in `maps` as "<path> (deleted)", which
  // does not stat as anything.  There is nothing left to read, so the correct
  // answer is no, but it is worth saying why rather than letting it look like a
  // permissions problem.
  if path.ends_with(" (deleted)") {
    eprintln!("[inject] hook: skipping {path}: the file is gone, there are no relocations to read");
    return false;
  }
  let mut failure = None;
  for candidate in [path.to_string(), format!("/proc/{pid}/root{path}")] {
    match fs::metadata(&candidate) {
      Ok(m) => {
        let ok = m.is_file();
        if !ok {
          eprintln!("[inject] hook: skipping {path}: not a regular file");
        }
        return ok;
      }
      Err(e) => failure = Some(e),
    }
  }
  match failure {
    Some(e) => eprintln!("[inject] hook: skipping {path}: {e}"),
    None => eprintln!("[inject] hook: skipping {path}: unreadable"),
  }
  false
}

fn collect_mapped_paths(pid: u32) -> Vec<(String, u64)> {
  let Ok(text) = fs::read_to_string(format!("/proc/{}/maps", pid)) else {
    return Vec::new();
  };
  let mut out: Vec<(String, u64)> = Vec::new();
  for line in text.lines() {
    let mut parts = line.split_whitespace();
    let Some(range) = parts.next() else { continue };
    let Some(start) = range.split('-').next().and_then(|s| u64::from_str_radix(s, 16).ok()) else { continue };
    // The path is the whole rest of the line, spaces included: a mapped file can
    // live under `.../Proton 11.0/...` or `.../Red Alert 2/...`, and a
    // whitespace-token read would hand the ELF parser the truncated prefix, which
    // does not exist.  That is how a target under such a path reported zero
    // readable modules.
    let Some(path) = maps_pathname(line) else { continue };
    if !path.starts_with('/') {
      continue;
    }
    match out.iter_mut().find(|(p, _)| p == path) {
      Some((_, base)) => *base = (*base).min(start),
      None => out.push((path.to_string(), start)),
    }
  }
  out
}

/// The pathname field of one `/proc/<pid>/maps` line.
///
/// The five fields before it never contain whitespace, so the pathname is
/// everything after the fifth one -- not a whitespace-separated token, because a
/// path may contain spaces.  The padding between the inode and the path is
/// trimmed; a mapping with no pathname (anonymous memory) yields `None`.
fn maps_pathname(line: &str) -> Option<&str> {
  let mut rest = line;
  for _ in 0..5 {
    let start = rest.find(|c: char| !c.is_whitespace())?;
    let end = rest[start..].find(char::is_whitespace).map(|i| start + i).unwrap_or(rest.len());
    rest = &rest[end..];
  }
  let path = rest.trim();
  (!path.is_empty()).then_some(path)
}

#[cfg(test)]
mod maps_paths_tests {
  use super::{collect_mapped_paths, maps_pathname};

  /// The bug: the path was read as the sixth whitespace token, so a path with a
  /// space in it was cut at the first space and the truncated prefix handed to
  /// the ELF parser.  A target under `.../Proton 11.0/...` then had zero readable
  /// modules and no present hook at all.
  #[test]
  fn a_path_with_spaces_survives_whole() {
    let line = "f22f6000-f2324000 r-xp 0002e000 103:01 2518152                 /run/host/usr/lib32/libGL.so.1.7.0";
    assert_eq!(maps_pathname(line), Some("/run/host/usr/lib32/libGL.so.1.7.0"));

    let spaced = "f2a00000-f2a01000 r--p 00000000 08:01 999                 /home/ken/Programs/Red Alert 2 Yuri's Revenge/target.exe";
    assert_eq!(maps_pathname(spaced), Some("/home/ken/Programs/Red Alert 2 Yuri's Revenge/target.exe"));
  }

  /// An anonymous mapping has no pathname; a named non-file mapping (`[heap]`)
  /// is a pathname as far as this parser goes, and the caller drops it because it
  /// does not start with `/`.
  #[test]
  fn a_mapping_without_a_path_yields_nothing() {
    assert_eq!(maps_pathname("7f00-7f01 rw-p 00000000 00:00 0 "), None);
    assert_eq!(maps_pathname("7f00-7f01 rw-p 00000000 00:00 0                    [heap]"), Some("[heap]"));
  }

  /// The injector's own maps are parsed through the same path, so this catches a
  /// parser that agrees with the fixtures above but not with the kernel.
  #[test]
  fn the_live_maps_parse_into_absolute_paths() {
    let modules = collect_mapped_paths(std::process::id());
    assert!(!modules.is_empty(), "no file-backed modules in /proc/self/maps");
    assert!(modules.iter().all(|(path, _)| path.starts_with('/')), "a relative path reached the ELF parser: {modules:?}");
  }
}

/// How far a module's image moved from its link-time addresses.
///
/// A shared object or a PIE has its first `PT_LOAD` at vaddr 0, so the bias is
/// the mapping address; a non-PIE executable starts at `0x400000` and the bias
/// is that much lower.  Relocation offsets are vaddrs, so getting this wrong
/// writes eight bytes to a plausible-looking but entirely unrelated address --
/// which is worth computing explicitly rather than assuming.
fn module_load_bias(elf: &goblin::elf::Elf, map_start: u64) -> Option<u64> {
  let min_vaddr = elf
    .program_headers
    .iter()
    .filter(|ph| ph.p_type == goblin::elf::program_header::PT_LOAD)
    .map(|ph| ph.p_vaddr)
    .min()?;
  Some(map_start.wrapping_sub(min_vaddr))
}

/// Write one GOT slot, bypassing the page's protection.
///
/// `process_vm_writev` respects page permissions and a `BIND_NOW` binary with
/// full `RELRO` — which is what a modern toolchain produces by default, and what
/// `gl_target` is — has its entire GOT mapped read-only once the loader has
/// finished relocating it.  Writing there through `/proc/<pid>/mem` or
/// `process_vm_*` fails with `EFAULT`.
///
/// `PTRACE_POKEDATA` deliberately does not check: it is the same path debuggers
/// use to plant breakpoints in read-only text, and it works on a read-only data
/// page for the same reason.  Requiring the tracer to be attached is not a
/// problem here because every caller holds the target attached already.
///
/// The window where this matters is bounded: the page stays read-only for the
/// rest of the process's life.  `mprotect` would fix that properly, but it means
/// running another syscall in the target and remembering to restore the original
/// protection, and a hook that leaves a target with a writable GOT is a worse bug
/// than one that leaves it read-only.
fn write_got_slot(pid: i32, slot: u64, value: u64, is_64: bool) -> Result<(), Box<dyn std::error::Error>> {
  // The width is the *target's*, not this injector's: an eight-byte write into
  // a four-byte i386 GOT slot overwrites the slot after it.
  let bytes = if is_64 { value.to_ne_bytes().to_vec() } else { (value as u32).to_ne_bytes().to_vec() };
  poke_bytes(nix::unistd::Pid::from_raw(pid), slot, &bytes)
    .map_err(|e| format!("POKEDATA to GOT slot {slot:#x} failed: {e}").into())
}

/// Read a mapped module's bytes, following the target's mount namespace.
///
/// A Proton/Wine target lives in a mount namespace of its own: its `maps` names
/// modules under `/run/host/...`, which this process cannot stat, let alone
/// read.  Falling back to `/proc/<pid>/root/<path>` reads the file through the
/// target's own namespace, where the path does exist.  Without this the Vulkan
/// loader and the ICD are skipped as unreadable, which is most of what a
/// Vulkan target is made of.
fn read_module_bytes(pid: i32, path: &str) -> Option<Vec<u8>> {
  if let Ok(bytes) = fs::read(path) {
    return Some(bytes);
  }
  fs::read(format!("/proc/{pid}/root{path}")).ok()
}

/// Point every GOT slot the target resolves `symbol` through at `hook_addr`.
///
/// Returns the slots it changed, so the change can be undone exactly.  Every
/// mapped module is scanned rather than just the main executable, because a target
/// may hand its present call to a wrapper (SDL, GLFW, an engine shim) and a GOT
/// patch only affects calls that actually go through the slot it rewrites.
///
/// A module that cannot even be read (a mapping we lack permission for, a
/// half-unmapped one) is skipped rather than failing the whole injection: the
/// main executable is the one that matters, and it is always readable.
pub fn hook_symbol(pid: i32, hook_addr: u64, symbol: &str) -> Result<Vec<PatchedSlot>, Box<dyn std::error::Error>> {
  use goblin::elf::reloc::*;

  let mut patched = Vec::new();
  // Every file-backed module is read and parsed, and a target has a lot of them --
  // enough that naming each one turns one inject into a screenful of output that
  // says nothing.  Only the modules that actually carry the symbol are worth
  // saying, and a host that wants the full list has `mapped_modules` for it.
  let mut scanned = 0usize;
  for (path, map_start) in mapped_modules(pid as u32) {
    let Some(bytes) = read_module_bytes(pid, &path) else { continue };
    let Ok(elf) = goblin::elf::Elf::parse(&bytes) else { continue };
    scanned += 1;
    let Some(bias) = module_load_bias(&elf, map_start) else { continue };

    // Both tables: a lazy-bound call gets a JUMP_SLOT in `.rela.plt`/`.rel.plt`,
    // while a `BIND_NOW` binary and plain data references get GLOB_DAT in
    // `.rela.dyn`/`.rel.dyn`.  Which one a given call ends up with is the
    // linker's choice, so a hook that only looks at one of them works on some
    // targets and not others.  `dynrels` is the ELF-32 `DT_REL` table, which
    // goblin exposes separately from `dynrelas`; i386 modules keep their GOT
    // fixups there, and the relocation *numbers* collide with the x86-64 ones
    // (R_386_GLOB_DAT == R_X86_64_GLOB_DAT == 6), so the match below is valid
    // for both ABIs -- only the slot width differs.
    for rel in elf.dynrelas.iter().chain(elf.pltrelocs.iter()).chain(elf.dynrels.iter()) {
      if !matches!(rel.r_type, R_X86_64_GLOB_DAT | R_X86_64_JUMP_SLOT) {
        continue;
      }
      let Some(sym) = elf.dynsyms.get(rel.r_sym) else { continue };
      if elf.dynstrtab.get_at(sym.st_name).unwrap_or("") != symbol {
        continue;
      }

      let slot = bias.wrapping_add(rel.r_offset);
      // Read through `process_vm_readv` rather than the ptrace peek helper: a
      // read is not subject to page protection, so this works without a tracer,
      // and it is read in the slot's own width -- an eight-byte read of a
      // four-byte i386 slot would fold in the slot that follows it.
      let mut current = [0u8; 8];
      let read_len = if elf.is_64 { 8 } else { 4 };
      read_from_process(pid, slot as usize, &mut current[..read_len])?;
      let original = u64::from_ne_bytes(current);
      // Zero means the slot was never bound (a lazily-bound entry that has not
      // been called yet); patching it would invent a function address out of
      // nothing.  Already-ours means this module was scanned twice.
      if original == 0 || original == hook_addr {
        continue;
      }
      write_got_slot(pid, slot, hook_addr, elf.is_64)?;
      eprintln!("[inject] hook: {} {} slot {:#x}: {:#x} -> {:#x}", path, symbol, slot, original, hook_addr);
      patched.push(PatchedSlot { slot, original, is_64: elf.is_64 });
    }
  }

  // Found nothing is the caller's to report, and it says more about it than a
  // count of scanned files would.
  eprintln!("[inject] hook: {symbol} -- {} slot(s) rewritten across {scanned} readable module(s)", patched.len());

  Ok(patched)
}

/// Put back everything [`hook_symbol`] rewrote.
///
/// Every slot is restored even if one of them fails.  A partial restore leaves
/// the target calling into a library the host believes it has taken back out,
/// which is the one outcome worse than a reported failure — so the errors are
/// collected and reported together rather than short-circuiting.
pub fn unhook_symbol(pid: i32, patched: &[PatchedSlot]) -> Result<(), Box<dyn std::error::Error>> {
  let mut failures = Vec::new();
  for p in patched {
    if let Err(e) = write_got_slot(pid, p.slot, p.original, p.is_64) {
      failures.push(format!("slot {:#x}: {e}", p.slot));
      continue;
    }
    eprintln!("[inject] unhook: slot {:#x} restored to {:#x}", p.slot, p.original);
  }
  if failures.is_empty() {
    Ok(())
  } else {
    Err(format!("could not restore {} of {} present slots: {}", failures.len(), patched.len(), failures.join("; ")).into())
  }
}

/// Find a symbol *defined* (not imported) by any mapped module, and its address.
///
/// Unlike a GOT slot, a definition has no relocation pointing at it; the only
/// way to find it is to read each module's symbol table.  Used for Wine's unix
/// thunks, which are real functions with real names but no PLT entry.
///
/// When several modules define the name -- a libglvnd GL stack defines
/// `glXSwapBuffers` in both the loader and the vendor-neutral layer -- the
/// *largest* definition wins, because that is the real implementation: a
/// forwarding stub is a handful of instructions and the implementation it
/// forwards to is not.  Hooking a forwarder the target does not call is a hook
/// that never fires, so the size is the discriminator that makes the choice
/// right rather than merely first.  A Wine thunk is defined once, so the choice
/// is the only definition there.
fn find_defined_symbol(pid: i32, symbol: &str) -> Option<(String, u64)> {
  find_all_defined_symbols(pid, symbol).into_iter().max_by_key(|(_, _, size)| *size).map(|(path, addr, _)| (path, addr))
}

/// Every mapped module that *defines* `symbol`, in mapping order.
///
/// A libglvnd-style stack defines one GL entry point several times: the loader
/// (`libGL.so.1`) exports a small forwarding stub, the vendor-neutral layer
/// (`libGLX.so.0`) exports the real implementation, and the vendor driver
/// implements it again behind the dispatch.  Which copy a target calls depends
/// on how it resolved the entry point, and hooking a copy the target never calls
/// is a hook that is installed and never entered -- the overlay maps, reports
/// visible, and draws nothing.
///
/// The size is carried back because it is what tells the copies apart: a
/// forwarder is a handful of instructions, the implementation is not.  See
/// [`find_defined_symbol`] for the choice made from the list.
fn find_all_defined_symbols(pid: i32, symbol: &str) -> Vec<(String, u64, u64)> {
  let mut out = Vec::new();
  for (path, map_start) in mapped_modules(pid as u32) {
    let Some(bytes) = read_module_bytes(pid, &path) else { continue };
    let Ok(elf) = goblin::elf::Elf::parse(&bytes) else { continue };
    let Some((offset, size)) = find_symbol_info(&elf, symbol) else { continue };
    let Some(bias) = module_load_bias(&elf, map_start) else { continue };
    let addr = bias.wrapping_add(offset);
    // The same file can be mapped more than once; a duplicate address would
    // install the same hook twice and the second pass would decode the first
    // hook's jump as the prologue.
    if out.iter().any(|(_, a, _)| *a == addr) {
      continue;
    }
    out.push((path, addr, size));
  }
  out
}

/// Redirect a function's first instructions to `hook_addr`, keeping a trampoline
/// that finishes what the overwritten bytes started.
///
/// The overwrite is an absolute `jmp [rip+0]` (14 bytes), not a relative one: the
/// trampoline and the hook both live in mappings the injector chose, and neither
/// is guaranteed to be within the ±2 GiB a `rel32` reaches.  The bytes copied
/// out are decoded properly rather than taken as a fixed width, because a
/// 14-byte window is almost never an instruction boundary and starting the
/// trampoline mid-instruction is a fault the target cannot recover from.
fn install_inline_hook(
  pid: i32,
  c_pid: nix::unistd::Pid,
  orig_regs: nix::libc::user_regs_struct,
  addr: u64,
  hook_addr: u64,
  name: &str,
  is_64: bool,
) -> Result<InlineHook, Box<dyn std::error::Error>> {
  use iced_x86::{BlockEncoder, BlockEncoderOptions, Decoder, DecoderOptions, InstructionBlock};

  // The absolute jump differs by ABI.  x86-64 has no 14-byte `jmp rel32` that
  // reaches anywhere in the address space, so it uses `jmp [rip+0]` followed by
  // an inline 8-byte address; i386 has no `rip`, so it uses `push imm32; ret`
  // (6 bytes), which reaches any 32-bit address with the stack left balanced.
  // Either way the prologue copied into the trampoline has to cover the whole
  // jump, and the copied bytes are decoded rather than assumed at a fixed width
  // because an arbitrary window is almost never an instruction boundary.
  let bitness = if is_64 { 64 } else { 32 };
  let jump_len = if is_64 { 14 } else { 6 };

  // Enough of the prologue to cover any short instruction; a decoder stops at
  // the first boundary that reaches the jump width.
  let mut raw = [0u8; 32];
  read_from_process(pid, addr as usize, &mut raw)?;

  let mut decoder = Decoder::with_ip(bitness, &raw, addr, DecoderOptions::NONE);
  let mut instructions = Vec::new();
  let mut len = 0usize;
  while len < jump_len && decoder.can_decode() {
    let instr = decoder.decode();
    len += instr.len();
    instructions.push(instr);
  }
  if len < jump_len {
    return Err(format!("{name} at {addr:#x}: only {len} bytes of prologue").into());
  }

  // i386 PIC code loads its GOT base from the return address of a `call` to a
  // `__x86.get_pc_thunk.<reg>` stub (`mov <reg>,[esp]; ret`).  Relocating that
  // call into the trampoline changes what the stub hands back -- it returns the
  // *trampoline's* address -- while the `add <reg>,<imm>` that follows still
  // adds the original module's bias, so the thunk ends up addressing the wrong
  // GOT and faults.  The stub's result is known exactly (it is the call's own
  // return address), so such a call is replaced by `mov <reg>,<that address>`,
  // which encodes to the same 5 bytes and survives relocation.
  if !is_64 {
    for instr in instructions.iter_mut() {
      if instr.mnemonic() != iced_x86::Mnemonic::Call
        || instr.op0_kind() != iced_x86::OpKind::NearBranch32
      {
        continue;
      }
      // `mov <reg>,[esp]`: 8B <modrm> 24 C3, modrm = reg<<3 | 4.
      let mut stub = [0u8; 4];
      if read_from_process(pid, instr.near_branch_target() as usize, &mut stub).is_err() {
        continue;
      }
      if stub[0] != 0x8B || stub[1] & 0xC7 != 0x04 || stub[2] != 0x24 || stub[3] != 0xC3 {
        continue;
      }
      let reg = match (stub[1] >> 3) & 7 {
        0 => iced_x86::Register::EAX,
        1 => iced_x86::Register::ECX,
        2 => iced_x86::Register::EDX,
        3 => iced_x86::Register::EBX,
        6 => iced_x86::Register::ESI,
        7 => iced_x86::Register::EDI,
        _ => continue,
      };
      if let Ok(mov) = iced_x86::Instruction::with2(
        iced_x86::Code::Mov_r32_imm32,
        reg,
        instr.next_ip() as u32,
      ) {
        *instr = mov;
      }
    }
  }

  // The trampoline is target memory, executable and writable: it has to be, to
  // be planted into at all, and turning the write off afterwards would be one
  // more syscall in a target that has to be left alone.
  const PROT_RWX: u64 = 1 | 2 | 4;
  const MAP_PRIVATE_ANON: u64 = 0x02 | 0x20;
  let trampoline = mmap_in_target(pid, 0x1000, c_pid, orig_regs, PROT_RWX, MAP_PRIVATE_ANON)?;

  // Re-encode the stolen instructions at the trampoline's address.  iced's
  // encoder fixes branch targets and RIP-relative operands relative to where the
  // block now lives, which is the whole reason the bytes cannot simply be copied.
  let block = InstructionBlock::new(&instructions, trampoline);
  let encoded = BlockEncoder::encode(bitness, block, BlockEncoderOptions::NONE)
    .map_err(|e| format!("relocating prologue of {name}: {e}"))?;

  let mut code = encoded.code_buffer;
  // Absolute jump back to the instruction after the bytes we overwrote.
  if is_64 {
    code.extend_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
    code.extend_from_slice(&(addr + len as u64).to_ne_bytes());
  } else {
    code.push(0x68); // push imm32
    code.extend_from_slice(&((addr + len as u64) as u32).to_ne_bytes());
    code.push(0xC3); // ret
  }
  write_to_process(pid, trampoline as usize, &code)?;

  // The patch itself: an absolute jump to the hook, NOP-padded to the full
  // length it displaces so no stale prologue byte is left executable.
  let mut patch = Vec::with_capacity(len);
  if is_64 {
    patch.extend_from_slice(&[0xFF, 0x25, 0, 0, 0, 0]);
    patch.extend_from_slice(&hook_addr.to_ne_bytes());
  } else {
    patch.push(0x68); // push imm32
    patch.extend_from_slice(&(hook_addr as u32).to_ne_bytes());
    patch.push(0xC3); // ret
  }
  patch.resize(len, 0x90);
  poke_bytes(nix::unistd::Pid::from_raw(pid), addr, &patch)?;

  eprintln!("[inject] inline hook: {addr:#x} -> {hook_addr:#x} (len {len}, trampoline {trampoline:#x})");
  Ok(InlineHook { addr, original: raw[..len].to_vec(), trampoline })
}

/// Put back every prologue [`install_inline_hook`] rewrote.
fn restore_inline_hooks(pid: i32, hooks: &[InlineHook]) -> Result<(), Box<dyn std::error::Error>> {
  let c_pid = nix::unistd::Pid::from_raw(pid);
  let mut failures = Vec::new();
  for hook in hooks {
    if let Err(e) = poke_bytes(c_pid, hook.addr, &hook.original) {
      failures.push(format!("{:#x}: {e}", hook.addr));
      continue;
    }
    eprintln!("[inject] unhook: {:#x} prologue restored", hook.addr);
  }
  if failures.is_empty() {
    Ok(())
  } else {
    Err(format!("could not restore {} inline hook(s): {}", failures.len(), failures.join("; ")).into())
  }
}

/// Find Wine's unix-side thunk for one Vulkan entry point.
///
/// Wine names each thunk after the guest pointer width -- `thunk32_` for a
/// 32-bit PE caller, `thunk64_` for a 64-bit one -- and a single `winevulkan.so`
/// can define both, because a 64-bit unix library serves a 32-bit WoW64 guest.
/// So the process bitness narrows the search but does not settle it: try the
/// prefix that matches first, then the other, and take whichever module actually
/// defines.  The symbol is local in `.symtab`, so the module must not be
/// stripped -- `find_symbol_offset` reads `.symtab` for exactly this reason.
fn find_wine_thunk(pid: i32, api: &str, is_64: bool) -> Option<(String, String, u64)> {
  let prefixes: [&str; 2] = if is_64 { ["thunk64_", "thunk32_"] } else { ["thunk32_", "thunk64_"] };
  prefixes.iter().find_map(|prefix| {
    let name = format!("{prefix}{api}");
    find_defined_symbol(pid, &name).map(|(path, addr)| (name, path, addr))
  })
}

/// Redirect one of Wine's Vulkan thunks to the overlay's matching hook.
///
/// This is the Vulkan/DXVK path.  Wine's thunks are reached through function
/// pointers DXVK resolved itself, so no GOT slot in the target names them and the
/// redirect has to be on the function itself.
///
/// The trampoline that runs the real thunk is published to the overlay as data
/// before the hook goes in, so a call that arrives the instant the target is
/// released always has somewhere to forward to.  `thunk_api` is the Vulkan entry
/// point whose thunk to hook (see [`find_wine_thunk`]), `hook_symbol` the
/// overlay's Wine-signature function, and `real_slot_symbol` the overlay's data
/// slot for the trampoline.
fn hook_wine_thunk(
  pid: i32,
  c_pid: nix::unistd::Pid,
  orig_regs: nix::libc::user_regs_struct,
  elf: &goblin::elf::Elf,
  base_addr: u64,
  thunk_api: &str,
  hook_symbol: &str,
  real_slot_symbol: &str,
) -> Result<InlineHook, Box<dyn std::error::Error>> {
  let (thunk_symbol, path, addr) = find_wine_thunk(pid, thunk_api, elf.is_64)
    .ok_or_else(|| format!("no target module defines a Wine thunk for {thunk_api}"))?;
  let hook_addr = base_addr
    + find_symbol_offset(elf, hook_symbol)
    .ok_or_else(|| format!("injected library does not export {hook_symbol}"))?;
  let real_slot = base_addr
    + find_symbol_offset(elf, real_slot_symbol)
    .ok_or_else(|| format!("injected library does not export {real_slot_symbol}"))?;

  let hook = install_inline_hook(pid, c_pid, orig_regs, addr, hook_addr, &thunk_symbol, elf.is_64)?;
  // Publish the trampoline *after* the prologue is in place but before anything
  // can call it: the target is stopped for the whole injection, so no call can
  // observe the window between the two writes.  The slot is an `AtomicUsize` in
  // the image, so it is written in the image's own word width.
  let trampoline_bytes = if elf.is_64 { hook.trampoline.to_ne_bytes().to_vec() } else { (hook.trampoline as u32).to_ne_bytes().to_vec() };
  write_to_process(pid, real_slot as usize, &trampoline_bytes)
    .map_err(|e| format!("publishing the trampoline for {thunk_symbol} to {real_slot:#x}: {e}"))?;
  eprintln!(
    "[inject] wine hook: {thunk_symbol} in {path} at {addr:#x} -> {hook_addr:#x}, real via trampoline {:#x}",
    hook.trampoline
  );
  Ok(hook)
}

/// Redirect a GL present entry point at the library that defines it.
///
/// A native GL target names `glXSwapBuffers` in its own relocations and the GOT
/// chain catches it, but a Wine/Proton GL target does not: the unix side
/// `dlopen`s the host's `libGL.so.1` and resolves the entry point into a private
/// function pointer, so no GOT slot names it and Wine has no Vulkan thunk for it
/// -- the GL stack is the host's own library.  The definition in that library is
/// the one place every one of those calls goes through.  `api` is the entry point
/// to patch; the overlay's export of the same name (and the same signature) is
/// the hook, and `real_slot_symbol` is the overlay's data slot for the trampoline
/// that finishes the patched prologue.
fn hook_gl_present(
  pid: i32,
  c_pid: nix::unistd::Pid,
  orig_regs: nix::libc::user_regs_struct,
  elf: &goblin::elf::Elf,
  base_addr: u64,
  api: &str,
  real_slot_symbol: &str,
) -> Result<InlineHook, Box<dyn std::error::Error>> {
  let hook_offset = find_symbol_offset(elf, api).ok_or_else(|| format!("the overlay image does not export {api}"))?;
  let (path, addr) = find_defined_symbol(pid, api).ok_or_else(|| format!("no target module defines {api}"))?;
  let hook_addr = base_addr + hook_offset;
  let real_slot = base_addr
    + find_symbol_offset(elf, real_slot_symbol).ok_or_else(|| format!("the overlay image does not export {real_slot_symbol}"))?;

  let hook = install_inline_hook(pid, c_pid, orig_regs, addr, hook_addr, api, elf.is_64)?;
  // Publish the trampoline *after* the prologue is in place but before anything
  // can call it: the target is stopped for the whole injection, so no call can
  // observe the window between the two writes.  The slot is an `AtomicUsize` in
  // the image, so it is written in the image's own word width.
  let trampoline_bytes = if elf.is_64 { hook.trampoline.to_ne_bytes().to_vec() } else { (hook.trampoline as u32).to_ne_bytes().to_vec() };
  write_to_process(pid, real_slot as usize, &trampoline_bytes)
    .map_err(|e| format!("publishing the trampoline for {api} to {real_slot:#x}: {e}"))?;
  eprintln!(
    "[inject] gl hook: {api} in {path} at {addr:#x} -> {hook_addr:#x}, real via trampoline {:#x}",
    hook.trampoline
  );
  Ok(hook)
}

/// Redirect Wine's cached GLX swap by rewriting the `.bss` slot it calls through.
///
/// This is the Wine/Proton GL present mechanism.  Wine's `x11drv_surface_swap`
/// presents with `call *pglXSwapBuffers`, where `pglXSwapBuffers` is a `.bss`
/// pointer filled once at `X11DRV_OpenGLInit` from `glXGetProcAddressARB`.  Wine
/// therefore never calls any *definition* of `glXSwapBuffers`, so a definition
/// hook -- however many libraries define the name -- is installed and never
/// entered: the overlay maps, reports itself shown, and draws nothing.  The slot
/// is the single place the present goes through, and it is the same shape as a
/// GOT slot: a word the caller reads, which the redirect can rewrite and whose
/// old value is the real function to hand back.
///
/// The slot is patched with the overlay's `glXSwapBuffers` export, and the
/// pointer that was there -- the real swap -- is published to the overlay's
/// trampoline slot, so the overlay's hook calls it to finish the frame.  Nothing
/// mints a trampoline here, because nothing is displaced: the slot held a
/// pointer all along, and it is only the pointer that changes.
///
/// Returns the slots rewritten, so they restore exactly like a GOT patch.
fn hook_wine_glx_slot(
  pid: i32,
  elf: &goblin::elf::Elf,
  base_addr: u64,
  api: &str,
  real_slot_symbol: &str,
) -> Result<Vec<PatchedSlot>, Box<dyn std::error::Error>> {
  let hook_offset = find_symbol_offset(elf, api).ok_or_else(|| format!("the overlay image does not export {api}"))?;
  let hook_addr = base_addr + hook_offset;
  let real_slot = base_addr
    + find_symbol_offset(elf, real_slot_symbol).ok_or_else(|| format!("the overlay image does not export {real_slot_symbol}"))?;

  // Only a Wine module defines the `pglX` cache; the slot name is Wine's, so the
  // search is over the target's own modules and finds `winex11.so` wherever the
  // prefix put it.
  let mut patched = Vec::new();
  for slot_name in WINE_GLX_SWAP_SLOTS {
    for (path, addr, _size) in find_all_defined_symbols(pid, slot_name) {
      // Read the slot in the target's own width.  A zero value means Wine has
      // not filled the cache yet -- patching it would invent a function out of
      // nothing, and the definition hook (or a later attach) is the right answer
      // for a target that has not made a GL context current.
      let mut current = [0u8; 8];
      let read_len = if elf.is_64 { 8 } else { 4 };
      read_from_process(pid, addr as usize, &mut current[..read_len])?;
      let original = u64::from_ne_bytes(current);
      if original == 0 || original == hook_addr {
        continue;
      }

      let bytes = if elf.is_64 { hook_addr.to_ne_bytes().to_vec() } else { (hook_addr as u32).to_ne_bytes().to_vec() };
      poke_bytes(nix::unistd::Pid::from_raw(pid), addr, &bytes)
        .map_err(|e| format!("rewriting the {slot_name} slot at {addr:#x}: {e}"))?;

      // Publish the real swap the slot used to hold, in the image's word width,
      // for the same reason the trampoline is published elsewhere: it is the only
      // copy of the real function the overlay can reach, and the target is
      // stopped for the whole injection so no call can observe the window.
      let original_bytes = if elf.is_64 { original.to_ne_bytes().to_vec() } else { (original as u32).to_ne_bytes().to_vec() };
      write_to_process(pid, real_slot as usize, &original_bytes)
        .map_err(|e| format!("publishing the real {api} {original:#x} to {real_slot:#x}: {e}"))?;

      eprintln!("[inject] wine gl hook: {slot_name} in {path} at {addr:#x}: {original:#x} -> {hook_addr:#x}, real published {original:#x}");
      patched.push(PatchedSlot { slot: addr, original, is_64: elf.is_64 });
    }
  }
  Ok(patched)
}

/// Hook the thunks the Vulkan backend needs beyond present.
///
/// Present alone lets the overlay draw, but the backend also needs the live
/// device and swapchain (acquire) and the swapchain format (create).  Both hooks
/// are optional: a GLX target has no winevulkan, and a build without the Vulkan
/// backend exposes capture hooks that do nothing useful, but neither is a reason
/// to fail an injection whose present hook already works.
fn hook_wine_capture_thunks(
  pid: i32,
  c_pid: nix::unistd::Pid,
  orig_regs: nix::libc::user_regs_struct,
  elf: &goblin::elf::Elf,
  base_addr: u64,
  inline: &mut Vec<InlineHook>,
) {
  let captures = [
    (WINE_ACQUIRE_THUNK_API, OVERLAY_WINE_ACQUIRE_SYMBOL, OVERLAY_REAL_ACQUIRE_SYMBOL),
    (
      WINE_CREATE_SWAPCHAIN_THUNK_API,
      OVERLAY_WINE_CREATE_SWAPCHAIN_SYMBOL,
      OVERLAY_REAL_CREATE_SWAPCHAIN_SYMBOL,
    ),
  ];
  for (thunk_api, hook_symbol, real_slot_symbol) in captures {
    match hook_wine_thunk(pid, c_pid, orig_regs, elf, base_addr, thunk_api, hook_symbol, real_slot_symbol) {
      Ok(hook) => inline.push(hook),
      Err(e) => eprintln!("[inject] optional wine hook {thunk_api} skipped: {e}"),
    }
  }
}

/// Hook the GOT slots the native Vulkan backend needs beyond present.
///
/// Present alone lets the overlay draw, but the backend also needs the live
/// device and swapchain (acquire) and the swapchain format (create).  A native
/// target reaches those through its own GOT slots just as it reaches present,
/// so this is the same rewrite [`hook_symbol`] does for the present candidate --
/// except that the overlay exposes a *second* set of exported hook names, and a
/// target that resolves its entry points through `vkGetInstanceProcAddr` is
/// covered by wrapping the proc-addr lookups instead.
///
/// Only the `vulkan-native` image exports `vkAcquireNextImageKHR`, so checking
/// for it first keeps this a no-op for the Wine and OpenGL images.
fn hook_native_capture(pid: i32, elf: &goblin::elf::Elf, base_addr: u64, patched: &mut Vec<PatchedSlot>) {
  if find_symbol_offset(elf, "vkAcquireNextImageKHR").is_none() {
    return;
  }
  for symbol in [
    "vkAcquireNextImageKHR",
    "vkCreateSwapchainKHR",
    "vkGetDeviceProcAddr",
    "vkGetInstanceProcAddr",
  ] {
    let Some(offset) = find_symbol_offset(elf, symbol) else { continue };
    match hook_symbol(pid, base_addr + offset, symbol) {
      Ok(slots) if !slots.is_empty() => {
        eprintln!("[inject] native capture hook: {symbol} ({} slot(s))", slots.len());
        patched.extend(slots);
      }
      Ok(_) => {}
      Err(e) => eprintln!("[inject] native capture hook {symbol} skipped: {e}"),
    }
  }
}

/// Map the overlay, take over its present calls, and hand it its region.
///
/// `shm_base` is the `SharedMem` allocation in the target -- the same address the
/// probe reads and writes -- and the overlay is given `shm_base + REGION_OFFSET`,
/// its own few kilobytes inside it.
///
/// The order is deliberate.  Present is redirected *first*, while the overlay's
/// frame function still returns immediately because nothing has started it yet;
/// then the entry point runs.  The reverse order would leave a window in which
/// the target could present into a library whose entry point had not yet been
/// reached.
pub fn manual_map_overlay(pid: i32, library_bytes_64: &[u8], library_bytes_32: &[u8], shm_base: u64) -> Result<OverlayInjection, Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  use nix::sys::wait::waitpid;
  use nix::unistd::Pid;

  // Which image fits is the target's bitness, not this injector's.  An x86-64
  // injector driving a 32-bit Wine/Proton target has to map the i386 build;
  // mapping the host-sized one is what produced "Could not find library
  // 'ld-linux-x86-64.so.2'" from *inside* a stray i386 process, because the
  // 64-bit image's `__tls_get_addr` resolved against the injector's own glibc.
  let (libc_path, libc_base) = find_libc_info(pid as u32)?;
  let is_32 = is_32bit_process(libc_base);
  eprintln!("[inject] manual_map_overlay: libc={libc_path} base={libc_base:#x}; target is {}-bit", if is_32 { 32 } else { 64 });

  let library_bytes = if is_32 {
    if library_bytes_32.is_empty() {
      return Err("target is 32-bit but no i386 overlay image was provided".into());
    }
    library_bytes_32
  } else {
    if library_bytes_64.is_empty() {
      return Err("target is 64-bit but no x86_64 overlay image was provided".into());
    }
    library_bytes_64
  };

  let elf = goblin::elf::Elf::parse(library_bytes).map_err(|e| format!("ELF parse error: {}", e))?;
  // Sanity check before anything is written into the target: relocations and
  // machine-code patching are applied with the *image's* ABI, so a mismatch here
  // would produce silent corruption rather than an error.
  if elf.is_64 == is_32 {
    return Err(format!(
      "overlay image is {}-bit but the target is {}-bit",
      if elf.is_64 { 64 } else { 32 },
      if is_32 { 32 } else { 64 }
    )
    .into());
  }
  let c_pid = Pid::from_raw(pid);

  ptrace::attach(c_pid).map_err(|e| format!("ptrace attach failed: {}", e))?;
  waitpid(c_pid, None).map_err(|e| format!("waitpid failed: {}", e))?;
  let orig_regs = ptrace::getregs(c_pid)?;

  let result = start_overlay(pid, &elf, library_bytes, shm_base, c_pid, orig_regs);

  ptrace::setregs(c_pid, orig_regs).ok();
  ptrace::detach(c_pid, None).ok();

  result
}

/// The [`manual_map_overlay`] body, which needs the target attached.
fn start_overlay(pid: i32, elf: &goblin::elf::Elf, library_bytes: &[u8], shm_base: u64, c_pid: nix::unistd::Pid, orig_regs: nix::libc::user_regs_struct) -> Result<OverlayInjection, Box<dyn std::error::Error>> {
  let (base_addr, map_size, site) = map_and_start(pid, elf, library_bytes, c_pid, orig_regs)?;

  let mut chosen_symbol: &'static str = PRESENT_CANDIDATES[0];
  let mut hook_addr: u64 = 0;
  let mut patched: Vec<PatchedSlot> = Vec::new();
  let mut inline: Vec<InlineHook> = Vec::new();
  let mut found = false;

  // The image tells us which present it can service.  An image exporting a GL
  // present is a GL image: it draws from the GL swap, and its `vkQueuePresentKHR`
  // -- exported for a target that presents through either -- is a stub that only
  // forwards, never draws.  Binding such an image to a Vulkan entry point is what
  // made a Wine GL target come up `visible=true, frames=0`: the host loader's
  // `vkQueuePresentKHR` slot was rewritten, the target never calls it, and the
  // image's real GL entry points were never reached because the loop had already
  // reported success.  So a GL image is matched against GL entries only, and only
  // an image with no GL present of its own walks the Vulkan list.
  let gl_image = GL_PRESENT_APIS.iter().any(|(api, _)| find_symbol_offset(elf, api).is_some());

  if gl_image {
    // The Wine half: a Wine/Proton GL target presents with
    // `call *pglXSwapBuffers`, a `.bss` pointer Wine cached once from
    // `glXGetProcAddressARB`.  No definition of `glXSwapBuffers` is called, so
    // this slot is the only place the present goes through, and it is the
    // cheapest redirect besides being the one that actually fires.
    for (api, real_slot_symbol) in GL_PRESENT_APIS {
      match hook_wine_glx_slot(pid, elf, base_addr, api, real_slot_symbol) {
        Ok(p) if !p.is_empty() => {
          eprintln!("[inject] present hook: using Wine's cached {api} slot ({} slot(s) patched)", p.len());
          patched = p;
          found = true;
          break;
        }
        Ok(_) => {}
        Err(e) => eprintln!("[inject] Wine {api} slot hook unavailable: {e}"),
      }
    }
    // The call-site half: a native GL target names `glXSwapBuffers` in its own
    // relocations, so its GOT/PLT slots are the cheapest redirect.
    if !found {
      for (api, _) in GL_PRESENT_APIS {
        if let Some(off) = find_symbol_offset(elf, api) {
          let candidate_hook = base_addr + off;
          if let Ok(p) = hook_symbol(pid, candidate_hook, api) {
            if !p.is_empty() {
              hook_addr = candidate_hook;
              patched = p;
              chosen_symbol = api;
              found = true;
              eprintln!("[inject] present hook: using {api} ({} slot(s) patched)", patched.len());
              break;
            }
          }
        }
      }
    }
    // The definition half: a target that names `glXSwapBuffers` and calls it
    // directly goes through the definition the loader resolved.  A Wine target
    // does not, which is why the slot above is tried first; this stays for the
    // native case and for a Wine build that reaches the symbol itself.
    if !found {
      for (api, real_slot_symbol) in GL_PRESENT_APIS {
        match hook_gl_present(pid, c_pid, orig_regs, elf, base_addr, api, real_slot_symbol) {
          Ok(hook) => {
            eprintln!("[inject] present hook: using the target's own {api} (inline)");
            inline.push(hook);
            found = true;
          }
          Err(e) => eprintln!("[inject] {api} present hook unavailable: {e}"),
        }
      }
    }
    if !found {
      return Err(format!(
        "the overlay image is the GL one, but neither Wine's cached slot, a GOT slot, nor the target's own {} could be redirected",
        GL_PRESENT_APIS.iter().map(|(api, _)| *api).collect::<Vec<_>>().join("/")
      )
      .into());
    }
  } else {
    for sym in PRESENT_CANDIDATES {
      if let Some(off) = find_symbol_offset(elf, sym) {
        let candidate_hook = base_addr + off;
        if let Ok(p) = hook_symbol(pid, candidate_hook, sym) {
          if !p.is_empty() {
            hook_addr = candidate_hook;
            patched = p;
            chosen_symbol = sym;
            found = true;
            eprintln!("[inject] present hook: using {sym} ({} slot(s) patched)", patched.len());
            break;
          }
        }
      }
    }

    // A Wine/Proton target reaches present through none of those GOT slots: DXVK
    // resolves the entry points once and calls the host through Wine's generated
    // PE->unix thunks, so there is nothing in the target's GOT to rewrite and the
    // loop above comes up empty.  Wine's present thunk is a real named function
    // all the same, and patching it is the same hook on the other side of the
    // divide.
    if !found {
      match hook_wine_thunk(
        pid,
        c_pid,
        orig_regs,
        elf,
        base_addr,
        WINE_PRESENT_THUNK_API,
        OVERLAY_WINE_PRESENT_SYMBOL,
        OVERLAY_REAL_PRESENT_SYMBOL,
      ) {
        Ok(hook) => {
          eprintln!("[inject] present hook: using Wine's {WINE_PRESENT_THUNK_API} thunk (inline)");
          inline.push(hook);
          found = true;
        }
        Err(e) => eprintln!("[inject] wine present hook unavailable: {e}"),
      }
    }
  }

  // Once a present is redirected, the Vulkan backend also needs the live device
  // and swapchain and the swapchain format, and the only place those exist in a
  // running target is the acquire and create thunks.  They are optional and
  // skipped cleanly on a target that has neither.
  //
  // Only for a Vulkan image: a GL image has no device or swapchain to capture,
  // and these hooks patch Vulkan entry points by name, which on a GL target
  // would rewrite calls the image will never draw from.
  if found && !gl_image {
    hook_wine_capture_thunks(pid, c_pid, orig_regs, elf, base_addr, &mut inline);
    hook_native_capture(pid, elf, base_addr, &mut patched);
  }

  if !found {
    return Err(format!(
      "no present function redirected; tried {}, Wine's {WINE_PRESENT_THUNK_API} thunk, and the target's own GL entry points",
      PRESENT_CANDIDATES.join(", ")
    )
    .into());
  }

  let entry = base_addr
    + find_symbol_offset(elf, OVERLAY_ENTRY_SYMBOL)
    .ok_or_else(|| format!("injected library does not export {OVERLAY_ENTRY_SYMBOL}"))?;
  let region = shm_base + overlay::REGION_OFFSET as u64;
  let rc = site.call(pid, c_pid, orig_regs, entry, [region, 0, 0, 0, 0, 0])?;

  // The entry point answers 0 for a live overlay and -1 for one that refused --
  // no region, or no renderer compiled in.  Either way the target is now routing
  // its present through a hook that will do nothing, so undo the redirect.
  if rc != 0 {
    let _ = unhook_symbol(pid, &patched);
    let _ = restore_inline_hooks(pid, &inline);
    return Err(format!("{OVERLAY_ENTRY_SYMBOL} refused to start (rc={})", rc as i32).into());
  }

  let stop = base_addr
    + find_symbol_offset(elf, OVERLAY_STOP_SYMBOL)
    .ok_or_else(|| format!("injected library does not export {OVERLAY_STOP_SYMBOL}"))?;
  let inflight = base_addr
    + find_symbol_offset(elf, OVERLAY_INFLIGHT_SYMBOL)
    .ok_or_else(|| format!("injected library does not export {OVERLAY_INFLIGHT_SYMBOL}, so there is no way to tell when the overlay is idle"))?;

  Ok(OverlayInjection { base_addr, end_addr: base_addr + map_size as u64, stop, inflight, is_64: elf.is_64, patched, inline })
}

/// How long a function called into the target gets to return.
///
/// Generous, because the calls are not all trivial -- an injected library's
/// constructors run real code -- but finite, because the alternative to a timeout
/// is a hang that reports nothing at all.
const CALL_DEADLINE: std::time::Duration = std::time::Duration::from_secs(10);

/// How long to wait for a frame already in progress to finish before giving up.
///
/// Only ever reached when something is genuinely wrong: once the present slots are
/// restored no new frame can start, so an in-progress one ends on its own.  Bounded
/// anyway, because a wait that cannot end must not look like a hang.
const IN_OVERLAY_DEADLINE: std::time::Duration = std::time::Duration::from_secs(2);

/// Take an injected overlay back out of a running target.
///
/// Symmetric with [`manual_map_overlay`], with one deliberate exception: the
/// present slots go back *first* and the stop hook runs second.  The reverse
/// order -- stop, then unhook -- is what this function used to do, and it hangs
/// the target outright, for a reason worth keeping in writing because the symptom
/// points nowhere near the cause.
///
/// The teardown is invoked by redirecting a thread to it, and the thread that
/// `ptrace` hands us is the one that has been presenting: on any target drawing
/// every frame, that thread is inside the overlay's own frame, holding the locks
/// that frame needs.  Asking it to also run the teardown means asking the holder
/// for a lock it already holds, and a non-reentrant mutex does not resolve that
/// however long anyone waits -- the target parks in `futex_wait` with its frame
/// counter frozen, and from outside that looks like a perfectly healthy overlay
/// that stopped responding to a detach.
///
/// Restoring the slots first removes the possibility instead of the symptom: with
/// nothing redirecting to the hook, the frame in progress is the last one, and it
/// releases what it holds on its way out.  This then waits for the overlay's own
/// frame count to reach zero, and only then calls in.
///
/// The mapping itself is deliberately left in place.  Unmapping it would mean
/// unmapping code that the target's stack may still be inside -- the hook is
/// still on the stack of whichever thread was presenting -- and a stop hook that
/// only stops drawing has no such problem.  The image stays resident until the
/// target exits, which costs a few hundred KiB and buys not crashing the target on
/// detach.
pub fn stop_overlay(pid: i32, injection: &OverlayInjection) -> Result<(), Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  use nix::sys::wait::waitpid;
  use nix::unistd::Pid;

  let c_pid = Pid::from_raw(pid);
  ptrace::attach(c_pid).map_err(|e| format!("ptrace attach failed: {e}"))?;
  waitpid(c_pid, None).map_err(|e| format!("waitpid failed: {e}"))?;
  let orig_regs = ptrace::getregs(c_pid)?;

  // A target that died between inject and deinject: the slots are in a mapping
  // that is gone, so there is nothing to restore and nothing to tell.
  if injection.patched.is_empty() && injection.inline.is_empty() {
    ptrace::setregs(c_pid, orig_regs).ok();
    ptrace::detach(c_pid, None).ok();
    return Err("target is gone".into());
  }

  let result = (|| {
    // Take the redirect away *before* calling into the overlay; see this function's
    // docs for why the other order deadlocks.  It also makes the wait below
    // terminate: with nothing left routing present to the hook, the frame in
    // progress is the last one.  Both kinds of redirect go back here: the GOT
    // slots for a native target, the patched prologues for a Wine one.
    unhook_symbol(pid, &injection.patched)?;
    restore_inline_hooks(pid, &injection.inline)?;

    // Now wait for that frame to end, asking the overlay rather than the thread.
    //
    // The obvious question to ask here is whether the hijacked thread's
    // instruction pointer is inside the image, and it is the wrong one: a frame
    // spends most of its time inside the GL driver and Xlib, which are nowhere
    // near this image, so a thread that is unmistakably mid-frame very often has
    // an address that looks like it has nothing to do with the overlay -- while
    // still holding `RENDER`, which is the first lock the teardown needs.  Whether
    // a given run deadlocks then comes down to where in the frame the thread
    // happened to be caught, which is why it reads as an overlay that occasionally
    // stops responding to a detach and never as a teardown that can hang.
    //
    // The overlay counts frames in shared memory for exactly this question, and it
    // covers the real swap as well as the overlay's half -- see the guard in its
    // present hook.  With the slots restored the count only drains, so waiting for
    // zero cannot itself wait forever; the deadline is there to say so rather than
    // to rescue a situation that cannot arise.
    let deadline = std::time::Instant::now() + IN_OVERLAY_DEADLINE;
    let mut regs = orig_regs;
    let mut inflight = read_inflight(pid, injection)?;
    while inflight != 0 {
      if std::time::Instant::now() >= deadline {
        return Err(format!(
          "{inflight} overlay frame(s) still running {IN_OVERLAY_DEADLINE:?} after the redirect was removed, \
           and the teardown cannot run while one holds its locks"
        )
        .into());
      }
      // Let it finish the frame it is in, then look again.  The target has to be
      // running for that to happen at all, which is why this detaches between
      // polls rather than reading the count while holding it stopped.
      ptrace::setregs(c_pid, regs).ok();
      ptrace::detach(c_pid, None).ok();
      std::thread::sleep(std::time::Duration::from_millis(1));
      ptrace::attach(c_pid).map_err(|e| format!("ptrace re-attach failed: {e}"))?;
      waitpid(c_pid, None).map_err(|e| format!("waitpid after re-attach failed: {e}"))?;
      regs = ptrace::getregs(c_pid)?;
      inflight = read_inflight(pid, injection)?;
    }

    // Where to put the thread back afterwards.
    //
    // This has to be the registers read *last*, not the ones captured before any
    // of the waiting above.  They differ whenever the wait loop ran, and the
    // difference is the whole point: the earlier snapshot is from a thread
    // possibly partway through a frame, and the overlay's state has been torn down
    // in the meantime.  Writing that one back resumes the thread mid-frame in a
    // library that no longer expects to be running, and the result is a fault loop
    // through ImGui internals -- not a crash the target can be blamed for, and
    // not something that reproduces reliably, because it depends on where the
    // thread happened to be caught.
    let resume_at = regs;

    // A fresh call site rather than the one the injection used: it was mapped
    // anonymously with no record kept of where, and an 8 KiB page left mapped in
    // a target for the rest of its life is a worse trade than one more mmap at
    // teardown time.
    let site = CallSite::new(pid, c_pid, regs, injection.is_64)?;
    let rc = site.call(pid, c_pid, regs, injection.stop, [0; 6])?;
    eprintln!("[inject] overlay stop returned {}", rc as i32);
    Ok(resume_at)
  })();

  match result {
    Ok(resume_at) => {
      ptrace::setregs(c_pid, resume_at).ok();
      ptrace::detach(c_pid, None).ok();
      Ok(())
    }
    Err(e) => {
      ptrace::setregs(c_pid, orig_regs).ok();
      ptrace::detach(c_pid, None).ok();
      Err(e)
    }
  }
}

/// How many overlay frames the target is executing right now.
///
/// Read as data with `process_vm_readv`, which means it can be polled while the
/// target runs rather than only while a thread is stopped -- the wait is the one
/// place where stopping the target would defeat the purpose of waiting.
///
/// A failed read is an error, never a zero.  Reading "idle" from a count nobody
/// could read would skip the wait entirely and reproduce the deadlock this
/// exists to prevent, only quietly.
fn read_inflight(pid: i32, injection: &OverlayInjection) -> Result<u32, Box<dyn std::error::Error>> {
  let mut buf = [0u8; 4];
  read_from_process(pid, injection.inflight as usize, &mut buf)
    .map_err(|e| format!("overlay in-flight frame count at {:#x} is unreadable: {e}", injection.inflight))?;
  Ok(u32::from_ne_bytes(buf))
}

/// A place in the target to call functions *from*: a landing pad to return to,
/// and a stack to run them on.
///
/// This exists because the obvious version is wrong in a way that looks like it
/// works.  Parking the `int3` on the thread's own stack, just below `rsp`, does
/// give the callee a `SIGTRAP` to stop on — on a target whose stack is
/// executable.  Every 64-bit Linux user process since the NX bit became the
/// default has a stack that is *not* executable, so the `int3` is never actually
/// fetched: the instruction fetch faults instead and the call ends in `SIGSEGV`
/// with `rip` pointing exactly at the trap address, which reads like a
/// successfully-returned call that happened to fault at the end.
///
/// So the pad goes in memory we allocate ourselves and mark executable, and the
/// scratch stack goes with it rather than being borrowed from the target's, for
/// the same reason: a caller's stack depth is not ours to guess at.
///
/// One pad serves every call in an injection — the `.init_array` entries, the
/// overlay's entry point, its teardown — which is why it is created once per
/// injection and threaded through rather than mapped per call.
#[derive(Debug, Clone, Copy)]
struct CallSite {
  /// Address of an `int3`: where the callee "returns" to.
  pad: u64,
  /// Top of the scratch stack, where the return address is planted.
  stack_top: u64,
  /// Whether the target is 64-bit -- the difference between passing arguments
  /// in registers (SysV AMD64) and pushing them (i386 cdecl).
  is_64: bool,
}

impl CallSite {
  /// Reserve a landing pad and a scratch stack in the target.
  ///
  /// One RWX mapping, split down the middle: the pad is a single byte of code at
  /// the bottom, the stack grows down from the top.  The stack has to hold the
  /// deepest callee we plant into it, and the overlay's teardown
  /// (`muramasa_overlay_stop`) drops an ImGui context and a Vulkan device, which
  /// runs far past a page, so the mapping is sized for that rather than for the
  /// `.init_array` entry points alone.  RWX rather than W|X because a code page
  /// has to be writable to be planted into, and turning the write off afterwards
  /// would be one more syscall in a target that has to be left alone.
  fn new(pid: i32, c_pid: nix::unistd::Pid, orig_regs: nix::libc::user_regs_struct, is_64: bool) -> Result<Self, Box<dyn std::error::Error>> {
    const PROT_RWX: u64 = 1 | 2 | 4;
    const MAP_PRIVATE_ANON: u64 = 0x02 | 0x20;
    const SIZE: u64 = 0x100000;

    let base = mmap_in_target(pid, SIZE as usize, c_pid, orig_regs, PROT_RWX, MAP_PRIVATE_ANON)?;
    write_to_process(pid, base as usize, &[0xCC])?;
    eprintln!("[inject] call site: pad at {base:#x}, scratch stack {:#x}..{:#x}", base + SIZE / 2, base + SIZE);
    Ok(Self { pad: base, stack_top: base + SIZE, is_64 })
  }

  /// Call one function inside the target and wait for it to return.
  ///
  /// Returns whatever the callee left in `rax`.
  fn call(
    &self,
    pid: i32,
    c_pid: nix::unistd::Pid,
    orig_regs: nix::libc::user_regs_struct,
    func: u64,
    args: [u64; 6],
  ) -> Result<u64, Box<dyn std::error::Error>> {
    use nix::sys::ptrace;
    use nix::sys::signal::Signal;
    use nix::sys::wait::{WaitPidFlag, WaitStatus, waitpid};

    let mut regs = orig_regs;
    regs.rip = func;

    // The thread was almost certainly attached while stopped inside a syscall,
    // and a syscall interrupted that way leaves `rax` holding `-ERESTARTSYS`.
    // On the next return to user mode the kernel's restart path sees that and
    // does `regs->ax = regs->orig_ax; regs->ip -= 2;` -- rewriting the `rip` we
    // just installed to `func - 2` and dropping execution into whatever two
    // bytes precede the callee.  That is exactly the "trapped at func-1/func-2"
    // signature this used to fail with.  Marking `orig_rax` as "no syscall in
    // progress" and giving `rax` a non-restart value stops the rewrite; the
    // syscall itself is abandoned, which is what we want since the thread is
    // being borrowed, not resumed.
    regs.orig_rax = u64::MAX;
    regs.rax = 0;

    // No `call` instruction is executed here -- the jump is made by writing `rip`
    // directly -- so the return address has to be placed by hand, and with it the
    // one piece of state a callee is entitled to assume without being told: where
    // the stack pointer sits *after* a call has pushed its return address.
    //
    // The ABI is specific about this, and getting it wrong is invisible until it
    // is not: before a `call` the stack is 16-byte aligned, and pushing the
    // 8-byte return address leaves the callee with `rsp == 8 (mod 16)`.  A frame
    // compiled for that will align its own locals against it, so handing the
    // callee an already-aligned pointer instead shifts every 16-byte boundary it
    // relies on by eight.  Most code never notices -- scalar SSE loads only want
    // four -- but an aligned 16-byte store (`movaps`) to a stack slot now straddles
    // a boundary and takes a #GP that surfaces as SIGSEGV somewhere deep inside a
    // call the caller had no reason to suspect.
    if self.is_64 {
      regs.rsp = (self.stack_top & !0xF) - 0x8;
      write_to_process(pid, regs.rsp as usize, &self.pad.to_ne_bytes())?;

      // System V AMD64 argument registers, in order.
      regs.rdi = args[0];
      regs.rsi = args[1];
      regs.rdx = args[2];
      regs.rcx = args[3];
      regs.r8 = args[4];
      regs.r9 = args[5];
    } else {
      // i386 cdecl: the caller pushes the return address last and the arguments
      // before it, so at the callee's first instruction `[esp]` is the return
      // address and `[esp+4]` is the first argument.  The ABI wants the stack
      // 16-byte aligned *at* the call, which is exactly `esp` before the return
      // address is pushed; a frame compiled to that assumption misaligns every
      // 16-byte spill if it is off, and the fault surfaces deep inside the
      // callee.  `call` is not executed, so the return address is planted by
      // hand, one word below the argument block.
      let frame = 4 + 4 * args.len() as u64;
      let sp_at_call = (self.stack_top - frame) & !0xF;
      regs.rsp = sp_at_call - 4;
      write_to_process(pid, regs.rsp as usize, &(self.pad as u32).to_ne_bytes())?;
      let mut arg_words = Vec::with_capacity(args.len() * 4);
      for arg in args {
        arg_words.extend_from_slice(&(arg as u32).to_ne_bytes());
      }
      write_to_process(pid, sp_at_call as usize, &arg_words)?;
    }

    eprintln!("[inject] call {func:#x} args={args:?} (entry_rsp={:#x}, return to pad {:#x})", regs.rsp, self.pad);
    ptrace::setregs(c_pid, regs)?;
    ptrace::cont(c_pid, None)?;

    // Polled rather than blocking, because a callee that never comes back is the
    // single most likely failure here and a blocking `waitpid` reports it as
    // nothing at all: the caller hangs, and the target sits there apparently
    // healthy with a debugger attached.  With a deadline the same situation comes
    // back as an address, which is usually enough to name the culprit.
    let deadline = std::time::Instant::now() + CALL_DEADLINE;
    loop {
      match waitpid(c_pid, Some(WaitPidFlag::WNOHANG)) {
        Ok(WaitStatus::Stopped(_, Signal::SIGTRAP)) => {
          let result = ptrace::getregs(c_pid)?;
          if result.rip != self.pad {
            // A SIGTRAP is not enough on its own: Wine delivers its own traps,
            // and a thread resumed mid-syscall can stop somewhere that has
            // nothing to do with the call we planted.  Saying where it stopped
            // turns "the return value is nonsense" into a specific answer.
            eprintln!(
              "[inject] call {func:#x}: stopped at {:#x} (expected pad {:#x}), rax={:#x}{}",
              result.rip, self.pad, result.rax, fault_detail(c_pid)
            );
          }
          return Ok(result.rax);
        }
        Ok(WaitStatus::StillAlive) => {}
        Ok(other) => {
          // A fault here is the single most useful thing to report precisely:
          // without the faulting address it is indistinguishable from a hundred
          // other reasons a callee could die, and with it the answer is usually
          // obvious (an unmapped TLS block, a stack that ran off the scratch area,
          // a null region pointer).
          return Err(format!("callee at {func:#x} did not return cleanly: {other:?}{}", fault_detail(c_pid)).into());
        }
        Err(nix::errno::Errno::EINTR) => {}
        Err(e) => return Err(format!("callee at {func:#x}: waitpid failed: {e}").into()),
      }
      if std::time::Instant::now() >= deadline {
        return Err(format!("callee at {func:#x} did not return within {CALL_DEADLINE:?}{}", fault_detail(c_pid)).into());
      }
      std::thread::sleep(std::time::Duration::from_millis(1));
    }
  }
}

/// The faulting address and register state behind a non-`SIGTRAP` stop.
///
/// Best-effort by design: `PTRACE_GETSIGINFO` can itself fail, and a diagnostic
/// that turns a clear failure into a confusing one is worse than no diagnostic.
fn fault_detail(c_pid: nix::unistd::Pid) -> String {
  use nix::sys::ptrace;
  let mut detail = String::new();
  // Not an early return: a timeout is the case where the process is still
  // running, `getsiginfo` has nothing to say about it, and the registers are
  // then the *only* evidence of where the callee got stuck.  Losing them because
  // there was no signal to describe leaves the timeout reporting nothing at all.
  match ptrace::getsiginfo(c_pid) {
    Ok(siginfo) => {
      // SAFETY: the kernel filled this `siginfo_t` in from the stop we just
      // observed, and the SI_KERNEL/si_addr union is valid to read for a SIGSEGV.
      let si_addr = unsafe { siginfo.si_addr() } as usize;
      detail.push_str(&format!(" [si_addr={si_addr:#x} si_code={}]", siginfo.si_code));
    }
    Err(_) => detail.push_str(" [no siginfo: the callee is still running]"),
  }
  if let Ok(r) = ptrace::getregs(c_pid) {
    detail.push_str(&format!(
      " [rip={:#x} rsp={:#x} rax={:#x} rdi={:#x} rbp={:#x} rbx={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}]",
      r.rip, r.rsp, r.rax, r.rdi, r.rbp, r.rbx, r.r12, r.r13, r.r14, r.r15
    ));
    detail.push_str(&stack_window(c_pid, r.rsp));
  }
  detail
}

/// The eight words either side of `rsp`, as an address/word table.
///
/// The stack around the fault is usually the whole story: a bogus return
/// address, a frame pointer pointing at nothing, a slot that should hold a
/// sentinel and holds a pointer instead.  Sixteen words is enough to see any of
/// those and short enough to stay readable.
fn stack_window(c_pid: nix::unistd::Pid, rsp: u64) -> String {
  let start = rsp.saturating_sub(0x40) & !7;
  let mut buf = [0u8; 0xC0];
  if read_from_process(c_pid.as_raw(), start as usize, &mut buf).is_err() {
    return String::new();
  }
  let mut out = String::from("\n      stack:");
  for (i, chunk) in buf.chunks_exact(8).enumerate() {
    out.push_str(&format!(
      "\n        {:#012x}: {:#018x}",
      start + (i as u64) * 8,
      u64::from_ne_bytes(chunk.try_into().expect("8-byte chunk"))
    ));
  }
  out
}

// ── Helpers ──────────────────────────────────────────────────────────────

/// Write bytes to a target process using process_vm_writev.
fn write_to_process(pid: i32, addr: usize, data: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  use nix::sys::uio::{RemoteIoVec, process_vm_writev};
  use nix::unistd::Pid;

  let local = std::io::IoSlice::new(data);
  let remote = RemoteIoVec { base: addr, len: data.len() };

  let written = process_vm_writev(Pid::from_raw(pid), &[local], &[remote])
    .map_err(|e| format!("process_vm_writev of {} bytes to {addr:#x} failed: {}", data.len(), e))?;

  if written != data.len() {
    return Err(format!("Short write: wrote {} of {} bytes", written, data.len()).into());
  }

  Ok(())
}

/// Read bytes from a target process using process_vm_readv.
fn read_from_process(pid: i32, addr: usize, buf: &mut [u8]) -> Result<(), Box<dyn std::error::Error>> {
  use nix::sys::uio::{RemoteIoVec, process_vm_readv};
  use nix::unistd::Pid;

  let len = buf.len();
  let mut local = [std::io::IoSliceMut::new(buf)];
  let remote = [RemoteIoVec { base: addr, len }];

  let read = process_vm_readv(Pid::from_raw(pid), &mut local, &remote).map_err(|e| format!("process_vm_readv failed: {}", e))?;

  if read != buf.len() {
    return Err(format!("Short read: {} of {} bytes", read, buf.len()).into());
  }

  Ok(())
}

// ── Diagnostics ──────────────────────────────────────────────────────────

/// Dump 64-bit user_regs_struct in compact form.
fn dump_regs_64(pid: i32, label: &str) {
  match nix::sys::ptrace::getregs(nix::unistd::Pid::from_raw(pid)) {
    Ok(r) => eprintln!(
      "[diag] {} 64-bit: rip={:#x} rsp={:#x} rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} \
             rsi={:#x} rdi={:#x} rbp={:#x} r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} \
             r13={:#x} r14={:#x} r15={:#x} orig_rax={} cs={:#x} ss={:#x} eflags={:#x}",
      label, r.rip, r.rsp, r.rax, r.rbx, r.rcx, r.rdx, r.rsi, r.rdi, r.rbp, r.r8, r.r9, r.r10, r.r11, r.r12, r.r13, r.r14, r.r15, r.orig_rax, r.cs, r.ss, r.eflags
    ),
    Err(e) => eprintln!("[diag] {} getregs failed: {}", label, e),
  }
}

// ── i386 compat register helpers (PTRACE_SETREGSET) ──────────────────────

const NT_PRSTATUS: i64 = 1;
const PTRACE_GETREGSET: u32 = 0x4204;
const PTRACE_SETREGSET: u32 = 0x4205;

/// Kernel's `struct user_regs32` — the 32-bit compat register view.
/// This is what PTRACE_SETREGSET / PTRACE_GETREGSET with NT_PRSTATUS operate on.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct UserRegs32 {
  ebx: u32,
  ecx: u32,
  edx: u32,
  esi: u32,
  edi: u32,
  ebp: u32,
  eax: u32,
  xds: u32,
  xes: u32,
  xfs: u32,
  xgs: u32,
  orig_eax: u32,
  eip: u32,
  xcs: u32,
  eflags: u32,
  esp: u32,
  xss: u32,
}

/// Kernel `struct iovec` used by PTRACE_GETREGSET / PTRACE_SETREGSET.
#[repr(C)]
struct KernelIovec {
  iov_base: *mut std::ffi::c_void,
  iov_len: usize,
}

/// Truncate a 64-bit `user_regs_struct` to a 32-bit `UserRegs32`.
fn regs64_to_32(r: &nix::libc::user_regs_struct) -> UserRegs32 {
  UserRegs32 {
    ebx: r.rbx as u32,
    ecx: r.rcx as u32,
    edx: r.rdx as u32,
    esi: r.rsi as u32,
    edi: r.rdi as u32,
    ebp: r.rbp as u32,
    eax: r.rax as u32,
    xds: r.ds as u32,
    xes: r.es as u32,
    xfs: r.fs as u32,
    xgs: r.gs as u32,
    orig_eax: r.orig_rax as u32,
    eip: r.rip as u32,
    xcs: r.cs as u32,
    eflags: r.eflags as u32,
    esp: r.rsp as u32,
    xss: r.ss as u32,
  }
}

/// Write 32-bit compat registers via PTRACE_SETREGSET.
fn ptrace_setregs32(pid: nix::unistd::Pid, regs: &UserRegs32) -> Result<(), nix::Error> {
  let iov = KernelIovec {
    iov_base: regs as *const _ as *mut std::ffi::c_void,
    iov_len: std::mem::size_of::<UserRegs32>(),
  };
  let ret = unsafe {
    nix::libc::ptrace(
      PTRACE_SETREGSET,
      pid.as_raw(),
      NT_PRSTATUS as nix::libc::c_long,
      &iov as *const _ as *mut std::ffi::c_void,
    )
  };
  if ret == -1 { Err(nix::errno::Errno::last()) } else { Ok(()) }
}

/// Read 32-bit compat registers via PTRACE_GETREGSET.
fn ptrace_getregs32(pid: nix::unistd::Pid) -> Result<UserRegs32, nix::Error> {
  let mut regs = UserRegs32::default();
  let mut iov = KernelIovec {
    iov_base: &mut regs as *mut _ as *mut std::ffi::c_void,
    iov_len: std::mem::size_of::<UserRegs32>(),
  };
  let ret = unsafe {
    nix::libc::ptrace(
      PTRACE_GETREGSET,
      pid.as_raw(),
      NT_PRSTATUS as nix::libc::c_long,
      &mut iov as *mut _ as *mut std::ffi::c_void,
    )
  };
  if ret == -1 { Err(nix::errno::Errno::last()) } else { Ok(regs) }
}

/// Dump 32-bit compat register state for diagnostics.
fn dump_regs_compat(pid: i32, label: &str) {
  match ptrace_getregs32(nix::unistd::Pid::from_raw(pid)) {
    Ok(r) => eprintln!(
      "[diag] {} compat: eip={:#x} eax={:#x} ebx={:#x} ecx={:#x} edx={:#x} \
             esi={:#x} edi={:#x} ebp={:#x} esp={:#x} eflags={:#x} cs={:#x} ss={:#x} \
             orig_eax={:#x}",
      label, r.eip, r.eax, r.ebx, r.ecx, r.edx, r.esi, r.edi, r.ebp, r.esp, r.eflags, r.xcs, r.xss, r.orig_eax
    ),
    Err(e) => eprintln!("[diag] {} getregs32 failed: {}", label, e),
  }
}

/// Find the address of `__libc_dlopen_mode` in the target process by parsing
/// the target's own libc ELF — no cross-process offset assumptions.
fn find_dlopen_in_target(pid: i32) -> Result<u64, Box<dyn std::error::Error>> {
  let (libc_path, libc_base) = find_libc_info(pid as u32)?;

  let bytes = read_elf_from_path(&libc_path)?;
  let elf = goblin::elf::Elf::parse(&bytes).map_err(|e| format!("ELF parse error on {}: {}", libc_path, e))?;

  for sym in elf.dynsyms.iter() {
    let name = elf.dynstrtab.get_at(sym.st_name).unwrap_or("");
    if name == "__libc_dlopen_mode" || name == "dlopen" {
      if sym.st_shndx != goblin::elf::section_header::SHN_UNDEF as usize && sym.st_value != 0 {
        return Ok(libc_base + sym.st_value);
      }
    }
  }

  Err(format!("Could not find __libc_dlopen_mode or dlopen in {}", libc_path).into())
}

/// Read an ELF file from a path, handling container path remapping.
/// ContainerContainerContainerContainer-style launchersstyle launchersstyle launchersstyle launchers (bwrap) mapmapmapmap host root under `/run/host`.
fn read_elf_from_path(path: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  if let Ok(bytes) = fs::read(path) {
    return Ok(bytes);
  }
  if let Some(stripped) = path.strip_prefix("/run/host") {
    if let Ok(bytes) = fs::read(stripped) {
      return Ok(bytes);
    }
  }
  Err(format!("Could not read ELF at {} (also tried stripping /run/host)", path).into())
}

/// Parse /proc/<pid>/maps to find the file path and base address of libc.
fn find_libc_info(pid: u32) -> Result<(String, u64), Box<dyn std::error::Error>> {
  let maps_path = format!("/proc/{}/maps", pid);
  let file = fs::File::open(&maps_path).map_err(|e| format!("Failed to open maps: {}", e))?;
  let reader = BufReader::new(file);

  for line in reader.lines() {
    let line = line.map_err(|e| format!("Failed to read maps: {}", e))?;
    if line.contains("libc.so.6") || line.contains("libc-") {
      if let Some(addr_range) = line.split_whitespace().next() {
        if let Some(start_str) = addr_range.split('-').next() {
          let base = u64::from_str_radix(start_str, 16).map_err(|e| format!("Failed to parse address: {}", e))?;
          let path = line.split_whitespace().nth(5).unwrap_or("").to_string();
          if !path.is_empty() && path.starts_with('/') {
            return Ok((path, base));
          }
        }
      }
    }
  }

  Err(format!("Could not find libc in /proc/{}/maps", pid).into())
}

/// Allocate memory in the target process by injecting an mmap syscall.
/// `prot`: mmap protection flags (7=RWX for code, 3=RW for data).
///
/// Supports both x86_64 and i386 (32-bit) targets.  For i386, uses
/// `int 0x80` + mmap2 (syscall 192) with i386 argument registers.
fn mmap_in_target(pid: i32, size: usize, c_pid: nix::unistd::Pid, orig_regs: nix::libc::user_regs_struct, prot: u64, flags: u64) -> Result<u64, Box<dyn std::error::Error>> {
  eprintln!("[inject] mmap_in_target: size={:#x}, tid={}", size, c_pid);
  let (libc_path, libc_base) = find_libc_info(pid as u32)?;
  eprintln!("[inject] mmap_in_target: libc={} base={:#x}", libc_path, libc_base);

  let is_32 = is_32bit_process(libc_base);
  eprintln!("[inject] mmap_in_target: target is {}-bit", if is_32 { 32 } else { 64 });

  if is_32 { mmap_in_target_i386(pid, size, c_pid, orig_regs, prot, flags, libc_base) } else { mmap_in_target_x86_64(pid, size, c_pid, orig_regs, prot, flags, libc_base) }
}

/// x86_64 mmap: uses `syscall` (0x0F 0x05), rax=9 (__NR_mmap),
/// args in rdi/rsi/rdx/r10/r8/r9.
fn mmap_in_target_x86_64(pid: i32, size: usize, c_pid: nix::unistd::Pid, orig_regs: nix::libc::user_regs_struct, prot: u64, flags: u64, libc_base: u64) -> Result<u64, Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  use nix::sys::signal::Signal;
  use nix::sys::wait::{WaitStatus, waitpid};

  let syscall_addr = find_syscall_instruction(pid, libc_base)?;
  eprintln!("[inject] mmap_in_target_x86_64: syscall instruction at {:#x}", syscall_addr);

  // PTRACE_POKETEXT patch: inject int3 (0xCC) right after the syscall
  // instruction (0x0F 0x05).  POKETEXT bypasses page protections so this
  // works even on RX-only libc pages.  After sysret the CPU lands on our
  // int3 → SIGTRAP, giving us back control cleanly.
  // Read the bytes we are about to overwrite, so they can all be put back --
  // `peek_bytes` covers the same range `poke_bytes` writes, which is more
  // than one word whenever the gadget sits at offset 6 or 7.
  let orig_gadget = peek_bytes(c_pid, syscall_addr, 3)?;
  poke_bytes(c_pid, syscall_addr, &[0x0F, 0x05, 0xCC])?;

  // Set up mmap syscall args and jump to the patched instruction.
  let mut new_regs = orig_regs;
  new_regs.rax = 9; // __NR_mmap
  new_regs.rdi = 0; // addr = NULL
  new_regs.rsi = size as u64; // length
  new_regs.rdx = prot; // prot
  new_regs.r10 = flags; // flags (MAP_PRIVATE|MAP_ANONYMOUS=0x22, MAP_SHARED|MAP_ANONYMOUS=0x21)
  new_regs.r8 = u64::MAX; // fd = -1
  new_regs.r9 = 0; // offset = 0
  new_regs.rip = syscall_addr;

  ptrace::setregs(c_pid, new_regs)?;
  ptrace::cont(c_pid, None)?;

  let result: Result<u64, Box<dyn std::error::Error>> = match waitpid(c_pid, None) {
    Ok(WaitStatus::Stopped(_, Signal::SIGTRAP)) => {
      let result_regs = ptrace::getregs(c_pid)?;
      poke_bytes(c_pid, syscall_addr, &orig_gadget)?;
      Ok(result_regs.rax)
    }
    Ok(status) => {
      let _ = poke_bytes(c_pid, syscall_addr, &orig_gadget);
      Err(format!("mmap syscall failed, unexpected: {:?}", status).into())
    }
    Err(e) => {
      let _ = poke_bytes(c_pid, syscall_addr, &orig_gadget);
      Err(format!("waitpid for mmap failed: {}", e).into())
    }
  };

  let mapped_addr = result?;
  if mapped_addr == 0 || mapped_addr == u64::MAX {
    eprintln!("[inject] mmap_in_target_x86_64: FAILED rax={:#x}", mapped_addr);
    return Err("mmap in target failed".into());
  }

  eprintln!("[inject] mmap_in_target_x86_64: OK addr={:#x}", mapped_addr);
  Ok(mapped_addr)
}

/// i386 mmap: uses `int 0x80` (0xCD 0x80), eax=192 (__NR_mmap2),
/// args in ebx/ecx/edx/esi/edi/ebp.
///
/// When running on x86_64 with a 32-bit compat process under ptrace, the
/// kernel reads syscall arguments from the low-32-bit " compat register "
/// aliases of the full 64-bit user_regs_struct (ebx, ecx, edx, esi, edi, ebp).
fn mmap_in_target_i386(pid: i32, size: usize, c_pid: nix::unistd::Pid, orig_regs: nix::libc::user_regs_struct, prot: u64, flags: u64, libc_base: u64) -> Result<u64, Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  use nix::sys::signal::Signal;
  use nix::sys::wait::{WaitStatus, waitpid};

  let int80_addr = find_int80_instruction(pid, libc_base)?;
  eprintln!("[inject] mmap_in_target_i386: int 0x80 instruction at {:#x}", int80_addr);

  // Patch: int 0x80 (CD 80) + int3 (CC) so we regain control after the
  // syscall returns.
  // Read the bytes we are about to overwrite, so they can all be put back --
  // `peek_bytes` covers the same range `poke_bytes` writes, which is more
  // than one word whenever the gadget sits at offset 6 or 7.
  let orig_gadget = peek_bytes(c_pid, int80_addr, 3)?;
  poke_bytes(c_pid, int80_addr, &[0xCD, 0x80, 0xCC])?;

  // i386 mmap2 syscall args:
  //   eax = 192 (__NR_mmap2)
  //   ebx = addr  (NULL)
  //   ecx = length
  //   edx = prot
  //   esi = flags (MAP_PRIVATE|MAP_ANONYMOUS=0x22, MAP_SHARED|MAP_ANONYMOUS=0x21)
  //   edi = fd    (-1)
  //   ebp = offset (page offset, 0 for mmap2)
  let mut new_regs = orig_regs;
  new_regs.rax = 192; // __NR_mmap2
  new_regs.rbx = 0; // addr = NULL
  new_regs.rcx = size as u64; // length
  new_regs.rdx = prot; // prot
  new_regs.rsi = flags; // flags
  new_regs.rdi = 0xFFFFFFFF; // fd = -1 (32-bit)
  new_regs.rbp = 0; // offset = 0
  new_regs.rip = int80_addr;
  // Ensure orig_rax = -1 so the kernel's syscall-restart path never
  // adjusts RIP by -2 on PTRACE_CONT.
  new_regs.orig_rax = u64::MAX;

  ptrace::setregs(c_pid, new_regs)?;
  // ── Diagnostics: dump register state after SETREGS ──
  dump_regs_64(c_pid.as_raw(), "mmap_i386 after SETREGS");
  ptrace::cont(c_pid, None)?;

  let result: Result<u64, Box<dyn std::error::Error>> = match waitpid(c_pid, None) {
    Ok(WaitStatus::Stopped(_, Signal::SIGTRAP)) => {
      let result_regs = ptrace::getregs(c_pid)?;
      poke_bytes(c_pid, int80_addr, &orig_gadget)?;
      Ok(result_regs.rax)
    }
    Ok(status) => {
      let _ = poke_bytes(c_pid, int80_addr, &orig_gadget);
      Err(format!("mmap2 int 0x80 failed, unexpected: {:?}", status).into())
    }
    Err(e) => {
      let _ = poke_bytes(c_pid, int80_addr, &orig_gadget);
      Err(format!("waitpid for mmap2 failed: {}", e).into())
    }
  };

  // Restore original registers so the thread is left in a clean state.
  // Restore BOTH the 64-bit view (PTRACE_SETREGS) AND the 32-bit compat
  // view (PTRACE_SETREGSET) so subsequent code that reads the compat
  // registers via ptrace_getregs32 sees a clean state.
  ptrace::setregs(c_pid, orig_regs).ok();
  let orig_r32 = regs64_to_32(&orig_regs);
  ptrace_setregs32(c_pid, &orig_r32).ok();

  let mapped_addr = result?;
  if mapped_addr == 0 || mapped_addr as u32 == u32::MAX {
    eprintln!("[inject] mmap_in_target_i386: FAILED rax={:#x}", mapped_addr);
    return Err("mmap2 in target failed".into());
  }

  eprintln!("[inject] mmap_in_target_i386: OK addr={:#x}", mapped_addr);
  Ok(mapped_addr)
}

/// Run a single raw syscall in the target via a patched `syscall; int3`
/// gadget, restoring the process to a clean state afterwards.  Returns the
/// syscall's return value in rax.
fn run_syscall_x86_64(c_pid: nix::unistd::Pid, orig_regs: nix::libc::user_regs_struct, syscall_addr: u64, nr: u64, rdi: u64, rsi: u64, rdx: u64, r10: u64, r8: u64, r9: u64) -> Result<u64, Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  use nix::sys::signal::Signal;
  use nix::sys::wait::{WaitStatus, waitpid};

  // Read the bytes we are about to overwrite, so they can all be put back --
  // `peek_bytes` covers the same range `poke_bytes` writes, which is more
  // than one word whenever the gadget sits at offset 6 or 7.
  let orig_gadget = peek_bytes(c_pid, syscall_addr, 3)?;
  poke_bytes(c_pid, syscall_addr, &[0x0F, 0x05, 0xCC])?;

  let mut new_regs = orig_regs;
  new_regs.rax = nr;
  new_regs.rdi = rdi;
  new_regs.rsi = rsi;
  new_regs.rdx = rdx;
  new_regs.r10 = r10;
  new_regs.r8 = r8;
  new_regs.r9 = r9;
  new_regs.rip = syscall_addr;
  new_regs.orig_rax = u64::MAX;

  ptrace::setregs(c_pid, new_regs)?;
  ptrace::cont(c_pid, None)?;

  let result: Result<u64, Box<dyn std::error::Error>> = match waitpid(c_pid, None) {
    Ok(WaitStatus::Stopped(_, Signal::SIGTRAP)) => {
      let result_regs = ptrace::getregs(c_pid)?;
      poke_bytes(c_pid, syscall_addr, &orig_gadget)?;
      Ok(result_regs.rax)
    }
    Ok(status) => {
      let _ = poke_bytes(c_pid, syscall_addr, &orig_gadget);
      Err(format!("run_syscall_x86_64 nr={} failed, unexpected: {:?}", nr, status).into())
    }
    Err(e) => {
      let _ = poke_bytes(c_pid, syscall_addr, &orig_gadget);
      Err(format!("run_syscall_x86_64 nr={} waitpid failed: {}", nr, e).into())
    }
  };

  ptrace::setregs(c_pid, orig_regs).ok();
  result
}

/// Run a single raw syscall in the target via a patched `int 0x80; int3`
/// gadget (i386 compat), restoring both register views afterwards.
fn run_syscall_i386(c_pid: nix::unistd::Pid, orig_regs: nix::libc::user_regs_struct, int80_addr: u64, nr: u32, ebx: u64, ecx: u64, edx: u64, esi: u64, edi: u64, ebp: u64) -> Result<u64, Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  use nix::sys::signal::Signal;
  use nix::sys::wait::{WaitStatus, waitpid};

  // Read the bytes we are about to overwrite, so they can all be put back --
  // `peek_bytes` covers the same range `poke_bytes` writes, which is more
  // than one word whenever the gadget sits at offset 6 or 7.
  let orig_gadget = peek_bytes(c_pid, int80_addr, 3)?;
  poke_bytes(c_pid, int80_addr, &[0xCD, 0x80, 0xCC])?;

  let mut new_regs = orig_regs;
  new_regs.rax = nr as u64;
  new_regs.rbx = ebx;
  new_regs.rcx = ecx;
  new_regs.rdx = edx;
  new_regs.rsi = esi;
  new_regs.rdi = edi;
  new_regs.rbp = ebp;
  new_regs.rip = int80_addr;
  new_regs.orig_rax = u64::MAX;

  ptrace::setregs(c_pid, new_regs)?;
  ptrace::cont(c_pid, None)?;

  let result: Result<u64, Box<dyn std::error::Error>> = match waitpid(c_pid, None) {
    Ok(WaitStatus::Stopped(_, Signal::SIGTRAP)) => {
      let result_regs = ptrace::getregs(c_pid)?;
      poke_bytes(c_pid, int80_addr, &orig_gadget)?;
      Ok(result_regs.rax)
    }
    Ok(status) => {
      let _ = poke_bytes(c_pid, int80_addr, &orig_gadget);
      Err(format!("run_syscall_i386 nr={} failed, unexpected: {:?}", nr, status).into())
    }
    Err(e) => {
      let _ = poke_bytes(c_pid, int80_addr, &orig_gadget);
      Err(format!("run_syscall_i386 nr={} waitpid failed: {}", nr, e).into())
    }
  };

  ptrace::setregs(c_pid, orig_regs).ok();
  let orig_r32 = regs64_to_32(&orig_regs);
  ptrace_setregs32(c_pid, &orig_r32).ok();
  result
}

/// Create the probe's SHM backing as a target-side memfd and map it.
///
/// Runs `memfd_create → ftruncate → mmap(MAP_SHARED)` in the target via the
/// syscall gadgets.  Returns `(mmap_base, fd)`.  The target keeps `fd` open so
/// a reconnecting host can `pidfd_getfd` a copy later.
///
/// The memfd (`/memfd:mm`, deleted) is fully anonymous — nothing on disk, and
/// the resulting mapping shows `rw-s` in the target's maps file, identical on
/// both bitnesses.
fn create_memfd_shm_in_target(pid: i32, c_pid: nix::unistd::Pid, orig_regs: &nix::libc::user_regs_struct, libc_base: u64, is_32: bool) -> Result<(u64, i32), Box<dyn std::error::Error>> {
  let size = ((shm_abi::SharedMem::SHM_SIZE + 0xFFF) & !0xFFF) + 8;

  // The memfd name must be a readable, NUL-terminated string in the target.
  // Write it just below the driven thread's stack pointer; it is only
  // needed for the (instantaneous) memfd_create call and no other thread
  // runs while we are stopped.
  let name_addr = orig_regs.rsp.wrapping_sub(0x80);
  write_to_process(pid, name_addr as usize, b"mb\0")?;

  if is_32 {
    let int80_addr = find_int80_instruction(pid, libc_base)?;
    let sc_memfd = run_syscall_i386(c_pid, *orig_regs, int80_addr, 356, name_addr, 0x1, 0, 0, 0, 0)?;
    let fd = validate_raw_fd("memfd_create", sc_memfd)?;
    let _sc_trunc = run_syscall_i386(c_pid, *orig_regs, int80_addr, 93, fd as u64, size as u64, 0, 0, 0, 0)?;
    let base = run_syscall_i386(c_pid, *orig_regs, int80_addr, 192, 0, size as u64, 3, 0x1, fd as u64, 0)?;
    if base == 0 || base as u32 == u32::MAX {
      return Err(format!("memfd mmap2 in target failed, rax={:#x}", base).into());
    }
    eprintln!("[inject] memfd_shm i386: fd={} size={} mmap={:#x}", fd, size, base);
    Ok((base, fd))
  } else {
    let sc_addr = find_syscall_instruction(pid, libc_base)?;
    let sc_memfd = run_syscall_x86_64(c_pid, *orig_regs, sc_addr, 319, name_addr, 0x1, 0, 0, 0, 0)?;
    let fd = validate_raw_fd("memfd_create", sc_memfd)?;
    let _sc_trunc = run_syscall_x86_64(c_pid, *orig_regs, sc_addr, 77, fd as u64, size as u64, 0, 0, 0, 0)?;
    let base = run_syscall_x86_64(c_pid, *orig_regs, sc_addr, 9, 0, size as u64, 3, 0x1, fd as u64, 0)?;
    if base == 0 || base == u64::MAX {
      return Err(format!("memfd mmap in target failed, rax={:#x}", base).into());
    }
    eprintln!("[inject] memfd_shm x86_64: fd={} size={} mmap={:#x}", fd, size, base);
    Ok((base, fd))
  }
}

/// Reject a syscall return that is an errno (negative, sign-extended) or clearly
/// invalid as an fd, printing the sign-extended errno for diagnosis.
fn validate_raw_fd(label: &str, rax: u64) -> Result<i32, Box<dyn std::error::Error>> {
  if rax >= i32::MAX as u64 - 0x1000 {
    let errno = (rax as i64).wrapping_neg();
    return Err(format!("{} in target failed, errno={}", label, errno).into());
  }
  let fd = rax as i32;
  if fd < 0 {
    return Err(format!("{} in target failed, fd={}", label, fd).into());
  }
  eprintln!("[inject] {}: fd={}", label, fd);
  Ok(fd)
}

/// Install signal handlers for the probe library on an i386 compat thread using
/// individual `int 0x80` syscalls via the libc gadget.
///
/// Uses `PTRACE_SETREGSET` / `PTRACE_GETREGSET` with `struct user_regs32`
/// (32-bit compat register view) instead of `PTRACE_SETREGS` (64-bit view).
/// On x86_64 Linux, `PTRACE_SETREGS` only updates the 64-bit `user_regs_struct`
/// but does NOT update the kernel's internal compat execution context — the
/// kernel's compat CS/EIP remain stale, causing SIGSEGV with garbage selectors.
/// `PTRACE_SETREGSET` directly writes the compat view, fixing this.
///
/// For each of 5 signals, builds a `struct compat_sigaction` (20 bytes) on the
/// target's stack via `process_vm_writev`, then executes `rt_sigaction` via
/// `int 0x80`.  After all signals, writes `process_id` and `heartbeat` to the
/// SHM via `process_vm_writev`.
fn init_signal_handlers_i386_via_int80(pid: i32, c_pid: nix::unistd::Pid, _orig_regs: nix::libc::user_regs_struct, libc_base: u64, signal_handler_addr: u64, shm_addr: u64, spawn_service: bool, io_thread_addr: u64, io_thread_stack_top: u64) -> Result<(), Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  use nix::sys::signal::Signal;
  use nix::sys::wait::{WaitStatus, waitpid};

  let int80_addr = find_int80_instruction(pid, libc_base)?;
  eprintln!("[inject] i386 int80 init: int 0x80 at {:#x}, handler at {:#x}", int80_addr, signal_handler_addr);

  // Read the thread's ACTUAL compat register view.
  let orig_r32 = ptrace_getregs32(c_pid)?;
  dump_regs_compat(c_pid.as_raw(), "i386 int80 init: pre-setregset32");

  // Patch: int 0x80 (CD 80) + int3 (CC) so we regain control after each syscall.
  // Read the bytes we are about to overwrite, so they can all be put back --
  // `peek_bytes` covers the same range `poke_bytes` writes, which is more
  // than one word whenever the gadget sits at offset 6 or 7.
  let orig_gadget = peek_bytes(c_pid, int80_addr, 3)?;
  poke_bytes(c_pid, int80_addr, &[0xCD, 0x80, 0xCC])?;

  // Signal numbers to install: SIGTRAP, SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGIO.
  // SIGUSR1 is deliberately excluded — Wine's ntdll owns it for thread
  // control, and pausing is done via SIGSTOP (no handler involved).
  let signals: [(u8, usize); 6] = [(5, 0), (11, 1), (7, 2), (4, 3), (8, 4), (29, 5)];

  // SA_SIGINFO | SA_RESTART
  let sa_flags: u32 = 0x0000_0004 | 0x1000_0000;

  // Build a template struct compat_sigaction (20 bytes):
  //   [0..4]   handler  (u32) — patched per-signal
  //   [4..8]   flags    (u32) — SA_SIGINFO | SA_RESTART
  //   [8..16]  sa_mask  (8 bytes, empty)
  //   [16..20] restorer (u32, NULL — kernel uses vDSO restorer)
  let mut sa_template = [0u8; 20];
  sa_template[0..4].copy_from_slice(&(signal_handler_addr as u32).to_le_bytes());
  sa_template[4..8].copy_from_slice(&sa_flags.to_le_bytes());
  // mask and restorer already zero

  // Stack address for the struct — safe region below current ESP
  let stack_base = (orig_r32.esp as u64).wrapping_sub(0x200);

  for (sig, idx) in signals {
    if std::env::var("INJECT_NO_SEGV").is_ok() && sig == 11 {
      continue;
    }
    // Write struct to target stack
    write_to_process(pid, stack_base as usize, &sa_template)?;

    let old_handler_addr = shm_addr + shm_offsets::OLD_HANDLERS as u64 + (idx * 128) as u64;

    // Build compat register state for rt_sigaction via int 0x80:
    //   eax = 174 (__NR_rt_sigaction on i386; 173 is __NR_rt_sigreturn, NOT rt_sigaction!)
    //   ebx = signum
    //   ecx = act (pointer to struct compat_sigaction)
    //   edx = oldact (pointer to old handler buffer in SHM)
    //   esi = sigsetsize (8 = sizeof(unsigned long) on i386)
    let mut r32 = orig_r32;
    r32.eax = 174;
    r32.ebx = sig as u32;
    r32.ecx = stack_base as u32;
    r32.edx = old_handler_addr as u32;
    r32.esi = 8;
    r32.eip = int80_addr as u32;
    r32.orig_eax = -1i32 as u32; // no syscall restart

    dump_regs_compat(c_pid.as_raw(), &format!("i386 int80 init: sig={} pre-setregs", sig));
    ptrace_setregs32(c_pid, &r32)?;
    ptrace::cont(c_pid, None)?;

    match waitpid(c_pid, None) {
      Ok(WaitStatus::Stopped(_, Signal::SIGTRAP)) => {
        eprintln!("[inject] i386 int80 init: sig={} rt_sigaction OK", sig);
      }
      Ok(status) => {
        dump_regs_compat(c_pid.as_raw(), &format!("i386 int80 init: sig={} FAILED {:?}", sig, status));
        let _ = poke_bytes(c_pid, int80_addr, &orig_gadget);
        // Restore both compat AND 64-bit views so detach leaves thread clean
        let _ = ptrace_setregs32(c_pid, &orig_r32);
        let _ = ptrace::setregs(c_pid, _orig_regs);
        return Err(format!("rt_sigaction for signal {} failed: {:?}", sig, status).into());
      }
      Err(e) => {
        let _ = poke_bytes(c_pid, int80_addr, &orig_gadget);
        let _ = ptrace_setregs32(c_pid, &orig_r32);
        let _ = ptrace::setregs(c_pid, _orig_regs);
        return Err(format!("rt_sigaction waitpid for signal {} failed: {}", sig, e).into());
      }
    }
  }

  // Unpatch the int80 gadget
  poke_bytes(c_pid, int80_addr, &orig_gadget)?;

  // Write process_id and heartbeat to SHM via process_vm_writev
  write_to_process(pid, shm_addr as usize + shm_offsets::PROCESS_ID, &(pid as u32).to_le_bytes())?;
  write_to_process(pid, shm_addr as usize + shm_offsets::HEARTBEAT, &1u32.to_le_bytes())?;
  eprintln!("[inject] i386 int80 init: all 5 signals installed, process_id={}, heartbeat=1", pid);

  // ── Spawn the persistent bulk-I/O service thread (mapped i386 shellcode) ──
  // Same rationale as x86_64: SIGIO delivery is unreliable on multithreaded/
  // Wine targets, so the service thread polls `io_pending` and services
  // requests directly.  Spawned only if the spawned guard is clear.
  //
  // The clone is executed from a dedicated mapped shellcode blob (mirroring
  // the x86_64 `service_child` mechanism), NOT by re-pointing eip at the
  // int80 gadget: the gadget is already unpatched here, and the int80 path
  // had no child handoff into `io_thread_i386` (the clone child would have
  // just int3'd and stopped).  The blob runs a raw `clone` on the compat
  // thread; the untraced child (rax == 0) jumps to `service_child` which
  // sets esp and calls `io_thread_i386` directly.
  eprintln!("[inject] i386 int80 init: spawn_service={}", spawn_service);
  if spawn_service {
    eprintln!(
      "[inject] i386 int80 init: spawning service thread (entry={:#x}, stack_top={:#x})",
      io_thread_addr, io_thread_stack_top
    );
    let blob = build_service_spawn_shellcode_i386(io_thread_addr, io_thread_stack_top);
    let sc_size = (blob.len() + 0xFFF) & !0xFFF;
    let _ = poke_bytes(c_pid, int80_addr, &orig_gadget);
    let sc_addr = mmap_in_target_i386(pid, sc_size, c_pid, _orig_regs, 7, 0x22, libc_base)?;
    write_to_process(pid, sc_addr as usize, &blob)?;
    eprintln!("[inject] i386 int80 init: service shellcode at {:#x} ({:#x} bytes)", sc_addr, blob.len());

    let mut r32 = orig_r32;
    r32.eip = sc_addr as u32;
    r32.esp = (orig_r32.esp as u32).wrapping_sub(0x400);
    r32.orig_eax = -1i32 as u32;
    ptrace_setregs32(c_pid, &r32)?;
    ptrace::cont(c_pid, None)?;
    match waitpid(c_pid, None) {
      Ok(WaitStatus::Stopped(_, Signal::SIGTRAP)) => {
        eprintln!("[inject] i386 int80 init: service thread spawned OK");
      }
      Ok(status) => {
        let _ = ptrace_setregs32(c_pid, &orig_r32);
        let _ = ptrace::setregs(c_pid, _orig_regs);
        return Err(format!("service thread shellcode failed: {:?}", status).into());
      }
      Err(e) => {
        let _ = ptrace_setregs32(c_pid, &orig_r32);
        let _ = ptrace::setregs(c_pid, _orig_regs);
        return Err(format!("service thread shellcode waitpid failed: {}", e).into());
      }
    }
  }

  // Restore both compat AND 64-bit views
  ptrace_setregs32(c_pid, &orig_r32)?;
  ptrace::setregs(c_pid, _orig_regs)?;

  Ok(())
}

/// Detect whether a target process is 32-bit (i386) by checking if libc's
/// base address falls below the 4 GiB boundary.  32-bit processes on x86_64
/// always map below 0x1_0000_0000.
fn is_32bit_process(libc_base: u64) -> bool { libc_base < 0x1_0000_0000 }

/// Search the target's libc for a `syscall` (0x0f 0x05) instruction (x86_64).
fn find_syscall_instruction(pid: i32, libc_base: u64) -> Result<u64, Box<dyn std::error::Error>> {
  let search_size = 0x100000;
  let mut buf = vec![0u8; search_size];
  read_from_process(pid, libc_base as usize, &mut buf)?;

  for i in 0..buf.len().saturating_sub(1) {
    if buf[i] == 0x0f && buf[i + 1] == 0x05 {
      return Ok(libc_base + i as u64);
    }
  }

  Err("Could not find syscall (0F 05) instruction in libc".into())
}

/// The reads and writes that patching `bytes` at `addr` comes to, as
/// `(word address, byte index, value)`.
///
/// PTRACE_POKETEXT reads and writes a machine word at a time, so a patch is a
/// series of read-modify-writes: each byte written is read first, because the
/// bytes either side of it are the target's own and are not ours to lose.
///
/// Returned as data rather than computed inline, so that "where do these three
/// bytes actually go" is one answer rather than five copies of it, and so it can
/// be tested without a process to poke.
fn poke_plan(addr: u64, bytes: &[u8]) -> Vec<(u64, usize, u8)> {
  bytes
    .iter()
    .enumerate()
    .map(|(i, b)| {
      let at = addr + i as u64;
      (at & !7, (at & 7) as usize, *b)
    })
    .collect()
}

/// Read `len` bytes out of the target at `addr`, for putting back afterwards.
///
/// The counterpart of [`poke_bytes`], and it has to cover the same range the
/// write did. A patch that crossed a word boundary touched two words, so
/// restoring only the word the gadget started in would leave the other half of
/// the patch sitting in the target -- and half a `syscall` instruction is worse
/// than either state it replaced.
fn peek_bytes(pid: nix::unistd::Pid, addr: u64, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  (0..len as u64)
    .map(|i| {
      let at = addr + i;
      let word = ptrace::read(pid, (at & !7) as *mut std::ffi::c_void)?.to_ne_bytes();
      Ok(word[(at & 7) as usize])
    })
    .collect()
}

/// Write `bytes` into the target at `addr`, one byte at a time.
///
/// The alternative -- read the word the instruction starts in, and index that
/// word's byte array by the instruction's offset within it -- quietly assumes
/// the instruction is short enough to fit, which is a property of where the
/// toolchain happened to put the gadget and not of anything we control. It holds
/// for the gadget in the libc build this was written against and stops holding
/// when libc is upgraded and the gadget moves: the offset becomes 6 or 7, the
/// index runs off the end of an eight-byte array, and the injector panics before
/// the target is ever poked. From the outside that reads as "attach crashes the
/// target", because attaching is what the user was doing at the time.
///
/// Byte at a time is correct for every offset, and costs one extra word write
/// when -- and only when -- the patch crosses a word boundary.
fn poke_bytes(pid: nix::unistd::Pid, addr: u64, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  for (word_addr, index, value) in poke_plan(addr, bytes) {
    let mut word = ptrace::read(pid, word_addr as *mut std::ffi::c_void)?.to_ne_bytes();
    word[index] = value;
    ptrace::write(pid, word_addr as *mut std::ffi::c_void, i64::from_ne_bytes(word) as nix::libc::c_long)?;
  }
  Ok(())
}

/// Search the target's libc for an `int 0x80` (0xCD 0x80) instruction (i386).
fn find_int80_instruction(pid: i32, libc_base: u64) -> Result<u64, Box<dyn std::error::Error>> {
  let search_size = 0x100000;
  let mut buf = vec![0u8; search_size];
  read_from_process(pid, libc_base as usize, &mut buf)?;

  for i in 0..buf.len().saturating_sub(1) {
    if buf[i] == 0xCD && buf[i + 1] == 0x80 {
      return Ok(libc_base + i as u64);
    }
  }

  Err("Could not find int 0x80 (CD 80) instruction in libc".into())
}

/// The value a `GLOB_DAT`/`JUMP_SLOT`/`64` slot should hold.
///
/// Resolved against the *target*, not the injector: a symbol the image defines is
/// `base + st_value`, and one it imports has to be looked up in the target's own
/// libraries, whose load addresses are not the injector's.
fn resolve_slot(pid: i32, elf: &goblin::elf::Elf, base_addr: u64, r_sym: usize) -> Result<u64, Box<dyn std::error::Error>> {
  let Some(sym) = elf.dynsyms.get(r_sym) else { return Ok(0) };
  if sym.st_shndx != goblin::elf::section_header::SHN_UNDEF as usize && sym.st_shndx != 0 {
    Ok(base_addr + sym.st_value)
  } else {
    resolve_dyn_symbol(pid, elf, &sym)
  }
}

/// Apply every dynamic relocation to a freshly mapped image.
///
/// The two ABIs are split on [`goblin::elf::Elf::is_64`] rather than by matching
/// relocation numbers in one table, because **the numbers collide**:
/// `R_X86_64_JUMP_SLOT`, `R_X86_64_GLOB_DAT` and `R_X86_64_RELATIVE` are 7, 6 and
/// 8 -- identical to `R_386_JMP_SLOT`, `R_386_GLOB_DAT` and `R_386_RELATIVE`.
/// Whichever arm is matched first wins, and picking the wrong one is silent and
/// late: a 32-bit arm writes a correct-looking address into a slot that is twice
/// as wide, so the target keeps running until it first calls through the PLT and
/// jumps to an address missing its high half.
fn process_relocations(pid: i32, elf: &goblin::elf::Elf, base_addr: u64) -> Result<(), Box<dyn std::error::Error>> {
  if elf.is_64 {
    process_relocations_x64(pid, elf, base_addr)
  } else {
    process_relocations_x86(pid, elf, base_addr)
  }
}

fn process_relocations_x64(pid: i32, elf: &goblin::elf::Elf, base_addr: u64) -> Result<(), Box<dyn std::error::Error>> {
  use goblin::elf::reloc::*;

  // `.rela.dyn` and `.rela.plt` hold the same kinds of entries with the same
  // explicit addends and the same 8-byte slots; where the linker files a given
  // one is its own business, so both tables are walked as one.  Skipping the PLT
  // table leaves every `call *foo@plt` in the image pointing at a PLT stub that
  // expects a dynamic linker to be there.
  for rel in elf.dynrelas.iter().chain(elf.pltrelocs.iter()) {
    let offset = base_addr + rel.r_offset;
    let addend = rel.r_addend.unwrap_or(0) as u64;

    match rel.r_type {
      R_X86_64_64 | R_X86_64_GLOB_DAT | R_X86_64_JUMP_SLOT => {
        let value = resolve_slot(pid, elf, base_addr, rel.r_sym)?.wrapping_add(addend);
        write_to_process(pid, offset as usize, &value.to_ne_bytes())?;
      }
      R_X86_64_RELATIVE => {
        let value = base_addr.wrapping_add(addend);
        write_to_process(pid, offset as usize, &value.to_ne_bytes())?;
      }

      // ── Thread-local storage ──
      //
      // These were silently skipped for as long as manual mapping worked at all,
      // which is the kind of bug that looks like a working feature: the
      // relocations land in the image, the image runs, and nothing reads the
      // thread-locals until a few frames later.
      //
      // The module id is *not* resolved, because there is nothing to resolve it
      // against.  A manually mapped image is not in `link_map`, so the loader
      // never assigned it an id and never allocated a DTV slot.  What is written
      // here is a sentinel -- a value no loader would produce -- and
      // `overlay::tls::muramasa_tls_get_addr`, installed over this image's
      // `__tls_get_addr` GOT slot below, recognises it and hands out a block it
      // allocated.  See that module for what the failure looks like if this is
      // skipped: modid 0 is glibc's DTV generation word, so every thread-local
      // resolves to a few bytes into address space zero.
      R_X86_64_DTPMOD64 => {
        write_to_process(pid, offset as usize, &overlay::tls::MODULE_ID.to_ne_bytes())?;
      }
      // The addend is already the offset inside the block, which is what the
      // replacement computes as `block + offset`.  Nothing to add.
      R_X86_64_DTPOFF64 => {
        write_to_process(pid, offset as usize, &addend.to_ne_bytes())?;
      }
      // Local-exec: the offset from the thread pointer, computed against a TCB
      // the image does not have.  A position-independent shared object is never
      // linked this way, so an image that needs it cannot be mapped this way
      // either -- and proceeding would hand out thread-locals silently anchored
      // to the main thread's block.
      R_X86_64_TPOFF64 => {
        return Err("image needs local-exec TLS, which a manually mapped library cannot have".into());
      }

      // Unknown — skip silently
      _ => {}
    }
  }

  Ok(())
}

fn process_relocations_x86(pid: i32, elf: &goblin::elf::Elf, base_addr: u64) -> Result<(), Box<dyn std::error::Error>> {
  use goblin::elf::reloc::*;

  for rel in elf.dynrelas.iter() {
    let offset = base_addr + rel.r_offset;
    match rel.r_type {
      t @ (R_386_32 | R_386_GLOB_DAT | R_386_JMP_SLOT | R_386_RELATIVE | R_386_PC32) => {
        apply_i386_reloc(pid, elf, base_addr, offset, rel.r_sym, t, rel.r_addend.unwrap_or(0) as u32)?;
      }
      // The i386 module-id word is four bytes, and the value is the sentinel the
      // image's own `muramasa_tls_get_addr` recognises -- same role as
      // `R_X86_64_DTPMOD64` above, different width and constant.
      R_386_TLS_DTPMOD32 => {
        write_to_process(pid, offset as usize, &overlay::tls::MODULE_ID32.to_ne_bytes())?;
      }
      _ => {}
    }
  }

  // i386 (and other ELF-32) shared libraries store their relocations in
  // DT_REL (".rel.dyn"), which goblin exposes separately from DT_RELA.
  // REL entries carry NO explicit addend — for RELATIVE/32/PC32 the addend
  // is stored in the target word at the relocation site (currently unrelocated);
  // for GLOB_DAT/JMP_SLOT the addend is implied to be 0.
  for rel in elf.dynrels.iter() {
    let offset = base_addr + rel.r_offset;
    match rel.r_type {
      t @ (R_386_32 | R_386_GLOB_DAT | R_386_JMP_SLOT | R_386_RELATIVE | R_386_PC32) => {
        // REL addend is the 4 bytes already resident at the relocation site
        // (for RELATIVE/PC32/32). For GLOB_DAT/JMP_SLOT this word is ignored.
        let addend = read_u32_from_process(pid, offset)?;
        apply_i386_reloc(pid, elf, base_addr, offset, rel.r_sym, t, addend)?;
      }
      // The i386 `.rel.dyn` module-id word: write the sentinel the image's own
      // `muramasa_tls_get_addr` recognises.  `R_386_TLS_DTPOFF32` needs no work:
      // it is REL, so the offset is already the word at the site.
      R_386_TLS_DTPMOD32 => {
        write_to_process(pid, offset as usize, &overlay::tls::MODULE_ID32.to_ne_bytes())?;
      }
      _ => {}
    }
  }

  // PLT relocations (DT_JMPREL, ".rel.plt") — goblin exposes these separately
  // as `pltrelocs`. They resolve GOT slots for calls through the PLT (memset,
  // memcpy, write, sigaction, ...) and MUST be applied or the injected library
  // faults when it jumps through an uninitialized GOT entry (SIGSEGV in-handler).
  // On ELF-32 these are REL (no explicit addend); the addend is unused for JMP_SLOT.
  for rel in elf.pltrelocs.iter() {
    let offset = base_addr + rel.r_offset;
    match rel.r_type {
      R_386_JMP_SLOT => {
        apply_i386_reloc(pid, elf, base_addr, offset, rel.r_sym, rel.r_type, 0)?;
      }
      _ => {}
    }
  }

  Ok(())
}

/// The image's own `__tls_get_addr`, exported so the injector can point the
/// image's `__tls_get_addr` import at it.
///
/// An image that does not export this has no thread-locals to keep working, and
/// interposition is skipped for it rather than erroring: `probe` is mapped the
/// same way and deliberately has none.
const OVERLAY_TLS_SYMBOL: &str = "muramasa_tls_get_addr";

/// The overlay's TLS setup entry, called before anything else in the image.
///
/// Separate from the stub because the block size comes from the ELF's
/// `PT_TLS`, which only the host can read, and because a value has to be in
/// place before the first thread-local is touched — which includes the
/// constructors and the entry point, not just the frames.
const OVERLAY_TLS_CONFIGURE_SYMBOL: &str = "muramasa_overlay_tls_configure";

/// The overlay's published TLS block size, written directly rather than by call.
///
/// This is a plain `AtomicUsize` in the image's data segment.  Writing it with
/// `process_vm_writev` avoids running any target-side code for the handshake, so
/// the size lands even on a Wine/Proton thread where a synthetic call can stop
/// somewhere other than the planted landing pad.
const OVERLAY_TLS_BYTES_SYMBOL: &str = "MURAMASA_OVERLAY_TLS_BYTES";

/// Point the image's `__tls_get_addr` calls at its own implementation.
///
/// Every call in the image goes through the PLT, so overwriting the one GOT slot
/// redirects all of them — which is the point: the callers are compiler-generated
/// TLS sequences in `std`, and there is no way to reach them individually.  They
/// do not need to be reached individually, because the sentinel module ids
/// written by [`process_relocations`] already say which lookups are ours.
///
/// Runs after relocation processing so that it overwrites a slot that was just
/// filled in with the real `__tls_get_addr`, rather than racing it.
///
/// Returns whether the image had anything to interpose.
fn interpose_tls_get_addr(pid: i32, elf: &goblin::elf::Elf, base_addr: u64) -> Result<bool, Box<dyn std::error::Error>> {
  let Some(offset) = find_symbol_offset(elf, OVERLAY_TLS_SYMBOL) else {
    return Ok(false);
  };
  let stub = base_addr + offset;

  // x86-64 imports the symbol as `__tls_get_addr`; the i386 ABI glibc actually
  // ships spells it with three underscores (`___tls_get_addr`), because the
  // leading one is the C-name marker and the name itself begins with two.  Both
  // spellings have to be caught, or an i386 image keeps resolving through the
  // target's loader -- which the mapped image is invisible to.
  let is_import = |r_sym: usize| -> bool {
    elf
      .dynsyms
      .get(r_sym)
      .and_then(|sym| elf.dynstrtab.get_at(sym.st_name))
      .is_some_and(|name| name == "__tls_get_addr" || name == "___tls_get_addr")
  };

  // `.rela.dyn`/`.rel.plt` and `.rela.plt` are separate sections holding
  // different entry types, so the loops cannot be one iterator -- but the test is
  // the same, and a PLT entry is where a `BIND_NOW` image keeps it.  ELF-32 keeps
  // its `.rel.dyn` GOT entries in `DT_REL`, which goblin exposes as `dynrels`.
  let mut slots: Vec<u64> = Vec::new();
  for rel in elf.dynrelas.iter().chain(elf.dynrels.iter()) {
    if is_import(rel.r_sym) {
      slots.push(rel.r_offset);
    }
  }
  for rel in elf.pltrelocs.iter() {
    if is_import(rel.r_sym) {
      slots.push(rel.r_offset);
    }
  }

  let patched = slots.len();
  // The GOT slot is four bytes on i386, not eight: writing the host width would
  // overwrite the slot after it.
  let stub_bytes = if elf.is_64 { stub.to_ne_bytes().to_vec() } else { (stub as u32).to_ne_bytes().to_vec() };
  for slot in slots {
    let address = base_addr + slot;
    write_to_process(pid, address as usize, &stub_bytes)?;
    eprintln!("[inject] __tls_get_addr slot at {address:#x} -> {stub:#x}");
  }
  Ok(patched != 0)
}

/// Publish the image's TLS block size to its stub.
///
/// The value is `PT_TLS.p_memsz`, straight out of the ELF: the image cannot read
/// its own program headers under manual mapping, because nothing told it where
/// it landed, and hard-coding the number would drift the moment a dependency
/// changed its thread-local count.
fn configure_tls(
  pid: i32,
  elf: &goblin::elf::Elf,
  base_addr: u64,
  site: &CallSite,
  c_pid: nix::unistd::Pid,
  orig_regs: nix::libc::user_regs_struct,
) -> Result<(), Box<dyn std::error::Error>> {
  let Some(segment) = elf
    .program_headers
    .iter()
    .find(|ph| ph.p_type == goblin::elf::program_header::PT_TLS)
  else {
    return Ok(());
  };
  eprintln!("[inject][debug] TLS segment p_memsz={} (0x{:x}) p_filesz={} p_align={}", segment.p_memsz, segment.p_memsz, segment.p_filesz, segment.p_align);
  if segment.p_memsz == 0 {
    return Ok(());
  }

  // Preferred path: publish the size into the image's exported data symbol with
  // a direct write, then read it back.  No target-side code runs, so there is no
  // call frame, return register, or landing pad to get wrong -- which is what
  // makes this work on a Wine thread where synthetic calls are unreliable.
  if let Some(offset) = find_symbol_offset(elf, OVERLAY_TLS_BYTES_SYMBOL) {
    let slot = base_addr + offset;
    // The slot is an `AtomicUsize` in the image, so it is four bytes on i386 and
    // eight on x86-64.  Writing the host's eight into the i386 slot spills into
    // the word that follows it, and reading eight back would compare against
    // whatever that word happened to hold.
    let word = if elf.is_64 { 8usize } else { 4 };
    let bytes = if elf.is_64 {
      (segment.p_memsz as u64).to_ne_bytes().to_vec()
    } else {
      (segment.p_memsz as u32).to_ne_bytes().to_vec()
    };
    write_to_process(pid, slot as usize, &bytes)?;
    let mut readback = [0u8; 8];
    read_from_process(pid, slot as usize, &mut readback[..word])?;
    let observed = if elf.is_64 { u64::from_ne_bytes(readback) } else { u32::from_ne_bytes(readback[..4].try_into().unwrap()) as u64 };
    if observed != segment.p_memsz {
      return Err(format!("{OVERLAY_TLS_BYTES_SYMBOL} reads {observed} after writing {}", segment.p_memsz).into());
    }
    eprintln!("[inject] TLS block is {} bytes (direct write)", segment.p_memsz);
    return Ok(());
  }

  // Fallback: call the configure function, for an image that predates the
  // exported data symbol.
  let Some(offset) = find_symbol_offset(elf, OVERLAY_TLS_CONFIGURE_SYMBOL) else {
    // A TLS segment with no way to size it: the stub falls back to one page and
    // says so on stderr, which beats refusing to map an otherwise fine image.
    eprintln!("[inject] image has a {} byte TLS segment but no {OVERLAY_TLS_CONFIGURE_SYMBOL}; the stub will guess", segment.p_memsz);
    return Ok(());
  };
  let rc = site.call(pid, c_pid, orig_regs, base_addr + offset, [segment.p_memsz, 0, 0, 0, 0, 0])? as i32;
  // The callee echoes the size back, so a mismatch here means the size never
  // landed -- which is worth saying out loud, because the symptom otherwise only
  // shows up as thread-locals that alias their neighbours.
  if rc != segment.p_memsz as i32 {
    return Err(format!("{OVERLAY_TLS_CONFIGURE_SYMBOL} accepted {rc} of {} bytes", segment.p_memsz).into());
  }
  eprintln!("[inject] TLS block is {} bytes", segment.p_memsz);
  Ok(())
}

/// Apply one i386 relocation.
///
/// `addend` differs between REL (DT_REL) and RELA (DT_RELA): for REL it is the
/// in-memory word at the site; for RELA the explicit addend. For GLOB_DAT/JMP_SLOT
/// the addend is always effectively 0.
#[allow(clippy::too_many_arguments)]
fn apply_i386_reloc(pid: i32, elf: &goblin::elf::Elf, base_addr: u64, offset: u64, r_sym: usize, r_type: u32, addend: u32) -> Result<(), Box<dyn std::error::Error>> {
  use goblin::elf::reloc::*;

  let sym_val = |sym: &goblin::elf::Sym| -> Result<u64, Box<dyn std::error::Error>> {
    if sym.st_shndx != goblin::elf::section_header::SHN_UNDEF as usize && sym.st_shndx != 0 {
      Ok(base_addr + sym.st_value)
    } else {
      let name = elf.dynstrtab.get_at(sym.st_name).unwrap_or("");
      if let Some(slot) = resolve_probe_tls_get_addr(elf, base_addr, name) { Ok(slot) } else { resolve_dyn_symbol(pid, elf, sym) }
    }
  };

  let sym_resolved = || -> Result<u64, Box<dyn std::error::Error>> {
    if r_sym < elf.dynsyms.len() {
      let sym = elf.dynsyms.get(r_sym).unwrap_or_default();
      sym_val(&sym)
    } else {
      Ok(0)
    }
  };

  let value: u32 = match r_type {
    R_386_GLOB_DAT | R_386_JMP_SLOT => sym_resolved()? as u32,
    R_386_32 => sym_resolved()?.wrapping_add(addend as u64) as u32,
    R_386_RELATIVE => base_addr.wrapping_add(addend as u64) as u32,
    R_386_PC32 => sym_resolved()?.wrapping_add(addend as u64).wrapping_sub(offset) as u32,
    _ => return Ok(()),
  };

  write_to_process(pid, offset as usize, &value.to_ne_bytes())?;
  Ok(())
}

/// Read a u32 little-endian word from the target process (REL addend source).
fn read_u32_from_process(pid: i32, addr: u64) -> Result<u32, Box<dyn std::error::Error>> {
  let mut buf = [0u8; 4];
  let n = unsafe {
    libc::process_vm_readv(
      pid,
      &mut libc::iovec { iov_base: buf.as_mut_ptr() as *mut libc::c_void, iov_len: 4 },
      1,
      &mut libc::iovec { iov_base: addr as usize as *mut libc::c_void, iov_len: 4 },
      1,
      0,
    )
  };
  if n == 4 { Ok(u32::from_ne_bytes(buf)) } else { Err(format!("failed to read u32 addend at {:#x} in pid {}", addr, pid).into()) }
}

/// Route the i386-only `___tls_get_addr` import to the probe's own deterministic
/// TLS-slot accessor (`probe_tls_get_addr`).  On an x86_64 host, dlsym cannot
/// resolve this name (the host only exports `__tls_get_addr`), and even a
/// resolvable copy would read a DTV the manually-mapped TLS-less service thread
/// never registered — so the probe ships a self-contained zeroed-slot stub.
fn resolve_probe_tls_get_addr(elf: &goblin::elf::Elf, base_addr: u64, name: &str) -> Option<u64> {
  if name != "___tls_get_addr" {
    return None;
  }
  let off = find_symbol_offset(elf, "probe_tls_get_addr")?;
  Some(base_addr + off)
}

/// Resolve a dynamic symbol in the target process.
///
/// Two sources, in this order, because neither covers everything:
///
/// 1. The injector's own loader.  `dlsym` runs each library's ifunc resolver, so
///    this is the only way to get `memcpy`/`strlen`/`strstr` right: their
///    `st_value` is a resolver, not the function.  It does depend on the
///    *injector* having the providing library loaded, and that is not the same
///    set of libraries the target maps — a Rust host links libc but not libm,
///    so `acosf`, which imgui's curve tessellation calls on its first frame, is
///    invisible here while the target has mapped libm all along.  A zero for
///    that symbol lands as a null PLT slot, and the target dies on its first
///    call through it with a `rip=0` nobody can attribute.
/// 2. The target's own mapped modules, by name.  A definition there is
///    `bias + st_value`, exact and independent of the host; an `STT_GNU_IFUNC`
///    is skipped because only source 1 can run its resolver.
fn resolve_dyn_symbol(pid: i32, elf: &goblin::elf::Elf, sym: &goblin::elf::Sym) -> Result<u64, Box<dyn std::error::Error>> {
  let name = elf.dynstrtab.get_at(sym.st_name).unwrap_or("");
  if name.is_empty() {
    return Ok(0);
  }

  if let Some(addr) = resolve_dyn_symbol_via_host(pid, name)? {
    return Ok(addr);
  }

  if let Some((path, addr)) = resolve_symbol_in_target(pid, name) {
    eprintln!("[inject] resolve_dyn_symbol: {name} is not visible to the injector; resolved against the target's {path} at {addr:#x}");
    return Ok(addr);
  }

  // The failure worth reporting.  A zero here becomes a relocated null, and the
  // symptom lands arbitrarily far from the cause.
  eprintln!("[inject] resolve_dyn_symbol: {name} NOT RESOLVED -- neither the injector nor the target defines it; the slot stays 0");

  Ok(0)
}

/// Resolve `name` through the injector's own loader and rebase it onto the
/// target's copy of the same library.
///
/// The rebasing is why source 1 exists: `dlsym` runs the resolver, so the answer
/// is already in hand as `sym_addr` and only has to move from the host's copy of
/// the library to the target's.
fn resolve_dyn_symbol_via_host(pid: i32, name: &str) -> Result<Option<u64>, Box<dyn std::error::Error>> {
  let c_name = CString::new(name).map_err(|e| format!("Failed to create CString for symbol '{}': {}", name, e))?;

  // Step 1: Find which library provides this symbol in the injector process
  unsafe {
    let sym_ptr = libc::dlsym(libc::RTLD_DEFAULT, c_name.as_ptr());
    if sym_ptr.is_null() {
      return Ok(None);
    }
    let sym_addr = sym_ptr as u64;

    // Get the library path from the injector's maps
    let our_path = find_mapping_path(std::process::id(), sym_addr)?;
    let basename = std::path::Path::new(&our_path).file_name().and_then(|n| n.to_str()).unwrap_or("");

    if basename.is_empty() {
      return Ok(None);
    }

    // Step 2: Find the target's library by basename.  The injector's own
    // provider is not necessarily one the target maps -- a Rust host links
    // libgcc_s, a live Wine target may never map it -- and that is not an
    // error: it only means this source has nothing to say, and the target's
    // own symbols get their turn below.
    let (target_lib_path, target_lib_base) = match find_lib_by_basename(pid as u32, basename) {
      Ok(found) => found,
      Err(e) => {
        eprintln!("[inject] resolve_dyn_symbol: {name} comes from {basename} on this host, but the target has no such library ({e}); using the target's own symbols");
        return Ok(None);
      }
    };

    // Step 3: Parse the TARGET's library ELF and find the same symbol
    let target_lib_bytes = read_elf_from_path(&target_lib_path)?;
    let target_elf = goblin::elf::Elf::parse(&target_lib_bytes).map_err(|e| format!("ELF parse error on {}: {}", target_lib_path, e))?;

    for target_sym in target_elf.dynsyms.iter() {
      let sym_name = target_elf.dynstrtab.get_at(target_sym.st_name).unwrap_or("");
      if sym_name != name || target_sym.st_shndx == goblin::elf::section_header::SHN_UNDEF as usize || target_sym.st_value == 0 {
        continue;
      }

      // An `STT_GNU_IFUNC` symbol's `st_value` is not the function -- it is the
      // *resolver* that picks one.  glibc hands the loader two ways to learn
      // the answer: an `IRELATIVE` relocation the loader applies, or calling the
      // resolver once and keeping the result.  A manual mapper has neither, so
      // `base + st_value` puts a function that *returns* an address where a
      // function is called, and the caller reads that address as a result.
      //
      // It is a clean, quiet failure, because the resolver is real code: it
      // runs, it picks a CPU-specific implementation, it returns it in `rax`.
      // Nothing traps.  `malloc` and `free` are not ifuncs, so the first few
      // thousand relocated calls behave; `memset`, `memcpy`, `strlen` and
      // `strcmp` then return an address in the middle of libc where their caller
      // expects a buffer and a length.
      //
      // The injector's own `dlsym` *did* run a resolver, so the answer is already
      // in hand as `sym_addr` -- it just has to be rebased onto the target's copy
      // of the same library rather than read out of the ELF a second time.
      let is_ifunc = target_sym.st_type() == goblin::elf::sym::STT_GNU_IFUNC;
      let resolved = if is_ifunc {
        let (our_path, our_base) = find_lib_by_basename(std::process::id(), basename)?;
        let rebased = target_lib_base.wrapping_add(sym_addr.wrapping_sub(our_base));

        // The resolver result `sym_addr` was produced by the *injector's* copy of
        // the library, so rebasing it onto the target is only valid when both
        // copies are the same build with the same layout.  Host and target
        // normally are -- a 64-bit injector resolving against a 64-bit target
        // libc, or the same glibc shared through a container bind.  Cross-
        // architecture injection (x86_64 host, i386 target) is the exception:
        // the i386 libc has an entirely different layout, so subtracting the
        // host base and adding the target base lands in unrelated code.  That is
        // exactly how `memset` once came out as `libc+0x1b2380`
        // (`__res_context_query+0x6a0`): the probe's first PLT call to it jumped
        // into glibc's DNS code and SEGV'd, on a thread and stack with no signal
        // record yet, which read as an unexplained kill.  There is no resolver
        // to run for the target's layout, and i386 glibc exports no generic
        // fallback for every function (`memmove`/`memcmp`/`memchr` have none),
        // so the robust remedy is for the injected image to define the primitive
        // itself -- then this symbol is defined in the image and `resolve_slot`
        // binds it to `base + st_value` before this function is ever reached.
        // Keep the rebase (a same-layout build still depends on it) but never
        // plant a cross-layout address quietly.
        if let (Some(target_machine), Some(host_machine)) = (elf_machine_of(&target_lib_path), elf_machine_of(&our_path)) {
          if target_machine != host_machine {
            eprintln!(
              "[inject] resolve_dyn_symbol: {name} is an ifunc and host/target libc layouts differ (host e_machine={host_machine:#x}, target e_machine={target_machine:#x}); rebased address {rebased:#x} is likely wrong -- define `{name}` in the injected image and it binds to base+st_value instead"
            );
          }
        }

        rebased
      } else {
        target_lib_base + target_sym.st_value
      };

      // Said only when the answer came from the resolver rather than from the
      // symbol table, because that is the one case a reader of the log has any
      // reason to care about -- and because there are hundreds of symbols per
      // mapping, so a line each would bury the handful that matter.
      if is_ifunc {
        eprintln!("[inject] resolve_dyn_symbol: {name} in {target_lib_path} is an ifunc; rebased through the resolver's own result {sym_addr:#x} -> {resolved:#x}");
      }
      return Ok(Some(resolved));
    }

    eprintln!("[inject] resolve_dyn_symbol: {name} not found in {target_lib_path}");
  }

  Ok(None)
}

/// The address of `name` as one of the *target's* modules defines it.
///
/// `STT_GNU_IFUNC` is skipped rather than resolved: `st_value` there is the
/// resolver, and binding a call to it is the quiet wrong-answer case that the
/// host path exists to get right.
fn resolve_symbol_in_target(pid: i32, name: &str) -> Option<(String, u64)> {
  for (path, map_start) in mapped_modules(pid as u32) {
    let Some(bytes) = read_module_bytes(pid, &path) else { continue };
    let Ok(elf) = goblin::elf::Elf::parse(&bytes) else { continue };
    let Some((value, st_type)) = find_dyn_symbol(&elf, name) else { continue };
    if st_type == goblin::elf::sym::STT_GNU_IFUNC {
      continue;
    }
    let Some(bias) = module_load_bias(&elf, map_start) else { continue };
    return Some((path, bias.wrapping_add(value)));
  }
  None
}

/// A definition of `name` in an ELF's dynamic symbol table: `(st_value, st_type)`.
///
/// An undefined import that happens to name a symbol is not a definition, so
/// `SHN_UNDEF` and a zero `st_value` are both rejected.
fn find_dyn_symbol(elf: &goblin::elf::Elf, name: &str) -> Option<(u64, u8)> {
  elf
    .dynsyms
    .iter()
    .find(|sym| {
      sym.st_shndx != goblin::elf::section_header::SHN_UNDEF as usize
        && sym.st_value != 0
        && elf.dynstrtab.get_at(sym.st_name).unwrap_or("") == name
    })
    .map(|sym| (sym.st_value, sym.st_type()))
}

/// ELF `e_machine` (offset 18, little-endian) of a file, or `None` when it
/// cannot be read.  Offset 18 holds the machine type in both ELF32 and ELF64,
/// so this needs only the first 20 header bytes and no full parse.
fn elf_machine_of(path: &str) -> Option<u16> {
  fn read_machine(mut f: std::fs::File) -> Option<u16> {
    use std::io::Read as _;
    let mut hdr = [0u8; 20];
    f.read_exact(&mut hdr).ok()?;
    Some(u16::from_le_bytes([hdr[18], hdr[19]]))
  }
  if let Ok(f) = std::fs::File::open(path) {
    return read_machine(f);
  }
  // A Proton/Wine target names its modules under `/run/host/...`, which this
  // process cannot open; the same file exists with that prefix removed.
  // `read_elf_from_path` already falls back this way, and without matching it
  // here the cross-architecture ifunc check silently sees `None` and never
  // reports the mismatch it exists to report.
  path
    .strip_prefix("/run/host")
    .and_then(|stripped| std::fs::File::open(stripped).ok())
    .and_then(read_machine)
}

/// Find a library in the target process's maps by basename.
/// Returns (full_path, base_address).
fn find_lib_by_basename(pid: u32, basename: &str) -> Result<(String, u64), Box<dyn std::error::Error>> {
  let maps_path = format!("/proc/{}/maps", pid);
  let file = fs::File::open(&maps_path).map_err(|e| format!("Failed to open maps: {}", e))?;
  let reader = BufReader::new(file);

  for line in reader.lines() {
    let line = line.map_err(|e| format!("Failed to read maps: {}", e))?;
    // Check if any path component matches the basename
    let matches = line.split_whitespace().nth(5).map(|path| std::path::Path::new(path).file_name().and_then(|n| n.to_str()).map(|n| n == basename).unwrap_or(false)).unwrap_or(false);

    if matches {
      if let Some(addr_range) = line.split_whitespace().next() {
        if let Some(start_str) = addr_range.split('-').next() {
          let base = u64::from_str_radix(start_str, 16).map_err(|e| format!("Failed to parse address: {}", e))?;
          let path = line.split_whitespace().nth(5).unwrap_or("").to_string();
          if !path.is_empty() && path.starts_with('/') {
            return Ok((path, base));
          }
        }
      }
    }
  }

  Err(format!("Could not find library '{}' in /proc/{}/maps", basename, pid).into())
}

/// Find the base address of the memory mapping that contains `addr` in `pid`.
fn find_mapping_base(pid: u32, addr: u64) -> Result<u64, Box<dyn std::error::Error>> {
  let maps_path = format!("/proc/{}/maps", pid);
  let file = fs::File::open(&maps_path).map_err(|e| format!("Failed to open maps: {}", e))?;
  let reader = BufReader::new(file);

  for line in reader.lines() {
    let line = line.map_err(|e| format!("Failed to read maps: {}", e))?;
    if let Some(addr_range) = line.split_whitespace().next() {
      if let Some((start_str, end_str)) = addr_range.split_once('-') {
        if let (Some(start), Some(end)) = (u64::from_str_radix(start_str, 16).ok(), u64::from_str_radix(end_str, 16).ok()) {
          if addr >= start && addr < end {
            return Ok(start);
          }
        }
      }
    }
  }

  Err(format!("Could not find mapping for address 0x{:x}", addr).into())
}

/// Find the file path backing the memory mapping that contains `addr`.
fn find_mapping_path(pid: u32, addr: u64) -> Result<String, Box<dyn std::error::Error>> {
  let maps_path = format!("/proc/{}/maps", pid);
  let file = fs::File::open(&maps_path).map_err(|e| format!("Failed to open maps: {}", e))?;
  let reader = BufReader::new(file);

  for line in reader.lines() {
    let line = line.map_err(|e| format!("Failed to read maps: {}", e))?;
    if let Some(addr_range) = line.split_whitespace().next() {
      if let Some((start_str, end_str)) = addr_range.split_once('-') {
        if let (Some(start), Some(end)) = (u64::from_str_radix(start_str, 16).ok(), u64::from_str_radix(end_str, 16).ok()) {
          if addr >= start && addr < end {
            let path = line.split_whitespace().nth(5).unwrap_or("").to_string();
            return Ok(path);
          }
        }
      }
    }
  }

  Err(format!("Could not find mapping path for address 0x{:x}", addr).into())
}

/// Find the base address of a specific file mapping in the target process.
fn find_mapping_base_for_path(pid: u32, target_path: &str) -> Result<u64, Box<dyn std::error::Error>> {
  let maps_path = format!("/proc/{}/maps", pid);
  let file = fs::File::open(&maps_path).map_err(|e| format!("Failed to open maps: {}", e))?;
  let reader = BufReader::new(file);

  for line in reader.lines() {
    let line = line.map_err(|e| format!("Failed to read maps: {}", e))?;
    if line.contains(target_path) {
      if let Some(addr_range) = line.split_whitespace().next() {
        if let Some(start_str) = addr_range.split('-').next() {
          if let Some(start) = u64::from_str_radix(start_str, 16).ok() {
            return Ok(start);
          }
        }
      }
    }
  }

  Err(format!("Could not find '{}' in /proc/{}/maps", target_path, pid).into())
}

/// Call .init_array functions in the mapped library.
///
/// A constructor that does not come back cleanly is not fatal: the image is
/// mapped either way, and a library whose own init misbehaved is exactly the
/// case where the host most needs to keep going and report something useful.
fn call_init_functions(pid: i32, elf: &goblin::elf::Elf, base_addr: u64, site: &CallSite, c_pid: nix::unistd::Pid, orig_regs: nix::libc::user_regs_struct) -> Result<(), Box<dyn std::error::Error>> {
  let init_array = elf.dynamic.as_ref().and_then(|dyn_section| dyn_section.dyns.iter().find_map(|d| if d.d_tag == goblin::elf::dynamic::DT_INIT_ARRAY { Some(d.d_val) } else { None }));

  let init_array_size = elf.dynamic.as_ref().and_then(|dyn_section| dyn_section.dyns.iter().find_map(|d| if d.d_tag == goblin::elf::dynamic::DT_INIT_ARRAYSZ { Some(d.d_val) } else { None }));

  if let (Some(init_offset), Some(count)) = (init_array, init_array_size) {
    let init_addr = base_addr + init_offset;
    // An `.init_array` element is a pointer, so it is four bytes on i386 and
    // eight on x86-64; reading eight apiece on a 32-bit target runs the array
    // past its end and calls whatever follows it.
    let word = if elf.is_64 { 8usize } else { 4 };
    let num_funcs = count as usize / word;

    let mut raw_bytes = vec![0u8; num_funcs * word];
    read_from_process(pid, init_addr as usize, &mut raw_bytes)?;

    for chunk in raw_bytes.chunks_exact(word) {
      let func_ptr = if elf.is_64 {
        u64::from_ne_bytes(chunk.try_into().unwrap())
      } else {
        u32::from_ne_bytes(chunk.try_into().unwrap()) as u64
      };
      if func_ptr == 0 || func_ptr == u64::MAX {
        continue;
      }
      // Tolerant on purpose, and now for a reason worth writing down: these
      // constructors come from a library the target never loaded, so anything
      // that assumes a loader-established environment (TLS, a registered
      // destructor list) may fault.  A constructor that dies must not abort the
      // injection -- for the overlay specifically its constructor is a no-op
      // anyway, because the region is handed over by the injector instead.
      //
      // What it must not do is fail *silently*, which is what swallowing this
      // used to mean: a fault here looked identical to a constructor that ran
      // fine.
      if let Err(e) = site.call(pid, c_pid, orig_regs, func_ptr, [base_addr, 0, 0, 0, 0, 0]) {
        eprintln!("[inject] init_array entry {func_ptr:#x} failed: {e}");
      }
    }
  }

  Ok(())
}

/// Find the R_X86_64_GLOB_DAT relocation slot for the exported `SHM_PTR`
/// global and overwrite it with the final SHM base address.
///
/// rustc reaches preemptible statics through a GOT slot and the generated
/// code dereferences it ONCE, expecting the symbol's *value*.  Under a real
/// loader the GLOB_DAT fixup stores `&SHM_PTR` (the cell address), which is
/// the wrong level of indirection for this codegen; the injector therefore
/// writes the actual SHM pointer value into the slot so the handler (and the
/// entry helper) read the correct base.
fn write_shm_ptr_got_slot(pid: i32, elf: &goblin::elf::Elf, base_addr: u64, shm_addr: u64) -> Result<(), Box<dyn std::error::Error>> {
  use goblin::elf::reloc::*;
  for rel in elf.dynrelas.iter() {
    if rel.r_type == R_X86_64_GLOB_DAT {
      if let Some(sym) = elf.dynsyms.get(rel.r_sym) {
        if let Some(name) = elf.dynstrtab.get_at(sym.st_name) {
          if name == "SHM_PTR" {
            let slot = base_addr + rel.r_offset;
            write_to_process(pid, slot as usize, &shm_addr.to_ne_bytes())?;
            eprintln!("[inject] manual_map_and_init: GLOB_DAT slot for SHM_PTR at {:#x} = {:#x}", slot, shm_addr);
            return Ok(());
          }
        }
      }
    }
  }
  eprintln!("[inject] WARNING: no R_X86_64_GLOB_DAT slot found for SHM_PTR symbol");
  Ok(())
}

// ── Shellcode-based manual map + init ──────────────────────────────────────
//
// Instead of calling C functions (which need glibc TLS, absent in Wine/Proton
// processes), we inject a self-contained shellcode that uses only raw Linux
// syscalls to initialize the exception handler library.

/// SharedMem field offsets derived from the single `shm_abi` ABI crate.
/// `#[repr(C)]` layout is pinned by `shm_abi`'s own const-asserts (compiled for
/// both x86_64 and i686), so `offset_of!` can never drift from the probe/dbg.
mod shm_offsets {
  pub const MAGIC: usize = std::mem::offset_of!(shm_abi::SharedMem, magic);
  pub const VERSION: usize = std::mem::offset_of!(shm_abi::SharedMem, version);
  pub const INTERNAL_VERSION: u32 = shm_abi::INTERNAL_VERSION;
  pub const EVENT_READY: usize = std::mem::offset_of!(shm_abi::SharedMem, event_ready);
  pub const ACK: usize = std::mem::offset_of!(shm_abi::SharedMem, ack);
  pub const HEARTBEAT: usize = std::mem::offset_of!(shm_abi::SharedMem, heartbeat);
  pub const ALIVE: usize = std::mem::offset_of!(shm_abi::SharedMem, alive);
  pub const PROCESS_ID: usize = std::mem::offset_of!(shm_abi::SharedMem, process_id);
  pub const DEBUGGER_READY: usize = std::mem::offset_of!(shm_abi::SharedMem, debugger_ready);
  pub const OLD_HANDLERS: usize = std::mem::offset_of!(shm_abi::SharedMem, old_handlers);
  pub const SHM_FD: usize = std::mem::offset_of!(shm_abi::SharedMem, shm_fd);
  // NOTE: no SHM_SIZE constant here — the allocation size is threaded in from
  // the host's `dbg::internal::SharedMem::SHM_SIZE` (single source of truth).
}

/// Find a symbol's st_value (offset from base) in an ELF's dynamic symbol table.
fn find_symbol_info(elf: &goblin::elf::Elf, name: &str) -> Option<(u64, u64)> {
  for sym in elf.dynsyms.iter() {
    if elf.dynstrtab.get_at(sym.st_name).unwrap_or("") == name {
      if sym.st_shndx != goblin::elf::section_header::SHN_UNDEF as usize && sym.st_value != 0 {
        return Some((sym.st_value, sym.st_size));
      }
    }
  }
  for sym in elf.syms.iter() {
    if elf.strtab.get_at(sym.st_name).unwrap_or("") == name {
      if sym.st_shndx != goblin::elf::section_header::SHN_UNDEF as usize && sym.st_value != 0 {
        return Some((sym.st_value, sym.st_size));
      }
    }
  }
  None
}

fn find_symbol_offset(elf: &goblin::elf::Elf, name: &str) -> Option<u64> { find_symbol_info(elf, name).map(|(value, _)| value) }

/// Build a self-contained x86-64 shellcode that initializes the exception
/// handler library using only raw Linux syscalls (no C library calls, no TLS).
///
/// The shellcode uses a pre-allocated anonymous SHM region whose address is
/// passed via the data section.  No file I/O is performed — this avoids all
/// container path issues (bwrap).
///
/// The shellcode:
/// 1. Validates magic/version at the SHM address
/// 2. Sets process_id
/// 3. Saves old signal handlers via rt_sigaction (oact → SHM old_handlers)
/// 4. Installs signal handlers via rt_sigaction for 5 signals (SIGUSR1 excluded —
///    Wine owns it for thread control; pausing uses SIGSTOP instead)
/// 5. Sets heartbeat = 1
/// 6. INT3
///
/// Build a small i386 shellcode blob that spawns the persistent bulk-I/O
/// service thread, mirroring the x86_64 `service_child` mechanism.
///
/// Unlike the x86_64 init shellcode (which spawns an untraced installer thread
/// for signal-handler install), the i386 signal install stays on the int80
/// gadget (the compat-register CS-selector bug makes `PTRACE_SETREGS`-
/// executed user code unreliable; `PTRACE_SETREGSET32` + the int 0x80 gadget
/// is the proven path).  Only the service spawn uses this dedicated mapped
/// shellcode: the traced `c_pid` runs a raw `clone`, and the untraced child
/// (rax == 0) jumps to `service_child`, which mirrors the x86_64 block
/// (`mov esp,STACK_TOP ; mov eax,ENTRY ; call eax` + an exit-thread fallback).
///
/// Clone flags match the x86_64 `CLONE_FLAGS` (0x50F00 =
/// CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|CLONE_SYSVSEM).
/// No SETTID flags are set, so no tid/tls pointers are written — avoiding the
/// NULL-deref SIGSEGV a bogus flag set (e.g. CLONE_PARENT_SETTID with a NULL
/// parent_tid) causes.
///
/// STACK_TOP and IO_THREAD_ENTRY are known before the blob is built, so they
/// are embedded as imm32 operands (no data-section/patch indirection needed).
fn build_service_spawn_shellcode_i386(io_thread_addr: u64, stack_top: u64) -> Vec<u8> {
  let emit = |code: &mut Vec<u8>, bytes: &[u8]| code.extend_from_slice(bytes);
  let mut code = Vec::with_capacity(64);

  // ── clone(CLONE_FLAGS, stack_top, 0, 0, 0) ──
  // mov eax, 120 (SYS_clone) → B8 78 00 00 00
  emit(&mut code, &[0xB8, 120, 0, 0, 0]);
  // mov ebx, 0x50F00 (CLONE_FLAGS) → BB 00 0F 05 00
  emit(&mut code, &[0xBB, 0x00, 0x0F, 0x05, 0x00]);
  // mov ecx, stack_top (imm32) → B9 <imm32>
  emit(&mut code, &[0xB9]);
  emit(&mut code, &(stack_top as u32).to_le_bytes());
  // xor edx, edx (parent_tid) → 31 D2
  emit(&mut code, &[0x31, 0xD2]);
  // xor esi, esi (child_tid) → 31 F6
  emit(&mut code, &[0x31, 0xF6]);
  // xor edi, edi (tls) → 31 FF
  emit(&mut code, &[0x31, 0xFF]);
  // int 0x80 → CD 80
  emit(&mut code, &[0xCD, 0x80]);

  // test eax, eax → 85 C0
  emit(&mut code, &[0x85, 0xC0]);
  // jz service_child → 0F 84 rel32 (patched below)
  let jz_off = code.len();
  emit(&mut code, &[0x0F, 0x84, 0, 0, 0, 0]);

  // ── parent continues here: stop (int3) to confirm spawn to the injector ──
  // int3 → CC
  emit(&mut code, &[0xCC]);

  // ── service_child: untraced bulk-I/O service thread ──
  let service_child_off = code.len();
  // mov esp, stack_top (imm32) → BC <imm32>
  emit(&mut code, &[0xBC]);
  emit(&mut code, &(stack_top as u32).to_le_bytes());
  // and esp, ~0xF (align) → 83 E4 F0
  emit(&mut code, &[0x83, 0xE4, 0xF0]);
  // mov eax, io_thread_addr (imm32) → B8 <imm32>
  emit(&mut code, &[0xB8]);
  emit(&mut code, &(io_thread_addr as u32).to_le_bytes());
  // call eax → FF D0  (never returns)
  emit(&mut code, &[0xFF, 0xD0]);
  // If it ever returns: exit only this thread → mov eax, 1 ; int 0x80
  emit(&mut code, &[0xB8, 1, 0, 0, 0]);
  emit(&mut code, &[0xCD, 0x80]);

  // Patch the jz displacement
  let instr_end = jz_off + 6;
  let disp = service_child_off as i64 - instr_end as i64;
  code[jz_off + 2..jz_off + 6].copy_from_slice(&(disp as i32).to_le_bytes());

  code
}

/// Build the x86_64 init shellcode blobs.
///
/// Deferred signal-handler install: never install signal handlers on a
/// thread that is ptrace-traced.  See `build_init_shellcode` for details.
///
/// Data section layout (appended after code):
///   [+0] signal_handler_addr (u64)
///   [+8] pid (u64, lower 32 bits used)
///   [+16] shm_addr (u64)
///   [+24] io_thread_addr (u64) — service-thread entry (only if spawn_service)
///   [+32] io_thread_stack_top (u64) — service-thread stack top
///   [+40] overlay_entry_addr (u64) — muramasa_overlay_entry, if found
///
/// The first 10 bytes are a `mov r13, imm64` whose immediate is a placeholder
/// that must be patched with the absolute address of the data section after
/// the shellcode is loaded into the target.
fn build_init_shellcode(signal_handler_addr: u64, restorer_addr: u64, pid: u32, shm_addr: u64, spawn_service: bool, io_thread_addr: u64, io_thread_stack_top: u64, overlay_entry_addr: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let mut code = Vec::with_capacity(256);

  // Helper: append raw bytes
  let emit = |code: &mut Vec<u8>, bytes: &[u8]| code.extend_from_slice(bytes);

  // ── mov r13, imm64 (DATA_ADDR placeholder — patched later) ──
  // REX.W + REX.B + B8+rd + imm64 = 49 BD <8 bytes>
  emit(&mut code, &[0x49, 0xBD, 0, 0, 0, 0, 0, 0, 0, 0]);
  let patch_offset = code.len() - 8; // where the imm64 starts

  // ── push r12; push rbx ──
  emit(&mut code, &[0x41, 0x54]); // push r12
  emit(&mut code, &[0x53]); // push rbx

  // ── Load SHM address from data section ──
  // mov r12, [r13 + 16]  →  4D 8B 65 10  (REX.W=1 REX.R=1 REX.B=1)
  emit(&mut code, &[0x4D, 0x8B, 0x65, 0x10]);

  // ── Validate magic (0xB7AC4B08) at [r12+0] ──
  // cmp dword [r12], 0xB7AC4B08
  // 41 81 3C 24 08 4B AC B7
  emit(&mut code, &[0x41, 0x81, 0x3C, 0x24, 0x08, 0x4B, 0xAC, 0xB7]);
  // jne done
  let jne_magic = code.len();
  emit(&mut code, &[0x0F, 0x85, 0, 0, 0, 0]);

  // ── Validate version (>= 0x00010001) at [r12+4] ──
  // cmp dword [r12+4], 0x00010001
  // 41 81 7C 24 04 01 00 01 00
  emit(&mut code, &[0x41, 0x81, 0x7C, 0x24, 0x04, 0x01, 0x00, 0x01, 0x00]);
  // jb done
  let jb_ver = code.len();
  emit(&mut code, &[0x0F, 0x82, 0, 0, 0, 0]);

  // ── Set process_id at [r12+48] from data+8 ──
  // mov eax, [r13+8] (pid) → 41 8B 45 08
  emit(&mut code, &[0x41, 0x8B, 0x45, 0x08]);
  // mov [r12+48], eax → 41 89 84 24 30 00 00 00
  emit(&mut code, &[0x41, 0x89, 0x84, 0x24, 0x30, 0x00, 0x00, 0x00]);

  // ── Deferred signal-handler install ────────────────────────────────
  //
  // Install from an UNTRACED raw-clone installer thread rather than the
  // traced main thread: the kernel refuses to build the delivery frame to a
  // ptrace-traced thread's handler (x64_setup_rt_frame EFAULT → forced
  // SIGSEGV).  Spawning via raw `clone` (no PTRACE_O_TRACECLONE) keeps the
  // new thread untraced, and it performs all rt_sigaction installs from
  // free-running code.  The traced main thread only validates the SHM,
  // sets process_id and heartbeat, and stops (int3).
  //
  // The sigaction must also carry SA_RESTORER with a real `sa_restorer`
  // trampoline: without it x64_setup_rt_frame returns EFAULT and every
  // handled-signal delivery force-sigsegs the whole process (SI_KERNEL,
  // si_addr=0) before the handler ever runs.  glibc points sa_restorer at
  // the vDSO __kernel_rt_sigreturn; we point it at the probe's own
  // `rt_sigreturn_trampoline` (mov eax,15; syscall), which lives in the
  // injected RWX mapping and needs no vDSO offsets.
  //
  // Clone flags: CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|
  // CLONE_SYSVSEM = 0x100|0x200|0x400|0x800|0x10000|0x40000 = 0x50F00.
  // The installer is raw-syscall-only (no glibc), so it needs no TLS.
  const CLONE_FLAGS: u32 = 0x50F00;
  const CHILD_STACK_SIZE: u32 = 0x4000;
  let signals: [(u8, usize); 6] = [(5, 0), (11, 1), (7, 2), (4, 3), (8, 4), (29, 5)];
  let skip_segv = std::env::var("INJECT_NO_SEGV").is_ok() && size_of::<usize>() == 8;

  // ── mmap RW anonymous stack for the installer thread ──
  // mov rax, 9 (SYS_mmap) → 48 C7 C0 09 00 00 00
  emit(&mut code, &[0x48, 0xC7, 0xC0, 9, 0, 0, 0]);
  // xor edi, edi (addr = NULL) → 31 FF
  emit(&mut code, &[0x31, 0xFF]);
  // mov esi, CHILD_STACK_SIZE → BE ?? ?? ?? ??
  emit(&mut code, &[0xBE]);
  emit(&mut code, &CHILD_STACK_SIZE.to_le_bytes());
  // mov edx, 3 (PROT_READ|PROT_WRITE) → BA 03 00 00 00
  emit(&mut code, &[0xBA, 0x03, 0x00, 0x00, 0x00]);
  // mov r10d, 0x20022 (MAP_PRIVATE|MAP_ANON|MAP_STACK) → 41 BA 22 00 02 00
  emit(&mut code, &[0x41, 0xBA, 0x22, 0x00, 0x02, 0x00]);
  // mov r8d, -1 (fd) → 41 B8 FF FF FF FF
  emit(&mut code, &[0x41, 0xB8, 0xFF, 0xFF, 0xFF, 0xFF]);
  // xor r9d, r9d (offset 0) → 45 31 C9
  emit(&mut code, &[0x45, 0x31, 0xC9]);
  // syscall
  emit(&mut code, &[0x0F, 0x05]);
  // test rax, rax → 48 85 C0 ; js <main_tail> (mmap failed — no thread)
  emit(&mut code, &[0x48, 0x85, 0xC0]);
  let js_mmap_fail = code.len();
  emit(&mut code, &[0x0F, 0x88, 0, 0, 0, 0]);
  // mov rbx, rax (child stack base) → 48 89 C3
  emit(&mut code, &[0x48, 0x89, 0xC3]);
  // add rbx, CHILD_STACK_SIZE (stack TOP — grows down) → 48 81 C3 ?? ?? ?? ??
  emit(&mut code, &[0x48, 0x81, 0xC3]);
  emit(&mut code, &CHILD_STACK_SIZE.to_le_bytes());

  // ── clone(CLONE_FLAGS, child_stack_top, 0, 0, 0) ──
  // mov rax, 56 (SYS_clone) → 48 C7 C0 38 00 00 00
  emit(&mut code, &[0x48, 0xC7, 0xC0, 0x38, 0, 0, 0]);
  // mov rdi, CLONE_FLAGS + (1<<22) continuations? raw clone w/o CLONE_PARENT_SETTID
  emit(&mut code, &[0x48, 0xC7, 0xC7]);
  emit(&mut code, &CLONE_FLAGS.to_le_bytes());
  // mov rsi, rbx (child stack top) → 48 89 DE
  emit(&mut code, &[0x48, 0x89, 0xDE]);
  // xor edx, edx (parent_tid) → 31 D2
  emit(&mut code, &[0x31, 0xD2]);
  // xor r10d, r10d (child_tid) → 45 31 D2
  emit(&mut code, &[0x45, 0x31, 0xD2]);
  // xor r8d, r8d (tls) → 45 31 C0
  emit(&mut code, &[0x45, 0x31, 0xC0]);
  // syscall
  emit(&mut code, &[0x0F, 0x05]);
  // test rax, rax → 48 85 C0
  emit(&mut code, &[0x48, 0x85, 0xC0]);
  // jz child_start (child path; rax == 0) → 0F 84 rel32
  let jz_child = code.len();
  emit(&mut code, &[0x0F, 0x84, 0, 0, 0, 0]);

  // ── main continues here (heartbeat + service spawn + done) ──

  // ── Set heartbeat = 1 at [r12+12] ──
  // mov dword [r12+12], 1
  // 41 C7 44 24 0C 01 00 00 00
  emit(&mut code, &[0x41, 0xC7, 0x44, 0x24, 0x0C, 0x01, 0x00, 0x00, 0x00]);

  // ── Spawn the persistent bulk-I/O service thread (raw clone) ──
  // The service thread polls `io_pending` and services requests directly,
  // so reads/writes no longer depend on SIGIO delivery (unreliable on
  // multithreaded/Wine targets — the kernel parks the signal on whatever
  // thread it picks, and a futex/ntsync-parked thread never runs it).
  // Done on the traced MAIN path so the clone'd child is untraced (same
  // trick as the installer thread above: no PTRACE_O_TRACECLONE).
  let mut service_jz: Option<usize> = None;
  if spawn_service {
    // SIGIO is left unblocked process-wide: cooperative pause pokes are
    // tid-directed in-target (see service_park_pokes), and every target
    // thread — app threads included — must be able to receive SIGIO to
    // park.  No signal-mask surgery happens here.
    // mov rax, 56 (SYS_clone) → 48 C7 C0 38 00 00 00
    emit(&mut code, &[0x48, 0xC7, 0xC0, 0x38, 0, 0, 0]);
    // mov rdi, CLONE_FLAGS (0x50F00) → 48 C7 C7 00 0F 05 00
    emit(&mut code, &[0x48, 0xC7, 0xC7, 0x00, 0x0F, 0x05, 0x00]);
    // mov rsi, [r13+32] (service stack top) → 49 8B 75 20
    emit(&mut code, &[0x49, 0x8B, 0x75, 0x20]);
    // xor edx, edx (parent_tid) → 31 D2
    emit(&mut code, &[0x31, 0xD2]);
    // xor r10d, r10d (child_tid) → 45 31 D2
    emit(&mut code, &[0x45, 0x31, 0xD2]);
    // xor r8d, r8d (tls) → 45 31 C0
    emit(&mut code, &[0x45, 0x31, 0xC0]);
    // syscall → 0F 05
    emit(&mut code, &[0x0F, 0x05]);
    // test rax, rax → 48 85 C0
    emit(&mut code, &[0x48, 0x85, 0xC0]);
    // jz service_child → 0F 84 rel32 (patched below)
    service_jz = Some(code.len());
    emit(&mut code, &[0x0F, 0x84, 0, 0, 0, 0]);
  }

  // ── done: ──
  let main_tail_offset = code.len();
  // pop rbx → 5B
  emit(&mut code, &[0x5B]);
  // pop r12 → 41 5C
  emit(&mut code, &[0x41, 0x5C]);
  // int3 → CC
  emit(&mut code, &[0xCC]);

  // ── service_child: untraced bulk-I/O service thread ──
  // The clone syscall already set the child's RSP to the service stack top
  // (arg2 = rsi); r13 still points at the data section (inherited).
  if let Some(jz_off) = service_jz {
    let service_child_offset = code.len();
    // mov rsp, [r13+32] (belt-and-suspenders) → 49 8B 65 20
    emit(&mut code, &[0x49, 0x8B, 0x65, 0x20]);
    // ── Ensure SIGIO unblocked on THIS (service) thread ──
    // Belt-and-suspenders: the main thread no longer blocks SIGIO (all
    // target threads must receive park pokes), but keep the explicit
    // unblock here so this thread is immune to whatever the target's own
    // thread setup left.  Raw rt_sigprocmask(SIG_UNBLOCK, &{sig29}, NULL,
    // 8): SIGIO=29 → bit 28.
    // sub rsp, 32 → 48 83 EC 20
    emit(&mut code, &[0x48, 0x83, 0xEC, 0x20]);
    // mov qword [rsp], 0x10000000 (mask: bit 28 = SIGIO)
    emit(&mut code, &[0x48, 0xC7, 0x04, 0x24, 0x00, 0x00, 0x00, 0x10]);
    // mov rax, 14 (SYS_rt_sigprocmask) → 48 C7 C0 0E 00 00 00
    emit(&mut code, &[0x48, 0xC7, 0xC0, 14, 0, 0, 0]);
    // mov rdi, 2 (SIG_UNBLOCK) → 48 C7 C7 02 00 00 00
    emit(&mut code, &[0x48, 0xC7, 0xC7, 2, 0, 0, 0]);
    // mov rsi, rsp (set = mask word) → 48 89 E6
    emit(&mut code, &[0x48, 0x89, 0xE6]);
    // xor edx, edx (oldset = NULL) → 31 D2
    emit(&mut code, &[0x31, 0xD2]);
    // mov r10, 8 (sigsetsize) → 49 C7 C2 08 00 00 00
    emit(&mut code, &[0x49, 0xC7, 0xC2, 8, 0, 0, 0]);
    // syscall
    emit(&mut code, &[0x0F, 0x05]);
    // add rsp, 32 → 48 83 C4 20
    emit(&mut code, &[0x48, 0x83, 0xC4, 0x20]);
    // mov rax, [r13+24] (io_thread entry) → 49 8B 45 18
    emit(&mut code, &[0x49, 0x8B, 0x45, 0x18]);
    // call rax → FF D0  (never returns)
    emit(&mut code, &[0xFF, 0xD0]);
    // If it ever returns: exit this thread (not the group) → 48 C7 C0 3C 00 00 00 ; 31 FF ; 0F 05
    emit(&mut code, &[0x48, 0xC7, 0xC0, 0x3C, 0, 0, 0]);
    emit(&mut code, &[0x31, 0xFF]);
    emit(&mut code, &[0x0F, 0x05]);
    let instr_end = jz_off + 6;
    let disp = service_child_offset as i64 - instr_end as i64;
    code[jz_off + 2..jz_off + 6].copy_from_slice(&(disp as i32).to_le_bytes());
  }

  // ── child_start: untraced installer thread ──
  let child_start_offset = code.len();
  // (registers inherited from clone: r12 = SHM, r13 = data section; rsi still
  //  holds the child's stack top — the main thread's stack must NOT be used)
  // mov rsp, rsi → 48 89 F4
  emit(&mut code, &[0x48, 0x89, 0xF4]);
  // ── Build kernel struct sigaction on stack (32 bytes) ──
  // Kernel layout on x86_64:
  //   [rsp+0]:  sa_handler   (8 bytes) — function pointer
  //   [rsp+8]:  sa_flags     (8 bytes) — unsigned long
  //   [rsp+16]: sa_restorer  (8 bytes) — function pointer (NULL)
  //   [rsp+24]: sa_mask      (8 bytes) — sigset_t (1 word on x86_64)
  // sub rsp, 32 → 48 83 EC 20
  emit(&mut code, &[0x48, 0x83, 0xEC, 0x20]);
  // mov rax, [r13+0] (signal_handler_addr) → 49 8B 45 00
  emit(&mut code, &[0x49, 0x8B, 0x45, 0x00]);
  // mov [rsp], rax (sa_handler) → 48 89 04 24
  emit(&mut code, &[0x48, 0x89, 0x04, 0x24]);
  // mov qword [rsp+8], 0x1C000004 (sa_flags = SA_SIGINFO|SA_RESTART|SA_RESTORER|SA_ONSTACK)
  // 48 C7 44 24 08 04 00 00 1C
  emit(&mut code, &[0x48, 0xC7, 0x44, 0x24, 0x08, 0x04, 0x00, 0x00, 0x1C]);
  // movq rax, restorer_addr (sa_restorer = &rt_sigreturn_trampoline)
  // 48 B8 <imm64>
  emit(&mut code, &[0x48, 0xB8]);
  emit(&mut code, &restorer_addr.to_le_bytes());
  // mov [rsp+16], rax → 48 89 44 24 10
  emit(&mut code, &[0x48, 0x89, 0x44, 0x24, 0x10]);
  // mov qword [rsp+24], 0 (sa_mask = empty sigset)
  // 48 C7 44 24 18 00 00 00 00
  emit(&mut code, &[0x48, 0xC7, 0x44, 0x24, 0x18, 0x00, 0x00, 0x00, 0x00]);

  // ── rt_sigaction installs for the 6 signals (SIGUSR1 untouched — Wine
  //    owns it; the 6 here are SIGTRAP, SIGSEGV, SIGBUS, SIGILL, SIGFPE,
  //    SIGIO).  Every install shares the stack-built action: sa_handler =
  //    signal_handler, sa_flags = SA_SIGINFO|SA_RESTART|SA_RESTORER|SA_ONSTACK,
  //    sa_restorer = probe rt_sigreturn trampoline, sa_mask = empty, and saves
  //    the previous disposition into its SHM old_handlers slot.
  // After each install, write the progress stage into the SHM (r12) so the
  // host can tell a half-finished installer from a finished one.
  let stage_off = std::mem::offset_of!(shm_abi::SharedMem, install_stage) as u32;
  let ok_off = std::mem::offset_of!(shm_abi::SharedMem, install_ok) as u32;
  for (stage, &(sig, idx)) in signals.iter().enumerate() {
    if skip_segv && sig == 11 {
      continue;
    }
    // mov rax, 13 (SYS_rt_sigaction) → 48 C7 C0 0D 00 00 00
    emit(&mut code, &[0x48, 0xC7, 0xC0, 13, 0, 0, 0]);
    // mov rdi, sig → 48 C7 C7 <sig> 00 00 00
    emit(&mut code, &[0x48, 0xC7, 0xC7, sig as u8, 0, 0, 0]);
    // mov rsi, rsp (&action) → 48 89 E6
    emit(&mut code, &[0x48, 0x89, 0xE6]);
    // lea rdx, [r12 + old_handlers + idx*128] → 49 8D 94 24 <imm32>
    emit(&mut code, &[0x49, 0x8D, 0x94, 0x24]);
    emit(&mut code, &(shm_offsets::OLD_HANDLERS as u32 + idx as u32 * 128).to_le_bytes());
    // mov r10, 8 (sigsetsize) → 49 C7 C2 08 00 00 00
    emit(&mut code, &[0x49, 0xC7, 0xC2, 8, 0, 0, 0]);
    // syscall
    emit(&mut code, &[0x0F, 0x05]);
    // mov eax, stage (1..=6) → B8 <imm32>
    emit(&mut code, &[0xB8]);
    emit(&mut code, &((stage + 1) as u32).to_le_bytes());
    // mov [r12 + stage_off], eax → 41 89 84 24 <imm32 disp>
    emit(&mut code, &[0x41, 0x89, 0x84, 0x24]);
    emit(&mut code, &stage_off.to_le_bytes());
  }

  // ── Installer finished: mark install_ok = 1 in the SHM ──
  // mov eax, 1 → B8 01 00 00 00
  emit(&mut code, &[0xB8, 0x01, 0x00, 0x00, 0x00]);
  // mov [r12 + ok_off], eax → 41 89 84 24 <imm32 disp>
  emit(&mut code, &[0x41, 0x89, 0x84, 0x24]);
  emit(&mut code, &ok_off.to_le_bytes());

  // ── Try to call overlay entry if present: [r13+40] != 0, arg rdi = r12 + REGION_OFFSET (overlay field in SharedMem)
  // check: mov rax, [r13+40]; test rax, rax; jz skip
  emit(&mut code, &[0x49, 0x8B, 0x45, 0x28]); // mov rax, [r13+40]
  emit(&mut code, &[0x48, 0x85, 0xC0]);       // test rax,rax

  // The `jz` displacement must be the block's real length.  It used to be a
  // hand-written `+32` against a 10-byte block, so the skip flew 22 bytes past
  // the end of the code and straight into the data section that follows it --
  // and since the probe does not export the overlay entry, the skip is the path
  // taken on *every* probe injection.  The installer thread executed the
  // signal-handler address as instructions and the target died of SIGSEGV a
  // couple of ms after every attach.  Assemble the block first, then jump over
  // exactly it.
  let ov_off = overlay::REGION_OFFSET as u64;
  let mut ov_call = Vec::new();
  emit(&mut ov_call, &[0x49, 0x8D, 0xBC, 0x24]); // lea rdi, [r12 + imm32] - REX.W+REX.B+8D+BC+24 + imm32
  emit(&mut ov_call, &(ov_off as u32).to_le_bytes());
  emit(&mut ov_call, &[0xFF, 0xD0]); // call rax
  assert!(ov_call.len() < 0x80, "overlay call block outgrew a short jmp: {} bytes", ov_call.len());
  emit(&mut code, &[0x74, ov_call.len() as u8]); // jz over exactly the block
  code.extend_from_slice(&ov_call);

  // ── add rsp, 32 → 48 83 C4 20 ──
  emit(&mut code, &[0x48, 0x83, 0xC4, 0x20]);

  // ── Exit this thread only (NOT the thread group) → 48 C7 C0 3C 00 00 00
  //    xor edi, edi → 31 FF ; syscall → 0F 05
  emit(&mut code, &[0x48, 0xC7, 0xC0, 0x3C, 0, 0, 0]);
  emit(&mut code, &[0x31, 0xFF]);
  emit(&mut code, &[0x0F, 0x05]);

  // ── Patch all relative jump displacements ──
  let patch_jcc = |code: &mut Vec<u8>, instr_offset: usize, target: usize| {
    let instr_end = instr_offset + 6; // near jcc is 6 bytes
    let disp = target as i64 - instr_end as i64;
    code[instr_offset + 2..instr_offset + 6].copy_from_slice(&(disp as i32).to_le_bytes());
  };
  patch_jcc(&mut code, jne_magic, main_tail_offset);
  patch_jcc(&mut code, jb_ver, main_tail_offset);
  patch_jcc(&mut code, js_mmap_fail, main_tail_offset);
  patch_jcc(&mut code, jz_child, child_start_offset);

  // ── Build complete blob: [code] [data] ──
  let data_offset = code.len();
  code.extend_from_slice(&signal_handler_addr.to_le_bytes()); // data+0
  code.extend_from_slice(&(pid as u64).to_le_bytes()); // data+8
  code.extend_from_slice(&shm_addr.to_le_bytes()); // data+16
  code.extend_from_slice(&io_thread_addr.to_le_bytes()); // data+24 (service entry)
  code.extend_from_slice(&io_thread_stack_top.to_le_bytes()); // data+32 (service stack)
  code.extend_from_slice(&overlay_entry_addr.to_le_bytes()); // data+40 (overlay entry)

  // Patch the mov r13, imm64 placeholder
  code[patch_offset..patch_offset + 8].copy_from_slice(&(data_offset as u64).to_le_bytes());

  Ok(code)
}

/// Patch the `mov r13, imm64` in a shellcode blob with the actual data address.
fn patch_shellcode_data_addr(shellcode: &mut [u8], data_addr: u64) { shellcode[2..10].copy_from_slice(&data_addr.to_le_bytes()); }

/// Execute a shellcode blob in the target process using ptrace.
///
/// Allocates RWX memory, writes the shellcode, and runs it to completion (INT3).
/// The thread is attached temporarily and restored afterward.
fn execute_shellcode(pid: i32, shellcode: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  use nix::sys::ptrace;
  use nix::sys::signal::Signal;
  use nix::sys::wait::{WaitStatus, waitpid};
  use nix::unistd::Pid;

  let tids = get_thread_tids(pid)?;
  let mut last_err = String::new();

  for tid in &tids {
    let c_tid = Pid::from_raw(*tid);

    if let Err(e) = ptrace::attach(c_tid) {
      last_err = format!("attach {}: {}", tid, e);
      continue;
    }
    if let Err(e) = waitpid(c_tid, None) {
      ptrace::detach(c_tid, None).ok();
      last_err = format!("waitpid {}: {}", tid, e);
      continue;
    }

    // Handle syscall restart: if thread was in a syscall, abort it first
    let mut regs = match ptrace::getregs(c_tid) {
      Ok(r) => r,
      Err(e) => {
        ptrace::detach(c_tid, None).ok();
        last_err = format!("getregs {}: {}", tid, e);
        continue;
      }
    };

    let orig_regs = regs;

    // If ORIG_RAX != -1, thread was in a syscall — force return -ENOSYS
    if regs.orig_rax != u64::MAX {
      regs.rax = (-4i64) as u64; // -ENOSYS
      regs.orig_rax = u64::MAX;
      ptrace::setregs(c_tid, regs).ok();
      // Single-step to complete the aborted syscall
      unsafe {
        nix::libc::ptrace(nix::libc::PTRACE_SINGLESTEP, c_tid.as_raw(), 0, 0);
      }
      let _ = waitpid(c_tid, None);
    }

    // Re-read regs after single-step
    regs = match ptrace::getregs(c_tid) {
      Ok(r) => r,
      Err(e) => {
        ptrace::setregs(c_tid, orig_regs).ok();
        ptrace::detach(c_tid, None).ok();
        last_err = format!("getregs after step {}: {}", tid, e);
        continue;
      }
    };

    // Allocate RWX memory for the shellcode
    let shellcode_size = (shellcode.len() + 0xFFF) & !0xFFF; // page-align
    let sc_addr = match mmap_in_target(pid, shellcode_size, c_tid, regs, 7, 0x22) {
      Ok(a) => a,
      Err(e) => {
        ptrace::setregs(c_tid, orig_regs).ok();
        ptrace::detach(c_tid, None).ok();
        last_err = format!("mmap shellcode {}: {}", tid, e);
        continue;
      }
    };

    // Write shellcode to target
    if write_to_process(pid, sc_addr as usize, shellcode).is_err() {
      ptrace::setregs(c_tid, orig_regs).ok();
      ptrace::detach(c_tid, None).ok();
      last_err = format!("write shellcode {}: failed", tid);
      continue;
    }

    // Set up execution: RIP = shellcode, RSP = safe stack area
    regs.rip = sc_addr;
    regs.rsp = regs.rsp.wrapping_sub(0x400);
    // r13 will be set by the shellcode's first instruction (mov r13, imm64)

    if ptrace::setregs(c_tid, regs).is_err() {
      ptrace::setregs(c_tid, orig_regs).ok();
      ptrace::detach(c_tid, None).ok();
      last_err = format!("setregs {}: failed", tid);
      continue;
    }
    if ptrace::cont(c_tid, None).is_err() {
      ptrace::setregs(c_tid, orig_regs).ok();
      ptrace::detach(c_tid, None).ok();
      last_err = format!("cont {}: failed", tid);
      continue;
    }

    // Wait for INT3 (SIGTRAP)
    match waitpid(c_tid, None) {
      Ok(WaitStatus::Stopped(_, Signal::SIGTRAP)) => {
        ptrace::setregs(c_tid, orig_regs).ok();
        ptrace::detach(c_tid, None).ok();
        return Ok(());
      }
      Ok(status) => {
        ptrace::setregs(c_tid, orig_regs).ok();
        ptrace::detach(c_tid, None).ok();
        last_err = format!("shellcode tid {}: unexpected {:?}", tid, status);
        continue;
      }
      Err(e) => {
        ptrace::setregs(c_tid, orig_regs).ok();
        ptrace::detach(c_tid, None).ok();
        last_err = format!("shellcode waitpid {}: {}", tid, e);
        continue;
      }
    }
  }

  Err(format!("execute_shellcode failed on all {} threads. Last: {}", tids.len(), last_err).into())
}

fn manual_map_detach(c_pid: nix::unistd::Pid, orig_regs: nix::libc::user_regs_struct) {
  use nix::sys::ptrace;
  ptrace::setregs(c_pid, orig_regs).ok();
  ptrace::detach(c_pid, None).ok();
}

/// A thread attached for the duration of a manual mapping.
///
/// Every post-attach failure must put the target back as it was found: registers
/// restored and the thread detached.  Doing that at each `?` is how one missed
/// return leaves a thread stopped and traced, which makes every later attach
/// fail with `EPERM` and hides the real error.  The restoration lives in `Drop`;
/// only the successful end of an injection disarms it.
struct AttachedThread {
  tid: nix::unistd::Pid,
  orig_regs: nix::libc::user_regs_struct,
  armed: bool,
}

impl AttachedThread {
  fn new(tid: nix::unistd::Pid, orig_regs: nix::libc::user_regs_struct) -> Self { Self { tid, orig_regs, armed: true } }

  /// The successful end: the probe is now the only thing left behind.
  fn detach(mut self) {
    self.disarm();
    manual_map_detach(self.tid, self.orig_regs);
  }

  fn disarm(&mut self) { self.armed = false; }
}

impl Drop for AttachedThread {
  fn drop(&mut self) {
    if self.armed {
      eprintln!("[inject] manual_map_and_init: failed injection, restoring tid={} and detaching", self.tid);
      manual_map_detach(self.tid, self.orig_regs);
    }
  }
}

/// Whether `pid` has finished starting far enough to host the probe.
///
/// The injection hijacks a thread to run syscalls through the target's own
/// `libc`, so both `libc` and the ELF loader must already be mapped.  A fresh
/// process -- especially a Wine child between the loader and the program -- can
/// still be in the window before that, and no amount of injection expertise can
/// help there.  This is the one failure worth waiting out; it is typed
/// [`crate::NotReady`] so the retry policy can tell it apart.  Side-effect free.
pub fn target_ready(pid: i32) -> Result<(), Box<dyn std::error::Error>> {
  let status = std::fs::read_to_string(format!("/proc/{pid}/status")).map_err(|e| format!("the target is gone: {e}"))?;
  let state = status.lines().find_map(|line| line.strip_prefix("State:").and_then(|v| v.trim().chars().next())).unwrap_or('?');
  if matches!(state, 'Z' | 'X' | 'x') {
    return Err(format!("the target has already exited (state {state})").into());
  }
  let maps = std::fs::read_to_string(format!("/proc/{pid}/maps")).map_err(|e| format!("the target is gone: {e}"))?;
  let libc = maps.contains("libc.so.6") || maps.contains("libc-");
  let loader = maps.contains("ld-linux") || maps.contains("ld-musl") || maps.contains("ld64.so") || maps.contains("ld.so.1");
  if libc && loader {
    return Ok(());
  }
  let missing = match (libc, loader) {
    (false, false) => "its C library and loader",
    (false, true) => "its C library",
    _ => "its loader",
  };
  Err(Box::new(crate::NotReady(format!("the target has not mapped {missing} yet (state {state})"))))
}

/// Host-side dup of the target's SHM memfd: `pidfd_open` the target while it is
/// still ptrace-traced, then `pidfd_getfd` the memfd, then close the pidfd.
/// Must run BEFORE detach — after detach the ptrace relationship (and the
/// `ptrace_may_access` permission that pidfd_getfd checks) is gone.
fn get_host_shm_fd(pid: i32, target_shm_fd: u32) -> Result<i32, Box<dyn std::error::Error>> {
  unsafe {
    let pfd = libc::syscall(libc::SYS_pidfd_open, pid as libc::pid_t, 0);
    if pfd < 0 {
      return Err(format!("pidfd_open({}) failed errno={}", pid, -pfd).into());
    }
    let got = libc::syscall(libc::SYS_pidfd_getfd, pfd, target_shm_fd as libc::c_int, 0);
    let errno = if got < 0 { -got as i32 } else { 0 };
    libc::close(pfd as libc::c_int);
    if errno != 0 {
      return Err(format!("pidfd_getfd(fd={}) failed errno={}", target_shm_fd, errno).into());
    }
    eprintln!("[inject] get_host_shm_fd: target fd={} -> host fd={}", target_shm_fd, got as i32);
    Ok(got as i32)
  }
}

/// Manually map an ELF library into a target process and initialize it via
/// a raw-syscall shellcode.  No C function calls are made in the target,
/// so this works even in Wine/Proton processes where all threads lack glibc TLS.
///
/// Creates the SHM region in the target as a shared memfd (no file I/O), writes
/// the header and sets SHM_PTR in the library, then dups the memfd host-side.
/// Returns the injected footprint layout (SHM address + probe library / SHM
/// mapping spans for scan exclusion).
pub fn manual_map_and_init(pid: i32, shm_size: usize, library_bytes_64: &[u8], library_bytes_32: &[u8]) -> Result<crate::InjectionLayout, Box<dyn std::error::Error>> {
  use goblin::elf::Elf;

  target_ready(pid)?;

  // ── Detect target bitness early ──
  let (libc_path, libc_base) = find_libc_info(pid as u32)?;
  let is_32 = is_32bit_process(libc_base);
  eprintln!(
    "[inject] manual_map_and_init: libc={} base={:#x}, target is {}-bit",
    libc_path,
    libc_base,
    if is_32 { 32 } else { 64 }
  );
  let expected_cs = if is_32 { 0x23u64 } else { 0x33u64 };

  let library_bytes = if is_32 {
    if library_bytes_32.is_empty() {
      return Err("Target is 32-bit but no i686 probe library was provided".into());
    }
    library_bytes_32
  } else {
    library_bytes_64
  };

  let elf = Elf::parse(library_bytes).map_err(|e| format!("ELF parse error: {}", e))?;

  eprintln!("[inject] manual_map_and_init: ELF parsed, {} program headers", elf.program_headers.len());

  if elf.header.e_type != goblin::elf::header::ET_DYN {
    return Err("Not a shared library (ET_DYN expected)".into());
  }

  // ── Find the exported signal handler symbol ──
  let handler_offset = find_symbol_offset(&elf, "signal_handler").ok_or("Symbol 'signal_handler' not found in library")?;
  eprintln!("[inject] manual_map_and_init: signal_handler offset={:#x}", handler_offset);

  // ── Find overlay entry symbol ──
  let overlay_entry_offset = find_symbol_offset(&elf, "muramasa_overlay_entry");

  // ── Find the rt_sigreturn trampoline (used as sigaction sa_restorer) ──
  // Only x86_64 consults sa_restorer: the kernel builds a compat (i386)
  // signal-return frame itself, so a 32-bit probe is not required to
  // export the trampoline.
  let restorer_offset = if is_32 { None } else { Some(find_symbol_offset(&elf, "rt_sigreturn_trampoline").ok_or("Symbol 'rt_sigreturn_trampoline' not found in library")?) };
  eprintln!("[inject] manual_map_and_init: rt_sigreturn_trampoline offset={:?}", restorer_offset);
  let sigreturn_restore_offset = if is_32 { None } else { find_symbol_offset(&elf, "SIGRETURN_RESTORE_ADDR") };
  eprintln!("[inject] manual_map_and_init: SIGRETURN_RESTORE_ADDR offset={:?}", sigreturn_restore_offset);

  // ── Find SHM_PTR symbol in the library ──
  let shm_ptr_offset = find_symbol_offset(&elf, "SHM_PTR");
  eprintln!("[inject] manual_map_and_init: SHM_PTR offset={:?}", shm_ptr_offset);

  // ── Find bulk-I/O service thread entry + stack + spawned-guard symbols ──
  let io_thread_sym = if is_32 { "io_thread_i386" } else { "io_thread_x86_64" };
  let io_thread_offset = find_symbol_offset(&elf, io_thread_sym).ok_or("Symbol '{io_thread_sym}' not found in library")?;
  eprintln!("[inject] manual_map_and_init: {io_thread_sym} offset={:#x}", io_thread_offset);
  let (io_stack_offset, io_stack_size) = find_symbol_info(&elf, "IO_THREAD_SERVICE_STACK").ok_or("Symbol 'IO_THREAD_SERVICE_STACK' not found in library")?;
  let io_spawned_offset = find_symbol_offset(&elf, "IO_THREAD_SPAWNED").ok_or("Symbol 'IO_THREAD_SPAWNED' not found in library")?;
  eprintln!(
    "[inject] manual_map_and_init: IO_THREAD_SERVICE_STACK offset={:#x} size={:#x}, IO_THREAD_SPAWNED offset={:#x}",
    io_stack_offset, io_stack_size, io_spawned_offset
  );

  // ── Calculate total memory for PT_LOAD segments ──
  let mut max_addr: u64 = 0;
  let mut min_addr: u64 = u64::MAX;
  for ph in &elf.program_headers {
    if ph.p_type == goblin::elf::program_header::PT_LOAD {
      let seg_end = ph.p_vaddr + ph.p_memsz;
      if ph.p_vaddr < min_addr {
        min_addr = ph.p_vaddr;
      }
      if seg_end > max_addr {
        max_addr = seg_end;
      }
    }
  }
  if min_addr == u64::MAX || max_addr == 0 {
    return Err("No PT_LOAD segments found".into());
  }

  let page_size: u64 = 0x1000;
  let map_start = min_addr & !(page_size - 1);
  let map_end = (max_addr + page_size - 1) & !(page_size - 1);
  let lib_map_size = (map_end - map_start) as usize;
  eprintln!(
    "[inject] manual_map_and_init: lib_map_size={:#x}, map_start={:#x}, map_end={:#x}",
    lib_map_size, map_start, map_end
  );

  // ── Attach to first thread ──
  use nix::sys::ptrace;
  use nix::sys::wait::waitpid;
  use nix::unistd::Pid;

  let tids = get_thread_tids(pid)?;
  eprintln!("[inject] manual_map_and_init: {} threads", tids.len());

  // Find a thread with valid register state (correct CS selector)
  let mut attach_denied = false;
  let (c_pid, orig_regs, first_tid) = 'find_thread: {
    for tid in &tids {
      let c = Pid::from_raw(*tid);
      if let Err(e) = ptrace::attach(c) {
        let detail = e.to_string();
        attach_denied |= detail.contains("EPERM") || detail.contains("Operation not permitted");
        eprintln!("[inject] manual_map_and_init: attach {} failed: {}", tid, e);
        continue;
      }
      if let Err(e) = waitpid(c, None) {
        ptrace::detach(c, None).ok();
        eprintln!("[inject] manual_map_and_init: waitpid {} failed: {}", tid, e);
        continue;
      }
      match ptrace::getregs(c) {
        Ok(r) if r.cs == expected_cs => break 'find_thread (c, r, *tid),
        Ok(r) => {
          eprintln!("[inject] manual_map_and_init: skipping tid {} CS={:#x} (expected {:#x})", tid, r.cs, expected_cs);
          ptrace::detach(c, None).ok();
        }
        Err(e) => {
          eprintln!("[inject] manual_map_and_init: skipping tid {} getregs: {}", tid, e);
          ptrace::detach(c, None).ok();
        }
      }
    }
    if attach_denied {
      return Err("ptrace attach denied (EPERM): Linux ptrace_scope=1 allows a debugger to attach only to its own descendants. Grant Muramasa CAP_SYS_PTRACE (sudo setcap cap_sys_ptrace+ep <binary>) or allow attaching (sudo sysctl kernel.yama.ptrace_scope=0).".into());
    }
    return Err("No valid thread found for initial attach (all threads have invalid CS)".into());
  };
  eprintln!("[inject] manual_map_and_init: attached tid={}, orig RIP={:#x}", first_tid, orig_regs.rip);
  let attached = AttachedThread::new(c_pid, orig_regs);

  // Handle syscall restart
  let mut regs = orig_regs;
  if regs.orig_rax != u64::MAX {
    eprintln!("[inject] manual_map_and_init: pending syscall orig_rax={}, stepping to cancel", regs.orig_rax);
    regs.rax = (-4i64) as u64;
    regs.orig_rax = u64::MAX;
    ptrace::setregs(c_pid, regs).ok();
    unsafe {
      nix::libc::ptrace(nix::libc::PTRACE_SINGLESTEP, c_pid.as_raw(), 0, 0);
    }
    let _ = waitpid(c_pid, None);
    regs = ptrace::getregs(c_pid)?;
  }

  // ── Allocate memory for library in target ──
  eprintln!("[inject] manual_map_and_init: calling mmap_in_target for library ({:#x} bytes)", lib_map_size);
  let base_addr = mmap_in_target(pid, lib_map_size, c_pid, regs, 7, 0x22)?;
  eprintln!("[inject] manual_map_and_init: library mapped at {:#x}", base_addr);

  // ── Map PT_LOAD segments ──
  let mut segments_written = 0u32;
  for ph in &elf.program_headers {
    if ph.p_type == goblin::elf::program_header::PT_LOAD {
      let seg_offset = ph.p_offset as usize;
      let seg_filesz = ph.p_filesz as usize;
      let seg_memsz = ph.p_memsz as usize;
      let vaddr = base_addr + ph.p_vaddr;

      let mut seg_data = vec![0u8; seg_memsz];
      if seg_filesz > 0 && seg_offset + seg_filesz <= library_bytes.len() {
        let copy_len = seg_filesz.min(seg_memsz);
        seg_data[..copy_len].copy_from_slice(&library_bytes[seg_offset..seg_offset + copy_len]);
      }

      write_to_process(pid, vaddr as usize, &seg_data)?;
      segments_written += 1;
      eprintln!(
        "[inject] manual_map_and_init: wrote PT_LOAD segment {} to {:#x} (filesz={:#x}, memsz={:#x})",
        segments_written, vaddr, seg_filesz, seg_memsz
      );
    }
  }

  // ── Process relocations ──
  process_relocations(pid, &elf, base_addr)?;
  eprintln!("[inject] manual_map_and_init: relocations processed");

  // ── Restore regs after init functions may have changed them ──
  ptrace::setregs(c_pid, orig_regs).ok();
  regs = ptrace::getregs(c_pid)?;

  // Handle syscall restart again
  if regs.orig_rax != u64::MAX {
    regs.rax = (-4i64) as u64;
    regs.orig_rax = u64::MAX;
    ptrace::setregs(c_pid, regs).ok();
    unsafe {
      nix::libc::ptrace(nix::libc::PTRACE_SINGLESTEP, c_pid.as_raw(), 0, 0);
    }
    let _ = waitpid(c_pid, None);
    regs = ptrace::getregs(c_pid)?;
  }

  // ── Allocate SHM region in target as a shared memfd ──
  // True shared memory: the TARGET creates and maps its own memfd, and the
  // HOST pulls a dup'd fd via pidfd_getfd (below) and mmaps the same physical
  // pages.  Zero process_vm traffic in steady state.
  // The injected probe's signal_handler null-checks SHM_PTR with a byte compare
  // (cmpb $0,(%ptr)) — LLVM emits this for the Option<&mut> niche check. That only
  // works when a valid pointer's LOW byte is non-zero; page-aligned (0 mod 256)
  // addresses are misinterpreted as null. So we map one extra padding machine word
  // and point SHM_PTR at base+8: 8-aligned (satisfies SharedMem) with low byte 0x08.
  // `shm_size` is the host's `SharedMem::SHM_SIZE` (the single source of truth);
  // the i686 probe struct is byte-identical up to `io_data`, so the same region
  // size serves both 32-bit and 64-bit targets.
  let shm_page_size = (shm_size + 0xFFF) & !0xFFF; // page-align
  let (shm_raw, shm_fd) = create_memfd_shm_in_target(pid, c_pid, &regs, libc_base, is_32)?;
  let shm_addr = shm_raw + 8; // +8: nonzero low byte, keeps 8-byte alignment

  // ── Write SHM header to target ──
  let mut header = vec![0u8; shm_page_size];
  header[0..4].copy_from_slice(&shm_abi::SHM_MAGIC.to_ne_bytes()); // magic
  header[4..8].copy_from_slice(&shm_offsets::INTERNAL_VERSION.to_ne_bytes()); // version
  header[shm_offsets::ALIVE] = 1; // alive = true
  header[shm_offsets::SHM_FD..shm_offsets::SHM_FD + 4].copy_from_slice(&(shm_fd as u32).to_ne_bytes()); // memfd fd, for reconnect
  write_to_process(pid, shm_addr as usize, &header)?;
  eprintln!(
    "[inject] manual_map_and_init: SHM header written (magic={:#x}, version={:#x}, fd={})",
    shm_abi::SHM_MAGIC,
    shm_offsets::INTERNAL_VERSION,
    shm_fd
  );

  // ── Set SHM_PTR in the library's BSS ──
  if let Some(shm_ptr_off) = shm_ptr_offset {
    let shm_ptr_addr = base_addr + shm_ptr_off;
    // On 32-bit targets, SHM_PTR is Option<*mut SharedMem> where the pointer is 32-bit.
    // The compiler puts the raw pointer at the start of the Option, so write a 32-bit value.
    if is_32 {
      // On i686, SHM_PTR is Option<*mut SharedMem>, a non-niche 8-byte enum:
      //   [4-byte discriminant/tag @ +0][4-byte pointer @ +4]
      // verified empirically: Some => tag=1 at +0, pointer at +4. So we write
      // the Some tag at +0 and the SHM pointer at +4 (writing only +0 leaves the
      // real pointer slot at +4 zero, which the handler dereferences -> SIGSEGV).
      let addr32 = shm_addr as u32;
      write_to_process(pid, shm_ptr_addr as usize, &1u32.to_ne_bytes())?; // tag = Some
      write_to_process(pid, shm_ptr_addr as usize + 4, &addr32.to_ne_bytes())?; // pointer
      eprintln!(
        "[inject] manual_map_and_init: SHM_PTR set (32-bit) tag at {:#x}=1, ptr at {:#x}={:#x}",
        shm_ptr_addr,
        shm_ptr_addr + 4,
        addr32
      );
    } else {
      // On x86_64 rustc lowers `#[no_mangle] static mut SHM_PTR:
      // Option<*mut SharedMem>` as a NON-niche two-word enum —
      // [tag u8 @ +0][pad][value u64 @ +8] — reached via its
      // R_X86_64_GLOB_DAT slot as `mov rax,[rip+got]; cmpb $0,(%rax);
      // je .none; mov rbx,[rax+8]`.  So the GOT must hold &SHM_PTR (the
      // cell), NOT the value, and the cell must hold {tag=Some, value}.
      write_to_process(pid, shm_ptr_addr as usize, &1u8.to_ne_bytes())?; // tag = Some
      write_to_process(pid, shm_ptr_addr as usize + 8, &shm_addr.to_ne_bytes())?; // pointer @ +8
      write_shm_ptr_got_slot(pid, &elf, base_addr, base_addr + shm_ptr_off)?; // GOT = &cell
      eprintln!(
        "[inject] manual_map_and_init: SHM_PTR set (64-bit) tag at {:#x}=1, ptr at {:#x}={:#x}",
        shm_ptr_addr,
        shm_ptr_addr + 8,
        shm_addr
      );
    }
  } else {
    eprintln!("[inject] manual_map_and_init: WARNING: SHM_PTR symbol not found, signal handler may not work");
  }

  // Compute signal_handler_addr early (needed for i386 int80 init and x86_64 shellcode).
  let signal_handler_addr = base_addr + handler_offset;

  // Confirmed by reading IO_THREAD_SPAWNED back after the shellcode runs.  A
  // requested-but-missing service thread means the raw-clone children never
  // executed (target stopped between `clone` and its first child instruction);
  // it is reported to the caller instead of being retried.
  let mut spawn_verified = true;

  if is_32 {
    // ── i386: install signal handlers via individual int80 syscalls ──
    // PTRACE_SETREGS+PTRACE_CONT cannot properly execute user-space instructions
    // on compat threads (kernel bug: compat CS register is stale/corrupted).
    // The int 0x80 IDT handler forces compat mode at the kernel level, so we
    // use the same proven gadget mechanism as mmap_in_target_i386 for each syscall.
    let mut spawned_val_buf = [0u8; 1];
    read_from_process(pid, (base_addr + io_spawned_offset) as usize, &mut spawned_val_buf)?;
    let spawned_val = spawned_val_buf[0];
    let spawn_service = spawned_val == 0 && io_stack_offset != 0;
    init_signal_handlers_i386_via_int80(
      pid,
      c_pid,
      orig_regs,
      libc_base,
      signal_handler_addr,
      shm_addr,
      spawn_service,
      base_addr + io_thread_offset,
      (base_addr + io_stack_offset + io_stack_size) & !0xF,
    )?;
  } else if std::env::var("INJECT_SKIP_SHELLCODE").as_deref() == Ok("1") {
    // Diagnostic: inject the probe mappings + SHM + GLOB_DAT patching but DO
    // NOT run the init shellcode (no rt_sigaction installs, no probe init).
    eprintln!("[inject] INJECT_SKIP_SHELLCODE: skipping shellcode execution (diagnostic)");
    spawn_verified = false;
  } else {
    // ── x86_64: build and execute init shellcode ──
    // Read the service-thread spawned guard to avoid stacking threads on
    // re-attach.  (On a 32-bit target this helper path is unused.)
    let spawned_val = if is_32 {
      0u8
    } else {
      let mut buf = [0u8; 1];
      read_from_process(pid, (base_addr + io_spawned_offset) as usize, &mut buf)?;
      buf[0]
    };
    let spawn_service = spawned_val == 0 && io_stack_offset != 0;
    spawn_verified = !spawn_service;
    let io_thread_addr = base_addr + io_thread_offset;
    let io_thread_stack_top = (base_addr + io_stack_offset + 0x4000) & !0xF;
    let restorer_addr = base_addr + restorer_offset.expect("restorer offset required on x86_64");
    let overlay_entry_addr = overlay_entry_offset.map(|o| base_addr + o).unwrap_or(0);
    let mut shellcode = build_init_shellcode(
      signal_handler_addr,
      restorer_addr,
      pid as u32,
      shm_addr,
      spawn_service,
      io_thread_addr,
      io_thread_stack_top,
      overlay_entry_addr,
    )?;
    let data_size = 6usize * 8usize;
    let code_and_prefix_len = shellcode.len() - data_size;
    eprintln!(
      "[inject] manual_map_and_init: shellcode built (x86_64), total={}, data_size={}, spawn_service={}",
      shellcode.len(),
      data_size,
      spawn_service
    );

    // ── Mmap shellcode region via c_pid ──
    let sc_total_size = (shellcode.len() + 0xFFF) & !0xFFF;
    eprintln!(
      "[inject] manual_map_and_init: mmap shellcode region ({:#x} bytes) via c_pid tid={}",
      sc_total_size, first_tid
    );
    let sc_addr = mmap_in_target(pid, sc_total_size, c_pid, regs, 7, 0x22)?;
    eprintln!("[inject] manual_map_and_init: shellcode region at {:#x}", sc_addr);

    // Patch the data address into the shellcode
    let data_addr = sc_addr + code_and_prefix_len as u64;
    patch_shellcode_data_addr(&mut shellcode, data_addr);
    eprintln!("[inject] manual_map_and_init: shellcode at {:#x}, data at {:#x}", sc_addr, data_addr);

    // ── Write patched shellcode into target ──
    write_to_process(pid, sc_addr as usize, &shellcode)?;
    eprintln!("[inject] manual_map_and_init: shellcode written ({} bytes)", shellcode.len());

    // ── Execute shellcode on c_pid ──
    regs.rip = sc_addr;
    regs.rsp = regs.rsp.wrapping_sub(0x400);
    regs.orig_rax = u64::MAX;
    ptrace::setregs(c_pid, regs)?;
    dump_regs_64(c_pid.as_raw(), &format!("execute shellcode tid={}", first_tid));

    eprintln!("[inject] executing shellcode on tid {} at RIP={:#x} RSP={:#x}", first_tid, regs.rip, regs.rsp);
    {
      let sp = std::fs::read_to_string(format!("/proc/{pid}/status"));
      if let Ok(st) = sp {
        for line in st.lines() {
          if line.starts_with("Seccomp:") || line.starts_with("NoNewPrivs:") || line.starts_with("SyscallUserDispatch:") {
            eprintln!("[inject] /proc/{pid}/status: {}", line);
          }
        }
      }
    }
    ptrace::cont(c_pid, None)?;

    match waitpid(c_pid, None) {
      Ok(nix::sys::wait::WaitStatus::Stopped(_, nix::sys::signal::Signal::SIGTRAP)) => {
        let post_regs = ptrace::getregs(c_pid).unwrap_or(orig_regs);
        eprintln!("[inject] shellcode completed on tid {} (SIGTRAP/INT3)", first_tid);
        eprintln!(
          "[inject] post-shellcode: RIP={:#x} RAX={:#x} R12={:#x} R13={:#x}",
          post_regs.rip, post_regs.rax, post_regs.r12, post_regs.r13
        );
        if spawn_service {
          let mut sp = [0u8; 1];
          match read_from_process(pid, (base_addr + io_spawned_offset) as usize, &mut sp) {
            Ok(()) => {
              eprintln!("[inject] service thread verify: IO_THREAD_SPAWNED readback = {}", sp[0]);
              spawn_verified = sp[0] == 1;
            }
            Err(e) => eprintln!("[inject] service thread verify FAILED to read IO_THREAD_SPAWNED: {e}"),
          }
        }
      }
      Ok(s) => {
        let _ = ptrace::getregs(c_pid).map(|r| {
          eprintln!(
            "[inject] shellcode failed: {:?} RIP={:#x} CS={:#x} rax={:#x} orig_rax={:#x} rdi={:#x} rsi={:#x} rdx={:#x} r10={:#x} rsp={:#x}",
            s, r.rip, r.cs, r.rax, r.orig_rax, r.rdi, r.rsi, r.rdx, r.r10, r.rsp
          )
        });
        return Err(format!("Shellcode execution failed on tid {}: {:?}", first_tid, s).into());
      }
      Err(e) => {
        return Err(format!("Shellcode execution failed on tid {}: waitpid {}", first_tid, e).into());
      }
    }
  }

  if let Some(restore_off) = sigreturn_restore_offset {
    let mut old_sigtrap = [0u8; 32];
    read_from_process(pid, (shm_addr + shm_offsets::OLD_HANDLERS as u64) as usize, &mut old_sigtrap)?;
    let flags = u64::from_ne_bytes(old_sigtrap[8..16].try_into().unwrap());
    let saved_restorer = u64::from_ne_bytes(old_sigtrap[16..24].try_into().unwrap());
    let chosen = if flags & 0x04000000 != 0 && saved_restorer != 0 { saved_restorer } else { 0 };
    write_to_process(pid, (base_addr + restore_off) as usize, &chosen.to_ne_bytes())?;
    eprintln!(
      "[inject] manual_map_and_init: sigreturn restorer={:#x} saved={:#x} flags={:#x}",
      chosen, saved_restorer, flags
    );
  }

  // ── Dup the SHM memfd host-side, then restore c_pid and detach ──
  // pidfd_getfd requires the ptrace relationship, so this MUST happen before
  // detach.  The host then mmaps the fd MAP_SHARED for true shared memory.
  let host_shm_fd = match get_host_shm_fd(pid, shm_fd as u32) {
    Ok(fd) => fd,
    Err(e) => {
      eprintln!("[inject] manual_map_and_init: failed dup'ing SHM memfd: {}", e);
      return Err(e);
    }
  };
  attached.detach();
  eprintln!("[inject] manual_map_and_init: c_pid restored and detached");

  Ok(crate::InjectionLayout {
    shm_addr,
    lib_base: base_addr,
    lib_size: lib_map_size,
    shm_base: shm_raw,
    shm_size: (shm_page_size + 8) as usize,
    shm_fd: host_shm_fd,
    service_spawned: spawn_verified,
  })
}

#[cfg(test)]
mod poke_tests {
  use super::poke_plan;
  #[cfg(target_arch = "x86_64")]
  use super::{build_init_shellcode, shm_offsets};

  /// The bug: the gadget sat at offset 7 inside its word, and indexing one
  /// 8-byte array by that offset wrote past the end of it. Every offset has to
  /// work, because which one the toolchain picks is not ours to know -- a libc
  /// upgrade moved this one from 0 to 7 and the injector stopped being able to
  /// attach at all.
  #[test]
  fn a_three_byte_patch_lands_inside_its_words_at_every_offset() {
    for offset in 0..8u64 {
      let addr = 0x1000 + offset;
      let plan = poke_plan(addr, &[0x0F, 0x05, 0xCC]);
      assert_eq!(plan.len(), 3, "one entry per byte written");
      for (i, (word_addr, index, value)) in plan.iter().enumerate() {
        assert!(*index < 8, "offset {offset} byte {i}: index {index} is outside the word");
        assert_eq!(word_addr & 7, 0, "offset {offset} byte {i}: {word_addr:#x} is not word aligned");
        assert_eq!(*value, [0x0F, 0x05, 0xCC][i], "offset {offset} byte {i}: wrong value");
        assert_eq!(*word_addr + *index as u64, addr + i as u64, "offset {offset} byte {i}: wrong address");
      }
    }
  }

  /// A patch within one word is one read-modify-write; only a patch that crosses
  /// the boundary costs a second, so the common alignment stays cheap.
  #[test]
  fn an_unaligned_gadget_costs_exactly_one_extra_word() {
    assert_eq!(poke_plan(0x1000, &[0x0F, 0x05, 0xCC]).windows(2).filter(|w| w[0].0 != w[1].0).count(), 0);
    // Offset 6: two bytes in this word, the trap in the next.
    assert_eq!(poke_plan(0x1006, &[0x0F, 0x05, 0xCC]).windows(2).filter(|w| w[0].0 != w[1].0).count(), 1);
    // Offset 7: the syscall itself straddles, so the trap is two bytes in.
    let plan = poke_plan(0x1007, &[0x0F, 0x05, 0xCC]);
    assert_eq!(plan[0], (0x1000, 7, 0x0F));
    assert_eq!(plan[1], (0x1008, 0, 0x05));
    assert_eq!(plan[2], (0x1008, 1, 0xCC));
  }

  /// The offsets this actually broke on, named so a future libc upgrade that
  /// moves the gadget again cannot reintroduce them unnoticed.
  #[test]
  fn the_two_offsets_the_word_index_assumption_excluded_are_covered() {
    for offset in [6u64, 7] {
      let addr = 0x7f2b2c0b5a00 + offset;
      let plan = poke_plan(addr, &[0xCD, 0x80, 0xCC]);
      assert!(
        plan.iter().all(|(_, index, _)| *index < 8),
        "offset {offset} would index outside the word: {plan:?}"
      );
    }
  }

  #[test]
  fn an_empty_patch_does_nothing() {
    assert!(poke_plan(0x1007, &[]).is_empty());
  }

  #[cfg(target_arch = "x86_64")]
  /// The installer's "call the overlay entry if the library exports it" skip
  /// must land on the instruction *after* the call block.
  ///
  /// It used to jump 32 bytes over a 10-byte block, which put the target 22
  /// bytes past the end of the code and into the data section that follows --
  /// and since the probe exports no overlay entry, that is the path every
  /// attach took, so every attach killed the target with SIGSEGV.
  #[test]
  fn the_overlay_call_skip_lands_after_the_call_block() {
    // overlay_entry_addr = 0: the probe case, where the branch is taken.
    let code = build_init_shellcode(0x1111, 0x2222, 4242, 0x3333, false, 0x4444, 0x5555, 0).expect("build blob");

    // Locate the guard: `mov rax,[r13+0x28]` then `test rax,rax`.
    let guard = code.windows(7).position(|w| w == [0x49, 0x8B, 0x45, 0x28, 0x48, 0x85, 0xC0]).expect("overlay guard");
    let jz = guard + 7;
    assert_eq!(code[jz], 0x74, "expected a short jz to close the guard");

    // The displacement is measured from the end of the jz, and must skip the
    // block exactly -- no more (it would run into the epilogue and the data
    // section), no less (the call would run even with no entry to call).
    let skipped = code[jz + 1] as usize;
    let target = jz + 2 + skipped;

    // What it skips really is the guarded lea+call.
    let block = &code[jz + 2..target];
    assert_eq!(block.len(), 10, "lea rdi,[r12+imm32] (8) + call rax (2)");
    assert_eq!(&block[..4], &[0x49, 0x8D, 0xBC, 0x24]);
    assert_eq!(&block[8..], &[0xFF, 0xD0]);

    // And it lands on the epilogue: `add rsp, 32` then the exit syscall, which
    // runs right up to the data section with no gap to overshoot into.
    assert_eq!(&code[target..target + 4], &[0x48, 0x83, 0xC4, 0x20], "skip must land on `add rsp, 32`");
    assert_eq!(target + EPILOGUE_LEN, data_offset(&code), "epilogue must end exactly at the data seam");

    // With a non-zero entry the branch falls through into the same block.
    let code2 = build_init_shellcode(0x1111, 0x2222, 4242, 0x3333, false, 0x4444, 0x5555, 0xDEAD_BEEF).expect("build blob");
    let guard2 = code2.windows(7).position(|w| w == [0x49, 0x8B, 0x45, 0x28, 0x48, 0x85, 0xC0]).expect("overlay guard");
    assert_eq!(code2[guard2 + 7], 0x74, "the guard must not depend on the entry address");
  }

  #[cfg(target_arch = "x86_64")]
  #[test]
  fn the_installer_saves_every_old_handler_slot() {
    let code = build_init_shellcode(0x1111, 0x2222, 4242, 0x3333, false, 0x4444, 0x5555, 0).expect("build blob");

    for (sig, idx) in [(5u8, 0u32), (11, 1), (7, 2), (4, 3), (8, 4), (29, 5)] {
      let disp = shm_offsets::OLD_HANDLERS as u32 + idx * 128;
      let pattern = [0x49, 0x8D, 0x94, 0x24];
      let pos = code.windows(8).position(|w| w[..4] == pattern && u32::from_le_bytes(w[4..8].try_into().unwrap()) == disp).unwrap_or_else(|| panic!("no oact pointer for signal {sig} at slot {idx}"));

      assert_eq!(&code[pos - 10..pos - 3], &[0x48, 0xC7, 0xC7, sig, 0, 0, 0], "signal {sig}: oact pointer must follow that signal's action");
      assert_eq!(&code[pos + 8..pos + 15], &[0x49, 0xC7, 0xC2, 0x08, 0, 0, 0], "signal {sig}: oact pointer must precede the sigsetsize load");
      assert_eq!(&code[pos + 15..pos + 17], &[0x0F, 0x05], "signal {sig}: oact pointer must precede the rt_sigaction syscall");
    }
  }

  #[cfg(target_arch = "x86_64")]
  /// Bytes from the skip target to the data seam: `add rsp,32` (4) +
  /// `mov rax,60` (7) + `xor edi,edi` (2) + `syscall` (2).
  const EPILOGUE_LEN: usize = 15;

  /// The blob is `[code][data]`, and the installer's skip has to stop at that
  /// seam -- which is exactly what it overshot before.
  ///
  /// The data block is six u64s appended after the code, so its start is a fixed
  /// distance from the end of the blob; the contents are checked so this cannot
  /// silently drift into "whatever the last six words happen to be".
  fn data_offset(code: &[u8]) -> usize {
    const DATA_FIELDS: usize = 6;
    let at = code.len() - DATA_FIELDS * 8;
    assert_eq!(u64::from_le_bytes(code[at..at + 8].try_into().unwrap()), 0x1111, "data[0] = signal handler addr");
    assert_eq!(u64::from_le_bytes(code[at + 8..at + 16].try_into().unwrap()), 4242, "data[1] = pid");
    assert_eq!(u64::from_le_bytes(code[at + 40..at + 48].try_into().unwrap()), 0, "data[5] = overlay entry");
    at
  }
}

#[cfg(test)]
mod readiness_tests {
  use super::target_ready;

  /// A process that is already running has mapped both, so the readiness gate
  /// must not stand in the way of an ordinary attach.
  #[test]
  fn a_running_process_is_ready() {
    assert!(target_ready(std::process::id() as i32).is_ok());
  }

  /// A process that does not exist cannot become ready by waiting, so the
  /// failure must be a plain error -- never the retryable [`crate::NotReady`],
  /// which would spend the whole budget waiting for a corpse and then report a
  /// timeout instead of "it is gone".
  #[test]
  fn a_missing_process_is_not_a_readiness_failure() {
    let err = target_ready(0x7FFF_FFFE).expect_err("a missing pid must not be ready");
    assert!(err.downcast_ref::<crate::NotReady>().is_none(), "got {err}");
  }
}
