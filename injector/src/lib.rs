mod os;

/// The target cannot host an injected probe *yet*.
///
/// A freshly started process may have `exec`'d but not finished mapping its C
/// library and loader, and a Wine child passes through that window between the
/// loader and the program.  Attaching then fails for a reason that sounds
/// permanent but is not, so the retry policy needs to tell it apart from every
/// other failure.  Only the readiness check
/// ([`InjectionManager::target_ready`]) produces this type.
#[derive(Debug, Clone)]
pub struct NotReady(pub String);

impl std::fmt::Display for NotReady {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}

impl std::error::Error for NotReady {}

/// What an overlay injection changed in the target.
///
/// Re-exported so a host can hold on to it and hand it back to
/// [`InjectionManager::unhook_overlay`](InjectionManager::unhook_overlay); it is
/// only meaningful on Linux, where the redirect is a GOT rewrite.  The two slot
/// types travel with it because a host that rebuilds an `OverlayInjection` from
/// a persisted record (rather than from the injector's own return value) has to
/// name them.
#[cfg(target_os = "linux")]
pub use os::linux::{InlineHook, OverlayInjection, PatchedSlot};
/// The Windows half of the same contract: the present imports that were
/// redirected, with their original bindings.
#[cfg(target_os = "windows")]
pub use os::windows_overlay::OverlayInjection;
#[cfg(target_os = "macos")]
pub use os::macos_overlay::OverlayInjection;

/// The target's loaded-image paths, for module-marker detection.
///
/// macOS reads these out of dyld's `dyld_all_image_infos` in the target rather
/// than `/proc` (Linux) or a Toolhelp snapshot (Windows).  Empty when the
/// target is gone or the list cannot be read.
#[cfg(target_os = "macos")]
pub fn module_paths(pid: i32) -> Vec<String> {
  os::macos::dyld_all_image_infos::module_paths(pid)
}

pub struct InjectionManager;

/// Layout of everything the injection placed inside the target, so the host can
/// exclude it from memory scans (never let the scanner self-scan the probe).
#[derive(Debug, Clone, Copy)]
pub struct InjectionLayout {
  /// `SharedMem` base in the target (raw SHM allocation + 8: low-byte trick).
  pub shm_addr: u64,
  /// Probe library mapping base (anonymous RWX, contiguous PT_LOAD span).
  pub lib_base: u64,
  /// Probe library mapping size in bytes.
  pub lib_size: usize,
  /// Raw anonymous RW SHM allocation base (8 bytes before `shm_addr`).
  pub shm_base: u64,
  /// Raw SHM allocation size in bytes (page-rounded SHM_SIZE + 8 padding).
  pub shm_size: usize,
  /// Host-side dup'd memfd fd backing the SHM (pidfd_getfd while attached).
  /// The host mmaps this MAP_SHARED to reach the same pages as the target.
  pub shm_fd: i32,
  /// Whether the bulk-I/O service thread was confirmed spawned, verified by
  /// reading `IO_THREAD_SPAWNED` back from the target after the init shellcode
  /// ran.  `false` means the shellcode completed but its raw-clone children
  /// never executed — the signature of a target stopped (e.g. a `SIGSTOP`
  /// group-stop) between `clone` and the children's first instruction.  The
  /// caller must treat that as a hard failure, not a retry: every retry would
  /// leave two more permanently stopped threads in the target.
  ///
  /// `true` also covers paths where no service thread was requested or no
  /// verification is possible, so a `false` always means "verified missing".
  pub service_spawned: bool,
}

impl InjectionManager {
  /// Inject a shared library (.so/.dylib/.dll) into a running process.
  ///
  /// On Windows: uses VirtualAllocEx + WriteProcessMemory + CreateRemoteThread
  /// calling LoadLibraryA.
  ///
  /// On Linux: uses ptrace to hijack a thread and call dlopen.
  ///
  /// On macOS: uses task_for_pid + mach_vm to allocate/write and create a
  /// thread calling dlopen.
  #[cfg(target_os = "windows")]
  pub fn inject(pid: u32, library_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    self::os::windows::inject_dll(pid, library_path)
  }

  #[cfg(target_os = "linux")]
  pub fn inject(pid: i32, library_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    self::os::linux::inject_so(pid, library_path)
  }

  /// Inject via manual mapping + shellcode init.  Works in Wine/Proton processes
  /// where all threads lack glibc TLS (no C function calls in the target).
  /// Returns the injected footprint layout (SHM address + probe/SHM spans).
  /// `shm_size` is the shared-memory region size the target must allocate
  /// (the host's `SharedMem::SHM_SIZE` — single source of truth).
  #[cfg(target_os = "linux")]
  pub fn inject_manual_map(pid: i32, shm_size: usize, library_path_64: &str, library_path_32: &str) -> Result<InjectionLayout, Box<dyn std::error::Error>> {
    let bytes_64 = std::fs::read(library_path_64)
      .map_err(|e| format!("Failed to read {}: {}", library_path_64, e))?;
    let bytes_32 = std::fs::read(library_path_32)
      .map_err(|e| format!("Failed to read {}: {}", library_path_32, e))?;
    self::os::linux::manual_map_and_init(pid, shm_size, &bytes_64, &bytes_32)
  }

  /// Inject via manual mapping from pre-loaded bytes (no disk access).
  /// `library_bytes_64` is the x86_64 library, `library_bytes_32` is the i686 library.
  /// The correct variant is chosen based on the target process bitness.
  /// `shm_size` is the shared-memory region size the target must allocate
  /// (the host's `SharedMem::SHM_SIZE` — single source of truth).
  #[cfg(target_os = "linux")]
  pub fn inject_manual_map_bytes(pid: i32, shm_size: usize, library_bytes_64: &[u8], library_bytes_32: &[u8]) -> Result<InjectionLayout, Box<dyn std::error::Error>> {
    self::os::linux::manual_map_and_init(pid, shm_size, library_bytes_64, library_bytes_32)
  }

  /// Whether `pid` has finished starting far enough to host a manually mapped
  /// probe: its C library and loader are mapped, so the syscall gadgets the
  /// injection hijacks exist.
  ///
  /// Side-effect free — it reads `/proc` and nothing else, attaches to nothing
  /// and writes nothing — so the retry policy can ask it repeatedly.  A target
  /// that is gone (or already a zombie) is a plain error, not [`NotReady`]:
  /// retrying cannot bring it back, and the caller should report why it died.
  #[cfg(target_os = "linux")]
  pub fn target_ready(pid: i32) -> Result<(), Box<dyn std::error::Error>> {
    self::os::linux::target_ready(pid)
  }

  #[cfg(target_os = "macos")]
  pub fn inject(pid: i32, library_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    self::os::macos::inject_dylib(pid, library_path)
  }

  /// Manually map a library into a target process without using the OS loader.
  ///
  /// On Windows: parses PE headers, maps sections, processes relocations
  /// and imports, calls DllMain.
  ///
  /// On Linux: parses ELF headers, maps PT_LOAD segments, processes
  /// relocations, calls init functions.
  ///
  /// On macOS there is deliberately no manual map: the system loader is always
  /// present and correct, and reproducing dyld's rebase/bind/ObjC-runtime work
  /// by hand is how a library loads and then crashes on its first message send.
  /// Use [`InjectionManager::load_overlay`] there, which asks the target's own
  /// `dlopen` to map the image.  This entry point still exists so the API is
  /// uniform across platforms, and returns an error on macOS.
  #[cfg(target_os = "windows")]
  pub fn manual_map(pid: u32, library_bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    self::os::windows::manual_map(pid, library_bytes)
  }

  #[cfg(target_os = "linux")]
  pub fn manual_map(pid: i32, library_bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    self::os::linux::manual_map(pid, library_bytes)
  }

  #[cfg(target_os = "macos")]
  pub fn manual_map(pid: i32, library_bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    self::os::macos::manual_map(pid, library_bytes)
  }

  /// Map the overlay into `pid` and give it the target's frame loop.
  ///
  /// More than [`manual_map`](Self::manual_map) because a manually mapped
  /// library gets no help from the loader: it has to be told where the
  /// shared-memory region is, and its `glXSwapBuffers` only becomes the
  /// present path if the target's GOT slots are pointed at it.  Returns what it
  /// changed so the change can be undone — see
  /// [`unhook_overlay`](Self::unhook_overlay).
  ///
  /// `shm_base` is the `SharedMem` allocation inside the target, which the probe
  /// already uses.  It must be the *target's* address for that region, not the
  /// host's: the two are the same memfd mapped at different virtual addresses,
  /// and the overlay dereferences whatever it is handed in the target's address
  /// space.
  ///
  /// Two images are handed in rather than one, and the injector maps whichever
  /// matches the target's bitness.  An x86-64 injector cannot map a 32-bit
  /// Wine/Proton target with the host-sized build, so both have to travel with the
  /// call; the unused one is simply never read.
  #[cfg(target_os = "linux")]
  pub fn manual_map_overlay(pid: i32, library_bytes: &[u8], library_bytes_32: &[u8], shm_base: u64) -> Result<OverlayInjection, Box<dyn std::error::Error>> {
    self::os::linux::manual_map_overlay(pid, library_bytes, library_bytes_32, shm_base)
  }

  /// Take the overlay back out: tell it to stop, then give the target its own
  /// present calls back.
  ///
  /// `injection` is what [`manual_map_overlay`](Self::manual_map_overlay)
  /// returned, so a host that wants to deinject has to have kept it.  The
  /// overlay's image is left mapped: there is no safe way to unmap a library the
  /// target's threads may still be executing inside, and the cost of leaving it
  /// is a few hundred kilobytes in a process that is still running.  What is
  /// undone is the redirection, which is the part that changes behaviour.
  #[cfg(target_os = "linux")]
  pub fn unhook_overlay(pid: i32, injection: &OverlayInjection) -> Result<(), Box<dyn std::error::Error>> {
    self::os::linux::stop_overlay(pid, injection)
  }

  /// Map the overlay into a Windows target and give it the target's frame loop.
  ///
  /// The Windows counterpart of the Linux method above.  It manual-maps the
  /// image, repoints every IAT slot bound to `gdi32!SwapBuffers` or
  /// `opengl32!wglSwapBuffers` at the overlay's same-named export, and runs the
  /// exported entry on a thread of its own.  Returns what it changed so the
  /// change can be undone — see [`unhook_overlay`](Self::unhook_overlay).
  ///
  /// `shm_base` is the `SharedMem` allocation inside the target, which the probe
  /// already uses.  It must be the *target's* address for that region.
  #[cfg(target_os = "windows")]
  pub fn manual_map_overlay(pid: u32, library_bytes: &[u8], shm_base: u64) -> Result<OverlayInjection, Box<dyn std::error::Error>> {
    self::os::windows_overlay::manual_map_overlay(pid, library_bytes, shm_base)
  }

  /// Take the overlay back out of a Windows target: restore the present imports,
  /// wait for any frame in progress, then tell the overlay to stop.
  ///
  /// `injection` is what [`manual_map_overlay`](Self::manual_map_overlay)
  /// returned.  As on Linux the image is left mapped: there is no safe way to
  /// unmap a library the target's threads may still be executing inside.
  #[cfg(target_os = "windows")]
  pub fn unhook_overlay(pid: u32, injection: &OverlayInjection) -> Result<(), Box<dyn std::error::Error>> {
    self::os::windows_overlay::stop_overlay(pid, injection)
  }

  #[cfg(target_os = "macos")]
  pub fn load_overlay(pid: i32, library_bytes: &[u8], shm_base: u64) -> Result<OverlayInjection, Box<dyn std::error::Error>> {
    self::os::macos_overlay::load_overlay(pid, library_bytes, shm_base)
  }

  #[cfg(target_os = "macos")]
  pub fn unhook_overlay(pid: i32, injection: &OverlayInjection) -> Result<(), Box<dyn std::error::Error>> {
    self::os::macos_overlay::stop_overlay(pid, injection)
  }

  #[cfg(target_os = "windows")]
  pub fn hide_file(path: &str) -> Result<bool, Box<dyn std::error::Error>> {
    self::os::windows::hide_file(path)
  }

  #[cfg(target_os = "windows")]
  pub fn remove_hidden_file(path: &str) -> Result<bool, Box<dyn std::error::Error>> {
    self::os::windows::remove_hidden_file(path)
  }
}
