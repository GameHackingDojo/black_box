use crate::log_mm;
use nix::sys::uio;
use nix::unistd::Pid;
use rustix::mm::{MapFlags, ProtFlags};

const MAP_ANONYMOUS: i32 = 0x20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, strum_macros::EnumIter, parse_display::Display)]
pub enum MapsGroup {
  All,
  Free,
  Used,
}

#[derive(Debug, Clone, Eq, PartialEq, Default)]
pub struct MemoryMap {
  pub address: (usize, usize),
  pub perms: String,
  pub offset: usize,
  pub dev: String,
  pub inode: usize,
  pub pathname: Option<String>,
  pub flags: i32, // Stores mmap flags as a bitmask
  pub mapped: bool,
}

impl MemoryMap {
  pub fn new(address: (usize, usize), perms: impl AsRef<str>, offset: usize, dev: impl AsRef<str>, inode: usize, pathname: Option<String>, flags: i32, mapped: bool) -> Self {
    MemoryMap {
      address,
      perms: perms.as_ref().to_string(),
      offset,
      dev: dev.as_ref().to_string(),
      inode,
      pathname,
      flags,
      mapped,
    }
  }

  pub fn size(&self) -> usize { self.address.0.abs_diff(self.address.1) }

  pub fn parse_line(line: impl AsRef<str>) -> Result<MemoryMap, String> {
    let line = line.as_ref();
    let parts: Vec<&str> = line.split_whitespace().collect();

    if parts.len() < 5 {
      return Err(format!("Malformed line {}", line));
    }

    // Parse the address range (start-end)
    let address_range: Vec<&str> = parts[0].split('-').collect();
    let start = usize::from_str_radix(address_range[0], 16).unwrap_or(0);
    let end = usize::from_str_radix(address_range[1], 16).unwrap_or(0);
    let address = (start, end);

    // Parse the permissions (perms)
    let perms = parts[1].to_string();

    // Parse the offset
    let offset = usize::from_str_radix(parts[2], 16).unwrap_or(0);

    // Parse the device (dev)
    let dev = parts[3].to_string();

    // Parse the inode
    let inode = parts[4].parse::<usize>().unwrap_or(0);

    // Parse the pathname (if any)
    let pathname = if parts.len() > 5 { Some(parts[5..].join(" ")) } else { None };

    // Initialize flags
    let mut flags = 0;

    // Map permissions (perms)
    if perms.contains('r') {
      flags |= ProtFlags::READ.bits() as i32;
    }
    if perms.contains('w') {
      flags |= ProtFlags::WRITE.bits() as i32;
    }
    if perms.contains('x') {
      flags |= ProtFlags::EXEC.bits() as i32;
    }

    // Map shared/private (based on 'p' or 's' in perms)
    if perms.contains('p') {
      flags |= MapFlags::PRIVATE.bits() as i32;
    } else if perms.contains('s') {
      flags |= MapFlags::SHARED.bits() as i32;
    }

    // Map anonymous (check for absence of a pathname)
    if pathname.is_none() {
      flags |= MAP_ANONYMOUS;
    }

    // Create a new MemoryMap struct with the appropriate flag
    let mmap = MemoryMap::new(address, perms, offset, dev, inode, pathname, flags, true);
    Ok(mmap)
  }

  // Helper method to check if the region is readable
  pub fn is_readable(&self) -> bool { self.flags & ProtFlags::READ.bits() as i32 != 0 }

  // Helper method to check if the region is writable
  pub fn is_writable(&self) -> bool { self.flags & ProtFlags::WRITE.bits() as i32 != 0 }

  // Helper method to check if the region is executable
  pub fn is_executable(&self) -> bool { self.flags & ProtFlags::EXEC.bits() as i32 != 0 }

  // Helper method to check if the region is shared
  pub fn is_shared(&self) -> bool { self.flags & MapFlags::SHARED.bits() as i32 != 0 }

  // Helper method to check if the region is private
  pub fn is_private(&self) -> bool { self.flags & MapFlags::PRIVATE.bits() as i32 != 0 }

  // Helper method to check if the region is anonymous (not backed by a file)
  pub fn is_anonymous(&self) -> bool { self.flags & MAP_ANONYMOUS != 0 }

  // Helper method to check if the region is committed
  pub fn is_committed(&self) -> bool { !(self.is_readable() && self.is_writable() && self.is_executable()) }
}

fn pid2nix(pid: i32) -> nix::unistd::Pid { nix::unistd::Pid::from_raw(pid) }

/// Check if the process is alive and in ptrace‑stop (state `'t'`).
fn process_is_traced_stopped(pid: i32) -> bool {
  match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
    Ok(stat) => stat.rfind(')').is_some_and(|end| {
      stat.as_bytes().get(end + 1) == Some(&b' ') && stat.as_bytes().get(end + 2) == Some(&b't')
    }),
    Err(_) => false,
  }
}

fn get_regs(pid: i32) -> Result<nix::libc::user_regs_struct, Box<dyn std::error::Error>> {
  Ok(nix::sys::ptrace::getregs(pid2nix(pid))?)
}

fn set_regs(pid: i32, regs: nix::libc::user_regs_struct) -> Result<(), Box<dyn std::error::Error>> {
  Ok(nix::sys::ptrace::setregs(pid2nix(pid), regs)?)
}

fn read_word(pid: i32, addr: usize) -> Result<u64, Box<dyn std::error::Error>> {
  let val = nix::sys::ptrace::read(pid2nix(pid), addr as *mut std::ffi::c_void)?;
  Ok(val as u64)
}

fn write_word(pid: i32, addr: usize, data: u64) -> Result<(), Box<dyn std::error::Error>> {
  nix::sys::ptrace::write(pid2nix(pid), addr as *mut std::ffi::c_void, data as i64)?;
  Ok(())
}

fn wait_for_stop(pid: i32) -> Result<(), Box<dyn std::error::Error>> {
  let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
  let mut status: i32 = 0;
  loop {
    let ret = unsafe { nix::libc::waitpid(pid, &mut status, nix::libc::WUNTRACED | nix::libc::WNOHANG) };
    if ret > 0 {
      if !nix::libc::WIFSTOPPED(status) {
        return Err(format!("expected stop, got status={status:#x}").into());
      }
      return Ok(());
    }
    if ret == 0 {
      if std::time::Instant::now() > deadline {
        return Err("wait_for_stop timed out".into());
      }
      std::thread::sleep(std::time::Duration::from_millis(5));
      continue;
    }
    return Err(std::io::Error::last_os_error().into());
  }
}

fn wait_for_trap_stop(pid: i32) -> Result<(), Box<dyn std::error::Error>> {
  let timeout = std::time::Duration::from_secs(3);
  let start = std::time::Instant::now();
  loop {
    let mut status: i32 = 0;
    let ret = unsafe { nix::libc::waitpid(pid, &mut status, nix::libc::WUNTRACED | nix::libc::WNOHANG) };
    if ret < 0 {
      return Err(std::io::Error::last_os_error().into());
    }
    if ret == 0 {
      if start.elapsed() > timeout {
        unsafe { nix::libc::kill(pid, nix::libc::SIGSTOP); }
        let _ = wait_for_stop(pid);
        return Err("timed out waiting for SIGTRAP from shellcode".into());
      }
      std::thread::sleep(std::time::Duration::from_millis(5));
      continue;
    }

    if nix::libc::WIFEXITED(status) {
      return Err(format!("process exited (code {}) during shellcode execution", nix::libc::WEXITSTATUS(status)).into());
    }
    if nix::libc::WIFSIGNALED(status) {
      return Err(format!("process killed by signal {} during shellcode execution", nix::libc::WTERMSIG(status)).into());
    }
    if !nix::libc::WIFSTOPPED(status) {
      return Err(format!("expected SIGTRAP stop, got status={status:#x}").into());
    }

    let stop_sig = nix::libc::WSTOPSIG(status);
    let regs_at_stop = get_regs(pid);
    if let Ok(ref r) = regs_at_stop {
      log_mm!("[wait_for_trap_stop] pid={} stop_sig={} rip={:#x} rax={:#x}", pid, stop_sig, r.rip, r.rax);
    }
    if let Ok(siginfo) = nix::sys::ptrace::getsiginfo(pid2nix(pid)) {
      log_mm!("[wait_for_trap_stop] pid={} si_signo={} si_code={:#x}", pid, siginfo.si_signo, siginfo.si_code);
    }

    if stop_sig == nix::libc::SIGTRAP {
      log_mm!("[wait_for_trap_stop] pid={} — ACCEPTED as int3 breakpoint", pid);
      return Ok(());
    }

    log_mm!("[wait_for_trap_stop] pid={} — unexpected signal, re-delivering and waiting again", pid);
    let sig = nix::sys::signal::Signal::try_from(stop_sig)?;
    nix::sys::ptrace::cont(pid2nix(pid), Some(sig))?;
  }
}

/// Find an executable address in the target process to use as a landing pad
/// for syscall injection.  Scans `/proc/pid/maps` for a page with execute
/// permission and returns an offset near the end of that page (less likely to
/// clobber critical code).
fn find_executable_addr(pid: i32) -> Option<usize> {
  let maps = std::fs::read_to_string(format!("/proc/{pid}/maps")).ok()?;
  for line in maps.lines() {
    let mut parts = line.split_whitespace();
    let range = parts.next()?;
    let perms = parts.next()?;
    if perms.contains('x') {
      let addrs: Vec<&str> = range.split('-').collect();
      let start = usize::from_str_radix(addrs[0], 16).ok()?;
      let end = usize::from_str_radix(addrs[1], 16).ok()?;
      // Use the last 16 bytes of the page (or the whole page if < 16 bytes).
      let page_sz = 0x1000;
      let base = start.next_multiple_of(page_sz);
      let offset = page_sz - 16; // 0xFF0
      if base + offset < end {
        return Some(base + offset);
      }
      // If the page is smaller than 0x1000, use the end-16.
      if end > 16 {
        return Some(end - 16);
      }
    }
  }
  None
}

/// Test that shellcode execution + PTRACE_SETREGS work by running
/// `mov eax, 0x42; int3` and verifying RAX == 0x42 at the SIGTRAP.
/// Returns Ok(()) if the test passes.
fn test_simple_shellcode(pid: i32) -> Result<(), Box<dyn std::error::Error>> {
  log_mm!("[test_simple_shellcode] pid={} — testing basic shellcode execution", pid);
  let saved = get_regs(pid)?;
  let landing = find_executable_addr(pid).ok_or("no executable page found")?;
  let original = read_word(pid, landing)?;
  log_mm!("[test_simple_shellcode] pid={} landing={:#x} original={:#x}", pid, landing, original);

  // Shellcode: mov eax, 0x42; int3  (b8 42 00 00 00 cc, 6 bytes)
  // Preserve upper 2 bytes (bytes 6-7) of the word.
  let shellcode_word = (original & 0xFFFF000000000000u64) | 0xcc00000042b8u64;
  write_word(pid, landing, shellcode_word)?;
  log_mm!("[test_simple_shellcode] pid={} wrote shellcode word={:#018x}", pid, shellcode_word);

  let written = read_word(pid, landing)?;
  let bytes = written.to_le_bytes();
  log_mm!("[test_simple_shellcode] pid={} readback: [{:#04x} {:#04x} {:#04x} {:#04x} {:#04x} {:#04x} {:#04x} {:#04x}]",
            pid, bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]);

  // Set RAX to 0 (distinct from 0x42 so we can detect if shellcode ran).
  let mut test_regs = saved;
  test_regs.rax = 0;
  test_regs.rip = landing as u64;
  set_regs(pid, test_regs)?;

  nix::sys::ptrace::cont(pid2nix(pid), None)?;
  wait_for_trap_stop(pid)?;

  let result = get_regs(pid)?;
  log_mm!("[test_simple_shellcode] pid={} result rax={:#x} expected={:#x}", pid, result.rax, 0x42u64);

  // Restore original state.
  write_word(pid, landing, original)?;
  set_regs(pid, saved)?;

  if result.rax == 0x42 {
    log_mm!("[test_simple_shellcode] pid={} — PASSED", pid);
    Ok(())
  } else {
    log_mm!("[test_simple_shellcode] pid={} — FAILED (rax={:#x}, expected 0x42)", pid, result.rax);
    Err(format!("shellcode test failed: rax={:#x}, expected 0x42", result.rax).into())
  }
}

/// Find the address of libc's `mmap` function in the target process.
/// Uses the fact that our process and the target share the same libc.
fn find_target_mmap(pid: i32) -> Option<u64> {
  unsafe extern "C" {
    fn mmap();
  }
  let our_mmap = mmap as *const () as u64;
  let our_pid = std::process::id() as i32;
  let our_libc_base = find_libc_base(our_pid)?;
  let target_libc_base = find_libc_base(pid)?;
  Some(target_libc_base + (our_mmap - our_libc_base))
}

/// Find the base address of libc for a given PID by parsing /proc/pid/maps.
fn find_libc_base(pid: i32) -> Option<u64> {
  let maps = match maps(pid, MapsGroup::Used) {
    Ok(m) => m,
    Err(_) => return None,
  };
  for entry in &maps {
    if let Some(ref path) = entry.pathname {
      if path.contains("libc.so") || path.contains("libc-") {
        return Some(entry.address.0 as u64);
      }
    }
  }
  None
}

fn inject_syscall(pid: i32, regs: nix::libc::user_regs_struct) -> Result<nix::libc::user_regs_struct, Box<dyn std::error::Error>> {
  let is_ia32 = regs.cs == 0x23u64;
  let original_rip = regs.rip as usize;

  log_mm!("[inject_syscall] pid={} original_rip={:#x} is_ia32={}", pid, original_rip, is_ia32);

  let landing_pad = find_executable_addr(pid)
    .ok_or_else(|| format!("no executable page found for pid={pid}"))?;

  if is_ia32 {
    // ia32: use int 0x80; int3 (3 bytes) — not intercepted by Wine.
    let landing_original = read_word(pid, landing_pad)?;
    let shellcode_word = (landing_original & !0xFFFFFFu64) | 0xcc80cdu64;
    write_word(pid, landing_pad, shellcode_word)?;
    let mut inject_regs = regs;
    inject_regs.rip = landing_pad as u64;
    set_regs(pid, inject_regs)?;
    nix::sys::ptrace::cont(pid2nix(pid), None)?;
    wait_for_trap_stop(pid)?;
    let result_regs = get_regs(pid)?;
    log_mm!("[inject_syscall] pid={} ia32 result_rax={:#x}", pid, result_regs.rax);
    write_word(pid, landing_pad, landing_original)?;
    let mut final_regs = result_regs;
    final_regs.rip = original_rip as u64;
    set_regs(pid, final_regs)?;
    return Ok(result_regs);
  }

  // x86-64: call libc's mmap function directly to avoid Wine's seccomp
  // interception of raw `syscall` in Wine PE mappings.
  let mmap_addr = find_target_mmap(pid)
    .ok_or_else(|| "cannot find libc mmap address in target process".to_string())?;
  log_mm!("[inject_syscall] pid={} target mmap at {:#x}", pid, mmap_addr);

  // Save 16 bytes (2 words) of the landing pad.
  let orig_word0 = read_word(pid, landing_pad)?;
  let orig_word1 = read_word(pid, landing_pad + 8)?;

  // Shellcode (16 bytes):
  //   mov rcx, r10      ; 4c 89 d1  (3b) flags from syscall reg → calling-conv reg
  //   mov rax, mmap_addr; 48 b8 <8b>(10b) load mmap address
  //   call rax          ; ff d0     (2b)  call mmap(rdi, rsi, rdx, rcx, r8, r9)
  //   int3              ; cc        (1b)  trap
  let mut code = [0u8; 16];
  code[0..3].copy_from_slice(&[0x4c, 0x89, 0xd1]);  // mov rcx, r10
  code[3..5].copy_from_slice(&[0x48, 0xb8]);         // mov rax, imm64
  code[5..13].copy_from_slice(&mmap_addr.to_le_bytes());
  code[13..15].copy_from_slice(&[0xff, 0xd0]);        // call rax
  code[15] = 0xcc;                                     // int3

  write(pid, landing_pad, &code)?;

  // Read back and verify.
  let v0 = read_word(pid, landing_pad)?;
  let v1 = read_word(pid, landing_pad + 8)?;
  log_mm!("[inject_syscall] pid={} shellcode readback: w0={:#018x} w1={:#018x}", pid, v0, v1);

  // Redirect RIP to landing pad.
  let mut inject_regs = regs;
  inject_regs.rip = landing_pad as u64;
  set_regs(pid, inject_regs)?;

  log_mm!("[inject_syscall] pid={} — PTRACE_CONT to execute shellcode", pid);
  nix::sys::ptrace::cont(pid2nix(pid), None)?;
  wait_for_trap_stop(pid)?;

  let result_regs = get_regs(pid)?;
  log_mm!("[inject_syscall] pid={} result_rax={:#x}", pid, result_regs.rax);

  // Restore landing pad and original RIP.
  write_word(pid, landing_pad, orig_word0)?;
  write_word(pid, landing_pad + 8, orig_word1)?;
  let mut final_regs = result_regs;
  final_regs.rip = original_rip as u64;
  set_regs(pid, final_regs)?;

  Ok(result_regs)
}

/// Set up registers for an mmap syscall in either x86-64 or ia32 compat mode.
fn setup_mmap_regs(regs: &mut nix::libc::user_regs_struct, cs: u64, addr: u64, size: u64, prot: u64, flags: u64, fd: u64, offset: u64) {
  if cs == 0x23 {
    // ia32 compat via int 0x80: args go in ebx, ecx, edx, esi, edi, ebp
    regs.rax = 192;
    regs.rbx = addr;
    regs.rcx = size;
    regs.rdx = prot;
    regs.rsi = flags;
    regs.rdi = fd;
    regs.rbp = offset;
  } else {
    // x86-64 via syscall: args go in rdi, rsi, rdx, r10, r8, r9
    regs.rax = 9;
    regs.rdi = addr;
    regs.rsi = size;
    regs.rdx = prot;
    regs.r10 = flags;
    regs.r8 = fd;
    regs.r9 = offset;
  }
}

/// Set up registers for a munmap syscall in either x86-64 or ia32 compat mode.
fn setup_munmap_regs(regs: &mut nix::libc::user_regs_struct, cs: u64, addr: u64, size: u64) {
  if cs == 0x23 {
    regs.rax = 91;
    regs.rbx = addr;
    regs.rcx = size;
  } else {
    regs.rax = 11;
    regs.rdi = addr;
    regs.rsi = size;
  }
}

/// Allocate `size` bytes of RWX memory in the target process.
///
/// Attaches with ptrace, injects an `mmap` syscall, restores original state,
/// and detaches. The target process is not permanently modified.
pub fn allocate(pid: i32, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
  let nix_pid = pid2nix(pid);

  nix::sys::ptrace::attach(nix_pid)?;
  wait_for_stop(pid)?;

  if let Err(e) = nix::sys::ptrace::setoptions(nix_pid, nix::sys::ptrace::Options::PTRACE_O_TRACESYSGOOD) {
    log_mm!("[mm::allocate] PTRACE_O_TRACESYSGOOD setoptions FAILED: {e}");
    nix::sys::ptrace::detach(nix_pid, None).ok();
    return Err(e.into());
  }

  let saved_regs = get_regs(pid)?;

  let mut mmap_regs = saved_regs;
  setup_mmap_regs(&mut mmap_regs, saved_regs.cs, 0, size as u64, 7, 0x22, !0, 0);

  let result_regs = match inject_syscall(pid, mmap_regs) {
    Ok(r) => r,
    Err(e) => {
      let _ = set_regs(pid, saved_regs);
      let _ = nix::sys::ptrace::detach(nix_pid, None);
      return Err(e);
    }
  };
  let result = result_regs.rax;

  set_regs(pid, saved_regs)?;
  nix::sys::ptrace::detach(nix_pid, None)?;

  if (result as i64) < 0 {
    Err(format!("mmap(size={}) failed", size).into())
  } else {
    Ok(result)
  }
}

/// Free memory previously allocated by [`allocate`].
///
/// Attaches with ptrace, injects a `munmap` syscall, restores state, detaches.
pub fn deallocate(pid: i32, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
  let nix_pid = pid2nix(pid);

  nix::sys::ptrace::attach(nix_pid)?;
  wait_for_stop(pid)?;

  if let Err(e) = nix::sys::ptrace::setoptions(nix_pid, nix::sys::ptrace::Options::PTRACE_O_TRACESYSGOOD) {
    log_mm!("[mm::deallocate] PTRACE_O_TRACESYSGOOD setoptions FAILED: {e}");
    nix::sys::ptrace::detach(nix_pid, None).ok();
    return Err(e.into());
  }

  let saved_regs = get_regs(pid)?;

  let mut munmap_regs = saved_regs;
  setup_munmap_regs(&mut munmap_regs, saved_regs.cs, address, size as u64);

  let result_regs = match inject_syscall(pid, munmap_regs) {
    Ok(r) => r,
    Err(e) => {
      let _ = set_regs(pid, saved_regs);
      let _ = nix::sys::ptrace::detach(nix_pid, None);
      return Err(e);
    }
  };
  let result = result_regs.rax;

  set_regs(pid, saved_regs)?;
  nix::sys::ptrace::detach(nix_pid, None)?;

  if result != 0 {
    Err(format!("munmap(addr=0x{address:x}, size={size}) failed with {}", result as i64).into())
  } else {
    Ok(())
  }
}

/// Allocate memory in a process that is already paused in a ptrace‑stop.
///
/// Internal API used by debugger layers that already hold a ptrace attachment.
/// The process must be in a ptrace‑stop (`/proc/pid/stat` state `'t'`).
///
/// If `hint_addr` is `Some(addr)`, the kernel is asked to place the mapping
/// near `addr` (non‑`MAP_FIXED` hint).  The hint is advisory — the kernel may
/// still place the allocation elsewhere.
pub fn allocate_paused(pid: i32, size: usize, hint_addr: Option<u64>) -> Result<u64, Box<dyn std::error::Error>> {
  if !process_is_traced_stopped(pid) {
    log_mm!("[mm::allocate_paused] FAIL: process {} is NOT in ptrace-stop", pid);
    return Err("process is not in ptrace-stop".into());
  }
  log_mm!("[mm::allocate_paused] pid={} size={} hint={:?} — proceeding with get_regs", pid, size, hint_addr);

  // DIAGNOSTIC: test basic shellcode execution before mmap.
  match test_simple_shellcode(pid) {
    Ok(_) => log_mm!("[mm::allocate_paused] basic shellcode test PASSED"),
    Err(e) => log_mm!("[mm::allocate_paused] basic shellcode test FAILED: {e}"),
  }

  let saved_regs = get_regs(pid)?;

  let mut mmap_regs = saved_regs;
  setup_mmap_regs(&mut mmap_regs, saved_regs.cs, hint_addr.unwrap_or(0), size as u64, 7, 0x22, !0, 0);

  let result_regs = match inject_syscall(pid, mmap_regs) {
    Ok(r) => r,
    Err(e) => {
      log_mm!("[mm::allocate_paused] inject_syscall failed: {e}");
      return Err(e);
    }
  };
  let result = result_regs.rax;

  set_regs(pid, saved_regs)?;

  if (result as i64) < 0 {
    log_mm!("[mm::allocate_paused] mmap returned {:#x} (error)", result);
    Err(format!("mmap(size={}) failed with {:#x}", size, result).into())
  } else if (result & 0xFFF) != 0 || result < 0x10000 {
    log_mm!("[mm::allocate_paused] mmap returned invalid address {:#x} (not page-aligned or below mmap_min_addr)", result);
    Err(format!("mmap(size={}) returned invalid address {:#x}", size, result).into())
  } else {
    log_mm!("[mm::allocate_paused] success: {:#x}", result);
    Ok(result)
  }
}

/// Allocate memory near a target address in a process that is already paused in a ptrace‑stop.
///
/// Scans free memory regions from `/proc/pid/maps` and tries to place the allocation
/// within ±2 GB of `target_addr` so that a near (5‑byte) jmp can reach it.
/// Falls back to [`allocate_paused`] if no suitable free region is found.
pub fn allocate_near(pid: i32, target_addr: u64, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
  if !process_is_traced_stopped(pid) {
    return allocate_paused(pid, size as usize, Some(target_addr));
  }

  let free_regions = maps(pid, MapsGroup::Free)?;
  let min: u64 = target_addr.saturating_sub(0x7FFF_FFFF);
  let max: u64 = target_addr.saturating_add(0x8000_0000);
  let size = size as u64;

  for region in &free_regions {
    let (start, end) = region.address;
    let start = start as u64;
    let end = end as u64;
    if end - start < size { continue; }
    if end <= min || start >= max { continue; }

    let sub_start = start.max(min);
    let sub_end = end.min(max);
    if sub_end <= sub_start || sub_end - sub_start < size { continue; }

    let mut alloc_addr = sub_end.saturating_sub(size);
    alloc_addr = alloc_addr & !0xFFF;
    if alloc_addr < sub_start {
      alloc_addr = sub_start.next_multiple_of(0x1000);
    }
    if alloc_addr + size > sub_end { continue; }

    let saved_regs = get_regs(pid)?;
    let mut mmap_regs = saved_regs;
    setup_mmap_regs(&mut mmap_regs, saved_regs.cs, alloc_addr, size, 7, 0x100022, !0, 0);

    let result_regs = match inject_syscall(pid, mmap_regs) {
      Ok(r) => r,
      Err(_) => {
        continue;
      }
    };
    let result = result_regs.rax;

    if (result as i64) >= 0 {
      let addr = result as u64;
      if (addr & 0xFFF) == 0 && addr >= 0x10000 {
        set_regs(pid, saved_regs)?;
        return Ok(addr);
      }
      log_mm!("[mm::allocate_near] invalid address {:#x} from inject_syscall, trying next region", addr);
    }
  }

  allocate_paused(pid, size as usize, Some(target_addr))
}

/// Try to allocate memory near a target address; returns `None` if no
/// suitable free region is found within ±2 GB (rather than falling back to
/// a kernel-chosen address).
pub fn try_allocate_near(pid: i32, target_addr: u64, size: usize) -> Option<u64> {
  if !process_is_traced_stopped(pid) {
    log_mm!("[mm::try_allocate_near] process {} not in ptrace-stop, returning None", pid);
    return None;
  }

  log_mm!("[mm::try_allocate_near] pid={} target={:#x} size={}", pid, target_addr, size);

  let free_regions = maps(pid, MapsGroup::Free).ok()?;
  let min: u64 = target_addr.saturating_sub(0x7FFF_FFFF);
  let max: u64 = target_addr.saturating_add(0x8000_0000);
  let size = size as u64;

  for region in &free_regions {
    let (start, end) = region.address;
    let start = start as u64;
    let end = end as u64;
    if end - start < size { continue; }
    if end <= min || start >= max { continue; }

    let sub_start = start.max(min);
    let sub_end = end.min(max);
    if sub_end <= sub_start || sub_end - sub_start < size { continue; }

    let mut alloc_addr = sub_end.saturating_sub(size);
    alloc_addr = alloc_addr & !0xFFF;
    if alloc_addr < sub_start {
      alloc_addr = sub_start.next_multiple_of(0x1000);
    }
    if alloc_addr + size > sub_end { continue; }

    let saved_regs = get_regs(pid).ok()?;
    let mut mmap_regs = saved_regs;
    setup_mmap_regs(&mut mmap_regs, saved_regs.cs, alloc_addr, size, 7, 0x100022, !0, 0);

    let result_regs = match inject_syscall(pid, mmap_regs) {
      Ok(r) => r,
      Err(_) => {
        continue;
      }
    };
    let result = result_regs.rax as i64;
    if result < 0 {
      let _ = set_regs(pid, saved_regs);
      continue;
    }
    let result = result as u64;
    // mmap must return a page-aligned address above the NULL-page guard.
    if (result & 0xFFF) != 0 || result < 0x10000 {
      log_mm!("[mm::try_allocate_near] invalid address {:#x} from inject_syscall (not page-aligned or below mmap_min_addr)", result);
      let _ = set_regs(pid, saved_regs);
      continue;
    }
    if set_regs(pid, saved_regs).is_err() {
      return None;
    }
    return Some(result);
  }
  None
}

/// Free memory in a process that is already paused in a ptrace‑stop.
pub fn deallocate_paused(pid: i32, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
  let saved_regs = get_regs(pid)?;

  let mut munmap_regs = saved_regs;
  setup_munmap_regs(&mut munmap_regs, saved_regs.cs, address, size as u64);

  let result_regs = match inject_syscall(pid, munmap_regs) {
    Ok(r) => r,
    Err(e) => {
      return Err(e);
    }
  };
  let result = result_regs.rax;

  set_regs(pid, saved_regs)?;

  if result != 0 { Err(format!("munmap(addr=0x{address:x}, size={size}) failed with {}", result as i64).into()) } else { Ok(()) }
}

fn maps_path(pid: i32) -> String { format!("/proc/{}/maps", pid) }

// pub fn read(pid: i32, address: usize, length: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
//   use std::io::{Read, Seek};

//   let mem_path = mem_path(pid);
//   let mut mem_file = std::fs::File::open(mem_path)?;
//   mem_file.seek(std::io::SeekFrom::Start(address as u64)).map_err(|e| format!("Failed to seek to address 0x{:X}: {}", address, e))?;

//   let mut bytes = vec![0u8; length];

//   mem_file.read_exact(&mut bytes).map_err(|e| format!("Failed to read {} bytes at 0x{:X}: {}", bytes.len(), address, e))?;
//   Ok(bytes)
// }

// pub fn write(pid: i32, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
//   use std::io::{Seek, SeekFrom, Write};

//   let mem_path = mem_path(pid);
//   let mut mem_file = std::fs::OpenOptions::new().write(true).open(mem_path)?;

//   mem_file.seek(SeekFrom::Start(address as u64)).map_err(|e| format!("Failed to seek to address 0x{:X}: {}", address, e))?;
//   mem_file.write_all(bytes).map_err(|e| format!("Failed to write {} bytes at 0x{:X}: {}", bytes.len(), address, e))?;

//   Ok(())
// }

/// using process_vm_readv
pub fn read(pid: i32, address: usize, length: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  // Local buffer where data will be copied into
  let mut bytes = vec![0u8; length];

  let mut local_iov = [std::io::IoSliceMut::new(&mut bytes)];

  // Remote memory region in target process
  let remote_iov = [uio::RemoteIoVec { base: address, len: length }];

  let n = uio::process_vm_readv(Pid::from_raw(pid), &mut local_iov, &remote_iov)?;

  // process_vm_readv with a single iovec either returns the full count or an
  // error, but never a partial count with success.  Defend against a short read
  // anyway: returning zero-filled bytes silently would make the caller scan
  // bogus zeros and hide real values.  Surface it instead.
  if n != length {
    return Err(format!(
      "short read pid={pid} @ {address:#x}: got {n} of {length} bytes"
    )
    .into());
  }

  Ok(bytes)
}

/// Read several discontiguous ranges with a single `process_vm_readv` call.
///
/// Returns one `Result` per input range, in the same order. If the batched
/// call fails (any range unmapped → the whole call errors), falls back to
/// per-range reads so one bad range does not drop the rest of the batch.
pub fn read_multi(pid: i32, ranges: &[(usize, usize)]) -> Vec<Result<Vec<u8>, Box<dyn std::error::Error>>> {
  if ranges.is_empty() {
    return Vec::new();
  }

  let mut buffers: Vec<Vec<u8>> = ranges.iter().map(|&(_, len)| vec![0u8; len]).collect();
  let mut failed: Vec<Option<Box<dyn std::error::Error>>> = (0..ranges.len()).map(|_| None).collect();
  fill_ranges(pid, ranges, &mut buffers, &mut failed, 0, ranges.len());

  buffers
    .into_iter()
    .zip(failed)
    .map(|(b, e)| match e {
      Some(e) => Err(e),
      None => Ok(b),
    })
    .collect()
}

/// Read `ranges[start..end]` into `buffers`, isolating bad addresses.
///
/// One `process_vm_readv` covers the whole span. When that fails, the span is
/// bisected until the failure is a single range — so a batch of hundreds of
/// good addresses containing one unmapped one costs `log2(n)` calls, not one
/// call per address. That matters for the rescan, whose inputs are exactly the
/// addresses that may have died since the scan: falling back to per-range reads
/// on any failure would make the batching pointless the moment a target's heap
/// churned.
fn fill_ranges(
  pid: i32,
  ranges: &[(usize, usize)],
  buffers: &mut [Vec<u8>],
  failed: &mut [Option<Box<dyn std::error::Error>>],
  start: usize,
  end: usize,
) {
  if start >= end {
    return;
  }
  let span = &ranges[start..end];
  let total_len: usize = span.iter().map(|&(_, len)| len).sum();
  let mut local_iovs: Vec<std::io::IoSliceMut> = buffers[start..end].iter_mut().map(|b| std::io::IoSliceMut::new(b)).collect();
  let remote_iovs: Vec<uio::RemoteIoVec> = span.iter().map(|&(base, len)| uio::RemoteIoVec { base, len }).collect();
  if let Ok(n) = uio::process_vm_readv(Pid::from_raw(pid), &mut local_iovs, &remote_iovs)
    && n == total_len
  {
    return;
  }
  if end - start == 1 {
    let (address, length) = ranges[start];
    match read(pid, address, length) {
      Ok(v) => buffers[start] = v,
      Err(e) => failed[start] = Some(e),
    }
    return;
  }
  let mid = start + (end - start) / 2;
  fill_ranges(pid, ranges, buffers, failed, start, mid);
  fill_ranges(pid, ranges, buffers, failed, mid, end);
}

/// Write arbitrary bytes via ptrace POKEDATA, iterating over each
/// 8‑byte aligned word that the target range spans.
///
/// Handles arbitrary address alignment and byte counts (including
/// misaligned ranges that cross an 8‑byte boundary such as 6 bytes
/// at address `0x…73`, which spans two words at `0x…70` and `0x…78`).
fn write_bytes_ptrace(pid: i32, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  let end = address + bytes.len();
  let mut addr = address;

  while addr < end {
    let aligned = addr & !7usize;
    let offset_in_word = addr - aligned;
    let n = (8 - offset_in_word).min(end - addr);

    if offset_in_word == 0 && n == 8 {
      // Full aligned word — write directly without a read first.
      let word_bytes: [u8; 8] = bytes[addr - address..][..8].try_into().unwrap();
      let word = u64::from_le_bytes(word_bytes);
      write_word(pid, aligned, word)?;
    } else {
      // Partial word — read-modify-write.
      let existing = read_word(pid, aligned)?;
      let mut buf = existing.to_le_bytes();
      let base = addr - address;
      for i in 0..n {
        buf[offset_in_word + i] = bytes[base + i];
      }
      let new_word = u64::from_le_bytes(buf);
      if new_word != existing {
        write_word(pid, aligned, new_word)?;
      }
    }

    addr += n;
  }

  Ok(())
}

/// Read arbitrary bytes via ptrace PEEKDATA, iterating over each 8‑byte
/// aligned word the target range spans. Handles arbitrary address alignment
/// and byte counts.
///
/// Counterpart to `write_bytes_ptrace` and the internal backend's in‑stop
/// reader: it works on a stopped tracee and can reach regions that
/// `process_vm_readv` rejects (e.g. top‑of‑32‑bit‑space in Wine), so it is
/// the fallback used in Internal mode. The caller must be (or become) the
/// ptrace tracer and the tracee must be stopped.
pub fn read_bytes_ptrace(pid: i32, address: usize, length: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  if length == 0 {
    return Ok(Vec::new());
  }
  let end = address + length;
  let mut out = Vec::with_capacity(length);
  let mut addr = address;

  while addr < end {
    let aligned = addr & !7usize;
    let word = read_word(pid, aligned)?;
    let word_bytes = word.to_le_bytes();
    let offset_in_word = addr - aligned;
    let n = (8 - offset_in_word).min(end - addr);
    out.extend_from_slice(&word_bytes[offset_in_word..offset_in_word + n]);
    addr += n;
  }

  debug_assert_eq!(out.len(), length);
  Ok(out)
}

/// Write bytes to the target process's memory.
///
/// Tries `process_vm_writev` first (fast, works on running processes for
/// writable pages).  Falls back to ptrace POKEDATA when the target pages
/// are file‑backed (DLL `.text` sections).  The caller must ensure the
/// process is already in a ptrace‑stop when the ptrace path is needed.
pub fn write(pid: i32, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  let local_iov = [std::io::IoSlice::new(bytes)];
  let remote_iov = [uio::RemoteIoVec { base: address, len: bytes.len() }];

  // process_vm_writev is fast and works on running processes for
  // writable pages.  Verify byte count since partial writes can occur.
  let vm_err: Box<dyn std::error::Error> = match uio::process_vm_writev(Pid::from_raw(pid), &local_iov, &remote_iov) {
    Ok(written) if written == bytes.len() => {
      log_mm!("[mm::write] pid={pid} addr=0x{address:x} len={} → process_vm_writev OK", bytes.len());
      return Ok(());
    }
    Ok(written) => {
      log_mm!("[mm::write] pid={pid} addr=0x{address:x} len={} → process_vm_writev partial ({written})", bytes.len());
      format!("process_vm_writev wrote only {written}/{} bytes", bytes.len()).into()
    }
    Err(e) => {
      let msg = format!("{e}");
      log_mm!("[mm::write] pid={pid} addr=0x{address:x} len={} → process_vm_writev failed: {msg}", bytes.len());
      e.into()
    }
  };

  // process_vm_writev can't write to file‑backed pages (e.g. DLL .text).
  // Fall back to ptrace POKEDATA.  The process must be in a ptrace‑stop.

  // If we're already the tracer, write directly.
  if write_bytes_ptrace(pid, address, bytes).is_ok() {
    log_mm!("[mm::write] pid={pid} addr=0x{address:x} len={} → ptrace direct (in stop)", bytes.len());
    return Ok(());
  }

  // Not the tracer — try to attach temporarily.
  let nix_pid = pid2nix(pid);
  if nix::sys::ptrace::attach(nix_pid).is_ok() {
    log_mm!("[mm::write] pid={pid} addr=0x{address:x} len={} → ptrace attach + write", bytes.len());
    let _ = wait_for_stop(pid);
    if let Err(e) = nix::sys::ptrace::setoptions(nix_pid, nix::sys::ptrace::Options::PTRACE_O_TRACESYSGOOD) {
      log_mm!("[mm::write] PTRACE_O_TRACESYSGOOD setoptions FAILED: {e}");
    }
    let r = write_bytes_ptrace(pid, address, bytes);
    let _ = nix::sys::ptrace::detach(nix_pid, None);
    return r;
  }

  Err(format!("cannot write to pid={pid} addr=0x{address:x} len={}: {vm_err}, and process not in ptrace-stop", bytes.len()).into())
}

/// Upper bound of the user‑space address range on x86_64.
/// The kernel's `TASK_SIZE` is typically `0x00007FFFFFFFFFFF` (47‑bit user space).
const USER_SPACE_END: usize = 0x7FFF_FFFF_FFFF;

pub fn maps(pid: i32, group: MapsGroup) -> std::io::Result<std::collections::VecDeque<MemoryMap>> {
  let mut maps = std::collections::VecDeque::new();

  use std::io::BufRead;
  let maps_path = maps_path(pid);
  let file = std::fs::File::open(maps_path)?;
  let reader = std::io::BufReader::new(file);

  let mut last_end = 0usize;
  for line in reader.lines() {
    let line = line?;
    let mmap = match MemoryMap::parse_line(line.clone()) {
      Ok(m) => m,
      Err(e) => {
        log_mm!("[mm::maps] BAD LINE in /proc/{pid}/maps: {:?} — {e}", line);
        continue;
      }
    };

    match group {
      MapsGroup::All | MapsGroup::Free => {
        if mmap.address.0 > last_end {
          let mut free_mmap = MemoryMap::default();
          free_mmap.address = (last_end, mmap.address.0);
          maps.push_back(free_mmap);
        }

        last_end = mmap.address.1;

        if group == MapsGroup::All {
          maps.push_back(mmap);
        }
      }
      MapsGroup::Used => {
        maps.push_back(mmap.clone());
      }
    }
  }

  // Trailing free region: gap between the last mapping and the
  // user‑space upper bound.
  if group == MapsGroup::All || group == MapsGroup::Free {
    if last_end < USER_SPACE_END {
      let mut free_mmap = MemoryMap::default();
      free_mmap.address = (last_end, USER_SPACE_END);
      maps.push_back(free_mmap);
    }
  }

  Ok(maps)
}
