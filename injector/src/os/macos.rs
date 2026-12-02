//! macOS injection: bring a dylib up through the target's *own* loader and
//! then drive its exported entry point from a thread of ours inside the
//! target.
//!
//! ## Why `dlopen` and not a manual map
//!
//! Linux and Windows pay the price of a manual map because they have to: the
//! probe runs in Wine processes whose loader cannot be trusted, and the overlay
//! wants to own the present slot before the target binds it.  macOS is the one
//! platform where that trade is wrong.  The system loader is always present and
//! always correct, and reproducing its rebase/bind/ObjC-runtime work by hand is
//! exactly the kind of code that loads successfully and then crashes on the
//! first message send.  So here the image is written to a temporary file and
//! handed to the target's `dlopen`, which runs its constructors and publishes
//! its exported symbols; the injector only has to reach back in and talk to it.
//!
//! ## Talking to the target
//!
//! There is no `/proc`, no `ptrace`, and no `process_vm_writev`: everything
//! goes through Mach.  [`RemoteTask`] owns the task port and offers the three
//! operations the overlay path needs -- `dlopen`, `dlsym` and a general
//! `call` -- each built on the same primitive: write a tiny stub and a stack
//! into the target, start a thread on the stub, and wait for it to publish its
//! return value.  The stub is architecture-specific (x86_64 and arm64) and so
//! is the thread state that starts it, which is why both are built here rather
//! than one being assumed.
//!
//! ## The image list
//!
//! Module-marker detection and "where did the loader put it" both read the
//! target's `dyld_all_image_infos`, whose address `task_info(TASK_DYLD_INFO)`
//! reports.  That lives in [`dyld_all_image_infos`] at the bottom of this file.

use std::ffi::CString;
use std::time::{Duration, Instant};

use mach2::kern_return::{kern_return_t, KERN_SUCCESS};
use mach2::mach_port::mach_port_deallocate;
use mach2::mach_types::thread_act_t;
use mach2::port::mach_port_t;
use mach2::task::thread_create_running;
use mach2::traps::{mach_task_self, task_for_pid};
use mach2::vm::{
  mach_vm_allocate, mach_vm_deallocate, mach_vm_protect, mach_vm_read, mach_vm_write,
};
use mach2::vm_prot::{vm_prot_t, VM_PROT_EXECUTE, VM_PROT_READ};
use mach2::vm_statistics::VM_FLAGS_ANYWHERE;
use mach2::vm_types::{mach_vm_address_t, mach_vm_size_t, vm_offset_t};

// `thread_terminate` is part of the Mach trap surface libSystem exports but is
// not in mach2 0.6, so it is declared here.  Only ever called on a thread this
// module created, to stop the stub spinning after it has published its result.
unsafe extern "C" {
  fn thread_terminate(target_act: thread_act_t) -> kern_return_t;
}

/// `RTLD_NOW`, spelled out so the two halves of the ABI are obvious.
const RTLD_NOW: u64 = 2;

/// Page size assumed for rounding.  Every allocation here is page-backed, and
/// the host's own page size is the target's on the only systems this runs on.
const PAGE: usize = 0x1000;

/// Stack handed to a remote call.  Comfortably more than any of `dlopen`,
/// `dlsym` or the overlay entry point needs.
const STACK_SIZE: usize = 256 * 1024;

/// How long a remote call may run before it is treated as wedged.  Loading a
/// dylib is the slow case and is still far below this.
const CALL_TIMEOUT: Duration = Duration::from_secs(30);

/// Round a byte count up to whole pages (and never to zero).
fn page_round(size: usize) -> usize {
  size.div_ceil(PAGE) * PAGE
}

/// A send right to another process's task, plus the remote-call primitive.
///
/// Dropping the value releases the port.  Every method is the same shape:
/// marshal the arguments into the target, run a stub on a thread there, read
/// the return value back, and clean up.  Nothing in the target is left behind.
pub struct RemoteTask {
  task: mach_port_t,
}

impl RemoteTask {
  /// Take a task port for `pid`.
  ///
  /// Fails without root on a hardened target, which is the caller's to report
  /// rather than to work around.
  pub fn attach(pid: i32) -> Result<Self, Box<dyn std::error::Error>> {
    let mut task: mach_port_t = 0;
    // SAFETY: `task` is a valid out-pointer and `pid` is just an integer.
    let kr = unsafe { task_for_pid(mach_task_self(), pid, &mut task) };
    if kr != KERN_SUCCESS {
      return Err(format!(
        "task_for_pid({pid}) failed: {kr} (needs root, or a target without hardened runtime)"
      )
      .into());
    }
    Ok(Self { task })
  }

  /// The address of `name` in the target, resolved through the same shared
  /// cache offset the host uses.
  ///
  /// Both processes map the dyld shared cache at a slide of their own, but the
  /// offset *within* the cache is identical, so `target_dyld + (local - local_dyld)`
  /// is the target's copy of a symbol the host can also see.
  pub fn symbol(&self, name: &str) -> Result<u64, Box<dyn std::error::Error>> {
    let c_name = CString::new(name)?;
    // SAFETY: `c_name` is NUL-terminated and lives for the call.
    let local = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c_name.as_ptr()) };
    if local.is_null() {
      return Err(format!("host has no symbol `{name}`").into());
    }
    let local_base = dyld_all_image_infos::dyld_image_load_address(std::process::id() as i32)
      .ok_or("cannot read the host's dyld load address")?;
    let target_base = dyld_all_image_infos::dyld_image_load_address_in(self.task)
      .ok_or("cannot read the target's dyld load address")?;
    Ok(target_base.wrapping_add(local as u64).wrapping_sub(local_base))
  }

  /// `dlopen(path, RTLD_NOW)` in the target, returning the loader handle.
  ///
  /// Zero means the loader refused the image.
  pub fn dlopen(&self, library_path: &str) -> Result<u64, Box<dyn std::error::Error>> {
    let path = CString::new(library_path)?;
    let bytes = path.as_bytes_with_nul();
    let page = self.write_bytes(bytes)?;
    let dlopen = self.symbol("dlopen")?;
    let handle = self.call(dlopen, &[page, RTLD_NOW]);
    self.free(page, page_round(bytes.len()));
    handle
  }

  /// `dlsym(handle, name)` in the target, returning the symbol address.
  ///
  /// A missing symbol is a zero result from the loader rather than an error, so
  /// callers that want "optional symbol" can use it directly.
  pub fn dlsym(&self, handle: u64, name: &str) -> Result<u64, Box<dyn std::error::Error>> {
    let sym = CString::new(name)?;
    let bytes = sym.as_bytes_with_nul();
    let page = self.write_bytes(bytes)?;
    let dlsym = self.symbol("dlsym")?;
    let addr = self.call(dlsym, &[handle, page]);
    self.free(page, page_round(bytes.len()));
    addr
  }

  /// Call `func` with up to six arguments in the target and return its value.
  ///
  /// The stub is the only thing that runs on the created thread: it loads the
  /// arguments, calls `func`, writes the result and a done flag, then spins.
  /// The result page is zeroed by the kernel, so the done byte is a clean
  /// handshake.  The thread is terminated whether or not the call finished, so
  /// a wedged callee leaks nothing beyond the allocations this method frees.
  pub fn call(&self, func: u64, args: &[u64]) -> Result<u64, Box<dyn std::error::Error>> {
    // A result page the callee's return value is published into.  `mach_vm_allocate`
    // hands back zeroed memory, which is what makes the done byte meaningful.
    let result = self.allocate(16)?;
    let stack = self.allocate(STACK_SIZE)?;
    let code = build_call_stub(func, args, result);
    let stub_size = page_round(code.len());

    let outcome = (|| {
      let stub = self.allocate(stub_size)?;
      self.write_at(stub, &code)?;
      self.protect(stub, stub_size, VM_PROT_READ | VM_PROT_EXECUTE)?;

      let stack_top = stack + STACK_SIZE as u64;
      let (flavor, state) = thread_state(stub, stack_top);
      let mut thread: thread_act_t = 0;
      // SAFETY: `flavor`/`state` describe a valid thread state for the target's
      // architecture and `thread` is a valid out-pointer.
      let kr = unsafe {
        thread_create_running(
          self.task,
          flavor,
          state.as_ptr() as *mut u32,
          state.len() as u32,
          &mut thread,
        )
      };
      if kr != KERN_SUCCESS {
        self.free(stub, stub_size);
        return Err(format!("thread_create_running failed: {kr}").into());
      }

      let deadline = Instant::now() + CALL_TIMEOUT;
      let mut done = false;
      while Instant::now() < deadline {
        if let Some(byte) = vm_read(self.task, result + 8, 1) {
          if byte.first() == Some(&1) {
            done = true;
            break;
          }
        }
        std::thread::sleep(Duration::from_millis(2));
      }
      // SAFETY: `thread` came from `thread_create_running` and is not reused.
      unsafe {
        thread_terminate(thread);
        mach_port_deallocate(mach_task_self(), thread);
      }
      self.free(stub, stub_size);

      if !done {
        return Err("remote call timed out".into());
      }
      let value = vm_read(self.task, result, 8)
        .and_then(|b| b.get(..8).map(|s| u64::from_ne_bytes(s.try_into().unwrap())))
        .ok_or("cannot read the remote call result")?;
      Ok(value)
    })();

    self.free(result, 16);
    self.free(stack, STACK_SIZE);
    outcome
  }

  /// Allocate zeroed page-aligned memory in the target.
  fn allocate(&self, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let mut addr: mach_vm_address_t = 0;
    // SAFETY: `addr` is a valid out-pointer; `size` is page-rounded by callers.
    let kr = unsafe {
      mach_vm_allocate(
        self.task,
        &mut addr,
        size as mach_vm_size_t,
        VM_FLAGS_ANYWHERE as i32,
      )
    };
    if kr != KERN_SUCCESS {
      return Err(format!("mach_vm_allocate({size}) failed: {kr}").into());
    }
    Ok(addr)
  }

  /// Release memory previously returned by [`allocate`](Self::allocate).
  fn free(&self, addr: u64, size: usize) {
    // SAFETY: `addr`/`size` came from `allocate` on the same task.
    unsafe {
      mach_vm_deallocate(self.task, addr as mach_vm_address_t, size as mach_vm_size_t);
    }
  }

  /// Write `bytes` into `addr` in the target.
  fn write_at(&self, addr: u64, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    // SAFETY: `bytes` is valid for `len` reads and `addr` is a live allocation.
    let kr = unsafe {
      mach_vm_write(
        self.task,
        addr as mach_vm_address_t,
        bytes.as_ptr() as vm_offset_t,
        bytes.len() as u32,
      )
    };
    if kr != KERN_SUCCESS {
      return Err(format!("mach_vm_write({:#x}) failed: {kr}", addr).into());
    }
    Ok(())
  }

  /// Change the protection of a range in the target.
  fn protect(
    &self,
    addr: u64,
    size: usize,
    prot: vm_prot_t,
  ) -> Result<(), Box<dyn std::error::Error>> {
    // SAFETY: `addr`/`size` describe a live allocation in the target.
    let kr = unsafe {
      mach_vm_protect(
        self.task,
        addr as mach_vm_address_t,
        size as mach_vm_size_t,
        0,
        prot,
      )
    };
    if kr != KERN_SUCCESS {
      return Err(format!("mach_vm_protect({:#x}) failed: {kr}", addr).into());
    }
    Ok(())
  }

  /// Copy `bytes` into a fresh page in the target and return its address.
  fn write_bytes(&self, bytes: &[u8]) -> Result<u64, Box<dyn std::error::Error>> {
    let size = page_round(bytes.len());
    let addr = self.allocate(size)?;
    if let Err(e) = self.write_at(addr, bytes) {
      self.free(addr, size);
      return Err(e);
    }
    Ok(addr)
  }
}

impl Drop for RemoteTask {
  fn drop(&mut self) {
    // SAFETY: `self.task` came from `task_for_pid` and is released once.
    unsafe {
      mach_port_deallocate(mach_task_self(), self.task);
    }
  }
}

/// Inject a dylib by asking the target's loader to map it.
pub fn inject_dylib(pid: i32, library_path: &str) -> Result<(), Box<dyn std::error::Error>> {
  let remote = RemoteTask::attach(pid)?;
  if remote.dlopen(library_path)? == 0 {
    return Err(format!("dlopen(\"{library_path}\") returned NULL in pid {pid}").into());
  }
  Ok(())
}

/// Manual mapping is not the macOS path.
///
/// Kept so [`crate::InjectionManager::manual_map`] still exists on every
/// platform, but answered truthfully rather than by running the never-working
/// hand-rolled loader that used to live here.
pub fn manual_map(_pid: i32, _library_bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
  Err("manual mapping is not implemented on macOS; the overlay is deployed with the dlopen path"
    .into())
}

/// Read `len` bytes at `addr` in `task`, or `None` if any of it is unmapped.
fn vm_read(task: mach_port_t, addr: u64, len: usize) -> Option<Vec<u8>> {
  let mut data: vm_offset_t = 0;
  let mut count: u32 = 0;
  // SAFETY: `data`/`count` are valid out-pointers for `mach_vm_read`.
  let kr = unsafe {
    mach_vm_read(
      task,
      addr as mach_vm_address_t,
      len as mach_vm_size_t,
      &mut data,
      &mut count,
    )
  };
  if kr != KERN_SUCCESS || data == 0 {
    return None;
  }
  let mut out = vec![0u8; count as usize];
  // SAFETY: the kernel filled `data` with `count` readable bytes in our space.
  unsafe { std::ptr::copy_nonoverlapping(data as *const u8, out.as_mut_ptr(), out.len()) };
  // SAFETY: `data` came from `mach_vm_read` and has not been freed.
  unsafe { mach_vm_deallocate(mach_task_self(), data as mach_vm_address_t, count as mach_vm_size_t) };
  Some(out)
}

/// A task port for `pid`, or `None` when it cannot be had.
fn task_for(pid: i32) -> Option<mach_port_t> {
  let mut task: mach_port_t = 0;
  // SAFETY: `task` is a valid out-pointer and `pid` is an integer.
  let kr = unsafe { task_for_pid(mach_task_self(), pid, &mut task) };
  (kr == KERN_SUCCESS).then_some(task)
}

/// Build the x86_64 stub that calls `func` and publishes its return value.
///
/// ```asm
///   mov rax, func
///   mov rbx, result        ; rbx is callee-saved, so it survives the call
///   mov rdi/rsi/rdx/rcx/r8/r9, args
///   call rax
///   mov [rbx], rax
///   mov byte [rbx+8], 1
///   jmp $
/// ```
#[cfg(target_arch = "x86_64")]
fn build_call_stub(func: u64, args: &[u64], result: u64) -> Vec<u8> {
  // The six argument registers in order: rdi, rsi, rdx, rcx, r8, r9.
  const ARG_MOV: [&[u8]; 6] = [
    &[0x48, 0xBF],
    &[0x48, 0xBE],
    &[0x48, 0xBA],
    &[0x48, 0xB9],
    &[0x49, 0xB8],
    &[0x49, 0xB9],
  ];
  let mut code = Vec::with_capacity(80);
  code.extend_from_slice(&[0x48, 0xB8]);
  code.extend_from_slice(&func.to_ne_bytes());
  code.extend_from_slice(&[0x48, 0xBB]);
  code.extend_from_slice(&result.to_ne_bytes());
  for (arg, op) in args.iter().take(6).zip(ARG_MOV) {
    code.extend_from_slice(op);
    code.extend_from_slice(&arg.to_ne_bytes());
  }
  code.extend_from_slice(&[0xFF, 0xD0]); // call rax
  code.extend_from_slice(&[0x48, 0x89, 0x03]); // mov [rbx], rax
  code.extend_from_slice(&[0xC6, 0x43, 0x08, 0x01]); // mov byte [rbx+8], 1
  code.extend_from_slice(&[0xEB, 0xFE]); // jmp $
  code
}

/// Build the arm64 stub that calls `func` and publishes its return value.
///
/// ```asm
///   mov x16, func
///   mov x19, result        ; x19 is callee-saved, so it survives the call
///   mov x0..x7, args
///   blr x16
///   str x0, [x19]
///   mov w1, #1
///   strb w1, [x19, #8]
///   b .
/// ```
#[cfg(target_arch = "aarch64")]
fn build_call_stub(func: u64, args: &[u64], result: u64) -> Vec<u8> {
  let mut code = Vec::with_capacity(160);
  let mut emit = |insn: u32| code.extend_from_slice(&insn.to_le_bytes());
  for insn in mov_imm(16, func) {
    emit(insn);
  }
  for insn in mov_imm(19, result) {
    emit(insn);
  }
  for (reg, arg) in args.iter().take(8).enumerate() {
    for insn in mov_imm(reg as u32, *arg) {
      emit(insn);
    }
  }
  emit(0xD63F_0200); // blr x16
  emit(0xF900_0260); // str x0, [x19]
  emit(0x5280_0021); // mov w1, #1
  emit(0x3900_2261); // strb w1, [x19, #8]
  emit(0x1400_0000); // b .
  code
}

/// `mov x<rd>, #val` as a MOVZ/MOVK sequence, one instruction per 16-bit half.
#[cfg(target_arch = "aarch64")]
fn mov_imm(rd: u32, val: u64) -> [u32; 4] {
  let mut out = [0u32; 4];
  for (i, slot) in out.iter_mut().enumerate() {
    let chunk = ((val >> (16 * i)) & 0xFFFF) as u32;
    // MOVZ Xd, #imm16, LSL #(16*i) for the first half, MOVK for the rest.
    let base = if i == 0 { 0xD280_0000 } else { 0xF280_0000 };
    *slot = base | ((i as u32) << 21) | (chunk << 5) | rd;
  }
  out
}

/// The initial thread state that starts execution at `pc` on a stack top `sp`.
///
/// `sp` is 16-byte aligned and the stub is entered as if by a call, which is
/// what the platform ABIs expect at function entry.  The returned words are the
/// raw `thread_state_t` plus its flavor.
#[cfg(target_arch = "x86_64")]
fn thread_state(pc: u64, sp: u64) -> (i32, Vec<u32>) {
  // `x86_thread_state64_t`: 21 u64s; rsp is index 7, rip is index 16.
  let mut regs = [0u64; 21];
  regs[7] = sp;
  regs[16] = pc;
  let mut words = Vec::with_capacity(42);
  for r in regs {
    words.push(r as u32);
    words.push((r >> 32) as u32);
  }
  (mach2::thread_status::x86_THREAD_STATE64, words)
}

/// See the x86_64 counterpart.  arm64 puts the state in `x[0..29]`, then
/// `fp`, `lr`, `sp`, `pc`, `cpsr`.
#[cfg(target_arch = "aarch64")]
fn thread_state(pc: u64, sp: u64) -> (i32, Vec<u32>) {
  let mut regs = [0u64; 34];
  regs[31] = sp;
  regs[32] = pc;
  let mut words = Vec::with_capacity(68);
  for r in regs {
    words.push(r as u32);
    words.push((r >> 32) as u32);
  }
  (mach2::thread_status::ARM_THREAD_STATE64, words)
}

/// Reading a target's loaded-image list out of dyld's own bookkeeping.
///
/// There is no `_dyld_*` for another process: those read the *calling*
/// process.  The target-internal equivalent is the `dyld_all_image_infos`
/// struct, whose address `task_info(TASK_DYLD_INFO)` reports.  Everything here
/// is a remote read through the task port, and every step answers "empty" on
/// failure rather than erroring, because the callers (module detection, image
/// lookup) treat "cannot read" and "not present" the same.
pub mod dyld_all_image_infos {
  use super::{task_for, vm_read};
  use mach2::kern_return::KERN_SUCCESS;
  use mach2::mach_port::mach_port_deallocate;
  use mach2::port::mach_port_t;
  use mach2::task_info::{task_dyld_info, task_info_t, TASK_DYLD_INFO};
  use mach2::traps::mach_task_self;

  /// Byte offset of `infoArray` in `dyld_all_image_infos` on 64-bit.
  ///
  /// `version` and `infoArrayCount` are two `u32`s, then the pointer.  This
  /// layout is what every macOS 10.6+ dyld uses.
  const INFO_ARRAY_OFF: usize = 8;
  /// Byte size of one `dyld_image_info`: `imageLoadAddress`, `imageFilePath`,
  /// `imageFileModDate`, all pointers.
  const IMAGE_INFO_SIZE: u64 = 24;
  /// Byte offset of `dyldImageLoadAddress`: past the image-info pointer, the
  /// notifier, two `bool`s and their padding, all on 8-byte alignment.
  const DYLD_LOAD_ADDRESS_OFF: u64 = 32;

  /// The address of `dyld_all_image_infos` in `task`, if the kernel reports it.
  fn all_image_info_addr(task: mach_port_t) -> Option<u64> {
    let mut info = task_dyld_info::default();
    let mut count = (std::mem::size_of::<task_dyld_info>() / std::mem::size_of::<u32>()) as u32;
    // SAFETY: `info`/`count` are valid out-pointers for `task_info`; the flavor
    // is the one whose struct is being written.
    let kr = unsafe {
      mach2::task::task_info(
        task,
        TASK_DYLD_INFO,
        &mut info as *mut task_dyld_info as task_info_t,
        &mut count,
      )
    };
    if kr != KERN_SUCCESS || info.all_image_info_addr == 0 {
      return None;
    }
    Some(info.all_image_info_addr)
  }

  fn read_u64(task: mach_port_t, addr: u64) -> Option<u64> {
    let bytes = vm_read(task, addr, 8)?;
    Some(u64::from_ne_bytes(bytes.get(..8)?.try_into().ok()?))
  }

  fn read_cstr(task: mach_port_t, addr: u64, max: usize) -> Option<String> {
    let bytes = vm_read(task, addr, max)?;
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8(bytes[..end].to_vec()).ok()
  }

  /// The target's dyld load address, given an already-open task port.
  pub fn dyld_image_load_address_in(task: mach_port_t) -> Option<u64> {
    let base = all_image_info_addr(task)?;
    read_u64(task, base + DYLD_LOAD_ADDRESS_OFF)
  }

  /// The target's dyld load address, opening a task port for `pid` itself.
  pub fn dyld_image_load_address(pid: i32) -> Option<u64> {
    let task = task_for(pid)?;
    let out = dyld_image_load_address_in(task);
    // SAFETY: `task` came from `task_for_pid` and is not reused.
    unsafe { mach_port_deallocate(mach_task_self(), task) };
    out
  }

  /// The target's loaded images as `(load_address, path)`, in load order.
  pub fn images(pid: i32) -> Vec<(u64, String)> {
    let Some(task) = task_for(pid) else {
      return Vec::new();
    };
    let out = images_of(task);
    // SAFETY: `task` came from `task_for_pid` and is not reused.
    unsafe { mach_port_deallocate(mach_task_self(), task) };
    out
  }

  fn images_of(task: mach_port_t) -> Vec<(u64, String)> {
    let Some(info) = all_image_info_addr(task) else {
      return Vec::new();
    };
    let Some(head) = vm_read(task, info, INFO_ARRAY_OFF + 8) else {
      return Vec::new();
    };
    let array_count = u32::from_ne_bytes(head[4..8].try_into().unwrap());
    let array = u64::from_ne_bytes(head[INFO_ARRAY_OFF..INFO_ARRAY_OFF + 8].try_into().unwrap());
    if array == 0 {
      return Vec::new();
    }
    // A cap so a corrupt count cannot make this walk forever; no real process
    // has anything near this many images.
    let mut out = Vec::with_capacity(array_count.min(4096) as usize);
    for i in 0..array_count.min(4096) {
      let entry = array + i as u64 * IMAGE_INFO_SIZE;
      let (Some(load), Some(path)) = (read_u64(task, entry), read_u64(task, entry + 8)) else {
        continue;
      };
      if path == 0 {
        continue;
      }
      if let Some(name) = read_cstr(task, path, 4096) {
        out.push((load, name));
      }
    }
    out
  }

  /// The target's loaded-image paths, for the module-marker match.
  pub fn module_paths(pid: i32) -> Vec<String> {
    images(pid).into_iter().map(|(_, path)| path).collect()
  }

  /// The `(base, end)` of the first image whose path contains `needle`.
  ///
  /// `end` is one past the image, computed from the summed virtual extent of
  /// its `LC_SEGMENT_64` load commands.  `None` when no image matches or its
  /// header cannot be read.
  pub fn find_image(pid: i32, needle: &str) -> Option<(u64, u64)> {
    let task = task_for(pid)?;
    let out = find_image_of(task, needle);
    // SAFETY: `task` came from `task_for_pid` and is not reused.
    unsafe { mach_port_deallocate(mach_task_self(), task) };
    out
  }

  fn find_image_of(task: mach_port_t, needle: &str) -> Option<(u64, u64)> {
    let (base, _) = images_of(task).into_iter().find(|(_, path)| path.contains(needle))?;
    let head = vm_read(task, base, 32)?;
    let ncmds = u32::from_ne_bytes(head[16..20].try_into().ok()?);
    let sizeofcmds = u32::from_ne_bytes(head[20..24].try_into().ok()?);
    let cmds = vm_read(task, base + 32, sizeofcmds as usize)?;

    // The slide is `base - text_vmaddr`, where `text_vmaddr` is the vmaddr of
    // the first mapped segment (the one whose file offset is zero).  Every
    // load command's vmaddr is image-relative, so the extent has to be
    // converted through the same slide.
    let mut text_vmaddr = None;
    let mut max_end = 0u64;
    let mut off = 0usize;
    for _ in 0..ncmds {
      let cmd = u32::from_ne_bytes(cmds.get(off..off + 4)?.try_into().ok()?);
      let cmdsize = u32::from_ne_bytes(cmds.get(off + 4..off + 8)?.try_into().ok()?);
      if cmd == 0x19 {
        // LC_SEGMENT_64: vmaddr at +24, vmsize at +32, fileoff at +40.
        let vmaddr = u64::from_ne_bytes(cmds.get(off + 24..off + 32)?.try_into().ok()?);
        let vmsize = u64::from_ne_bytes(cmds.get(off + 32..off + 40)?.try_into().ok()?);
        let fileoff = u64::from_ne_bytes(cmds.get(off + 40..off + 48)?.try_into().ok()?);
        if fileoff == 0 {
          text_vmaddr = Some(vmaddr);
        }
        max_end = max_end.max(vmaddr.saturating_add(vmsize));
      }
      off += cmdsize as usize;
    }
    let slide = base.checked_sub(text_vmaddr.unwrap_or(0))?;
    Some((base, slide.saturating_add(max_end)))
  }
}
