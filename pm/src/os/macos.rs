use crate::{ModuleInfo, ProcInfo};
use common::Process;
use std::ffi::{c_int, c_void};
use std::path::Path;

use mach2::kern_return::KERN_SUCCESS;
use mach2::mach_port::mach_port_deallocate;
use mach2::port::MACH_PORT_NULL;
use mach2::task::task_info;
use mach2::task_info::{task_dyld_info, task_info_t, TASK_DYLD_INFO};
use mach2::traps::{mach_task_self, task_for_pid};
use mach2::vm::{mach_vm_read_overwrite, mach_vm_region};
use mach2::vm_region::{
  vm_region_basic_info_data_64_t, VM_REGION_BASIC_INFO_64,
};
use mach2::vm_types::{mach_vm_address_t, mach_vm_size_t};

const VM_REGION_BASIC_INFO_COUNT_64: u32 = 8;

const LC_SEGMENT_64: u32 = 0x19;
const LC_UNIXTHREAD: u32 = 0x5;
const LC_MAIN: u32 = 0x80000028;
const MH_MAGIC_64: u32 = 0xFEED_FACF;
const CPU_TYPE_X86_64: u32 = 0x0100_0007;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;

fn task_read(task: u32, addr: u64, buf: &mut [u8]) -> Result<(), Box<dyn std::error::Error>> {
  let mut out: mach_vm_size_t = 0;
  let kr = unsafe {
    mach_vm_read_overwrite(task, addr, buf.len() as u64, buf.as_mut_ptr() as mach_vm_address_t, &mut out)
  };
  if kr == KERN_SUCCESS && out as usize >= buf.len() {
    Ok(())
  } else {
    Err(format!("mach_vm_read_overwrite failed: 0x{:X}", kr).into())
  }
}

fn task_read_bytes(task: u32, addr: u64, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let mut buf = vec![0u8; len];
  task_read(task, addr, &mut buf)?;
  Ok(buf)
}

fn task_read_cstr(task: u32, addr: u64, max: usize) -> Result<String, Box<dyn std::error::Error>> {
  let buf = task_read_bytes(task, addr, max)?;
  let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
  Ok(String::from_utf8_lossy(&buf[..end]).into_owned())
}

fn task_for_pid_or_err(pid: i32) -> Result<u32, Box<dyn std::error::Error>> {
  let mut task: u32 = MACH_PORT_NULL;
  let kr = unsafe { task_for_pid(mach_task_self(), pid, &mut task) };
  if kr == KERN_SUCCESS {
    Ok(task)
  } else {
    Err(format!("task_for_pid({}) failed: 0x{:X} (need root?)", pid, kr).into())
  }
}

fn with_task<T>(pid: i32, f: impl FnOnce(u32) -> Result<T, Box<dyn std::error::Error>>) -> Result<T, Box<dyn std::error::Error>> {
  let task = task_for_pid_or_err(pid)?;
  let r = f(task);
  unsafe { mach_port_deallocate(mach_task_self(), task) };
  r
}

fn process_path(pid: i32) -> Option<String> {
  unsafe {
    let mut buf = [0u8; 4096];
    let n = libc::proc_pidpath(pid, buf.as_mut_ptr() as *mut c_void, buf.len() as u32);
    if n > 0 {
      Some(String::from_utf8_lossy(&buf[..n as usize]).into_owned())
    } else {
      None
    }
  }
}

fn process_name(pid: i32) -> Option<String> {
  unsafe {
    let mut buf = [0u8; 1024];
    let n = libc::proc_name(pid, buf.as_mut_ptr() as *mut c_void, buf.len() as u32);
    if n > 0 {
      Some(String::from_utf8_lossy(&buf[..n as usize]).into_owned())
    } else {
      None
    }
  }
}

/// Size of the Mach‑O image mapped at `base`, from the sum of its segment
/// virtual sizes (falls back to the first vm region size).
fn image_size(task: u32, base: u64) -> usize {
  match parse_image_size(task, base) {
    Some(size) => size,
    None => {
      // fallback: size of the vm region containing the image base
      let mut addr = base;
      let mut size: mach_vm_size_t = 0;
      let mut info = unsafe { std::mem::zeroed::<vm_region_basic_info_data_64_t>() };
      let mut count = VM_REGION_BASIC_INFO_COUNT_64;
      let mut object: u32 = 0;
      let kr = unsafe {
        mach_vm_region(
          task,
          &mut addr,
          &mut size,
          VM_REGION_BASIC_INFO_64,
          &mut info as *mut _ as *mut _,
          &mut count,
          &mut object,
        )
      };
      if kr == KERN_SUCCESS && addr <= base { size as usize } else { 0 }
    }
  }
}

fn parse_image_size(task: u32, base: u64) -> Option<usize> {
  let header = task_read_bytes(task, base, 32).ok()?;
  let magic = u32::from_le_bytes(header[0..4].try_into().ok()?);
  if magic != MH_MAGIC_64 {
    return None;
  }
  let ncmds = u32::from_le_bytes(header[16..20].try_into().ok()?) as usize;
  let sizeofcmds = u32::from_le_bytes(header[20..24].try_into().ok()?) as usize;
  let cmds = task_read_bytes(task, base + 32, sizeofcmds).ok()?;

  let mut max_end: u64 = 0;
  let mut offset = 0usize;
  for _ in 0..ncmds {
    if offset + 8 > cmds.len() {
      break;
    }
    let cmd = u32::from_le_bytes(cmds[offset..offset + 4].try_into().ok()?);
    let cmdsize = u32::from_le_bytes(cmds[offset + 4..offset + 8].try_into().ok()?) as usize;
    if cmdsize < 8 || offset + cmdsize > cmds.len() {
      break;
    }
    if cmd == LC_SEGMENT_64 && cmdsize >= 0x28 {
      let vmaddr = u64::from_le_bytes(cmds[offset + 0x18..offset + 0x20].try_into().ok()?);
      let vmsize = u64::from_le_bytes(cmds[offset + 0x20..offset + 0x28].try_into().ok()?);
      max_end = max_end.max(vmaddr.saturating_add(vmsize));
    }
    offset += cmdsize;
  }
  if max_end > base { Some((max_end - base) as usize) } else { None }
}

fn entry_point_from_image(task: u32, base: u64) -> Result<usize, Box<dyn std::error::Error>> {
  let header = task_read_bytes(task, base, 32)?;
  if u32::from_le_bytes(header[0..4].try_into().unwrap()) != MH_MAGIC_64 {
    return Err("not a 64-bit Mach-O image".into());
  }
  let cputype = u32::from_le_bytes(header[4..8].try_into().unwrap());
  let ncmds = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
  let sizeofcmds = u32::from_le_bytes(header[20..24].try_into().unwrap()) as usize;
  let cmds = task_read_bytes(task, base + 32, sizeofcmds)?;

  let mut offset = 0usize;
  for _ in 0..ncmds {
    if offset + 8 > cmds.len() {
      break;
    }
    let cmd = u32::from_le_bytes(cmds[offset..offset + 4].try_into().unwrap());
    let cmdsize = u32::from_le_bytes(cmds[offset + 4..offset + 8].try_into().unwrap()) as usize;
    if cmdsize < 8 || offset + cmdsize > cmds.len() {
      break;
    }

    if cmd == LC_MAIN {
      // entryoff is the first field after the command header
      let entryoff = u64::from_le_bytes(cmds[offset + 8..offset + 16].try_into().unwrap());
      return Ok(base as usize + entryoff as usize);
    }

    if cmd == LC_UNIXTHREAD {
      // thread state follows flavor(4) + count(4) after the command header
      let state = offset + 8 + 8;
      let entry: u64 = if cputype == CPU_TYPE_X86_64 {
        // rip is the 17th register of x86_thread_state64
        u64::from_le_bytes(cmds[state + 16 * 8..state + 17 * 8].try_into().unwrap())
      } else if cputype == CPU_TYPE_ARM64 {
        // pc is the 33rd register of arm_thread_state64
        u64::from_le_bytes(cmds[state + 32 * 8..state + 33 * 8].try_into().unwrap())
      } else {
        return Err("unsupported Mach-O cpu type".into());
      };
      return Ok(entry as usize);
    }

    offset += cmdsize;
  }

  Err("no LC_MAIN or LC_UNIXTHREAD found".into())
}

// ── Public dispatch surface (called from pm::lib) ──────────────────────

pub fn procs() -> Result<Vec<ProcInfo>, Box<dyn std::error::Error>> {
  let mut buf = vec![0 as i32; 8192];
  let n = unsafe { libc::proc_listallpids(buf.as_mut_ptr() as *mut c_void, (buf.len() * 4) as c_int) };
  if n < 0 {
    return Err("proc_listallpids failed".into());
  }
  buf.truncate(n as usize);

  let mut vec = Vec::with_capacity(buf.len());
  for &pid in &buf {
    if pid <= 0 {
      continue;
    }
    let path = process_path(pid);
    let name = path
      .as_ref()
      .and_then(|p| Path::new(p).file_name().and_then(|n| n.to_str()))
      .map(String::from)
      .or_else(|| process_name(pid))
      .unwrap_or_default();
    vec.push(ProcInfo {
      proc: Process::Unix(pid),
      name,
      id: pid,
      path,
      wine: false,
      root: unsafe { libc::geteuid() == 0 },
    });
  }
  Ok(vec)
}

pub fn proc(pid: i32) -> Result<ProcInfo, Box<dyn std::error::Error>> {
  let path = process_path(pid);
  let name = path
    .as_ref()
    .and_then(|p| Path::new(p).file_name().and_then(|n| n.to_str()))
    .map(String::from)
    .or_else(|| process_name(pid))
    .unwrap_or_default();
  Ok(ProcInfo {
    proc: Process::Unix(pid),
    name,
    id: pid,
    path,
    wine: false,
    root: unsafe { libc::geteuid() == 0 },
  })
}

pub fn can_ptrace(_proc: Option<i32>) -> Result<bool, Box<dyn std::error::Error>> {
  Ok(unsafe { libc::geteuid() == 0 })
}

/// End a process by pid without attaching to it.  See the Linux twin: this is
/// post-mortem cleanup, and an already-gone process is success.
pub fn terminate(pid: i32) -> Result<(), Box<dyn std::error::Error>> {
  if pid <= 0 {
    return Err(format!("invalid pid {pid}").into());
  }
  if unsafe { libc::kill(pid, libc::SIGKILL) } != 0 {
    let e = std::io::Error::last_os_error();
    if e.kind() == std::io::ErrorKind::NotFound {
      return Ok(());
    }
    return Err(e.into());
  }
  Ok(())
}

pub fn is_running(pid: i32) -> bool { is_running_proc(pid, false) }

pub fn is_running_proc(pid: i32, _is_wine: bool) -> bool {
  if pid <= 0 {
    return false;
  }
  unsafe {
    if libc::kill(pid, 0) == 0 {
      return true;
    }
    *libc::__error() == libc::EPERM
  }
}

pub fn is_wine_process(_pid: i32) -> Result<bool, Box<dyn std::error::Error>> {
  // No Wine processes on native macOS; only relevant when Muramasa itself
  // runs under Wine (Windows build).
  Ok(false)
}

/// Capture a running process's launch spec.
///
/// Not yet implemented on macOS: the command line and environment of another
/// process are readable only through `sysctl(KERN_PROCARGS2)` with the right
/// privileges, which the attach path does not gather.  Restart is therefore
/// unavailable on this platform for now; terminate is not, and is served
/// directly by the debug backend.
pub fn launch_spec(_pid: i32) -> Result<crate::LaunchSpec, Box<dyn std::error::Error>> {
  Err("LaunchSpec::capture: not implemented on macOS".into())
}

/// Modules require a task port for the pid. The handle passed in is the pid
/// (see [`Process::get`]).
fn task_for_pid_checked(pid: i32) -> Result<u32, Box<dyn std::error::Error>> {
  task_for_pid_or_err(pid)
}

#[derive(Clone, Copy)]
struct DyldImageInfo {
  load_address: u64,
  file_path: u64,
}

fn dyld_images(task: u32) -> Result<Vec<DyldImageInfo>, Box<dyn std::error::Error>> {
  let mut dyld_info = unsafe { std::mem::zeroed::<task_dyld_info>() };
  let mut count = std::mem::size_of::<task_dyld_info>() as u32;
  let kr = unsafe { task_info(task, TASK_DYLD_INFO, &mut dyld_info as *mut _ as task_info_t, &mut count) };
  if kr != KERN_SUCCESS {
    return Err(format!("task_info(TASK_DYLD_INFO) failed: 0x{:X}", kr).into());
  }
  if dyld_info.all_image_info_addr == 0 {
    return Err("dyld all_image_info is null".into());
  }

  // dyld_all_image_infos header: version(4), infoArrayCount(4), infoArray(8), ...
  let header = task_read_bytes(task, dyld_info.all_image_info_addr, 0x18)?;
  let info_array_count = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
  let info_array = u64::from_le_bytes(header[8..16].try_into().unwrap());
  if info_array_count == 0 || info_array == 0 {
    return Ok(Vec::new());
  }

  let raw = task_read_bytes(task, info_array, info_array_count * 0x18)?;
  let mut out = Vec::with_capacity(info_array_count);
  for i in 0..info_array_count {
    let entry = &raw[i * 0x18..(i + 1) * 0x18];
    out.push(DyldImageInfo {
      load_address: u64::from_le_bytes(entry[0..8].try_into().unwrap()),
      file_path: u64::from_le_bytes(entry[8..16].try_into().unwrap()),
    });
  }
  Ok(out)
}

pub fn main_module(pid: i32) -> Result<ModuleInfo, Box<dyn std::error::Error>> {
  let task = task_for_pid_checked(pid)?;
  let images = dyld_images(task)?;
  if images.is_empty() {
    return Err("no dyld images".into());
  }

  // The main executable is the first entry in dyld's info array.
  let image = images[0];
  let path = task_read_cstr(task, image.file_path, 4096).ok();
  let name = path
    .as_ref()
    .and_then(|p| Path::new(p).file_name().and_then(|n| n.to_str()))
    .map(String::from)
    .unwrap_or_default();
  let size = image_size(task, image.load_address);

  unsafe { mach_port_deallocate(mach_task_self(), task) };
  Ok(ModuleInfo {
    name,
    path,
    address: image.load_address as usize,
    size,
  })
}

pub fn modules(pid: i32) -> Result<Vec<ModuleInfo>, Box<dyn std::error::Error>> {
  let task = task_for_pid_checked(pid)?;
  let images = dyld_images(task)?;
  if images.is_empty() {
    return Err("no dyld images".into());
  }

  let mut out = Vec::with_capacity(images.len());
  for image in &images {
    let path = task_read_cstr(task, image.file_path, 4096).ok();
    let name = path
      .as_ref()
      .and_then(|p| Path::new(p).file_name().and_then(|n| n.to_str()))
      .map(String::from)
      .unwrap_or_else(|| format!("{:#X}", image.load_address));
    out.push(ModuleInfo {
      name,
      path,
      address: image.load_address as usize,
      size: image_size(task, image.load_address),
    });
  }

  unsafe { mach_port_deallocate(mach_task_self(), task) };
  out.sort_by_key(|m| m.address);
  Ok(out)
}

pub fn module_spans_from_rows(_rows: &[crate::MapSpan]) -> Vec<ModuleInfo> { Vec::new() }

pub fn entry_point(pid: i32) -> Result<usize, Box<dyn std::error::Error>> {
  with_task(pid, |task| {
    let images = dyld_images(task)?;
    if images.is_empty() {
      return Err("no dyld images".into());
    }
    entry_point_from_image(task, images[0].load_address)
  })
}
