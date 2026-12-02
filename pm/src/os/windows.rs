use crate::{ModuleInfo, ProcInfo};
use common::Process;
use std::path::Path;
use windows::Win32::Foundation::{CloseHandle, HANDLE, HMODULE, STATUS_INFO_LENGTH_MISMATCH};

/// Cast a `windows` handle to the raw `ntapi`/`winapi` handle type.
fn nt_handle(h: HANDLE) -> *mut ntapi::winapi::ctypes::c_void {
  h.0 as *mut ntapi::winapi::ctypes::c_void
}

fn open_process(pid: u32) -> Result<HANDLE, windows::core::Error> {
  use windows::Win32::System::Threading::{
    OpenProcess, PROCESS_QUERY_INFORMATION, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_VM_READ,
  };
  let access = PROCESS_QUERY_INFORMATION | PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ;
  unsafe { OpenProcess(access, false, pid) }
}

/// Resolve a [`Process`] to a usable handle plus whether this call owns it.
///
/// On Windows a `Process` either carries an already-open handle
/// (`Process::Windows`) or is pid-only (`Process::Unix`, the form process
/// enumeration stores).  Handle-less targets are opened here and closed by
/// the caller.
fn resolve(process: Process) -> Result<(HANDLE, bool), Box<dyn std::error::Error>> {
  match process {
    Process::Windows(ptr) if !ptr.is_null() && ptr as isize != -1 => Ok((HANDLE(ptr), false)),
    Process::Unix(pid) if pid > 0 => Ok((open_process(pid as u32)?, true)),
    Process::Windows(ptr) => Err(format!("no process handle ({ptr:p})").into()),
    Process::Unix(pid) => Err(format!("invalid pid {pid}").into()),
  }
}

fn with_handle<R>(
  process: Process,
  f: impl FnOnce(HANDLE) -> Result<R, Box<dyn std::error::Error>>,
) -> Result<R, Box<dyn std::error::Error>> {
  let (h, owned) = resolve(process)?;
  let out = f(h);
  if owned { unsafe { CloseHandle(h).ok(); } }
  out
}

pub fn main_module(process: Process) -> Result<ModuleInfo, Box<dyn std::error::Error>> { with_handle(process, main_module_handle) }

pub fn modules(process: Process) -> Result<Vec<ModuleInfo>, Box<dyn std::error::Error>> { with_handle(process, modules_handle) }

pub fn module_spans_from_rows(_rows: &[crate::MapSpan]) -> Vec<ModuleInfo> { Vec::new() }

pub fn entry_point(process: Process) -> Result<usize, Box<dyn std::error::Error>> { with_handle(process, entry_point_handle) }

fn process_path(h: HANDLE) -> Option<String> {
  use windows::Win32::System::Threading::{QueryFullProcessImageNameW, PROCESS_NAME_WIN32};
  unsafe {
    let mut buf = vec![0u16; 32768];
    let mut len = buf.len() as u32;
    if QueryFullProcessImageNameW(h, PROCESS_NAME_WIN32, windows::core::PWSTR(buf.as_mut_ptr()), &mut len).is_ok() {
      Some(String::from_utf16_lossy(&buf[..len as usize]))
    } else {
      None
    }
  }
}

fn process_name(h: HANDLE) -> Option<String> {
  use windows::Win32::System::ProcessStatus::GetModuleBaseNameW;
  unsafe {
    let mut buf = vec![0u16; 1024];
    let len = GetModuleBaseNameW(h, None, &mut buf);
    if len > 0 { Some(String::from_utf16_lossy(&buf[..len as usize])) } else { None }
  }
}

fn module_path(h: HANDLE, m: HMODULE) -> Option<String> {
  use windows::Win32::System::ProcessStatus::GetModuleFileNameExW;
  unsafe {
    let mut buf = vec![0u16; 32768];
    let len = GetModuleFileNameExW(Some(h), Some(m), &mut buf);
    if len > 0 { Some(String::from_utf16_lossy(&buf[..len as usize])) } else { None }
  }
}

/// True when the process runs elevated (an admin / SYSTEM-like token).
fn is_elevated(h: HANDLE) -> bool {
  use ntapi::ntzwapi::{ZwOpenProcessToken, ZwQueryInformationToken};
  use ntapi::winapi::um::winnt::{TOKEN_ELEVATION, TokenElevation};
  use windows::Win32::Security::TOKEN_QUERY;
  unsafe {
    let mut token: *mut ntapi::winapi::ctypes::c_void = std::ptr::null_mut();
    if ZwOpenProcessToken(nt_handle(h), TOKEN_QUERY.0, &mut token) != 0 {
      return false;
    }
    let mut elevation: TOKEN_ELEVATION = std::mem::zeroed();
    let mut size: u32 = 0;
    let status = ZwQueryInformationToken(
      token,
      TokenElevation,
      &mut elevation as *mut _ as *mut _,
      std::mem::size_of::<TOKEN_ELEVATION>() as u32,
      &mut size,
    );
    CloseHandle(HANDLE(token as *mut std::ffi::c_void));
    status == 0 && elevation.TokenIsElevated != 0
  }
}

fn read_remote(h: HANDLE, addr: usize, buf: &mut [u8]) -> Result<(), Box<dyn std::error::Error>> {
  use ntapi::ntzwapi::ZwReadVirtualMemory;
  let status = unsafe {
    ZwReadVirtualMemory(
      nt_handle(h),
      addr as *mut _,
      buf.as_mut_ptr() as *mut _,
      buf.len(),
      std::ptr::null_mut(),
    )
  };
  if status == 0 {
    Ok(())
  } else {
    Err(format!("ZwReadVirtualMemory failed with 0x{:08X}", status as u32).into())
  }
}

fn read_bytes(h: HANDLE, addr: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let mut buf = vec![0u8; len];
  read_remote(h, addr, &mut buf)?;
  Ok(buf)
}

fn read_u64(h: HANDLE, addr: usize) -> Result<u64, Box<dyn std::error::Error>> {
  Ok(u64::from_ne_bytes(read_bytes(h, addr, 8)?.try_into().unwrap()))
}

fn read_u32(h: HANDLE, addr: usize) -> Result<u32, Box<dyn std::error::Error>> {
  Ok(u32::from_ne_bytes(read_bytes(h, addr, 4)?.try_into().unwrap()))
}

// ── Public dispatch surface (called from pm::lib) ──────────────────────

pub fn procs() -> Result<Vec<ProcInfo>, Box<dyn std::error::Error>> {
  use ntapi::ntexapi::{SYSTEM_PROCESS_INFORMATION, SystemProcessInformation};
  use ntapi::ntzwapi::ZwQuerySystemInformation;

  let mut size: u32 = 0;
  let status = unsafe {
    ZwQuerySystemInformation(SystemProcessInformation, std::ptr::null_mut(), 0, &mut size)
  };
  if status != 0 && status != STATUS_INFO_LENGTH_MISMATCH.0 {
    return Err(format!("ZwQuerySystemInformation failed with 0x{:08X}", status as u32).into());
  }
  let mut buf = vec![0u8; size as usize];
  let status = unsafe {
    ZwQuerySystemInformation(
      SystemProcessInformation,
      buf.as_mut_ptr() as *mut _,
      buf.len() as u32,
      &mut size,
    )
  };
  if status != 0 {
    return Err(format!("ZwQuerySystemInformation failed with 0x{:08X}", status as u32).into());
  }

  // wine_check() asks about *our own* ntdll, not the process being listed, so
  // it has the same answer for every row.  It used to run once per process
  // inside the loop, where the `?` also meant a single failure would abandon
  // the whole enumeration.  Ask once, and treat a probe failure as "not wine"
  // rather than as "no processes".
  let wine = wine_check().unwrap_or(false);

  let mut vec = Vec::new();
  let mut offset = 0usize;
  while offset < buf.len() {
    let info = unsafe { &*(buf.as_ptr().add(offset) as *const SYSTEM_PROCESS_INFORMATION) };
    let pid = unsafe { info.UniqueProcessId as u32 as i32 };
    let name = if !info.ImageName.Buffer.is_null() && info.ImageName.Length > 0 {
      String::from_utf16_lossy(unsafe {
        std::slice::from_raw_parts(info.ImageName.Buffer, info.ImageName.Length as usize / 2)
      })
    } else {
      String::new()
    };

    // Session 0 is the isolated services session: everything that runs there is
    // part of the OS rather than anything the user launched.  It is also the
    // signal we can trust, because it comes straight out of the
    // SystemProcessInformation record we are already holding -- no extra handle
    // and no token query per process.
    //
    // `is_elevated` cannot answer "is this a system process": elevation says a
    // token was raised, not who owns it, so a UAC-prompted admin app and a
    // service both report elevated.  Worse, `ZwOpenProcessToken` fails outright
    // on the processes we most want to classify (protected/System ones), which
    // left `root` false for exactly the entries that belong in the System tab.
    let session = unsafe { info.SessionId };
    let mut proc_info = ProcInfo {
      proc: Process::Unix(pid),
      name,
      id: pid,
      path: None,
      wine,
      root: session == 0,
    };

    if pid > 0 {
      if let Ok(h) = open_process(pid as u32) {
        proc_info.path = process_path(h);
        if proc_info.name.is_empty() {
          proc_info.name = process_name(h).unwrap_or_default();
        }
        unsafe { CloseHandle(h) };
      }
    }

    vec.push(proc_info);
    if info.NextEntryOffset == 0 {
      break;
    }
    offset += info.NextEntryOffset as usize;
  }
  Ok(vec)
}

pub fn proc(process: Process) -> Result<ProcInfo, Box<dyn std::error::Error>> {
  use windows::Win32::System::Threading::GetProcessId;
  with_handle(process, |h| {
    let pid = unsafe { GetProcessId(h) } as i32;
    let path = process_path(h);
    let name = process_name(h).unwrap_or_else(|| {
      path.as_ref()
        .and_then(|p| Path::new(p).file_name().and_then(|n| n.to_str()))
        .map(String::from)
        .unwrap_or_default()
    });
    let root = is_elevated(h);
    let wine = wine_check()?;
    Ok(ProcInfo {
      proc: Process::Unix(pid),
      name,
      id: pid,
      path,
      wine,
      root,
    })
  })
}

pub fn can_ptrace(_process: Option<Process>) -> Result<bool, Box<dyn std::error::Error>> {
  use ntapi::ntzwapi::{ZwOpenProcessToken, ZwQueryInformationToken};
  use ntapi::winapi::um::winnt::{SE_PRIVILEGE_ENABLED, TOKEN_PRIVILEGES, TokenPrivileges};
  use windows::Win32::Foundation::CloseHandle;
  use windows::Win32::Security::LookupPrivilegeNameW;
  use windows::Win32::System::Threading::GetCurrentProcess;

  unsafe {
    let mut token: *mut ntapi::winapi::ctypes::c_void = std::ptr::null_mut();
    if ZwOpenProcessToken(nt_handle(GetCurrentProcess()), 0x0008, &mut token) != 0 {
      return Ok(false);
    }

    let mut size: u32 = 0;
    ZwQueryInformationToken(token, TokenPrivileges, std::ptr::null_mut(), 0, &mut size);
    let mut buffer = vec![0u8; size as usize];
    if ZwQueryInformationToken(
      token,
      TokenPrivileges,
      buffer.as_mut_ptr() as *mut _,
      size,
      &mut size,
    ) != 0
    {
      CloseHandle(HANDLE(token as *mut std::ffi::c_void));
      return Ok(false);
    }

    let privileges = buffer.as_ptr() as *const TOKEN_PRIVILEGES;
    let count = (*privileges).PrivilegeCount as usize;
    let luid_and_attrs = (*privileges).Privileges.as_ptr();

    for i in 0..count {
      let la = *luid_and_attrs.add(i);
      let mut name_buf = [0u16; 64];
      let mut name_len = name_buf.len() as u32;
      if LookupPrivilegeNameW(
        None,
        &la.Luid as *const _ as *const _,
        Some(windows::core::PWSTR::from_raw(name_buf.as_mut_ptr())),
        &mut name_len,
      )
      .is_ok()
      {
        let name = String::from_utf16_lossy(&name_buf[..name_len as usize]);
        if name == "SeDebugPrivilege" {
          CloseHandle(HANDLE(token as *mut std::ffi::c_void));
          return Ok((la.Attributes & SE_PRIVILEGE_ENABLED) == SE_PRIVILEGE_ENABLED);
        }
      }
    }

    CloseHandle(HANDLE(token as *mut std::ffi::c_void));
    Ok(false)
  }
}

/// End a process without attaching to it.  Post-mortem cleanup only: a live
/// target is ended through the selected debugger mode's own `terminate`.
pub fn terminate(process: Process) -> Result<(), Box<dyn std::error::Error>> {
  use windows::Win32::System::Threading::{OpenProcess, TerminateProcess, PROCESS_TERMINATE};

  match process {
    Process::Windows(ptr) if !ptr.is_null() && ptr as isize != -1 => unsafe {
      TerminateProcess(HANDLE(ptr), 1).map_err(Into::into)
    },
    Process::Unix(pid) if pid > 0 => {
      let h = unsafe { OpenProcess(PROCESS_TERMINATE, false, pid as u32) }?;
      let result = unsafe { TerminateProcess(h, 1) }.map_err(Into::into);
      unsafe { CloseHandle(h).ok(); }
      result
    }
    other => Err(format!("no process to terminate: {other:?}").into()),
  }
}

pub fn is_running(process: Process) -> bool {
  let Ok((h, owned)) = resolve(process) else { return false };
  let running = is_running_handle(h);
  if owned { unsafe { CloseHandle(h).ok(); } }
  running
}

fn is_running_handle(h: HANDLE) -> bool {
  use windows::Win32::System::Threading::GetExitCodeProcess;
  let mut code: u32 = 0;
  unsafe { GetExitCodeProcess(h, &mut code) }.is_ok() && code == 259 // STILL_ACTIVE
}

pub fn is_running_proc(pid: i32, _is_wine: bool) -> bool {
  if let Ok(h) = open_process(pid as u32) {
    let running = is_running_handle(h);
    unsafe { CloseHandle(h) };
    return running;
  }
  false
}

pub fn is_wine_process(_process: Process) -> Result<bool, Box<dyn std::error::Error>> { wine_check() }

/// Capture a running process's launch spec.
///
/// Not yet implemented on Windows: the host cannot read another process's
/// command line and environment without opening it with `PROCESS_VM_READ` and
/// walking the PEB, which the debugger's attach path does not do.  Restart is
/// therefore unavailable on this platform for now; terminate is not, and is
/// served directly by the debug backend.
pub fn launch_spec(_pid: i32) -> Result<crate::LaunchSpec, Box<dyn std::error::Error>> {
  Err("LaunchSpec::capture: not implemented on Windows".into())
}

/// Wine processes only exist when Muramasa itself runs under Wine (on
/// Linux/macOS).  On native Windows there is no Wine, but detecting wine's
/// ntdll in *our own* process correctly reports the Wine-under-Windows case too.
fn wine_check() -> Result<bool, Box<dyn std::error::Error>> {
  use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
  unsafe {
    let ntdll = widestring::U16CString::from_str("ntdll.dll").unwrap();
    let module = GetModuleHandleW(windows::core::PCWSTR::from_raw(ntdll.as_ptr()));
    if let Ok(module) = module {
      if !module.is_invalid() {
        let addr = GetProcAddress(module, windows::core::PCSTR::from_raw(b"wine_get_version\0".as_ptr()));
        if addr.is_some() {
          return Ok(true);
        }
      }
    }
  }
  Ok(false)
}

fn main_module_handle(h: HANDLE) -> Result<ModuleInfo, Box<dyn std::error::Error>> {
  use windows::Win32::System::ProcessStatus::{EnumProcessModules, GetModuleInformation, MODULEINFO};

  let mut m = HMODULE(std::ptr::null_mut());
  let mut needed: u32 = 0;
  unsafe {
    EnumProcessModules(h, &mut m as *mut HMODULE as *mut _, std::mem::size_of::<HMODULE>() as u32, &mut needed)?
  };
  if needed == 0 {
    return Err("process has no modules".into());
  }

  let mut mi: MODULEINFO = unsafe { std::mem::zeroed() };
  unsafe { GetModuleInformation(h, m, &mut mi, std::mem::size_of::<MODULEINFO>() as u32)? };
  let path = module_path(h, m);
  let name = path
    .as_ref()
    .and_then(|p| Path::new(p).file_name().and_then(|n| n.to_str()))
    .map(String::from)
    .unwrap_or_default();

  Ok(ModuleInfo {
    name,
    path,
    address: mi.lpBaseOfDll as usize,
    size: mi.SizeOfImage as usize,
  })
}

fn modules_handle(h: HANDLE) -> Result<Vec<ModuleInfo>, Box<dyn std::error::Error>> {
  use windows::Win32::System::ProcessStatus::{EnumProcessModules, GetModuleInformation, MODULEINFO};

  let mut hmods: Vec<HMODULE> = vec![HMODULE(std::ptr::null_mut()); 1024];
  let mut needed: u32 = 0;
  unsafe {
    EnumProcessModules(
      h,
      hmods.as_mut_ptr() as *mut _,
      (hmods.len() * std::mem::size_of::<HMODULE>()) as u32,
      &mut needed,
    )?
  };
  let count = needed as usize / std::mem::size_of::<HMODULE>();
  hmods.truncate(count.min(hmods.len()));

  let mut out = Vec::with_capacity(hmods.len());
  for &m in &hmods {
    let mut mi: MODULEINFO = unsafe { std::mem::zeroed() };
    if unsafe { GetModuleInformation(h, m, &mut mi, std::mem::size_of::<MODULEINFO>() as u32) }.is_err() {
      continue;
    }
    let path = module_path(h, m);
    let name = path
      .as_ref()
      .and_then(|p| Path::new(p).file_name().and_then(|n| n.to_str()))
      .map(String::from)
      .unwrap_or_else(|| format!("{:#X}", mi.lpBaseOfDll as usize));
    out.push(ModuleInfo {
      name,
      path,
      address: mi.lpBaseOfDll as usize,
      size: mi.SizeOfImage as usize,
    });
  }

  out.sort_by_key(|m| m.address);
  Ok(out)
}

fn entry_point_handle(h: HANDLE) -> Result<usize, Box<dyn std::error::Error>> {
  use ntapi::ntpsapi::{ProcessBasicInformation, ProcessWow64Information, PROCESS_BASIC_INFORMATION};
  use ntapi::ntzwapi::ZwQueryInformationProcess;
  use windows::Win32::System::Threading::IsWow64Process;

  let mut wow64: windows::core::BOOL = Default::default();
  let is_wow64 = unsafe { IsWow64Process(h, &mut wow64) }.is_ok() && wow64.as_bool();

  let mut pbi: PROCESS_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
  let status = unsafe {
    ZwQueryInformationProcess(
      nt_handle(h),
      ProcessBasicInformation,
      &mut pbi as *mut PROCESS_BASIC_INFORMATION as *mut _,
      std::mem::size_of::<PROCESS_BASIC_INFORMATION>() as u32,
      std::ptr::null_mut(),
    )
  };
  if status != 0 {
    return Err(format!("ZwQueryInformationProcess failed with 0x{:08X}", status as u32).into());
  }

  let base = if is_wow64 {
    // 32-bit PEB base (WoW64) → ImageBaseAddress at PEB+0x08 (4 bytes)
    let mut peb32: *mut std::ffi::c_void = std::ptr::null_mut();
    let status = unsafe {
      ZwQueryInformationProcess(
        nt_handle(h),
        ProcessWow64Information,
        &mut peb32 as *mut _ as *mut _,
        std::mem::size_of::<*mut std::ffi::c_void>() as u32,
        std::ptr::null_mut(),
      )
    };
    if status != 0 || peb32.is_null() {
      return Err("failed to read WoW64 PEB".into());
    }
    read_u32(h, peb32 as usize + 0x08)? as usize
  } else {
    // 64-bit PEB → ImageBaseAddress at PEB+0x10 (8 bytes)
    let peb = pbi.PebBaseAddress as usize;
    read_u64(h, peb + 0x10)? as usize
  };

  entry_point_from_pe(h, base)
}

fn entry_point_from_pe(h: HANDLE, base: usize) -> Result<usize, Box<dyn std::error::Error>> {
  let dos = read_bytes(h, base, 0x40)?;
  let e_lfanew = u32::from_le_bytes(dos[0x3C..0x40].try_into().unwrap()) as usize;
  if e_lfanew == 0 {
    return Err("Invalid PE: e_lfanew is 0".into());
  }

  let pe_offset = base + e_lfanew;
  let need = 4 + 20 + 0x10 + 4;
  let pe = read_bytes(h, pe_offset, need)?;
  if &pe[0..4] != b"PE\0\0" {
    return Err("Invalid PE signature".into());
  }

  let opt_start = 4 + 20;
  let aep = u32::from_le_bytes(pe[opt_start + 0x10..opt_start + 0x14].try_into().unwrap());
  if aep == 0 {
    return Err("PE AddressOfEntryPoint is 0".into());
  }

  Ok(base + aep as usize)
}
