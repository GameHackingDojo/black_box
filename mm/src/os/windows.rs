use std::collections::VecDeque;
use std::ffi::c_void;
use std::io;

use ntapi::ntzwapi::{ZwReadVirtualMemory, ZwWriteVirtualMemory};
use windows::Win32::Foundation::{CloseHandle, FILETIME, HANDLE};
use windows::Win32::System::Memory::{
    MEM_COMMIT, MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE,
    PAGE_GUARD, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, VirtualAllocEx, VirtualFreeEx,
    VirtualProtectEx, VirtualQueryEx,
};
use windows::Win32::System::Threading::{
    GetProcessId, GetProcessTimes, OpenProcess, PROCESS_QUERY_INFORMATION, PROCESS_VM_OPERATION,
    PROCESS_VM_READ, PROCESS_VM_WRITE,
};

const MEM_TOP_DOWN: u32 = 0x100000;

fn open_handle(pid: i32) -> Result<HANDLE, Box<dyn std::error::Error>> {
    unsafe {
        OpenProcess(
            PROCESS_VM_READ | PROCESS_VM_WRITE | PROCESS_VM_OPERATION | PROCESS_QUERY_INFORMATION,
            false,
            pid as u32,
        )
    }
    .map_err(|e| format!("OpenProcess({}) failed: {e}", pid).into())
}

fn nt_handle(h: HANDLE) -> *mut ntapi::winapi::ctypes::c_void {
    h.0 as *mut ntapi::winapi::ctypes::c_void
}

/// Print what a handle currently resolves to.
///
/// DIAG only. A `HANDLE` is an opaque value, so the only way to tell a live one from
/// a closed one -- or from a handle opened against a different process -- is to ask
/// the kernel, and that is exactly what a failing read has to report.
fn diag(tag: &str, h: HANDLE) {
    eprintln!(
        "[mm] {tag} handle={:?} GetProcessId={:?} creation={:?}",
        h,
        unsafe { GetProcessId(h) },
        creation_time(h)
    );
}

// Ã¢â€â‚¬Ã¢â€â‚¬ Cached process handle Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬Ã¢â€â‚¬

/// Wrapper that lets a `HANDLE` live in a `static`, which the raw type will not
/// allow.
struct SendHandle(HANDLE);

// SAFETY: a `HANDLE` is an opaque kernel handle value, not a pointer into this
// process's address space, so holding one on another thread is sound. Using one
// from two threads at once is ordinary Win32 practice: each read writes into
// its own caller's buffer, and the kernel serialises the access to the target
// internally.
unsafe impl Send for SendHandle {}
unsafe impl Sync for SendHandle {}

/// One handle, kept open for as long as we keep looking at the same process.
///
/// Opening a process handle is not free. `OpenProcess` allocates a kernel
/// handle, walks the target's handle table and takes the object-manager and PEB
/// locks to do it, and the target needs some of those same locks for the file
/// and handle churn a target does constantly. Doing that once per memory read --
/// which is what a debugger UI does hundreds of times a second while a view
/// reloads -- made the *debugee* measurably slower, not just this process.
/// Holding one handle open costs nothing and removes that entirely.
struct CachedHandle {
    pid: i32,
    handle: SendHandle,
    /// Creation time of the process behind `handle`, as a 64-bit FILETIME.
    ///
    /// Pids get recycled. Without this a cached handle could outlive the process
    /// it was opened for and quietly keep serving reads and writes to the dead
    /// object while the caller believed it had moved on to the new owner of the
    /// same pid.
    creation: u64,
}

static HANDLE_CACHE: std::sync::Mutex<Option<CachedHandle>> = std::sync::Mutex::new(None);

/// When the process behind `h` was created, or `None` if the handle is dead.
fn creation_time(h: HANDLE) -> Option<u64> {
    let (mut c, mut e, mut k, mut u) = (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
    unsafe { GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) }.ok()?;
    Some(((c.dwHighDateTime as u64) << 32) | c.dwLowDateTime as u64)
}

/// Handle to `pid`, reusing the cached one when it is still the same process.
///
/// The returned handle belongs to the cache -- callers must NOT close it. Code
/// that needs to own its handle (the allocation paths, which open once and
/// close once) should keep using [`open_handle`].
fn cached_handle(pid: i32) -> Result<HANDLE, Box<dyn std::error::Error>> {
    let mut cache = match HANDLE_CACHE.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };

    if let Some(c) = cache.as_ref() {
        if c.pid == pid {
            // A query on a handle we already hold, against reopening the same
            // process every time. Cheap, and it is what makes the reuse safe.
            if creation_time(c.handle.0) == Some(c.creation) {
                eprintln!("[mm] cache hit pid={pid} handle={:?}", c.handle.0);
                return Ok(c.handle.0);
            }
            // Same pid, different process: the old one exited and the pid was
            // recycled. Fall through and reopen against the new owner.
        }
    }

    // Drop the previous handle only once we know we are replacing it, so a
    // failed open leaves the cached one alone.
    eprintln!("[mm] cache miss pid={pid} holding={:?}", cache.as_ref().map(|c| (c.pid, c.handle.0, c.creation)));
    if let Ok(h) = open_handle(pid) {
        eprintln!("[mm] opened fresh handle {:?} for pid {pid}", h);
        let stale = cache.replace(CachedHandle { pid, handle: SendHandle(h), creation: creation_time(h).unwrap_or(0) });
        if let Some(s) = stale {
            eprintln!("[mm] cache: EVICT+CLOSE handle {:?} (pid {})", s.handle.0, s.pid);
            let _ = unsafe { CloseHandle(s.handle.0) };
        }
        return Ok(h);
    }

    // Open failed. If we were holding a handle for this same pid it is stale
    // anyway, so release it rather than let it sit there.
    if cache.as_ref().is_some_and(|c| c.pid == pid) {
        if let Some(s) = cache.take() {
            let _ = unsafe { CloseHandle(s.handle.0) };
        }
    }
    open_handle(pid)
}

/// Drop the cached handle for `pid`, if it is the one cached.
///
/// Not needed for correctness -- a stale entry is detected and replaced on the
/// next access -- but it lets a detach hand the handle back promptly instead of
/// holding it until some later read happens to come through.
pub fn release_cached_handle(pid: i32) {
    let taken = match HANDLE_CACHE.lock() {
        Ok(mut g) => g.take(),
        Err(p) => p.into_inner().take(),
    };
    eprintln!("[mm] release_cached_handle({pid}) holding={:?}", taken.as_ref().map(|s| (s.pid, s.handle.0)));
    if let Some(s) = taken {
        if s.pid == pid {
            eprintln!("[mm] release: CLOSING handle {:?} for pid {}", s.handle.0, s.pid);
            let _ = unsafe { CloseHandle(s.handle.0) };
        } else {
            // Someone else is being watched now; put it back.
            match HANDLE_CACHE.lock() {
                Ok(mut g) => *g = Some(s),
                Err(p) => *p.into_inner() = Some(s),
            }
        }
    }
}

// â”€â”€ MapsGroup / MemoryMap â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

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
    pub flags: i32,
    pub mapped: bool,
}

impl MemoryMap {
    pub fn new(address: (usize, usize), perms: impl AsRef<str>, offset: usize, dev: impl AsRef<str>, inode: usize, pathname: Option<String>, flags: i32, mapped: bool) -> Self {
        MemoryMap { address, perms: perms.as_ref().to_string(), offset, dev: dev.as_ref().to_string(), inode, pathname, flags, mapped }
    }

    pub fn size(&self) -> usize { self.address.0.abs_diff(self.address.1) }

    fn prot_to_perms(protect: PAGE_PROTECTION_FLAGS) -> String {
        let p = protect.0 & 0xFF;
        match p {
            0x02 => "r--".into(),
            0x04 => "rw-".into(),
            0x08 => "r-w".into(),
            // PAGE_EXECUTE pages are readable on x86-64: a page that is not
            // writable is always readable, whatever its protection says. Reporting
            // them as "--x" made `is_readable()` false, and every scan filters on
            // `perms.contains('r')`, so code in a PAGE_EXECUTE-only section was
            // never scanned at all: a pattern that should have matched found
            // nothing, because its whole section was reported unreadable.
            0x10 => "r-x".into(),
            0x20 => "r-x".into(),
            0x40 => "rwx".into(),
            0x80 => "rwx".into(), // PAGE_EXECUTE_WRITECOPY
            0x01 => "---".into(), // PAGE_NOACCESS
            // PAGE_TARGETS_INVALID and the undocumented values Windows can hand
            // back are reported as unreadable rather than guessed at, so a scan
            // skips them instead of reading whatever lies behind them.
            _ => "---".into(),
        }
    }

    pub fn is_readable(&self) -> bool { self.perms.contains('r') }
    pub fn is_writable(&self) -> bool { self.perms.contains('w') }
    pub fn is_executable(&self) -> bool { self.perms.contains('x') }
    pub fn is_shared(&self) -> bool { false }
    pub fn is_private(&self) -> bool { true }
    pub fn is_anonymous(&self) -> bool { true }
    pub fn is_committed(&self) -> bool { !(self.is_readable() && self.is_writable() && self.is_executable()) }
}

// â”€â”€ read / write â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

pub fn read(pid: i32, address: usize, size: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let h = open_handle(pid)?;
    let mut buffer = vec![0u8; size];
    let mut bytes_read: usize = 0;
    let status = unsafe {
        ZwReadVirtualMemory(
            nt_handle(h),
            address as *mut _,
            buffer.as_mut_ptr() as *mut _,
            size,
            &mut bytes_read,
        )
    };
    let _ = unsafe { CloseHandle(h) };
    if status == 0 {
        Ok(buffer)
    } else {
        Err(format!("ZwReadVirtualMemory at 0x{address:X} failed: 0x{:08X}", status as u32).into())
    }
}

pub fn read_multi(pid: i32, ranges: &[(usize, usize)]) -> Vec<Result<Vec<u8>, Box<dyn std::error::Error>>> {
    let h = match open_handle(pid) {
        Ok(h) => h,
        Err(e) => return ranges.iter().map(|_| Err(e.to_string().into())).collect(),
    };
    let mut results: Vec<Result<Vec<u8>, Box<dyn std::error::Error>>> = Vec::with_capacity(ranges.len());
    for &(address, length) in ranges.iter() {
        let mut buffer = vec![0u8; length];
        let mut bytes_read: usize = 0;
        let status = unsafe {
            ZwReadVirtualMemory(
                nt_handle(h),
                address as *mut _,
                buffer.as_mut_ptr() as *mut _,
                length,
                &mut bytes_read,
            )
        };
        if status == 0 {
            results.push(Ok(buffer));
        } else {
            results.push(Err(format!("ZwReadVirtualMemory at 0x{address:X} failed: 0x{:08X}", status as u32).into()));
        }
    }
    let _ = unsafe { CloseHandle(h) };
    results
}


pub fn write(pid: i32, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let h = cached_handle(pid)?;

    let mut old_protect = PAGE_PROTECTION_FLAGS(0);
    let prot_result = unsafe {
        VirtualProtectEx(h, address as *const _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old_protect)
    };
    if let Err(e) = prot_result {
        return Err(format!("VirtualProtectEx at 0x{address:X} failed: {e}").into());
    }

    let mut bytes_written: usize = 0;
    let status = unsafe {
        ZwWriteVirtualMemory(
            nt_handle(h),
            address as *mut _,
            bytes.as_ptr() as *mut _,
            bytes.len(),
            &mut bytes_written,
        )
    };

    let _ = unsafe { VirtualProtectEx(h, address as *const _, bytes.len(), old_protect, std::ptr::null_mut()) };

    if status == 0 {
        Ok(())
    } else {
        Err(format!("ZwWriteVirtualMemory at 0x{address:X} failed: 0x{:08X}", status as u32).into())
    }
}

// â”€â”€ allocate / deallocate â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

pub fn allocate(pid: i32, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let h = open_handle(pid)?;
    let alloc_type = MEM_COMMIT | MEM_RESERVE;
    let result = unsafe { VirtualAllocEx(h, None, size, alloc_type, PAGE_EXECUTE_READWRITE) };
    let _ = unsafe { CloseHandle(h) };
    if result.is_null() {
        Err(format!("VirtualAllocEx(size={size}) failed: {}", std::io::Error::last_os_error()).into())
    } else {
        Ok(result as u64)
    }
}

pub fn deallocate(pid: i32, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
    let h = open_handle(pid)?;
    let result = unsafe { VirtualFreeEx(h, address as *mut _, size, MEM_RELEASE) };
    let _ = unsafe { CloseHandle(h) };
    result.map_err(|e| format!("VirtualFreeEx(addr=0x{address:X}, size={size}) failed: {e}").into())
}

pub fn allocate_paused(pid: i32, size: usize, hint_addr: Option<u64>) -> Result<u64, Box<dyn std::error::Error>> {
    let h = open_handle(pid)?;
    let alloc_type = MEM_COMMIT | MEM_RESERVE;
    let addr = hint_addr.map(|a| a as *const c_void);
    let result = unsafe { VirtualAllocEx(h, addr, size, alloc_type, PAGE_EXECUTE_READWRITE) };
    let _ = unsafe { CloseHandle(h) };
    if result.is_null() {
        Err(format!("VirtualAllocEx(size={size}, hint={hint_addr:?}) failed: {}", std::io::Error::last_os_error()).into())
    } else {
        Ok(result as u64)
    }
}

pub fn allocate_near(pid: i32, target_addr: u64, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let h = open_handle(pid)?;
    let alloc_type_with_top = windows::Win32::System::Memory::VIRTUAL_ALLOCATION_TYPE(
        (MEM_COMMIT | MEM_RESERVE).0 | MEM_TOP_DOWN,
    );

    let free_regions = maps(pid, MapsGroup::Free)?;
    let min = target_addr.saturating_sub(0x7FFF_FFFF);
    let max = target_addr.saturating_add(0x8000_0000);
    let alloc_size = size as u64;

    for region in &free_regions {
        let start = region.address.0 as u64;
        let end = region.address.1 as u64;
        if end - start < alloc_size { continue; }
        if end <= min || start >= max { continue; }

        let sub_start = start.max(min);
        let sub_end = end.min(max);
        if sub_end <= sub_start || sub_end - sub_start < alloc_size { continue; }

        let mut alloc_addr = sub_end.saturating_sub(alloc_size);
        alloc_addr = alloc_addr & !0xFFF;
        if alloc_addr < sub_start {
            alloc_addr = sub_start.next_multiple_of(0x1000);
        }
        if alloc_addr + alloc_size > sub_end { continue; }

        let result = unsafe { VirtualAllocEx(h, Some(alloc_addr as *const c_void), size as usize, alloc_type_with_top, PAGE_EXECUTE_READWRITE) };
        if !result.is_null() {
            let addr = result as u64;
            let _ = unsafe { CloseHandle(h) };
            return Ok(addr);
        }
    }

    let _ = unsafe { CloseHandle(h) };
    allocate(pid, size)
}

pub fn try_allocate_near(pid: i32, target_addr: u64, size: usize) -> Option<u64> {
    let h = open_handle(pid).ok()?;
    let alloc_type_with_top = windows::Win32::System::Memory::VIRTUAL_ALLOCATION_TYPE(
        (MEM_COMMIT | MEM_RESERVE).0 | MEM_TOP_DOWN,
    );

    let free_regions = maps(pid, MapsGroup::Free).ok()?;
    let min = target_addr.saturating_sub(0x7FFF_FFFF);
    let max = target_addr.saturating_add(0x8000_0000);
    let alloc_size = size as u64;

    for region in &free_regions {
        let start = region.address.0 as u64;
        let end = region.address.1 as u64;
        if end - start < alloc_size { continue; }
        if end <= min || start >= max { continue; }

        let sub_start = start.max(min);
        let sub_end = end.min(max);
        if sub_end <= sub_start || sub_end - sub_start < alloc_size { continue; }

        let mut alloc_addr = sub_end.saturating_sub(alloc_size);
        alloc_addr = alloc_addr & !0xFFF;
        if alloc_addr < sub_start {
            alloc_addr = sub_start.next_multiple_of(0x1000);
        }
        if alloc_addr + alloc_size > sub_end { continue; }

        let result = unsafe { VirtualAllocEx(h, Some(alloc_addr as *const c_void), size as usize, alloc_type_with_top, PAGE_EXECUTE_READWRITE) };
        if !result.is_null() {
            let addr = result as u64;
            let _ = unsafe { CloseHandle(h) };
            return Some(addr);
        }
    }

    let _ = unsafe { CloseHandle(h) };
    None
}

pub fn deallocate_paused(pid: i32, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
    deallocate(pid, address, size)
}

// â”€â”€ maps â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

const USER_SPACE_END: usize = 0x7FFFFFFFFFFF;

pub fn maps(pid: i32, group: MapsGroup) -> io::Result<VecDeque<MemoryMap>> {
    let h = cached_handle(pid).map_err(|e| io::Error::new(io::ErrorKind::Other, format!("{e}")))?;
    let mut maps = VecDeque::new();

    let mut address = 0usize;
    let mut last_end = 0usize;

    loop {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let result = unsafe {
            VirtualQueryEx(h, Some(address as *const c_void), &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>())
        };
        if result == 0 {
            break;
        }

        let base = mbi.BaseAddress as usize;
        let region_size = mbi.RegionSize;
        let next_address = base + region_size;

        let protect_val = mbi.Protect.0 & 0xFF;
        let is_guard = mbi.Protect.0 & PAGE_GUARD.0 != 0;
        let is_noaccess = protect_val == PAGE_NOACCESS.0;
        let is_readable = !is_guard && !is_noaccess && protect_val != 0;

        match group {
            MapsGroup::All | MapsGroup::Free => {
                if base > last_end {
                    let mut free_mmap = MemoryMap::default();
                    free_mmap.address = (last_end, base);
                    maps.push_back(free_mmap);
                }
                // Unlike /proc/maps, VirtualQueryEx reports free blocks as
                // regions too (State == MEM_FREE) and they are contiguous with
                // their neighbours, so the `base > last_end` gap check above
                // never sees them. Without this, MapsGroup::Free degenerates to
                // just the tail of the address space and allocate_near can never
                // find a free region near the target.
                if mbi.State == MEM_FREE {
                    let mut free_mmap = MemoryMap::default();
                    free_mmap.address = (base, next_address);
                    maps.push_back(free_mmap);
                }
                last_end = next_address;

                if group == MapsGroup::All && is_readable {
                    let mmap = MemoryMap::new(
                        (base, next_address),
                        MemoryMap::prot_to_perms(mbi.Protect),
                        0,
                        "",
                        0,
                        None,
                        mbi.Protect.0 as i32,
                        true,
                    );
                    maps.push_back(mmap);
                }
            }
            MapsGroup::Used => {
                if is_readable {
                    let mmap = MemoryMap::new(
                        (base, next_address),
                        MemoryMap::prot_to_perms(mbi.Protect),
                        0,
                        "",
                        0,
                        None,
                        mbi.Protect.0 as i32,
                        true,
                    );
                    maps.push_back(mmap);
                }
            }
        }

        if next_address <= address || next_address >= USER_SPACE_END {
            break;
        }
        address = next_address;
    }

    let _ = unsafe { CloseHandle(h) };

    if group == MapsGroup::All || group == MapsGroup::Free {
        if last_end < USER_SPACE_END {
            let mut free_mmap = MemoryMap::default();
            free_mmap.address = (last_end, USER_SPACE_END);
            maps.push_back(free_mmap);
        }
    }

    Ok(maps)
}

