use std::collections::VecDeque;
use std::io;

use mach2::kern_return::KERN_SUCCESS;
use mach2::mach_port::mach_port_deallocate;
use mach2::port::MACH_PORT_NULL;
use mach2::traps::{mach_task_self, task_for_pid};
use mach2::vm::{mach_vm_allocate, mach_vm_deallocate, mach_vm_protect, mach_vm_read_overwrite, mach_vm_region, mach_vm_write};
use mach2::vm_prot::{VM_PROT_EXECUTE, VM_PROT_READ, VM_PROT_WRITE};
use mach2::vm_region::{vm_region_basic_info_data_64_t, VM_REGION_BASIC_INFO_64};
use mach2::vm_statistics::{VM_FLAGS_ANYWHERE, VM_FLAGS_FIXED};
use mach2::vm_types::{mach_vm_address_t, mach_vm_size_t};

const VM_REGION_BASIC_INFO_COUNT_64: u32 = 8;

fn task_port(pid: i32) -> Result<u32, Box<dyn std::error::Error>> {
    let mut task: u32 = MACH_PORT_NULL;
    let kr = unsafe { task_for_pid(mach_task_self(), pid, &mut task) };
    if kr == KERN_SUCCESS {
        Ok(task)
    } else {
        Err(format!("task_for_pid({pid}) failed: 0x{kr:X} (need root?)").into())
    }
}

fn release_task(task: u32) {
    unsafe { mach_port_deallocate(mach_task_self(), task); }
}

// ── MapsGroup / MemoryMap ────────────────────────────────────────────────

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

    fn prot_to_perms(prot: i32) -> String {
        let mut s = String::with_capacity(3);
        if prot & VM_PROT_READ != 0 { s.push('r'); } else { s.push('-'); }
        if prot & VM_PROT_WRITE != 0 { s.push('w'); } else { s.push('-'); }
        if prot & VM_PROT_EXECUTE != 0 { s.push('x'); } else { s.push('-'); }
        s
    }

    pub fn is_readable(&self) -> bool { self.perms.contains('r') }
    pub fn is_writable(&self) -> bool { self.perms.contains('w') }
    pub fn is_executable(&self) -> bool { self.perms.contains('x') }
    pub fn is_shared(&self) -> bool { false }
    pub fn is_private(&self) -> bool { true }
    pub fn is_anonymous(&self) -> bool { true }
    pub fn is_committed(&self) -> bool { !(self.is_readable() && self.is_writable() && self.is_executable()) }
}

// ── read / write ─────────────────────────────────────────────────────────

pub fn read(pid: i32, address: usize, size: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let task = task_port(pid)?;
    let mut buffer = vec![0u8; size];
    let mut out_size: mach_vm_size_t = 0;
    let kr = unsafe {
        mach_vm_read_overwrite(
            task,
            address as mach_vm_address_t,
            size as mach_vm_size_t,
            buffer.as_mut_ptr() as mach_vm_address_t,
            &mut out_size,
        )
    };
    release_task(task);
    if kr == KERN_SUCCESS && out_size as usize >= size {
        Ok(buffer)
    } else {
        Err(format!("mach_vm_read_overwrite at 0x{address:X} failed: 0x{kr:X}").into())
    }
}

pub fn read_multi(pid: i32, ranges: &[(usize, usize)]) -> Vec<Result<Vec<u8>, Box<dyn std::error::Error>>> {
    ranges.iter().map(|&(address, length)| read(pid, address, length)).collect()
}

pub fn write(pid: i32, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    let task = task_port(pid)?;

    let kr = unsafe {
        mach_vm_write(
            task,
            address as mach_vm_address_t,
            bytes.as_ptr() as usize,
            bytes.len() as u32,
        )
    };

    if kr == KERN_SUCCESS {
        release_task(task);
        return Ok(());
    }

    unsafe {
        mach_vm_protect(
            task,
            address as mach_vm_address_t,
            bytes.len() as mach_vm_size_t,
            0,
            VM_PROT_READ | VM_PROT_WRITE | VM_PROT_EXECUTE,
        );
    }

    let kr = unsafe {
        mach_vm_write(
            task,
            address as mach_vm_address_t,
            bytes.as_ptr() as usize,
            bytes.len() as u32,
        )
    };

    unsafe {
        mach_vm_protect(
            task,
            address as mach_vm_address_t,
            bytes.len() as mach_vm_size_t,
            0,
            VM_PROT_READ | VM_PROT_EXECUTE,
        );
    }

    release_task(task);

    if kr == KERN_SUCCESS {
        Ok(())
    } else {
        Err(format!("mach_vm_write at 0x{address:X} failed: 0x{kr:X}").into())
    }
}

// ── allocate / deallocate ────────────────────────────────────────────────

pub fn allocate(pid: i32, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let task = task_port(pid)?;
    let mut address: mach_vm_address_t = 0;
    let kr = unsafe {
        mach_vm_allocate(
            task,
            &mut address,
            size as mach_vm_size_t,
            VM_FLAGS_ANYWHERE,
        )
    };
    release_task(task);
    if kr == KERN_SUCCESS {
        Ok(address)
    } else {
        Err(format!("mach_vm_allocate(size={size}) failed: 0x{kr:X}").into())
    }
}

pub fn deallocate(pid: i32, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
    let task = task_port(pid)?;
    let kr = unsafe {
        mach_vm_deallocate(
            task,
            address as mach_vm_address_t,
            size as mach_vm_size_t,
        )
    };
    release_task(task);
    if kr == KERN_SUCCESS {
        Ok(())
    } else {
        Err(format!("mach_vm_deallocate(addr=0x{address:X}, size={size}) failed: 0x{kr:X}").into())
    }
}

pub fn allocate_paused(pid: i32, size: usize, hint_addr: Option<u64>) -> Result<u64, Box<dyn std::error::Error>> {
    let task = task_port(pid)?;
    let mut address: mach_vm_address_t = hint_addr.unwrap_or(0);
    let flags = if hint_addr.is_some() { VM_FLAGS_FIXED } else { VM_FLAGS_ANYWHERE };
    let kr = unsafe {
        mach_vm_allocate(
            task,
            &mut address,
            size as mach_vm_size_t,
            flags,
        )
    };
    if kr == KERN_SUCCESS {
        release_task(task);
        return Ok(address);
    }

    let mut address: mach_vm_address_t = 0;
    let kr = unsafe {
        mach_vm_allocate(
            task,
            &mut address,
            size as mach_vm_size_t,
            VM_FLAGS_ANYWHERE,
        )
    };
    release_task(task);
    if kr == KERN_SUCCESS {
        Ok(address)
    } else {
        Err(format!("mach_vm_allocate(size={size}) failed: 0x{kr:X}").into())
    }
}

pub fn allocate_near(pid: i32, target_addr: u64, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
    let task = task_port(pid)?;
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

        let mut addr = alloc_addr;
        let kr = unsafe {
            mach_vm_allocate(
                task,
                &mut addr,
                alloc_size,
                VM_FLAGS_FIXED,
            )
        };
        if kr == KERN_SUCCESS {
            release_task(task);
            return Ok(addr);
        }
    }

    let _ = release_task(task);
    allocate(pid, size)
}

pub fn try_allocate_near(pid: i32, target_addr: u64, size: usize) -> Option<u64> {
    let task = task_port(pid).ok()?;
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

        let mut addr = alloc_addr;
        let kr = unsafe {
            mach_vm_allocate(
                task,
                &mut addr,
                alloc_size,
                VM_FLAGS_FIXED,
            )
        };
        if kr == KERN_SUCCESS {
            release_task(task);
            return Some(addr);
        }
    }

    release_task(task);
    None
}

pub fn deallocate_paused(pid: i32, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
    deallocate(pid, address, size)
}

// ── maps ─────────────────────────────────────────────────────────────────

const USER_SPACE_END: usize = 0x7FFFFFFFFFFF;

pub fn maps(pid: i32, group: MapsGroup) -> io::Result<VecDeque<MemoryMap>> {
    let task = task_port(pid).map_err(|e| io::Error::new(io::ErrorKind::Other, format!("{e}")))?;
    let mut maps = VecDeque::new();

    let mut address: mach_vm_address_t = 0;
    let mut last_end: usize = 0;

    loop {
        let mut size: mach_vm_size_t = 0;
        let mut info = unsafe { std::mem::zeroed::<vm_region_basic_info_data_64_t>() };
        let mut count = VM_REGION_BASIC_INFO_COUNT_64;
        let mut object_name: u32 = 0;

        let prev_address = address;

        let kr = unsafe {
            mach_vm_region(
                task,
                &mut address,
                &mut size,
                VM_REGION_BASIC_INFO_64,
                &mut info as *mut _ as *mut _,
                &mut count,
                &mut object_name,
            )
        };

        if kr != KERN_SUCCESS || address <= prev_address {
            break;
        }

        let base = address as usize;
        let region_size = size as usize;
        let next_address = base + region_size;
        let prot = info.protection;
        let is_readable = prot & VM_PROT_READ != 0;

        match group {
            MapsGroup::All | MapsGroup::Free => {
                if base > last_end {
                    let mut free_mmap = MemoryMap::default();
                    free_mmap.address = (last_end, base);
                    maps.push_back(free_mmap);
                }

                last_end = next_address;

                if group == MapsGroup::All && is_readable {
                    let mmap = MemoryMap::new(
                        (base, next_address),
                        MemoryMap::prot_to_perms(prot),
                        info.offset as usize,
                        "",
                        0,
                        None,
                        prot,
                        true,
                    );
                    maps.push_back(mmap);
                }
            }
            MapsGroup::Used => {
                if is_readable {
                    let mmap = MemoryMap::new(
                        (base, next_address),
                        MemoryMap::prot_to_perms(prot),
                        info.offset as usize,
                        "",
                        0,
                        None,
                        prot,
                        true,
                    );
                    maps.push_back(mmap);
                }
            }
        }

        if next_address >= USER_SPACE_END {
            break;
        }
        address = next_address as mach_vm_address_t;
    }

    release_task(task);

    if group == MapsGroup::All || group == MapsGroup::Free {
        if last_end < USER_SPACE_END {
            let mut free_mmap = MemoryMap::default();
            free_mmap.address = (last_end, USER_SPACE_END);
            maps.push_back(free_mmap);
        }
    }

    Ok(maps)
}
