use std::os::unix::io::RawFd;

#[derive(Debug, Clone)]
pub struct Handle {
  pub handle: RawFd,
}

impl Handle {
  pub fn new(fd: RawFd) -> Self { Self { handle: fd } }
  pub fn as_raw(&self) -> RawFd { self.handle }
  pub fn is_invalid(&self) -> bool { self.handle < 0 }
}

unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl From<RawFd> for Handle {
  fn from(value: RawFd) -> Self { Handle::new(value) }
}

impl Default for Handle {
  fn default() -> Self { Self { handle: -1 } }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
mod platform {
  use crate::PageFlags;

  /// Build flags from `/proc/self/maps` permission string (`"rwxp"`).
  pub fn from_proc_maps(perms: &str) -> PageFlags {
    let mut flags = PageFlags::empty();
    let b = perms.as_bytes();
    if b.first() == Some(&b'r') {
      flags |= PageFlags::READ;
    }
    if b.get(1) == Some(&b'w') {
      flags |= PageFlags::WRITE;
    }
    if b.get(2) == Some(&b'x') {
      flags |= PageFlags::EXECUTE;
    }
    // Linux has no guard-page bit in maps; callers can set GUARD manually.
    flags
  }

  /// Build flags from `mprotect`/`mmap` `PROT_*` constants.
  pub fn from_prot(prot: i32) -> PageFlags {
    use rustix::mm::ProtFlags;
    let p = ProtFlags::from_bits_retain(prot as _);
    let mut flags = PageFlags::empty();
    if p.contains(ProtFlags::READ) {
      flags |= PageFlags::READ;
    }
    if p.contains(ProtFlags::WRITE) {
      flags |= PageFlags::WRITE;
    }
    if p.contains(ProtFlags::EXEC) {
      flags |= PageFlags::EXECUTE;
    }
    flags
  }
}
