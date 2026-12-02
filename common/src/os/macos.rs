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

#[cfg(target_os = "macos")]
mod platform {
  use crate::PageFlags;
  use mach2::vm_prot::*;

  pub fn from_vm_prot(prot: vm_prot_t) -> PageFlags {
    let mut flags = PageFlags::empty();
    if prot & VM_PROT_READ != 0 {
      flags |= PageFlags::READ;
    }
    if prot & VM_PROT_WRITE != 0 {
      flags |= PageFlags::WRITE;
    }
    if prot & VM_PROT_EXECUTE != 0 {
      flags |= PageFlags::EXECUTE;
    }
    flags
  }
}
