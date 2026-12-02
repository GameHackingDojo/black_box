use windows::Win32::Foundation::HANDLE;

// pub fn wide_str(str: impl AsRef<std::path::Path>) -> Vec<u16> {
//   use std::os::windows::ffi::OsStrExt;
//   str.as_ref().as_os_str().encode_wide().chain(Some(0)).collect()
// }

#[derive(Debug, Clone)]
pub struct Handle {
  pub handle: HANDLE, // Raw handle pointer
}

impl Handle {
  /// Creates a new Handle
  pub fn new(handle: HANDLE) -> Self { Self { handle } }

  /// Returns the raw handle
  pub fn as_raw(&self) -> HANDLE { self.handle }
}

// Safety: This Handle wrapper is only intended for kernel handles (like events,
// mutexes, semaphores) that are documented by Microsoft as thread-safe.
// The user must ensure only compatible handle types are wrapped.
unsafe impl Send for Handle {}

// Safety: Read-only access to the underlying HANDLE value is thread-safe since
// it's just an opaque pointer. External synchronization for handle operations
// (SetEvent, WaitForSingleObject, etc.) is the caller's responsibility.
unsafe impl Sync for Handle {}

impl From<HANDLE> for Handle {
  fn from(value: HANDLE) -> Self { Handle::new(value) }
}

impl Default for Handle {
  fn default() -> Self { Self { handle: HANDLE(std::ptr::null_mut()) } }
}

#[cfg(target_os = "windows")]
mod platform {
  use crate::PageFlags;
  use windows::Win32::System::Memory::*;

  pub fn from_native(protect: PAGE_PROTECTION_FLAGS) -> PageFlags {
    let mut flags = PageFlags::empty();

    let readable = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    let writable = PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
    let executable = PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;

    // Windows stores modifiers in the high byte
    let base = PAGE_PROTECTION_FLAGS(protect.0 & 0xFF);

    if readable.contains(base) {
      flags |= PageFlags::READ;
    }
    if writable.contains(base) {
      flags |= PageFlags::WRITE;
    }
    if executable.contains(base) {
      flags |= PageFlags::EXECUTE;
    }
    if protect.contains(PAGE_GUARD) {
      flags |= PageFlags::GUARD;
    }

    flags
  }
}
