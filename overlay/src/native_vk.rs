//! Native Vulkan hooks, shared by Linux and Windows.
//!
//! The Wine path ([`crate::wine`]) reaches the target's host through Wine's
//! generated PE->unix thunks, which the injector patches by name.  A native
//! target has no such layer: the target calls the loader's exported `vk*` entry
//! points, so the injector redirects the slot that holds them -- the ELF GOT on
//! Linux, the PE IAT on Windows -- to the functions below, which carry the
//! **real** Vulkan signatures.
//!
//! Drawing is unchanged.  The overlay still borrows the target's `VkDevice` and
//! swapchain and [`crate::vk`] is shared verbatim between the two paths — the
//! only difference is where the captured handles come from and that native
//! handles need no PE->host translation (the translation helpers in
//! [`crate::wine`] are identity for a handle that is not one of Wine's client
//! objects).
//!
//! Capture is spread over the entry points the backend needs:
//!
//! * `vkGetInstanceProcAddr`/`vkGetDeviceProcAddr` hand out the wrappers below,
//!   which is how a target that resolves its entry points through the loader
//!   (rather than linking them directly) still gets hooked.
//!
//! # When each mechanism applies
//!
//! The two entry-point groups cover different injection timings.  A target that
//! links the loader and calls `vkQueuePresentKHR` through its own GOT slot is
//! caught whenever the injector rewrites that slot, early or late, because the
//! target reads it afresh every frame.  A target that resolves its entry points
//! through `vkGetInstanceProcAddr`/`vkGetDeviceProcAddr` and then caches the
//! answers is only caught by the proc-addr wrappers *before* it caches them —
//! that is, by an early injection (the auto-inject that arms when the Vulkan
//! loader appears), not by an attach to an already-rendering process.  Both
//! paths are kept because both shapes exist in the wild.

use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::Inflight;

/// Resolve a real entry point out of the loader already mapped into the process.
///
/// `RTLD_DEFAULT`, because a manually mapped image never enters glibc's
/// `link_map`: there is no "next library after us" to ask `RTLD_NEXT` for, and
/// the loader's own export is what the target was calling before the injector
/// rewrote its GOT slots.  The lookup cannot resolve back to this image, because
/// this image is not in the search scope.
#[cfg(unix)]
unsafe fn real(name: &CStr) -> *const c_void {
  unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) }
}

/// Resolve a real entry point out of `vulkan-1.dll`.
///
/// Windows has no `RTLD_DEFAULT`, so the loader module is named explicitly.
/// `GetProcAddress` against `vulkan-1.dll` returns the loader's own entry points,
/// never this image's same-named exports, because the search is confined to that
/// module.
#[cfg(windows)]
unsafe fn real(name: &CStr) -> *const c_void {
  #[link(name = "kernel32")]
  unsafe extern "system" {
    fn LoadLibraryA(name: *const u8) -> *mut c_void;
    fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
  }

  /// The loader module, loaded once.
  static LOADER: AtomicUsize = AtomicUsize::new(0);

  let mut module = LOADER.load(Ordering::Acquire) as *mut c_void;
  if module.is_null() {
    module = unsafe { LoadLibraryA(c"vulkan-1.dll".as_ptr().cast()) };
    if !module.is_null() {
      LOADER.store(module as usize, Ordering::Release);
    }
  }
  if module.is_null() {
    return std::ptr::null();
  }
  unsafe { GetProcAddress(module, name.as_ptr().cast()) }
}

/// A cached real entry point, resolved on first use.
fn cached(slot: &AtomicUsize, name: &CStr) -> *const c_void {
  let hit = slot.load(Ordering::Acquire);
  if hit != 0 {
    return hit as *const c_void;
  }
  let pointer = unsafe { real(name) };
  if !pointer.is_null() {
    slot.store(pointer as usize, Ordering::Release);
  }
  pointer
}

static REAL_PRESENT: AtomicUsize = AtomicUsize::new(0);
static REAL_ACQUIRE: AtomicUsize = AtomicUsize::new(0);
static REAL_CREATE: AtomicUsize = AtomicUsize::new(0);
static REAL_GIPA: AtomicUsize = AtomicUsize::new(0);
static REAL_GDPA: AtomicUsize = AtomicUsize::new(0);

/// Record the live device, the first time one is seen.
///
/// First-write-wins: the device cannot change for the life of a process, and an
/// acquire or proc-addr call arriving before the create hook must not overwrite
/// the real handle with something else.
fn capture_device(device: usize) {
  if device != 0 {
    let _ = crate::wine::MURAMASA_OVERLAY_DEVICE.compare_exchange(
      0,
      device,
      Ordering::AcqRel,
      Ordering::Acquire,
    );
  }
}

/// The prefix of `VkSwapchainCreateInfoKHR` the overlay reads.
///
/// Same shape as the Wine capture's: only the fields up to the extent are
/// declared, because they are the only ones the overlay uses and trusting more
/// would invite reading a field it never checks.
#[repr(C)]
struct SwapchainCreateInfo {
  s_type: i32,
  p_next: *const c_void,
  flags: u32,
  surface: usize,
  min_image_count: u32,
  image_format: i32,
  image_color_space: i32,
  extent_width: u32,
  extent_height: u32,
}

/// Native `vkQueuePresentKHR`.
///
/// Draw into the image the target already acquired, then forward — unless the
/// backend answers instead (once, with `VK_ERROR_OUT_OF_DATE_KHR`, to make the
/// target recreate its swapchain so the format can be captured).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vkQueuePresentKHR(queue: usize, present_info: *const c_void) -> i32 {
  let _inflight = Inflight::enter();
  let mut answer: Option<i32> = None;
  // A panic here would unwind out of the target's own present, which is an
  // abort; a frame without the overlay is preferable.
  let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    answer = crate::vk::on_present(queue, present_info as usize);
    if let Some(state) = crate::model::region() {
      // Counted even when nothing is drawn yet, so the host can tell the hook
      // fired rather than the overlay being quiet.
      state.frames.fetch_add(1, Ordering::Release);
      state.entered.fetch_add(1, Ordering::Release);
    }
  }));

  if let Some(result) = answer {
    return result;
  }

  let pointer = cached(&REAL_PRESENT, c"vkQueuePresentKHR");
  if pointer.is_null() {
    return 0;
  }
  let real: unsafe extern "C" fn(usize, *const c_void) -> i32 =
    unsafe { std::mem::transmute(pointer) };
  unsafe { real(queue, present_info) }
}

/// Native `vkAcquireNextImageKHR`: capture the live device and swapchain.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vkAcquireNextImageKHR(
  device: usize,
  swapchain: usize,
  timeout: u64,
  semaphore: usize,
  fence: usize,
  image_index: *mut u32,
) -> i32 {
  capture_device(device);
  if swapchain != 0 {
    crate::wine::MURAMASA_OVERLAY_SWAPCHAIN.store(swapchain, Ordering::Release);
  }

  let pointer = cached(&REAL_ACQUIRE, c"vkAcquireNextImageKHR");
  if pointer.is_null() {
    return -1;
  }
  let real: unsafe extern "C" fn(usize, usize, u64, usize, usize, *mut u32) -> i32 =
    unsafe { std::mem::transmute(pointer) };
  unsafe { real(device, swapchain, timeout, semaphore, fence, image_index) }
}

/// Native `vkCreateSwapchainKHR`: capture the format and extent, and the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vkCreateSwapchainKHR(
  device: usize,
  create_info: *const c_void,
  allocator: *const c_void,
  swapchain: *mut usize,
) -> i32 {
  capture_device(device);
  if !create_info.is_null() {
    let info = unsafe { &*(create_info as *const SwapchainCreateInfo) };
    // Stored unconditionally rather than first-wins: a swapchain can be
    // recreated with a new format (HDR toggled on, say), and the backend has to
    // follow it.  The backend notices the new swapchain handle and rebinds.
    if info.image_format >= 0 {
      crate::wine::MURAMASA_OVERLAY_SWAPCHAIN_FORMAT.store(info.image_format, Ordering::Release);
    }
    let packed = (u64::from(info.extent_width) << 32) | u64::from(info.extent_height);
    crate::wine::MURAMASA_OVERLAY_SWAPCHAIN_EXTENT.store(packed, Ordering::Release);
  }

  let pointer = cached(&REAL_CREATE, c"vkCreateSwapchainKHR");
  if pointer.is_null() {
    return -1;
  }
  let real: unsafe extern "C" fn(usize, *const c_void, *const c_void, *mut usize) -> i32 =
    unsafe { std::mem::transmute(pointer) };
  let result = unsafe { real(device, create_info, allocator, swapchain) };

  // The out-parameter is only meaningful once the real call has succeeded.
  if result == 0 && !swapchain.is_null() {
    let created = unsafe { *swapchain };
    if created != 0 {
      crate::wine::MURAMASA_OVERLAY_SWAPCHAIN.store(created, Ordering::Release);
    }
  }
  result
}

/// Native `vkGetInstanceProcAddr`.
///
/// Names the overlay draws from are handed back as its own wrappers, so a target
/// that resolves present/acquire/create through the loader still reaches them.
/// Everything else is forwarded untouched.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vkGetInstanceProcAddr(instance: usize, p_name: *const c_char) -> *mut c_void {
  if p_name.is_null() {
    return std::ptr::null_mut();
  }
  let name = unsafe { CStr::from_ptr(p_name) }.to_bytes();
  match name {
    // Handing back our own proc-addr keeps a target that bootstraps through it
    // (ask for `vkGetInstanceProcAddr`, then use the answer for everything)
    // inside the hook: without this arm the loader's real pointer is returned
    // and every later lookup bypasses us.
    b"vkGetInstanceProcAddr" => return vkGetInstanceProcAddr as *mut c_void,
    b"vkQueuePresentKHR" | b"vkQueuePresentKHR2" => return vkQueuePresentKHR as *mut c_void,
    b"vkAcquireNextImageKHR" => return vkAcquireNextImageKHR as *mut c_void,
    b"vkCreateSwapchainKHR" => return vkCreateSwapchainKHR as *mut c_void,
    b"vkGetDeviceProcAddr" => return vkGetDeviceProcAddr as *mut c_void,
    _ => {}
  }
  let pointer = cached(&REAL_GIPA, c"vkGetInstanceProcAddr");
  if pointer.is_null() {
    return std::ptr::null_mut();
  }
  let real: unsafe extern "C" fn(usize, *const c_char) -> *mut c_void =
    unsafe { std::mem::transmute(pointer) };
  unsafe { real(instance, p_name) }
}

/// Native `vkGetDeviceProcAddr`: capture the device and hand out our wrappers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vkGetDeviceProcAddr(device: usize, p_name: *const c_char) -> *mut c_void {
  capture_device(device);
  if p_name.is_null() {
    return std::ptr::null_mut();
  }
  let name = unsafe { CStr::from_ptr(p_name) }.to_bytes();
  match name {
    // Same reason as the instance-level arm: a target that calls
    // `vkGetDeviceProcAddr` for `vkGetDeviceProcAddr` and then reuses the answer
    // must not be sent back to the loader.
    b"vkGetDeviceProcAddr" => return vkGetDeviceProcAddr as *mut c_void,
    b"vkQueuePresentKHR" | b"vkQueuePresentKHR2" => return vkQueuePresentKHR as *mut c_void,
    b"vkAcquireNextImageKHR" => return vkAcquireNextImageKHR as *mut c_void,
    b"vkCreateSwapchainKHR" => return vkCreateSwapchainKHR as *mut c_void,
    _ => {}
  }

  let pointer = cached(&REAL_GDPA, c"vkGetDeviceProcAddr");
  if pointer.is_null() {
    return std::ptr::null_mut();
  }
  let real: unsafe extern "C" fn(usize, *const c_char) -> *mut c_void =
    unsafe { std::mem::transmute(pointer) };
  unsafe { real(device, p_name) }
}