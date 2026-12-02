//! The Wine/Proton entry point.
//!
//! A Proton target that renders through DXVK never calls the loader's exported
//! `vk*` functions from the target's side: DXVK resolves those once and reaches the
//! host through Wine's generated PE->unix thunks.  So the present that an overlay
//! has to ride on is [`muramasa_overlay_present_wine`], which the injector points
//! `thunk64_vkQueuePresentKHR` at with an inline hook.
//!
//! That solves *drawing* for late injection, because present fires every frame,
//! but it does not solve *setup*: by the time a user attaches, the target has long
//! since created its instance, device and swapchain, so hooks on the creation
//! thunks would never fire.  The two thunks below fill that gap.
//!
//! `thunk64_vkAcquireNextImageKHR` carries the `VkDevice` and the
//! `VkSwapchainKHR` on every frame, which is everything the renderer needs to
//! *find* the objects it will draw into.  `thunk64_vkCreateSwapchainKHR` carries
//! the format and extent, which the render pass has to match.  If injection is
//! early enough the create hook sees the swapchain outright; if it is late, the
//! format is learned from a one-shot forced recreation (see the Vulkan backend).
//!
//! # Why these are unconditional
//!
//! The OpenGL backend this crate grew from is only compiled with `opengl`, but
//! the Wine thunks are not an OpenGL concept: a DXVK target has no GL context at
//! all.  Holding the Wine hooks behind the GL feature would make the one path
//! that actually works on the target impossible to build without also pulling in
//! a renderer it can never use.

use std::sync::atomic::{AtomicI32, AtomicU64, AtomicUsize, Ordering};

use crate::Inflight;

/// The trampoline that resumes Wine's real present thunk, written by the injector.
///
/// The injector is the only side that knows where the trampoline landed, so it
/// publishes the address here as data rather than the overlay looking it up.
/// Zero until injection writes it; the hook below cannot run before that, because
/// nothing calls it until injection has already planted the jump that reaches it.
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_REAL_PRESENT: AtomicUsize = AtomicUsize::new(0);

/// The trampoline that resumes Wine's real acquire thunk, written by the injector.
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_REAL_ACQUIRE: AtomicUsize = AtomicUsize::new(0);

/// The trampoline that resumes Wine's real create-swapchain thunk.
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_REAL_CREATE_SWAPCHAIN: AtomicUsize = AtomicUsize::new(0);

/// The `VkDevice` the target most recently acquired an image on.
///
/// Written on the acquire path, which runs every frame, so it is correct within a
/// frame even when injection happened long after the device was created.  The
/// Vulkan backend reads it to know which device to record into.
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_DEVICE: AtomicUsize = AtomicUsize::new(0);

/// The `VkSwapchainKHR` the target most recently acquired an image from.
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_SWAPCHAIN: AtomicUsize = AtomicUsize::new(0);

/// The swapchain's `VkFormat`, or `-1` until it is known.
///
/// A `VkFormat` is a small non-negative enum, so `-1` is a safe "unknown" marker
/// that cannot be confused with a real format.
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_SWAPCHAIN_FORMAT: AtomicI32 = AtomicI32::new(-1);

/// The swapchain extent as `(width << 32) | height`.
///
/// Packed into one word so a reader sees a single coherent value; two atomic
/// stores could be observed torn.
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_SWAPCHAIN_EXTENT: AtomicU64 = AtomicU64::new(0);

/// Byte offset of the second field in Wine's Vulkan object headers.
///
/// Both `struct vulkan_client_object` (`loader_magic`, `unix_handle`) and the
/// unix `struct vulkan_object` (`host_handle`, `client_handle`) open with two
/// `UINT64` fields.  They stay 64-bit on i386, so the second is at offset 8 on
/// every architecture; computing it as `size_of::<usize>()` read the zeroed high
/// half of the first field there and translated nothing.
const WINE_OBJECT_SECOND_FIELD: usize = 8;

/// Read the second 64-bit field of a Wine Vulkan object header.
#[inline]
fn wine_object_second_field(handle: usize) -> u64 {
  unsafe { std::ptr::read_unaligned((handle + WINE_OBJECT_SECOND_FIELD) as *const u64) }
}

/// Translate a dispatchable the target handed us into the host handle behind it.
///
/// Wine does not give the application a host `VkDevice` or `VkQueue`.  It gives it
/// its own client object: the first 64-bit field is `loader_magic` and the second
/// is `unix_handle`, a pointer to Wine's unix object, whose first 64-bit field is
/// the host handle (this is the mapping `vulkan_device_from_handle`/
/// `vulkan_queue_from_handle` perform inside Wine).  The overlay's own instance
/// comes from the host loader, which has never heard of the client object, so a
/// client handle used against it is rejected -- `vkGetDeviceQueue` reports "Invalid
/// device" and the loader can abort the target.
///
/// A handle that is not a client object (already a host handle, or a small
/// non-dispatchable value) is returned unchanged, so this is safe to apply blindly.
#[unsafe(no_mangle)]
pub fn muramasa_overlay_host_dispatchable(handle: usize) -> usize {
  /// `VULKAN_ICD_MAGIC_VALUE`, the marker Wine writes into a client object.
  const VULKAN_ICD_MAGIC_VALUE: usize = 0x01cdc0de;

  // Dispatchable handles are always pointers; a small value cannot be one and
  // dereferencing it would fault.
  if handle < 0x1_0000 {
    return handle;
  }
  let client_magic = unsafe { *(handle as *const usize) };
  if client_magic != VULKAN_ICD_MAGIC_VALUE {
    return handle;
  }
  let unix_handle = wine_object_second_field(handle);
  if unix_handle == 0 {
    return handle;
  }
  unsafe { *((unix_handle as usize) as *const usize) }
}

/// Translate a non-dispatchable handle the target handed us into the host handle.
///
/// Wine wraps objects such as `VkSwapchainKHR` in its own unix object too, but the
/// layout differs from a dispatchable: the first 64-bit field is the host handle and
/// the second points back at the wrapper itself (`vulkan_object_init` sets
/// `client_handle` to its own address).  Only the host handle is meaningful to the
/// host loader, so the wrapper has to be peeled off before a borrowed swapchain can
/// be queried.  The self-reference makes the test exact: anything that is not one
/// of these wrappers is returned unchanged.
#[unsafe(no_mangle)]
pub fn muramasa_overlay_host_nondispatchable(handle: usize) -> usize {
  if handle < 0x1_0000 {
    return handle;
  }
  let host_handle = unsafe { *(handle as *const usize) };
  let self_reference = wine_object_second_field(handle) as usize;
  if self_reference == handle {
    host_handle
  } else {
    handle
  }
}

/// Resume a Wine thunk through the trampoline the injector published.
///
/// # Safety
///
/// `slot` must be the data symbol matching `args`: the injector only ever writes
/// a trampoline whose target takes the same argument block and returns the same
/// `VkResult`.  A zero slot means injection has not finished, which is not an
/// error the caller can fix, so the call is dropped rather than guessed at.
#[inline]
unsafe fn forward(slot: &AtomicUsize, args: *mut usize) -> i32 {
  let real = slot.load(Ordering::Acquire);
  if real == 0 {
    return 0;
  }
  let real: unsafe extern "C" fn(*mut usize) -> i32 = unsafe { std::mem::transmute(real) };
  unsafe { real(args) }
}

/// Wine's present thunk, re-pointed at us by the injector.
///
/// `args[0]` is the `VkQueue`, `args[1]` the `VkPresentInfoKHR`; Wine's thunks take
/// one pointer to an argument block rather than the Vulkan calling convention.
/// The real thunk still has to run, and it is reached through
/// [`MURAMASA_OVERLAY_REAL_PRESENT`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn muramasa_overlay_present_wine(args: *mut usize) -> i32 {
  let _inflight = Inflight::enter();
  // The Vulkan backend may want to answer the target with
  // `VK_ERROR_OUT_OF_DATE_KHR` once, to make it recreate the swapchain so the
  // overlay can see the format.  The variable lives outside the closure so that
  // answer survives the unwind guard; it is written to the result slot after the
  // real present has run (see below).
  #[allow(unused_mut)]
  let mut answer: Option<i32> = None;
  let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    if args.is_null() {
      return;
    }
    // The renderer gets its chance before the real present: it draws into the
    // image the target already acquired, so anything submitted after the present
    // would be a frame late.
    #[cfg(feature = "vulkan")]
    {
      let queue = unsafe { *args };
      let present_info = unsafe { *args.add(1) };
      answer = crate::vk::on_present(queue, present_info);
    }

    if let Some(state) = crate::model::region() {
      // Counted even when nothing is drawn yet, so the host can tell the hook
      // fired rather than the overlay being quiet.
      state.frames.fetch_add(1, Ordering::Release);
      state.entered.fetch_add(1, Ordering::Release);
    }
  }));

  // The real present always runs, even when the backend wants to answer the
  // target with `VK_ERROR_OUT_OF_DATE_KHR`.  Skipping it looks tempting -- the
  // answer is only a lie about the result anyway -- but it deadlocks the target:
  // the real present is what makes the driver perform the queue operations that
  // go with it (consuming the present wait-semaphore and signalling the
  // swapchain-present fence), and DXVK's presenter decides `fenceSignaled` from
  // the *result* of a present it believes ran.  A present that is answered
  // OUT_OF_DATE without having run leaves that fence unsignalled, and the next
  // frame's `destroySwapchain` waits on it forever.
  //
  // Wine's thunk is `NTSTATUS WINAPI`, not the raw Vulkan entry point: it stashes
  // the real `VkResult` in the params block the PE stub handed it and returns
  // `STATUS_SUCCESS`.  The PE stub calls `ExitProcess(3)` on any non-zero status,
  // so the answer must be written to the result slot -- never returned.  For
  // `vkQueuePresentKHR` that slot is `struct vkQueuePresentKHR_params::result`:
  // queue at 0, `pPresentInfo` at 4 (i386) / 8 (x86-64), the result after it.
  let forwarded = unsafe { forward(&MURAMASA_OVERLAY_REAL_PRESENT, args) };
  if let Some(result) = answer {
    // Only rewrite a present that actually succeeded.  A negative result is a
    // real failure (device lost) that the target still has to see.
    if !args.is_null() {
      let slot = unsafe { &mut *(args.add(2) as *mut i32) };
      if *slot >= 0 {
        *slot = result;
      }
    }
  }
  forwarded
}

/// Wine's acquire thunk, re-pointed at us by the injector.
///
/// Every frame the target acquires the next swapchain image, and the call carries
/// both the `VkDevice` and the `VkSwapchainKHR`.  Capturing them here is what lets
/// the overlay work when it is injected into an already-running target: the create
/// calls are long past, but these two handles are still handed out every frame.
///
/// The capture is unconditional; the return value is simply forwarded.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn muramasa_overlay_acquire_wine(args: *mut usize) -> i32 {
  let _inflight = Inflight::enter();
  if !args.is_null() {
    let device = unsafe { *args };
    // Wine does not pass the Vulkan scalars through verbatim: it packs them
    // into a thunk parameter block in which a non-dispatchable handle like
    // `VkSwapchainKHR` is a 64-bit field.  `VkDevice` is a dispatchable
    // handle, so it occupies the first word and leaves four bytes of padding
    // on i386 (eight bytes of device on x86-64, which needs no padding).  The
    // swapchain therefore starts at byte offset eight on *both* widths, and
    // `args.add(1)` -- four bytes on i386 -- reads that padding instead.
    let swapchain = unsafe { args.cast::<u64>().add(1).read_unaligned() } as usize;
    if device != 0 && MURAMASA_OVERLAY_DEVICE.swap(device, Ordering::Release) == 0 {
      #[cfg(feature = "vulkan")]
      crate::diag::note("overlay/wine: acquire captured the live device\n");
    }
    if swapchain != 0 {
      MURAMASA_OVERLAY_SWAPCHAIN.store(swapchain, Ordering::Release);
    }
  }
  unsafe { forward(&MURAMASA_OVERLAY_REAL_ACQUIRE, args) }
}

/// Wine's create-swapchain thunk.
///
/// `args[0]` is the `VkDevice`, `args[1]` a `VkSwapchainCreateInfoKHR*`, and
/// `args[3]` the out-parameter the created handle is written to.  The format and
/// extent are read straight out of the create info, which is the only place they
/// are stated; there is no Vulkan call that asks an existing swapchain its
/// format.  Reading them means matching the target's Windows layout, which
/// [`SwapchainCreateInfo`] documents and asserts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn muramasa_overlay_create_swapchain_wine(args: *mut usize) -> i32 {
  let _inflight = Inflight::enter();
  if !args.is_null() {
    let create_info = unsafe { *args.add(1) } as *const SwapchainCreateInfo;
    if !create_info.is_null() {
      let info = unsafe { &*create_info };
      if info.image_format >= 0
        && MURAMASA_OVERLAY_SWAPCHAIN_FORMAT.swap(info.image_format, Ordering::Release) < 0
      {
        #[cfg(feature = "vulkan")]
        crate::diag::note("overlay/wine: create captured the swapchain format\n");
      }
      // A zero extent is what a create info that defers the size to the surface
      // looks like; storing it would throw away an extent an earlier create got
      // right, and a zero-sized render pass draws nothing.
      if info.extent_width != 0 && info.extent_height != 0 {
        let packed = (u64::from(info.extent_width) << 32) | u64::from(info.extent_height);
        MURAMASA_OVERLAY_SWAPCHAIN_EXTENT.store(packed, Ordering::Release);
      }
    }
    if MURAMASA_OVERLAY_DEVICE.load(Ordering::Acquire) == 0 {
      MURAMASA_OVERLAY_DEVICE.store(unsafe { *args }, Ordering::Release);
    }
  }

  let forwarded = unsafe { forward(&MURAMASA_OVERLAY_REAL_CREATE_SWAPCHAIN, args) };

  // Wine's thunk returns `NTSTATUS`, always `STATUS_SUCCESS` -- the real
  // `VkResult` is stashed in the parameter block behind the out-parameter.  It
  // has to be read from there: gating on the returned value instead would always
  // pass, and a failed create would publish whatever stale handle the
  // out-parameter still held.  `args[4]` is the result on both widths because the
  // four fields before it -- device, create info, allocator, out-parameter -- are
  // all pointer-sized.
  if !args.is_null() && (unsafe { *(args.add(4) as *const i32) }) == 0 {
    let out = unsafe { *args.add(3) } as *const u64;
    if !out.is_null() {
      // The out-parameter points at a `VkSwapchainKHR`, a 64-bit handle on both
      // widths; the overlay only needs the value, so it is narrowed to `usize`.
      let swapchain = unsafe { out.read_unaligned() } as usize;
      if swapchain != 0 {
        MURAMASA_OVERLAY_SWAPCHAIN.store(swapchain, Ordering::Release);
      }
    }
  }
  forwarded
}

/// The prefix of `VkSwapchainCreateInfoKHR` the overlay reads.
///
/// Only the fields up to the extent are declared.  The layout is fixed by the
/// Vulkan headers; declaring more would invite trusting fields the overlay never
/// checks, and declaring less would leave the extent unreadable.
///
/// The catch is that the target's structure is laid out by the *Windows* ABI,
/// where the 64-bit `VkSurfaceKHR` is eight-byte aligned, while this mirror is
/// compiled with the host ABI of the machine the overlay is built for.  On
/// x86-64 the two agree, but on i386 the host aligns a `u64` to four, which
/// slides every field after `flags` down by four bytes -- and the overlay then
/// reads the colour space as the format and the format as the extent.  The
/// explicit pad restores the guest layout on the narrow target, and the
/// assertions below fail the build if either layout ever drifts.
///
/// Offsets, read out of the field loads in Wine's own `winevulkan.so`:
///
/// | field           | i386 | x86-64 |
/// |-----------------|------|--------|
/// | `sType`         | 0x00 | 0x00   |
/// | `pNext`         | 0x04 | 0x08   |
/// | `flags`         | 0x08 | 0x10   |
/// | `surface`       | 0x10 | 0x18   |
/// | `minImageCount` | 0x18 | 0x20   |
/// | `imageFormat`   | 0x1c | 0x24   |
/// | `imageExtent`   | 0x24 | 0x2c   |
#[repr(C)]
struct SwapchainCreateInfo {
  s_type: i32,
  p_next: *const std::ffi::c_void,
  flags: u32,
  /// Guest-ABI padding ahead of the eight-byte-aligned `surface`.  x86-64 gets
  /// the same four bytes for free, because `pNext` is eight bytes there.
  #[cfg(target_pointer_width = "32")]
  pad_before_surface: u32,
  surface: u64,
  min_image_count: u32,
  image_format: i32,
  image_color_space: i32,
  extent_width: u32,
  extent_height: u32,
}

// The mirror above is correct only if it reproduces the Windows layout, which the
// host ABI does not guarantee.  Keeping the check compile-time means a later
// field edit that moves `imageFormat` or the extent stops the build instead of
// quietly handing the renderer someone else's numbers a frame later.
const _: () = {
  use std::mem::offset_of;
  let (surface, format, extent) = if cfg!(target_pointer_width = "64") {
    (0x18, 0x24, 0x2c)
  } else {
    (0x10, 0x1c, 0x24)
  };
  assert!(offset_of!(SwapchainCreateInfo, surface) == surface);
  assert!(offset_of!(SwapchainCreateInfo, image_format) == format);
  assert!(offset_of!(SwapchainCreateInfo, extent_width) == extent);
  assert!(offset_of!(SwapchainCreateInfo, extent_height) == extent + 4);
};