//! The Vulkan/DXVK render backend.
//!
//! Unlike the OpenGL backend, this one does not own the device it draws with.
//! The overlay is injected into a target that already has an instance, a device and
//! a swapchain, and those exist only because the target made them; the overlay
//! borrows them.  The device and swapchain are captured from Wine's acquire thunk
//! every frame (see [`crate::wine`]), so they are correct even though injection
//! happens long after they were created.
//!
//! # What can be rebuilt, and what cannot
//!
//! Everything the renderer needs *around* the borrowed device can be built by the
//! overlay: a command pool, a render pass, image views and framebuffers over the
//! target's swapchain images.  The one thing that cannot be recovered after the
//! fact is the swapchain's format, because no Vulkan call reports the format of
//! an existing swapchain.  The format is captured from the create-swapchain thunk
//! (early injection) or learned by asking for one swapchain recreation (late
//! injection); see [`on_present`].
//!
//! # Drawing
//!
//! Present fires every frame, and by the time it does the target has already
//! acquired the image it is about to show.  The overlay draws into that image
//! rather than acquiring one of its own, using a render pass whose load op is
//! `LOAD` so the target's frame is preserved and ImGui is composited on top.  The
//! real present then runs as if the overlay were not there.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use ash::vk;
use ash::vk::Handle;

/// Write a fixed diagnostic to the target's stderr.
///
/// Deliberately not `eprintln!`: this runs inside the target's present, and the
/// formatting machinery's allocation and locking are the last thing that should
/// run there.  A single `write` of a static string cannot fail in a way that
/// matters.
use crate::diag::{note, note_hex, once};

/// The overlay's live Vulkan state, once it has bound to the target's device.
static BACKEND: Mutex<Option<Backend>> = Mutex::new(None);

/// How many times binding has failed.
///
/// Each attempt creates a whole Vulkan instance, so a target that cannot be bound
/// is not retried forever.
static INIT_FAILURES: AtomicU32 = AtomicU32::new(0);
const MAX_ATTEMPTS: u32 = 3;

/// Whether the one-shot swapchain recreation has already been requested.
static RECREATE_REQUESTED: AtomicBool = AtomicBool::new(false);

/// The prefix of `VkPresentInfoKHR` the overlay reads.
///
/// Declaring the prefix keeps the field offsets explicit rather than buried in
/// pointer arithmetic; the fields past `pImageIndices` are not needed.
#[repr(C)]
struct PresentInfoPrefix {
  s_type: i32,
  p_next: *const std::ffi::c_void,
  wait_semaphore_count: u32,
  p_wait_semaphores: *const usize,
  swapchain_count: u32,
  p_swapchains: *const usize,
  p_image_indices: *const u32,
  p_results: *const i32,
}

/// The overlay's live Vulkan state: everything it owns, plus the borrowed device
/// and the handles captured from the target.
struct Backend {
  /// The overlay's own instance, created only so the renderer can ask it for the
  /// device's memory properties; the target's instance is not reachable after the
  /// fact.  Destroyed in [`shutdown`].
  instance: ash::Instance,
  /// The target's device, wrapped with dispatch and *not* owned: dropping this
  /// wrapper does not destroy the target's `VkDevice`, which is exactly right.
  device: ash::Device,
  queue: vk::Queue,
  command_pool: vk::CommandPool,
  command_buffer: vk::CommandBuffer,
  fence: vk::Fence,
  render_pass: vk::RenderPass,
  swapchain: vk::SwapchainKHR,
  /// The swapchain's format, kept so a later recreation can tell whether the
  /// render pass and renderer pipeline (both built for one format) are still
  /// usable, which is what lets [`Backend::retarget`] avoid a full rebuild.
  format: vk::Format,
  extent: vk::Extent2D,
  images: Vec<vk::Image>,
  image_views: Vec<vk::ImageView>,
  framebuffers: Vec<vk::Framebuffer>,
  imgui: imgui::Context,
  renderer: imgui_rs_vulkan_renderer::Renderer,
  last_frame: Option<Instant>,
}

// The only `!Send` member is the ImGui context, which holds the clipboard
// binding's raw X11 pointers; those are inert unless the clipboard is used, and
// the overlay never uses it.  Every other member is either plain data or an ash
// handle, and all access goes through `BACKEND`'s mutex, so at most one thread
// is inside the context at a time.  The manual impl is what lets the backend live
// in that mutex at all.
unsafe impl Send for Backend {}

/// One frame: bind the backend if it is not up yet, otherwise draw.
///
/// A `Some` result is a `VkResult` the caller must report to the target *in
/// place of* the one its real present returned -- after that present has run,
/// never instead of it.  The only such result is `VK_ERROR_OUT_OF_DATE_KHR`,
/// used once to make the target recreate its swapchain so the overlay can observe
/// the format on the create thunk.
///
/// Returns `None` in every other case, which means "report the present's own
/// result".
pub fn on_present(queue: usize, present_info: usize) -> Option<i32> {
  let mut guard = match BACKEND.lock() {
    Ok(guard) => guard,
    // A panic in an earlier frame poisoned the lock; the backend is no worse off
    // for it, so the state is used rather than abandoned.
    Err(poisoned) => poisoned.into_inner(),
  };

  // A swapchain recreation invalidates every image view and framebuffer the
  // backend holds.  The acquire thunk records the new handle, so noticing the
  // difference is enough to act before drawing into images the target has
  // destroyed: retarget the live backend, or -- when the format changed and the
  // render pass no longer fits -- drop it and rebuild on the new swapchain.
  let rebind = match guard.as_ref() {
    Some(backend) => {
      let captured = crate::wine::MURAMASA_OVERLAY_SWAPCHAIN.load(Ordering::Acquire);
      captured != 0 && captured != backend.swapchain.as_raw() as usize
    }
    None => false,
  };
  if rebind {
    // A swapchain recreation invalidates only the image views and framebuffers.
    // The instance, device, command objects, ImGui context and renderer pipeline
    // all outlive it, so re-point the live backend when the format is unchanged
    // -- the common case -- and rebuild only when it is not.  A rebuild creates a
    // fresh instance and pipeline inside the target's present, and the overlay is
    // invisible for every frame that takes.
    let captured = crate::wine::MURAMASA_OVERLAY_SWAPCHAIN.load(Ordering::Acquire);
    let packed = crate::wine::MURAMASA_OVERLAY_SWAPCHAIN_EXTENT.load(Ordering::Acquire);
    let format = crate::wine::MURAMASA_OVERLAY_SWAPCHAIN_FORMAT.load(Ordering::Acquire);
    let retargeted = match guard.as_mut() {
      Some(backend) if captured != 0 && packed != 0 && format >= 0 => {
        let extent = vk::Extent2D {
          width: (packed >> 32) as u32,
          height: (packed & 0xffff_ffff) as u32,
        };
        let swapchain = vk::SwapchainKHR::from_raw(captured as u64);
        let ok = unsafe { backend.retarget(swapchain, vk::Format::from_raw(format), extent) }.is_ok();
        if ok {
          note("overlay/vk: swapchain changed, retargeted in place\n");
        }
        ok
      }
      _ => false,
    };
    if !retargeted {
      note("overlay/vk: swapchain changed, rebuilding backend\n");
      *guard = None;
    }
  }

  if let Some(backend) = guard.as_mut() {
    backend.draw(present_info);
    return None;
  }

  if INIT_FAILURES.load(Ordering::Acquire) >= MAX_ATTEMPTS {
    return None;
  }

  // The format and extent come from the create-swapchain thunk.  Format is the
  // gate: without it there is no render pass and no image views, so if it is
  // still unknown the only move is to make the target recreate on the next
  // present, once.
  let format = crate::wine::MURAMASA_OVERLAY_SWAPCHAIN_FORMAT.load(Ordering::Acquire);
  if format < 0 {
    if !RECREATE_REQUESTED.swap(true, Ordering::AcqRel) {
      note("overlay/vk: format unknown, requesting one swapchain recreation\n");
      return Some(vk::Result::ERROR_OUT_OF_DATE_KHR.as_raw());
    }
    return None;
  }
  note("overlay/vk: format captured, binding backend\n");

  let device = crate::wine::MURAMASA_OVERLAY_DEVICE.load(Ordering::Acquire);
  let swapchain = crate::wine::MURAMASA_OVERLAY_SWAPCHAIN.load(Ordering::Acquire);
  let packed = crate::wine::MURAMASA_OVERLAY_SWAPCHAIN_EXTENT.load(Ordering::Acquire);
  if device == 0 || swapchain == 0 || packed == 0 {
    return None;
  }
  let extent = vk::Extent2D {
    width: (packed >> 32) as u32,
    height: (packed & 0xffff_ffff) as u32,
  };

  match unsafe { Backend::new(queue, device, swapchain, format, extent) } {
    Ok(backend) => *guard = Some(backend),
    Err(()) => {
      // A target that cannot be bound will not become bindable; the count stops
      // the overlay trying to create a fresh Vulkan instance every frame.
      INIT_FAILURES.fetch_add(1, Ordering::AcqRel);
    }
  }
  None
}

/// Tear the backend down, leaving the target's Vulkan state untouched.
///
/// Only the overlay's own objects are destroyed; the target's device, swapchain
/// and images are borrowed and must outlive the overlay, so they are left exactly
/// as they were found.
pub fn shutdown() {
  let mut guard = match BACKEND.lock() {
    Ok(guard) => guard,
    Err(poisoned) => poisoned.into_inner(),
  };
  let Some(backend) = guard.take() else {
    return;
  };

  // Take the renderer out first and drop it on its own: it owns pipelines and
  // descriptors on the target's device, and freeing those after the command pool
  // and render pass below would be touching memory that no longer exists.
  let Backend {
    renderer,
    device,
    framebuffers,
    image_views,
    render_pass,
    command_pool,
    fence,
    instance,
    ..
  } = backend;
  drop(renderer);

  unsafe {
    // After the injector has restored the present hook no overlay frame is in
    // flight, so this returns promptly; it exists only so a still-running submit
    // is never racing the frees below.
    let _ = device.device_wait_idle();
    for framebuffer in framebuffers {
      device.destroy_framebuffer(framebuffer, None);
    }
    for view in image_views {
      device.destroy_image_view(view, None);
    }
    device.destroy_render_pass(render_pass, None);
    device.destroy_command_pool(command_pool, None);
    device.destroy_fence(fence, None);
    instance.destroy_instance(None);
  }
}

impl Backend {
  /// Bind to the target's live device and swapchain and build the overlay's own
  /// objects around them.
  ///
  /// # Safety
  ///
  /// `queue`, `device` and `swapchain` must be live handles captured from the
  /// target's own thunks, and `format`/`extent` must describe that swapchain.
  /// They are not validated because there is no way to; passing anything else is
  /// using handles the target does not own.
  unsafe fn new(
    queue: usize,
    device: usize,
    swapchain: usize,
    format: i32,
    extent: vk::Extent2D,
  ) -> Result<Backend, ()> {
    // Resolve the loader the target is already using rather than opening a second
    // one: an instance made through a different loader would hand out physical
    // devices that the target's device does not belong to.
    let get_instance_proc_addr = match unsafe { loader_get_instance_proc_addr() } {
      Some(function) => function,
      None => {
        note("overlay/vk: no vkGetInstanceProcAddr\n");
        return Err(());
      }
    };
    let entry = unsafe {
      ash::Entry::from_static_fn(ash::StaticFn {
        get_instance_proc_addr,
      })
    };

    let app_info = vk::ApplicationInfo::default()
      .application_name(c"muramasa-overlay")
      .api_version(vk::make_api_version(0, 1, 0, 0));
    let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
    let instance = match unsafe { entry.create_instance(&create_info, None) } {
      Ok(instance) => instance,
      Err(_) => {
        note("overlay/vk: create_instance failed\n");
        return Err(());
      }
    };
    note("overlay/vk: instance created\n");
    // From here every failure has to leave the newly-created instance destroyed,
    // so ownership is handed to a guard that does exactly that on an early
    // return.
    let guard = InstanceGuard(Some(instance));

    let physical_devices = match unsafe { guard.get().enumerate_physical_devices() } {
      Ok(devices) if !devices.is_empty() => devices,
      _ => {
        note("overlay/vk: no physical devices\n");
        return Err(());
      }
    };
    note("overlay/vk: physical devices enumerated\n");

    // The handles captured from the target are Wine client objects; the instance
    // above belongs to the host loader, which only understands the host handles
    // behind them.  Translating is what makes `get_device_queue` (and every later
    // call on the borrowed device) legitimate.
    let host_device = crate::wine::muramasa_overlay_host_dispatchable(device);
    let host_queue = crate::wine::muramasa_overlay_host_dispatchable(queue);

    let device_handle = vk::Device::from_raw(host_device as u64);
    let device = unsafe { ash::Device::load(guard.get().fp_v1_0(), device_handle) };
    let queue_handle = vk::Queue::from_raw(host_queue as u64);

    let (physical_device, queue_family) =
      match unsafe { find_queue_family(guard.get(), &device, &physical_devices, queue_handle) } {
        Some(found) => found,
        None => {
          note("overlay/vk: no matching queue family\n");
          return Err(());
        }
      };
    note("overlay/vk: queue family matched\n");

    let format = vk::Format::from_raw(format);
    let swapchain = vk::SwapchainKHR::from_raw(swapchain as u64);

    unsafe {
      build(
        guard,
        device,
        queue_handle,
        physical_device,
        queue_family,
        swapchain,
        format,
        extent,
      )
    }
  }

  /// Re-point the backend at a recreated swapchain without rebuilding the stack.
  ///
  /// A target that recreates its swapchain -- a resolution change, a fullscreen
  /// toggle, a mode switch -- invalidates only the image views and framebuffers.
  /// The instance, device, command pool/buffer, fence, ImGui context and renderer
  /// pipeline are all independent of the swapchain, and a full rebuild recreates
  /// every one of them *inside the target's own present*: the new `VkInstance`
  /// and freshly compiled pipeline make the overlay invisible for every frame
  /// that takes, which is seen as the overlay blinking off.
  ///
  /// `format` must equal the format the render pass and pipeline were built for;
  /// when it does not, there is nothing to reuse and the caller must rebuild.
  /// Returns `Err` on any failure, having destroyed whatever it created, so the
  /// caller's fallback is the existing full rebuild.
  ///
  /// # Safety
  ///
  /// `swapchain` must be a live handle captured from the target's own thunk,
  /// replacing the one this backend was bound to, and `format`/`extent` must
  /// describe it.
  unsafe fn retarget(
    &mut self,
    swapchain: vk::SwapchainKHR,
    format: vk::Format,
    extent: vk::Extent2D,
  ) -> Result<(), ()> {
    if format != self.format {
      return Err(());
    }

    let swapchain_loader = ash::khr::swapchain::Device::new(&self.instance, &self.device);
    // `swapchain` is Wine's wrapper; only the host handle behind it can be
    // queried through the overlay's own instance, exactly as in `build`.
    let host_swapchain = vk::SwapchainKHR::from_raw(crate::wine::muramasa_overlay_host_nondispatchable(
      swapchain.as_raw() as usize,
    ) as u64);
    let images = match unsafe { swapchain_loader.get_swapchain_images(host_swapchain) } {
      Ok(images) if !images.is_empty() => images,
      _ => {
        note("overlay/vk: retarget could not fetch swapchain images\n");
        return Err(());
      }
    };

    // No frame may still be reading the images the old framebuffers name.
    unsafe {
      let _ = self.device.device_wait_idle();
    }

    let subresource_range = vk::ImageSubresourceRange {
      aspect_mask: vk::ImageAspectFlags::COLOR,
      base_mip_level: 0,
      level_count: 1,
      base_array_layer: 0,
      layer_count: 1,
    };
    let mut image_views = Vec::with_capacity(images.len());
    for &image in &images {
      let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(subresource_range);
      match unsafe { self.device.create_image_view(&view_info, None) } {
        Ok(view) => image_views.push(view),
        Err(_) => {
          for view in image_views {
            unsafe { self.device.destroy_image_view(view, None) };
          }
          note("overlay/vk: retarget create_image_view failed\n");
          return Err(());
        }
      }
    }

    let mut framebuffers = Vec::with_capacity(image_views.len());
    for &view in &image_views {
      let attachments = [view];
      let framebuffer_info = vk::FramebufferCreateInfo::default()
        .render_pass(self.render_pass)
        .attachments(&attachments)
        .width(extent.width)
        .height(extent.height)
        .layers(1);
      match unsafe { self.device.create_framebuffer(&framebuffer_info, None) } {
        Ok(framebuffer) => framebuffers.push(framebuffer),
        Err(_) => {
          for framebuffer in framebuffers {
            unsafe { self.device.destroy_framebuffer(framebuffer, None) };
          }
          for view in image_views {
            unsafe { self.device.destroy_image_view(view, None) };
          }
          note("overlay/vk: retarget create_framebuffer failed\n");
          return Err(());
        }
      }
    }

    // Everything new exists, so the old can go: swap first, destroy after, so a
    // failure above never left the backend holding destroyed handles.
    unsafe {
      for framebuffer in std::mem::take(&mut self.framebuffers) {
        self.device.destroy_framebuffer(framebuffer, None);
      }
      for view in std::mem::take(&mut self.image_views) {
        self.device.destroy_image_view(view, None);
      }
    }
    self.images = images;
    self.image_views = image_views;
    self.framebuffers = framebuffers;
    self.swapchain = swapchain;
    self.extent = extent;
    Ok(())
  }

  /// Draw one frame into the image the target is about to present.
  ///
  /// Errors are swallowed deliberately: this runs inside the target's present and
  /// must not abort it.  A frame that fails to draw leaves the backend up and the
  /// next present tries again.
  fn draw(&mut self, present_info: usize) {
    // SAFETY: the target passes a live `VkPresentInfoKHR`, and only fields every
    // valid present fills are read.
    let parsed = unsafe { parse_present(present_info) };
    let Some((image_index, swapchain)) = parsed else {
      once("overlay/vk: present info unreadable; frame presented without the overlay");
      return;
    };
    if swapchain != self.swapchain {
      // The present names a swapchain the backend is not bound to.  `on_present`
      // rebinds before calling in, so reaching here means the target presented on
      // a second swapchain, or changed one between the check and the draw.
      once("overlay/vk: present swapchain differs from the bound one; frame drawn without the overlay");
      return;
    }
    let index = image_index as usize;
    if index >= self.framebuffers.len() {
      // A presented image with no framebuffer: the frame goes out without the
      // overlay.  The framebuffers are built from the swapchain's own images, so
      // this should not happen; report the first one rather than a silent blink.
      once("overlay/vk: presented image index out of range");
      return;
    }
    let image = self.images[index];

    let now = Instant::now();
    let delta = self
      .last_frame
      .map_or(0.0, |previous| (now - previous).as_secs_f32());
    self.last_frame = Some(now);

    // The fields are borrowed separately so the borrowed draw data and the
    // renderer can be alive at the same time without going through `&mut self`.
    let Backend {
      device,
      command_buffer,
      command_pool: _,
      fence,
      render_pass,
      framebuffers,
      extent,
      imgui,
      renderer,
      queue,
      ..
    } = self;

    // Refreshed before the io block, so this frame's widgets are reading one
    // publish rather than last frame's.
    crate::model::refresh();

    let shown = crate::model::shown();
    {
      let io = imgui.io_mut();
      io.display_size = [extent.width as f32, extent.height as f32];
      io.display_framebuffer_scale = [1.0, 1.0];
      io.delta_time = delta;
      // Fed every frame, including while hidden: `shown` is the whole gate, so a
      // hide is what releases the grab.  A second flag that could keep the overlay
      // holding the keyboard while invisible would be exactly the state this
      // avoids.  The swapchain's own extent is handed over as the fallback the
      // window search matches on; this path has no exact window id to offer.
      #[cfg(all(unix, not(target_os = "macos")))]
      crate::input::frame(io, 0, Some([extent.width as f32, extent.height as f32]), shown);
    }
    if !shown {
      // Hidden: the target's image is left exactly as its own present left it.
      // No ImGui frame is built, so nothing is laid out and nothing is drawn.
      return;
    }
    let draw_data = {
      let ui = imgui.new_frame();
      crate::model::build(ui);
      imgui.render()
    };
    if draw_data.total_vtx_count == 0 {
      // Shown, but ImGui produced nothing to draw, so the renderer will return
      // without touching the image and this present goes out without the
      // overlay.  Should not happen while the window is up, so report the first.
      once("overlay/vk: shown frame produced no vertices; frame presented without the overlay");
    }

    let command_buffer = *command_buffer;
    let fence = *fence;
    let render_pass = *render_pass;
    let framebuffer = framebuffers[index];
    let extent = *extent;
    let queue = *queue;

    // SAFETY: every handle belongs to the target's device and is either owned by
    // the overlay (command buffer, fence, render pass, framebuffer) or borrowed
    // and still live (queue, framebuffer's images).
    unsafe {
      if device.reset_fences(&[fence]).is_err() {
        once("overlay/vk: reset_fences failed; frame drawn without the overlay");
        return;
      }
      if device
        .reset_command_buffer(command_buffer, vk::CommandBufferResetFlags::empty())
        .is_err()
      {
        once("overlay/vk: reset_command_buffer failed; frame drawn without the overlay");
        return;
      }
      let begin = vk::CommandBufferBeginInfo::default()
        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
      if device.begin_command_buffer(command_buffer, &begin).is_err() {
        once("overlay/vk: begin_command_buffer failed; frame drawn without the overlay");
        return;
      }

      // The target left the image in the present layout; the render pass wants it
      // as a colour attachment, and it goes back to present at the end.  The
      // target's own work is executed before this command buffer because both
      // were submitted to the same queue.
      barrier(
        device,
        command_buffer,
        image,
        vk::ImageLayout::PRESENT_SRC_KHR,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_READ,
      );

      let clear_values = [vk::ClearValue::default()];
      let begin_render_pass = vk::RenderPassBeginInfo::default()
        .render_pass(render_pass)
        .framebuffer(framebuffer)
        .render_area(vk::Rect2D {
          offset: vk::Offset2D { x: 0, y: 0 },
          extent,
        })
        .clear_values(&clear_values);
      device.cmd_begin_render_pass(
        command_buffer,
        &begin_render_pass,
        vk::SubpassContents::INLINE,
      );
      // A failure here means this frame's draw data could not be uploaded, so the
      // overlay is absent from an image the target is about to present: the
      // visible symptom is a one-frame flicker.  The render pass still has to be
      // ended, so the error is recorded rather than propagated out of the
      // target's present -- reported once, because the cause is what pins it
      // down, not the rate.
      if renderer.cmd_draw(command_buffer, draw_data).is_err() {
        once("overlay/vk: cmd_draw failed; frame presented without the overlay");
      }
      device.cmd_end_render_pass(command_buffer);

      barrier(
        device,
        command_buffer,
        image,
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::PRESENT_SRC_KHR,
        vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
        vk::AccessFlags::empty(),
      );

      if device.end_command_buffer(command_buffer).is_err() {
        once("overlay/vk: end_command_buffer failed; frame drawn without the overlay");
        return;
      }

      let command_buffers = [command_buffer];
      let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
      if device.queue_submit(queue, &[submit], fence).is_err() {
        once("overlay/vk: queue_submit failed; frame drawn without the overlay");
        return;
      }
      // Waiting here keeps the overlay's frame from overlapping the target's
      // next one and guarantees the image is ready before the real present runs.
      let _ = device.wait_for_fences(&[fence], true, u64::MAX);
    }
  }
}

/// Guards the overlay's instance so an early return cannot leak it.
struct InstanceGuard(Option<ash::Instance>);

impl InstanceGuard {
  /// The instance being guarded.
  fn get(&self) -> &ash::Instance {
    // The option is only emptied by `drop` and by the successful hand-off at the
    // end of construction, neither of which can run while this is borrowed.
    self.0.as_ref().expect("instance guard used after take")
  }

  /// Give up ownership so the instance outlives the guard.
  fn take(&mut self) -> Option<ash::Instance> {
    self.0.take()
  }
}

impl Drop for InstanceGuard {
  fn drop(&mut self) {
    if let Some(instance) = self.0.take() {
      unsafe { instance.destroy_instance(None) };
    }
  }
}

/// Find a physical device whose queue at some family is the target's queue.
///
/// The overlay cannot ask a `VkDevice` which physical device it came from, so the
/// pairing is recovered by walking each candidate's families and comparing the
/// target's queue handles to what the candidate enumerates.  On a single-GPU
/// machine this always finds the one device; on a multi-GPU one it binds to the
/// GPU the target is actually presenting on.
unsafe fn find_queue_family(
  instance: &ash::Instance,
  device: &ash::Device,
  candidates: &[vk::PhysicalDevice],
  target_queue: vk::Queue,
) -> Option<(vk::PhysicalDevice, u32)> {
  for &physical_device in candidates {
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    for (index, family) in families.iter().enumerate() {
      if family.queue_count == 0 {
        continue;
      }
      // `get_device_queue` is pure retrieval on a live device, so probing every
      // family is safe, and the queue that comes back is the target's own.
      let queue = unsafe { device.get_device_queue(index as u32, 0) };
      if queue == target_queue {
        return Some((physical_device, index as u32));
      }
    }
  }
  None
}

/// Construct the swapchain-sized objects and the renderer around the borrowed
/// device.
///
/// The instance is still owned by `guard` here; it is only handed to the finished
/// [`Backend`] on success, so a failure at any step destroys it via the guard.
#[allow(clippy::too_many_arguments)]
unsafe fn build(
  mut guard: InstanceGuard,
  device: ash::Device,
  queue: vk::Queue,
  physical_device: vk::PhysicalDevice,
  queue_family: u32,
  swapchain: vk::SwapchainKHR,
  format: vk::Format,
  extent: vk::Extent2D,
) -> Result<Backend, ()> {
  let instance = guard.get();

  let swapchain_loader = ash::khr::swapchain::Device::new(instance, &device);
  // `swapchain` is Wine's wrapper (the handle the target's present info carries);
  // only the host handle behind it can be queried through our own instance.
  let host_swapchain = vk::SwapchainKHR::from_raw(crate::wine::muramasa_overlay_host_nondispatchable(
    swapchain.as_raw() as usize,
  ) as u64);
  let images = match unsafe { swapchain_loader.get_swapchain_images(host_swapchain) } {
    Ok(images) if !images.is_empty() => images,
    Ok(_) => {
      note("overlay/vk: get_swapchain_images returned none\n");
      return Err(());
    }
    Err(error) => {
      note_hex("overlay/vk: get_swapchain_images error ", error.as_raw() as u64);
      return Err(());
    }
  };
  note("overlay/vk: swapchain images fetched\n");

  let pool_info = vk::CommandPoolCreateInfo::default()
    .queue_family_index(queue_family)
    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
  let command_pool = match unsafe { device.create_command_pool(&pool_info, None) } {
    Ok(pool) => pool,
    Err(_) => {
      note("overlay/vk: create_command_pool failed\n");
      return Err(());
    }
  };

  let allocate_info = vk::CommandBufferAllocateInfo::default()
    .command_pool(command_pool)
    .level(vk::CommandBufferLevel::PRIMARY)
    .command_buffer_count(1);
  let command_buffer = match unsafe { device.allocate_command_buffers(&allocate_info) } {
    Ok(buffers) if !buffers.is_empty() => buffers[0],
    _ => {
      note("overlay/vk: allocate_command_buffers failed\n");
      return Err(());
    }
  };

  let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
    Ok(fence) => fence,
    Err(_) => {
      note("overlay/vk: create_fence failed\n");
      return Err(());
    }
  };

  let subresource_range = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
  };
  let mut image_views = Vec::with_capacity(images.len());
  for &image in &images {
    let view_info = vk::ImageViewCreateInfo::default()
      .image(image)
      .view_type(vk::ImageViewType::TYPE_2D)
      .format(format)
      .subresource_range(subresource_range);
    match unsafe { device.create_image_view(&view_info, None) } {
      Ok(view) => image_views.push(view),
      Err(_) => {
        note("overlay/vk: create_image_view failed\n");
        return Err(());
      }
    }
  }

  let render_pass = match unsafe { create_render_pass(&device, format) } {
    Ok(render_pass) => render_pass,
    Err(_) => {
      note("overlay/vk: create_render_pass failed\n");
      return Err(());
    }
  };

  // The renderer is the one consumer that wants the instance: it asks for the
  // device's memory properties to size its allocator.  The instance used here is
  // the overlay's own, matched above to the GPU the target is drawing on.
  let mut imgui = imgui::Context::create();
  let renderer = match imgui_rs_vulkan_renderer::Renderer::with_default_allocator(
    instance,
    physical_device,
    device.clone(),
    queue,
    command_pool,
    render_pass,
    &mut imgui,
    None,
  ) {
    Ok(renderer) => renderer,
    Err(_) => {
      note("overlay/vk: renderer init failed\n");
      return Err(());
    }
  };
  note("overlay/vk: renderer created\n");

  let mut framebuffers = Vec::with_capacity(image_views.len());
  for &view in &image_views {
    let attachments = [view];
    let framebuffer_info = vk::FramebufferCreateInfo::default()
      .render_pass(render_pass)
      .attachments(&attachments)
      .width(extent.width)
      .height(extent.height)
      .layers(1);
    match unsafe { device.create_framebuffer(&framebuffer_info, None) } {
      Ok(framebuffer) => framebuffers.push(framebuffer),
      Err(_) => {
        note("overlay/vk: create_framebuffer failed\n");
        return Err(());
      }
    }
  }

  // All fallible work is done; the instance is now owned by the backend rather
  // than the guard.
  let instance = guard.take().expect("instance guard emptied early");
  note("overlay/vk: backend bound\n");
  Ok(Backend {
    instance,
    device,
    queue,
    command_pool,
    command_buffer,
    fence,
    render_pass,
    swapchain,
    format,
    extent,
    images,
    image_views,
    framebuffers,
    imgui,
    renderer,
    last_frame: None,
  })
}

/// Build the render pass the overlay draws through.
///
/// One colour attachment, loaded rather than cleared so the target's frame shows
/// through, and with both the initial and final layout left as a colour
/// attachment because the overlay performs the present-layout transitions itself
/// with explicit barriers.  The subpass dependency carries the target's
/// attachment writes in, which the barrier alone does not express.
unsafe fn create_render_pass(
  device: &ash::Device,
  format: vk::Format,
) -> Result<vk::RenderPass, vk::Result> {
  let attachment = vk::AttachmentDescription::default()
    .format(format)
    .samples(vk::SampleCountFlags::TYPE_1)
    .load_op(vk::AttachmentLoadOp::LOAD)
    .store_op(vk::AttachmentStoreOp::STORE)
    .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
    .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
    .initial_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
    .final_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
  let attachments = [attachment];

  let color_reference = vk::AttachmentReference {
    attachment: 0,
    layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
  };
  let color_references = [color_reference];
  let subpass = vk::SubpassDescription::default()
    .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
    .color_attachments(&color_references);
  let subpasses = [subpass];

  let incoming = vk::SubpassDependency::default()
    .src_subpass(vk::SUBPASS_EXTERNAL)
    .dst_subpass(0)
    .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
    .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
    .dst_access_mask(
      vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::COLOR_ATTACHMENT_READ,
    );
  let dependencies = [incoming];

  let render_pass_info = vk::RenderPassCreateInfo::default()
    .attachments(&attachments)
    .subpasses(&subpasses)
    .dependencies(&dependencies);
  unsafe { device.create_render_pass(&render_pass_info, None) }
}

/// Record a layout transition for one whole colour image.
///
/// The colour-attachment stage is both source and destination for the incoming
/// transition, and the outgoing one only has to be visible to presentation.
unsafe fn barrier(
  device: &ash::Device,
  command_buffer: vk::CommandBuffer,
  image: vk::Image,
  old_layout: vk::ImageLayout,
  new_layout: vk::ImageLayout,
  src_access: vk::AccessFlags,
  dst_access: vk::AccessFlags,
) {
  let barrier = vk::ImageMemoryBarrier::default()
    .src_access_mask(src_access)
    .dst_access_mask(dst_access)
    .old_layout(old_layout)
    .new_layout(new_layout)
    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
    .image(image)
    .subresource_range(vk::ImageSubresourceRange {
      aspect_mask: vk::ImageAspectFlags::COLOR,
      base_mip_level: 0,
      level_count: 1,
      base_array_layer: 0,
      layer_count: 1,
    });
  unsafe {
    device.cmd_pipeline_barrier(
      command_buffer,
      vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
      vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
      vk::DependencyFlags::empty(),
      &[],
      &[],
      &[barrier],
    );
  }
}

/// Read the swapchain and image index out of a `VkPresentInfoKHR`.
///
/// # Safety
///
/// `present_info` must be null or a valid `VkPresentInfoKHR` pointer.
unsafe fn parse_present(present_info: usize) -> Option<(u32, vk::SwapchainKHR)> {
  if present_info == 0 {
    return None;
  }
  let info = unsafe { &*(present_info as *const PresentInfoPrefix) };
  if info.swapchain_count == 0 || info.p_swapchains.is_null() || info.p_image_indices.is_null() {
    return None;
  }
  let swapchain = vk::SwapchainKHR::from_raw(unsafe { *info.p_swapchains } as u64);
  let image_index = unsafe { *info.p_image_indices };
  Some((image_index, swapchain))
}

/// Capacity of the mapped-object path we copy out of `/proc/self/maps`.
#[cfg(unix)]
const LOADER_PATH_CAPACITY: usize = 1024;

/// Paths of the Vulkan loaders mapped into the process, split by origin.
#[cfg(unix)]
#[derive(Clone, Copy)]
struct LoaderPaths {
  host: [libc::c_char; LOADER_PATH_CAPACITY],
  other: [libc::c_char; LOADER_PATH_CAPACITY],
}

/// `dl_iterate_phdr` callback: record the first mapped `libvulkan.so`, keeping
/// the host's copy separate because that is the one Wine's display driver uses.
#[cfg(unix)]
unsafe extern "C" fn find_mapped_loader(
  info: *mut libc::dl_phdr_info,
  _size: libc::size_t,
  data: *mut libc::c_void,
) -> libc::c_int {
  // SAFETY: the loader passes a live `dl_phdr_info` for the duration of the
  // call, and `data` is the `LoaderPaths` the caller handed to `dl_iterate_phdr`.
  let info = unsafe { &*info };
  if info.dlpi_name.is_null() {
    return 0;
  }
  let name = unsafe { std::ffi::CStr::from_ptr(info.dlpi_name) };
  let bytes = name.to_bytes();
  if !bytes.windows(b"libvulkan.so".len()).any(|w| w == b"libvulkan.so") {
    return 0;
  }
  let host = bytes.windows(b"/run/host/".len()).any(|w| w == b"/run/host/");
  // SAFETY: `data` is the `LoaderPaths` pointer the caller passed, still alive.
  let paths = unsafe { &mut *(data as *mut LoaderPaths) };
  let slot = if host { &mut paths.host } else { &mut paths.other };
  if slot[0] != 0 {
    return 0;
  }
  let length = bytes.len().min(LOADER_PATH_CAPACITY - 1);
  unsafe {
    std::ptr::copy_nonoverlapping(
      bytes.as_ptr() as *const libc::c_char,
      slot.as_mut_ptr(),
      length,
    );
  }
  0
}

/// Resolve `vkGetInstanceProcAddr` from the loader the target is already using.
///
/// Inside a Steam Linux Runtime container `dlopen("libvulkan.so.1")` resolves to
/// the runtime's own loader, but Wine's display driver loads the *host* loader
/// (`/run/host/usr/lib/libvulkan.so.*`) and the target's device belongs to that
/// one.  A second loader's instance does not know that device, so
/// `vkGetDeviceQueue` is handed an invalid handle and the loader terminates the
/// process.  The mapped loader's in-process path identifies the exact object
/// Wine loaded, so it is preferred; the soname fallbacks cover a target where
/// nothing has been mapped yet.
#[cfg(unix)]
unsafe fn loader_get_instance_proc_addr() -> Option<vk::PFN_vkGetInstanceProcAddr> {
  if let Some(function) = unsafe { mapped_loader() } {
    return Some(function);
  }
  let mut symbol = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"vkGetInstanceProcAddr".as_ptr()) };
  if symbol.is_null() {
    let library = unsafe {
      libc::dlopen(
        c"libvulkan.so.1".as_ptr(),
        libc::RTLD_NOW | libc::RTLD_GLOBAL,
      )
    };
    if library.is_null() {
      return None;
    }
    symbol = unsafe { libc::dlsym(library, c"vkGetInstanceProcAddr".as_ptr()) };
  }
  if symbol.is_null() {
    return None;
  }
  Some(unsafe { std::mem::transmute(symbol) })
}

/// Resolve `vkGetInstanceProcAddr` out of `vulkan-1.dll`.
///
/// Unlike Unix there is no host-vs-runtime ambiguity to resolve: Windows has a
/// single loader, named `vulkan-1.dll`, which is the module the target imported
/// its entry points from.  Loading it by name and taking the export is the whole
/// job.
#[cfg(windows)]
unsafe fn loader_get_instance_proc_addr() -> Option<vk::PFN_vkGetInstanceProcAddr> {
  #[link(name = "kernel32")]
  unsafe extern "system" {
    fn LoadLibraryA(name: *const u8) -> *mut std::ffi::c_void;
    fn GetProcAddress(module: *mut std::ffi::c_void, name: *const u8) -> *const std::ffi::c_void;
  }

  let module = unsafe { LoadLibraryA(c"vulkan-1.dll".as_ptr().cast()) };
  if module.is_null() {
    return None;
  }
  let symbol = unsafe { GetProcAddress(module, c"vkGetInstanceProcAddr".as_ptr().cast()) };
  if symbol.is_null() {
    return None;
  }
  Some(unsafe { std::mem::transmute(symbol) })
}

/// Re-open the Vulkan loader already mapped into the process and take its
/// `vkGetInstanceProcAddr`.
#[cfg(unix)]
unsafe fn mapped_loader() -> Option<vk::PFN_vkGetInstanceProcAddr> {
  let mut paths = LoaderPaths {
    host: [0; LOADER_PATH_CAPACITY],
    other: [0; LOADER_PATH_CAPACITY],
  };
  unsafe {
    libc::dl_iterate_phdr(
      Some(find_mapped_loader),
      &mut paths as *mut _ as *mut libc::c_void,
    );
  }
  let path = if paths.host[0] != 0 {
    paths.host.as_ptr()
  } else if paths.other[0] != 0 {
    paths.other.as_ptr()
  } else {
    return None;
  };
  if let Ok(text) = unsafe { std::ffi::CStr::from_ptr(path) }.to_str() {
    note("overlay/vk: loader ");
    note(text);
    note("\n");
  }
  let library = unsafe { libc::dlopen(path, libc::RTLD_NOW | libc::RTLD_GLOBAL) };
  if library.is_null() {
    return None;
  }
  let symbol = unsafe { libc::dlsym(library, c"vkGetInstanceProcAddr".as_ptr()) };
  if symbol.is_null() {
    return None;
  }
  Some(unsafe { std::mem::transmute(symbol) })
}