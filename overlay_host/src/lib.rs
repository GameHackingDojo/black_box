//! Host half of overlay *deployment*.
//!
//! The `dbg::overlay` module is the host half of the overlay *protocol* -- it
//! publishes rows and collects toggles through shared memory.  This crate is
//! the other host half: it owns the overlay images, decides which one fits a
//! target, maps it, and takes it back out.  It knows nothing about ImGui or
//! what the overlay draws.
//!
//! # Why one image per backend
//!
//! The overlay's render backend is a crate feature (`opengl`, `vulkan`,
//! `vulkan-native`), so a single `.so` only ever carries one.  Selecting a
//! backend is therefore selecting an image, which is why the images are embedded
//! here ([`Backend::image`]) and why the build script builds each variant
//! separately.
//!
//! # Why detection is a heuristic with a fallback
//!
//! Mapping is what decides whether a guess was right: an image built for the
//! wrong present mechanism exports the wrong hook symbol, the injector finds
//! nothing to redirect, and injection fails *cleanly* (it restores whatever it
//! touched).  [`inject`] leans on that -- it asks [`detect`] for an ordered list
//! of candidates and tries them until one sticks, rather than trusting a name
//! match as the final word.
//!
//! Detection is only reliable once the target has loaded its graphics stack,
//! which is why [`graphics_ready`] exists: a caller doing this automatically at
//! attach should wait for it instead of injecting into a target that has not
//! created a swapchain yet.

#[cfg(target_os = "linux")]
use common::Process;
#[cfg(target_os = "linux")]
use mm::MapsGroup;

/// A render backend the overlay can be built for.
///
/// New backends (native Vulkan, Windows D3D, macOS Metal, ...) are added as
/// variants plus an image; the rest of this crate does not change shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
  /// Wine/Proton DXVK path: the present call is redirected through Wine's
  /// PE->unix thunk and the overlay draws through the target's `VkDevice`.
  Vulkan,
  /// Native Vulkan path: the present call is a slot the injector rewrites -- a
  /// GOT slot on Linux, an IAT slot on Windows -- and the overlay draws through
  /// the target's `VkDevice`, without Wine in the middle.
  VulkanNative,
  /// Native OpenGL path: the present call is a call-site slot the injector
  /// rewrites -- a GOT slot for `glXSwapBuffers`/`eglSwapBuffers` on Unix, an
  /// IAT slot for `wglSwapBuffers`/`SwapBuffers` on Windows -- and the overlay
  /// draws through the target's own GL context.  On macOS there is no import
  /// slot to rewrite, so the overlay instead swizzles
  /// `-[NSOpenGLContext flushBuffer]` and draws into that context's back buffer
  /// before the original flush presents it.
  Opengl,
  /// Native Direct3D path (Windows): the target imports the D3D/DXGI *creation*
  /// functions, and the overlay's same-named exports patch what they hand back
  /// in-place -- the swapchain's `Present` vtable slot for D3D10/D3D11/D3D12,
  /// the device's `Present` slot (reached through `Direct3DCreate9`/
  /// `Direct3DCreate8`) for D3D9/D3D8 -- so `Present` lands in the overlay
  /// renderer.
  D3d,
  /// Native Metal path (macOS): the overlay installs an ObjC method swizzle on
  /// `-[MTLCommandBuffer presentDrawable:]` in the target process and draws into
  /// the command buffer the target is about to present.
  Metal,
}

impl Backend {
  /// Every backend this build can deploy, in no particular order.
  ///
  /// Empty on a platform whose overlay backends do not exist yet, which is how
  /// callers know to say "unsupported here" rather than "not detected".
  pub const ALL: &'static [Backend] = if cfg!(target_os = "linux") {
    &[Backend::Vulkan, Backend::VulkanNative, Backend::Opengl]
  } else if cfg!(target_os = "windows") {
    // Windows carries the native Vulkan, OpenGL/WGL and native D3D images.
    &[Backend::VulkanNative, Backend::Opengl, Backend::D3d]
  } else if cfg!(target_os = "macos") {
    // macOS deploys a swizzling image per present mechanism: Metal for
    // CAMetalLayer targets and OpenGL for NSOpenGLContext ones.
    &[Backend::Metal, Backend::Opengl]
  } else {
    &[]
  };

  /// The feature name this backend is built under, for log lines.
  pub fn id(self) -> &'static str {
    match self {
      Backend::Vulkan => "vulkan",
      Backend::VulkanNative => "vulkan-native",
      Backend::Opengl => "opengl",
      Backend::D3d => "d3d",
      Backend::Metal => "metal",
    }
  }

  /// A short human label for the UI.
  pub fn label(self) -> &'static str {
    match self {
      Backend::Vulkan => "Vulkan (Wine/DXVK)",
      Backend::VulkanNative => "Vulkan (native)",
      Backend::Opengl => "OpenGL",
      Backend::D3d => "Direct3D",
      Backend::Metal => "Metal",
    }
  }

  /// The overlay image for this backend.
  ///
  /// Empty on a platform that does not build it yet.
  pub fn image(self) -> &'static [u8] {
    match self {
      #[cfg(target_os = "linux")]
      Backend::Vulkan => include_bytes!(concat!(env!("OUT_DIR"), "/liboverlay_vk.so")),
      #[cfg(target_os = "linux")]
      Backend::VulkanNative => include_bytes!(concat!(env!("OUT_DIR"), "/liboverlay_vknative.so")),
      #[cfg(target_os = "linux")]
      Backend::Opengl => include_bytes!(concat!(env!("OUT_DIR"), "/liboverlay_gl.so")),
      #[cfg(target_os = "linux")]
      Backend::D3d => &[],
      #[cfg(target_os = "windows")]
      Backend::VulkanNative => include_bytes!(concat!(env!("OUT_DIR"), "/liboverlay_vknative.dll")),
      #[cfg(target_os = "windows")]
      Backend::Opengl => include_bytes!(concat!(env!("OUT_DIR"), "/liboverlay_gl.dll")),
      #[cfg(target_os = "windows")]
      Backend::D3d => include_bytes!(concat!(env!("OUT_DIR"), "/liboverlay_d3d.dll")),
      #[cfg(target_os = "macos")]
      Backend::Metal => include_bytes!(concat!(env!("OUT_DIR"), "/overlay_metal.dylib")),
      #[cfg(target_os = "macos")]
      Backend::Opengl => include_bytes!(concat!(env!("OUT_DIR"), "/overlay_gl.dylib")),
      // Anything a platform does not build an image for answers empty, so
      // detection can still name it but injection has nothing to deploy.
      #[cfg(target_os = "linux")]
      Backend::Metal => &[],
      #[cfg(target_os = "windows")]
      Backend::Vulkan | Backend::Metal => &[],
      #[cfg(target_os = "macos")]
      Backend::Vulkan | Backend::VulkanNative | Backend::D3d => &[],
      #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
      _ => &[],
    }
  }

  /// The i386 overlay image for this backend, for a 32-bit target.
  ///
  /// Empty where no i386 build exists: every non-Linux platform here, and the
  /// Linux backends that have no 32-bit image.  An x86-64 injector driving a
  /// 32-bit Wine/Proton target needs this one -- the host-sized [`image`] cannot
  /// be mapped into it -- so the pair travels together and the injector picks.
  ///
  /// [`image`]: Backend::image
  pub fn image32(self) -> &'static [u8] {
    match self {
      #[cfg(target_os = "linux")]
      Backend::Vulkan => include_bytes!(concat!(env!("OUT_DIR"), "/liboverlay_vk32.so")),
      #[cfg(target_os = "linux")]
      Backend::VulkanNative => include_bytes!(concat!(env!("OUT_DIR"), "/liboverlay_vknative32.so")),
      #[cfg(target_os = "linux")]
      Backend::Opengl => include_bytes!(concat!(env!("OUT_DIR"), "/liboverlay_gl32.so")),
      _ => &[],
    }
  }
}

/// Module names that mean "Wine/Proton", so the Wine present-thunk path applies.
///
/// `ntdll`/`kernel32` mean Wine *on Linux* (a native Linux process has no such
/// modules), but they are always present on Windows, so the Windows list keeps
/// only the names that are Wine-specific there.
#[cfg(target_os = "linux")]
const WINE_MARKERS: &[&str] = &["wine", "ntdll", "kernel32", "kernelbase", "winevulkan"];
#[cfg(not(target_os = "linux"))]
const WINE_MARKERS: &[&str] = &["wine", "winevulkan"];
/// The `dxvk` module itself: a D3D target under Wine/Proton DXVK is a Vulkan
/// target, whatever system D3D modules also happen to be loaded.
const DXVK_MARKERS: &[&str] = &["dxvk"];
/// System D3D modules (`dxgi`/`d3d11`/...).  Together with `wine` this means
/// wined3d/Proton; on a native Windows target it means the target is D3D.
const D3D_MARKERS: &[&str] = &["dxgi", "d3d12", "d3d11", "d3d10", "d3d9", "d3d8"];
/// A native Vulkan loader.
#[cfg(target_os = "linux")]
const NATIVE_VK_MARKERS: &[&str] = &["libvulkan.so"];
#[cfg(windows)]
const NATIVE_VK_MARKERS: &[&str] = &["vulkan-1.dll"];
#[cfg(not(any(target_os = "linux", windows)))]
const NATIVE_VK_MARKERS: &[&str] = &[];
/// GL markers, native or Wine's `opengl32`.
const GL_MARKERS: &[&str] = &["libgl.so", "libglx", "libegl", "opengl32"];
/// Metal markers on macOS.
#[cfg(target_os = "macos")]
const METAL_MARKERS: &[&str] = &["metal", "quartzcore"];
/// The narrower "this process really links Metal" marker, for ranking.
///
/// `METAL_MARKERS` includes `quartzcore` so that `graphics_ready` fires for any
/// CAMetalLayer app, but AppKit links QuartzCore for *every* Cocoa app --
/// including OpenGL ones -- so it is useless for telling a Metal target from a
/// GL one.  Whether Metal.framework itself is mapped is the discriminating
/// signal.
#[cfg(target_os = "macos")]
const MACOS_METAL_MARKERS: &[&str] = &["metal.framework"];
/// Native Apple OpenGL, and only that.
///
/// `GL_MARKERS` deliberately does not cover these names, and must not be
/// widened to: a `libEGL.dylib` in the process is ANGLE, which on macOS presents
/// through Metal, not OpenGL.  What identifies the `NSOpenGLContext` path is the
/// deprecated framework itself.
#[cfg(target_os = "macos")]
const MACOS_GL_MARKERS: &[&str] = &["opengl.framework", "libgl.dylib"];

fn any_matches(paths: &[String], markers: &[&str]) -> bool {
  paths.iter().any(|p| markers.iter().any(|m| p.contains(m)))
}

/// The target's mapped module pathnames, lower-cased, or an empty list when
/// they cannot be read (dead target, no provider).  Never fails: an unreadable
/// map is "nothing detected", which the caller already handles.
#[cfg(target_os = "linux")]
fn module_paths(pid: i32) -> Vec<String> {
  match mm::maps(&Process::Unix(pid), MapsGroup::Used) {
    Ok(maps) => maps.into_iter().filter_map(|m| m.pathname).map(|p| p.to_ascii_lowercase()).collect(),
    Err(_) => Vec::new(),
  }
}

/// The target's loaded modules by name, lower-cased, or empty when the snapshot
/// cannot be taken (dead target, no permission).
///
/// `mm`'s Windows map walk reports no module paths -- `VirtualQueryEx` does not
/// carry them -- so the names come from the Toolhelp module snapshot instead.
/// Basenames are enough for the marker match the caller does.
#[cfg(windows)]
fn module_paths(pid: i32) -> Vec<String> {
  win_modules::names(pid)
}

/// Non-Linux/non-Windows has no overlay backend yet, so nothing is ever detected.
#[cfg(target_os = "macos")]
fn module_paths(pid: i32) -> Vec<String> {
  injector::module_paths(pid).into_iter().map(|p| p.to_ascii_lowercase()).collect()
}

#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
fn module_paths(_pid: i32) -> Vec<String> {
  Vec::new()
}

/// The module list of a process, via `CreateToolhelp32Snapshot`.
///
/// Raw `kernel32` declarations rather than the `windows` crate: this needs one
/// call and one fixed-size entry struct, and pulling in the ToolHelp feature
/// just for it would widen the feature set of the whole workspace.
#[cfg(windows)]
mod win_modules {
  use std::ffi::c_void;

  const TH32CS_SNAPMODULE: u32 = 0x0000_0008;
  const TH32CS_SNAPMODULE32: u32 = 0x0000_0010;
  const MAX_PATH: usize = 260;
  const MAX_MODULE_NAME32: usize = 255;

  /// `MODULEENTRY32W`, the shape `Module32FirstW`/`Module32NextW` fill in.
  #[repr(C)]
  struct ModuleEntry32W {
    dw_size: u32,
    th32_module_id: u32,
    th32_process_id: u32,
    glblcnt_usage: u32,
    proccnt_usage: u32,
    mod_base_addr: *mut u8,
    mod_base_size: u32,
    h_module: *mut c_void,
    sz_module: [u16; MAX_MODULE_NAME32 + 1],
    sz_exe_path: [u16; MAX_PATH],
  }

  #[link(name = "kernel32")]
  unsafe extern "system" {
    fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> *mut c_void;
    fn Module32FirstW(snapshot: *mut c_void, entry: *mut ModuleEntry32W) -> i32;
    fn Module32NextW(snapshot: *mut c_void, entry: *mut ModuleEntry32W) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
  }

  /// Lower-cased module basenames of `pid`, or empty on any failure.
  pub fn names(pid: i32) -> Vec<String> {
    // `INVALID_HANDLE_VALUE`, which is `-1` -- not null -- on failure.
    let invalid = -1isize as *mut c_void;
    // SAFETY: `pid` may name a process we cannot open, in which case the call
    // returns `INVALID_HANDLE_VALUE` and we bail without dereferencing anything.
    let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, pid as u32) };
    if snapshot.is_null() || snapshot == invalid {
      return Vec::new();
    }
    // SAFETY: all-zero is a valid starting state for the entry; the API only
    // requires `dw_size` to be set before the first call.
    let mut entry: ModuleEntry32W = unsafe { std::mem::zeroed() };
    entry.dw_size = std::mem::size_of::<ModuleEntry32W>() as u32;

    let mut out = Vec::new();
    // SAFETY: `snapshot` is a live handle and `entry` a live, sized struct.
    let mut more = unsafe { Module32FirstW(snapshot, &mut entry) } != 0;
    while more {
      let len = entry.sz_module.iter().position(|&c| c == 0).unwrap_or(entry.sz_module.len());
      out.push(String::from_utf16_lossy(&entry.sz_module[..len]).to_ascii_lowercase());
      // SAFETY: as above; reuses the same entry struct.
      more = unsafe { Module32NextW(snapshot, &mut entry) } != 0;
    }
    // SAFETY: `snapshot` came from `CreateToolhelp32Snapshot` and is not reused.
    unsafe { CloseHandle(snapshot) };
    out
  }
}

/// Whether a graphics stack is loaded in `pid` yet.
///
/// The signal a deferred auto-inject waits on: injecting before the target has
/// its renderer has nothing to redirect and would just fail.  Matches only
/// actual graphics modules -- deliberately *not* the Wine markers, because
/// `ntdll`/`wine` are up from the first moment and would make this say
/// "ready" for a target that has not drawn anything.
pub fn graphics_ready(pid: i32) -> bool {
  let paths = module_paths(pid);
  any_matches(&paths, GL_MARKERS) || any_matches(&paths, NATIVE_VK_MARKERS) || any_matches(&paths, DXVK_MARKERS) || any_matches(&paths, D3D_MARKERS)
    || {
      #[cfg(target_os = "macos")]
      {
        any_matches(&paths, METAL_MARKERS) || any_matches(&paths, MACOS_GL_MARKERS)
      }
      #[cfg(not(target_os = "macos"))]
      {
        false
      }
    }
}

/// Ordered backend candidates for `pid`, best guess first.
///
/// Empty means no *supported* backend fits (including "no graphics stack yet").
/// macOS is the exception: Metal (and OpenGL, for `NSOpenGLContext` targets)
/// is always offered, because whether it fits is a question the image's own
/// runtime class walk answers, not the marker heuristic.
pub fn detect(pid: i32) -> Vec<Backend> {
  let paths = module_paths(pid);
  let candidates = classify(
    any_matches(&paths, WINE_MARKERS),
    any_matches(&paths, DXVK_MARKERS),
    any_matches(&paths, D3D_MARKERS),
    any_matches(&paths, NATIVE_VK_MARKERS),
    any_matches(&paths, GL_MARKERS),
  );
  // macOS does not use this ordering: both its images identify their target at
  // runtime (a class walk), so which is right is a question only they can
  // answer.  `macos_rank` puts the Metal image first when the process links
  // Metal, the OpenGL image first when it only links the deprecated OpenGL
  // framework, and always keeps Metal as a clean-failing last resort.  A target
  // that bundles an EGL-shaped loader (ANGLE, say) trips `gl` here, but ANGLE
  // presents through Metal, so `MACOS_GL_MARKERS` -- not `GL_MARKERS` -- is what
  // `macos_rank` consults.
  #[cfg(target_os = "macos")]
  let candidates = macos_rank(candidates, &paths);
  candidates
    .into_iter()
    // Drop anything this build has no image to deploy -- a DXVK-shaped Windows
    // target still only offers the WGL image, say.  Doing it here keeps the
    // contract "every candidate can actually be tried" true on every platform.
    .filter(|b| Backend::ALL.contains(b))
    .collect()
}

/// Order the macOS candidates from the two present mechanisms it can drive.
///
/// The ranking is a heuristic over the module list; the images themselves are
/// the real detection.  What it decides is only which is *tried first*, and it
/// is deliberately biased by what the process links:
///
/// * Metal.framework mapped, or no OpenGL at all -- Metal leads.  A pure Metal
///   target presents through a command buffer and a GL-only target with no
///   OpenGL marker would give the OpenGL image nothing to swizzle anyway.
/// * OpenGL.framework mapped and no Metal.framework -- OpenGL leads.  Trying
///   Metal first here is not merely wasted: if some unrelated dependency pulled
///   Metal in, its class-walk probe would succeed on the shared-cache classes
///   even though the target never presents a command buffer, and the overlay
///   would come up and draw nothing.
///
/// Metal always remains the last candidate: it fails cleanly when the process
/// has no Metal, so it is the right hook of last resort on a platform whose
/// detection is otherwise all heuristics.
///
/// Pure, so the ordering is testable without a live target.
#[cfg(target_os = "macos")]
fn macos_rank(ranked: Vec<Backend>, paths: &[String]) -> Vec<Backend> {
  let metal = any_matches(paths, MACOS_METAL_MARKERS);
  let gl = any_matches(paths, MACOS_GL_MARKERS);
  let mut out: Vec<Backend> = Vec::new();
  if metal || !gl {
    out.push(Backend::Metal);
  }
  if gl {
    out.push(Backend::Opengl);
  }
  // Keep whatever `classify` ranked that this build might still deploy (today
  // nothing survives the `Backend::ALL` filter on macOS, but the merge keeps the
  // function honest if a future macOS backend is added).
  for b in ranked {
    if !out.contains(&b) {
      out.push(b);
    }
  }
  if !out.contains(&Backend::Metal) {
    out.push(Backend::Metal);
  }
  out
}

/// Rank the backends from five observed module-marker flags, best first.
///
/// Pure, so the ordering rules are testable without a live process: the rules
/// below are the whole of "which image fits this target", and getting one wrong
/// is not a cosmetic mistake -- the injector only tries the candidates it is
/// handed, so a target ranked into the wrong first place either comes up with
/// the wrong overlay or not at all.
///
/// The markers mean:
///
/// * `wine`   -- Wine/Proton is in the process, so present is a Wine thunk.
/// * `dxvk`   -- the `dxvk` module itself is loaded (a D3D target under DXVK).
/// * `d3d`    -- system D3D modules (`dxgi`/`d3d11`) are loaded.
/// * `native_vk` -- a native Vulkan loader (`libvulkan.so`/`vulkan-1.dll`).
/// * `gl`     -- a GL/EGL stack (`libGL`/`opengl32`).
fn classify(wine: bool, dxvk: bool, d3d: bool, native_vk: bool, gl: bool) -> Vec<Backend> {
  // The Wine thunk path needs Wine in the process *and* a target that presents
  // through a Vulkan thunk, which is what the `dxvk` marker says.  `native_vk`
  // and `d3d` alone are not that: Proton maps `libvulkan` for its own plumbing
  // and a wined3d target maps the system D3D modules, but those targets present
  // through the host GL stack, so the GL image is the one that can drive them.
  //
  // `native_vk` is ranked ahead of the bare `d3d` arm deliberately: on Windows
  // `D3D_MARKERS` match system D3D modules (`dxgi`, `d3d11`) that a native
  // Vulkan target loads too, so testing `d3d` first would shadow
  // `VulkanNative` and hand a perfectly good Vulkan target the OpenGL image,
  // which then finds no present import and the overlay never comes up.  A
  // process that actually has a native loader mapped is a native loader, and
  // the same ranking is right on Linux (where D3D modules only appear inside
  // Wine, and Wine is caught by the first arm anyway).
  if wine && dxvk {
    // A target under DXVK, or a Vulkan target under Wine: DXVK resolves the loader's
    // entry points and presents through a Wine thunk, which is the `vulkan`
    // image's mechanism.
    vec![Backend::Vulkan, Backend::Opengl]
  } else if wine && (d3d || native_vk || gl) {
    // Wine, but no DXVK: the target presents through the GL stack it maps --
    // wined3d turns the target's D3D calls into host `libGL` ones -- and a mapped
    // native loader or D3D module is runner plumbing, not the present call.
    // The `vulkan` image's Wine-thunk mechanism has nothing to hook here (there
    // is no `thunk32/64_vkQueuePresentKHR`, and the host loader's own
    // `vkQueuePresentKHR` slot belongs to no frame the target presents), so
    // ranking it first patches a slot on a GL overlay that can never see a
    // swap: the image comes up and draws nothing.  GL leads, Vulkan stays as a
    // fallback for a Wine target whose thunk does exist.
    vec![Backend::Opengl, Backend::Vulkan]
  } else if native_vk {
    // A native Vulkan loader with no Wine in the process: the loader's exported
    // entry points are the hook, which is the `vulkan-native` image.  A GL
    // backend is kept as a fallback because a Vulkan app's surface toolkit can
    // pull in libGL without ever presenting through it; the injector tries the
    // candidates in order and keeps the first that redirects a present.
    vec![Backend::VulkanNative, Backend::Opengl]
  } else if d3d {
    // System D3D modules with no native Vulkan loader and no Wine.  On Windows
    // that is a native D3D target, so the `d3d` image leads (it patches the
    // creation exports and the swapchain vtable); on Linux, D3D modules without
    // readable Wine markers mean a DXVK process whose marker list could not be
    // read, so the caller filters `D3d` out and the GL fallback remains.
    vec![Backend::D3d, Backend::Opengl]
  } else if dxvk {
    // The `dxvk` module with no Wine markers readable: a DXVK process.  The
    // thunk image is the D3D-adjacent mechanism here.
    vec![Backend::Vulkan, Backend::Opengl]
  } else if gl {
    // Native GL/EGL, or Wine's `opengl32`: the call-site-slot path.
    vec![Backend::Opengl, Backend::Vulkan]
  } else {
    // No marker matched.  On macOS that is not "nothing": Metal presents
    // through an ObjC method that only appears once the target draws, so the
    // class walk *is* the detection and Metal is the one thing to try.
    #[cfg(target_os = "macos")]
    {
      vec![Backend::Metal]
    }
    #[cfg(not(target_os = "macos"))]
    {
      Vec::new()
    }
  }
}

/// What an injection changed, so it can be undone.
///
/// Cross-platform type holding a platform payload, so the control state that
/// owns one compiles everywhere even though only Linux, Windows and macOS can
/// fill it.
pub struct Injection {
  /// Which backend actually stuck.
  pub backend: Backend,
  #[cfg(any(target_os = "linux", target_os = "windows", target_os = "macos"))]
  pub(crate) inner: injector::OverlayInjection,
  #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
  _priv: (),
}

impl Injection {
  /// How many present slots the injection redirected; 0 elsewhere.
  ///
  /// macOS redirects nothing: it swizzles an ObjC method inside the target, so
  /// the count is zero while the injection is still real.
  pub fn present_slots(&self) -> usize {
    #[cfg(target_os = "linux")]
    {
      // Two shapes of redirect exist on Linux: a GOT relocation rewrite and a
      // function-prologue takeover (the Wine thunk path).  The latter is
      // recorded in `inline`, and a count that stops at `patched` reports every
      // Wine/DXVK target as "0 present slot(s)" -- indistinguishable from
      // nothing having been redirected at all, which reads as a dead overlay.
      self.inner.patched.len() + self.inner.inline.len()
    }
    #[cfg(target_os = "windows")]
    {
      self.inner.patched.len()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
      0
    }
  }
}

/// The recovery record's id for a backend.
///
/// Kept a plain `u32` in the shared ABI rather than an enum so a record written
/// by one build is readable by another that has since grown a backend: an
/// unknown id reads back as `None` instead of failing to decode.
pub fn backend_id(backend: Backend) -> u32 {
  match backend {
    Backend::Vulkan => shm_abi::OVERLAY_INJ_BACKEND_VULKAN,
    Backend::VulkanNative => shm_abi::OVERLAY_INJ_BACKEND_VULKAN_NATIVE,
    Backend::Opengl => shm_abi::OVERLAY_INJ_BACKEND_OPENGL,
    Backend::D3d => shm_abi::OVERLAY_INJ_BACKEND_D3D,
    Backend::Metal => shm_abi::OVERLAY_INJ_BACKEND_METAL,
  }
}

/// The backend a recovery record's id names, or `None` for an unknown one.
pub fn backend_from_id(id: u32) -> Option<Backend> {
  match id {
    shm_abi::OVERLAY_INJ_BACKEND_VULKAN => Some(Backend::Vulkan),
    shm_abi::OVERLAY_INJ_BACKEND_VULKAN_NATIVE => Some(Backend::VulkanNative),
    shm_abi::OVERLAY_INJ_BACKEND_OPENGL => Some(Backend::Opengl),
    shm_abi::OVERLAY_INJ_BACKEND_D3D => Some(Backend::D3d),
    shm_abi::OVERLAY_INJ_BACKEND_METAL => Some(Backend::Metal),
    _ => None,
  }
}

/// The recovery record for an injection, so a host that did not perform it can
/// both see that the overlay is injected and undo it.
///
/// `None` on a platform whose overlay backends the shared record does not model
/// (only Linux's GOT-slot/prologue injection is recorded today), which is also
/// where no probe re-connect exists to read the record back from.
#[cfg(target_os = "linux")]
pub fn injection_to_record(injection: &Injection) -> Option<shm_abi::OverlayInjectionRecord> {
  let inner = &injection.inner;
  let mut rec = shm_abi::OverlayInjectionRecord::NONE;
  rec.magic = shm_abi::OVERLAY_INJ_MAGIC;
  rec.backend = backend_id(injection.backend);
  rec.is_64 = inner.is_64 as u32;
  let (lo, hi) = shm_abi::OverlayInjectionRecord::split_addr(inner.base_addr);
  rec.base_addr_lo = lo;
  rec.base_addr_hi = hi;
  let (lo, hi) = shm_abi::OverlayInjectionRecord::split_addr(inner.end_addr);
  rec.end_addr_lo = lo;
  rec.end_addr_hi = hi;
  let (lo, hi) = shm_abi::OverlayInjectionRecord::split_addr(inner.stop);
  rec.stop_lo = lo;
  rec.stop_hi = hi;
  let (lo, hi) = shm_abi::OverlayInjectionRecord::split_addr(inner.inflight);
  rec.inflight_lo = lo;
  rec.inflight_hi = hi;

  // An injection that does not fit is recorded anyway, but marked incomplete:
  // the host still learns an overlay is injected (and so must not inject a
  // second), while `injection_from_record` refuses to rebuild a handle from a
  // truncated list -- restoring only some of the redirected slots would leave
  // the overlay half-hooked, which is worse than not trying.
  let mut complete = true;
  let patched = inner.patched.len().min(shm_abi::OVERLAY_INJ_MAX_PATCHED);
  if inner.patched.len() > shm_abi::OVERLAY_INJ_MAX_PATCHED {
    complete = false;
  }
  for (i, s) in inner.patched.iter().take(patched).enumerate() {
    let (slot_lo, slot_hi) = shm_abi::OverlayInjectionRecord::split_addr(s.slot);
    let (original_lo, original_hi) = shm_abi::OverlayInjectionRecord::split_addr(s.original);
    rec.patched[i] = shm_abi::OverlayInjSlot {
      slot_lo,
      slot_hi,
      original_lo,
      original_hi,
      is_64: s.is_64 as u32,
      _pad: 0,
    };
  }
  rec.patched_count = patched as u32;

  let inline = inner.inline.len().min(shm_abi::OVERLAY_INJ_MAX_INLINE);
  if inner.inline.len() > shm_abi::OVERLAY_INJ_MAX_INLINE {
    complete = false;
  }
  for (i, h) in inner.inline.iter().take(inline).enumerate() {
    let (addr_lo, addr_hi) = shm_abi::OverlayInjectionRecord::split_addr(h.addr);
    let (trampoline_lo, trampoline_hi) = shm_abi::OverlayInjectionRecord::split_addr(h.trampoline);
    let mut original = [0u8; shm_abi::OVERLAY_INJ_ORIG_LEN];
    let len = h.original.len().min(shm_abi::OVERLAY_INJ_ORIG_LEN);
    if h.original.len() > shm_abi::OVERLAY_INJ_ORIG_LEN {
      complete = false;
    }
    original[..len].copy_from_slice(&h.original[..len]);
    rec.inline[i] = shm_abi::OverlayInjHook {
      addr_lo,
      addr_hi,
      trampoline_lo,
      trampoline_hi,
      len: len as u32,
      original,
    };
  }
  rec.inline_count = inline as u32;
  rec.complete = complete as u32;
  Some(rec)
}

#[cfg(not(target_os = "linux"))]
pub fn injection_to_record(_injection: &Injection) -> Option<shm_abi::OverlayInjectionRecord> { None }

/// Rebuild an injection handle from a recovery record, so a host that did not
/// perform the injection can undo it.
///
/// `None` when the record does not describe a complete injection (or names a
/// backend this build no longer knows): the caller may still know an overlay is
/// present, but must not attempt a partial undo.
#[cfg(target_os = "linux")]
pub fn injection_from_record(rec: &shm_abi::OverlayInjectionRecord) -> Option<Injection> {
  if rec.magic != shm_abi::OVERLAY_INJ_MAGIC || rec.complete == 0 {
    return None;
  }
  let backend = backend_from_id(rec.backend)?;
  // The counts come from the shared region, so they are clamped rather than
  // trusted: a corrupt record must not panic the host.  A complete record's
  // counts are already within range, so this only ever bites a region that has
  // been scribbled on.
  let patched_count = (rec.patched_count as usize).min(shm_abi::OVERLAY_INJ_MAX_PATCHED);
  let inline_count = (rec.inline_count as usize).min(shm_abi::OVERLAY_INJ_MAX_INLINE);
  let patched: Vec<injector::PatchedSlot> = rec.patched[..patched_count]
    .iter()
    .map(|s| injector::PatchedSlot {
      slot: shm_abi::OverlayInjectionRecord::join_addr(s.slot_lo, s.slot_hi),
      original: shm_abi::OverlayInjectionRecord::join_addr(s.original_lo, s.original_hi),
      is_64: s.is_64 != 0,
    })
    .collect();
  let inline: Vec<injector::InlineHook> = rec.inline[..inline_count]
    .iter()
    .map(|h| {
      let len = (h.len as usize).min(shm_abi::OVERLAY_INJ_ORIG_LEN);
      injector::InlineHook {
        addr: shm_abi::OverlayInjectionRecord::join_addr(h.addr_lo, h.addr_hi),
        original: h.original[..len].to_vec(),
        trampoline: shm_abi::OverlayInjectionRecord::join_addr(h.trampoline_lo, h.trampoline_hi),
      }
    })
    .collect();
  Some(Injection {
    backend,
    inner: injector::OverlayInjection {
      base_addr: shm_abi::OverlayInjectionRecord::join_addr(rec.base_addr_lo, rec.base_addr_hi),
      end_addr: shm_abi::OverlayInjectionRecord::join_addr(rec.end_addr_lo, rec.end_addr_hi),
      stop: shm_abi::OverlayInjectionRecord::join_addr(rec.stop_lo, rec.stop_hi),
      inflight: shm_abi::OverlayInjectionRecord::join_addr(rec.inflight_lo, rec.inflight_hi),
      is_64: rec.is_64 != 0,
      patched,
      inline,
    },
  })
}

#[cfg(not(target_os = "linux"))]
pub fn injection_from_record(_rec: &shm_abi::OverlayInjectionRecord) -> Option<Injection> { None }

/// Detect the fitting backend and map the overlay into `pid`.
///
/// `shm_base` is the target's `SharedMem` address (the probe already uses it),
/// not the host's -- the overlay dereferences it in the target's address space.
/// Candidates from [`detect`] are tried in order; the first that redirects a
/// present call wins.  A failed attempt is undone by the injector before the
/// next one is tried.
///
/// "Wins" here means the image mapped and a present was redirected -- not that
/// the redirect is the right one for this target.  A caller that can observe the
/// target's frame loop after it is released should prefer [`inject_verified`],
/// which rejects a redirect the target never reaches.
#[cfg(target_os = "linux")]
pub fn inject(pid: i32, shm_base: u64) -> Result<Injection, String> {
  let candidates = detect(pid);
  if candidates.is_empty() {
    return Err(format!("no supported overlay backend detected (supported here: {:?})", Backend::ALL.iter().map(|b| b.id()).collect::<Vec<_>>()));
  }

  let mut last = String::from("no candidates");
  for backend in candidates {
    match inject_backend(pid, shm_base, backend) {
      Ok(injection) => return Ok(injection),
      Err(e) => {
        eprintln!("[overlay_host] inject with {} failed: {e}", backend.id());
        last = format!("{}: {e}", backend.id());
      }
    }
  }
  Err(format!("no overlay backend could be injected; last attempt: {last}"))
}

/// Map one chosen backend's image into `pid`, or fail with its reason.
///
/// The per-backend half of [`inject`], exposed so a caller that wants to decide
/// between candidates *after* observing the target can do so: it maps one image,
/// reports what it redirected, and lets the caller accept or [`deinject`] it.
/// `inject` is the ordered loop over this; nothing about a single attempt
/// differs between the two paths.
#[cfg(target_os = "linux")]
pub fn inject_backend(pid: i32, shm_base: u64, backend: Backend) -> Result<Injection, String> {
  let image = backend.image();
  if image.is_empty() {
    return Err(format!("{}: this build carries no image for it", backend.id()));
  }
  // The i386 image travels alongside the host-sized one, and the injector maps
  // whichever matches the target.  A 32-bit Wine/Proton target needs the former;
  // passing only the latter is what made a 64-bit `.so` get mapped into an
  // i386 process and fail to resolve its own loader.
  let image32 = backend.image32();
  let inner = injector::InjectionManager::manual_map_overlay(pid, image, image32, shm_base).map_err(|e| e.to_string())?;
  // `patched` is the GOT rewrite; `inline` is the Wine-thunk prologue takeover.
  // Both redirect a present, so the count has to be the sum.
  let slots = inner.patched.len() + inner.inline.len();
  eprintln!("[overlay_host] inject_backend: {} mapped, {slots} present slot(s) redirected", backend.id());
  Ok(Injection { backend, inner })
}

/// Try each candidate in order until one's redirect is *observed* to be live.
///
/// The same ordered walk as [`inject`] with the one thing that separates "a
/// present was redirected" from "the overlay is on the target's frame loop": the
/// `observe` callback, which the caller supplies because only it can read the
/// target's region once the target is running again.
///
/// `observe` is called with each mapped candidate still in place and is expected
/// to release the target, watch it, and return `Accept` or `Reject`; a rejected
/// candidate is handed to [`deinject`] here before the next is tried, so a
/// caller cannot forget to undo one.  An `Errs` from `observe` is returned
/// unchanged after the same rollback.
///
/// A callback rather than a fixed timeout because the observation is a policy
/// about the *target* (is it presenting? through what?), and this crate is the
/// one place that has no opinion about what the target is doing.
#[cfg(target_os = "linux")]
pub fn inject_verified(
  pid: i32,
  shm_base: u64,
  mut observe: impl FnMut(&Injection) -> Observation,
) -> Result<Injection, String> {
  let candidates = detect(pid);
  if candidates.is_empty() {
    return Err(format!("no supported overlay backend detected (supported here: {:?})", Backend::ALL.iter().map(|b| b.id()).collect::<Vec<_>>()));
  }

  let mut last = String::from("no candidates");
  let mut rejected: Vec<&'static str> = Vec::new();
  for backend in candidates {
    let injection = match inject_backend(pid, shm_base, backend) {
      Ok(injection) => injection,
      Err(e) => {
        eprintln!("[overlay_host] inject with {} failed: {e}", backend.id());
        last = format!("{}: {e}", backend.id());
        continue;
      }
    };
    match observe(&injection) {
      Observation::Accept => {
        if rejected.is_empty() {
          eprintln!("[overlay_host] inject_verified: {} accepted", backend.id());
        } else {
          eprintln!("[overlay_host] inject_verified: {} accepted ({} rejected for never being reached: {})", backend.id(), rejected.len(), rejected.join(", "));
        }
        return Ok(injection);
      }
      Observation::Reject(reason) => {
        eprintln!("[overlay_host] inject_verified: {} rejected: {reason}", backend.id());
        // Undo before the next candidate: two images redirected at once would
        // both draw into the target's frame.
        if let Err(e) = deinject(pid, &injection) {
          eprintln!("[overlay_host] inject_verified: could not undo the rejected {} attempt: {e}", backend.id());
        }
        last = format!("{}: {reason}", backend.id());
        rejected.push(backend.id());
      }
    }
  }
  Err(format!("no overlay backend redirected a present the target actually reaches; last attempt: {last}"))
}

/// What a caller learned by watching the target after a candidate was mapped.
///
/// Read from the region, not guessed: see `dbg::overlay::frames` and
/// `dbg::overlay::entered` for what the two counters can and cannot prove.
#[derive(Debug, Clone)]
pub enum Observation {
  /// Keep this candidate in place.
  Accept,
  /// Undo it and try the next; the string is why, for the log and the error.
  Reject(String),
}

/// Take the overlay back out: restore the present redirect and tell the image
/// to go quiet.  The mapping itself is left in place (see `injector`).
#[cfg(target_os = "linux")]
pub fn deinject(pid: i32, injection: &Injection) -> Result<(), String> {
  injector::InjectionManager::unhook_overlay(pid, &injection.inner).map_err(|e| e.to_string())
}

/// Inject the best-matching overlay image.  Unsupported on this platform.
#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
pub fn inject(_pid: i32, _shm_base: u64) -> Result<Injection, String> {
  Err("overlay injection is not implemented on this platform yet".into())
}

/// Take the overlay back out.  Unsupported on this platform.
#[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
pub fn deinject(_pid: i32, _injection: &Injection) -> Result<(), String> {
  Err("overlay injection is not implemented on this platform yet".into())
}

/// Detect the fitting backend and bring the overlay up in a macOS `pid`.
///
/// The macOS counterpart of the Linux [`inject`].  Two backends live here --
/// Metal for CAMetalLayer targets, OpenGL for `NSOpenGLContext` ones -- and
/// both come up through the target's own `dlopen` rather than a manual map, so
/// the success line reports no present slots: each image swizzles a method
/// (`-[MTLCommandBuffer presentDrawable:]` or `-[NSOpenGLContext flushBuffer]`)
/// instead of redirecting a call site.
#[cfg(target_os = "macos")]
pub fn inject(pid: i32, shm_base: u64) -> Result<Injection, String> {
  let candidates = detect(pid);
  if candidates.is_empty() {
    return Err(format!("no supported overlay backend detected (supported here: {:?})", Backend::ALL.iter().map(|b| b.id()).collect::<Vec<_>>()));
  }

  let mut last = String::from("no candidates");
  for backend in candidates {
    let image = backend.image();
    if image.is_empty() {
      continue;
    }
    match injector::InjectionManager::load_overlay(pid, image, shm_base) {
      Ok(inner) => {
        eprintln!("[overlay_host] inject: {} image loaded", backend.id());
        return Ok(Injection { backend, inner });
      }
      Err(e) => {
        eprintln!("[overlay_host] inject with {} failed: {e}", backend.id());
        last = format!("{}: {e}", backend.id());
      }
    }
  }
  Err(format!("no overlay backend could be injected; last attempt: {last}"))
}

/// Take the overlay back out of a macOS target.  The image stays mapped; the
/// overlay is made inert through the shared control block.
#[cfg(target_os = "macos")]
pub fn deinject(pid: i32, injection: &Injection) -> Result<(), String> {
  injector::InjectionManager::unhook_overlay(pid, &injection.inner).map_err(|e| e.to_string())
}

/// Detect the fitting backend and map the overlay into a Windows `pid`.
///
/// The same contract as the Linux [`inject`]: candidates from [`detect`] are
/// tried in order, and a failed attempt is undone by the injector before the
/// next one is tried.  Windows offers the native Vulkan and OpenGL/WGL images;
/// this is where a D3D backend will slot in without changing shape.
#[cfg(target_os = "windows")]
pub fn inject(pid: i32, shm_base: u64) -> Result<Injection, String> {
  let candidates = detect(pid);
  if candidates.is_empty() {
    return Err(format!("no supported overlay backend detected (supported here: {:?})", Backend::ALL.iter().map(|b| b.id()).collect::<Vec<_>>()));
  }

  let mut last = String::from("no candidates");
  for backend in candidates {
    let image = backend.image();
    if image.is_empty() {
      continue;
    }
    match injector::InjectionManager::manual_map_overlay(pid as u32, image, shm_base) {
      Ok(inner) => {
        eprintln!("[overlay_host] inject: {} image stuck ({} present slot(s))", backend.id(), inner.patched.len());
        return Ok(Injection { backend, inner });
      }
      Err(e) => {
        let msg = format!("{}: {e}", backend.id());
        eprintln!("[overlay_host] inject with {} failed: {e}", backend.id());
        last = msg;
      }
    }
  }
  Err(format!("no overlay backend could be injected; last attempt: {last}"))
}

/// Take the overlay back out of a Windows target: restore the present imports
/// and tell the image to go quiet.  The mapping itself is left in place.
#[cfg(target_os = "windows")]
pub fn deinject(pid: i32, injection: &Injection) -> Result<(), String> {
  injector::InjectionManager::unhook_overlay(pid as u32, &injection.inner).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A record written by one host must rebuild the *same* handle in another --
  /// that is the whole contract the relaunch path rests on, so it is pinned
  /// rather than assumed.  Addresses above `u32::MAX` are deliberate: they are
  /// what prove the lo/hi split carries a 64-bit address through a record whose
  /// every field is a 4-byte unit.
  #[cfg(target_os = "linux")]
  #[test]
  fn a_record_round_trips_a_full_injection() {
    let injection = Injection {
      backend: Backend::Vulkan,
      inner: injector::OverlayInjection {
        base_addr: 0x7F12_3456_7890_0000,
        end_addr: 0x7F12_3456_7892_0000,
        stop: 0x7F12_3456_7891_2345,
        inflight: 0x7F12_3456_7891_2400,
        is_64: true,
        patched: vec![
          injector::PatchedSlot { slot: 0x7F12_0000_1000, original: 0x7F00_0000_2000, is_64: true },
          injector::PatchedSlot { slot: 0x0001_0000, original: 0x0002_0000, is_64: false },
        ],
        inline: vec![injector::InlineHook {
          addr: 0x7F12_3456_7000,
          original: vec![0x55, 0x48, 0x89, 0xE5, 0xE9],
          trampoline: 0x7F12_3456_8000,
        }],
      },
    };

    let record = injection_to_record(&injection).expect("linux records an injection");
    assert_eq!(record.magic, shm_abi::OVERLAY_INJ_MAGIC);
    assert_eq!(record.complete, 1);
    assert_eq!(record.patched_count, 2);
    assert_eq!(record.inline_count, 1);

    let rebuilt = injection_from_record(&record).expect("a complete record rebuilds");
    assert_eq!(rebuilt.backend, injection.backend, "the backend survives the trip");
    assert_eq!(rebuilt.inner, injection.inner, "the handle survives the trip through the shared region");
  }

  /// An unknown backend id must read back as "no overlay" rather than a wrong
  /// one: a record written by a build that had a backend this one does not must
  /// not be acted on.
  #[cfg(target_os = "linux")]
  #[test]
  fn an_unknown_backend_id_is_refused() {
    let injection = Injection {
      backend: Backend::Vulkan,
      inner: injector::OverlayInjection {
        base_addr: 0x1000,
        end_addr: 0x2000,
        stop: 0x1000,
        inflight: 0x1000,
        is_64: true,
        patched: vec![],
        inline: vec![],
      },
    };
    let mut record = injection_to_record(&injection).unwrap();
    record.backend = 0xFFFF;
    assert!(injection_from_record(&record).is_none());
  }

  /// A record marked incomplete -- an injection too large for the fixed arrays
  /// -- must not rebuild: restoring only some redirected slots would leave the
  /// overlay half-hooked, which is worse than not taking it out at all.
  #[cfg(target_os = "linux")]
  #[test]
  fn an_incomplete_record_is_not_rebuilt() {
    let injection = Injection {
      backend: Backend::Opengl,
      inner: injector::OverlayInjection {
        base_addr: 0x1000,
        end_addr: 0x2000,
        stop: 0x1000,
        inflight: 0x1000,
        is_64: false,
        patched: vec![],
        inline: vec![],
      },
    };
    let mut record = injection_to_record(&injection).unwrap();
    record.complete = 0;
    assert!(injection_from_record(&record).is_none());
  }

  /// The case this ordering exists for: a native Windows Vulkan target also
  /// has `dxgi`/`d3d11` loaded (they are system modules, so the D3D marker
  /// matches without there being any D3D target).  `VulkanNative` must still
  /// come first -- otherwise the injector is handed only the OpenGL image,
  /// finds no `SwapBuffers` import in a Vulkan process, and the overlay never
  /// comes up.
  #[test]
  fn native_vulkan_wins_over_the_dxgi_false_positive() {
    let candidates = classify(false, false, true, true, false);
    assert_eq!(candidates.first(), Some(&Backend::VulkanNative), "dxgi must not shadow a native Vulkan target");
    assert_eq!(candidates, vec![Backend::VulkanNative, Backend::Opengl]);
  }

  /// Wine is in the process with a native loader mapped (winevulkan) but no
  /// DXVK: the loader is Proton's own plumbing and the target presents through the
  /// host GL stack, so the GL image leads.  Ranking the thunk image first
  /// patches a `vkQueuePresentKHR` slot that no GL frame ever reaches, and the
  /// overlay comes up drawing nothing.
  #[test]
  fn wine_with_a_loader_but_no_dxvk_prefers_gl() {
    let candidates = classify(true, false, false, true, false);
    assert_eq!(candidates, vec![Backend::Opengl, Backend::Vulkan]);
  }

  /// The full marker set a Proton GL target presents: Wine, system D3D modules, a
  /// native loader and a GL stack, with no `dxvk`.  This is the live target that
  /// reported `frames=0` while claiming a present was redirected.
  #[test]
  fn wine_gl_target_with_a_loader_and_d3d_prefers_gl() {
    let candidates = classify(true, false, true, true, true);
    assert_eq!(candidates.first(), Some(&Backend::Opengl), "a GL-presenting Wine target must not be given the Vulkan thunk first");
    assert_eq!(candidates, vec![Backend::Opengl, Backend::Vulkan]);
  }

  /// DXVK under Wine, loader mapped or not: same thunk image.
  #[test]
  fn wine_dxvk_takes_the_thunk_path() {
    assert_eq!(classify(true, true, true, true, true), vec![Backend::Vulkan, Backend::Opengl]);
  }

  /// A plain native Vulkan target with nothing else loaded.
  #[test]
  fn plain_native_vulkan() {
    assert_eq!(classify(false, false, false, true, false), vec![Backend::VulkanNative, Backend::Opengl]);
  }

  /// A native GL target: the WGL/GLX image first, with the Vulkan image kept as
  /// a fallback (a GL app can have libvulkan loaded without presenting through
  /// it, and the injector tries in order).
  #[test]
  fn plain_gl() {
    assert_eq!(classify(false, false, false, false, true), vec![Backend::Opengl, Backend::Vulkan]);
  }

  /// Native D3D modules and nothing else: the D3D image leads on a Windows
  /// build.  The `d3d` arm ranks it first; the caller filters it out on a build
  /// that carries no D3D image, leaving the GL fallback.
  #[test]
  fn d3d_without_a_loader() {
    assert_eq!(classify(false, false, true, false, false), vec![Backend::D3d, Backend::Opengl]);
  }

  /// A wined3d target (wine + system D3D modules, no `dxvk` module): the target's
  /// D3D calls are translated to the host GL stack by wined3d, so the GL image
  /// leads.  The thunk image has no Wine thunk to hook here and would come up
  /// drawing nothing.
  #[test]
  fn wined3d_prefers_gl_over_the_thunk_path() {
    assert_eq!(classify(true, false, true, false, false), vec![Backend::Opengl, Backend::Vulkan]);
  }

  /// The `dxvk` module with no readable Wine markers (a DXVK process whose
  /// marker list could not be read): the thunk image is the D3D-adjacent one.
  #[test]
  fn bare_dxvk_without_wine_markers_takes_the_thunk_path() {
    assert_eq!(classify(false, true, false, false, false), vec![Backend::Vulkan, Backend::Opengl]);
  }

  /// No graphics stack at all.  On every platform but macOS that is nothing to
  /// try -- the honest answer.  macOS is the exception: Metal presents through
  /// an ObjC method that is only there once the target draws, so the class walk
  /// is the detection and the backend is always worth a try.
  #[test]
  fn nothing_detected() {
    let candidates = classify(false, false, false, false, false);
    #[cfg(target_os = "macos")]
    assert_eq!(candidates, vec![Backend::Metal], "macOS always has the Metal hook to try");
    #[cfg(not(target_os = "macos"))]
    assert!(candidates.is_empty());
  }

  /// What `inject` would actually try for a native Windows Vulkan target that
  /// also has `dxgi` loaded: the ranking must survive `detect`'s deployability
  /// filter and still lead with `VulkanNative`.  This is the end-to-end form of
  /// the first test -- the ranking is only useful if the image it picks is one
  /// the build can deploy.  Skipped on a platform with no `vulkan-native` image
  /// (macOS), where there is correctly nothing to deploy.
  #[test]
  fn a_native_vulkan_target_gets_a_deployable_native_image() {
    if !Backend::ALL.contains(&Backend::VulkanNative) {
      return;
    }
    // The same filter `detect` applies after ranking.
    let tried: Vec<Backend> = classify(false, false, true, true, false)
      .into_iter()
      .filter(|b| Backend::ALL.contains(b))
      .collect();
    assert_eq!(tried.first(), Some(&Backend::VulkanNative));
    assert!(tried.contains(&Backend::Opengl), "GL should remain a fallback");
  }

  /// A Metal target: the process links Metal.framework, so Metal leads and no
  /// OpenGL image is offered unless the deprecated framework is also mapped.
  #[cfg(target_os = "macos")]
  #[test]
  fn macos_metal_target_leads_with_metal() {
    let paths = vec!["/x/metal.framework/versions/a/metal".to_string()];
    let ranked = macos_rank(classify(false, false, false, false, false), &paths);
    assert_eq!(ranked.first(), Some(&Backend::Metal));
    assert!(!ranked.contains(&Backend::Opengl), "no OpenGL framework was mapped");
  }

  /// A target that only links the deprecated OpenGL framework leads with the
  /// OpenGL image, with Metal kept behind it: a Metal-first probe on a GL target
  /// whose Metal got pulled in by a dependency would succeed and draw nothing.
  #[cfg(target_os = "macos")]
  #[test]
  fn macos_gl_target_leads_with_opengl() {
    let paths = vec!["/system/library/frameworks/opengl.framework/versions/a/opengl".to_string()];
    let ranked = macos_rank(classify(false, false, false, false, true), &paths);
    assert_eq!(ranked, vec![Backend::Opengl, Backend::Metal]);
  }

  /// An EGL-shaped loader (`libEGL.dylib`, i.e. ANGLE) is a Metal target on
  /// macOS, not a GL one: it must not prioritize the OpenGL image.  The classes
  /// the marker heuristic cannot see are exactly why the images re-probe.
  #[cfg(target_os = "macos")]
  #[test]
  fn macos_keeps_metal_behind_an_egl_shaped_marker() {
    let paths = vec!["/x/libegl.dylib".to_string(), "/x/metal.framework/versions/a/metal".to_string()];
    // `libegl` trips the cross-platform `gl` flag, but not the macOS one.
    let ranked = macos_rank(classify(false, false, false, false, true), &paths);
    assert_eq!(ranked.first(), Some(&Backend::Metal));
    assert!(!ranked.contains(&Backend::Opengl), "ANGLE presents through Metal, not NSOpenGLContext");
  }
}