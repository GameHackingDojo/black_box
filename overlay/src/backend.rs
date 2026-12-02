//! The OpenGL render backend.
//!
//! Split in two.  This file is everything that does not care which window
//! system the target uses: the ImGui context, the `glow` objects, the renderer,
//! and the draw-then-swap frame body.  The window-system half lives in [`x11`]
//! (Unix/GLX), [`win32`] (Windows/WGL) and [`macos`] (AppKit);
//! exactly one is compiled, and each supplies the [`platform::Platform`] the
//! frame reads its size and pointer from, plus the exported present hook the
//! injector redirects the target's own call site to (or, on macOS, the swizzle
//! the overlay installs itself).
//!
//! # How the hook is installed, and why that is not in here
//!
//! The injector redirects the target's own present call -- a GOT slot for
//! `glXSwapBuffers` on Unix, an IAT slot for `wglSwapBuffers`/`SwapBuffers` on
//! Windows -- at the platform module's exported hook before any of this runs.
//! It has to happen injector-side: a manually mapped library never enters the
//! loader's own bookkeeping, so no lookup in the target can resolve *to* it,
//! and the target's call site was filled in by the loader at startup.
//!
//! What is left for this module is the half that runs once the hook *is*
//! called: bind the target's current GL context, build ImGui against it, and
//! draw into the back buffer immediately before the swap.
//!
//! # Why the state here is not `thread_local!`
//!
//! A manually mapped image is not registered with the loader.  On Unix that
//! means glibc gives it no DTV slot until `crate::tls` intervenes; on Windows
//! the injector now walks the PE TLS directory and publishes an index, so a
//! `thread_local!` there would work -- but this module still keeps every piece
//! of state below as a plain static under one lock, because the renderer is
//! single-context by construction and TLS would only obscure that.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use imgui_glow_renderer::glow::HasContext;

/// The window-system present path, exactly one of which is compiled.
///
/// macOS is `unix`, but it presents through AppKit, not X11: the OpenGL hook
/// there is a swizzle of `-[NSOpenGLContext flushBuffer]` rather than a GOT
/// redirection of `glXSwapBuffers`, so it gets its own module and X11 is not
/// compiled on macOS at all.
#[cfg(all(unix, not(target_os = "macos")))]
mod x11;
#[cfg(windows)]
mod win32;
#[cfg(target_os = "macos")]
mod macos;

#[cfg(all(unix, not(target_os = "macos")))]
use x11 as platform;
#[cfg(windows)]
use win32 as platform;
#[cfg(target_os = "macos")]
use macos as platform;

/// Whether the overlay should draw at all.
///
/// Set by [`install`] and cleared by [`remove`]; read by [`frame`] on the
/// render thread.  A plain atomic rather than anything stronger: the only
/// ordering that matters is that this is not read as set before a context can
/// exist, and the context is created lazily under the render lock anyway.
static ENABLED: AtomicBool = AtomicBool::new(false);

/// This frame's on-screen target, as the platform module resolved it.
pub struct Target {
  /// The drawable's size in points: the coordinate space the overlay lays
  /// itself out in, and the one the pointer is reported in.
  pub size: [f32; 2],
  /// Backing-store pixels per point.  Always 1 on X11 and Win32, whose window
  /// sizes are already in pixels; the macOS path reads it from the view's
  /// window so a retina target gets crisp, correctly-sized UI.
  pub scale: f32,
  /// The pointer, already in that same coordinate space.
  pub pointer: Pointer,
  /// The target's own X11 window, when the platform could name it exactly.
  ///
  /// The X11 backend reports it instead of a size/pointer of its own: both of
  /// those need the server, and asking the *target's* connection from inside
  /// its present is what parks a Wine frame.  The overlay's own connection
  /// answers them -- see [`crate::input`] -- so the window id is all the
  /// backend has to produce, and it comes from `glXQueryDrawable`, which costs
  /// no round trip.  `None` on every other platform, whose backends answer
  /// size and pointer themselves.
  pub window: Option<usize>,
}

/// The pointer state ImGui consumes, in the drawable's coordinate space.
pub struct Pointer {
  pub pos: [f32; 2],
  pub down: [bool; 5],
  pub wheel: f32,
}

impl Pointer {
  /// "No idea where the pointer is", which ImGui reads as "stop acting on the
  /// last click".  The right answer whenever the query cannot be trusted.
  ///
  /// Only the GLX path needed a sentinel (a raw `XQueryPointer` that faults --
  /// see [`x11`]); the WGL path answers the query itself, and the macOS path
  /// answers `None` from `Platform::target` instead, so this stays out of a
  /// Windows and a macOS build.
  #[cfg(all(unix, not(target_os = "macos")))]
  pub fn unknown() -> Self {
    Self { pos: [f32::NAN, f32::NAN], down: [false; 5], wheel: 0.0 }
  }
}

/// Everything the present path needs, created on the first frame that needs it.
///
/// Plain statics, not thread-locals — see the module docs for why a manually
/// mapped library must not use `thread_local!` at all.  One lock rather than
/// several because they are not independent: the context, the GL objects and
/// the renderer have to agree about which GL context they belong to, and
/// splitting them across locks would only make it possible to get that wrong.
#[derive(Default)]
struct Render {
  /// ImGui's state, created on the first present thread.
  context: Option<imgui::Context>,
  /// When the last frame was drawn, for ImGui's `delta_time`.
  last_frame: Option<Instant>,
  /// The `glow` context, built against the target's current GL context.
  glow: Option<glow::Context>,
  /// The ImGui renderer and its texture table.
  backend: Option<ImGuiGl>,
  /// The window-system half: cached lookups and the real present call.
  platform: platform::Platform,
}

// SAFETY: none of this is `Send`, on purpose — `imgui::Context` holds `Rc`s and
// `UnsafeCell`s because ImGui assumes single-threaded access, and the GL objects
// are only valid against one thread's current GL context.  The value lives behind
// a `Mutex` that is only ever taken from inside the present hook, which is the
// target's own render thread, so the single-thread assumption ImGui makes is the
// one that actually holds.  The claim being asserted here is narrower than
// "`Render` may be moved between threads at will": it is that two threads cannot
// be inside it at once, which the `Mutex` already guarantees.
unsafe impl Send for Render {}

/// The render state, uninitialised until the first present.
static RENDER: Mutex<Option<Render>> = Mutex::new(None);

/// Run `f` against the render state, creating it if this is the first frame.
///
/// One entry point rather than a `with` closure per field, so that a frame is
/// visibly one critical section and the split borrows inside it say exactly
/// which parts of the state are being touched at the same time.
fn with_render<T>(f: impl FnOnce(&mut Render) -> T) -> T {
  let mut guard = RENDER.lock().unwrap_or_else(|e| e.into_inner());
  f(guard.get_or_insert_with(Render::default))
}

struct ImGuiGl {
  renderer: imgui_glow_renderer::Renderer,
  /// Kept next to the renderer because the store has to outlive it: handing
  /// `render` a fresh `Textures` each frame throws the font atlas away and
  /// re-uploads it every frame, which is a stutter at best and a texture leak at
  /// worst.
  textures: imgui::Textures<imgui_glow_renderer::glow::Texture>,
}

/// Mark the overlay as able to draw.
///
/// On X11/WGL the redirect is the injector's job and has already happened by
/// the time this runs, so a present hook exists unconditionally and this
/// answers `true`.  On macOS the hook is the swizzle [`macos`] installs here,
/// which can miss (a target that never calls `flushBuffer`), so the platform's
/// answer is the one that decides whether the overlay comes up.
pub fn install() -> bool {
  let installed = with_render(|r| r.platform.install());
  ENABLED.store(true, Ordering::Release);
  installed
}

/// Stop drawing, leaving the hook in place.
///
/// The ImGui context and the GL objects are not destroyed: they belong to the
/// target's GL context, which only the target's own render thread has current,
/// and clearing the flag is enough to make the target present exactly as it did
/// before the overlay arrived.
pub fn remove() {
  ENABLED.store(false, Ordering::Release);
  crate::model::detach();
  with_render(|r| r.platform.remove());
}

/// One frame on the target's present path.
///
/// `display` and `drawable` are the target's own present-call handles, handed
/// straight through from the platform hook.  They are what make input and
/// layout possible, so a null drawable means "no GL context here" and only the
/// logic half runs.
#[cfg(feature = "opengl")]
pub fn frame(display: *mut std::ffi::c_void, drawable: usize) {
  if !ENABLED.load(Ordering::Acquire) {
    diag::once("disabled");
    return;
  }

  diag::once("entered");
  // Counted before anything can fail, because that is the whole point of the
  // field: it says the target called the hooked present, which is a different
  // claim from `frames` (this backend only bumps that once the draw completed).
  // A host comparing the two can tell "wrong backend" from "nothing drawn yet".
  if let Some(state) = crate::model::region() {
    state.entered.fetch_add(1, Ordering::Release);
  }
  crate::model::refresh();
  diag::once("refreshed");

  with_render(|r| {
    diag::once("locked");
    // The window's size and the pointer come first, and from the platform
    // module: everything ImGui does with coordinates depends on them, and the
    // window-system half is the only thing that can answer.
    let Some(target) = r.platform.target(display, drawable) else {
      diag::once("no target");
      return;
    };
    diag::once("sized");

    if r.context.is_none() {
      let mut ctx = imgui::Context::create();
      diag::once("imgui created");
      // This is someone else's process: ImGui's ini and log files would land in
      // whatever its working directory happens to be, and there is no reason for
      // an overlay to litter it.
      ctx.set_ini_filename(None);
      ctx.set_log_filename(None);
      r.context = Some(ctx);
    }
    diag::once("context");

    // Split borrow rather than a method call: the context, the GL objects and
    // the input state are three fields that have to be live at the same time, and
    // the compiler should have to be told that on purpose.
    let Render { context, last_frame, glow, backend, .. } = r;
    let Some(ctx) = context.as_mut() else { return };

    if !gpu_ready(ctx, glow, backend) {
      diag::once("gpu not ready");
      return;
    }
    diag::once("gpu ready");
    diag::once("io");

    let shown = crate::model::shown();
    let size;
    {
      let io = ctx.io_mut();
      // The pointer and the drawable's size come from the overlay's *own*
      // connection, which this same call drains, never from a query on the
      // target's.  On the GLX path the platform names the target's window and
      // nothing more: a round trip on the target's connection from inside its
      // present is a request the app thread waits on while the only thread that
      // reads that connection -- `winex11`'s driver -- waits on this very
      // present, which on Wine faults rather than merely parking the frame.  A
      // backend that already answered a size itself (Win32, macOS) passes
      // `window: None` and keeps its own.
      #[cfg(all(unix, not(target_os = "macos")))]
      let measured = crate::input::frame(io, target.window.unwrap_or(0), None, shown);
      #[cfg(not(all(unix, not(target_os = "macos"))))]
      let measured: Option<[f32; 2]> = None;
      size = measured.unwrap_or(target.size);
      io.display_size = size;
      // Points-per-frame is the same as the platform's pixels-per-point: ImGui
      // lays out in points and the renderer turns that into a pixel viewport with
      // this scale.  It is 1 everywhere a window size is already in pixels, so
      // only the macOS retina path has anything to say here.
      io.display_framebuffer_scale = [target.scale, target.scale];
      io.delta_time = delta_time(last_frame);
      #[cfg(not(all(unix, not(target_os = "macos"))))]
      let _ = &target;
    }

    if !shown {
      // Hidden: the target's image is left exactly as its own present left it.
      // No ImGui frame is built, so nothing is laid out and nothing is drawn.
      // Input still ran above, because that is what releases the grab on the
      // way down and listens for the show key on the way back up.
      return;
    }

    let ui = ctx.new_frame();
    crate::model::build(ui);
    // `render` hands back a borrow of the context, which is why the GL objects
    // had to be built above rather than inside `gpu_draw`: the renderer wants
    // `&mut Context` and the draw data holds one.
    let drawn = gpu_draw(glow, backend, ctx.render(), size);
    diag::once("drew");

    // The heartbeat the host reads.  Bumped only on a frame that actually
    // reached the GPU, so a host watching it stay at zero learns that the hook
    // is not firing rather than that the overlay is quiet.
    if drawn {
      if let Some(state) = crate::model::region() {
        state.frames.fetch_add(1, Ordering::Release);
      }
    }
  });
}


/// Temporary in-target tracing: the first time each reason is hit, say so once.
///
/// The overlay's host-visible signals (`frames` and `entered`) tell "the hook
/// never fired" from "the hook fired and gave up", but neither can say *why* a
/// live hook produced nothing -- "the hook fired and gave up" and "the hook drew
/// into a framebuffer nobody sees" look the same from outside.  For one
/// diagnostic pass those need telling apart, and the target's stderr is
/// inherited by the test harness.
#[cfg(feature = "opengl")]
mod diag {
  use std::sync::atomic::{AtomicU64, Ordering};

  /// One bit per distinct reason, keyed by a hash of its text.
  ///
  /// A bitmask rather than a `Mutex<Vec<&str>>` for a reason that is worth
  /// spelling out here: the obvious version -- `OnceLock` plus a `Mutex` plus a
  /// `Vec` -- printed all 141,000 lines of a ten-second run instead of four, so
  /// the "have I said this" test itself was the thing under suspicion.  A hash
  /// into an atomic has no lock to deadlock and no allocation to get wrong, and
  /// a collision can only suppress a line, never invent one.
  ///
  /// 256 bits rather than 64 because at 64 the collisions were frequent enough to
  /// eat real diagnostics -- a missing line reads as "this step did not happen",
  /// which is exactly the wrong conclusion to draw while bisecting.
  static SEEN: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

  /// Room for the prefix, a useful reason, an optional number, and the newline.
  const CAPACITY: usize = 128;

  pub fn once(reason: &'static str) {
    emit(reason, None)
  }

  /// [`once`], with a number appended.  For the same reasons, with the same
  /// truncation.
  ///
  /// Only the X11 path has a reason to print a number today; the Windows path
  /// uses [`once`] alone, so this is dead there.
  #[allow(dead_code)]
  pub fn value(reason: &'static str, number: u64) {
    emit(reason, Some(number))
  }

  fn emit(reason: &'static str, number: Option<u64>) {
    // FNV-1a, so the same reason always claims the same bit within a run.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in reason.as_bytes() {
      hash ^= *byte as u64;
      hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    let bit = 1u64 << (hash % 64);
    let word = (hash / 64) as usize % SEEN.len();
    if SEEN[word].fetch_or(bit, Ordering::AcqRel) & bit != 0 {
      return;
    }
    write_line(reason, number);
  }

  /// Format and write one line.  Raw `write(2)`, not `eprintln!`.
  ///
  /// The injected image's `std` has a `PT_TLS` segment that only `crate::tls`
  /// makes addressable, and `eprintln!` reaches thread-local state on its way to
  /// the fd -- so the one diagnostic that would report a fault in this module is
  /// itself the thing most likely to be the fault.  One syscall to a stack buffer
  /// has no such problem.
  fn write_line(reason: &str, number: Option<u64>) {
    let prefix = b"[overlay] frame: ";
    let mut line = [0u8; CAPACITY];
    let mut n = prefix.len().min(CAPACITY - 2);
    line[..n].copy_from_slice(&prefix[..n]);
    // Truncated rather than checked: a diagnostic that can panic is worse than
    // one that says slightly less, because the panic would be reported *by this
    // function* and read as the symptom it was meant to explain.
    let kept = reason.len().min(CAPACITY - 2 - n);
    line[n..n + kept].copy_from_slice(&reason.as_bytes()[..kept]);
    n += kept;
    if let Some(value) = number {
      let digits = decimal(value);
      let kept = digits.len().min(CAPACITY - 2 - n);
      line[n..n + kept].copy_from_slice(digits.as_bytes());
      n += kept;
    }
    line[n] = b'\n';
    let n = n + 1;
    write(&line[..n]);
  }

  /// Hand a line to the process's inherited stderr, resuming a short write.
  fn write(line: &[u8]) {
    let mut written = 0;
    while written < line.len() {
      // SAFETY: `line[written..]` is a live initialised slice, and fd 2 is the
      // process's inherited stderr.  A short write resumes from where it stopped
      // rather than restarting, so a partial line is never duplicated.
      let rc = unsafe { libc::write(2, line[written..].as_ptr().cast(), (line.len() - written) as _) };
      if rc <= 0 {
        return;
      }
      written += rc as usize;
    }
  }

  /// Hex digits of `value`, most significant first, into a fresh `String`.
  ///
  /// Allocating is fine here: this runs a handful of times per process, at
  /// points where the only alternative is a hand-rolled formatter, and the
  /// caller is a diagnostic that has already decided to spend a syscall.
  fn decimal(value: u64) -> String {
    // Twenty digits, because `u64::MAX` needs exactly twenty and a sixteen-digit
    // buffer is a panic waiting for the first pointer-sized value to be printed --
    // inside the one function that must never be able to fail.
    let mut digits = [0u8; 20];
    let mut n = 0;
    let mut value = value;
    loop {
      digits[n] = b'0' + (value % 10) as u8;
      value /= 10;
      n += 1;
      if value == 0 {
        break;
      }
    }
    digits[..n].iter().rev().map(|d| *d as char).collect()
  }
}

/// Time since the previous frame, clamped.
///
/// ImGui misbehaves with a zero or absurd delta — animations divide by it — and
/// the first frame has no previous frame to measure against.
#[cfg(feature = "opengl")]
fn delta_time(last_frame: &mut Option<Instant>) -> f32 {
  let now = Instant::now();
  let dt = match last_frame.replace(now) {
    Some(prev) => (now - prev).as_secs_f32(),
    None => 1.0 / 60.0,
  };
  if dt.is_finite() && dt > 0.0 { dt.min(0.1) } else { 1.0 / 60.0 }
}

/// Create the GL objects this thread needs, if they are not there already.
///
/// Returns false when the overlay cannot draw on this thread at all — no GL
/// context, or a `glow` that could not enumerate the entry points.  Callers
/// skip the frame rather than trying again next frame with the same answer, but
/// the check is cheap, so a context that appears later still gets picked up.
///
/// The `glow` context is built inside a `catch_unwind` because its loader
/// `panic!`s when `glGetString(GL_VERSION)` comes back null — which is exactly
/// what happens if this ever runs without a current GL context.  A panic here
/// would not be the overlay's crash to own: it would unwind out of an `extern
/// "C"` hook into the target's own frames.
#[cfg(feature = "opengl")]
fn gpu_ready(ctx: &mut imgui::Context, glow: &mut Option<glow::Context>, backend: &mut Option<ImGuiGl>) -> bool {
  diag::once("gpu_ready: enter");
  if glow.is_none() {
    // SAFETY: `platform::gl_proc` hands back the target's own entry point for
    // each exact GL symbol name `glow` asks for, and `glow` only ever calls a
    // slot it resolved to non-null.  The context is current on this thread
    // because the target is mid-present.
    *glow = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
      glow::Context::from_loader_function_cstr(|name| platform::gl_proc(name))
    }))
    .ok();
  }
  diag::once("gpu_ready: glow loaded");
  if glow.is_none() {
    return false;
  }

  if backend.is_none() {
    let Some(gl) = glow.as_ref() else { return false };
    let mut textures = imgui::Textures::<imgui_glow_renderer::glow::Texture>::new();
    diag::once("gpu_ready: renderer init");
    *backend = imgui_glow_renderer::Renderer::initialize(gl, ctx, &mut textures, false)
      .ok()
      .map(|renderer| ImGuiGl { renderer, textures });
    diag::once("gpu_ready: renderer init done");
  }
  backend.is_some()
}

/// Draw ImGui's geometry into the target's back buffer.
///
/// The framebuffer and viewport are set explicitly rather than left as the
/// target left them: at present time the target may still have its own
/// framebuffer object bound, and anything drawn then lands in *that* rather than
/// on screen.  Binding the default framebuffer is safe precisely because the
/// swap that follows reads the window's back buffer whatever is bound.
#[cfg(feature = "opengl")]
fn gpu_draw(glow: &mut Option<glow::Context>, backend: &mut Option<ImGuiGl>, draw_data: &imgui::DrawData, size: [f32; 2]) -> bool {
  let (Some(gl), Some(backend)) = (glow.as_ref(), backend.as_mut()) else { return false };
  // SAFETY: both calls are plain state setters, and the framebuffer target is
  // the window's own back buffer, which is what the swap that follows will
  // publish.  The renderer restores the blend and depth state it changes; the
  // bound framebuffer and viewport are the target's business again as soon as it
  // is handed back.
  unsafe {
    gl.bind_framebuffer(glow::FRAMEBUFFER, None);
    gl.viewport(0, 0, size[0] as i32, size[1] as i32);
  }
  backend.renderer.render(gl, &mut backend.textures, draw_data).is_ok()
}
