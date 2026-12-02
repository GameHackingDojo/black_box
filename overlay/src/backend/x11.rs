//! The X11/GLX present path: the present hook, drawable sizing, and pointer
//! input for a Unix OpenGL target.
//!
//! Everything here is resolved out of the target's own libX11 and libGL rather
//! than linked, because a manually mapped image has no entry in the loader's
//! search order.  The renderer itself -- the ImGui context, the `glow` objects,
//! and [`super::frame`] -- is platform-neutral and lives in [`super`]; this
//! module only supplies the two things it cannot know: the window's size and the
//! pointer's position, both asked about the *X window* behind the target's GLX
//! drawable.
//!
//! The Windows sibling is [`super::win32`]; only one of the two is compiled.

use std::ffi::c_void;
use std::mem::size_of;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::Inflight;
use super::{diag, frame, with_render, Pointer, Target};
/// Xlib's error handler as it was before the overlay replaced it.
///
/// Kept because it is the *target's* handler, not ours: putting it back on
/// teardown is the difference between the overlay borrowing Xlib's error
/// handling for as long as it is up and permanently changing how the process
/// reports a protocol error.
#[cfg(feature = "opengl")]
static PREVIOUS_X_HANDLER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

// ── Target-side plumbing ──────────────────────────────────────────────────
//
// Everything below runs inside the target, so every call into the target's own
// libraries is resolved through the loader rather than linked: this image is
// mapped by hand, so its GOT was filled in by the injector, and everything it
// needs has to be looked up rather than assumed.

#[cfg(feature = "opengl")]
fn resolve(name: &str) -> Option<*const std::ffi::c_void> {
  let c = std::ffi::CString::new(name).ok()?;
  // RTLD_DEFAULT, not RTLD_NEXT: with no link-map entry for this library, "the
  // next one after us" has no meaning.  The global scope is what holds the
  // target's real implementations.
  let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c.as_ptr()) };
  (!p.is_null()).then_some(p)
}

/// GLX's own types and the handful of protocol constants the overlay needs.
#[cfg(feature = "opengl")]
mod glx {
  #[repr(C)]
  #[allow(dead_code)]
  pub struct Display {
    _private: [u8; 0],
  }

  /// GLX's `Drawable`: an XID, so a pointer-sized integer rather than a pointer.
  ///
  /// `usize`, not `u64`: `GLXDrawable` is `XID`, and `XID` is `unsigned long`,
  /// which is 32 bits on i386 and 64 on x86_64.  Spelling it `u64` makes every
  /// GLX call take an extra stack word for the drawable on a 32-bit target, and
  /// the argument after it then lands one slot early -- `glXQueryDrawable`, for
  /// one, reads the attribute number as its `unsigned int *value` output pointer
  /// and writes to it.  `GLX_WINDOW` is `0x8022`, which is exactly the address
  /// that fault reported.
  ///
  /// Deliberately *not* the same type as an X `Window`, even though both are
  /// XIDs and both are `unsigned long`: a `GLXWindow` is a resource of libGL's
  /// own extension, not of the core X server, and handing one to `XGetWindowAttributes`
  /// or `XQueryPointer` is a protocol error that Xlib's default handler turns
  /// into `exit()`.  Keeping the two apart here is what stops that.
  pub type Drawable = usize;

  /// GLX 1.3 `glXQueryDrawable` attribute asking for the drawable's X window.
  ///
  /// From `GL/glx.h`, and written down rather than looked up because there is no
  /// libGL symbol for it -- the protocol number *is* the API.
  ///
  /// Worth reading next to `GLX_WIDTH` (`0x801D`) and `GLX_HEIGHT` (`0x801E`) in
  /// that header, because those are the two numbers a plausible mistake picks
  /// instead.  Asking for `GLX_WIDTH` answers 0 without a word: it is a valid
  /// request against a valid drawable, it just returns the drawable's width, and
  /// the result then gets used as an X resource id.  The first symptom is an
  /// `XGetWindowAttributes` failing with `BadWindow` on a resource that is a
  /// pixel count, which Xlib's default handler answers with `exit()`.
  pub const WINDOW: i32 = 0x8022;

  /// `GLX_WIDTH` (`0x801D`), the drawable's width in pixels.
  ///
  /// From `GL/glx.h`, next to `WINDOW`.  Unlike `WINDOW` this one is answered
  /// even by a driver that keeps the window association to itself, because the
  /// size is computed rather than remembered -- which is what makes it usable as
  /// a fallback identity for [`WINDOW`].
  pub const WIDTH: i32 = 0x801D;

  /// `GLX_HEIGHT` (`0x801E`), the drawable's height in pixels.
  pub const HEIGHT: i32 = 0x801E;

  /// `void glXSwapBuffers(Display *, GLXDrawable)`.
  pub type SwapBuffers = unsafe extern "C" fn(*mut Display, Drawable);
}

/// The target-side calls the overlay needs, resolved out of the target's own
/// libX11 and libGL rather than linked, for the same reason as `glXSwapBuffers`:
///
/// * a manually mapped image has a GOT the injector filled in, but no entry in
///   the loader's search order, so anything it does not relocate for itself has
///   to be looked up by name.
#[cfg(feature = "opengl")]
struct Xlib {
  get_window_attributes: unsafe extern "C" fn(*mut std::ffi::c_void, usize, *mut std::ffi::c_void) -> i32,
  query_tree: unsafe extern "C" fn(*mut std::ffi::c_void, usize, *mut usize, *mut usize, *mut *mut usize, *mut u32) -> i32,
  free: unsafe extern "C" fn(*mut std::ffi::c_void) -> i32,
  default_root_window: unsafe extern "C" fn(*mut std::ffi::c_void) -> usize,
  set_error_handler: unsafe extern "C" fn(*mut std::ffi::c_void) -> *mut std::ffi::c_void,
}

#[cfg(feature = "opengl")]
struct Glx {
  /// `glXQueryVersion(Display *, int *major, int *minor) -> Bool`.
  query_version: unsafe extern "C" fn(*mut glx::Display, *mut i32, *mut i32) -> i32,
  /// `glXQueryDrawable(Display *, GLXDrawable, int attribute, unsigned int *value)`.
  query_drawable: unsafe extern "C" fn(*mut glx::Display, glx::Drawable, i32, *mut u32),
}

/// The scratch space `XGetWindowAttributes` fills.
///
/// The layout is owned by [`crate::input::WindowAttributes`], which transcribes
/// the C struct so the compiler computes the offsets: this file used to carry a
/// byte-offset copy that was right only on x86_64.  `XGetWindowAttributes`'s
/// *reply* is larger than the struct -- it carries the `VISUALTYPE` the window's
/// visual came from, a variable-length property list -- so the buffer is padded
/// past it and only the struct's own prefix is read.
#[cfg(feature = "opengl")]
#[repr(C, align(16))]
struct XWindowAttributes {
  attrs: crate::input::WindowAttributes,
  _pad: [u8; 512 - size_of::<crate::input::WindowAttributes>()],
}

#[cfg(feature = "opengl")]
impl XWindowAttributes {
  /// Zeroed scratch, ready for `XGetWindowAttributes` to fill.
  fn new() -> Self {
    // SAFETY: every field is an integer or a pointer, so all-zero is a valid
    // value and the struct is fully overwritten on success.
    unsafe { std::mem::zeroed() }
  }

  /// `IsViewable`, the only `map_state` that means "on screen and reachable".
  const IS_VIEWABLE: i32 = crate::input::WindowAttributes::IS_VIEWABLE;
  /// `InputOutput`, the only `class` a drawable's window can be.
  const INPUT_OUTPUT: i32 = crate::input::WindowAttributes::INPUT_OUTPUT;

  fn size(&self) -> [f32; 2] {
    self.attrs.size()
  }
  fn depth(&self) -> i32 {
    self.attrs.depth()
  }

  fn map_state(&self) -> i32 {
    self.attrs.map_state()
  }

  fn is_window(&self) -> bool {
    self.attrs.is_window()
  }
}

/// The two Xlib calls the overlay needs, resolved out of the target's own
/// libX11, cached in `slot`.
///
/// Returns a copy rather than a borrow: `Xlib` is two function pointers, so
/// copying it out is free, and it means the callers below do not have to keep a
/// borrow of the render state alive across a call into libX11.
#[cfg(feature = "opengl")]
fn xlib(slot: &mut Option<Xlib>) -> Option<Xlib> {
  if slot.is_none() {
    if let (Some(get), Some(tree), Some(free), Some(root), Some(setter)) = (
      resolve("XGetWindowAttributes"),
      resolve("XQueryTree"),
      resolve("XFree"),
      resolve("XDefaultRootWindow"),
      resolve("XSetErrorHandler"),
    ) {
      *slot = Some(Xlib {
        // SAFETY: all five are looked up by the exact symbol names above, in a
        // process that has already resolved and called libX11 at least once
        // (the target's own event loop is what put us on this thread).  The
        // signatures are Xlib's own, which is what makes the `void*` for
        // `XErrorEvent` sound: the handler below never dereferences it.
        get_window_attributes: unsafe { std::mem::transmute::<*const std::ffi::c_void, unsafe extern "C" fn(*mut std::ffi::c_void, usize, *mut std::ffi::c_void) -> i32>(get) },
        query_tree: unsafe { std::mem::transmute::<*const std::ffi::c_void, unsafe extern "C" fn(*mut std::ffi::c_void, usize, *mut usize, *mut usize, *mut *mut usize, *mut u32) -> i32>(tree) },
        free: unsafe { std::mem::transmute::<*const std::ffi::c_void, unsafe extern "C" fn(*mut std::ffi::c_void) -> i32>(free) },
        default_root_window: unsafe { std::mem::transmute::<*const std::ffi::c_void, unsafe extern "C" fn(*mut std::ffi::c_void) -> usize>(root) },
        set_error_handler: unsafe { std::mem::transmute::<*const std::ffi::c_void, unsafe extern "C" fn(*mut std::ffi::c_void) -> *mut std::ffi::c_void>(setter) },
      });
    }
  }
  slot.as_ref().map(|x| Xlib {
    get_window_attributes: x.get_window_attributes,
    query_tree: x.query_tree,
    free: x.free,
    default_root_window: x.default_root_window,
    set_error_handler: x.set_error_handler,
  })
}

/// A non-fatal Xlib error handler, installed for the overlay's lifetime.
///
/// Xlib's default handler calls `exit()` -- not `abort()`, not a longjmp: it
/// ends the *target*.  That is the right default for a program that trusts its
/// own requests and the wrong one for a program issuing requests about windows
/// it did not create and cannot keep alive.  [`find_window`] walks the window
/// tree of a live, mutating window system and asks about windows that can be
/// destroyed by another client between the listing and the query, so it is going
/// to provoke `BadWindow` eventually; the handler below is what turns that from
/// "the target quit" into "this window was not the one".
///
/// Returning 0 is Xlib's "handled": the error is counted and dropped, and the
/// call that caused it returns whatever it returns for a failure.  Deliberately
/// not more clever -- an `XErrorEvent` carries a request serial, and matching
/// that against our own request bookkeeping is exactly the kind of state that
/// goes stale in a process we do not own.
///
/// Must not lock, allocate, or call back into Xlib: Xlib calls error handlers
/// with its own internal lock held.
#[cfg(feature = "opengl")]
unsafe extern "C" fn nonfatal_x_error(_display: *mut std::ffi::c_void, _event: *mut std::ffi::c_void) -> i32 {
  0
}

/// libGL's drawable introspection, resolved once.
#[cfg(feature = "opengl")]
fn glx(slot: &mut Option<Glx>) -> Option<Glx> {
  if slot.is_none() {
    if let (Some(version), Some(drawable)) = (resolve("glXQueryVersion"), resolve("glXQueryDrawable")) {
      *slot = Some(Glx {
        // SAFETY: both are looked up by the exact GLX symbol names above, in a
        // process whose libGL has already been resolved and called.
        query_version: unsafe { std::mem::transmute::<*const std::ffi::c_void, unsafe extern "C" fn(*mut glx::Display, *mut i32, *mut i32) -> i32>(version) },
        query_drawable: unsafe { std::mem::transmute::<*const std::ffi::c_void, unsafe extern "C" fn(*mut glx::Display, glx::Drawable, i32, *mut u32)>(drawable) },
      });
    }
  }
  slot.as_ref().map(|g| Glx {
    query_version: g.query_version,
    query_drawable: g.query_drawable,
  })
}

/// The X window behind a GLX drawable, cached per drawable.
///
/// This is not a convenience.  `glXCreateWindow` returns a `GLXWindow`, which is
/// libGL's own resource type; the X server has never heard of it.  Asking
/// `XGetWindowAttributes` or `XQueryPointer` about one is a protocol error, and
/// Xlib's *default* error handler responds by calling `exit()` -- so getting
/// this wrong does not fail the overlay, it kills the target.  The overlay
/// therefore translates first, and treats a translation it cannot do as "do not
/// ask X anything this frame" rather than as a reason to ask anyway.
///
/// GLX 1.3 introduced both the `GLX_WINDOW` query and the drawable types it
/// works on, so the version is checked first: sending a 1.3 request to a 1.2
/// server is itself a protocol error, with the same fatal handler behind it.
///
/// **The query is a preference, not a requirement.**  A server is free to answer
/// `GLX_WINDOW` with 0, and Mesa's own GLX does: the association between a
/// `GLXWindow` and its `Window` lives in the client, so a driver that never
/// round-trips the drawable's creation to the server has nothing to look the
/// answer up in, and reports "no window" instead of the one the caller already
/// owns.  So a 0 here means "ask the window system a different way", not "give
/// up": [`find_window`] walks the tree for a window whose size matches the
/// drawable's, which this driver answers for [`GLX_WIDTH`]/[`GLX_HEIGHT`].
#[cfg(feature = "opengl")]
fn x_window(display: *mut std::ffi::c_void, drawable: glx::Drawable, platform: &mut Platform) -> Option<usize> {
  if platform.drawable == drawable && platform.window != 0 {
    return Some(platform.window);
  }
  let Some(gl) = glx(&mut platform.glx) else {
    diag::once("x_window: glx unresolved");
    return None;
  };
  if !platform.glx_version_asked {
    let (mut major, mut minor) = (0i32, 0i32);
    // SAFETY: both out-pointers refer to live locals of the declared width, and
    // `glXQueryVersion` is the one GLX call that cannot fail into a protocol
    // error: it answers on every version of GLX.
    let ok = unsafe { (gl.query_version)(display as *mut glx::Display, &mut major, &mut minor) };
    platform.glx_version_asked = true;
    platform.glx_can_query_drawable = ok != 0 && (major > 1 || (major == 1 && minor >= 3));
    diag::value("x_window: glx version", (major as u64) * 1000 + minor as u64);
    diag::value("x_window: glx query_version ok", ok as u64);
  }

  let mut win = 0usize;
  if platform.glx_can_query_drawable {
    let mut asked = 0u32;
    // SAFETY: `asked` is a live local, `drawable` is the target's own
    // `GLXDrawable` handed through from its `glXSwapBuffers` call, and the
    // version check above established that the server understands the request.
    unsafe { (gl.query_drawable)(display as *mut glx::Display, drawable, glx::WINDOW, &mut asked) };
    win = asked as usize;
    diag::once("x_window: query_drawable answered");
  }
  if win == 0 {
    win = find_window(display, drawable_size(display, drawable, &gl), &mut platform.xlib)?;
    diag::once("x_window: found by size");
  }
  diag::once("x_window: resolved");
  platform.drawable = drawable;
  platform.window = win;
  Some(win)
}

/// The drawable's size in pixels, straight from GLX.
///
/// Used to identify the window when `GLX_WINDOW` is unavailable: a size is the
/// one property a drawable and its window necessarily share, and unlike the
/// window association it is computed by the driver rather than remembered by
/// the client that made the drawable.
///
/// Returns `None` for the drawable types GLX reports a size of 0 for -- a
/// pixmap and a pbuffer both legitimately have none here -- because a size of 0
/// would match every window that has not been sized yet.
#[cfg(feature = "opengl")]
fn drawable_size(display: *mut std::ffi::c_void, drawable: glx::Drawable, gl: &Glx) -> Option<(u32, u32)> {
  let mut width = 0u32;
  let mut height = 0u32;
  // SAFETY: both out-pointers refer to live locals of the declared width, and
  // both attributes are defined for every drawable type in GLX 1.3.
  unsafe {
    (gl.query_drawable)(display as *mut glx::Display, drawable, glx::WIDTH, &mut width);
    (gl.query_drawable)(display as *mut glx::Display, drawable, glx::HEIGHT, &mut height);
  }
  diag::value("drawable_size: w", width as u64);
  diag::value("drawable_size: h", height as u64);
  (width != 0 && height != 0).then_some((width, height))
}

/// Find the X window a drawable of this size is presenting into.
///
/// The fallback for a server that will not report `GLX_WINDOW`.  It walks the
/// window tree from the root and returns the first window that is viewable and
/// exactly the drawable's size.
///
/// **A heuristic, and it is deliberately a loose one.**  There is no protocol
/// link between a `GLXWindow` and a `Window` to follow once the driver has
/// declined to give one, so this matches on the property the two must share.  It
/// is exact for the usual case -- one application window, drawn at its native
/// size -- and wrong for a target with several same-sized windows, where it
/// returns one of them and the overlay's mouse coordinates are off by the
/// difference between their origins.  That failure is a misplaced overlay
/// rather than a dead one, and it is the honest ceiling of what can be done
/// without the driver's cooperation.
///
/// Depth is checked as well as size, because two windows can share dimensions
/// and only one of them can be the one a GL context was made current against
/// for a given visual.  The whole walk happens under
/// [`nonfatal_x_error`], which is what makes asking about windows that another
/// client may destroy mid-walk survivable.
#[cfg(feature = "opengl")]
fn find_window(display: *mut std::ffi::c_void, size: Option<(u32, u32)>, xlib_slot: &mut Option<Xlib>) -> Option<usize> {
  let (want_w, want_h) = size?;
  let x = xlib(xlib_slot)?;
  // SAFETY: `display` is the target's own connection, handed through from its
  // `glXSwapBuffers` call, and `XDefaultRootWindow` takes nothing else.
  let root = unsafe { (x.default_root_window)(display) };
  if root == 0 {
    return None;
  }
  let depth = window_depth(display, root, &x)?;
  diag::value("find_window: searching", (want_w as u64) << 32 | want_h as u64);
  let found = scan_for_window(display, root, (want_w, want_h, depth), 0, &x);
  diag::once("find_window: walked");
  found
}

/// The root window's depth, used to rule out same-size windows on other visuals.
#[cfg(feature = "opengl")]
fn window_depth(display: *mut std::ffi::c_void, window: usize, x: &Xlib) -> Option<u32> {
  let mut attrs = XWindowAttributes::new();
  // SAFETY: `attrs` is a 512-byte buffer and `XGetWindowAttributes` writes 336
  // bytes on x86_64, so there is room for everything it will store.
  let ok = unsafe { (x.get_window_attributes)(display, window, &mut attrs as *mut _ as *mut std::ffi::c_void) };
  (ok != 0).then(|| attrs.depth() as u32)
}

/// Depth-first search for a viewable window of the wanted size and depth.
///
/// Bounded in depth because the search is for the *target's* window, which is
/// never more than a reparenting window manager's frame below the root; an
/// unbounded walk over a live desktop's window graph would spend the frame
/// budget of a hook that runs at present time.
#[cfg(feature = "opengl")]
fn scan_for_window(display: *mut std::ffi::c_void, window: usize, want: (u32, u32, u32), depth: u32, x: &Xlib) -> Option<usize> {
  const MAX_DEPTH: u32 = 4;

  let mut root = 0usize;
  let mut parent = 0usize;
  let mut children: *mut usize = std::ptr::null_mut();
  let mut count = 0u32;
  // SAFETY: all five out-pointers are live locals of the declared widths, and
  // `children` starts null so the `XFree` below is unconditional on the paths
  // that return early.
  let ok = unsafe { (x.query_tree)(display, window, &mut root, &mut parent, &mut children, &mut count) };
  if ok == 0 || children.is_null() {
    return None;
  }
  // SAFETY: Xlib filled `children` with `count` windows, so the slice is
  // exactly the array it allocated; the pointer stays valid until the `XFree`
  // at the end of this function, which happens on every path out.
  let slice = unsafe { std::slice::from_raw_parts(children, count as usize) };

  let mut found = None;
  for &child in slice {
    let mut attrs = XWindowAttributes::new();
    // SAFETY: as in `window_depth` -- a live 512-byte buffer for a 336-byte write.
    if unsafe { (x.get_window_attributes)(display, child, &mut attrs as *mut _ as *mut std::ffi::c_void) } == 0 {
      continue;
    }
    if attrs.size() == [want.0 as f32, want.1 as f32] && attrs.depth() as u32 == want.2 && attrs.map_state() == XWindowAttributes::IS_VIEWABLE {
      diag::value("find_window: candidate", child as u64);
      found = Some(child);
      break;
    }
    if depth < MAX_DEPTH && attrs.is_window() {
      if let Some(hit) = scan_for_window(display, child, want, depth + 1, x) {
        found = Some(hit);
        break;
      }
    }
  }
  // SAFETY: `children` came from `XQueryTree` and is being handed back to the
  // allocator Xlib itself used for it, which is the only correct way to release
  // it -- `Vec::from_raw_parts` would be a different allocator entirely.
  unsafe { (x.free)(children.cast()) };
  found
}

/// The trampoline the injector minted when it hooked `glXSwapBuffers` at its
/// *definition* rather than at a GOT slot.
///
/// A Wine/Proton GL target resolves the entry point out of a `dlopen`ed
/// `libGL.so.1` and keeps the pointer, so the injector patches the library's own
/// `glXSwapBuffers` prologue.  The definition then begins with a jump to this
/// hook, and a `dlsym` for it resolves back here — so the only copy of the real
/// prologue is the trampoline the injector published into this slot.  Zero means
/// the hook is a GOT redirect instead, and the real swap is resolved as usual.
#[cfg(feature = "opengl")]
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_REAL_GLX: AtomicUsize = AtomicUsize::new(0);

/// The same, for `eglSwapBuffers`.
#[cfg(feature = "opengl")]
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_REAL_EGL: AtomicUsize = AtomicUsize::new(0);

/// The present hook.
///
/// Exported under the target's own symbol name, which is the whole trick: the
/// injector points the target's GOT slots here, so the target calls this instead
/// of libGL's, once per frame, with its context current.
///
/// Draw-then-swap.  The overlay's geometry has to be in the back buffer before
/// the swap that publishes it; drawing afterwards would land in the *next*
/// frame's buffer, one frame late and torn against whatever the target clears
/// at the top of its frame.
///
/// The `catch_unwind` is not decoration.  This is an `extern "C"` entry point
/// called from the target's own frames: anything unwinding out of it is an
/// `abort`, so a panic in the overlay's half has to stop at this boundary.  The
/// real swap still runs either way — a frame without the overlay on it is a
/// frame the user can keep playing.
#[cfg(feature = "opengl")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn glXSwapBuffers(display: *mut std::ffi::c_void, drawable: glx::Drawable) {
  // Counted for the whole hook, *including* the real swap, and the real swap is
  // the part that is easy to forget: it takes the same `RENDER` lock the overlay's
  // half does, and it is where a presenting thread spends almost all of its time.
  // A count that stopped at the end of [`frame`] would read zero while the thread
  // was holding that lock, and the teardown -- which needs `RENDER` first -- would
  // then be redirected onto the very thread holding it.  Over-counting costs the
  // wait a few microseconds; under-counting costs it the target.
  let _inflight = Inflight::enter();
  let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| frame(display, drawable)));
  // A published trampoline wins: it is the real prologue when the injector hooked
  // the target's own GL definition, and resolving through `dlsym` would only find
  // this hook again.  A zero slot means a GOT redirect, where the real symbol is
  // untouched and `real_swap` resolves it as usual.
  let published = MURAMASA_OVERLAY_REAL_GLX.load(Ordering::Acquire);
  let real = if published != 0 {
    unsafe { std::mem::transmute::<usize, glx::SwapBuffers>(published) }
  } else {
    let Some(real) = with_render(|r| r.platform.real_swap()) else { return };
    let self_ptr = glXSwapBuffers as *const () as *mut libc::c_void;
    let real_ptr = real as *const () as *mut libc::c_void;
    if real_ptr == self_ptr {
      return;
    }
    real
  };
  // SAFETY: `real` is libGL's own `glXSwapBuffers` — either the GOT target's real
  // symbol or the published trampoline that finishes its prologue — and
  // `display`/`drawable` are the arguments this function was handed, passed
  // through unchanged.
  unsafe { real(display as *mut glx::Display, drawable) };
}
#[cfg(feature = "opengl")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn eglSwapBuffers(_display: *mut std::ffi::c_void, _surface: *mut std::ffi::c_void) -> i32 {
  let _inflight = crate::Inflight::enter();
  let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| frame(core::ptr::null_mut(), 0)));
  // Same rule as `glXSwapBuffers`: a published trampoline is the real
  // `eglSwapBuffers` when the injector hooked the definition, and `dlsym` would
  // otherwise resolve straight back to this hook.
  let published = MURAMASA_OVERLAY_REAL_EGL.load(Ordering::Acquire);
  let real = if published != 0 {
    published as *mut libc::c_void
  } else {
    let real = unsafe { libc::dlsym(libc::RTLD_NEXT, c"eglSwapBuffers".as_ptr()) };
    if real.is_null() { unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"eglSwapBuffers".as_ptr()) } } else { real }
  };
  if !real.is_null() {
    let self_ptr = eglSwapBuffers as *const () as *mut libc::c_void;
    if real == self_ptr {
      return 0;
    }
    let f: unsafe extern "C" fn(*mut std::ffi::c_void, *mut std::ffi::c_void) -> i32 = unsafe { std::mem::transmute(real) };
    unsafe { f(_display, _surface) }
  } else {
    0
  }
}

#[cfg(feature = "opengl")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vkQueuePresentKHR(queue: *mut std::ffi::c_void, present_info: *const std::ffi::c_void) -> i32 {
  let _inflight = crate::Inflight::enter();
  let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| frame(core::ptr::null_mut(), 0)));
  // Avoid finding our own exported symbol if linked into the same binary
  let real = unsafe { libc::dlsym(libc::RTLD_NEXT, c"vkQueuePresentKHR".as_ptr()) };
  let real = if real.is_null() { unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"vkQueuePresentKHR".as_ptr()) } } else { real };
  if !real.is_null() {
    // Don't recurse if we somehow resolved back to ourselves
    let self_ptr = vkQueuePresentKHR as *const () as *mut libc::c_void;
    if real == self_ptr {
      return 0;
    }
    let f: unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_void) -> i32 = unsafe { std::mem::transmute(real) };
    unsafe { f(queue, present_info) }
  } else {
    0
  }
}

#[cfg(feature = "opengl")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vkGetInstanceProcAddr(instance: *mut std::ffi::c_void, p_name: *const std::ffi::c_char) -> *mut std::ffi::c_void {
  if !p_name.is_null() {
    let name = unsafe { std::ffi::CStr::from_ptr(p_name).to_bytes() };
    if name == b"vkQueuePresentKHR" { return vkQueuePresentKHR as *mut std::ffi::c_void; }
    if name == b"vkQueuePresentKHR2" { return vkQueuePresentKHR as *mut std::ffi::c_void; }
  }
  let real = unsafe { libc::dlsym(libc::RTLD_NEXT, c"vkGetInstanceProcAddr".as_ptr()) };
  let real = if real.is_null() { unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"vkGetInstanceProcAddr".as_ptr()) } } else { real };
  if !real.is_null() {
    let self_ptr = vkGetInstanceProcAddr as *const () as *mut libc::c_void;
    if real == self_ptr { return std::ptr::null_mut(); }
    let f: unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_char) -> *mut std::ffi::c_void = unsafe { std::mem::transmute(real) };
    unsafe { f(instance, p_name) }
  } else { std::ptr::null_mut() }
}

#[cfg(feature = "opengl")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn vkGetDeviceProcAddr(device: *mut std::ffi::c_void, p_name: *const std::ffi::c_char) -> *mut std::ffi::c_void {
  if !p_name.is_null() {
    let name = unsafe { std::ffi::CStr::from_ptr(p_name).to_bytes() };
    if name == b"vkQueuePresentKHR" { return vkQueuePresentKHR as *mut std::ffi::c_void; }
    if name == b"vkQueuePresentKHR2" { return vkQueuePresentKHR as *mut std::ffi::c_void; }
  }
  let real = unsafe { libc::dlsym(libc::RTLD_NEXT, c"vkGetDeviceProcAddr".as_ptr()) };
  let real = if real.is_null() { unsafe { libc::dlsym(libc::RTLD_DEFAULT, c"vkGetDeviceProcAddr".as_ptr()) } } else { real };
  if !real.is_null() {
    let self_ptr = vkGetDeviceProcAddr as *const () as *mut libc::c_void;
    if real == self_ptr { return std::ptr::null_mut(); }
    let f: unsafe extern "C" fn(*mut std::ffi::c_void, *const std::ffi::c_char) -> *mut std::ffi::c_void = unsafe { std::mem::transmute(real) };
    unsafe { f(device, p_name) }
  } else { std::ptr::null_mut() }
}


// ── The platform interface `super` calls back into ────────────────────────

/// The X11 side of the render backend.
///
/// The cached slots and the drawable→window translation, all created on the
/// first present that needs them.
#[derive(Default)]
pub struct Platform {
  xlib: Option<Xlib>,
  glx: Option<Glx>,
  /// Whether `glXQueryVersion` has been asked yet, and whether the answer was
  /// new enough for `glXQueryDrawable`.  Kept apart because both have to be
  /// answered once and never re-asked: version is a property of the connection,
  /// and re-asking would be a request per frame for an answer that cannot
  /// change.
  glx_version_asked: bool,
  glx_can_query_drawable: bool,
  /// The drawable → window translation, remembered so the per-frame cost is a
  /// comparison rather than a round trip.  A target that resizes by recreating
  /// its window presents a new drawable, and the mismatch re-resolves.
  drawable: glx::Drawable,
  window: usize,
  /// The real `glXSwapBuffers`, looked up once.  Safe to cache across the hook
  /// precisely because the redirect was a GOT patch and not a link-map entry:
  /// the global scope still points at libGL, so this is libGL's function and
  /// calling it cannot come back through the hook.
  real_swap: usize,
}

impl Platform {
  /// Take Xlib's error handling off the process's hands for as long as the
  /// overlay is up.  Nothing else can make a protocol error *less* likely than
  /// it already is, and the cost of being wrong is the target exiting -- so the
  /// default handler has to go before the first request, not after the first
  /// failure.
  ///
  /// Always answers `true`: the present redirect is the injector's, so a hook
  /// exists whether or not Xlib happened to resolve, and failing here would
  /// report the injection as dead when it is not.
  pub fn install(&mut self) -> bool {
    if let Some(x) = xlib(&mut self.xlib) {
      // SAFETY: `nonfatal_x_error` has Xlib's `XErrorHandler` signature and
      // touches neither of its arguments, and Xlib returns the previous handler
      // so it can be put back on teardown.
      let previous = unsafe { (x.set_error_handler)(nonfatal_x_error as *mut c_void) };
      PREVIOUS_X_HANDLER.store(previous as usize, Ordering::Release);
    }
    true
  }

  /// Hand Xlib's error handling back before the last overlay request could
  /// still be in flight, so the target is left exactly as it was found.
  pub fn remove(&mut self) {
    if let Some(x) = xlib(&mut self.xlib) {
      let previous = PREVIOUS_X_HANDLER.swap(0, Ordering::AcqRel) as *mut c_void;
      if !previous.is_null() {
        // SAFETY: the value came from `XSetErrorHandler` and is a live handler
        // pointer, or null when the overlay never replaced one.
        unsafe { (x.set_error_handler)(previous) };
      }
    }
  }

  /// This frame's on-screen target: the target's window, and nothing else.
  ///
  /// The window id is the whole answer, and it costs no round trip: it comes
  /// from `glXQueryDrawable`, which the driver answers out of state it already
  /// holds.  Both the size and the pointer are asked on the overlay's *own*
  /// connection instead ([`crate::input`]): this file's last Xlib calls on the
  /// target's display are gone, because a round trip on that connection from
  /// inside its present is queued behind work only `winex11`'s driver thread
  /// does, and that thread is waiting on this present.
  pub fn target(&mut self, display: *mut c_void, drawable: glx::Drawable) -> Option<Target> {
    let window = x_window(display, drawable, self)?;
    Some(Target { size: [0.0, 0.0], scale: 1.0, pointer: Pointer::unknown(), window: Some(window) })
  }

  /// libGL's real `glXSwapBuffers`, resolved once and cached.
  pub fn real_swap(&mut self) -> Option<glx::SwapBuffers> {
    if self.real_swap == 0 {
      if let Some(p) = resolve("glXSwapBuffers") {
        self.real_swap = p as usize;
      }
    }
    match self.real_swap {
      0 => None,
      addr => Some(unsafe { std::mem::transmute::<usize, glx::SwapBuffers>(addr) }),
    }
  }
}

/// Resolve one GL entry point out of the target's loaded libraries.
///
/// `RTLD_DEFAULT`, not `RTLD_NEXT`: with no link-map entry for this library,
/// "the next one after us" has no meaning.  The global scope is what holds the
/// target's real implementations.
pub fn gl_proc(name: &std::ffi::CStr) -> *const c_void {
  unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) as *const c_void }
}
