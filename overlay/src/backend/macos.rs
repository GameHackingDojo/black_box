//! The macOS/AppKit present path: the `flushBuffer` swizzle, drawable sizing,
//! and pointer input for a native OpenGL target.
//!
//! This backend is the odd one out among the OpenGL platforms, and in the same
//! way [`crate::metal`] is: there is no call *site* for the injector to rewrite.
//! A GLX or WGL target resolves `glXSwapBuffers`/`wglSwapBuffers` through a
//! loader-filled slot -- a GOT entry, an IAT slot -- and the injector owns that
//! slot before the first frame.  A macOS GL target presents by sending
//! `-[NSOpenGLContext flushBuffer]` to a class in the shared cache, and the only
//! place to stand is inside that method.  So, as with Metal, the hook here is a
//! swizzle the image installs itself.
//!
//! # Why the context travels through a thread-local
//!
//! [`super::frame`] is deliberately platform-neutral: it takes the same
//! `(display, drawable)` pair from every platform and asks the platform module
//! for a [`Target`].  On X11 those two are the connection and the GLX drawable;
//! on WGL the HDC.  AppKit has neither -- what it has is the `NSOpenGLContext`
//! the hook was handed, which is not in the frame call's signature.  Since the
//! hook and the `target` call it triggers run on the same thread with nothing
//! yielded between them, stashing the receiver in a thread-local is the whole of
//! the plumbing.
//!
//! This is the one place it is safe to use `thread_local!` in this crate.  The
//! warning in [`super`]'s docs is about the *manually mapped* Linux image, which
//! the loader never registered and glibc therefore gives no TLS slot.  A macOS
//! image arrives through `dlopen`, so dyld registers it and its thread-locals
//! work like any other library's.
//!
//! # What it does not cover
//!
//! Only `-[NSOpenGLContext flushBuffer]` is hooked.  A target that keeps an
//! `NSOpenGLView` or `NSOpenGLLayer` normally still goes through it (their own
//! drawing is followed by a flush of their context), but one that presents by
//! calling `CGLFlushDrawable` on a raw CGL context, with no `NSOpenGLContext` in
//! sight, never reaches this code.  There is no `dlopen`-reachable way to
//! interpose a C symbol in the shared cache, so that class of target is out of
//! reach for this image and is left to the Metal backend's runtime probe to
//! reject.

// `NSOpenGLContext` (and the whole AppKit OpenGL API) is formally deprecated in
// favour of Metal, but this module exists precisely to cover the targets that
// still present through it, so the deprecation is acknowledged rather than
// avoided.
#![allow(deprecated)]

use std::cell::Cell;
use std::ffi::{c_void, CStr};
use std::panic::AssertUnwindSafe;
use std::sync::Mutex;

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Imp, Sel};
use objc2::{ffi, msg_send, sel};
use objc2_app_kit::{NSEvent, NSOpenGLContext, NSView};

use super::{frame, Pointer, Target};
use crate::Inflight;

// The `NSOpenGLContext` a `flushBuffer` hook is currently running for.
//
// Set immediately before [`frame`] and cleared immediately after, on the thread
// that owns the context -- GL contexts are single-threaded, so this is both
// correct and private.
thread_local! {
  static CURRENT: Cell<*mut AnyObject> = const { Cell::new(std::ptr::null_mut()) };
}

/// The `flushBuffer` selector, which takes no arguments and returns nothing.
type FlushFn = unsafe extern "C-unwind" fn(*mut AnyObject, Sel);

/// A method this backend replaced, and what to call instead.
#[derive(Clone, Copy)]
struct Patch {
  /// The class whose own implementation was replaced.
  class: &'static AnyClass,
  /// The implementation that was there before.
  original: Imp,
}

/// Every method replaced so far, guarded by this lock.
static PATCHES: Mutex<Vec<Patch>> = Mutex::new(Vec::new());

#[derive(Default)]
pub struct Platform {}

impl Platform {
  /// Install the present hook.
  ///
  /// Answers whether anything was hookable: zero patches means no class in this
  /// process implements `flushBuffer`, which is the honest signal that this
  /// image has nothing to do here and lets the injector fall through to Metal.
  pub fn install(&mut self) -> bool {
    let patched = swizzle();
    crate::diag::note_hex("overlay/gl(macos): flushBuffer methods replaced=", patched as u64);
    patched > 0
  }

  /// Stop drawing, leaving the swizzle in place.
  ///
  /// Same reasoning as the Metal backend: undoing a swizzle races a thread
  /// already inside the hook, and the disabled check in [`frame`] is what makes
  /// the target present as it did before.  There is nothing else to release --
  /// the GL objects belong to the target's context and go with it.
  pub fn remove(&mut self) {}

  /// This frame's on-screen target, resolved from the stashed context.
  pub fn target(&mut self, _display: *mut c_void, _drawable: u64) -> Option<Target> {
    let context = CURRENT.with(|c| c.get());
    if context.is_null() {
      return None;
    }
    // SAFETY: `CURRENT` only ever holds the live receiver of a `flushBuffer`
    // the runtime just messaged, and is cleared before the hook returns.
    let context = unsafe { &*(context as *const NSOpenGLContext) };

    // `-[NSOpenGLContext view]` is main-thread-only, but the overlay has to ask
    // from whatever thread the target presents on.  Going through `msg_send`
    // sidesteps the `MainThreadMarker` the binding demands for the same reason
    // the call is guarded at all: a raise here is caught by the hook and costs
    // one frame, not the process.
    let view: Option<Retained<NSView>> = unsafe { msg_send![context, view] };
    let view = view?;
    let Some(window) = view.window() else { return None };

    let bounds = view.bounds();
    if !(bounds.size.width > 0.0 && bounds.size.height > 0.0) {
      return None;
    }
    // Retina reports 2.0 here; anything non-finite or non-positive would make
    // the viewport degenerate, so it is treated as no backing scale at all.
    let scale = window.backingScaleFactor() as f32;
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };

    let in_window = window.mouseLocationOutsideOfEventStream();
    let local = view.convertPoint_fromView(in_window, None);
    let buttons = NSEvent::pressedMouseButtons();
    let pointer = Pointer {
      pos: [local.x as f32, (bounds.origin.y + bounds.size.height - local.y) as f32],
      down: [buttons & 1 != 0, buttons & 2 != 0, buttons & 4 != 0, false, false],
      wheel: 0.0,
    };

    Some(Target { size: [bounds.size.width as f32, bounds.size.height as f32], scale, pointer, window: None })
  }
}

/// Resolve one OpenGL entry point out of the target's own framework.
///
/// `RTLD_DEFAULT` searches the images already in the process, which is exactly
/// the set the target's GL context was built from; a target with no OpenGL
/// loaded simply resolves nothing and `glow` stays unbuilt.
pub fn gl_proc(name: &CStr) -> *const c_void {
  // SAFETY: `name` is a valid NUL-terminated string for the duration of the
  // call, and `dlsym` does not retain it.
  unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) as *const c_void }
}

/// Replace `flushBuffer` on `NSOpenGLContext` and any subclass that overrides
/// it, once.
///
/// Returns how many implementations were replaced; zero means no class in this
/// process speaks `flushBuffer`.  Idempotent, like the Metal swizzle: a second
/// call reports the same count without patching again.
fn swizzle() -> usize {
  let mut patches = PATCHES.lock().unwrap_or_else(|e| e.into_inner());
  if !patches.is_empty() {
    return patches.len();
  }
  let Some(base) = AnyClass::get(c"NSOpenGLContext") else {
    return 0;
  };
  let selector = sel!(flushBuffer);
  for class in AnyClass::classes().iter().copied() {
    if !is_kind_of(class, base) {
      continue;
    }
    let Some(method) = class.instance_method(selector) else { continue };
    // Only the class that implements the method itself: a subclass that merely
    // inherits it gets the base class's hook through the chain anyway, and a
    // redundant copy would only add another entry to [`original`]'s walk.
    let inherited = class.superclass().and_then(|sup| sup.instance_method(selector));
    if inherited.is_some_and(|inherited| std::ptr::eq(inherited, method)) {
      continue;
    }
    // SAFETY: `hook_flush_buffer` has the method's own signature, and the
    // returned `Imp` is the implementation being replaced.
    let original = unsafe { method.set_implementation(hook_imp()) };
    patches.push(Patch { class, original });
  }
  patches.len()
}

/// Whether `class` is `ancestor` or inherits from it.
fn is_kind_of(mut class: &AnyClass, ancestor: &AnyClass) -> bool {
  loop {
    if std::ptr::eq(class, ancestor) {
      return true;
    }
    match class.superclass() {
      Some(sup) => class = sup,
      None => return false,
    }
  }
}

/// A [`FlushFn`] as an [`Imp`] the runtime can install.
fn hook_imp() -> Imp {
  // SAFETY: both are `extern "C"` function pointers with the same shape; `Imp`
  // is untyped only because it has to fit every selector.
  unsafe { std::mem::transmute::<FlushFn, Imp>(hook_flush_buffer) }
}

/// The replacement for `-[NSOpenGLContext flushBuffer]`.
///
/// Draws the overlay into the context's back buffer and then flushes it, which
/// is the draw-then-present order the GLX/WGL paths get from their redirect.
/// The frame body is wrapped the same way the Metal hook wraps its own: a panic
/// must not unwind into the target's frames, and AppKit reports its failures by
/// raising rather than returning.
unsafe extern "C-unwind" fn hook_flush_buffer(this: *mut AnyObject, cmd: Sel) {
  let _inflight = Inflight::enter();
  CURRENT.with(|c| c.set(this));
  let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
    let _ = objc2::exception::catch(AssertUnwindSafe(|| frame(std::ptr::null_mut(), 0)));
  }));
  CURRENT.with(|c| c.set(std::ptr::null_mut()));
  // Forward the call the target actually made, hook or no hook.
  if let Some(original) = original(this) {
    // SAFETY: `original` is the previous `Imp` for `flushBuffer`, which has the
    // `FlushFn` shape by construction.
    unsafe { std::mem::transmute::<Imp, FlushFn>(original)(this, cmd) };
  }
}

/// The implementation `flushBuffer` resolved to before the swizzle.
///
/// The receiver is usually an instance of the patched class, but a subclass
/// that does not override `flushBuffer` still lands here, so the lookup walks
/// the class chain the way the runtime did.
fn original(receiver: *mut AnyObject) -> Option<Imp> {
  // SAFETY: `receiver` is a live object the runtime just messaged.
  let class = unsafe { ffi::object_getClass(receiver) };
  if class.is_null() {
    return None;
  }
  let class = unsafe { &*class };
  let patches = PATCHES.lock().unwrap_or_else(|e| e.into_inner());
  let mut cursor = Some(class);
  while let Some(current) = cursor {
    if let Some(patch) = patches.iter().find(|p| std::ptr::eq(p.class, current)) {
      return Some(patch.original);
    }
    cursor = current.superclass();
  }
  None
}
