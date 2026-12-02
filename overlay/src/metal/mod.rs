//! The Metal render backend.
//!
//! Unlike every other backend in this crate, nothing outside this image can
//! install this hook.  The GL, Vulkan and D3D paths all intercept a call site
//! the target's own loader filled in -- a GOT slot, an IAT slot, a COM vtable
//! entry -- and the injector reaches every one of those before the target draws
//! a frame.  Metal has no such handle: a target presents by sending
//! `-[MTLCommandBuffer presentDrawable:]` to a class that lives in the shared
//! cache, and the only place to stand is in that method's implementation.
//!
//! So this module swizzles.  It walks every class the runtime knows, keeps the
//! ones that conform to `MTLCommandBuffer`, and replaces the present selectors'
//! implementations *only* on the class that directly implements them.  A
//! subclass that merely inherits the method is left alone: patching it would
//! install a redundant copy in a class we have no reason to touch, and the
//! lookup below finds the base class's patch through the chain anyway.
//!
//! # Drawing into someone else's command buffer
//!
//! `presentDrawable:` is called *for* a drawable that has already been filled:
//! the target has finished encoding its frame and is handing the buffer to the
//! GPU.  Drawing on top means opening one more render pass on that same command
//! buffer and closing it before the original implementation runs.  Metal
//! executes encoders in creation order, so that ordering is what puts the
//! overlay above the target's frame rather than under it.
//!
//! It also decides the load action.  The drawable's texture already holds the
//! target's frame, so the pass uses [`MTLLoadAction::Load`]; `Clear` would erase
//! the very thing the overlay is meant to sit on.
//!
//! # The parts a compiler cannot check
//!
//! There is no macOS SDK and no Metal device on the machine this was written on,
//! so the module is type-checked for both Apple targets and nothing more.  The
//! mistakes that would survive that -- a mismatched `IMP` signature, an encoder
//! opened and never closed, a scissor rectangle wider than the attachment, an
//! `IMP` that forwards to the wrong original -- are what the comments and the
//! guards below are for, since a test cannot be.

#![allow(unsafe_op_in_unsafe_fn)] // FFI-heavy backend; every call is already inside an `unsafe fn`.

mod render;

use std::panic::AssertUnwindSafe;
use std::sync::atomic::Ordering;
use std::sync::Mutex;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, AnyProtocol, Imp, ProtocolObject, Sel};
use objc2::{ffi, msg_send, sel};
use objc2_app_kit::NSEvent;
use objc2_app_kit::NSView;
use objc2_metal::*;
use objc2_quartz_core::CALayer;
use objc2_quartz_core::CAMetalDrawable;

use objc2_quartz_core::CAMetalLayer;
use render::Renderer;

/// The one texture this backend registers.
///
/// ImGui's atlas is the only thing the overlay samples, so the whole UI shares
/// one `TextureId` and it only has to be stable, not meaningful.
pub(crate) const FONT_TEXTURE_ID: imgui::TextureId = imgui::TextureId::new(1);

// `MTLCreateSystemDefaultDevice` is the one symbol this backend needs that is
// not reachable by sending a message: it is a C function in `Metal.framework`
// that happens to sit behind a `CoreGraphics` link, and `objc2-metal` does not
// add that link for the caller.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// A method this backend replaced, and what to call instead.
#[derive(Clone, Copy)]
struct Patch {
  /// The class whose own implementation was replaced.
  class: &'static AnyClass,
  /// The message that lands in the hook.
  selector: Sel,
  /// The implementation that was there before.
  original: Imp,
}

/// Every method replaced so far, guarded by this lock.
///
/// A `Vec` rather than a map keyed by anything cleverer because it holds at most
/// a handful of entries and the lookup walks the class chain, which needs the
/// receiver's class rather than its identity.
static PATCHES: Mutex<Vec<Patch>> = Mutex::new(Vec::new());

/// Mark the overlay as able to draw, installing the present hook.
///
/// The one backend whose redirect is not the injector's to make -- see the
/// module docs for why -- and the only one that can fail for a reason the
/// injector could not have predicted.  A `false` here is not fatal: the host
/// reports the overlay as unavailable rather than leaving a target that renders
/// nothing.
pub(crate) fn install() -> bool {
  match probe() {
    Ok(patched) => {
      crate::diag::note_hex("overlay/metal: command buffer methods replaced=", patched as u64);
      true
    }
    Err(reason) => {
      crate::diag::note("overlay/metal: ");
      crate::diag::note(reason);
      crate::diag::note("\n");
      false
    }
  }
}

/// Stop drawing and drop everything built against the target's device.
///
/// The swizzle is deliberately *not* undone.  Replacing an implementation is
/// atomic, but these hooks read [`PATCHES`] under a lock, and a thread already
/// inside one when the table is cleared would lose the call it is supposed to
/// forward -- and teardown runs on whatever thread the injector could hijack,
/// which is not necessarily the render thread.  Leaving the hook in place costs
/// one flag check per present, and that flag is exactly what makes the target
/// present as it did before the overlay arrived.
pub(crate) fn shutdown() {
  let mut guard = RENDER.lock().unwrap_or_else(|e| e.into_inner());
  if let Some(render) = guard.take() {
    drop(render);
  }
}

/// Check that this process can be hooked at all, and hook it.
fn probe() -> Result<usize, &'static str> {
  // The protocol is what the class walk keys on, so its absence means there is
  // no Metal in this process no matter what else resolves.
  if AnyProtocol::get(c"MTLCommandBuffer").is_none() {
    return Err("no MTLCommandBuffer protocol");
  }
  // The swizzle is what makes frames arrive at all, so it has to have hit
  // something.  A process whose command buffer classes are shaped differently
  // is one this backend cannot draw in, and pretending otherwise would leave
  // the host watching a frame counter that never moves.
  let patched = swizzle();
  if patched == 0 {
    return Err("no command buffer class implements presentDrawable:");
  }
  // Presenting needs no device of ours -- the target owns its own -- but the
  // shader library below has to be compiled against one, and a system with no
  // default device has no Metal to compile it with.
  if MTLCreateSystemDefaultDevice().is_none() {
    return Err("no Metal device");
  }
  Ok(patched)
}

/// The three ways a command buffer is handed a drawable.
///
/// The order is load-bearing: [`hook_for`] indexes into it.
fn present_selectors() -> [Sel; 3] {
  [sel!(presentDrawable:), sel!(presentDrawable:atTime:), sel!(presentAfterMinimumDuration:)]
}

/// The hook that matches a selector's index in [`present_selectors`].
fn hook_for(index: usize) -> Imp {
  unsafe {
    match index {
      0 => std::mem::transmute::<PresentFn, Imp>(hook_present),
      1 => std::mem::transmute::<PresentTimedFn, Imp>(hook_present_at_time),
      _ => std::mem::transmute::<PresentTimedFn, Imp>(hook_present_after_minimum_duration),
    }
  }
}

/// Replace the present implementations, once.
///
/// Returns how many methods were replaced; zero is the normal answer for a
/// target that presents some other way.  Idempotent, because a second call is
/// how a target that re-enters `install` after a partial failure would ask
/// again.
fn swizzle() -> usize {
  let mut patches = PATCHES.lock().unwrap_or_else(|e| e.into_inner());
  if !patches.is_empty() {
    return patches.len();
  }
  let Some(protocol) = AnyProtocol::get(c"MTLCommandBuffer") else {
    return 0;
  };
  let selectors = present_selectors();
  // Over a snapshot of every registered class rather than a name: Metal's
  // command buffer classes are private and the names are not a contract.  What
  // is a contract is the protocol they claim to conform to.
  for class in AnyClass::classes().iter().copied() {
    // SAFETY: both are live runtime objects; the call only reads conformance.
    if !unsafe { ffi::class_conformsToProtocol(class, protocol) }.as_bool() {
      continue;
    }
    // The class and every ancestor, because conformance is inherited and the
    // method being replaced may be declared anywhere on the chain.
    let mut cursor = Some(class);
    while let Some(current) = cursor {
      for (index, selector) in selectors.iter().copied().enumerate() {
        let Some(method) = current.instance_method(selector) else { continue };
        // Only the class that implements the method itself.  A subclass that
        // merely inherits it would get a redundant second copy of the hook, and
        // [`original`] walks the chain to the real one regardless.
        let inherited = current.superclass().and_then(|sup| sup.instance_method(selector));
        if inherited.is_some_and(|inherited| std::ptr::eq(inherited, method)) {
          continue;
        }
        if patches.iter().any(|p| std::ptr::eq(p.class, current) && p.selector == selector) {
          continue;
        }
        // `set_implementation` hands back the old `IMP` atomically, so a present
        // arriving on another thread during the swap still chains correctly.
        // SAFETY: `method` is a method of a live class and the replacement is a
        // function of the matching `-presentDrawable:` family shape.
        let original = unsafe { method.set_implementation(hook_for(index)) };
        patches.push(Patch { class: current, selector, original });
      }
      cursor = current.superclass();
    }
  }
  patches.len()
}

/// The implementation a hook replaced, found from the class receiving the
/// message.
///
/// Usually the receiver is an instance of the class that was patched, but not
/// always: a target is free to subclass a Metal command buffer (some do, to add
/// debug labels), and then the message arrives with the receiver being the
/// subclass while the patch is recorded against the ancestor whose
/// implementation was replaced.  Walking up is how the runtime resolved the
/// method in the first place.
fn original(receiver: *mut AnyObject, selector: Sel) -> Option<Imp> {
  // SAFETY: `receiver` is a live object the runtime just messaged.
  let class = unsafe { ffi::object_getClass(receiver) };
  if class.is_null() {
    return None;
  }
  let class = unsafe { &*class };
  let patches = PATCHES.lock().unwrap_or_else(|e| e.into_inner());
  let mut cursor = Some(class);
  while let Some(current) = cursor {
    if let Some(patch) = patches.iter().find(|p| std::ptr::eq(p.class, current) && p.selector == selector) {
      return Some(patch.original);
    }
    cursor = current.superclass();
  }
  None
}

/// `presentDrawable:`.
type PresentFn = unsafe extern "C-unwind" fn(*mut AnyObject, Sel, *mut AnyObject);

/// `presentDrawable:atTime:` and `presentAfterMinimumDuration:`, which differ
/// only in what the second argument means.
type PresentTimedFn = unsafe extern "C-unwind" fn(*mut AnyObject, Sel, *mut AnyObject, f64);

unsafe extern "C-unwind" fn hook_present(this: *mut AnyObject, cmd: Sel, drawable: *mut AnyObject) {
  draw(this, drawable);
  if let Some(original) = original(this, cmd) {
    std::mem::transmute::<Imp, PresentFn>(original)(this, cmd, drawable);
  }
}

unsafe extern "C-unwind" fn hook_present_at_time(this: *mut AnyObject, cmd: Sel, drawable: *mut AnyObject, time: f64) {
  draw(this, drawable);
  if let Some(original) = original(this, cmd) {
    std::mem::transmute::<Imp, PresentTimedFn>(original)(this, cmd, drawable, time);
  }
}

unsafe extern "C-unwind" fn hook_present_after_minimum_duration(
  this: *mut AnyObject,
  cmd: Sel,
  drawable: *mut AnyObject,
  duration: f64,
) {
  draw(this, drawable);
  if let Some(original) = original(this, cmd) {
    std::mem::transmute::<Imp, PresentTimedFn>(original)(this, cmd, drawable, duration);
  }
}

/// Draw one frame, then return.
///
/// Wrapped twice on purpose.  [`std::panic::catch_unwind`] because a panic
/// unwinding out of an `extern "C-unwind"` hook into the target's frames is the
/// target's crash to have and not ours to author, and [`objc2::exception::catch`]
/// because Metal and AppKit report their own failures by raising, which would
/// otherwise propagate through a frame that has no handler for it.
///
/// The in-flight count is taken *outside* both, so a frame that panics or raises
/// still un-counts itself; the injector's teardown blocks on that count, and one
/// that leaks would hang a detach forever.
fn draw(command_buffer: *mut AnyObject, drawable: *mut AnyObject) {
  let _inflight = crate::Inflight::enter();
  let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
    let _ = objc2::exception::catch(AssertUnwindSafe(|| frame(command_buffer, drawable)));
  }));
}

/// Everything this frame needs from the drawable.
struct Surface {
  texture: Retained<ProtocolObject<dyn MTLTexture>>,
  device: Retained<ProtocolObject<dyn MTLDevice>>,
  /// The colour attachment's pixel format, which the pipeline has to match.
  format: MTLPixelFormat,
  /// The drawable's size in pixels.
  size: [u32; 2],
  /// Backing-store pixels per point, for ImGui's `framebuffer_scale`.
  scale: f32,
  /// The pointer, already in points relative to the drawable.
  pointer: Pointer,
}

/// Read a drawable's texture, device and geometry, or `None` if it has none.
///
/// `presentDrawable:` is typed `id<MTLDrawable>`, which is anything the target
/// wants presented -- a `CAMetalDrawable` is the only one that has a colour
/// texture to draw into.  The test is `respondsToSelector(texture)` rather than
/// a class comparison so a target's own wrapper is still accepted.
fn surface(drawable: *mut AnyObject) -> Option<Surface> {
  if drawable.is_null() {
    return None;
  }
  // SAFETY: `drawable` is checked non-null above and comes from the hook's
  // `presentDrawable:` argument.
  let class = unsafe { ffi::object_getClass(drawable) };
  if !unsafe { ffi::class_respondsToSelector(class, sel!(texture)) }.as_bool() {
    return None;
  }
  // SAFETY: the class responds to `texture`, which is the message a
  // `CAMetalDrawable` answers and nothing else in Metal does; the cast is the
  // same one `msg_send!` would make for the call below.
  let drawable = unsafe { &*(drawable as *const ProtocolObject<dyn CAMetalDrawable>) };

  // Read through `msg_send!` rather than the generated method so a nil is a
  // `None` instead of the binding's non-optional `Retained`: a drawable whose
  // texture never arrived is a `nil` return the headers do not describe.
  let texture: Option<Retained<ProtocolObject<dyn MTLTexture>>> = unsafe { msg_send![drawable, texture] };
  let texture = texture?;
  let size = [texture.width() as u32, texture.height() as u32];
  if size[0] == 0 || size[1] == 0 {
    return None;
  }

  // The layer is the target's, read for its scale and its coordinates.  It can
  // be absent (a drawable the target presents itself) and that is not an error.
  let layer: Option<Retained<CAMetalLayer>> = unsafe { msg_send![drawable, layer] };
  // A layer whose scale is not set yet reads as zero; one is the right answer
  // for a target that never called `setContentsScale`.
  let scale = match layer.as_deref() {
    Some(layer) if layer.contentsScale().is_finite() && layer.contentsScale() > 0.0 => layer.contentsScale() as f32,
    _ => 1.0,
  };

  Some(Surface {
    device: texture.device(),
    format: texture.pixelFormat(),
    size,
    scale,
    pointer: layer.as_deref().map(pointer).unwrap_or_else(Pointer::unknown),
    texture,
  })
}

/// One frame on the target's present path.
fn frame(command_buffer: *mut AnyObject, drawable: *mut AnyObject) {
  if !crate::ENABLED.load(Ordering::Acquire) {
    return;
  }
  // The target called the hooked present.  `frames` is bumped only once a draw
  // completed, so this is the field that tells a host the redirect is live when
  // the draw has not been reached yet.
  if let Some(state) = crate::model::region() {
    state.entered.fetch_add(1, Ordering::Release);
  }
  crate::model::refresh();

  let Some(surface) = surface(drawable) else {
    crate::diag::once("overlay/metal: present without a drawable texture");
    return;
  };
  // The pipeline the renderer builds has no sample count, and the render pass
  // has no resolve target, so a multisampled drawable is one this backend
  // cannot encode into.  Targets resolve before they present, so this is a shape
  // no real target has.
  if surface.texture.sampleCount() != 1 {
    crate::diag::once("overlay/metal: multisampled drawable");
    return;
  }

  // Encoding into a command buffer that has already gone to the GPU is a
  // validation failure, and the target is about to present this one.  The two
  // open states are the target that presents a freshly-encoded buffer and the
  // target that enqueued it first.
  let buffer = unsafe { &*(command_buffer as *const ProtocolObject<dyn MTLCommandBuffer>) };
  let status = buffer.status();
  if status != MTLCommandBufferStatus::NotEnqueued && status != MTLCommandBufferStatus::Enqueued {
    crate::diag::once("overlay/metal: present on an already-committed buffer");
    return;
  }

  with_render(|r| {
    // Split borrow rather than method calls: the context and the Metal objects
    // have to be live at the same time, and they are two fields of one record.
    let Render { context, last_frame, renderer } = r;
    let Some(renderer) = Renderer::for_device(renderer, &surface.device) else {
      crate::diag::once("overlay/metal: the shader library would not build");
      return;
    };

    if context.is_none() {
      let mut ctx = imgui::Context::create();
      // This is someone else's process: ImGui's ini and log files would land in
      // whatever its working directory happens to be.
      ctx.set_ini_filename(None);
      ctx.set_log_filename(None);
      *context = Some(ctx);
    }
    let Some(ctx) = context.as_mut() else { return };

    let point_size = [surface.size[0] as f32 / surface.scale, surface.size[1] as f32 / surface.scale];
    let dt = delta_time(last_frame);
    {
      let io = ctx.io_mut();
      // Points, not pixels: the pointer is read in the layer's coordinate space
      // and the transform to clip space is scale-free, so only the scissor
      // rectangles need `framebuffer_scale` at all.
      io.display_size = point_size;
      io.display_framebuffer_scale = [surface.scale, surface.scale];
      io.delta_time = dt;
      io.mouse_pos = surface.pointer.pos;
      io.mouse_down = surface.pointer.down;
      // Metal has no queued wheel delta to read: the target owns the event
      // stream and the overlay never sees it.  Heroic alternatives (a second
      // event tap) would put this image in the target's event path, which is
      // not a trade the overlay gets to make on its own.
      io.mouse_wheel = 0.0;
    }

    if !crate::model::shown() {
      // Hidden: the target's image is left exactly as its own present left it.
      // No ImGui frame is built, so nothing is laid out and nothing is drawn.
      return;
    }

    let ui = ctx.new_frame();
    crate::model::build(ui);
    if !renderer.ensure_font(&surface.device, ctx) {
      crate::diag::once("overlay/metal: the font atlas would not upload");
      return;
    }

    // The encoder is opened last and closed unconditionally.  A pass left open
    // on the target's command buffer makes the target's own present fail, so
    // there is deliberately no early return between here and `endEncoding`.
    let pass = render_pass(&surface.texture);
    let Some(encoder) = buffer.renderCommandEncoderWithDescriptor(&pass) else {
      crate::diag::once("overlay/metal: no render encoder");
      return;
    };
    let drawn = renderer.encode(&surface.device, &encoder, surface.size, surface.format, ctx.render());
    encoder.endEncoding();

    // The heartbeat the host reads.  Bumped only on a frame that reached the
    // GPU, so a host watching it stay at zero learns that the hook is not
    // firing rather than that the overlay is quiet.
    if drawn {
      if let Some(state) = crate::model::region() {
        state.frames.fetch_add(1, Ordering::Release);
      }
    }
  });
}

/// A pass that draws into `texture` without disturbing what is already there.
fn render_pass(texture: &ProtocolObject<dyn MTLTexture>) -> Retained<MTLRenderPassDescriptor> {
  let pass = MTLRenderPassDescriptor::renderPassDescriptor();
  // SAFETY: index 0 of a render pass's colour attachments always exists; the
  // array is a fixed set of slots, not a growable one, so it cannot be short.
  let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
  attachment.setTexture(Some(texture));
  // `Load`, not `Clear`: the drawable already holds the target's frame, and the
  // whole point is to draw on top of it.  `Store`, because the target's present
  // is what reads it back.
  attachment.setLoadAction(MTLLoadAction::Load);
  attachment.setStoreAction(MTLStoreAction::Store);
  pass
}

/// Everything the present path needs, created on the first frame that needs it.
///
/// Plain statics under one lock, matching the other backends: the state is
/// single-device by construction, and the lock is what makes the `Send` claim
/// below true rather than aspirational.
#[derive(Default)]
struct Render {
  /// ImGui's state, created on the first present thread.
  context: Option<imgui::Context>,
  /// When the last frame was drawn, for ImGui's `delta_time`.
  last_frame: Option<Instant>,
  /// The Metal objects, rebuilt whenever the target's device changes.
  renderer: Option<Renderer>,
}

// SAFETY: `imgui::Context` is not `Send` -- it holds `Rc`s and `UnsafeCell`s
// because ImGui assumes single-threaded access, and the Metal objects are only
// valid against one device.  The value lives behind a `Mutex` that is only ever
// taken from inside the present hook, so the single-thread assumption ImGui
// makes is the one that actually holds.  The claim here is narrower than
// "`Render` may be moved between threads at will": it is that two threads cannot
// be inside it at once, which the `Mutex` already guarantees.
unsafe impl Send for Render {}

/// The render state, uninitialised until the first present.
static RENDER: Mutex<Option<Render>> = Mutex::new(None);

/// Run `f` against the render state, creating it if this is the first frame.
fn with_render<T>(f: impl FnOnce(&mut Render) -> T) -> T {
  let mut guard = RENDER.lock().unwrap_or_else(|e| e.into_inner());
  f(guard.get_or_insert_with(Render::default))
}

/// Time since the previous frame, clamped.
///
/// ImGui misbehaves with a zero or absurd delta -- animations divide by it --
/// and the first frame has no previous frame to measure against.
fn delta_time(last_frame: &mut Option<Instant>) -> f32 {
  let now = Instant::now();
  let dt = match last_frame.replace(now) {
    Some(prev) => (now - prev).as_secs_f32(),
    None => 1.0 / 60.0,
  };
  if dt.is_finite() && dt > 0.0 { dt.min(0.1) } else { 1.0 / 60.0 }
}

/// The pointer state ImGui consumes, in the drawable's coordinate space.
struct Pointer {
  /// Position in points, y growing downwards from the drawable's top-left.
  pos: [f32; 2],
  /// Left, right, middle, extra 1, extra 2 -- ImGui's order.
  down: [bool; 5],
}

impl Pointer {
  /// "No idea where the pointer is", which ImGui reads as "stop acting on the
  /// last click".  The right answer whenever the query cannot be trusted.
  fn unknown() -> Self {
    Self { pos: [f32::NAN, f32::NAN], down: [false; 5] }
  }
}

/// Where the pointer is, in the drawable's coordinate space.
///
/// The chain is: the layer's delegate is the view that owns it (AppKit sets it;
/// a layer built by hand has none, which is the first `None` below), the view
/// knows its window, and the window is the only thing that can say where the
/// mouse is relative to itself.
///
/// Every step is an `Option` and every failure reads as "no pointer" rather than
/// as a guess.  That is not defensiveness for its own sake: this runs on the
/// target's render thread, which is often not the main thread, and returning a
/// wrong coordinate would have ImGui act on a click that never happened, while
/// returning none only costs the user a cursor.
fn pointer(layer: &CAMetalLayer) -> Pointer {
  let Some(view) = layer.delegate().and_then(|delegate| Retained::downcast::<NSView>(delegate).ok()) else {
    return Pointer::unknown();
  };
  let Some(window) = view.window() else { return Pointer::unknown() };

  // Window coordinates, then the view's, then the layer's: each conversion is
  // the coordinate system the next one starts from, and the layer is not
  // necessarily the view's own backing layer.
  let in_window = window.mouseLocationOutsideOfEventStream();
  let in_view = view.convertPoint_fromView(in_window, None);
  let local = match view.layer() {
    Some(root) => CALayer::convertPoint_fromLayer(&*layer, in_view, Some(&root)),
    None => in_view,
  };
  let bounds = CALayer::bounds(&*layer);
  let buttons = NSEvent::pressedMouseButtons();
  Pointer {
    pos: [local.x as f32, (bounds.origin.y + bounds.size.height - local.y) as f32],
    down: [buttons & 1 != 0, buttons & 2 != 0, buttons & 4 != 0, false, false],
  }
}
