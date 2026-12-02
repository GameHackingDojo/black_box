//! Pointer and keyboard input for a Wine/Proton target on X11.
//!
//! The GLX backend has this handed to it: it is told the target's `Display` and
//! drawable on every present, so it can ask about the window and the pointer
//! directly.  The Vulkan/Wine path has neither.  The overlay is called from a
//! present thunk that carries a swapchain and nothing else, so this module is
//! what gives the mini-GUI a mouse.
//!
//! # What it talks to, and why
//!
//! * The overlay has no window of its own, so input has to come from the target's.
//!   That window is *found*, not given, and the search is the fragile part.  It
//!   is matched on `_NET_WM_PID` and on the swapchain's own extent -- the
//!   swapchain is sized to the client area, so the window that matches it is the
//!   one ImGui's coordinates belong to.  Both signals are used because either can
//!   be absent (a Wine that does not set `_NET_WM_PID`, a window manager that
//!   decorates a toplevel Wine treats as its client area), and accepting either
//!   keeps the other as the tie-break.
//!
//! * The connection is the overlay's own.  The target's is not reachable by name,
//!   but XIDs are server-wide, so a window id learned on one connection is valid
//!   on another.
//!
//! * The overlay's on-screen state *is* its claim on input: shown, it holds the
//!   pointer and keyboard; hidden, it gives them back.  Without a grab the target
//!   receives every click as well, so a button that reacted to one would also act
//!   on the target underneath it -- which is why "cannot see it" and "cannot touch
//!   it" are the same thing here.  The assigned dismiss key (the host's hotkey,
//!   `XK_HOME` by default) puts the overlay away and says so on the command
//!   ring, so the host clears `shown` without either side guessing at the other.
//!   No other key toggles it.
//!
//! * That claim is on the keyboard, not on the keys on it.  The overlay withholds
//!   exactly the keys it is bound to -- its dismiss key and its cursor key, each
//!   with the modifier mask it was bound with -- and passes every other press and
//!   release to the target's window.  Matching on the keysym alone would let a
//!   `Control+Home` binding take plain `Home` away from the target, and consuming
//!   anything beyond the bindings would make the overlay something the user has to
//!   fight: it sits over someone else's application, so its resting state has to
//!   be transparent.  While the overlay is hidden there is nothing to pass on, as
//!   the target already has the keyboard.
//!
//! * The one thing that does reclaim the keyboard is the overlay's own UI.  ImGui
//!   reports through `want_capture_keyboard` when one of its widgets owns the
//!   keyboard -- a text box being typed into, an open popup, a control being held
//!   -- and while that is set the frame belongs to the overlay: the value editor
//!   needs its characters, and `Home`/`End` move the caret there rather than
//!   toggling anything.  It is the library's own "do not dispatch this to the
//!   application" flag, so the overlay consumes exactly as much as its UI does.
//!
//! Everything here is resolved through `dlsym(RTLD_DEFAULT)` rather than linked,
//! for the same reason as the rest of the image: it has no entry in the loader's
//! search order, and `winex11.drv` is what has libX11 loaded in this process.

use std::ffi::c_void;
use std::sync::Mutex;

use crate::diag::{note, note_hex, once};

// ── Xlib's types ──────────────────────────────────────────────────────────
//
// Spelled with `libc`'s C types rather than with fixed-size integers, because
// this module is built for the *target's* architecture and the target is i686:
// `Window`, `unsigned long` and pointers are four bytes there and eight on the
// x86_64 host, and a signature that picked one width would be wrong on the
// other.  That is also why `WindowAttributes` below is transcribed field by
// field instead of poked at by byte offset the way the GLX backend does it:
// every offset after the first pointer differs between the two architectures.

type Display = c_void;
type Window = libc::c_ulong;
type Atom = libc::c_ulong;
type Time = libc::c_ulong;
type Bool = libc::c_int;
type KeySym = libc::c_ulong;
type XErrorHandler = unsafe extern "C" fn(*mut Display, *mut c_void) -> libc::c_int;

// Protocol constants, each named for the header it comes from.
const IS_VIEWABLE: libc::c_int = 2;
const INPUT_OUTPUT: libc::c_int = 1;
const KEY_PRESS: libc::c_int = 2;
const KEY_RELEASE: libc::c_int = 3;
const BUTTON_PRESS: libc::c_int = 4;
const XA_CARDINAL: Atom = 6;
const GRAB_MODE_ASYNC: libc::c_int = 1;
const GRAB_SUCCESS: libc::c_int = 0;
const BUTTON_PRESS_MASK: libc::c_uint = 1 << 2;
const BUTTON_RELEASE_MASK: libc::c_uint = 1 << 3;
const KEY_PRESS_MASK: libc::c_uint = 1 << 0;
const KEY_RELEASE_MASK: libc::c_uint = 1 << 1;
/// Button *state* bits, as `XQueryPointer` reports them.
///
/// Written out rather than derived from the masks above: one set is "which events
/// do I want" and the other is "which buttons are down", and the fact that both
/// reach bit 8 for the first button is a coincidence of the protocol rather than
/// a relationship worth encoding.
const BUTTON_STATE: [libc::c_uint; 5] = [1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12];
/// `XK_Escape`, the key the target's own menus are closed with.
///
/// Nothing special happens to it here any more: it is not one of the overlay's
/// bindings, so it takes the same route as every other key -- passed on to the
/// target.  The constant survives because [`key_from_keysym`] names it.
const XK_ESCAPE: KeySym = 0xff1b;
/// `XK_Home`, the overlay's own default dismiss key.
///
/// Used only when the host has published no key (the `dismiss_keysym` region
/// field is 0).  The overlay honours the host's configured hotkey directly,
/// because it cannot rely on the host seeing it: a passive grab (which is how the
/// host listens for its hotkeys) never activates while another client holds the
/// keyboard actively, and the overlay is that client for as long as it is up.  So
/// the one key toggles the overlay from the host while it is hidden and from the
/// overlay itself while it is shown, and a rebind reaches the overlay through
/// that region field.  It is the *only* key that toggles: `Escape` shows nothing
/// and hides nothing, because a toggle bound to a second key is a second way to
/// end up in a state the user did not ask for.
const XK_HOME: KeySym = 0xff50;
/// `XC_left_ptr`, the standard arrow, from `X11/cursorfont.h`.
const XC_LEFT_PTR: libc::c_uint = 68;

// ── Xlib's structures ─────────────────────────────────────────────────────

/// Xlib's `XWindowAttributes`.
///
/// Only a few fields are read, but all of them are declared: transcribing the
/// subset that matters and then sizing the struct by hand would put
/// `XGetWindowAttributes` in a position to write past the end of the buffer.
///
/// Shared with [`crate::backend::x11`], whose earlier byte-offset copy of the
/// layout was right only on x86_64 (`class` at 40 and `map_state` at 92 there,
/// but 32 and 68 on i386).  So this is the one owner of the struct: everything
/// that needs a field reads it out of here rather than guessing an offset.
#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(crate) struct WindowAttributes {
  x: libc::c_int,
  y: libc::c_int,
  width: libc::c_int,
  height: libc::c_int,
  border_width: libc::c_int,
  depth: libc::c_int,
  visual: *mut c_void,
  root: Window,
  class_: libc::c_int,
  bit_gravity: libc::c_int,
  win_gravity: libc::c_int,
  backing_store: libc::c_int,
  backing_planes: libc::c_ulong,
  backing_pixel: libc::c_ulong,
  save_under: Bool,
  colormap: libc::c_ulong,
  map_installed: Bool,
  map_state: libc::c_int,
  all_event_masks: libc::c_long,
  your_event_mask: libc::c_long,
  do_not_propagate_mask: libc::c_long,
  override_redirect: Bool,
  screen: *mut c_void,
}

/// The few `XWindowAttributes` fields the overlay reads, taken from the
/// transcribed struct so the offsets are the compiler's and not a guess.
impl WindowAttributes {
  /// `IsViewable`, the only `map_state` that means "on screen and reachable".
  pub(crate) const IS_VIEWABLE: i32 = 2;
  /// `InputOutput`, the only `class` a drawable's window can be.
  pub(crate) const INPUT_OUTPUT: i32 = 1;

  pub(crate) fn size(&self) -> [f32; 2] {
    [self.width as f32, self.height as f32]
  }

  pub(crate) fn depth(&self) -> i32 {
    self.depth
  }

  pub(crate) fn map_state(&self) -> i32 {
    self.map_state
  }

  /// A real window with a visual, rather than an input-only window or a
  /// window with no visual at all.
  pub(crate) fn is_window(&self) -> bool {
    !self.visual.is_null() && self.class_ == Self::INPUT_OUTPUT
  }
}

/// The common prefix of `XKeyEvent` and `XButtonEvent`.
///
/// They differ only in the name of the one `unsigned int` near the end
/// (`keycode` against `button`), so a single struct with a neutral name covers
/// both without changing the layout.
#[repr(C)]
#[derive(Clone, Copy)]
struct XInputEvent {
  type_: libc::c_int,
  serial: libc::c_ulong,
  send_event: Bool,
  display: *mut Display,
  window: Window,
  root: Window,
  subwindow: Window,
  time: Time,
  x: libc::c_int,
  y: libc::c_int,
  x_root: libc::c_int,
  y_root: libc::c_int,
  state: libc::c_uint,
  detail: libc::c_uint,
  same_screen: Bool,
}

/// Xlib's `XEvent`: a union of every event struct, sized by `long pad[24]`.
///
/// The `pad` arm is what makes this exactly as large as the C union -- 192 bytes
/// on x86_64, 96 on i686 -- so `XNextEvent` writing through a pointer to it
/// cannot run off the end.
#[repr(C)]
#[derive(Clone, Copy)]
union XEvent {
  type_: libc::c_int,
  input: XInputEvent,
  pad: [libc::c_long; 24],
}

// The layout claims above, against `offsetof`/`sizeof` on the system headers.
// A transcription slip turns any of them into a compile error rather than a read
// of the wrong field at run time.
const _: () = assert!(core::mem::offset_of!(XInputEvent, display) == if cfg!(target_pointer_width = "64") { 24 } else { 12 });
const _: () = assert!(core::mem::offset_of!(XInputEvent, detail) == if cfg!(target_pointer_width = "64") { 84 } else { 52 });
const _: () = assert!(core::mem::size_of::<XInputEvent>() == if cfg!(target_pointer_width = "64") { 96 } else { 60 });
const _: () = assert!(core::mem::size_of::<XEvent>() == if cfg!(target_pointer_width = "64") { 192 } else { 96 });
const _: () = assert!(core::mem::offset_of!(WindowAttributes, width) == 8);
const _: () = assert!(core::mem::offset_of!(WindowAttributes, height) == 12);
const _: () = assert!(core::mem::offset_of!(WindowAttributes, visual) == 24);
const _: () = assert!(core::mem::offset_of!(WindowAttributes, class_) == if cfg!(target_pointer_width = "64") { 40 } else { 32 });
const _: () = assert!(core::mem::offset_of!(WindowAttributes, map_state) == if cfg!(target_pointer_width = "64") { 92 } else { 68 });
const _: () = assert!(core::mem::size_of::<WindowAttributes>() == if cfg!(target_pointer_width = "64") { 136 } else { 92 });

// ── The resolved call table ───────────────────────────────────────────────

/// The Xlib calls the overlay needs, resolved by name once per process.
#[derive(Clone, Copy)]
struct Xlib {
  open_display: unsafe extern "C" fn(*const libc::c_char) -> *mut Display,
  close_display: unsafe extern "C" fn(*mut Display) -> libc::c_int,
  default_root_window: unsafe extern "C" fn(*mut Display) -> Window,
  query_tree: unsafe extern "C" fn(*mut Display, Window, *mut Window, *mut Window, *mut *mut Window, *mut libc::c_uint) -> Bool,
  get_window_attributes: unsafe extern "C" fn(*mut Display, Window, *mut WindowAttributes) -> Bool,
  query_pointer: unsafe extern "C" fn(*mut Display, Window, *mut Window, *mut Window, *mut libc::c_int, *mut libc::c_int, *mut libc::c_int, *mut libc::c_int, *mut libc::c_uint) -> Bool,
  intern_atom: unsafe extern "C" fn(*mut Display, *const libc::c_char, Bool) -> Atom,
  get_window_property: unsafe extern "C" fn(*mut Display, Window, Atom, libc::c_long, libc::c_long, Bool, Atom, *mut Atom, *mut libc::c_int, *mut libc::c_ulong, *mut libc::c_ulong, *mut *mut u8) -> libc::c_int,
  free: unsafe extern "C" fn(*mut c_void) -> libc::c_int,
  set_error_handler: unsafe extern "C" fn(XErrorHandler) -> XErrorHandler,
  pending: unsafe extern "C" fn(*mut Display) -> libc::c_int,
  next_event: unsafe extern "C" fn(*mut Display, *mut XEvent) -> libc::c_int,
  lookup_string: unsafe extern "C" fn(*mut XInputEvent, *mut libc::c_char, libc::c_int, *mut KeySym, *mut c_void) -> libc::c_int,
  grab_pointer: unsafe extern "C" fn(*mut Display, Window, Bool, libc::c_uint, libc::c_int, libc::c_int, Window, libc::c_ulong, Time) -> libc::c_int,
  ungrab_pointer: unsafe extern "C" fn(*mut Display, Time) -> libc::c_int,
  grab_keyboard: unsafe extern "C" fn(*mut Display, Window, Bool, libc::c_int, libc::c_int, Time) -> libc::c_int,
  ungrab_keyboard: unsafe extern "C" fn(*mut Display, Time) -> libc::c_int,
  send_event: unsafe extern "C" fn(*mut Display, Window, Bool, libc::c_long, *mut XEvent) -> libc::c_int,
  create_font_cursor: unsafe extern "C" fn(*mut Display, libc::c_uint) -> libc::c_ulong,
  free_cursor: unsafe extern "C" fn(*mut Display, libc::c_ulong) -> libc::c_int,
  keysym_to_keycode: unsafe extern "C" fn(*mut Display, KeySym) -> libc::c_uint,
  grab_key: unsafe extern "C" fn(*mut Display, libc::c_int, libc::c_uint, Window, Bool, libc::c_int, libc::c_int) -> libc::c_int,
  ungrab_key: unsafe extern "C" fn(*mut Display, libc::c_int, libc::c_uint, Window, Time) -> libc::c_int,
}

/// Look one Xlib symbol up in the global scope.
fn resolve(name: &str) -> Option<*const c_void> {
  let c = std::ffi::CString::new(name).ok()?;
  // RTLD_DEFAULT, not RTLD_NEXT: with no link-map entry for this image, "the
  // next one after us" has no meaning.  The global scope is what holds the
  // target's real libX11, pulled in by `winex11.drv`.
  let p = unsafe { libc::dlsym(libc::RTLD_DEFAULT, c.as_ptr()) };
  (!p.is_null()).then_some(p)
}

/// Load every call in [`Xlib`], or report the first one that is missing.
///
/// All-or-nothing on purpose.  A half-filled table would fail at the first call
/// site with a jump through null; refusing the whole table fails at the one place
/// that can describe it, and "this target has no libX11 in scope" is one fact
/// about the process rather than a per-call one.
fn load() -> Option<Xlib> {
  macro_rules! resolved {
    ($name:literal, $ty:ty) => {
      match resolve($name) {
        // SAFETY: looked up by the exact name Xlib exports, in a process that
        // has already resolved and called libX11 -- the target's own event loop
        // is what put us on this thread.  The signature is the one
        // `X11/Xlib.h` declares.
        Some(p) => unsafe { std::mem::transmute::<*const c_void, $ty>(p) },
        None => {
          once(concat!("overlay: no libX11 symbol ", $name));
          return None;
        }
      }
    };
  }
  Some(Xlib {
    open_display: resolved!("XOpenDisplay", unsafe extern "C" fn(*const libc::c_char) -> *mut Display),
    close_display: resolved!("XCloseDisplay", unsafe extern "C" fn(*mut Display) -> libc::c_int),
    default_root_window: resolved!("XDefaultRootWindow", unsafe extern "C" fn(*mut Display) -> Window),
    query_tree: resolved!("XQueryTree", unsafe extern "C" fn(*mut Display, Window, *mut Window, *mut Window, *mut *mut Window, *mut libc::c_uint) -> Bool),
    get_window_attributes: resolved!("XGetWindowAttributes", unsafe extern "C" fn(*mut Display, Window, *mut WindowAttributes) -> Bool),
    query_pointer: resolved!("XQueryPointer", unsafe extern "C" fn(*mut Display, Window, *mut Window, *mut Window, *mut libc::c_int, *mut libc::c_int, *mut libc::c_int, *mut libc::c_int, *mut libc::c_uint) -> Bool),
    intern_atom: resolved!("XInternAtom", unsafe extern "C" fn(*mut Display, *const libc::c_char, Bool) -> Atom),
    get_window_property: resolved!("XGetWindowProperty", unsafe extern "C" fn(*mut Display, Window, Atom, libc::c_long, libc::c_long, Bool, Atom, *mut Atom, *mut libc::c_int, *mut libc::c_ulong, *mut libc::c_ulong, *mut *mut u8) -> libc::c_int),
    free: resolved!("XFree", unsafe extern "C" fn(*mut c_void) -> libc::c_int),
    set_error_handler: resolved!("XSetErrorHandler", unsafe extern "C" fn(XErrorHandler) -> XErrorHandler),
    pending: resolved!("XPending", unsafe extern "C" fn(*mut Display) -> libc::c_int),
    next_event: resolved!("XNextEvent", unsafe extern "C" fn(*mut Display, *mut XEvent) -> libc::c_int),
    lookup_string: resolved!("XLookupString", unsafe extern "C" fn(*mut XInputEvent, *mut libc::c_char, libc::c_int, *mut KeySym, *mut c_void) -> libc::c_int),
    grab_pointer: resolved!("XGrabPointer", unsafe extern "C" fn(*mut Display, Window, Bool, libc::c_uint, libc::c_int, libc::c_int, Window, libc::c_ulong, Time) -> libc::c_int),
    ungrab_pointer: resolved!("XUngrabPointer", unsafe extern "C" fn(*mut Display, Time) -> libc::c_int),
    grab_keyboard: resolved!("XGrabKeyboard", unsafe extern "C" fn(*mut Display, Window, Bool, libc::c_int, libc::c_int, Time) -> libc::c_int),
    ungrab_keyboard: resolved!("XUngrabKeyboard", unsafe extern "C" fn(*mut Display, Time) -> libc::c_int),
    send_event: resolved!("XSendEvent", unsafe extern "C" fn(*mut Display, Window, Bool, libc::c_long, *mut XEvent) -> libc::c_int),
    create_font_cursor: resolved!("XCreateFontCursor", unsafe extern "C" fn(*mut Display, libc::c_uint) -> libc::c_ulong),
    free_cursor: resolved!("XFreeCursor", unsafe extern "C" fn(*mut Display, libc::c_ulong) -> libc::c_int),
    keysym_to_keycode: resolved!("XKeysymToKeycode", unsafe extern "C" fn(*mut Display, KeySym) -> libc::c_uint),
    grab_key: resolved!("XGrabKey", unsafe extern "C" fn(*mut Display, libc::c_int, libc::c_uint, Window, Bool, libc::c_int, libc::c_int) -> libc::c_int),
    ungrab_key: resolved!("XUngrabKey", unsafe extern "C" fn(*mut Display, libc::c_int, libc::c_uint, Window, Time) -> libc::c_int),
  })
}

/// A non-fatal Xlib error handler, installed for the overlay's lifetime.
///
/// Xlib's default handler calls `exit()` -- not `abort()`, not a `longjmp`: it
/// ends the *target*.  That is the right default for a program that trusts its
/// own requests and the wrong one for a program asking about windows it did not
/// create and cannot keep alive, which is what the search below does.  Returning
/// 0 is Xlib's "handled": the error is counted and dropped, and the call that
/// caused it returns whatever it returns for a failure.
///
/// Must not lock, allocate, or call back into Xlib: Xlib calls error handlers
/// with its own internal lock held.
unsafe extern "C" fn nonfatal_x_error(_display: *mut Display, _event: *mut c_void) -> libc::c_int {
  0
}

// ── The connection ────────────────────────────────────────────────────────

/// Everything cached against the overlay's X connection.
struct Conn {
  x: Xlib,
  display: *mut Display,
  /// Xlib's error handler as it was before the overlay replaced it, put back on
  /// shutdown.  `XSetErrorHandler` is process-global, not per-display, so
  /// leaving ours installed would change how the *target* reports protocol
  /// errors for the rest of its life.
  previous_handler: XErrorHandler,
  /// The window input is taken from, or 0 while none has been found.
  window: Window,
  /// The extent the cached window was matched against; a resize means the
  /// window it belongs to may have been replaced.
  extent: (u32, u32),
  /// Whether the overlay currently holds the pointer and keyboard.
  grabbed: bool,
  /// The arrow shown for the duration of the grab, created on first use.
  ///
  /// Owned by the connection and freed at [`shutdown`].  Stays zero when the
  /// server has no such cursor, in which case the grab keeps whatever cursor the
  /// target set -- which is what happened before this existed, and is no worse.
  cursor: libc::c_ulong,
  /// Frames left before a grab that failed is attempted again.
  retry: u32,
  /// Set when the overlay put itself away, so it does not re-grab on the frame
  /// before the host has cleared `shown`.
  released_by_overlay: bool,
  /// Whether we've installed passive key grabs for the toggle keys while hidden.
  passive_grabbed: bool,
  /// The keysyms the passive grabs currently cover, so a rebind can ungrab
  /// exactly what was taken rather than a fixed list.
  passive_keys: Vec<(KeySym, libc::c_uint)>,
  /// Set by a key event while hidden, so the switch from grabbed to passive is
  /// only credited to a key that is still down.  See [`Conn::drain`].
  ///
  /// Without it a hide key that is still held when the passive grab goes in is
  /// reported as a fresh press and shows the overlay straight back: X delivers
  /// the press to the client that grabs next as well, so the one physical key
  /// would both hide and show.
  passive_dismiss_armed: bool,
  /// The app-level hotkey table last copied from the host, as
  /// `(keysym, mods, row, consume)`.  Kept as the host publishes it, because
  /// that is also the form the passive grabs need.
  hotkeys: Vec<(KeySym, libc::c_uint, u32, bool)>,
  /// [`Conn::hotkeys`] resolved against this display's keymap, as
  /// `(keycode, mods, row, consume)`.
  ///
  /// A binding names a physical key, and the keysym an event carries is the one
  /// for the shift level that produced it -- `a` against `A`, `1` against `!`.
  /// Matching on the keycode is what makes `Control+A` fire whether or not Shift
  /// happens to be down as well (the mask is compared separately), and it is the
  /// same identity the passive grab below takes.
  hotkey_codes: Vec<(libc::c_uint, libc::c_uint, u32, bool)>,
  /// The dismiss and cursor bindings resolved to `(keycode, mods)`, or `None`
  /// while the host has left them unbound.
  dismiss_code: Option<(libc::c_uint, libc::c_uint)>,
  cursor_code: Option<(libc::c_uint, libc::c_uint)>,
  /// The `OverlayState::hotkey_seq` the table was copied at, so a frame that
  /// did not see a republish keeps the table it already has.
  hotkey_seq: u32,
  /// Keycodes currently down for a published hotkey.  The platform repeats a
  /// held key as another press, and a row must fire once per press.
  hotkey_held: std::collections::HashSet<libc::c_uint>,
}

// SAFETY: the connection is only ever touched from inside the target's present
// hook, which is one thread.  The `Mutex` around it is there so a second present
// thread cannot run two of these at once, not to allow parallel use.
unsafe impl Send for Conn {}

static CONN: Mutex<Option<Conn>> = Mutex::new(None);

/// Feed one frame's worth of input into ImGui, and answer the drawable's size.
///
/// Called from inside the target's present, so it must not block on anything the
/// target's frame cannot afford: every call here is a request the server has
/// already answered or a queue that is only ever read.
///
/// `window` is the target's X window when the platform hook could resolve it
/// exactly, and `0` when it could not.  It costs no round trip to have: the GLX
/// path gets it from `glXQueryDrawable`, which the driver answers from state it
/// already holds.  Everything that does need the server -- the size and the
/// pointer -- is asked here, on the overlay's own connection, never on the
/// target's.  The target's connection is read by `winex11`'s driver thread
/// alone, and a reply the present thread waits for is queued behind work that
/// thread will not do until this present returns: a cycle that parks the frame,
/// and on Wine a fault rather than merely a stall.
///
/// `extent` is what the caller already knows the drawable to be, for the path
/// that has it: the Vulkan backend presents an extent its own swapchain reports,
/// and passing it lets the window be found by size when the id is not known.
/// The GLX backend has no such extent, only a window id, and passes `None`.
///
/// The returned size is the drawable's, in the coordinate space the pointer is
/// also reported in, so the caller has one source for both.  `None` means the
/// overlay cannot be laid out this frame and the caller must draw nothing.
///
/// `active` is the overlay being on screen: showing it is what takes the pointer
/// and keyboard, and hiding it is what gives them back.  There is no second gate
/// -- an overlay the user can see but not touch would be the same as one that is
/// not there.
pub fn frame(io: &mut imgui::Io, window: usize, extent: Option<[f32; 2]>, active: bool) -> Option<[f32; 2]> {
  let mut guard = CONN.lock().unwrap_or_else(|e| e.into_inner());
  if guard.is_none() {
    *guard = connect();
  }
  let conn = guard.as_mut()?;
  conn.run(io, window, extent, active)
}

/// Close the overlay's connection and put the target's error handler back.
pub fn shutdown() {
  let mut guard = CONN.lock().unwrap_or_else(|e| e.into_inner());
  if let Some(mut conn) = guard.take() {
    conn.release();
    // SAFETY: both were resolved at `connect`, and the handler is the one Xlib
    // returned to us for this same process.  The cursor is the one `grab`
    // created on this connection, or zero if it never did.
    unsafe {
      if conn.cursor != 0 {
        (conn.x.free_cursor)(conn.display, conn.cursor);
      }
      (conn.x.set_error_handler)(conn.previous_handler);
      (conn.x.close_display)(conn.display);
    }
    note("overlay: x11 input disconnected\n");
  }
}

/// Open the overlay's own connection to the display.
///
/// Returns `None` when the target has no libX11 in scope or the server cannot be
/// reached, which is the whole of the failure reporting: the caller has nothing
/// better to do than try again on the next frame.
fn connect() -> Option<Conn> {
  let x = load()?;
  // SAFETY: `XOpenDisplay` is resolved from the target's own libX11, and a null
  // `display_name` means "the one `DISPLAY` names", which is the connection the
  // target itself is using.
  let display = unsafe { (x.open_display)(std::ptr::null()) };
  if display.is_null() {
    once("overlay: XOpenDisplay failed");
    return None;
  }
  // Installed before the first window query, not after: the search below can
  // provoke `BadWindow` on its very first call.
  // SAFETY: Xlib's handler slot is process-global and this is the only writer.
  let previous_handler = unsafe { (x.set_error_handler)(nonfatal_x_error) };
  // Ask for detectable auto-repeat.  Without it the server reports a held key
  // as a release/press pair, and the held set in [`Conn::handle_hotkey`] cannot
  // tell a repeat from a fresh press -- a held app-level row would fire at the
  // keyboard's repeat rate.  With it a repeat arrives as a press alone, so the
  // first press is the only one the row acts on.  Optional on purpose: this is
  // a display feature, and one that refuses it still fires the row, just once
  // per repeat.
  if let Some(p) = resolve("XkbSetDetectableAutoRepeat") {
    // SAFETY: looked up by the name libX11 exports, in a process that has
    // already resolved and called libX11.  The signature is the one
    // `X11/XKBlib.h` declares.
    let enable = unsafe { std::mem::transmute::<*const c_void, unsafe extern "C" fn(*mut Display, Bool, *mut Bool) -> Bool>(p) };
    let mut supported: Bool = 0;
    unsafe {
      enable(display, 1, &mut supported);
    }
  }
  note("overlay: x11 input connected\n");
  Some(Conn {
    x,
    display,
    previous_handler,
    window: 0,
    extent: (0, 0),
    grabbed: false,
    cursor: 0,
    retry: 0,
    released_by_overlay: false,
    passive_grabbed: false,
    passive_keys: Vec::new(),
    passive_dismiss_armed: false,
    hotkeys: Vec::new(),
    hotkey_codes: Vec::new(),
    dismiss_code: None,
    cursor_code: None,
    hotkey_seq: 0,
    hotkey_held: std::collections::HashSet::new(),
  })
}

/// How many windows the search will look at before giving up.
///
/// A budget rather than a depth limit alone: the tree belongs to a live window
/// system, and "walk everything" is not something the target's present can
/// afford on the frame a resize happens.
const SEARCH_BUDGET: usize = 512;
/// How deep below the root the search looks.
///
/// Enough for root → toplevel → client → whatever a toolkit hides inside, and
/// not enough to walk the inside of an application's own widget tree.
const SEARCH_DEPTH: u32 = 4;

/// The modifier bits a binding is matched on: `SHIFT | CONTROL | MOD1 | MOD4`.
///
/// The lock and NumLock bits are deliberately outside it.  A binding is about the
/// modifiers the user chose, and neither CapsLock nor NumLock is one of them, so
/// both are ignored on the way in and on the way out -- the same split the host's
/// own X11 grab makes by taking every lock variant of each binding.
const REAL_MODS: libc::c_uint = (1 << 0) | (1 << 2) | (1 << 3) | (1 << 6);
/// The lock-state bits a passive grab has to cover, as `ModMask` values.
///
/// `XGrabKey` matches the modifiers exactly, so a key bound with no modifiers is
/// not delivered while CapsLock is on unless it was also grabbed with `LockMask`,
/// and NumLock is `Mod2Mask`.  The four combinations are the whole set.
const LOCK_VARIANTS: [libc::c_uint; 4] = [0, 1 << 1, 1 << 4, (1 << 1) | (1 << 4)];

/// The hotkey that dismisses the overlay: the host's configured binding, or
/// [`XK_HOME`] with no modifiers when the host has published none.
///
/// The mask is part of the binding, not decoration: the overlay withholds a key
/// only when the modifiers match too, so `Control+Home` leaves plain `Home` to
/// the target.
fn dismiss_hotkey() -> (KeySym, libc::c_uint) {
  match crate::model::dismiss_hotkey() {
    (0, _) => (XK_HOME, 0),
    (ks, mods) => (ks as KeySym, mods & REAL_MODS),
  }
}

/// The hotkey that toggles the drawn pointer, as `(keysym, modifiers)`, or `(0, 0)`
/// when the host left the row unbound.
fn cursor_hotkey() -> (KeySym, libc::c_uint) {
  let (ks, mods) = crate::model::cursor_hotkey();
  (ks as KeySym, mods & REAL_MODS)
}

/// Whether this key event is exactly the binding `hotkey`.
///
/// The binding is already resolved to a `(keycode, modifiers)` pair, because the
/// keycode is what the combo actually names: the keysym an event carries depends
/// on the shift level (`a` against `A`, `1` against `!`), while the keycode is
/// the physical key at every level.  Both halves still have to match -- the
/// keycode for the key the user chose, and the real modifiers, because
/// `Control+Home` is a different key from `Home` to everyone except a careless
/// consumer.  An unbound row resolves to `None`, which no event matches.
fn is_hotkey(keycode: libc::c_uint, state: libc::c_uint, hotkey: Option<(libc::c_uint, libc::c_uint)>) -> bool {
  hotkey.is_some_and(|(bound, mods)| keycode == bound && state & REAL_MODS == mods)
}

impl Conn {
  /// Copy the host's app-level hotkey table when its sequence moved.
  ///
  /// The table is read once per sequence change rather than per frame: a bind
  /// change republishes it, and every other frame keeps the same small `Vec`.
  fn refresh_hotkeys(&mut self) {
    let seq = crate::model::hotkey_seq();
    if seq == self.hotkey_seq {
      return;
    }
    self.hotkey_seq = seq;
    self.hotkeys = crate::model::hotkeys().into_iter().map(|(keysym, mods, row, consume)| (keysym as KeySym, mods & REAL_MODS, row, consume)).collect();
    self.hotkey_codes = self.hotkeys.iter().filter_map(|&(keysym, mods, row, consume)| self.keycode(keysym).map(|kc| (kc, mods, row, consume))).collect();
  }

  /// A published `(keysym, mods)` resolved to this display's `(keycode, mods)`.
  ///
  /// `None` covers both "unbound" (a zero keysym) and "this keymap has no such
  /// key", which are the same thing to a listener: no press can match it.
  fn bound_code(&self, hotkey: (KeySym, libc::c_uint)) -> Option<(libc::c_uint, libc::c_uint)> {
    let (keysym, mods) = hotkey;
    self.keycode(keysym).map(|kc| (kc, mods))
  }

  /// The published row this key event names, with its consume flag.
  ///
  /// Matching is the same exact comparison [`is_hotkey`] makes: the physical key
  /// and the real modifiers both have to agree, so a `Control+Home` row leaves
  /// plain `Home` to the target.
  fn hotkey_row(&self, keycode: libc::c_uint, state: libc::c_uint) -> Option<(u32, bool)> {
    let mods = state & REAL_MODS;
    self.hotkey_codes.iter().find(|&&(bound, wanted, _, _)| bound == keycode && mods == wanted).map(|&(_, _, row, consume)| (row, consume))
  }

  /// Act on a key event that names a published app-level hotkey.
  ///
  /// Returns false when the event is not one of the rows, so the caller can
  /// fall through to the overlay's own bindings and then to the target.  A press
  /// files one `OVERLAY_CMD_HOTKEY` per physical press: the platform repeats a
  /// held key as another press, and the set of keycodes already down is what
  /// tells the two apart.  A row whose user asked not to consume is passed on
  /// for every report, repeats included, because that is what the target would
  /// have seen had the overlay not grabbed the key at all.
  fn handle_hotkey(&mut self, event: &XEvent, keycode: libc::c_uint, state: libc::c_uint, down: bool) -> bool {
    let Some((row, consume)) = self.hotkey_row(keycode, state) else {
      return false;
    };
    if down {
      if self.hotkey_held.insert(keycode) {
        crate::model::push_command(shm_abi::OVERLAY_CMD_HOTKEY, row, 0, "");
      }
      if !consume {
        self.forward(event);
      }
    } else {
      self.hotkey_held.remove(&keycode);
      if !consume {
        self.forward(event);
      }
    }
    true
  }

  /// The [`KeySym`]/mask pairs the passive grabs cover while the overlay is
  /// hidden, in every lock variant.
  fn passive_keys(&self) -> Vec<(KeySym, libc::c_uint)> {
    passive_keys_from(dismiss_hotkey(), cursor_hotkey(), &self.hotkeys)
  }
}

/// Every [`KeySym`]/mask pair the overlay's passive grabs must cover.
///
/// The dismiss binding is the one that may *show* the overlay, the cursor
/// binding is the one that must keep working while the overlay is hidden -- the
/// host's own listener cannot see a key delivered on the target's display -- and
/// the published app-level rows are the functions the host asked the overlay to
/// watch while it is the only half inside the target's input path.  Returned as
/// a list because grabbing the same keycode/mask pair twice is an X11 protocol
/// error, and duplicates are dropped rather than left to the server to refuse --
/// two rows may be bound to the same combo, and the host collapses those before
/// publishing, but neither overlay-owned key is in the table and either could
/// still collide with one.
fn passive_keys_from(dismiss: (KeySym, libc::c_uint), cursor: (KeySym, libc::c_uint), hotkeys: &[(KeySym, libc::c_uint, u32, bool)]) -> Vec<(KeySym, libc::c_uint)> {
  let mut out: Vec<(KeySym, libc::c_uint)> = Vec::new();
  let mut push = |keysym: KeySym, mods: libc::c_uint| {
    if keysym == 0 {
      return;
    }
    for variant in LOCK_VARIANTS {
      let pair = (keysym, mods | variant);
      if !out.contains(&pair) {
        out.push(pair);
      }
    }
  };
  push(dismiss.0, dismiss.1);
  push(cursor.0, cursor.1);
  for &(keysym, mods, _, _) in hotkeys {
    push(keysym, mods);
  }
  out
}

impl Conn {
  /// One frame: resolve the window, keep the grab, then report the pointer.
  ///
  /// The window is the target's own when `window` names it -- an exact id, so
  /// its size follows from it and no search is needed.  A zero id means the
  /// platform could not name it, and then `extent` is what the search matches
  /// on; a caller with neither cannot be laid out and gets `None`.
  fn run(&mut self, io: &mut imgui::Io, window: usize, extent: Option<[f32; 2]>, active: bool) -> Option<[f32; 2]> {
    let window = if window != 0 {
      self.window_of(window as Window)
    } else {
      let want = extent.map(|e| (e[0].max(0.0) as u32, e[1].max(0.0) as u32)).filter(|e| e.0 > 0 && e.1 > 0)?;
      if self.window == 0 || self.extent != want {
        self.window = self.find_window(want);
        self.extent = want;
        self.release();
      }
      self.window
    };
    let Some(size) = self.window_size(window) else {
      once("overlay: no x11 window matched the target");
      return None;
    };
    // Kept in step for the windowless path, which matches on this: a frame that
    // measured the drawable exactly is also the best answer available when a
    // later frame can only name a size.
    self.extent = (size[0].max(0.0) as u32, size[1].max(0.0) as u32);

    // Before the grab state is settled, so a freshly published row is covered by
    // the passive grabs the same frame it arrives -- a bind change must not need
    // a second press to start working.  The overlay's own two keys are resolved
    // here as well, against the same keymap, so a rebind is picked up on the
    // frame after it is published.
    self.refresh_hotkeys();
    self.dismiss_code = self.bound_code(dismiss_hotkey());
    self.cursor_code = self.bound_code(cursor_hotkey());
    self.set_active(active);

    let mut wheel = 0.0f32;
    let mut dismiss = false;
    let mut cursor = false;
    self.drain(io, &mut wheel, &mut dismiss, &mut cursor);
    if dismiss {
      if active {
        // The overlay is the only half that saw the key go by, so it is the only
        // one that can ask for the overlay to come down.  `shown` is the host's to
        // clear, and until it does the latch keeps the next frames from taking the
        // grab straight back -- which would leave the overlay up and swallowing
        // every key the user presses to get rid of it.
        let grabbed = self.grabbed;
        self.release();
        if grabbed {
          self.released_by_overlay = true;
          crate::model::push_command(shm_abi::OVERLAY_CMD_HIDE, 0, 0, "");
        }
      } else {
        // When hidden, the overlay detected the toggle key via passive grab.
        // Ask the host to show it.
        crate::model::push_command(shm_abi::OVERLAY_CMD_SHOW, 0, 0, "");
      }
    }
    // The cursor key acts in both states: while the grab is held this half is
    // the only one that sees the press, and while hidden the passive grab is.
    // It names an absolute value through the host either way, so the setting
    // stays the host's and the two views of it cannot disagree.
    if cursor {
      crate::model::toggle_draw_cursor();
    }

    // Without the grab there is no pointer to read: a real position would light
    // up buttons whose clicks the target also receives, and "no mouse" is the one
    // way ImGui holds still without the overlay needing to know which widgets are
    // on screen.
    let (position, buttons) = if self.grabbed {
      match self.pointer() {
        Some((x, y, mask)) => (
          [x, y],
          [
            mask & BUTTON_STATE[0] != 0,
            mask & BUTTON_STATE[1] != 0,
            mask & BUTTON_STATE[2] != 0,
            mask & BUTTON_STATE[3] != 0,
            mask & BUTTON_STATE[4] != 0,
          ],
        ),
        None => ([f32::NAN, f32::NAN], [false; 5]),
      }
    } else {
      ([f32::NAN, f32::NAN], [false; 5])
    };

    io.mouse_pos = position;
    io.mouse_down = buttons;
    io.mouse_wheel = if self.grabbed { wheel } else { 0.0 };
    // The overlay draws the pointer itself rather than relying on the grab's X
    // cursor, which rootless Xwayland does not show: there the compositor draws
    // the pointer for the window under it, and a fullscreen target that hides its
    // own cursor leaves nothing to aim with.  ImGui appends the cursor's
    // triangles to the frame it is already drawing, so this costs one field and
    // works on every backend and both bitnesses, including Wine.  The toolbar's
    // checkbox turns it off for a target whose own pointer is already visible.
    //
    // The shape is `model::build`'s to select, from the same toolbar: a built-in
    // one through `Ui::set_mouse_cursor`, and one this crate draws through the
    // foreground list, which is also what turns this flag back off.
    io.mouse_draw_cursor = self.grabbed && crate::model::draw_cursor() && !crate::model::cursor_style().is_drawn();
    Some(size)
  }

  /// Adopt `window` as this frame's window, releasing a grab it invalidates.
  fn window_of(&mut self, window: Window) -> Window {
    if self.window != window {
      self.window = window;
      note_hex("overlay: x11 window", window as u64);
      // A grab taken on the old window is a grab on the wrong one.  Silent,
      // because the host never asked for this release and must not be told it
      // happened.
      self.release();
    }
    window
  }

  /// The size this connection reports for `window`, in pixels.
  ///
  /// Asked on this connection and about the target's own window, so the answer
  /// is the exact drawable geometry -- no search, and no request the target's
  /// connection has to service.
  fn window_size(&self, window: Window) -> Option<[f32; 2]> {
    if window == 0 {
      return None;
    }
    // SAFETY: every field is an integer or a pointer, so all-zero is a valid
    // value and the struct is fully overwritten on success.
    let mut attrs = unsafe { std::mem::zeroed::<WindowAttributes>() };
    // SAFETY: the display is this connection's; a window the target just
    // destroyed reads as a `0` return through the installed handler.
    if unsafe { (self.x.get_window_attributes)(self.display, window, &mut attrs) } == 0 {
      return None;
    }
    // An unmapped window has nothing on screen to lay the overlay out against,
    // and reporting its size anyway would draw the overlay over a window the
    // user cannot see.
    if attrs.map_state != IS_VIEWABLE || attrs.width <= 0 || attrs.height <= 0 {
      return None;
    }
    Some([attrs.width as f32, attrs.height as f32])
  }

  /// Bring the grab in line with whether the overlay is on screen.
  fn install_passive_grabs(&mut self) {
    if self.window == 0 {
      return;
    }
    let want = self.passive_keys();
    if self.passive_grabbed && self.passive_keys == want {
      return;
    }
    // Grab on root window so it works regardless of which window has focus,
    // with owner_events=1 so the keys pass through to the target too.
    let root = unsafe { (self.x.default_root_window)(self.display) };
    let old = std::mem::replace(&mut self.passive_keys, want);
    for (k, m) in &old {
      if let Some(kc) = self.keycode(*k) {
        unsafe {
          (self.x.ungrab_key)(self.display, kc as libc::c_int, *m, root, 0);
        }
      }
    }
    for (k, m) in &self.passive_keys {
      if let Some(kc) = self.keycode(*k) {
        unsafe {
          (self.x.grab_key)(self.display, kc as libc::c_int, *m, root, 1, GRAB_MODE_ASYNC, GRAB_MODE_ASYNC);
        }
      }
    }
    self.passive_grabbed = true;
    self.passive_dismiss_armed = true;
  }

  fn remove_passive_grabs(&mut self) {
    if !self.passive_grabbed {
      return;
    }
    let root = unsafe { (self.x.default_root_window)(self.display) };
    for (k, m) in &self.passive_keys {
      if let Some(kc) = self.keycode(*k) {
        unsafe {
          (self.x.ungrab_key)(self.display, kc as libc::c_int, *m, root, 0);
        }
      }
    }
    self.passive_keys.clear();
    self.passive_grabbed = false;
    self.hotkey_held.clear();
  }

  /// The keycode `keysym` maps to on this display, if any.
  fn keycode(&self, keysym: KeySym) -> Option<libc::c_uint> {
    // SAFETY: resolved at `connect`, and both are immutable reads.
    match unsafe { (self.x.keysym_to_keycode)(self.display, keysym) } {
      0 => None,
      kc => Some(kc),
    }
  }

  fn set_active(&mut self, want: bool) {
    if !want {
      self.released_by_overlay = false;
      self.release();
      self.install_passive_grabs();
      self.passive_dismiss_armed = true;
      return;
    }
    self.remove_passive_grabs();
    if self.grabbed || self.released_by_overlay {
      return;
    }
    if self.retry > 0 {
      self.retry -= 1;
      return;
    }
    self.grab();
  }

  /// Take the pointer and keyboard away from the target.
  ///
  /// The grab window is the target's own, so events come back relative to it --
  /// the coordinate space the swapchain, and therefore ImGui, is in.  No
  /// confinement: the pointer keeps moving normally.  It does take a cursor,
  /// because a target that hides its own leaves nothing to aim the overlay with,
  /// and the grab's cursor is in force only while the grab is held -- the target's
  /// own cursor comes back on release, with nothing here having to remember what
  /// it was.  `GrabModeAsync` throughout, because the notch of latency a
  /// synchronous grab buys is worth nothing here.
  fn grab(&mut self) {
    if self.window == 0 {
      // Nothing to grab on; try again once a window has been found.
      self.retry = 30;
      return;
    }
    if self.cursor == 0 {
      // SAFETY: this display belongs to the connection.  A server with no font
      // cursor by that name answers zero, and zero is already "leave the target's
      // cursor alone", so the failure needs no handling of its own.
      self.cursor = unsafe { (self.x.create_font_cursor)(self.display, XC_LEFT_PTR) };
    }
    let mask = KEY_PRESS_MASK | KEY_RELEASE_MASK | BUTTON_PRESS_MASK | BUTTON_RELEASE_MASK;
    // SAFETY: `self.display` is this connection's and `self.window` came from it.
    // `PointerMotionMask` is deliberately *not* requested: the position comes
    // from `XQueryPointer`, and asking for motion would queue an event per mouse
    // movement for nobody to read.  The cursor is this connection's or zero.
    let pointer = unsafe { (self.x.grab_pointer)(self.display, self.window, 0, mask, GRAB_MODE_ASYNC, GRAB_MODE_ASYNC, 0, self.cursor, 0) };
    if pointer != GRAB_SUCCESS {
      // Something else holds the pointer, quite possibly the target itself.  Back
      // off rather than asking sixty times a second.
      self.retry = 60;
      once("overlay: pointer grab refused");
      return;
    }
    // SAFETY: as above; `XGrabKeyboard` takes neither a cursor nor a confine
    // window.
    let keyboard = unsafe { (self.x.grab_keyboard)(self.display, self.window, 0, GRAB_MODE_ASYNC, GRAB_MODE_ASYNC, 0) };
    if keyboard != GRAB_SUCCESS {
      // Half a grab is worse than none: a captured pointer with a live keyboard
      // would eat the target's clicks while its keypresses still reached it.
      unsafe { (self.x.ungrab_pointer)(self.display, 0) };
      self.retry = 60;
      once("overlay: keyboard grab refused");
      return;
    }
    self.grabbed = true;
    self.released_by_overlay = false;
    note("overlay: input captured\n");
  }

  /// Let go of the pointer and keyboard.
  fn release(&mut self) {
    if !self.grabbed {
      return;
    }
    // SAFETY: the same connection, and both ungrabs are idempotent; each was
    // balanced by `grab`.
    unsafe {
      (self.x.ungrab_keyboard)(self.display, 0);
      (self.x.ungrab_pointer)(self.display, 0);
    }
    self.grabbed = false;
    self.hotkey_held.clear();
    note("overlay: input released\n");
  }

  /// Hand a key event to the target's window instead of reading it here.
  ///
  /// The grab is what makes this necessary and also the reason it is enough: a
  /// sent event goes to the window directly and is not subject to a grab, while a
  /// key injected into the server's input stream -- `XTestFakeKeyEvent` -- would
  /// be routed to the grabbing client, which is this connection, and come
  /// straight back as a new press to forward.  Delivery is the target's business
  /// from here: Wine's X11 driver turns the event into the same hardware input a
  /// physical key produces, using the event's own keycode, modifiers and
  /// timestamp, which is why nothing about the key is re-derived or invented
  /// here.
  fn forward(&self, received: &XEvent) {
    // SAFETY: `received` is the key event `XNextEvent` just returned, so its
    // `input` arm is the one that is live.
    let mut event = unsafe { XEvent { input: received.input } };
    // SAFETY: `event` is ours, and the two fields written are the ones that say
    // where the event comes from: the window it is aimed at, and that no key was
    // pressed for it.
    let kind = unsafe {
      event.input.send_event = 1;
      event.input.window = self.window;
      received.type_
    };
    let mask = if kind == KEY_PRESS { KEY_PRESS_MASK } else { KEY_RELEASE_MASK };
    // SAFETY: the display is this connection's and the window came from it.
    // `propagate` is true so a window that does not select key events itself
    // still passes the event to the one above that does; the target's own input
    // arrives on that window either way.
    unsafe {
      (self.x.send_event)(self.display, self.window, 1, mask as libc::c_long, &mut event);
    }
    once("overlay: key passed on to the target");
  }

  /// The pointer's position inside `window`, with the buttons that are down.
  fn pointer(&self) -> Option<(f32, f32, libc::c_uint)> {
    let (mut root, mut child) = (0 as Window, 0 as Window);
    let (mut root_x, mut root_y, mut win_x, mut win_y) = (0, 0, 0, 0);
    let mut mask: libc::c_uint = 0;
    // SAFETY: the display is this connection's and the window came from it.  A
    // window destroyed since the search is a `BadWindow`, which the handler
    // installed at `connect` turns into a `0` return rather than a dead target.
    let ok = unsafe { (self.x.query_pointer)(self.display, self.window, &mut root, &mut child, &mut root_x, &mut root_y, &mut win_x, &mut win_y, &mut mask) };
    if ok == 0 {
      // The pointer is not on this screen, so the window-relative coordinates
      // mean nothing; the root ones do not help.
      return None;
    }
    // `win_x`/`win_y` are relative to the window's origin, which is the origin
    // the swapchain -- and so ImGui -- is laid out from.  Outside the window they
    // go negative or past the extent, which is what "the pointer left the
    // overlay" should look like.
    Some((win_x as f32, win_y as f32, mask))
  }

  /// Read whatever the grab has queued, feeding ImGui and accumulating the wheel.
  ///
  /// Only the grab ever puts anything on this queue -- motion is not requested,
  /// so what arrives is a button or a key and there is nothing to filter out.
  /// The wheel is accumulated rather than fed one event at a time because
  /// ImGui's wheel is a per-frame delta, and two notches in one frame are two
  /// notches.
  fn drain(&mut self, io: &mut imgui::Io, wheel: &mut f32, dismiss: &mut bool, cursor: &mut bool) {
    // Always drain events so passive grabs can be detected; only feed ImGui when grabbed
    if !self.grabbed && !self.passive_grabbed {
      return;
    }
    // SAFETY: `XPending` cannot block and `XNextEvent` is only called when it
    // has said an event is waiting.
    while unsafe { (self.x.pending)(self.display) } > 0 {
      let mut event = XEvent { pad: [0; 24] };
      unsafe { (self.x.next_event)(self.display, &mut event) };
      let kind = unsafe { event.type_ };
      match kind {
        BUTTON_PRESS => {
          if self.grabbed {
            // 4 and 5 are the wheel's up and down; 1 to 3 are already covered by
            // the button state `XQueryPointer` reports, and 6 and 7 are the
            // horizontal wheel, which the overlay has nothing to scroll.
            match unsafe { event.input.detail } {
              4 => *wheel += 1.0,
              5 => *wheel -= 1.0,
              _ => {}
            }
          }
        }
        KEY_PRESS | KEY_RELEASE => {
          let down = kind == KEY_PRESS;
          let buffer = [0 as libc::c_char; 32];
          let mut keysym: KeySym = 0;
          // SAFETY: the event is an `XKeyEvent` -- the type field just said so --
          // and the buffer is ours; `XLookupString` writes at most its length.
          let written = unsafe { (self.x.lookup_string)(&mut event.input, buffer.as_ptr() as *mut i8, buffer.len() as libc::c_int, &mut keysym, std::ptr::null_mut()) };
          // SAFETY: as above; the modifier state is part of the same key event and
          // is what distinguishes `Control+Home` from `Home`.
          let state = unsafe { event.input.state };
          // SAFETY: as above; for a key event the `detail` field is the keycode.
          let keycode = unsafe { event.input.detail };
          if !self.grabbed {
            // Hidden: the grab is passive and covers the dismiss binding, the
            // cursor binding and the host's app-level rows.  A press of the
            // dismiss key is the way back; the cursor key flips the drawn
            // pointer through the host; every other row files its command and,
            // when the user asked the overlay not to consume it, passes the key
            // on to the target -- which is the only half that would otherwise
            // see it, since the passive grab took it at the server.
            if down && is_hotkey(keycode, state, self.dismiss_code) {
              *dismiss = true;
              continue;
            }
            if is_hotkey(keycode, state, self.cursor_code) {
              if down {
                *cursor = true;
              }
              continue;
            }
            self.handle_hotkey(&event, keycode, state, down);
            continue;
          }
          // While ImGui owns the keyboard -- a text box being typed into, an open
          // popup, a held control -- the input is the overlay's: ImGui has already
          // said it will consume it, and `Home`/`End` are caret keys there rather
          // than bindings.
          if io.want_capture_keyboard {
            if let Some(key) = key_from_keysym(keysym) {
              io.add_key_event(key, down);
            }
            if down && written > 0 {
              let bytes = unsafe { std::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), written as usize) };
              if let Ok(text) = std::str::from_utf8(bytes) {
                for c in text.chars() {
                  if !c.is_control() {
                    io.add_input_character(c);
                  }
                }
              }
            }
            continue;
          }
          // Everything else belongs to somebody: the overlay's own bindings to
          // the overlay, a published app-level row to the host, and every other
          // key to the target.  Press and release are withheld together, so the
          // target never sees half a key.
          if is_hotkey(keycode, state, self.dismiss_code) {
            if down {
              *dismiss = true;
            }
          } else if is_hotkey(keycode, state, self.cursor_code) {
            if down {
              *cursor = true;
            }
          } else if !self.handle_hotkey(&event, keycode, state, down) {
            self.forward(&event);
          }
        }
        _ => {}
      }
    }
  }

  /// Find the target's window among the root's descendants.
  fn find_window(&self, extent: (u32, u32)) -> Window {
    // SAFETY: the display is this connection's.
    let root = unsafe { (self.x.default_root_window)(self.display) };
    if root == 0 {
      return 0;
    }
    // SAFETY: as above.  `only_if_exists` is false so the atom is created if the
    // server has never heard of it, which is the normal case for a bare X server.
    let pid_atom = unsafe { (self.x.intern_atom)(self.display, c"_NET_WM_PID".as_ptr(), 0) };
    let mut best = (0i64, 0 as Window);
    let mut budget = SEARCH_BUDGET;
    self.walk(root, extent, pid_atom, 0, &mut budget, &mut best);
    best.1
  }

  /// Score every window below `parent`, and their descendants.
  fn walk(&self, parent: Window, extent: (u32, u32), pid_atom: Atom, depth: u32, budget: &mut usize, best: &mut (i64, Window)) {
    if depth > SEARCH_DEPTH || *budget == 0 {
      return;
    }
    let (mut root, mut actual_parent) = (0 as Window, 0 as Window);
    let mut children: *mut Window = std::ptr::null_mut();
    let mut count: libc::c_uint = 0;
    // SAFETY: the display is this connection's; `XQueryTree` allocates the child
    // list with `Xmalloc`, released by `XFree` below on every path.
    if unsafe { (self.x.query_tree)(self.display, parent, &mut root, &mut actual_parent, &mut children, &mut count) } == 0 || children.is_null() {
      return;
    }
    for i in 0..count as usize {
      if *budget == 0 {
        break;
      }
      *budget -= 1;
      // SAFETY: `children` holds `count` window ids, and `i < count`.
      let child = unsafe { *children.add(i) };
      let score = self.score(child, extent, pid_atom);
      if score > best.0 {
        *best = (score, child);
      }
      self.walk(child, extent, pid_atom, depth + 1, budget, best);
    }
    // SAFETY: allocated by `XQueryTree` for this call, freed exactly once.
    unsafe { (self.x.free)(children.cast::<c_void>()) };
  }

  /// How good a candidate `window` is, or 0 for "not one".
  fn score(&self, window: Window, extent: (u32, u32), pid_atom: Atom) -> i64 {
    // SAFETY: every field is an integer or a pointer, so all-zero is a valid
    // value and the struct is fully overwritten on success.
    let mut attrs = unsafe { std::mem::zeroed::<WindowAttributes>() };
    // SAFETY: the display is this connection's; a window listed a moment ago can
    // already be gone, which the installed handler turns into a `0` return.
    if unsafe { (self.x.get_window_attributes)(self.display, window, &mut attrs) } == 0 {
      return 0;
    }
    // Input-only windows have no visual and nothing to draw into; an unmapped
    // one is not what the user is looking at.
    if attrs.class_ != INPUT_OUTPUT || attrs.map_state != IS_VIEWABLE || attrs.visual.is_null() {
      return 0;
    }
    let matches_extent = attrs.width as u32 == extent.0 && attrs.height as u32 == extent.1;
    let matches_pid = window_pid(&self.x, self.display, window, pid_atom) == Some(std::process::id());
    if !matches_extent && !matches_pid {
      return 0;
    }
    // The extent outweighs the pid by two orders of magnitude because it is the
    // property that makes the coordinates *correct*: a decorated toplevel from
    // the right process is still the wrong origin, while the right size is the
    // right origin even when no pid could be read.  The area is a tie-break
    // between equally-sized windows, which is otherwise decided by tree order.
    let mut score = if matches_extent { 1_000_000 } else { 0 };
    if matches_pid {
      score += 10_000;
    }
    score + i64::from(attrs.width.max(0)) * i64::from(attrs.height.max(0)) / 1024
  }
}

/// The `_NET_WM_PID` a window advertises, if it advertises one.
///
/// This is the property a window manager uses to tell whose window it is, and
/// Wine sets it on its toplevels.  Here it is a hint rather than a requirement,
/// because whether it is present at all is the target's driver's decision.
fn window_pid(x: &Xlib, display: *mut Display, window: Window, atom: Atom) -> Option<u32> {
  if atom == 0 {
    return None;
  }
  let (mut kind, mut format) = (0 as Atom, 0 as libc::c_int);
  let (mut items, mut after) = (0 as libc::c_ulong, 0 as libc::c_ulong);
  let mut data: *mut u8 = std::ptr::null_mut();
  // SAFETY: the display is this connection's.  `long_offset` 0 with
  // `long_length` 1 asks for the first 32-bit item, which is the whole property.
  // Xlib allocates `data`; every path below frees it.
  let status = unsafe { (x.get_window_property)(display, window, atom, 0, 1, 0, XA_CARDINAL, &mut kind, &mut format, &mut items, &mut after, &mut data) };
  let pid = if status == 0 && !data.is_null() && format == 32 && items >= 1 {
    // A 32-bit format is returned as an array of `long`s rather than of `int`s,
    // which is why the read is widened rather than read as `u32 *`.
    // SAFETY: the format and item count above say there is at least one item.
    Some(unsafe { *data.cast::<libc::c_ulong>() } as u32)
  } else {
    None
  };
  if !data.is_null() {
    // SAFETY: allocated by Xlib for this reply and freed exactly once.
    unsafe { (x.free)(data.cast::<c_void>()) };
  }
  pid
}

/// ImGui's key for an X keysym, or `None` for one ImGui has no name for.
///
/// Only the named keys and the alphanumerics are translated.  Text entry does
/// not go through here at all -- ImGui takes characters from
/// `add_input_character` -- so a key this misses costs a keyboard shortcut
/// inside the overlay's own fields and nothing else, which is why the
/// punctuation keys are left out.
fn key_from_keysym(keysym: KeySym) -> Option<imgui::Key> {
  use imgui::Key;
  Some(match keysym {
    0xff08 => Key::Backspace,
    0xff09 => Key::Tab,
    0xff0d => Key::Enter,
    XK_ESCAPE => Key::Escape,
    0xffff => Key::Delete,
    0xff50 => Key::Home,
    0xff51 => Key::LeftArrow,
    0xff52 => Key::UpArrow,
    0xff53 => Key::RightArrow,
    0xff54 => Key::DownArrow,
    0xff55 => Key::PageUp,
    0xff56 => Key::PageDown,
    0xff57 => Key::End,
    0xffe1 => Key::LeftShift,
    0xffe2 => Key::RightShift,
    0xffe3 => Key::LeftCtrl,
    0xffe4 => Key::RightCtrl,
    0xffe9 => Key::LeftAlt,
    0xffea => Key::RightAlt,
    0xffeb => Key::LeftSuper,
    0xffec => Key::RightSuper,
    0xff7f => Key::NumLock,
    0xffbe..=0xffc9 => F_KEYS[(keysym - 0xffbe) as usize],
    0x0020 => Key::Space,
    // Printable ASCII is its own keysym.  `to_ascii_uppercase` is how the
    // letters and digits below get their ImGui names -- ImGui's `A` is the key
    // *position*, not the character produced, and the character comes from
    // `add_input_character` instead.
    0x0021..=0x007e => match (keysym as u8).to_ascii_uppercase() {
      c @ b'A'..=b'Z' => LETTER_KEYS[(c - b'A') as usize],
      c @ b'0'..=b'9' => DIGIT_KEYS[(c - b'0') as usize],
      _ => return None,
    },
    _ => return None,
  })
}

const LETTER_KEYS: [imgui::Key; 26] = [
  imgui::Key::A, imgui::Key::B, imgui::Key::C, imgui::Key::D, imgui::Key::E, imgui::Key::F,
  imgui::Key::G, imgui::Key::H, imgui::Key::I, imgui::Key::J, imgui::Key::K, imgui::Key::L,
  imgui::Key::M, imgui::Key::N, imgui::Key::O, imgui::Key::P, imgui::Key::Q, imgui::Key::R,
  imgui::Key::S, imgui::Key::T, imgui::Key::U, imgui::Key::V, imgui::Key::W, imgui::Key::X,
  imgui::Key::Y, imgui::Key::Z,
];

const DIGIT_KEYS: [imgui::Key; 10] = [
  imgui::Key::Alpha0, imgui::Key::Alpha1, imgui::Key::Alpha2, imgui::Key::Alpha3, imgui::Key::Alpha4,
  imgui::Key::Alpha5, imgui::Key::Alpha6, imgui::Key::Alpha7, imgui::Key::Alpha8, imgui::Key::Alpha9,
];

const F_KEYS: [imgui::Key; 12] = [
  imgui::Key::F1, imgui::Key::F2, imgui::Key::F3, imgui::Key::F4, imgui::Key::F5, imgui::Key::F6,
  imgui::Key::F7, imgui::Key::F8, imgui::Key::F9, imgui::Key::F10, imgui::Key::F11, imgui::Key::F12,
];

#[cfg(test)]
mod tests {
  use super::*;

  /// The X keysyms the overlay translates to named ImGui keys.
  #[test]
  fn named_keys_map_to_their_imgui_counterparts() {
    assert_eq!(key_from_keysym(XK_ESCAPE), Some(imgui::Key::Escape));
    assert_eq!(key_from_keysym(0xff08), Some(imgui::Key::Backspace));
    assert_eq!(key_from_keysym(0xff0d), Some(imgui::Key::Enter));
    assert_eq!(key_from_keysym(0xffbe), Some(imgui::Key::F1));
    assert_eq!(key_from_keysym(0xffc9), Some(imgui::Key::F12));
    assert_eq!(key_from_keysym(0xffe1), Some(imgui::Key::LeftShift));
  }

  /// Letters and digits are key *positions*: both cases of a letter are the same
  /// ImGui key, because the character is what differs and that comes from
  /// `XLookupString` instead.
  #[test]
  fn letters_and_digits_are_positional() {
    assert_eq!(key_from_keysym(0x0061), Some(imgui::Key::A));
    assert_eq!(key_from_keysym(0x0041), Some(imgui::Key::A));
    assert_eq!(key_from_keysym(0x0030), Some(imgui::Key::Alpha0));
    assert_eq!(key_from_keysym(0x0039), Some(imgui::Key::Alpha9));
    assert_eq!(key_from_keysym(0x0020), Some(imgui::Key::Space));
  }

  /// Keysym space is dense with values nobody named; an unmapped one is `None`
  /// rather than a panic or a wrong key.
  #[test]
  fn unmapped_keysyms_are_refused() {
    assert_eq!(key_from_keysym(0), None);
    assert_eq!(key_from_keysym(0x002c), None); // comma
    assert_eq!(key_from_keysym(0xfffee), None);
    assert_eq!(key_from_keysym(0x1008ff13), None);
  }

  /// The overlay's own binding is the physical key *and* the modifiers it was
  /// bound with.  No host has published a key in a test process, so the built-in
  /// default is in force; a lock bit is not a modifier, and `Escape` is nobody's
  /// binding.  `Home`'s keycode is the test's stand-in for the keymap lookup the
  /// connection does.
  #[test]
  fn only_the_exact_assigned_combo_is_the_overlays() {
    let dismiss = dismiss_hotkey();
    assert_eq!(dismiss, (XK_HOME, 0));
    let home = Some((110, dismiss.1));
    assert!(is_hotkey(110, 0, home));
    assert!(is_hotkey(110, 1 << 1, home)); // with CapsLock on
    assert!(!is_hotkey(110, 1 << 2, home)); // Control+Home
    assert!(!is_hotkey(110, 1 << 0, home)); // Shift+Home
    assert!(!is_hotkey(9, 0, home)); // Escape
    assert!(!is_hotkey(38, 0, home)); // a
  }

  /// A row matches the keycode, not the keysym the event happens to carry, so
  /// both shift levels of one physical key are the same key to the binding: a
  /// `Control+A` row is pressed by `Control+a`, which `XLookupString` reports
  /// with the lower-case keysym.
  #[test]
  fn a_row_matches_the_key_not_the_shift_level_it_reports() {
    let a = Some((38, 1 << 2));
    assert!(is_hotkey(38, 1 << 2, a), "Control+a");
    assert!(is_hotkey(38, (1 << 2) | (1 << 1), a), "Control+a with CapsLock on");
    assert!(!is_hotkey(38, 1 << 2 | 1 << 0, a), "Control+Shift+A is a different combo");
    assert!(!is_hotkey(39, 1 << 2, a), "s is a different key");
  }

  /// An unbound row publishes a zero keysym, which resolves to no keycode at
  /// all; nothing matches, so the key stays the target's.
  #[test]
  fn an_unbound_row_consumes_nothing() {
    assert_eq!(cursor_hotkey(), (0, 0));
    assert!(!is_hotkey(0, 0, None));
    assert!(!is_hotkey(115, 0, None)); // End
  }

  /// What a hidden overlay listens for when the host has published no cursor
  /// binding: its dismiss binding in every lock variant, so CapsLock or NumLock
  /// left on does not make the show key unreachable -- and nothing else when no
  /// app-level rows are published, so `Escape` reaches the target instead of
  /// waking the overlay.
  #[test]
  fn the_passive_grabs_cover_the_dismiss_binding_alone() {
    let (keysym, mods) = dismiss_hotkey();
    let expected: Vec<_> = LOCK_VARIANTS.iter().map(|v| (keysym, mods | v)).collect();
    assert_eq!(passive_keys_from(dismiss_hotkey(), (0, 0), &[]), expected);
    assert!(!passive_keys_from(dismiss_hotkey(), (0, 0), &[]).iter().any(|(k, _)| *k == XK_ESCAPE));
  }

  /// The cursor key is the overlay's second own binding, and it has to work
  /// while hidden as well: the host's listener is on another display and never
  /// sees the press, so the passive grab is the only path to it.  A row bound to
  /// the same combo adds no second grab -- an X11 protocol error -- because the
  /// pair is already covered in every lock variant.
  #[test]
  fn the_passive_grabs_cover_the_cursor_binding() {
    let cursor = (0xff57, 0); // XK_End
    let keys = passive_keys_from(dismiss_hotkey(), cursor, &[]);
    for v in LOCK_VARIANTS {
      assert!(keys.contains(&(cursor.0, cursor.1 | v)));
    }
    assert_eq!(passive_keys_from(dismiss_hotkey(), cursor, &[(cursor.0, cursor.1, 3, true)]), keys, "a row on the cursor key adds nothing");
  }

  /// A published app-level row is grabbed too, so a global hotkey works while the
  /// overlay is hidden -- and a row that collides with the dismiss key adds no
  /// second grab (an X11 protocol error) beyond the lock variants already there.
  #[test]
  fn the_passive_grabs_cover_every_published_row_once() {
    let row = (0x0061, 1 << 2, 7, true);
    let keys = passive_keys_from(dismiss_hotkey(), (0, 0), &[row]);
    let (dismiss, mods) = dismiss_hotkey();
    for v in LOCK_VARIANTS {
      assert!(keys.contains(&(dismiss, mods | v)));
      assert!(keys.contains(&(0x0061, (1 << 2) | v)));
    }
    let mut deduped = keys.clone();
    deduped.sort_unstable();
    deduped.dedup();
    assert_eq!(deduped.len(), keys.len(), "no keycode/mask pair may appear twice");
    assert_eq!(passive_keys_from(dismiss_hotkey(), (0, 0), &[(dismiss as KeySym, mods as libc::c_uint, 0, true)]), passive_keys_from(dismiss_hotkey(), (0, 0), &[]), "a row on the dismiss key adds nothing");
  }
}
