//! Backend-independent state: the shared-memory region and the overlay's view of
//! the entry table.
//!
//! This lives apart from `backend` because it is not a property of any renderer.
//! The GLX backend and the Vulkan backend both start from the same region, both
//! refresh the same rows, and both build the same widgets; only the submission at
//! the end differs.  Keeping the region and the row cache here means a backend
//! added later does not have to re-derive what "attached" and "up to date" mean.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;

use shm_abi::{OverlayCmd, OverlayShape, OverlayState, OVERLAY_CMD_TEXT_LEN};

use crate::Row;

/// Published entry table for the frame currently being drawn.
///
/// ImGui wants its values to live somewhere stable across `new_frame` and the
/// widget calls that follow, and the shared-memory bytes cannot be handed
/// straight to it: they are fixed-width byte arrays that we do not own and that
/// the host may rewrite under us mid-frame.  So each refresh copies into a plain
/// `Vec` and the widgets bind to that.
static ROWS: Mutex<Vec<Row>> = Mutex::new(Vec::new());

/// Generation marker of the last table we copied.
///
/// The host bumps `OverlayState::generation` when it republishes.  Watching it
/// alone would miss an edit to an entry that is already there, which is exactly
/// the case that matters when something is renamed or re-enabled, so the host is
/// expected to bump it for those too.
static LAST_GEN: AtomicU32 = AtomicU32::new(u32::MAX);

/// The decoded telemetry snapshot, for the same reason as `ROWS`.
///
/// `Option` rather than a default value because a `Mutex`'s initial contents must
/// be const, and a decoded snapshot owns strings that have no const constructor.
/// Nothing is lost: an absent snapshot reads as the default on the way out.
static TELEMETRY: Mutex<Option<crate::Telemetry>> = Mutex::new(None);

/// Telemetry sequence marker of the last snapshot we decoded.
static LAST_TEL_SEQ: AtomicU32 = AtomicU32::new(u32::MAX);

/// Cached studio shapes decoded for this frame.
///
/// The host publishes shapes into shared memory and bumps `studio_seq`; we copy
/// them out only on a sequence change to avoid walking 256 shapes at 60 Hz.
static STUDIO_SHAPES: Mutex<Vec<OverlayShape>> = Mutex::new(Vec::new());

/// Sequence marker of the last studio shapes we copied.
static LAST_STUDIO_SEQ: AtomicU32 = AtomicU32::new(u32::MAX);

/// Two-step arming of the destructive session buttons (see `process_tab`).
/// Held here, not in the frame, because the second press usually lands a frame
/// later and the widget has no memory of its own between frames.
static CONFIRM_TERMINATE: AtomicBool = AtomicBool::new(false);
static CONFIRM_RESTART: AtomicBool = AtomicBool::new(false);

/// The user's pause request, until the host can speak for it.
///
/// `process_tab` draws the run control from this rather than from the host's
/// telemetry alone.  The overlay renders inside the target's own present path,
/// so a pause that lands parks this very thread: the frame being drawn becomes
/// the last one presented, and there is no later frame in which the host's
/// confirmation could arrive.  Without this the last frame always showed the
/// state from before the click, which is exactly the "did my pause take?" the
/// panel could not answer.  Set on a Pause click, dropped on a Run click, on
/// the host's confirmation, and after [`PAUSE_REQUEST_GRACE`].
static PAUSE_REQUESTED: AtomicBool = AtomicBool::new(false);

/// When the unconfirmed pause request was filed, for the grace period.
static PAUSE_REQUESTED_AT: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// How long an unconfirmed pause request is trusted to still be in flight.
///
/// One tick drains the request into the pause, and the host republishes
/// `paused` from the target's own freeze word on the next, so an accepted pause
/// is confirmed well inside this window.  A request still unconfirmed when it
/// elapses did not take -- the pause failed, or the session ended first -- and
/// the guess is dropped so the panel stops claiming a state nothing backs.
const PAUSE_REQUEST_GRACE: std::time::Duration = std::time::Duration::from_millis(1500);

/// Whether the run control should read as paused: the host's answer when it has
/// one, otherwise the user's own request.  One predicate so the button and the
/// fact it drives can never disagree; the caption is what then tells a
/// confirmed pause apart from one still in flight.
fn run_paused(t: &crate::Telemetry) -> bool {
  t.paused || PAUSE_REQUESTED.load(Ordering::Relaxed)
}

/// The run control's caption, naming which of the three states it shows: the
/// host says parked, the user's request is still in flight, or neither.
fn run_caption(host_paused: bool, pending: bool) -> &'static str {
  if host_paused {
    "threads parked"
  } else if pending {
    "freeze requested"
  } else {
    "threads running"
  }
}

/// The window title, carrying the run state so it is readable on every tab.
///
/// The title bar is the one part of the window no tab can cover, so a pause
/// stays legible when the Process tab is not the one on screen.  It is decided
/// by [`run_paused`], the same predicate the fact uses, so the two can never
/// disagree.  Only the text before `##` changes; the id after it is what ImGui
/// keys the window on, so a flip is not a new window.
///
/// The title is composed before the body draws, so a click shows up from the
/// next frame on rather than the frame that took it; the request stays set
/// while a pause is in flight, so any frame drawn after it carries the state.
/// A pause the overlay did not ask for -- the host's own menu -- files no
/// request and so waits for the host's `paused`, which lands with the freeze
/// rather than before it.
fn window_title(paused: bool) -> &'static str {
  if paused {
    "Muramasa [paused]##overlay"
  } else {
    "Muramasa##overlay"
  }
}

/// Whether an outstanding pause request has been answered and should be
/// dropped: either the host now reports the pause ("yes") or the grace period
/// has passed without it ever doing so ("no").
fn pause_request_settled(host_paused: bool, waited: Option<std::time::Duration>) -> bool {
  host_paused || waited.is_none_or(|w| w >= PAUSE_REQUEST_GRACE)
}

/// Record a Pause click as pending, started now.
fn note_pause_request() {
  let mut at = PAUSE_REQUESTED_AT.lock().unwrap_or_else(|e| e.into_inner());
  *at = Some(std::time::Instant::now());
  PAUSE_REQUESTED.store(true, Ordering::Release);
}

/// Drop a pause request, whether answered or cancelled.
fn clear_pause_request() {
  PAUSE_REQUESTED.store(false, Ordering::Release);
  let mut at = PAUSE_REQUESTED_AT.lock().unwrap_or_else(|e| e.into_inner());
  *at = None;
}

/// Retract a pause request once the host has answered it -- by confirming it,
/// in which case telemetry carries the state from here on, or by leaving it
/// unconfirmed past the grace period, in which case it did not take.
///
/// Called from [`refresh`] every frame, against the cached telemetry rather
/// than only on a republish, so a request still expires on time even if the
/// host has stopped talking.  `refresh` runs ahead of the panel draw in the
/// same frame, which is what keeps this from ever trailing the fact it feeds.
fn reconcile_pending_pause() {
  if !PAUSE_REQUESTED.load(Ordering::Relaxed) {
    return;
  }
  let host_paused = {
    let guard = TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().is_some_and(|t| t.paused)
  };
  let waited = PAUSE_REQUESTED_AT.lock().unwrap_or_else(|e| e.into_inner()).map(|at| at.elapsed());
  if pause_request_settled(host_paused, waited) {
    clear_pause_request();
  }
}

/// The shared-memory region, once the constructor has resolved it.
///
/// A raw pointer rather than a reference: the mapping is owned by the host, and
/// holding a `&'static` to it would imply this library keeps it alive, which is
/// exactly backwards — the host unmaps it on detach and this library is the
/// thing being unloaded.
static REGION: Mutex<usize> = Mutex::new(0);

/// Point the overlay at its shared-memory region.
pub fn attach(state: &'static OverlayState) {
  let mut r = REGION.lock().unwrap_or_else(|e| e.into_inner());
  *r = state as *const OverlayState as usize;
}

/// Forget the region.
///
/// After this the overlay draws its last known rows and publishes nothing,
/// which is what detach should look like: the window goes away, the target's
/// frame does not.
/// Forget the region.
///
/// After this the overlay draws its last known rows and publishes nothing,
/// which is what detach should look like: the window goes away, the target's
/// frame does not.
pub fn detach() {
  // Released one at a time rather than held to the end of the function, so the
  // two locks are not nested for longer than each is actually needed.  Both are
  // dropped explicitly: relying on NLL to end a `MutexGuard`'s life would work,
  // but the whole point of dropping a lock is to say when, and a reader should
  // not have to reason about lexical scoping to find out.
  {
    let mut region = REGION.lock().unwrap_or_else(|e| e.into_inner());
    *region = 0;
  }
  {
    let mut rows = ROWS.lock().unwrap_or_else(|e| e.into_inner());
    rows.clear();
  }
  {
    let mut telemetry = TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
    *telemetry = None;
  }
  {
    let mut studio = STUDIO_SHAPES.lock().unwrap_or_else(|e| e.into_inner());
    studio.clear();
  }
  LAST_GEN.store(u32::MAX, Ordering::Release);
  LAST_TEL_SEQ.store(u32::MAX, Ordering::Release);
  LAST_STUDIO_SEQ.store(u32::MAX, Ordering::Release);
}

/// The region as a shared reference, if one is attached.
///
/// # Safety of the deref
///
/// `attach` only ever stores a pointer to a live `&'static OverlayState`, and the
/// host unmaps that region only after signalling detach, which clears the slot
/// before the mapping goes away.  Every read goes through here, so the raw
/// pointer is only ever followed while it is still published.
pub fn region() -> Option<&'static OverlayState> {
  let raw = {
    let r = REGION.lock().unwrap_or_else(|e| e.into_inner());
    *r
  };
  if raw == 0 { None } else { Some(unsafe { &*(raw as *const OverlayState) }) }
}

/// Copy the host's table if it has changed since the last call.
///
/// The generation check is what keeps this off the steady-state cost of a frame:
/// `read_rows` allocates, and doing that sixty times a second for a table that
/// only changes when the host edits it is the overlay's own contribution to the
/// frame time it is trying to stay out of.
pub fn refresh() {
  let Some(state) = region() else { return };
  let tel_seq = state.telemetry.seq.load(Ordering::Acquire);
  if tel_seq != LAST_TEL_SEQ.load(Ordering::Acquire) {
    LAST_TEL_SEQ.store(tel_seq, Ordering::Release);
    let snapshot = crate::read_telemetry(state);
    let mut slot = TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
    *slot = Some(snapshot);
  }
  reconcile_pending_pause();
  let studio_seq = state.studio_seq.load(Ordering::Acquire);
  if studio_seq != LAST_STUDIO_SEQ.load(Ordering::Acquire) {
    LAST_STUDIO_SEQ.store(studio_seq, Ordering::Release);
    let count = (state.studio_count.load(Ordering::Acquire) as usize).min(shm_abi::OVERLAY_MAX_SHAPES);
    let mut shapes = Vec::with_capacity(count);
    for s in state.studio_shapes.iter().take(count) {
      shapes.push(*s);
    }
    let mut slot = STUDIO_SHAPES.lock().unwrap_or_else(|e| e.into_inner());
    *slot = shapes;
  }
  let generation = state.generation.load(Ordering::Acquire);
  if generation == LAST_GEN.load(Ordering::Acquire) {
    return;
  }
  LAST_GEN.store(generation, Ordering::Release);
  let rows = crate::read_rows(state);
  let mut slot = ROWS.lock().unwrap_or_else(|e| e.into_inner());
  *slot = rows;
}

/// Run `f` against this frame's decoded telemetry snapshot.
///
/// A closure rather than a returned guard so the lock is released on the way out
/// of `build` rather than at the caller's discretion -- the same reason `build`
/// holds `ROWS` itself rather than handing out a `MutexGuard`.
pub fn with_telemetry<R>(f: impl FnOnce(&crate::Telemetry) -> R) -> R {
  let guard = TELEMETRY.lock().unwrap_or_else(|e| e.into_inner());
  match guard.as_ref() {
    Some(snapshot) => f(snapshot),
    None => {
      drop(guard);
      f(&crate::Telemetry::default())
    }
  }
}

/// Whether the host wants the overlay on screen right now.
///
/// False with nothing attached, which is also the honest answer: there is no
/// overlay to show.
pub fn shown() -> bool {
  region().is_some_and(crate::is_shown)
}

/// The key that dismisses the overlay, as the host published it: X11 keysym and
/// the modifier mask it is bound with.  `(0, 0)` when the host configured none.
///
/// The host writes this whenever its overlay hotkey changes, so the overlay's
/// own dismiss key tracks a rebind with no reinjection.  The mask is part of the
/// answer because the overlay only withholds a key on an exact match -- a
/// `Control+Home` binding must leave plain `Home` to the target.
///
/// Gated to the same builds the X11 input layer is, which is its only reader --
/// the Vulkan present thunk and the OpenGL present hook both feed it, while a
/// macOS build has no in-overlay key handling to feed.
#[cfg(all(unix, not(target_os = "macos"), any(feature = "vulkan", feature = "vulkan-native", feature = "opengl")))]
pub fn dismiss_hotkey() -> (u32, u32) {
  region().map_or((0, 0), |state| (state.dismiss_keysym.load(Ordering::Acquire), state.dismiss_mods.load(Ordering::Acquire)))
}

/// The key that toggles the drawn pointer, as the host published it: X11 keysym
/// and modifier mask.  `(0, 0)` when the host configured none.
///
/// Read by the input layer only while the overlay holds the keyboard, which is
/// the one time the host's own hotkey cannot see the press.  Toggling goes
/// through the command ring so the host still owns the setting and persists it.
#[cfg(all(unix, not(target_os = "macos"), any(feature = "vulkan", feature = "vulkan-native", feature = "opengl")))]
pub fn cursor_hotkey() -> (u32, u32) {
  region().map_or((0, 0), |state| (state.cursor_keysym.load(Ordering::Acquire), state.cursor_mods.load(Ordering::Acquire)))
}

/// The sequence of the app-level hotkey table the host last published.
///
/// The table is copied only when this changes, which is what keeps a frame from
/// walking every slot on every tick.  Gated like [`cursor_hotkey`]: the input
/// layer is the only reader.
#[cfg(all(unix, not(target_os = "macos"), any(feature = "vulkan", feature = "vulkan-native", feature = "opengl")))]
pub fn hotkey_seq() -> u32 {
  region().map_or(0, |state| state.hotkey_seq.load(Ordering::Acquire))
}

/// The app-level hotkeys the host published, as `(keysym, mods, row, consume)`.
///
/// `row` is the host's index into its own function table; the overlay echoes it
/// back in `OVERLAY_CMD_HOTKEY` and never interprets it.  `consume` withholds
/// the press from the target instead of passing it through.  The count is read
/// after the sequence that guarded it, so a table the host was still writing is
/// never copied.
#[cfg(all(unix, not(target_os = "macos"), any(feature = "vulkan", feature = "vulkan-native", feature = "opengl")))]
pub fn hotkeys() -> Vec<(u32, u32, u32, bool)> {
  region().map_or_else(Vec::new, |state| {
    let n = (state.hotkey_count.load(Ordering::Acquire) as usize).min(shm_abi::OVERLAY_HOTKEY_SLOTS);
    state.hotkeys[..n].iter().map(|h| (h.keysym, h.mods, h.row, h.flags & shm_abi::OVERLAY_HOTKEY_CONSUME != 0)).collect()
  })
}

/// The host's studio shapes, copied on the frame they changed.
pub fn studio_shapes() -> Vec<OverlayShape> {
  STUDIO_SHAPES.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Whether the host wants the studio's output drawn.
pub fn studio_enabled() -> bool {
  region().is_some_and(|state| state.studio_enabled.load(Ordering::Acquire))
}

/// The host's published look for the panel: which theme to draw it in, and how
/// opaque its backgrounds are.
///
/// Read once per frame, next to the rest of the frame's shared-memory reads, so
/// a re-theming or a slider drag lands on the target's next frame with no
/// reinjection and no round trip through the host.
pub fn appearance() -> crate::Appearance {
  region().map_or_else(crate::Appearance::default, crate::Appearance::from_state)
}

/// File a command for the host.
///
/// Returns false when nothing is attached or the ring is full.  The caller has
/// nothing useful to do with that, which is why it is a `bool` and not a
/// `Result`: the next frame shows the same button, and the user clicks again.
pub fn push_command(kind: u32, arg0: u32, arg1: u32, text: &str) -> bool {
  push_scan_command(kind, arg0, arg1, text, "")
}

/// File a command with both text values.
///
/// Scan commands are the only ones that use the second value (a `Between`
/// comparison's upper bound), but the record always carries both fields, so the
/// generic command path fills the unused one with a zeroed field rather than
/// leaving the host to read whatever the ring slot held.
pub fn push_scan_command(kind: u32, arg0: u32, arg1: u32, text: &str, text2: &str) -> bool {
  let Some(state) = region() else { return false };
  let mut cmd = OverlayCmd { kind, arg0, arg1, text: [0; OVERLAY_CMD_TEXT_LEN], text2: [0; OVERLAY_CMD_TEXT_LEN] };
  crate::put_command_text(&mut cmd.text, text);
  crate::put_command_text(&mut cmd.text2, text2);
  crate::file_command(state, &cmd).is_ok()
}

/// File a user's toggle for the host to collect.
///
/// A refusal here means the host locked the slot, or has not taken the previous
/// request yet.  Either way the next frame re-reads `active` from the host, so
/// the checkbox snaps back and the user clicks again -- which is the correct
/// outcome for a click the host cannot honour.
pub fn publish(idx: usize, active: bool) {
  let Some(state) = region() else { return };
  let _ = crate::request_toggle(state, idx, active);
}

/// Whether the overlay fills the target instead of sitting in a corner.
///
/// A static because ImGui's settings persistence is off -- there is no ini to
/// keep a layout in -- so the one piece of layout state the overlay owns lives
/// here.
static EXPANDED: AtomicBool = AtomicBool::new(false);

/// The pointer the overlay draws, when it draws one at all.
///
/// Two kinds behind one list.  `Builtin` shapes are drawn by ImGui itself from
/// the mouse-cursor block of its font atlas, selected through
/// [`imgui::Ui::set_mouse_cursor`]; they cost nothing and look native.
/// `Drawn` shapes have no ImGui equivalent, so the overlay draws them into the
/// foreground draw list -- see [`draw_pointer`].  One enum for both is what lets
/// the picker be a single list and the frame path a single match.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CursorStyle {
  /// A shape from ImGui's own cursor atlas.
  Builtin(imgui::MouseCursor),
  /// A shape this crate draws: a crosshair, for aiming at a spot.
  Crosshair,
  /// A small filled dot, for a target that draws nothing of its own.
  Dot,
  /// An arrow with a filled body, larger and more visible than ImGui's outline.
  SolidArrow,
}

impl CursorStyle {
  /// The picker's list, in the order it shows them.
  ///
  /// ImGui's shapes come first, because they are the ones that need no drawing
  /// and so are the cheapest answer to "just show me something"; the drawn ones
  /// follow, where a user looking for a custom shape will scroll to.
  pub(crate) const ALL: [CursorStyle; 12] = [
    CursorStyle::Builtin(imgui::MouseCursor::Arrow),
    CursorStyle::Builtin(imgui::MouseCursor::TextInput),
    CursorStyle::Builtin(imgui::MouseCursor::Hand),
    CursorStyle::Builtin(imgui::MouseCursor::ResizeAll),
    CursorStyle::Builtin(imgui::MouseCursor::ResizeNS),
    CursorStyle::Builtin(imgui::MouseCursor::ResizeEW),
    CursorStyle::Builtin(imgui::MouseCursor::ResizeNESW),
    CursorStyle::Builtin(imgui::MouseCursor::ResizeNWSE),
    CursorStyle::Builtin(imgui::MouseCursor::NotAllowed),
    CursorStyle::Crosshair,
    CursorStyle::Dot,
    CursorStyle::SolidArrow,
  ];

  /// What the picker shows for this style, and the key it is stored under.
  pub(crate) fn name(self) -> &'static str {
    match self {
      CursorStyle::Builtin(imgui::MouseCursor::Arrow) => "Arrow",
      CursorStyle::Builtin(imgui::MouseCursor::TextInput) => "Text",
      CursorStyle::Builtin(imgui::MouseCursor::Hand) => "Hand",
      CursorStyle::Builtin(imgui::MouseCursor::ResizeAll) => "Resize all",
      CursorStyle::Builtin(imgui::MouseCursor::ResizeNS) => "Resize NS",
      CursorStyle::Builtin(imgui::MouseCursor::ResizeEW) => "Resize EW",
      CursorStyle::Builtin(imgui::MouseCursor::ResizeNESW) => "Resize NESW",
      CursorStyle::Builtin(imgui::MouseCursor::ResizeNWSE) => "Resize NWSE",
      CursorStyle::Builtin(imgui::MouseCursor::NotAllowed) => "Not allowed",
      CursorStyle::Crosshair => "Crosshair",
      CursorStyle::Dot => "Dot",
      CursorStyle::SolidArrow => "Solid arrow",
    }
  }

  /// ImGui's own shape to ask for, or `None` for one this crate draws.
  fn builtin(self) -> Option<imgui::MouseCursor> {
    match self {
      CursorStyle::Builtin(c) => Some(c),
      _ => None,
    }
  }

  /// Whether this is one of the shapes [`draw_pointer`] handles.
  pub(crate) fn is_drawn(self) -> bool {
    self.builtin().is_none()
  }

  /// The `shm_abi::OVERLAY_CURSOR_*` id that names this shape on the wire.
  ///
  /// The ids are the ABI, so they are fixed by `shm_abi` rather than by this
  /// array's order: reordering the picker must not silently repoint a stored
  /// setting at a different shape.
  pub(crate) fn id(self) -> u32 {
    use shm_abi::*;
    match self {
      CursorStyle::Builtin(imgui::MouseCursor::Arrow) => OVERLAY_CURSOR_ARROW,
      CursorStyle::Builtin(imgui::MouseCursor::TextInput) => OVERLAY_CURSOR_TEXT_INPUT,
      CursorStyle::Builtin(imgui::MouseCursor::Hand) => OVERLAY_CURSOR_HAND,
      CursorStyle::Builtin(imgui::MouseCursor::ResizeAll) => OVERLAY_CURSOR_RESIZE_ALL,
      CursorStyle::Builtin(imgui::MouseCursor::ResizeNS) => OVERLAY_CURSOR_RESIZE_NS,
      CursorStyle::Builtin(imgui::MouseCursor::ResizeEW) => OVERLAY_CURSOR_RESIZE_EW,
      CursorStyle::Builtin(imgui::MouseCursor::ResizeNESW) => OVERLAY_CURSOR_RESIZE_NESW,
      CursorStyle::Builtin(imgui::MouseCursor::ResizeNWSE) => OVERLAY_CURSOR_RESIZE_NWSE,
      CursorStyle::Builtin(imgui::MouseCursor::NotAllowed) => OVERLAY_CURSOR_NOT_ALLOWED,
      CursorStyle::Crosshair => OVERLAY_CURSOR_CROSSHAIR,
      CursorStyle::Dot => OVERLAY_CURSOR_DOT,
      CursorStyle::SolidArrow => OVERLAY_CURSOR_SOLID_ARROW,
    }
  }
}

/// Whether the overlay draws the pointer -- its own shape or ImGui's -- as part
/// of its frame.
///
/// Published by the host from the app's settings window -- the overlay's own
/// toolbar checkbox writes the same field back through the command ring -- so
/// the value lives in the shared region rather than in a static here.  That is
/// what lets the setting survive a re-injection and lets the two views of it
/// (the settings tab and the toolbar) agree.  Read per frame, which is cheap
/// and means a change lands without either side signalling the other.
pub(crate) fn draw_cursor() -> bool {
  appearance().draw_cursor
}

/// The shape the overlay draws, when it draws one.
///
/// Resolved from the published id through [`CursorStyle::ALL`]; an id this build
/// does not know is drawn as the arrow, the same "newer host, older overlay"
/// answer the theme gets, and for the same reason: the shapes are this build's.
pub(crate) fn cursor_style() -> CursorStyle {
  let published = appearance().cursor_style;
  CursorStyle::ALL.into_iter().find(|s| s.id() == published).unwrap_or(CursorStyle::ALL[0])
}

/// Ask the host to record a new pointer shape.
///
/// The toolbar picker routes through the host rather than writing the field
/// itself, because the host owns the setting: it is what persists it and what
/// republishes it, so a direct write here would be overwritten on the host's
/// next tick and the picker would appear to undo itself.
fn set_cursor_style(style: CursorStyle) {
  push_command(shm_abi::OVERLAY_CMD_SET_CURSOR, style.id(), u32::from(draw_cursor()), "");
}

/// Ask the host to record whether the overlay draws the pointer.
///
/// Both halves travel in the one command, because the host stores them as one
/// setting: sending only the flag would leave the host to guess the shape, and
/// the shape it guessed would be the one it last published rather than the one
/// on screen if the user had changed both before either tick landed.
fn set_draw_cursor(on: bool) {
  push_command(shm_abi::OVERLAY_CMD_SET_CURSOR, cursor_style().id(), u32::from(on), "");
}

/// Flip the drawn pointer, through the host, for a press of the host's cursor
/// hotkey that reached the overlay's own keyboard grab.
///
/// The command carries an absolute value rather than a "flip it" opcode: the
/// host may apply its own report of the same press first, and when it has, this
/// value already matches the one it wrote, so the command is a no-op instead of
/// undoing that write.
pub(crate) fn toggle_draw_cursor() {
  set_draw_cursor(!draw_cursor());
}

/// Set by a toolbar button to make the next frame apply the window's geometry
/// unconditionally.
///
/// A size passed with `Condition::FirstUseEver` is applied once, ever, and the
/// overlay has two layouts to switch between: the frame after a switch needs the
/// `Always` path and the frame after that must not have it, or the user could
/// never resize the window by hand again.
static LAYOUT_CHANGED: AtomicBool = AtomicBool::new(false);

/// The size the window had before it was expanded, to go back to.
///
/// Tracked while unexpanded rather than captured at the moment of expanding, so
/// the size the user dragged is the size they come back to.
static SAVED_SIZE: Mutex<[f32; 2]> = Mutex::new([340.0, 400.0]);

/// The value the overlay's scan panel is holding.
///
/// The overlay's own rather than the host's published `scan_value`: the host
/// would be echoing back what this sent it, and binding an input box to a value
/// that is republished every tick is a box the user cannot type in.
static SCAN_VALUE: Mutex<String> = Mutex::new(String::new());

/// The second value, for a `Between` scan.
static SCAN_VALUE2: Mutex<String> = Mutex::new(String::new());

/// The comparison the overlay's scan picker is on, as a `ScanType` id.
static SCAN_COMPARISON: AtomicU32 = AtomicU32::new(0);

/// The value type the overlay's scan picker is on, as a `VType` repr.
static SCAN_VTYPE: AtomicU32 = AtomicU32::new(0);

/// The scan phase the pickers were last seeded from.
///
/// `u32::MAX` until the first snapshot, so the first frame seeds too.  Only a
/// phase change reseeds: while the phase is stable the user's own choice wins,
/// and reseeding every frame would fight them.
static SCAN_PHASE: AtomicU32 = AtomicU32::new(u32::MAX);

/// The entry whose value is being edited, if any, and the text typed so far.
///
/// One at a time and held by the overlay rather than by each row: the host
/// republishes the table on its own tick, so a per-row buffer bound to the
/// published value would be overwritten while the user was still typing in it.
///
/// `name` is the entry's name as it stood when the box opened, so a commit can
/// be refused if the slot has since become a different entry -- the slot number
/// is only as stable as the list, and a value written to the wrong row is worse
/// than one not written at all.
struct Edit {
  slot: usize,
  name: String,
  buf: String,
}

/// The row currently being edited, see [`Edit`].
static EDIT: Mutex<Option<Edit>> = Mutex::new(None);

/// The name of a scan lifecycle state, as the telemetry reports it.
fn scan_state_name(state: u32) -> &'static str {
  match state {
    shm_abi::OVERLAY_SCAN_RUNNING => "running",
    shm_abi::OVERLAY_SCAN_DONE => "done",
    shm_abi::OVERLAY_SCAN_ERROR => "error",
    _ => "idle",
  }
}

/// The bit an id occupies in one of telemetry's capability masks.
fn mask_bit(id: u32) -> u32 {
  1u32 << id
}

/// Whether `vtype` scans as raw bytes rather than as a scalar.
fn scan_byte_like(t: &crate::Telemetry, vtype: u32) -> bool {
  vtype < shm_abi::OVERLAY_SCAN_ENUM_LEN as u32 && t.scan_byte_types & mask_bit(vtype) != 0
}

/// The ids set in a capability mask, in ascending order.
fn ids_in(mask: u32) -> Vec<u32> {
  (0..shm_abi::OVERLAY_SCAN_ENUM_LEN as u32).filter(|id| mask & mask_bit(*id) != 0).collect()
}

/// The value types the host's picker offers.
fn scan_vtypes(t: &crate::Telemetry) -> Vec<u32> {
  ids_in(t.scan_vtypes)
}

/// The comparisons the panel offers for `vtype` in its current phase.
///
/// The mask is the host's own model list, so this cannot offer a comparison the
/// main window would not: numeric scans get the ordering list, byte-array and
/// string scans get the change list, and a rescan gets the filter list.
fn scan_comparisons(t: &crate::Telemetry, vtype: u32) -> Vec<u32> {
  ids_in(if scan_byte_like(t, vtype) { t.scan_types_aob } else { t.scan_types_numeric })
}

/// Which values the picked comparison requires.
fn scan_needs(t: &crate::Telemetry, comparison: u32) -> (bool, bool) {
  let bit = mask_bit(comparison);
  (t.scan_needs_value & bit != 0, t.scan_needs_value2 & bit != 0)
}

/// Which value boxes the pickers make visible.
///
/// The first box stays visible for a byte-array or string scan even when the
/// comparison takes none, matching the panel: a byte pattern is the scan, and
/// hiding the pattern for "changed" would hide the only thing that identifies
/// it.  The second box is exactly the comparisons that have an upper bound.
fn scan_value_visible(t: &crate::Telemetry, vtype: u32, comparison: u32) -> (bool, bool) {
  let (needs_value, needs_value2) = scan_needs(t, comparison);
  (scan_byte_like(t, vtype) || needs_value, needs_value2)
}

/// Whether the picked scan can start right now.
///
/// The same gate the panel applies: a panel has to exist, nothing may be
/// running, and every value the comparison actually requires has to have
/// something in it.  A value the comparison does not take may be empty or
/// stale without blocking the scan.
fn scan_ready(t: &crate::Telemetry, comparison: u32, value: &str, value2: &str, running: bool) -> bool {
  if !t.attached || !t.scan_panel || running {
    return false;
  }
  let (needs_value, needs_value2) = scan_needs(t, comparison);
  (!needs_value || !value.is_empty()) && (!needs_value2 || !value2.is_empty())
}

/// The verb the primary scan button is showing.
///
/// One button whose verb follows the panel rather than a row of buttons whose
/// enabled states move under the pointer: `Scan` starts a new scan, `Reset`
/// takes the results back to setup, and `Stop` cancels a run.  Rescan has its
/// own button because it is the one verb that stays available while the panel
/// already holds results.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScanVerb {
  Scan,
  Rescan,
  Reset,
  Stop,
}

impl ScanVerb {
  /// The button label, matching the main window's own scan buttons.
  fn label(self) -> &'static str {
    match self {
      ScanVerb::Scan => "Scan",
      ScanVerb::Rescan => "Rescan",
      ScanVerb::Reset => "Reset",
      ScanVerb::Stop => "Stop",
    }
  }
}

/// The primary button's verb and whether it may run.
///
/// A running scan outranks the panel's phase: the only thing the primary button
/// can do then is stop it.  When idle, the phase decides between starting a new
/// scan and resetting back to setup.
fn scan_primary(t: &crate::Telemetry, running: bool, ready: bool) -> (ScanVerb, bool) {
  if running {
    (ScanVerb::Stop, t.attached)
  } else if t.scan_initial {
    (ScanVerb::Scan, ready)
  } else {
    (ScanVerb::Reset, t.attached && t.scan_panel)
  }
}

/// Whether the secondary button may rescan.
///
/// Only once the panel has results and every value the picked comparison takes
/// has something in it; `ready` already carries the attachment, panel and
/// running gates.
fn scan_rescan_ready(t: &crate::Telemetry, ready: bool) -> bool {
  ready && !t.scan_initial
}

/// File the command a scan verb names.
fn run_scan_verb(verb: ScanVerb, comparison: u32, vtype: u32, value: &str, value2: &str) {
  match verb {
    ScanVerb::Scan => {
      push_scan_command(shm_abi::OVERLAY_CMD_SCAN_NEW, comparison, vtype, value, value2);
    }
    ScanVerb::Rescan => {
      push_scan_command(shm_abi::OVERLAY_CMD_SCAN_RESCAN, comparison, vtype, value, value2);
    }
    ScanVerb::Reset => {
      push_command(shm_abi::OVERLAY_CMD_SCAN_RESET, 0, 0, "");
    }
    ScanVerb::Stop => {
      push_command(shm_abi::OVERLAY_CMD_SCAN_STOP, 0, 0, "");
    }
  }
}

/// Reseed the overlay's pickers when the panel changes phase.
///
/// A new scan and a rescan offer different comparisons, and a reset returns
/// the panel to the initial phase while keeping the value type.  The host's
/// telemetry is the authority on both, so the transition is where the overlay
/// adopts it; a stable phase leaves the user's own selection alone.
fn seed_scan_pickers(t: &crate::Telemetry) {
  // With no panel there is nothing to adopt, and leaving the marker unseeded
  // makes the panel that appears next seed from its own first snapshot rather
  // than inheriting a closed panel's choices.
  if !t.scan_panel {
    SCAN_PHASE.store(u32::MAX, Ordering::Relaxed);
    return;
  }
  let phase = u32::from(!t.scan_initial);
  if SCAN_PHASE.swap(phase, Ordering::Relaxed) == phase {
    return;
  }
  SCAN_VTYPE.store(t.scan_vtype, Ordering::Relaxed);
  SCAN_COMPARISON.store(t.scan_kind, Ordering::Relaxed);
}

/// One theme's ten colours.
///
/// Everything the frame draws is derived from these ten by [`push_appearance`]:
/// a theme is a statement about colour, not a list of every widget it happens to
/// touch, so a new theme is one struct literal and a widget added later is
/// styled by the same derivation as the widgets already there.
struct Palette {
  /// Primary and secondary text.
  text: [f32; 4],
  text_disabled: [f32; 4],
  /// The single "this is live / this is yours" colour: check marks, the slider
  /// grab, the nav highlight, the drop target.
  accent: [f32; 4],
  /// Panel chrome: the window's body, and the title bar it differs from.
  bg: [f32; 4],
  title: [f32; 4],
  /// Everything the user types into or reads a number out of.
  frame: [f32; 4],
  button: [f32; 4],
  /// Hairlines: window border, separators.
  border: [f32; 4],
  /// The selected tab, and the selection tint shared by headers and hovers.
  tab_active: [f32; 4],
  header: [f32; 4],
}

/// Black and white, for deriving shades from a palette colour.
const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];
const WHITE: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// `a` pulled `t` of the way towards `b`, keeping `a`'s alpha -- the way a
/// hover or an active state is a shade of its resting state, never a new hue.
fn mix(a: [f32; 4], b: [f32; 4], t: f32) -> [f32; 4] {
  [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, a[3]]
}

/// The theme's palettes, in `OVERLAY_THEME_*` order.  An id outside the list
/// cannot reach here -- [`crate::Appearance`] resolves it to dark first.
fn palette(theme: u32) -> Palette {
  match theme {
    shm_abi::OVERLAY_THEME_LIGHT => Palette {
      text: [0.08, 0.08, 0.10, 1.0],
      text_disabled: [0.45, 0.45, 0.48, 1.0],
      accent: [0.13, 0.35, 0.75, 1.0],
      bg: [0.94, 0.94, 0.95, 1.0],
      title: [0.85, 0.85, 0.88, 1.0],
      frame: [1.0, 1.0, 1.0, 1.0],
      button: [0.82, 0.82, 0.85, 1.0],
      border: [0.0, 0.0, 0.0, 0.16],
      tab_active: [0.97, 0.97, 0.99, 1.0],
      header: [0.66, 0.74, 0.92, 1.0],
    },
    shm_abi::OVERLAY_THEME_MIDNIGHT => Palette {
      text: [0.80, 0.88, 1.00, 1.0],
      text_disabled: [0.45, 0.55, 0.75, 1.0],
      accent: [0.35, 0.70, 1.00, 1.0],
      bg: [0.04, 0.06, 0.13, 1.0],
      title: [0.06, 0.09, 0.20, 1.0],
      frame: [0.08, 0.11, 0.24, 1.0],
      button: [0.11, 0.16, 0.33, 1.0],
      border: [0.35, 0.50, 0.90, 0.18],
      tab_active: [0.10, 0.16, 0.32, 1.0],
      header: [0.16, 0.30, 0.55, 1.0],
    },
    shm_abi::OVERLAY_THEME_BLOOD => Palette {
      text: [0.98, 0.88, 0.88, 1.0],
      text_disabled: [0.70, 0.45, 0.45, 1.0],
      accent: [1.00, 0.30, 0.25, 1.0],
      bg: [0.10, 0.03, 0.03, 1.0],
      title: [0.16, 0.04, 0.04, 1.0],
      frame: [0.18, 0.06, 0.06, 1.0],
      button: [0.26, 0.08, 0.08, 1.0],
      border: [0.90, 0.25, 0.25, 0.20],
      tab_active: [0.26, 0.07, 0.07, 1.0],
      header: [0.55, 0.12, 0.12, 1.0],
    },
    shm_abi::OVERLAY_THEME_TERMINAL => Palette {
      text: [0.55, 1.00, 0.65, 1.0],
      text_disabled: [0.30, 0.60, 0.38, 1.0],
      accent: [0.35, 1.00, 0.50, 1.0],
      bg: [0.01, 0.05, 0.02, 1.0],
      title: [0.02, 0.09, 0.04, 1.0],
      frame: [0.03, 0.10, 0.05, 1.0],
      button: [0.04, 0.14, 0.07, 1.0],
      border: [0.30, 1.00, 0.45, 0.25],
      tab_active: [0.05, 0.16, 0.08, 1.0],
      header: [0.10, 0.35, 0.16, 1.0],
    },
    shm_abi::OVERLAY_THEME_AMBER => Palette {
      text: [1.00, 0.92, 0.75, 1.0],
      text_disabled: [0.72, 0.60, 0.40, 1.0],
      accent: [1.00, 0.72, 0.20, 1.0],
      bg: [0.10, 0.07, 0.02, 1.0],
      title: [0.15, 0.11, 0.03, 1.0],
      frame: [0.18, 0.13, 0.04, 1.0],
      button: [0.26, 0.19, 0.06, 1.0],
      border: [1.00, 0.70, 0.20, 0.22],
      tab_active: [0.24, 0.17, 0.05, 1.0],
      header: [0.55, 0.36, 0.06, 1.0],
    },
    _ => Palette {
      text: [0.92, 0.92, 0.94, 1.0],
      text_disabled: [0.50, 0.50, 0.55, 1.0],
      accent: [0.41, 0.55, 0.95, 1.0],
      bg: [0.06, 0.06, 0.08, 1.0],
      title: [0.10, 0.10, 0.13, 1.0],
      frame: [0.16, 0.16, 0.18, 1.0],
      button: [0.20, 0.20, 0.24, 1.0],
      border: [1.0, 1.0, 1.0, 0.10],
      tab_active: [0.18, 0.20, 0.26, 1.0],
      header: [0.26, 0.32, 0.46, 1.0],
    },
  }
}

/// Apply the host's published appearance to the style stack for one frame.
///
/// Pushed rather than written into `Context::style_mut()` because the overlay
/// only holds a `&Ui` in here, and because a push that is dropped at the end of
/// the frame leaves no state to resynchronise: the next frame applies whatever
/// the host says now, which is the whole point of a setting the user can move
/// while the target is running.
///
/// The opacity multiplies the alpha of the *background* colours only -- the
/// panel's body, frames, buttons, tabs and hairlines.  Text, check marks and
/// grabs stay fully opaque, because the setting answers "how much of the target
/// can I see behind this", and a value that faded the labels too would make the
/// panel harder to read exactly when it is most transparent.
///
/// The returned tokens are dropped by the caller at the end of the frame, in
/// reverse order, which is what pops the stack.
fn push_appearance(ui: &imgui::Ui, appearance: crate::Appearance) -> Vec<imgui::ColorStackToken<'_>> {
  use imgui::StyleColor as C;
  let p = palette(appearance.theme);
  let o = appearance.opacity_permille as f32 / shm_abi::OVERLAY_OPACITY_DEFAULT as f32;
  // Backgrounds keep their own relative alpha (a hairline stays a hairline) and
  // are scaled by the opacity setting as a whole.
  let bg = |c: [f32; 4]| [c[0], c[1], c[2], c[3] * o];
  let mut out = Vec::with_capacity(42);
  let mut push = |color: C, value: [f32; 4]| out.push(ui.push_style_color(color, value));

  push(C::Text, p.text);
  push(C::TextDisabled, p.text_disabled);
  push(C::TextSelectedBg, bg([p.accent[0], p.accent[1], p.accent[2], 0.35]));
  push(C::CheckMark, p.accent);
  push(C::SliderGrab, p.accent);
  push(C::SliderGrabActive, p.accent);
  push(C::DragDropTarget, p.accent);
  push(C::NavHighlight, p.accent);
  push(C::PlotHistogram, p.accent);

  push(C::WindowBg, bg(p.bg));
  push(C::ChildBg, bg(p.bg));
  push(C::PopupBg, bg(p.bg));
  push(C::MenuBarBg, bg(p.bg));
  push(C::ScrollbarBg, bg(p.bg));
  push(C::TitleBg, bg(p.title));
  push(C::TitleBgActive, bg(p.title));
  push(C::TitleBgCollapsed, bg(p.bg));
  push(C::TableHeaderBg, bg(p.title));

  push(C::FrameBg, bg(p.frame));
  push(C::FrameBgHovered, bg(mix(p.frame, p.header, 0.35)));
  push(C::FrameBgActive, bg(mix(p.frame, p.header, 0.55)));
  push(C::Button, bg(p.button));
  push(C::ButtonHovered, bg(mix(p.button, p.header, 0.45)));
  push(C::ButtonActive, bg(mix(p.button, p.header, 0.65)));
  push(C::Header, bg(p.header));
  push(C::HeaderHovered, bg(mix(p.header, WHITE, 0.15)));
  push(C::HeaderActive, bg(mix(p.header, BLACK, 0.15)));

  push(C::Border, p.border);
  push(C::BorderShadow, [0.0, 0.0, 0.0, 0.0]);
  push(C::Separator, p.border);
  push(C::SeparatorHovered, p.accent);
  push(C::SeparatorActive, p.accent);

  push(C::Tab, bg(p.bg));
  push(C::TabHovered, bg(p.header));
  push(C::TabActive, bg(p.tab_active));
  push(C::TabUnfocused, bg(p.bg));
  push(C::TabUnfocusedActive, bg(mix(p.bg, p.tab_active, 0.5)));

  push(C::ScrollbarGrab, bg(mix(p.button, p.accent, 0.4)));
  push(C::ScrollbarGrabHovered, bg(mix(p.button, p.accent, 0.7)));
  push(C::ScrollbarGrabActive, bg(p.accent));
  push(C::TableBorderStrong, p.border);
  push(C::TableBorderLight, p.border);
  out
}

/// Build the overlay's window for one frame.
///
/// A miniature of the host's own window: a toolbar for the two things a title bar
/// cannot do, then a tab per panel of the real thing.  The title bar is ImGui's,
/// which is what gives move, resize and the collapse (minimise) triangle for
/// free, and what carries the run state on every tab (see [`window_title`]).
pub fn build(ui: &imgui::Ui) {
  // Held for the whole frame, and dropped after the window: the styles below
  // are what the panel is drawn in, so they have to outlive every widget in it.
  let _appearance = push_appearance(ui, appearance());

  // Held across the whole window build, rather than cloned per frame: the
  // closure below never re-enters `ROWS`, so there is no lock cycle, and
  // cloning every entry every frame at 60 Hz is the kind of cost that shows up
  // as an overlay that makes the target stutter.
  let rows = ROWS.lock().unwrap_or_else(|e| e.into_inner());

  let expanded = EXPANDED.load(Ordering::Relaxed);
  let relayout = LAYOUT_CHANGED.swap(false, Ordering::AcqRel);
  let display = ui.io().display_size;

  let window = ui
    .window(window_title(with_telemetry(run_paused)))
    .flags(imgui::WindowFlags::NO_SAVED_SETTINGS);
  let window = if expanded {
    window.position([0.0, 0.0], imgui::Condition::Always).size(display, imgui::Condition::Always)
  } else {
    let saved = *SAVED_SIZE.lock().unwrap_or_else(|e| e.into_inner());
    let condition = if relayout { imgui::Condition::Always } else { imgui::Condition::FirstUseEver };
    window.position([24.0, 24.0], imgui::Condition::FirstUseEver).size(saved, condition)
  };

  window.build(|| {
    if !expanded {
      // The size the user dragged is the size to come back to, so it is read
      // back before anything below can change it.  Zero while collapsed.
      let size = ui.window_size();
      if size[0] > 1.0 && size[1] > 1.0 {
        *SAVED_SIZE.lock().unwrap_or_else(|e| e.into_inner()) = size;
      }
    }

    if ui.button(if expanded { "Restore" } else { "Expand" }) {
      EXPANDED.store(!expanded, Ordering::Relaxed);
      LAYOUT_CHANGED.store(true, Ordering::Release);
    }
    ui.same_line();
    if ui.button("Hide") {
      push_command(shm_abi::OVERLAY_CMD_HIDE, 0, 0, "");
    }
    ui.same_line();
    // A checkbox rather than a button: this is a standing preference, not a
    // one-shot action, and the checkmark is what says which way it is set
    // without the user having to remember what the last click did.
    let mut cursor = draw_cursor();
    if ui.checkbox("Cursor", &mut cursor) {
      set_draw_cursor(cursor);
    }
    // The picker only means anything while a pointer is being drawn, so it is
    // greyed out with the checkbox rather than left clickable and inert.
    ui.same_line();
    ui.disabled(!cursor, || cursor_picker(ui));
    ui.separator();

    // Each token is dropped at the end of its own `if let`, which is what ends
    // that tab item; the bar's token outlives them all.
    let mut listed = false;
    if let Some(_bar) = ui.tab_bar("panels") {
      if let Some(_tab) = ui.tab_item("List") {
        listed = true;
        list_tab(ui, &rows);
      }
      if let Some(_tab) = ui.tab_item("Process") {
        process_tab(ui);
      }
      if let Some(_tab) = ui.tab_item("Scan") {
        scan_tab(ui);
      }
      if let Some(_tab) = ui.tab_item("Disasm") {
        disasm_tab(ui);
      }
    }
    // The edit box lives in the list, so a switch to another tab takes it off
    // screen without the box ever seeing a focus loss.  That click is a click
    // somewhere else like any other, so the pending edit is cancelled here --
    // the same reason the box is dropped when the window is collapsed.
    if !listed {
      *EDIT.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
  });

  // The host's document, under the pointer but over the panel: it is content the
  // user is placing over the target, while the pointer has to stay findable.
  if studio_enabled() {
    draw_studio_shapes(ui);
  }

  // Last, so it lands on top of everything the window drew.  Both halves of the
  // shape are asked for here rather than in `crate::input`, because a built-in
  // cursor is set through the `Ui` and a drawn one needs the draw lists; the
  // input side only says whether a pointer is wanted at all.
  if draw_cursor() {
    let style = cursor_style();
    match style.builtin() {
      // ImGui resets its desired cursor to the arrow at the start of every
      // frame, so the choice has to be made again on every frame rather than
      // once when the picker changes.  `mouse_draw_cursor` is what makes ImGui
      // draw it, instead of leaving it to a backend that has no native cursor to
      // offer here.
      Some(builtin) => ui.set_mouse_cursor(Some(builtin)),
      None => draw_pointer(ui, style, ui.io().mouse_pos, ui.clone_style().mouse_cursor_scale),
    }
  }
}

/// The entry list: the host's published entries, each one tickable, and -- where
/// the entry has a value -- editable.
fn list_tab(ui: &imgui::Ui, rows: &[Row]) {
  if rows.is_empty() {
    ui.text_disabled("No entries");
    return;
  }
  let avail = ui.content_region_avail();
  // Scrolled rather than clipped: the host decides how many entries there are,
  // and the overlay has to be able to reach all of them in a window that is
  // whatever size the user left it.
  let _ = ui.child_window("entries").size([avail[0], avail[1]]).build(|| {
    let mut edit = EDIT.lock().unwrap_or_else(|e| e.into_inner());
    for row in rows {
      let mut active = row.active;
      // A locked entry shows its value but cannot be changed: the host holds it
      // right now (mid-write, or the backing memory went away), and a checkbox
      // that silently ignores clicks reads as a bug in the overlay rather than
      // as the host saying no.
      ui.enabled(row.enabled, || {
        if ui.checkbox(&row.name, &mut active) {
          publish(row.slot, active);
        }
      });
      // The type the host's list puts beside the name.  Empty when the host
      // hides it, which keeps the rule on the side that owns it.
      if !row.typ.is_empty() {
        ui.same_line();
        ui.text_disabled(&row.typ);
      }
      if !row.enabled {
        ui.text_disabled("(held by host)");
      }
      if !row.desc.is_empty() {
        ui.text_disabled(&row.desc);
        ui.same_line();
      }
      value_cell(ui, row, rows, &mut edit);
      ui.separator();
    }
  });
}

/// The marks the row editor's confirmation buttons carry.
///
/// The list's own row editor has a tick and a cross, and those two words are the
/// room the edit box cannot spare in a narrow window.  ImGui's built-in font stops
/// at Latin-1, which has neither shape, so the marks are *drawn*: two strokes
/// inside the button's rect, all a font would have contributed and one thing less
/// the overlay has to find on the host.
#[derive(Clone, Copy)]
enum Glyph {
  Ok,
  Cancel,
}

impl Glyph {
  /// The strokes of the mark, in the unit square the button's rect is taken to
  /// be, drawn in the order given.
  fn strokes(self) -> [([f32; 2], [f32; 2]); 2] {
    match self {
      // A tick: down and to the right from the middle, then up to the top right.
      Glyph::Ok => [([0.28, 0.55], [0.44, 0.72]), ([0.44, 0.72], [0.75, 0.30])],
      // A cross: the two diagonals.
      Glyph::Cancel => [([0.30, 0.30], [0.70, 0.70]), ([0.70, 0.30], [0.30, 0.70])],
    }
  }
}

/// The size of a glyph button: one line of text with the frame's padding around
/// it, which is the height a `small_button` takes for any one-line label -- so
/// swapping a word for a mark does not move the row it sits in.
fn glyph_button_size(ui: &imgui::Ui) -> [f32; 2] {
  let padding = ui.clone_style().frame_padding;
  let line = ui.calc_text_size("X")[1];
  [line + 2.0 * padding[0], line + 2.0 * padding[1]]
}

/// The toolbar's shape picker, as a combo over [`CursorStyle::ALL`].
///
/// A combo rather than a cycling button: twelve shapes is more than a click can
/// name, and the list is what lets the user read what is available instead of
/// clicking through it to find out.
fn cursor_picker(ui: &imgui::Ui) {
  let current = cursor_style();
  let width = 130.0;
  ui.set_next_item_width(width);
  if let Some(_combo) = ui.begin_combo("Cursor shape", current.name()) {
    for style in CursorStyle::ALL {
      let selected = style.id() == current.id();
      if ui.selectable_config(style.name()).selected(selected).build() {
        set_cursor_style(style);
      }
      // What the user is hovering moves the highlight with the pointer; the
      // rest of the list keeps the next one under the pointer where it was.
      if selected {
        ui.set_item_default_focus();
      }
    }
  }
}

/// Draw the host's published studio shapes, into the frame's foreground list.
///
/// The host compiles the node graph and freehand document to plain
/// [`shm_abi::OverlayShape`] records; everything graph-shaped stays on the host,
/// so this half only turns records into draw commands.  The gate is the host's
/// separate show-in-target switch, not the panel's `shown`: an overlay that is put
/// away can still be asked to draw a document, and a document being hidden must
/// not put the panel away.
fn draw_studio_shapes(ui: &imgui::Ui) {
  let shapes = studio_shapes();
  if shapes.is_empty() {
    return;
  }
  // The document is authored at a fixed size; the frame it lands in is whatever
  // the target presents at.  Fit, centred: a 16:9 target is a straight scale,
  // and a 16:10 or 4:3 one keeps the layout's proportions instead of stretching
  // a circle into an ellipse or pushing the right edge off screen.
  let display = ui.io().display_size;
  let scale = (display[0] / shm_abi::STUDIO_BASE_W as f32).min(display[1] / shm_abi::STUDIO_BASE_H as f32);
  if scale <= 0.0 {
    return;
  }
  let origin = [
    (display[0] - shm_abi::STUDIO_BASE_W as f32 * scale) * 0.5,
    (display[1] - shm_abi::STUDIO_BASE_H as f32 * scale) * 0.5,
  ];
  let list = ui.get_foreground_draw_list();
  for shape in shapes {
    let r = (shape.color & 0xFF) as u8;
    let g = ((shape.color >> 8) & 0xFF) as u8;
    let b = ((shape.color >> 16) & 0xFF) as u8;
    let a = ((shape.color >> 24) & 0xFF) as u8;
    let col = imgui::ImColor32::from_rgba(r, g, b, a);
    let n = (shape.point_count as usize).min(shape.points.len());
    if n == 0 {
      continue;
    }
    let p = |i: usize| [origin[0] + shape.points[i].x * scale, origin[1] + shape.points[i].y * scale];
    let kind = shape.kind;
    let width = shape.width.max(1.0) * scale;
    if kind == shm_abi::ShapeKind::Pen as u32 {
      if n == 1 {
        list.add_circle(p(0), width * 0.5, col).filled(true).build();
      } else {
        list.add_polyline((0..n).map(p).collect::<Vec<_>>(), col).thickness(width).build();
      }
    } else if kind == shm_abi::ShapeKind::Line as u32 && n >= 2 {
      list.add_line(p(0), p(1), col).thickness(width).build();
    } else if kind == shm_abi::ShapeKind::Arrow as u32 && n >= 2 {
      list.add_line(p(0), p(1), col).thickness(width).build();
      let (x1, y1) = (p(0)[0], p(0)[1]);
      let (x2, y2) = (p(1)[0], p(1)[1]);
      let len = ((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt();
      if len > 1.0 {
        let ux = (x2 - x1) / len;
        let uy = (y2 - y1) / len;
        let head = (6.0 + width * 1.5).min(len);
        let left = [x2 - ux * head - uy * head * 0.6, y2 - uy * head + ux * head * 0.6];
        let right = [x2 - ux * head + uy * head * 0.6, y2 - uy * head - ux * head * 0.6];
        list.add_triangle(p(1), left, right, col).filled(true).build();
      }
    } else if kind == shm_abi::ShapeKind::Rect as u32 && n >= 2 {
      let x0 = p(0)[0].min(p(1)[0]);
      let y0 = p(0)[1].min(p(1)[1]);
      let x1 = p(0)[0].max(p(1)[0]);
      let y1 = p(0)[1].max(p(1)[1]);
      if shape.flags & 1 != 0 {
        list.add_rect([x0, y0], [x1, y1], col).filled(true).build();
      } else {
        list.add_rect([x0, y0], [x1, y1], col).thickness(width).build();
      }
    } else if kind == shm_abi::ShapeKind::Highlight as u32 && n >= 2 {
      let x0 = p(0)[0].min(p(1)[0]);
      let y0 = p(0)[1].min(p(1)[1]);
      let x1 = p(0)[0].max(p(1)[0]);
      let y1 = p(0)[1].max(p(1)[1]);
      let wash = imgui::ImColor32::from_rgba(r, g, b, (a as f32 * 0.35) as u8);
      list.add_rect([x0, y0], [x1, y1], wash).filled(true).build();
    } else if kind == shm_abi::ShapeKind::Ellipse as u32 && n >= 2 {
      let x0 = p(0)[0].min(p(1)[0]);
      let y0 = p(0)[1].min(p(1)[1]);
      let x1 = p(0)[0].max(p(1)[0]);
      let y1 = p(0)[1].max(p(1)[1]);
      let cx = (x0 + x1) * 0.5;
      let cy = (y0 + y1) * 0.5;
      let radius = ((x1 - x0).max(y1 - y0) * 0.5).max(0.01);
      list.add_circle([cx, cy], radius, col).thickness(width).build();
    } else if kind == shm_abi::ShapeKind::Text as u32 {
      let label = String::from_utf8_lossy(&shape.text);
      let label = label.trim_end_matches('\0');
      if !label.is_empty() {
        list.add_text(p(0), col, label);
      }
    } else if kind == shm_abi::ShapeKind::Erase as u32 {
      let mark = imgui::ImColor32::from_rgba(255, 90, 90, 200);
      list.add_circle(p(0), 6.0, mark).thickness(width).build();
    }
  }
}

/// Draw `style`'s pointer at `at`, into the frame's foreground list.
///
/// Called for the shapes ImGui has no index for.  The foreground list is the one
/// ImGui draws its own software cursor into, so a shape here lands on top of
/// everything the overlay drew -- including a window that fills the screen --
/// without this having to know which window is last.
///
/// `scale` is the same style scale ImGui applies to its own cursor, so the size
/// follows the theme rather than being fixed here.
fn draw_pointer(ui: &imgui::Ui, style: CursorStyle, at: [f32; 2], scale: f32) {
  if !style.is_drawn() {
    return;
  }
  let list = ui.get_foreground_draw_list();
  let style_ref = ui.clone_style();
  // Outline in black and fill in white, the pair ImGui uses for its own cursor:
  // one of the two is visible on any background the overlay might be over.
  let dark = [0.0, 0.0, 0.0, 0.75];
  let light = style_ref[imgui::StyleColor::Text];
  let outline = (2.0 * scale).max(1.0);
  match style {
    CursorStyle::Crosshair => {
      let arm = 11.0 * scale;
      let gap = 3.0 * scale;
      for (from, to) in [
        ([at[0] - arm, at[1]], [at[0] - gap, at[1]]),
        ([at[0] + gap, at[1]], [at[0] + arm, at[1]]),
        ([at[0], at[1] - arm], [at[0], at[1] - gap]),
        ([at[0], at[1] + gap], [at[0], at[1] + arm]),
      ] {
        list.add_line(from, to, dark).thickness(outline + 2.0).build();
        list.add_line(from, to, light).thickness(outline).build();
      }
    }
    CursorStyle::Dot => {
      let radius = 4.0 * scale;
      list.add_circle(at, radius + 1.0, dark).thickness(outline).build();
      list.add_circle(at, radius, light).filled(true).build();
    }
    CursorStyle::SolidArrow => {
      // The outline arrow, but filled: the tip at `at`, so the point the user
      // aims with is the point ImGui hit-tests against, exactly as ImGui's own
      // arrow is anchored.  Two triangles rather than a quad, because the quad
      // this binding does not have is the same shape as these two together.
      let tip = at;
      let tail_left = [at[0], at[1] + 17.0 * scale];
      let notch = [at[0] + 4.5 * scale, at[1] + 12.5 * scale];
      let tail_right = [at[0] + 11.0 * scale, at[1] + 12.5 * scale];
      list.add_triangle(tip, tail_left, notch, light).filled(true).build();
      list.add_triangle(tip, notch, tail_right, light).filled(true).build();
      // The shaft's own edges, plus the two the fill cannot express, so the
      // shape reads as a cursor rather than as a triangle on a light background.
      for (a, b) in [(tip, tail_left), (tail_left, notch), (notch, tail_right), (tail_right, tip)] {
        list.add_line(a, b, dark).thickness(outline).build();
      }
    }
    CursorStyle::Builtin(_) => {}
  }
}

/// A button whose label is a drawn [`Glyph`] instead of text.
///
/// It is an ordinary ImGui button underneath, and that is what the row's
/// confirmation depends on: it answers on the release and reports its hover, so a
/// press on it is still not the box being left.
fn glyph_button(ui: &imgui::Ui, glyph: Glyph, id: String) -> bool {
  let clicked = ui.button_with_size(id, glyph_button_size(ui));
  let (min, max) = (ui.item_rect_min(), ui.item_rect_max());
  let size = [max[0] - min[0], max[1] - min[1]];
  let color = ui.clone_style()[imgui::StyleColor::Text];
  let list = ui.get_window_draw_list();
  let thickness = (size[1] * 0.11).max(1.0);
  for (from, to) in glyph.strokes() {
    let at = |p: [f32; 2]| [min[0] + size[0] * p[0], min[1] + size[1] * p[1]];
    list.add_line(at(from), at(to), color).thickness(thickness).build();
  }
  clicked
}

/// One row's value cell: a label for an entry with nothing to change, and an
/// editor for one that has a value and an address to write it to.
///
/// The edited text lives here rather than in the published row, because the
/// host republishes the table every tick and an input box bound to a value
/// that is replaced underneath it is a box the user cannot type in -- the
/// cursor keeps re-seeding from what the host last wrote.
fn value_cell(ui: &imgui::Ui, row: &Row, rows: &[Row], edit: &mut Option<Edit>) {
  let can_edit = row.writable && row.enabled;
  if !can_edit {
    // A script has no value and neither does an entry with no address; both
    // still show what the host published, dimmed, so the row reads the same
    // way it does in the list.
    if !row.value.is_empty() {
      ui.text_disabled(&row.value);
    }
    return;
  }
  if edit.as_ref().is_some_and(|e| e.slot == row.slot) {
    let e = edit.as_mut().expect("checked above");
    // The box gives up exactly the room the two buttons and the spacing between
    // them need, so confirmation is never the part that falls off the edge of a
    // narrow window.
    let reserved = 2.0 * glyph_button_size(ui)[0] + 2.0 * ui.clone_style().item_spacing[0];
    let width = (ui.content_region_avail()[0] - reserved).max(64.0);
    ui.set_next_item_width(width);
    let submitted = ui.input_text(format!("##value{}", row.slot), &mut e.buf).enter_returns_true(true).build();
    // Read before the buttons are drawn: clicking one deactivates the box in
    // this same frame, and that click has to be read as the button it landed
    // on, not as the box being left.  Which button it landed on is the hover,
    // because the press that took the box's focus is answered by the button on
    // the release, a frame later.
    let left = ui.is_item_deactivated_after_edit();
    ui.same_line();
    let ok = glyph_button(ui, Glyph::Ok, format!("##ok{}", row.slot));
    let on_ok = ui.is_item_hovered();
    ui.same_line();
    let cancel = glyph_button(ui, Glyph::Cancel, format!("##cancel{}", row.slot));
    let on_cancel = ui.is_item_hovered();
    // A mark says nothing about what it does, so the words the buttons gave up
    // are said where the list's row editor says them: a tooltip.  Drawn after
    // both buttons, so neither is placed under a tooltip window.
    if on_ok {
      ui.tooltip_text("Apply");
    }
    if on_cancel {
      ui.tooltip_text("Cancel");
    }
    // A write takes a deliberate confirmation -- Enter or the tick.  Leaving the
    // box is the cancel, so a click on another row, on the toolbar, or on the
    // target behind the overlay can never change the target's memory.  Nothing
    // is lost by it: the typed text is dropped, not written.  The one click
    // that leaves the box without cancelling is a click on one of the box's own
    // buttons: that is the confirmation (or the cancellation) still on its way,
    // and reading it as "left" here would take the box away before it landed.
    if submitted || ok {
      if let Some(pending) = edit.take() {
        commit_edit(&pending, rows);
      }
    } else if cancel || (left && !on_ok && !on_cancel) {
      *edit = None;
    }
    return;
  }
  // The value as it stands, and the handle that opens it.  A dash matches the
  // host's label for a value that is there but not yet filled in, so an empty
  // box reads as "nothing read yet" rather than "nothing here".
  let label = if row.value.is_empty() { "-" } else { row.value.as_str() };
  if ui.small_button(format!("{label}##value{}", row.slot)) {
    // Opening a second box while the first is still open: the box being left
    // has not seen this click yet, so its focus-loss check would never run
    // against it.  That click is a click somewhere else, so it cancels: the
    // pending edit is dropped on the way out, never written.
    *edit = Some(Edit { slot: row.slot, name: row.name.clone(), buf: row.value.clone() });
  }
}

/// What a confirmed edit asks the host to do, if it still says something worth
/// writing: the slot and the new value.
///
/// Only a confirmation -- Enter or the tick -- reaches here; leaving the
/// box is the cancel and never gets this far.  The row is found by its slot
/// rather than assumed to be the current one: the table is republished every
/// tick, and a slot number is only as stable as the list behind it.  If the slot
/// has since become a different entry, or the text says nothing new, the edit is
/// dropped rather than written into the wrong row.
fn finished_edit(pending: &Edit, rows: &[Row]) -> Option<(u32, String)> {
  let target = rows.iter().find(|r| r.slot == pending.slot)?;
  let changed = target.name == pending.name && !pending.buf.is_empty() && pending.buf != target.value;
  changed.then_some((pending.slot as u32, pending.buf.clone()))
}

/// Hand a finished edit to the host.
fn commit_edit(pending: &Edit, rows: &[Row]) {
  if let Some((slot, value)) = finished_edit(pending, rows) {
    push_command(shm_abi::OVERLAY_CMD_SET_VALUE, slot, 0, &value);
  }
}

/// A label/value line, so every fact in every tab reads the same way.
fn fact(ui: &imgui::Ui, label: &str, value: &str) {
  ui.text_disabled(label);
  ui.same_line();
  ui.text(value);
}

/// The process panel: the session, and the debugger's run state.
fn process_tab(ui: &imgui::Ui) {
  with_telemetry(|t| {
    // The run control is drawn before the facts it describes, so a click is
    // reflected in this same frame.  Nowhere else in the overlay does that
    // ordering matter; here it is the whole point.  A pause parks this thread,
    // making the frame being built the last one ever presented, so a state a
    // click changes has no later frame to appear in -- it has to appear in this
    // one, and it is drawn first so that it can.
    //
    // One button, showing the action that matches the state so far, so the two
    // are never both live.  Resuming is otherwise the host's job -- the overlay
    // cannot be clicked while parked -- but the "Run" side is still what a
    // pause still in flight must offer, to cancel it.
    let paused_before = run_paused(t);
    let (label, cmd) = if paused_before {
      ("Run", shm_abi::OVERLAY_CMD_RESUME)
    } else {
      ("Pause", shm_abi::OVERLAY_CMD_PAUSE)
    };
    if ui.button(label) {
      if paused_before {
        // Cancels a pause that has not landed, or resumes one that has.
        clear_pause_request();
      } else {
        note_pause_request();
      }
      push_command(cmd, 0, 0, "");
    }
    // Re-read after the press: the button only decides the transition, and the
    // caption and fact below are the frame's account of the state it produced.
    let pending = PAUSE_REQUESTED.load(Ordering::Relaxed);
    let paused = run_paused(t);
    ui.same_line();
    // Three different things to tell apart -- the host says parked, the user's
    // request is still in flight, or neither -- so the caption names which this
    // is rather than collapsing them into one word the fact would then repeat.
    ui.text_disabled(run_caption(t.paused, pending));

    ui.separator();
    fact(ui, "attached", if t.attached { "yes" } else { "no" });
    fact(ui, "paused", if paused { "yes" } else { "no" });
    if !t.status.is_empty() {
      ui.text_wrapped(&t.status);
    }

    // Ending the session.  Both are destructive -- a stray click would kill a
    // target mid-play -- so each is two-step: the first press arms it and the
    // label changes to "Confirm ...", the second press sends.  Arming one
    // disarms the other, so a mis-click always leaves the user one deliberate
    // press away from losing the target, never zero.  No modal: this draws
    // inside the target's own frame loop, where a dialog would be a liability.
    if t.attached {
      ui.separator();
      let confirm_terminate = CONFIRM_TERMINATE.load(Ordering::Relaxed);
      if ui.button(if confirm_terminate { "Confirm terminate" } else { "Terminate" }) {
        if confirm_terminate {
          CONFIRM_TERMINATE.store(false, Ordering::Relaxed);
          push_command(shm_abi::OVERLAY_CMD_TERMINATE, 0, 0, "");
        } else {
          CONFIRM_TERMINATE.store(true, Ordering::Relaxed);
          CONFIRM_RESTART.store(false, Ordering::Relaxed);
        }
      }
      ui.same_line();
      let confirm_restart = CONFIRM_RESTART.load(Ordering::Relaxed);
      if ui.button(if confirm_restart { "Confirm restart" } else { "Restart" }) {
        if confirm_restart {
          CONFIRM_RESTART.store(false, Ordering::Relaxed);
          push_command(shm_abi::OVERLAY_CMD_RESTART, 0, 0, "");
        } else {
          CONFIRM_RESTART.store(true, Ordering::Relaxed);
          CONFIRM_TERMINATE.store(false, Ordering::Relaxed);
        }
      }
    }
  });
}

/// One id picker over a capability mask.
///
/// A combo rather than a cycling button because the lists are long enough --
/// eleven comparisons, nine value types -- that clicking through them to find
/// one would be worse than reading them.  Returns the id the user picked, or
/// `None` while the current one stays.
fn choice_combo(ui: &imgui::Ui, id: &str, choices: &[u32], names: &[String], selected: u32) -> Option<u32> {
  let current = names.get(selected as usize).map_or("", String::as_str);
  ui.set_next_item_width(160.0);
  let mut picked = None;
  if let Some(_combo) = ui.begin_combo(id, current) {
    for &choice in choices {
      let name = names.get(choice as usize).map_or("", String::as_str);
      if ui.selectable_config(name).selected(choice == selected).build() {
        picked = Some(choice);
      }
      // The pointer opens on the current row, so the list starts where the
      // user left it instead of at the top.
      if choice == selected {
        ui.set_item_default_focus();
      }
    }
  }
  picked
}

/// The scan panel: the pickers, the values, the scan verbs and the host's
/// progress.
fn scan_tab(ui: &imgui::Ui) {
  with_telemetry(|t| {
    let running = t.scan_state == shm_abi::OVERLAY_SCAN_RUNNING;
    seed_scan_pickers(t);

    let vtypes = scan_vtypes(t);
    // A rescan's type is the results' own, published by the host, so the
    // read-only row shows what the panel is actually holding rather than a
    // choice this overlay made earlier.  A new scan owns its picker.
    let mut vtype = if t.scan_initial { SCAN_VTYPE.load(Ordering::Relaxed) } else { t.scan_vtype };
    if !vtypes.contains(&vtype) {
      vtype = vtypes.first().copied().unwrap_or_default();
      if t.scan_initial {
        SCAN_VTYPE.store(vtype, Ordering::Relaxed);
      }
    }

    let mut value = SCAN_VALUE.lock().unwrap_or_else(|e| e.into_inner());
    let mut value2 = SCAN_VALUE2.lock().unwrap_or_else(|e| e.into_inner());

    ui.text_disabled("value type");
    ui.same_line();
    if t.scan_initial {
      // A new scan chooses its data type; a rescan may not, because its
      // results have one and changing it would reinterpret every address in
      // the list.  The host refuses a mismatched rescan value type, so the
      // overlay simply does not offer the choice.
      if let Some(pick) = choice_combo(ui, "##scan-vtype", &vtypes, &t.scan_vtype_names, vtype) {
        vtype = pick;
        SCAN_VTYPE.store(vtype, Ordering::Relaxed);
      }
    } else {
      ui.text(t.scan_vtype_names.get(vtype as usize).map_or("", String::as_str));
    }

    let comparisons = scan_comparisons(t, vtype);
    let mut comparison = SCAN_COMPARISON.load(Ordering::Relaxed);
    if !comparisons.contains(&comparison) {
      // The value type decides which comparison list applies, so a change of
      // type can invalidate the comparison the user had picked.  Fall back to
      // the first one the panel offers rather than sending a comparison the
      // host would refuse.
      comparison = comparisons.first().copied().unwrap_or_default();
      SCAN_COMPARISON.store(comparison, Ordering::Relaxed);
    }

    ui.text_disabled("comparison");
    ui.same_line();
    if let Some(pick) = choice_combo(ui, "##scan-compare", &comparisons, &t.scan_type_names, comparison) {
      comparison = pick;
      SCAN_COMPARISON.store(comparison, Ordering::Relaxed);
    }

    let (show_value, show_value2) = scan_value_visible(t, vtype, comparison);
    ui.enabled(!running, || {
      // Frozen while a run is in flight: these values are what the running
      // scan compares against, so a mid-run edit would show values the results
      // on screen do not belong to.
      if show_value {
        ui.text_disabled("value");
        ui.same_line();
        ui.input_text("##scan-value", &mut value).hint("value").chars_noblank(true).build();
      }
      if show_value2 {
        ui.text_disabled("upper bound");
        ui.same_line();
        ui.input_text("##scan-value2", &mut value2).hint("upper bound").chars_noblank(true).build();
      }
    });

    let ready = !comparisons.is_empty() && scan_ready(t, comparison, &value, &value2, running);
    // The panel's own model: one primary button whose verb follows the state,
    // and a separate Rescan for the one verb that has to stay available while
    // results exist.  Greying a verb out here is what stops the overlay
    // offering an action the host would only log a refusal for.
    let (primary, primary_enabled) = scan_primary(t, running, ready);
    ui.enabled(primary_enabled, || {
      if ui.button(primary.label()) {
        run_scan_verb(primary, comparison, vtype, &value, &value2);
      }
    });
    ui.same_line();
    ui.enabled(scan_rescan_ready(t, ready), || {
      if ui.button(ScanVerb::Rescan.label()) {
        run_scan_verb(ScanVerb::Rescan, comparison, vtype, &value, &value2);
      }
    });

    ui.separator();
    fact(ui, "state", scan_state_name(t.scan_state));
    fact(ui, "results", &t.results.to_string());
    fact(ui, "host holds", if t.scan_value.is_empty() { "(nothing)" } else { t.scan_value.as_str() });
    imgui::ProgressBar::new(t.progress as f32)
      .overlay_text(if running { "scanning" } else { "" })
      .build(ui);
  });
}

/// The disassembly panel: the rows the debug window is showing, laid out again.
fn disasm_tab(ui: &imgui::Ui) {
  with_telemetry(|t| {
    if t.disasm.is_empty() {
      ui.text_disabled("No disassembly");
      return;
    }
    let avail = ui.content_region_avail();
    let _ = ui.child_window("instructions").size([avail[0], avail[1]]).build(|| {
      for line in &t.disasm {
        // The instruction the debugger is sitting on is marked the way the
        // host's own listing marks it.
        if line.current {
          ui.bullet_text(&format!("{:08x}  {}", line.addr, line.text));
        } else {
          ui.text(&format!("  {:08x}  {}", line.addr, line.text));
        }
      }
    });
  });
}

#[cfg(test)]
mod render_tests {
  use super::*;

  /// ImGui has exactly one active context, and `Context::create` asserts that,
  /// so a second test building a frame while the first still holds one panics
  /// rather than merely racing.  Held across the whole frame, because the token
  /// is dropped at the end of `create` and it is the *building* that must not
  /// overlap, not just the allocation.
  static CONTEXT: Mutex<()> = Mutex::new(());

  /// Total vertices ImGui emits for one frame with `rows` in the cache.
  fn vertices_for(rows: Vec<Row>) -> usize {
    let _ctx = CONTEXT.lock().unwrap_or_else(|e| e.into_inner());
    let mut ctx = imgui::Context::create();
    // The test has no settings to keep, and writing a stray `imgui.ini` into
    // the crate directory is a side effect a test should not have.
    ctx.set_ini_filename(None::<std::path::PathBuf>);
    ctx.io_mut().display_size = [800.0, 600.0];
    let _ = ctx.fonts().build_rgba32_texture();
    *ROWS.lock().unwrap_or_else(|e| e.into_inner()) = rows;
    {
      let ui = ctx.frame();
      build(&ui);
    }
    let draw_data = ctx.render();
    draw_data.draw_lists().map(|dl| dl.vtx_buffer().len()).sum()
  }

  #[test]
  fn list_rows_add_geometry() {
    let empty = vertices_for(Vec::new());
    let three = vertices_for(vec![
      Row { slot: 0, name: "money 1".into(), desc: "0x1000".into(), typ: "32-bit".into(), value: "42".into(), active: true, enabled: true, writable: true },
      Row { slot: 1, name: "money asm".into(), desc: "0x2000".into(), typ: "".into(), value: "".into(), active: false, enabled: true, writable: false },
      Row { slot: 2, name: "infinite money".into(), desc: "".into(), typ: "script".into(), value: "".into(), active: true, enabled: false, writable: false },
    ]);
    assert!(three > empty, "rows must add geometry: empty={empty}, three={three}");
  }

  /// A row the host publishes with no address -- a script, which has a name and
  /// a type and nothing to point at -- must still draw, and must not gain
  /// geometry from a value it does not have.
  #[test]
  fn a_script_row_draws_without_an_address() {
    let script = vertices_for(vec![Row {
      slot: 0,
      name: "infinite money".into(),
      desc: "".into(),
      typ: "script".into(),
      value: "".into(),
      active: false,
      enabled: true,
      writable: false,
    }]);
    let none = vertices_for(Vec::new());
    assert!(script > none, "the script row must draw its name and type: none={none}, script={script}");
  }

  /// An edit has to still describe the row it was opened for when it lands: the
  /// table is republished every tick, and a slot number is only as stable as
  /// the list behind it.  A slot that has become another entry, a slot that is
  /// gone, empty text, and text that says what the row already says are all
  /// dropped rather than written.
  #[test]
  fn a_finished_edit_is_dropped_when_it_no_longer_describes_its_row() {
    let rows = vec![
      Row { slot: 0, name: "money 1".into(), desc: "0x1000".into(), typ: "32-bit".into(), value: "42".into(), active: true, enabled: true, writable: true },
      Row { slot: 3, name: "gravity".into(), desc: "".into(), typ: "float 32-bit".into(), value: "0".into(), active: false, enabled: true, writable: true },
    ];

    let typed = Edit { slot: 3, name: "gravity".into(), buf: "9.8".into() };
    assert_eq!(finished_edit(&typed, &rows), Some((3, "9.8".into())), "a changed value on the row it was opened for is the edit");

    let retyped = Edit { slot: 3, name: "money 2".into(), buf: "9.8".into() };
    assert_eq!(finished_edit(&retyped, &rows), None, "the slot has become a different entry");

    let vanished = Edit { slot: 7, name: "old".into(), buf: "9.8".into() };
    assert_eq!(finished_edit(&vanished, &rows), None, "the row the box was opened for is gone");

    let empty = Edit { slot: 3, name: "gravity".into(), buf: String::new() };
    assert_eq!(finished_edit(&empty, &rows), None);

    let unchanged = Edit { slot: 3, name: "gravity".into(), buf: "0".into() };
    assert_eq!(finished_edit(&unchanged, &rows), None, "re-submitting the published value is not a write");
  }

  /// One frame of the row drawn in a window of its own, with the pointer at
  /// `mouse` and the left button as `down`, returning where the row put the two
  /// points the test clicks: the edit box, and the Ok button.
  ///
  /// Cancel is the row's last item and Ok sits one spacing to its left at the
  /// size `glyph_button_size` gives it, so both points come out of the geometry
  /// the frame drew with rather than out of numbers in here that a style change
  /// would quietly invalidate.
  fn row_frame(ctx: &mut imgui::Context, rows: &[Row], edit: &mut Option<Edit>, mouse: [f32; 2], down: bool) -> ([f32; 2], [f32; 2]) {
    ctx.io_mut().mouse_pos = mouse;
    ctx.io_mut().mouse_down = [down, false, false, false, false];
    let mut points = ([0.0, 0.0], [0.0, 0.0]);
    {
      let ui = ctx.frame();
      ui.window("row")
        .size([420.0, 200.0], imgui::Condition::Always)
        .build(|| {
          value_cell(&ui, &rows[0], rows, edit);
          let (cancel_min, cancel_max) = (ui.item_rect_min(), ui.item_rect_max());
          let style = ui.clone_style();
          let y = (cancel_min[1] + cancel_max[1]) * 0.5;
          let ok_width = glyph_button_size(&ui)[0];
          let ok_right = cancel_min[0] - style.item_spacing[0];
          points = ([ok_right - ok_width - 30.0, y], [ok_right - ok_width * 0.5, y]);
        });
    }
    let _ = ctx.render();
    points
  }

  /// A press on the tick is the confirmation on its way, not the box being left.
  ///
  /// The press is what takes the box's focus -- ImGui deactivates the box in the
  /// frame the click lands, and the click that landed on the button is only
  /// answered by it on the release.  Reading that press as "left the box" cancels
  /// the edit on the way down, and the release then has no box left to confirm:
  /// the click on the tick does nothing at all, which is exactly what it did.
  #[test]
  fn a_press_on_ok_is_not_the_box_being_left() {
    let _ctx = CONTEXT.lock().unwrap_or_else(|e| e.into_inner());
    let mut ctx = imgui::Context::create();
    ctx.set_ini_filename(None::<std::path::PathBuf>);
    ctx.io_mut().display_size = [800.0, 600.0];
    let _ = ctx.fonts().build_rgba32_texture();

    let rows = vec![Row {
      slot: 0,
      name: "money 1".into(),
      desc: "0x1000".into(),
      typ: "32-bit".into(),
      value: "42".into(),
      active: true,
      enabled: true,
      writable: true,
    }];
    let mut edit = Some(Edit { slot: 0, name: "money 1".into(), buf: "42".into() });
    let (on_box, on_ok) = row_frame(&mut ctx, &rows, &mut edit, [-100.0, -100.0], false);

    // Open the box the way the user does -- click it, let go, then type -- so the
    // press below is the box losing the focus it was just given.
    row_frame(&mut ctx, &rows, &mut edit, on_box, true);
    row_frame(&mut ctx, &rows, &mut edit, on_box, false);
    ctx.io_mut().add_input_character('7');
    row_frame(&mut ctx, &rows, &mut edit, on_box, false);
    assert!(
      edit.as_ref().is_some_and(|e| e.buf != "42"),
      "the box takes the click and the character: the press below is a focus loss"
    );

    row_frame(&mut ctx, &rows, &mut edit, on_ok, true);
    assert!(edit.is_some(), "the press on Ok leaves the box up for the release");

    row_frame(&mut ctx, &rows, &mut edit, on_ok, false);
    assert!(edit.is_none(), "the release on Ok confirms the edit");
  }
}

#[cfg(test)]
mod scan_tests {
  use super::{ids_in, scan_comparisons, scan_primary, scan_ready, scan_rescan_ready, scan_value_visible, scan_vtypes, ScanVerb};
  use crate::Telemetry;

  /// The bits a list of ids occupies.
  fn bits(ids: &[u32]) -> u32 {
    ids.iter().fold(0, |mask, id| mask | (1 << id))
  }

  /// A panel in its initial phase, offering the same four comparison models
  /// the main window builds: all numeric ordering comparisons, only `Equal`
  /// for a byte pattern, and the value rules the enums declare.
  fn telemetry() -> Telemetry {
    let mut t = Telemetry::default();
    t.attached = true;
    t.scan_panel = true;
    t.scan_initial = true;
    t.scan_types_numeric = bits(&[0, 1, 2, 3, 4]);
    t.scan_types_aob = bits(&[1]);
    t.scan_needs_value = bits(&[1, 2, 3, 4, 6, 8]);
    t.scan_needs_value2 = bits(&[4]);
    t.scan_vtypes = bits(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    t.scan_byte_types = bits(&[7, 8]);
    t
  }

  /// The masks are the only source of both pickers, so a bit outside the ABI's
  /// enumeration width is dropped instead of causing a name lookup past the
  /// table.
  #[test]
  fn a_mask_is_read_only_up_to_the_enumeration_width() {
    assert_eq!(ids_in(0), Vec::<u32>::new());
    assert_eq!(ids_in(bits(&[0, 4, 10])), vec![0, 4, 10]);
    assert_eq!(ids_in(1 << 31), Vec::<u32>::new(), "a bit past the last id names nothing");
  }

  /// Numeric scans get the ordering model and byte patterns get the change
  /// model, which is exactly the split the panel's own dropdown makes.
  #[test]
  fn the_comparison_list_follows_the_value_type() {
    let t = telemetry();
    assert_eq!(scan_comparisons(&t, 2), vec![0, 1, 2, 3, 4], "Bit32 is a numeric type");
    assert_eq!(scan_comparisons(&t, 5), vec![0, 1, 2, 3, 4], "Float32 is numeric too");
    assert_eq!(scan_comparisons(&t, 7), vec![1], "a byte array offers only Equal initially");
    assert_eq!(scan_comparisons(&t, 8), vec![1], "a string is byte-like as well");
  }

  /// A rescan's list is the host's filter model, not the initial one: the
  /// overlay must not offer `Unknown` again once there are results.
  #[test]
  fn the_rescan_list_comes_from_the_hosts_own_model() {
    let mut t = telemetry();
    t.scan_initial = false;
    t.scan_types_numeric = bits(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    t.scan_types_aob = bits(&[9, 10]);
    assert_eq!(scan_comparisons(&t, 0), vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
    assert_eq!(scan_comparisons(&t, 7), vec![9, 10], "a byte pattern rescans by change");
  }

  /// The value-type picker is the host's scanable list, not every type the
  /// program knows: `Script` and `None` are not scans.
  #[test]
  fn the_value_types_are_the_hosts_scanable_set() {
    let mut t = telemetry();
    t.scan_vtypes = bits(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(scan_vtypes(&t), vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);
    t.scan_vtypes = 0;
    assert!(scan_vtypes(&t).is_empty(), "no panel means no picker, not a default type");
  }

  /// Visibility follows the panel: a required value is shown, a byte pattern
  /// keeps its box even for a comparison that takes none, and the upper bound
  /// appears only for `Between`.
  #[test]
  fn value_visibility_matches_the_panels_boxes() {
    let t = telemetry();
    assert_eq!(scan_value_visible(&t, 2, 0), (false, false), "Unknown takes no value");
    assert_eq!(scan_value_visible(&t, 2, 1), (true, false), "Equal takes one");
    assert_eq!(scan_value_visible(&t, 2, 4), (true, true), "Between takes two");
    assert_eq!(scan_value_visible(&t, 7, 1), (true, false), "a byte pattern stays visible");
    assert_eq!(scan_value_visible(&t, 7, 10), (true, false), "even for a comparison with no scalar");
  }

  /// Readiness mirrors the panel's gate: required values must be non-empty,
  /// optional ones need not be, and nothing starts without a panel or during a
  /// run.
  #[test]
  fn readiness_asks_only_for_the_values_the_comparison_needs() {
    let t = telemetry();
    assert!(!scan_ready(&t, 1, "", "", false), "Equal needs a value");
    assert!(scan_ready(&t, 1, "42", "", false));
    assert!(scan_ready(&t, 0, "", "", false), "Unknown needs nothing");
    assert!(!scan_ready(&t, 4, "1", "", false), "Between needs its upper bound");
    assert!(scan_ready(&t, 4, "1", "9", false));
    assert!(!scan_ready(&t, 1, "42", "", true), "a running scan is not ready");
    let mut no_panel = telemetry();
    no_panel.scan_panel = false;
    assert!(!scan_ready(&no_panel, 1, "42", "", false));
    let mut detached = telemetry();
    detached.attached = false;
    assert!(!scan_ready(&detached, 1, "42", "", false));
  }

  /// The primary button carries the panel's state, and the secondary button is
  /// the one verb that outlives the initial phase.  The table is the contract:
  /// `Scan` while the panel is initial, `Reset` once it holds results, `Stop`
  /// while a run is in flight, with rescan available exactly on the rescan side
  /// of that boundary.
  #[test]
  fn the_buttons_follow_the_panels_state() {
    let mut initial = telemetry();
    assert_eq!(scan_primary(&initial, false, true), (ScanVerb::Scan, true));
    assert_eq!(scan_primary(&initial, false, false), (ScanVerb::Scan, false));
    assert!(!scan_rescan_ready(&initial, true), "an initial panel has nothing to rescan");

    let mut rescan = telemetry();
    rescan.scan_initial = false;
    assert_eq!(scan_primary(&rescan, false, true), (ScanVerb::Reset, true));
    assert_eq!(scan_primary(&rescan, false, false), (ScanVerb::Reset, true), "Reset needs no value");
    assert!(scan_rescan_ready(&rescan, true));
    assert!(!scan_rescan_ready(&rescan, false), "Rescan takes the same values as Scan");

    assert_eq!(scan_primary(&rescan, true, false), (ScanVerb::Stop, true), "a run outranks the phase");
    assert!(!scan_rescan_ready(&rescan, false));
    rescan.attached = false;
    assert_eq!(scan_primary(&rescan, true, false), (ScanVerb::Stop, false), "nothing to stop once detached");

    initial.scan_panel = false;
    assert_eq!(scan_primary(&initial, false, false), (ScanVerb::Scan, false));
  }

  /// The four labels are the main window's own scan verbs, so the overlay and
  /// the panel name the same action the same way.
  #[test]
  fn the_verbs_are_the_panels_own_labels() {
    assert_eq!(ScanVerb::Scan.label(), "Scan");
    assert_eq!(ScanVerb::Rescan.label(), "Rescan");
    assert_eq!(ScanVerb::Reset.label(), "Reset");
    assert_eq!(ScanVerb::Stop.label(), "Stop");
  }
}

/// The run control's own state, which has to be decided without a host answer
/// because the frame that draws the click is the last one a pause leaves room
/// for.  Pure over the two inputs, so it is exercised without the globals the
/// panel reads them through -- those belong to a loaded overlay, not a test.
#[cfg(test)]
mod pause_tests {
  use super::{pause_request_settled, run_caption, window_title, PAUSE_REQUEST_GRACE};

  /// The three captions are distinct, and each names the state that produced
  /// it: a frame must never say "running" while the fact below it says paused.
  #[test]
  fn the_caption_names_the_state_it_shows() {
    assert_eq!(run_caption(true, false), "threads parked");
    assert_eq!(run_caption(true, true), "threads parked");
    assert_eq!(run_caption(false, true), "freeze requested");
    assert_eq!(run_caption(false, false), "threads running");
  }

  /// The title carries the run state, and the id after `##` -- the part ImGui
  /// keys the window on -- is the same in both, so a flip is not a new window.
  #[test]
  fn the_title_carries_the_run_state_without_moving_its_id() {
    assert_eq!(window_title(true), "Muramasa [paused]##overlay");
    assert_eq!(window_title(false), "Muramasa##overlay");
    assert_eq!(window_title(true).split("##").nth(1), Some("overlay"));
    assert_eq!(window_title(false).split("##").nth(1), Some("overlay"));
  }

  /// A request is held while it could still be landing, and dropped only once
  /// the host confirms the pause or gives up on it.  The two ways it settles
  /// are independent: a confirmation settles immediately, and silence settles
  /// at the deadline.
  #[test]
  fn a_pause_request_settles_on_confirmation_or_timeout() {
    use std::time::Duration;
    assert!(pause_request_settled(true, None), "a confirmed pause is answered however long it took");
    assert!(pause_request_settled(true, Some(Duration::ZERO)));
    assert!(pause_request_settled(false, None), "an unset clock cannot hold a request open, so it drops");
    assert!(!pause_request_settled(false, Some(PAUSE_REQUEST_GRACE / 2)), "a request inside the grace period is still in flight");
    assert!(pause_request_settled(false, Some(PAUSE_REQUEST_GRACE)), "the grace period bounds how long silence is trusted");
    assert!(pause_request_settled(false, Some(PAUSE_REQUEST_GRACE * 2)));
  }
}
