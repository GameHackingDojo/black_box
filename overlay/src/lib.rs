//! overlay — the injected in-process GUI.
//!
//! Built as a cdylib (.so / .dll / .dylib), exactly like `probe`: the injector
//! maps it into the target process and a constructor brings it up.  Unlike
//! `probe`, which only relays signals and memory, this crate *draws*.  It owns
//! the Dear ImGui context, the render-backend hook, and the per-frame input
//! plumbing; it renders the scroll-list entries the host publishes in shared
//! memory and writes back the entries the user toggles.
//!
//! Split of responsibility:
//!
//! * `overlay` (here) — everything that has to run *inside* the target: the
//!   render hook, the ImGui context, and the shared-memory protocol.
//! * `Muramasa` — the control surface: which entries exist, whether the
//!   overlay is enabled, and the fallback UI when there is no overlay.
//!
//! The two halves talk only through `shm_abi::OverlayState`, so neither needs
//! to know anything about the other's internals.
//!
//! ## Why the state lives in shared memory rather than in a channel
//!
//! The host and the target are separate processes with no shared address
//! space and no guarantee that a kernel message queue is serviced often
//! enough.  The `SharedMem` region is already mapped in both, is already the
//! single source of truth for every other host/probe protocol in this
//! workspace, and is read on the render thread where a syscall would show up
//! as a frame-time spike.  One `Acquire` load of a generation counter per
//! frame is the whole cost of staying in sync.
//!
//! ## Render backends
//!
//! Feature-gated: `opengl` (GLX/WGL), `vulkan`/`vulkan-native` (Vulkan/DXVK
//! present hooks or native GOT/IAT), and `d3d` (Windows DXGI vtable
//! interception). Exactly one active backend drives the frame path.
//!
//! There is no platform layer here (no winit, no window of our own): the
//! overlay draws into the target's framebuffer and queries the target's window
//! for size and pointer state.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use shm_abi::{OverlayCmd, OverlayEntry, OverlayState, OVERLAY_CMD_RING, OVERLAY_CMD_TEXT_LEN, OVERLAY_DISASM_ROWS, OVERLAY_MAX_ENTRIES, OVERLAY_SCAN_ENUM_LEN};

/// Latch set by the host once the shared-memory region is mapped and the
/// overlay has been asked for.  Read by the constructor and by every frame, so
/// it is a plain relaxed atomic rather than anything stronger.
pub static ENABLED: AtomicBool = AtomicBool::new(false);

/// Frames this image is executing right now, published for the injector to read.
///
/// This exists because the teardown path has a question that an address cannot
/// answer.  Before calling in, the injector has to know that no thread is holding
/// the overlay's locks -- but a frame spends most of its time inside the GL driver
/// and Xlib, whose code lives outside this image, so a thread that is unmistakably
/// mid-frame very often has an instruction pointer nowhere near the overlay while
/// still holding every lock the teardown needs.  Asking such a thread to run the
/// teardown is a self-deadlock, and it looks from the outside like an overlay that
/// simply stopped responding to a detach.  Only the overlay can say "a frame is
/// running", and the answer has to be about the call rather than about where the
/// program counter happens to be sitting inside it.
///
/// A count rather than a flag because a correct `bool` would have to be
/// thread-local, and this image cannot have one: its `PT_TLS` segment is made
/// addressable by hand, and a `thread_local!` reaching `__tls_get_addr` is the one
/// thing that whole arrangement exists to avoid.  A count in shared memory is
/// pessimistic when it has to be and never wrong, which is the right way round for
/// this particular question.
///
/// Read with `process_vm_readv` rather than called, so polling it does not itself
/// need a hijacked thread and a stack.
#[unsafe(no_mangle)]
pub static MURAMASA_OVERLAY_INFLIGHT: AtomicU32 = AtomicU32::new(0);

/// The window in which a frame holds the overlay's locks.
///
/// Exists so [`MURAMASA_OVERLAY_INFLIGHT`] counts for as long as the locks are
/// actually taken, rather than for as long as some caller remembered to hold the
/// guard: the whole point of the count is to be a claim about lock ownership made
/// by the thread that does the locking, and a claim that depends on remembering is
/// not one.
pub struct Inflight(());

impl Inflight {
  /// Count this frame, and hand back the guard that will un-count it.
  pub fn enter() -> Self {
    MURAMASA_OVERLAY_INFLIGHT.fetch_add(1, Ordering::AcqRel);
    Self(())
  }
}

impl Drop for Inflight {
  fn drop(&mut self) {
    MURAMASA_OVERLAY_INFLIGHT.fetch_sub(1, Ordering::AcqRel);
  }
}

/// Byte offset of the overlay's half of the shared-memory region.
///
/// The injector adds this to the region base when calling the exported entry
/// point, so the overlay is handed a pointer to the few kilobytes it actually
/// uses rather than to the whole multi-megabyte record -- which it must never
/// copy, and which it has no business being able to name.
pub const REGION_OFFSET: usize = core::mem::offset_of!(shm_abi::SharedMem, overlay);

/// Start the overlay against the entry table the injector handed us.
///
/// The thin seam between [`ctor`], which knows about loaders and threads, and
/// [`start`], which knows about context and shared memory.
pub fn overlay_start(state: &'static OverlayState) -> bool {
  start(Some(state))
}

/// Tear down and forget the region.
pub fn overlay_stop() {
  stop()
}

/// True once [`render::init`] has produced a live ImGui context, so the
/// detach path knows whether there is anything to tear down.
static CONTEXT_LIVE: AtomicBool = AtomicBool::new(false);

/// Whether an entry's checkbox may be toggled from the overlay.
///
/// Separate from the per-entry `active` flag on purpose: `enabled` is the
/// host's decision about whether an entry is *allowed* to be touched right
/// now (an entry mid-write, or one whose backing memory went away), whereas
/// `active` is the value the checkbox shows.  A greyed-out checkbox that
/// still reads its current value tells the user "this is on, and something
/// else owns it right now", which a silently-ignored click does not.
fn editable(entry: &OverlayEntry) -> bool {
  entry.enabled.load(Ordering::Acquire)
}

/// The overlay's view of one entry, decoded out of shared memory.
///
/// Decoding happens once per refresh rather than once per widget: the label
/// bytes are UTF-8 that we do not own, so they must be validated before any
/// GUI toolkit is handed a `&str` pointing at them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
  /// The host's slot number for this row, which is what a toggle or a value
  /// write must name.  Not the row's index in [`read_rows`]' output: a slot the
  /// host left unfilled is dropped from the list, so a row index would shift
  /// and silently address the wrong entry.
  pub slot: usize,
  pub name: String,
  /// The entry's address line, empty for entries that have none.
  pub desc: String,
  /// The entry's value type, empty when the host hides the type label.
  pub typ: String,
  /// The entry's current value, empty when it has none to show.
  pub value: String,
  pub active: bool,
  pub enabled: bool,
  /// Whether the overlay may write this entry's value.
  pub writable: bool,
}

/// Borrow a fixed-width byte field as UTF-8, stopping at the first NUL.
///
/// Shared memory is a fixed-width record, so the writer pads with zeros; a
/// `&str` over the whole field would run off the end of the padding into the
/// next entry's bytes.
fn field(bytes: &[u8]) -> &str {
  let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
  core::str::from_utf8(&bytes[..end]).unwrap_or("")
}

/// Read the published entry table out of a shared-memory region.
///
/// Returns the rows in slot order.  Slots the host has not filled read as
/// empty names and are dropped, so a shrinking list needs no separate count
/// handshake beyond `OverlayState::used`.
pub fn read_rows(state: &OverlayState) -> Vec<Row> {
  let count = (state.used.load(Ordering::Acquire) as usize).min(OVERLAY_MAX_ENTRIES);
  let mut rows = Vec::with_capacity(count);
  for i in 0..count {
    let entry = &state.entries[i];
    let name = field(&entry.name);
    if name.is_empty() {
      // An unfilled slot inside `count`.  Skipping keeps the list from
      // growing holes as the host recycles slots for shorter names.
      continue;
    }
    rows.push(Row {
      slot: i,
      name: name.to_string(),
      desc: field(&entry.desc).to_string(),
      typ: field(&entry.typ).to_string(),
      value: field(&entry.value).to_string(),
      active: entry.active.load(Ordering::Acquire),
      enabled: editable(entry),
      writable: entry.writable.load(Ordering::Acquire),
    });
  }
  rows
}

/// File a toggle the user made in the overlay.
///
/// `idx` is the slot the host owns, not the row's index in [`read_rows`]
/// output: a skipped slot would shift a row index and silently toggle the
/// wrong entry.
///
/// Refuses when a previous request on this slot is still unacknowledged.  That
/// is the whole point of the `req_seq`/`ack_seq` handshake: a second click
/// arriving before the host has taken the first is not dropped, it is left for
/// the user to click again once the list has caught up -- which is what a
/// checkbox does anyway.  Overwriting instead would let a fast double-click
/// leave the host believing in a toggle the user has already changed their mind
/// about.
pub fn request_toggle(state: &OverlayState, idx: usize, active: bool) -> Result<(), &'static str> {
  let count = state.used.load(Ordering::Acquire) as usize;
  if idx >= count.min(OVERLAY_MAX_ENTRIES) {
    return Err("overlay slot out of range");
  }
  let entry = &state.entries[idx];
  if !editable(entry) {
    return Err("overlay slot not editable");
  }
  if entry.req_seq.load(Ordering::Acquire) != entry.ack_seq.load(Ordering::Acquire) {
    return Err("overlay slot request already pending");
  }
  entry.req_active.store(active, Ordering::Release);
  entry.req_seq.fetch_add(1, Ordering::AcqRel);
  Ok(())
}

/// One disassembly line as the host published it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisasmLine {
  pub addr: u64,
  /// Marks the instruction the debugger is sitting on.
  pub current: bool,
  pub text: String,
}

/// The host's telemetry snapshot, decoded out of shared memory.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Telemetry {
  pub attached: bool,
  pub paused: bool,
  pub status: String,
  pub scan_state: u32,
  /// The panel's current comparison, as a `ScanType` id.
  pub scan_kind: u32,
  /// The panel's current value type, as a `VType` repr.
  pub scan_vtype: u32,
  /// The panel is in its initial phase, so its next scan is a new scan.
  pub scan_initial: bool,
  /// Progress in `0.0..=1.0`.
  pub progress: f64,
  pub results: u64,
  /// The operand the scan panel currently holds.
  pub scan_value: String,
  pub disasm: Vec<DisasmLine>,
  /// A scanner panel exists.
  pub scan_panel: bool,
  /// Comparison ids a numeric scan offers in the panel's current phase.
  pub scan_types_numeric: u32,
  /// The same mask for a byte-array or string scan.
  pub scan_types_aob: u32,
  /// Comparisons that take an operand.
  pub scan_needs_value: u32,
  /// Comparisons that take a second operand.
  pub scan_needs_value2: u32,
  /// Value types the picker offers.
  pub scan_vtypes: u32,
  /// The subset of `scan_vtypes` that scans as bytes.
  pub scan_byte_types: u32,
  /// Display name per comparison id, indexed by `ScanType::to_u32()`.
  pub scan_type_names: [String; OVERLAY_SCAN_ENUM_LEN],
  /// Display name per value-type repr, indexed by the repr.
  pub scan_vtype_names: [String; OVERLAY_SCAN_ENUM_LEN],
}

/// Read the telemetry snapshot out of a shared-memory region.
///
/// The reader is the `seq` counter's other half: callers reach this only after
/// observing a new `seq`, which is what [`model`] arranges.  Decoding the same
/// bytes twice is harmless -- the strings are re-validated on the way out -- so
/// nothing here depends on being called exactly once per publish.
pub fn read_telemetry(state: &OverlayState) -> Telemetry {
  let t = &state.telemetry;
  let count = (t.disasm_count as usize).min(OVERLAY_DISASM_ROWS);
  let mut disasm = Vec::with_capacity(count);
  for i in 0..count {
    let d = &t.disasm[i];
    disasm.push(DisasmLine { addr: u64::from(d.addr_lo) | (u64::from(d.addr_hi) << 32), current: d.current != 0, text: field(&d.text).to_string() });
  }
  Telemetry {
    attached: t.attached != 0,
    paused: t.paused != 0,
    status: field(&t.status).to_string(),
    scan_state: t.scan_state,
    scan_kind: t.scan_kind,
    scan_vtype: t.scan_vtype,
    scan_initial: t.scan_initial != 0,
    progress: f64::from(t.scan_progress) / 1000.0,
    results: u64::from(t.scan_results_lo) | (u64::from(t.scan_results_hi) << 32),
    scan_value: field(&t.scan_value).to_string(),
    disasm,
    scan_panel: t.scan_panel != 0,
    scan_types_numeric: t.scan_types_numeric,
    scan_types_aob: t.scan_types_aob,
    scan_needs_value: t.scan_needs_value,
    scan_needs_value2: t.scan_needs_value2,
    scan_vtypes: t.scan_vtypes,
    scan_byte_types: t.scan_byte_types,
    scan_type_names: core::array::from_fn(|i| field(&t.scan_type_names[i]).to_string()),
    scan_vtype_names: core::array::from_fn(|i| field(&t.scan_vtype_names[i]).to_string()),
  }
}

/// Whether the host currently wants the overlay on screen.
pub fn is_shown(state: &OverlayState) -> bool {
  state.shown.load(Ordering::Acquire)
}

/// The overlay's look, resolved out of the host's two raw fields.
///
/// Resolved rather than raw because each field's "nothing published yet" value
/// means a specific, different thing -- an unset opacity is fully opaque, an
/// unknown theme is the default dark -- and a caller that read the raw pair
/// would have to remember both, and would eventually read them the other way
/// round.  The theme id is defaulted here rather than clamped by the host on
/// the way in: the palettes are this build's, so this build is the half that
/// knows which ids it has heard of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Appearance {
  /// One of `shm_abi::OVERLAY_THEME_*`, already within this build's list.
  pub theme: u32,
  /// Panel opacity in per-mille of fully opaque, within
  /// `OVERLAY_OPACITY_MIN..=OVERLAY_OPACITY_DEFAULT`.
  pub opacity_permille: u32,
  /// Whether this frame draws the pointer.
  pub draw_cursor: bool,
  /// One of `shm_abi::OVERLAY_CURSOR_*`, already within this build's list.
  pub cursor_style: u32,
}

impl Default for Appearance {
  fn default() -> Self {
    Self {
      theme: shm_abi::OVERLAY_THEME_DARK,
      opacity_permille: shm_abi::OVERLAY_OPACITY_DEFAULT,
      draw_cursor: true,
      cursor_style: shm_abi::OVERLAY_CURSOR_ARROW,
    }
  }
}

impl Appearance {
  /// Decode what the host published into the values the frame draws with.
  pub fn from_state(state: &OverlayState) -> Self {
    let theme = state.theme.load(Ordering::Acquire);
    let opacity = state.opacity_permille.load(Ordering::Acquire);
    let cursor = state.cursor_style.load(Ordering::Acquire);
    let draw = state.draw_cursor.load(Ordering::Acquire);
    Self {
      theme: if theme < shm_abi::OVERLAY_THEME_COUNT { theme } else { shm_abi::OVERLAY_THEME_DARK },
      opacity_permille: match opacity {
        shm_abi::OVERLAY_OPACITY_UNSET => shm_abi::OVERLAY_OPACITY_DEFAULT,
        v => v.clamp(shm_abi::OVERLAY_OPACITY_MIN, shm_abi::OVERLAY_OPACITY_DEFAULT),
      },
      // Only an explicit "off" turns the pointer off; "unset" and any value a
      // future host invents both draw it, so a half-configured region shows
      // something the user can aim with.
      draw_cursor: draw != shm_abi::OVERLAY_CURSOR_DRAW_OFF,
      cursor_style: if cursor < shm_abi::OVERLAY_CURSOR_COUNT { cursor } else { shm_abi::OVERLAY_CURSOR_ARROW },
    }
  }
}

/// File one command for the host to act on.
///
/// Refuses when the ring is full rather than blocking: this runs inside the
/// target's present, and a dropped button press is a better outcome than a
/// stalled frame the user cannot explain.
pub fn file_command(state: &OverlayState, cmd: &OverlayCmd) -> Result<(), &'static str> {
  let prod = state.cmd_prod.load(Ordering::Relaxed);
  let cons = state.cmd_cons.load(Ordering::Acquire);
  if prod.wrapping_sub(cons) >= OVERLAY_CMD_RING as u32 {
    return Err("overlay command ring full");
  }
  let slot = (prod as usize) % OVERLAY_CMD_RING;
  // SAFETY: the ring is single-producer (this thread, inside the present hook)
  // and single-consumer (the host's sync tick, in another process).  The slot at
  // `prod % RING` is not in the consumer's live range `[cons, prod)`, so nothing
  // else reads or writes those bytes, and `prod` is only published afterwards
  // with a `Release` store -- which is what orders these plain writes ahead of
  // the counter the consumer waits on.
  unsafe {
    core::ptr::write(state.cmds.as_ptr().add(slot).cast_mut(), *cmd);
  }
  state.cmd_prod.store(prod.wrapping_add(1), Ordering::Release);
  Ok(())
}

/// Copy `src` into a fixed-width, NUL-padded payload field, clipped to fit.
///
/// The mirror of the host's `put_field`/`clip` pair, on the overlay's side of a
/// command.  Clipping lands on a codepoint boundary because the host decodes
/// these bytes as UTF-8, and a split codepoint reads as an empty field rather
/// than a shortened one.
pub fn put_command_text(dst: &mut [u8; OVERLAY_CMD_TEXT_LEN], src: &str) {
  dst.fill(0);
  let cap = dst.len() - 1;
  let bytes = src.as_bytes();
  let n = if bytes.len() <= cap { bytes.len() } else { src.get(..src.floor_char_boundary(cap)).map(str::len).unwrap_or(0) };
  dst[..n].copy_from_slice(&bytes[..n]);
}

/// Bring the overlay up inside the target process.
///
/// Called from the shared-memory constructor once `SHM` resolves, so this only
/// has to look at the region and decide whether to build a context.  Returns
/// whether a context exists afterwards, which is false when no render backend
/// is compiled in — the logic half still works and the host can fall back to
/// its own UI.
pub fn start(shm: Option<&'static OverlayState>) -> bool {
  ENABLED.store(true, Ordering::Release);
  let Some(state) = shm else {
    // Nothing to publish into, and nothing to draw from.  Reporting false
    // leaves the host free to say "no overlay" rather than leaving a blank
    // window on screen that the user cannot dismiss.
    return false;
  };
  render::attach(state);
  let live = render::init();
  CONTEXT_LIVE.store(live, Ordering::Release);
  // Publish visibility only once there is a context to show: a visible flag
  // with nothing drawn reads to the host as a hung overlay rather than an
  // absent one.
  if live {
    state.visible.store(true, Ordering::Release);
  }
  live
}

/// Tear the overlay down: hide the window, drop the context, unhook the
/// backend.
///
/// Called on detach and on shutdown.  Every step is idempotent, because the
/// detach path can race the injected library's own constructor teardown and a
/// double `shutdown` on an ImGui context is a use-after-free.
pub fn stop() {
  ENABLED.store(false, Ordering::Release);
  render::detach();
  if CONTEXT_LIVE.swap(false, Ordering::AcqRel) {
    render::shutdown();
  }
}

/// Tear the overlay down inside the target.
///
/// Exported for the injector to call directly, for the same reason
/// [`muramasa_overlay_entry`] is: under manual mapping no library constructor
/// runs, so there is nothing else that could be told when the overlay is no
/// longer wanted.
///
/// Returns 0.  There is deliberately nothing to report: the region is the
/// injector's to unmap, and it unmaps it either way, so a failure here would
/// only ever be a failure the caller has already committed to.
///
/// # Safety
///
/// Only call this while the overlay was started by a matching
/// [`muramasa_overlay_entry`] against the same live region.  Calling it with no
/// overlay up is harmless (everything is idempotent); calling it after the
/// injector has unmapped the region is not, because the overlay still holds a
/// pointer into it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn muramasa_overlay_stop() -> i32 {
  ctor::stop();
  0
}

/// Drive one frame manually, with no target behind it.
///
/// A null drawable means the backend's size query cannot answer, so the logic
/// half runs — refresh, build, throw the draw data away — and the GPU half does
/// not.  That is enough to exercise the shared-memory protocol from outside the
/// process; it is not enough to put pixels on a screen, and does not pretend to
/// be.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn muramasa_overlay_frame() {
  // Counted here as well as in the present hook, because this is a second way into
  // the same code and the count is a claim about lock ownership.  A claim that only
  // holds for the entry point someone remembered to instrument is not one.
  let _inflight = Inflight::enter();
  render::frame(core::ptr::null_mut(), 0);
}

/// Render-backend hook.
///
/// Split out so the protocol half above stays buildable and testable without a
/// GPU, a window system, or an ImGui context.  The signatures here are the ones
/// [`crate::start`] and [`crate::stop`] use; whether anything is behind them is a
/// compile-time question, and with no backend feature it is the honest no-op: no
/// context, no frames, and [`crate::start`] reports the overlay as unavailable
/// instead of the process quietly rendering nothing.
pub mod render {
  use std::ffi::c_void;

  /// Point the overlay at its shared-memory region.
  ///
  /// Backend-independent: the region and the row cache are what every renderer
  /// starts from, so they are attached whether or not one is compiled in.
  pub fn attach(state: &'static crate::OverlayState) {
    super::model::attach(state);
  }

  /// Drop the cached rows and forget the region.
  pub fn detach() {
    super::model::detach();
  }

  /// Build the ImGui context and mark the overlay as able to draw.
  ///
  /// Returns false when no backend is compiled in, or when there is no present
  /// hook to receive frames.  The caller must not render in that case, but the
  /// shared memory protocol still works, so the host can report the reason
  /// instead of the overlay silently eating frames.
  pub fn init() -> bool {
    #[cfg(feature = "opengl")]
    {
      super::backend::install()
    }
    #[cfg(all(any(feature = "vulkan", feature = "vulkan-native"), not(feature = "opengl")))]
    {
      true
    }
    #[cfg(all(feature = "d3d", windows, not(feature = "opengl"), not(any(feature = "vulkan", feature = "vulkan-native"))))]
    {
      super::dx::install()
    }
    // Metal's hook is installed here rather than by the injector -- there is no
    // import slot or vtable an injector could reach -- so `install` can fail for
    // a reason that has nothing to do with the injection itself.
    #[cfg(all(
      feature = "metal",
      target_os = "macos",
      not(feature = "opengl"),
      not(any(feature = "vulkan", feature = "vulkan-native")),
      not(all(feature = "d3d", windows))
    ))]
    {
      super::metal::install()
    }
    #[cfg(not(any(
      feature = "opengl",
      feature = "vulkan",
      feature = "vulkan-native",
      all(feature = "d3d", windows),
      all(feature = "metal", target_os = "macos")
    )))]
    false
  }

  /// Stop drawing.
  ///
  /// The present redirect itself is the injector's to undo — see
  /// [`super::backend`]'s module docs for why — so this only has to make the
  /// overlay go quiet.
  pub fn shutdown() {
    // The input connection goes first: it can be holding a pointer and keyboard
    // grab, and the target's own event loop is the thing being held back.  It is
    // released here rather than in each backend because this is the one teardown
    // every backend shares, and a backend that forgets is a target left unable to
    // take a click -- the GL path did forget, and a second injection then could
    // not take the grab its first version had left behind.
    #[cfg(all(unix, not(target_os = "macos"), any(feature = "opengl", feature = "vulkan", feature = "vulkan-native")))]
    super::input::shutdown();
    #[cfg(feature = "opengl")]
    super::backend::remove();
    #[cfg(any(feature = "vulkan", feature = "vulkan-native"))]
    super::vk::shutdown();
    #[cfg(all(feature = "d3d", windows))]
    super::dx::shutdown();
    #[cfg(all(feature = "metal", target_os = "macos"))]
    super::metal::shutdown();
  }

  /// One frame: refresh from shared memory, build the windows, submit.
  ///
  /// `display` and `drawable` are the target's GLX handles, needed for the
  /// drawable size and the pointer position.  Both null is the honest "no target"
  /// case, which draws nothing.
  pub fn frame(display: *mut c_void, drawable: usize) {
    #[cfg(feature = "opengl")]
    super::backend::frame(display, drawable);
    #[cfg(not(feature = "opengl"))]
    let _ = (display, drawable);
  }
}

/// Backend-independent shared state: the region and the row cache.
pub(crate) mod model;

/// Win32 window/pointer queries shared by the Windows backends.
#[cfg(all(windows, any(feature = "opengl", feature = "d3d")))]
mod win32;

/// Shared stderr diagnostics.
///
/// Used by the Vulkan and D3D backends; the OpenGL build leaves it dead code,
/// so the allow below keeps feature-specific builds warning-free.
#[allow(dead_code)]
mod diag;

/// The Direct3D backend: DXGI swapchain interception.
#[cfg(all(feature = "d3d", windows))]
mod dx;

/// The Metal backend: an ObjC method swizzle on
/// `-[MTLCommandBuffer presentDrawable:]`, installed by the overlay itself
/// because there is no import slot or vtable an injector could reach first.
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;

/// The image's own libc primitives are the single owner `image_libc`; its
/// `#[no_mangle]` definitions link into this cdylib and keep cross-architecture
/// import resolution from rebasing a host ifunc onto the target's libc.
use image_libc as _;

/// The Wine/Proton thunk hooks: present, acquire and swapchain creation.
mod wine;

/// The Vulkan/DXVK render backend, bound to the target's live device.
#[cfg(any(feature = "vulkan", feature = "vulkan-native"))]
mod vk;

/// Pointer and keyboard input for a target on X11.
///
/// The Vulkan path has always needed it: the present thunk it hooks carries no
/// window system at all.  The OpenGL path needs it now too, and for the same
/// reason in a different dress -- it *is* handed the target's own `Display *`,
/// but a pointer query on that connection from inside the present deadlocks on
/// Wine (the app thread waits on a reply only `winex11`'s driver thread can
/// deliver, and that thread is waiting on this present).  So the GL path takes
/// size from the drawable and pointer through here, on the overlay's own drained
/// connection.  Gated to Unix because it reaches X11 through `dlsym`, which is
/// how the Wine-side loads find libX11 in the target.
#[cfg(all(unix, not(target_os = "macos"), any(feature = "vulkan", feature = "vulkan-native", feature = "opengl")))]
mod input;

/// Native Vulkan hooks (Linux GOT / Windows IAT), with the real Vulkan
/// signatures.
#[cfg(feature = "vulkan-native")]
mod native_vk;

#[cfg(feature = "opengl")]
mod backend;

#[cfg(test)]
mod tests {
  use super::*;
  use shm_abi::{OverlayEntry, OverlayState, OVERLAY_DESC_LEN, OVERLAY_NAME_LEN, OVERLAY_TYPE_LEN, OVERLAY_VALUE_LEN};
  use std::sync::atomic::{AtomicBool, AtomicU32};

  fn entry(name: &str, desc: &str, active: bool, enabled: bool) -> OverlayEntry {
    let mut e = OverlayEntry {
      active: AtomicBool::new(active),
      enabled: AtomicBool::new(enabled),
      req_active: AtomicBool::new(false),
      writable: AtomicBool::new(true),
      req_seq: AtomicU32::new(0),
      ack_seq: AtomicU32::new(0),
      name: [0; OVERLAY_NAME_LEN],
      desc: [0; OVERLAY_DESC_LEN],
      typ: [0; OVERLAY_TYPE_LEN],
      value: [0; OVERLAY_VALUE_LEN],
    };
    e.name[..name.len()].copy_from_slice(name.as_bytes());
    e.desc[..desc.len()].copy_from_slice(desc.as_bytes());
    e
  }

  /// An entry the host publishes with its value type and value filled in.
  fn entry_value(name: &str, typ: &str, value: &str) -> OverlayEntry {
    let mut e = entry(name, "", true, true);
    e.typ[..typ.len()].copy_from_slice(typ.as_bytes());
    e.value[..value.len()].copy_from_slice(value.as_bytes());
    e
  }

  fn state(entries: Vec<OverlayEntry>) -> OverlayState {
    let mut s: OverlayState = unsafe { core::mem::zeroed() };
    s.used.store(entries.len() as u32, Ordering::Release);
    for (i, e) in entries.into_iter().enumerate() {
      s.entries[i] = e;
    }
    s
  }

  /// A region no host has published an appearance to draws as the default:
  /// dark, fully opaque.  Both fields read as zero here, and zero means
  /// something specific for each -- an opaque panel, not an invisible one, and
  /// the default theme rather than whatever theme zero happens to name.
  #[test]
  fn an_unpublished_appearance_is_dark_and_fully_opaque() {
    let s = state(vec![]);
    let a = Appearance::from_state(&s);
    assert_eq!(a.theme, shm_abi::OVERLAY_THEME_DARK);
    assert_eq!(a.opacity_permille, shm_abi::OVERLAY_OPACITY_DEFAULT);
    // A region no host has configured must still draw the pointer: under a
    // rootless Xwayland a target that hides its own cursor leaves nothing to
    // aim with, so the safe default is the one that shows something.
    assert!(a.draw_cursor);
    assert_eq!(a.cursor_style, shm_abi::OVERLAY_CURSOR_ARROW);
  }

  /// The cursor takes the same "newer host, older overlay" answer as the theme,
  /// and for the same reason: the shapes are this build's, so this build is the
  /// half that decides what an id it has never heard of looks like.
  #[test]
  fn an_unknown_cursor_style_is_drawn_as_the_arrow() {
    let mut s = state(vec![]);
    s.cursor_style.store(shm_abi::OVERLAY_CURSOR_COUNT + 7, Ordering::Release);
    let a = Appearance::from_state(&s);
    assert_eq!(a.cursor_style, shm_abi::OVERLAY_CURSOR_ARROW);
  }

  /// Every published id must survive the round trip, or the picker would show
  /// one shape while the overlay drew another.
  #[test]
  fn every_published_cursor_id_resolves_to_itself() {
    for id in 0..shm_abi::OVERLAY_CURSOR_COUNT {
      let mut s = state(vec![]);
      s.cursor_style.store(id, Ordering::Release);
      assert_eq!(Appearance::from_state(&s).cursor_style, id, "cursor id {id} did not survive");
    }
  }

  /// Only an explicit off turns the pointer off.  A region no host has written
  /// reads as "unset", and a value a future host invents reads as anything but
  /// off -- both must draw, because the failure mode of guessing wrong is an
  /// overlay with nothing to aim with.
  #[test]
  fn the_pointer_is_drawn_unless_a_host_explicitly_turned_it_off() {
    let mut s = state(vec![]);
    assert!(Appearance::from_state(&s).draw_cursor, "unset must draw");

    s.draw_cursor.store(shm_abi::OVERLAY_CURSOR_DRAW_ON, Ordering::Release);
    assert!(Appearance::from_state(&s).draw_cursor);

    s.draw_cursor.store(shm_abi::OVERLAY_CURSOR_DRAW_OFF, Ordering::Release);
    assert!(!Appearance::from_state(&s).draw_cursor, "explicit off must not draw");

    s.draw_cursor.store(shm_abi::OVERLAY_CURSOR_DRAW_OFF + 9, Ordering::Release);
    assert!(Appearance::from_state(&s).draw_cursor, "an unknown state must draw");
  }

  /// A host newer than this build can publish a theme this build has never
  /// heard of and an opacity below the readability floor.  Both are answered
  /// here, where the palettes live, rather than by the host: it cannot know
  /// which ids this build recognises, and an id the host guessed at must not
  /// end up as a panel the user cannot find on screen.
  #[test]
  fn an_unknown_theme_and_an_out_of_range_opacity_are_resolved_here() {
    let mut s = state(vec![]);
    s.theme.store(shm_abi::OVERLAY_THEME_COUNT + 3, Ordering::Release);
    s.opacity_permille.store(1, Ordering::Release);
    let a = Appearance::from_state(&s);
    assert_eq!(a.theme, shm_abi::OVERLAY_THEME_DARK);
    assert_eq!(a.opacity_permille, shm_abi::OVERLAY_OPACITY_MIN);
  }

  /// A name written at full width leaves no NUL to stop at, so the decoder
  /// has to use the field length rather than trusting a terminator.
  #[test]
  fn a_full_width_name_does_not_run_into_the_next_entry() {
    let long = "n".repeat(OVERLAY_NAME_LEN);
    let s = state(vec![entry(&long, "", false, true), entry("second", "", true, true)]);
    let rows = read_rows(&s);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].name, long);
    assert_eq!(rows[1].name, "second");
  }

  /// A slot the host has not filled reads as an empty name.  Showing it would
  /// put a nameless checkbox in the list -- and, because the row index then no
  /// longer equals the slot, a toggle filed against the row index would land on
  /// whatever entry sat after the hole.  The `slot` on each row is what stops
  /// that.
  #[test]
  fn an_unfilled_slot_is_not_a_row_and_rows_keep_their_slot() {
    let blank = OverlayEntry {
      active: AtomicBool::new(false),
      enabled: AtomicBool::new(true),
      req_active: AtomicBool::new(false),
      writable: AtomicBool::new(false),
      req_seq: AtomicU32::new(0),
      ack_seq: AtomicU32::new(0),
      name: [0; OVERLAY_NAME_LEN],
      desc: [0; OVERLAY_DESC_LEN],
      typ: [0; OVERLAY_TYPE_LEN],
      value: [0; OVERLAY_VALUE_LEN],
    };
    let s = state(vec![entry("first", "", true, true), blank, entry("third", "", true, true)]);
    let rows = read_rows(&s);
    assert_eq!(rows.len(), 2);
    assert_eq!(rows[0].name, "first");
    assert_eq!(rows[1].name, "third");
    assert_eq!(rows[0].slot, 0);
    assert_eq!(rows[1].slot, 2, "a dropped slot must not shift the rows after it");
  }

  /// The value type and value travel with the row, so the overlay can show what
  /// the host's list shows and offer it for editing.
  #[test]
  fn a_row_carries_its_type_value_and_writability() {
    let s = state(vec![entry_value("money 1", "32-bit", "42")]);
    let rows = read_rows(&s);
    assert_eq!(rows[0].typ, "32-bit");
    assert_eq!(rows[0].value, "42");
    assert!(rows[0].writable);

    // A script is toggleable but has no value to write, and its slot must say
    // so rather than letting an edit box open onto nothing.
    let mut script = entry("infinite money", "", false, true);
    script.typ[..6].copy_from_slice(b"script");
    script.writable.store(false, Ordering::Release);
    let s = state(vec![script]);
    let rows = read_rows(&s);
    assert_eq!(rows[0].typ, "script");
    assert_eq!(rows[0].value, "");
    assert!(!rows[0].writable);
    assert!(rows[0].enabled, "a script with no value is still toggleable");
  }

  /// The host owns the slot numbering; `used` is the only bound that matters,
  /// and a corrupt one must not walk off the array.
  #[test]
  fn a_count_past_the_array_reads_nothing() {
    let s = state(vec![]);
    s.used.store(OVERLAY_MAX_ENTRIES as u32 + 10, Ordering::Release);
    assert!(read_rows(&s).is_empty());
  }

  /// A toggle must land in the request slot, not in `active`, and must not
  /// touch an entry the host has marked uneditable -- that flag is how the
  /// host says "something else owns this one right now".
  #[test]
  fn a_toggle_is_requested_and_a_locked_entry_refuses() {
    let s = state(vec![entry("open", "desc", false, true), entry("locked", "d", true, false)]);
    assert_eq!(request_toggle(&s, 0, true), Ok(()));
    assert!(s.entries[0].req_active.load(Ordering::Acquire));
    assert_eq!(s.entries[0].req_seq.load(Ordering::Acquire), 1);
    assert!(
      !s.entries[0].active.load(Ordering::Acquire),
      "the overlay wrote the host's field instead of its own"
    );
    assert_eq!(request_toggle(&s, 1, false), Err("overlay slot not editable"));
  }

  /// A second click before the host has drained the first must be refused, so
  /// a double-click cannot leave the host acting on a toggle the user has
  /// already changed their mind about.
  #[test]
  fn a_second_toggle_before_the_first_is_acknowledged_is_refused() {
    let s = state(vec![entry("only", "", false, true)]);
    assert_eq!(request_toggle(&s, 0, true), Ok(()));
    assert_eq!(request_toggle(&s, 0, false), Err("overlay slot request already pending"));
    // The host drains it, and the next click is accepted again.
    s.entries[0].ack_seq.store(1, Ordering::Release);
    assert_eq!(request_toggle(&s, 0, false), Ok(()));
    assert_eq!(s.entries[0].req_seq.load(Ordering::Acquire), 2);
  }

  /// The overlay talks in slot numbers, and a slot past the published count is
  /// not the overlay's to write.
  #[test]
  fn a_slot_past_the_count_is_refused() {
    let s = state(vec![entry("only", "", false, true)]);
    assert_eq!(request_toggle(&s, 1, true), Err("overlay slot out of range"));
  }
}

pub mod ctor;

/// Thread-locals for an image the loader never registered.
///
/// Not optional and not a detail of the OpenGL backend: the whole image is
/// mapped by hand, so nothing in `std`, `core` or `parking_lot` can reach a TLS
/// block until [`tls`] supplies one.  See that module for why this is load-
/// bearing rather than defensive.
///
/// ELF-only.  The stub exists because a hand-mapped ELF object has no
/// `link_map` entry, so glibc gives its `thread_local!`s no DTV slot.  A
/// hand-mapped PE has the same problem with a different fix: the Windows
/// injector walks the image's PE TLS directory, allocates an index in the
/// target, publishes it at `AddressOfIndex`, and runs the image's TLS
/// callbacks (see `injector::os::windows::publish_tls_index`).  Nothing here
/// is needed on Windows, and the backend does not have to avoid
/// `thread_local!` there.
///
/// Not on macOS either, for the same reason as Windows and by the opposite
/// route: the overlay arrives through `dlopen`, so the loader registers the
/// image and its TLS normally and there is nothing to stub.  Gated out rather
/// than left compiled so a macOS build cannot carry a second, unused mapping
/// mechanism that only ELF's rules make correct.
#[cfg(all(unix, not(target_os = "macos")))]
pub mod tls;

#[cfg(all(unix, not(target_os = "macos")))]
pub use tls::MODULE_ID as TLS_MODULE_ID;

#[cfg(test)]
mod region_tests {
  use super::*;

  /// The injector computes `base + REGION_OFFSET`; a disagreement here would
  /// have the overlay reading the middle of `maps_table` as its entry table, so
  /// it is worth pinning against the same expression `shm_abi` asserts on.
  #[test]
  fn the_region_offset_is_the_one_the_abi_locks() {
    assert_eq!(REGION_OFFSET, core::mem::offset_of!(shm_abi::SharedMem, overlay));
  }

  /// The injector hands the overlay `base + REGION_OFFSET`, so that arithmetic
  /// has to stay inside the mapping and stay aligned -- otherwise the overlay
  /// reads whatever follows the region and faults inside the target.
  ///
  /// Pure pointer arithmetic on a byte buffer rather than a real `SharedMem`:
  /// the record is over a megabyte, and no test thread has room to hold one.
  #[test]
  fn the_offset_arithmetic_the_injector_uses_stays_inside_the_region() {
    let region_size = core::mem::size_of::<shm_abi::SharedMem>();
    let table_size = core::mem::size_of::<shm_abi::OverlayState>();
    let backing: Vec<u8> = vec![0; region_size];
    let base = backing.as_ptr() as usize;

    let entry = base + REGION_OFFSET;
    assert!(entry >= base, "the offset points before the region");
    assert!(
      entry + table_size <= base + region_size,
      "the entry table runs {} bytes past the end of the region",
      entry + table_size - (base + region_size)
    );
    // `AtomicBool`/`u32` fields need 4-byte alignment on both x86_64 and i686,
    // which is the whole reason the ABI asserts it.
    assert_eq!(entry % 4, 0, "the entry table is not 4-byte aligned");
  }
}

pub mod ui;

