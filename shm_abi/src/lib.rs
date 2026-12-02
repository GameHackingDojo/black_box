//! Shared-memory ABI between the debugger host (`dbg`), the injected probe
//! (`probe`) and the injector that maps the region into the target.  Single
//! source of truth for the `SharedMem` layout and every constant that crosses
//! the host/probe boundary, so a change here compiles-or-fails in all three
//! crates at once instead of silently drifting.

#![no_std]

use core::sync::atomic::{AtomicBool, AtomicU32};

pub const SHM_MAGIC: u32 = 0xB7AC_4B08;
/// Bumped when the `SharedMem` layout changes in a way an older peer cannot
/// read.
///
/// The last bump grew `OverlayState` by the injection recovery record.  That is
/// not a cosmetic version: the region's *size* changed with it, so a host that
/// adopted an older, smaller region and then touched the new tail would read
/// past the memfd's end.  `find_existing_probe_shm` matches this value exactly,
/// so an older resident probe is not adopted and a fresh one is injected
/// instead -- the one safe outcome, since the old region cannot hold the record
/// anyway.
///
/// The current bump does two things, both layout.  It appended the overlay's
/// appearance (panel opacity + colour theme) after the dismiss key, and it
/// removed `SharedMem::io_prot`: the probe now resolves the protection it
/// restores for a mprotect-write out of its own `/proc/self/maps` read, at
/// write time, so the word the host used to tell it was both unnecessary and
/// stale by the time it would have been read.  The first grows the region; the
/// second moves every field after it up by four bytes.  Either way an older
/// peer's offsets and its idea of where the region ends are both wrong, so it
/// is refused rather than read at offsets it would not recognise.
///
/// The current bump appends the overlay's entry counter (`OverlayState::entered`)
/// after the theme.  Only the region's size changes -- every existing offset is
/// untouched -- but it is still a version bump rather than a silent grow: a host
/// that injected the new field would otherwise read an old probe's region as
/// holding an entry count it never wrote, and a fresh probe must be injected for
/// the field to exist at all.
///
/// The current bump appends the two modifier masks the overlay's hotkeys are
/// bound with (`OverlayState::dismiss_mods`, `cursor_mods`) after the keysyms
/// they belong to, for the same reason: a new tail is a larger region, and an
/// older probe's region ends where the new field would begin.
///
/// The current bump appends the app-level hotkey table
/// (`OverlayState::hotkey_seq`, `hotkey_count`, `hotkeys`) after those masks.
/// It is a table rather than one more pair because the overlay is the global
/// hotkey source while it is injected: the host's own backend cannot see a key
/// the target's Xwayland is not handed, so every app-level row has to reach the
/// half that holds the keyboard.
///
/// The current bump widens `OverlayCmd` with the scan's second operand and
/// appends the scan picker's capability masks and name tables to the telemetry.
/// The command record grows, which moves every field behind the command ring,
/// and the telemetry tail is a larger region again; both are offsets an older
/// peer would read wrong.
///
/// The current bump replays synchronous fatal faults after restoring the saved
/// action, so the target's handler receives the original `si_code` and context
/// instead of an artificial `tgkill` re-raise.  An older peer re-raises with
/// `SI_TKILL` and wedges Wine's SEH handler, so exact-version adoption rejects
/// it and injects a fresh probe instead.
pub const INTERNAL_VERSION: u32 = 0x0001_002a;

// Bulk I/O channel sizing and opcodes.
pub const IO_BUF_SZ: usize = 0x100000; // 1 MiB per request chunk
pub const FPU_BUF_SZ: usize = 4096;
pub const MAPS_MAX: usize = 16384;
pub const MAPS_PATH_BUF: usize = 524288;
pub const MAPS_TABLE_WORDS: usize = MAPS_MAX * 8;
pub const MAPS_STATUS_OK: u32 = 2;
pub const MAPS_STATUS_TRUNCATED: u32 = 3;
pub const MAPS_STATUS_ERROR: u32 = 4;
// Coarse caller-dump depth for a service-thread fatal fault (`fault_stack`).
pub const FAULT_STACK_WORDS: usize = 16;
// Post-mortem fatal-dispatch ring (`SharedMem::fault_ring`): the probe's
// signal handler appends one entry per fatal-class signal (SEGV/BUS/ILL/FPE)
// at every dispatch decision (swallow / chain / record) before acting.  A
// power of two so the wrap uses a mask.
pub const FAULT_RING_CAP: usize = 8;
pub const DIAG_MSG_LEN: usize = 192;
pub const DIAG_RING_CAP: usize = 256;

#[repr(C)]
#[derive(Debug)]
pub struct ProbeDiagEntry {
  pub seq: AtomicU32,
  pub tid: u32,
  pub len: u32,
  pub msg: [u8; DIAG_MSG_LEN],
}

/// One fatal-class signal dispatch entry in `SharedMem::fault_ring`.  Every
/// field is 4 bytes so the array is dense and byte-identical on x86_64 and
/// i686 (same pattern as the other tail diagnostic regions).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FaultRingEntry {
  pub sig: u32,
  pub si_code: u32,
  /// Faulting `rip` (ucontext `eip` on i386).
  pub rip: u32,
  /// `si_addr` of the fault (0 when not applicable).
  pub addr: u32,
  pub tid: u32,
}
pub const IO_MAGIC: u32 = 0x1A2B_3C4D;
pub const IO_OP_READ: u32 = 1;
pub const IO_OP_WRITE: u32 = 2;
// Write that first lifts the target page(s) to writable in-target, copies,
// then restores them to the protections the kernel reports at that moment.
// The probe resolves those protections itself, out of its own `/proc/self/maps`
// read: the restore has to match the pages as they are now, and anything the
// host could have told it was already stale by the time it was used.  Lets
// read-only code/text pages be patched with no host-side syscall.
pub const IO_OP_MPROTECT_WRITE: u32 = 3;
// In-target private mmap/munmap (script `allocate`/`deallocate`): the probe
// performs the syscall in its own address space (identical to the target's),
// returns the base address in `alloc_addr` (u32 covers the whole user space
// of the 32-bit target) and 0 or errno in `io_code`.
pub const IO_OP_MMAP: u32 = 4;
pub const IO_OP_MUNMAP: u32 = 5;
// Terminate the whole target from *inside* it: the service thread calls
// `exit_group` in its own address space.  The Internal backend's only way to
// end the process without a host `kill`/`tgkill` -- the stealth rule forbids
// a host signal after attach, so the request travels the same in-target
// channel every read and write does.  No result is posted: the thread that
// would publish it is the one that dies.
pub const IO_OP_TERMINATE: u32 = 6;
// Several discontiguous reads in ONE channel round trip.  The single-range
// read costs a full post → poll → ack cycle per range (~290 us measured
// against a Wine target), which turned a 1.1 M-address rescan into 318 s.
// The request/response both live in `io_data`, so the op needs no new
// `SharedMem` field and no extra channel buffer: the host writes a table of
// `(address, length)` pairs, the probe overwrites each entry in place with
// its result and packs the bytes downwards from the end of `io_data`.
// A probe that predates the op answers EINVAL from `service_bulk_io`'s
// unknown-op branch, and the host falls back to single-range reads, so a
// resident probe from a previous build keeps working (just not batched).
pub const IO_OP_READ_MULTI: u32 = 7;

/// Wire format of `IO_OP_READ_MULTI` inside `io_data`.
///
/// One owner for the encoding: the probe writes and the host reads the same
/// table, so a layout change must break both at once rather than drift.
///
/// Request (host → probe):
/// ```text
/// [0..4]   count: u32
/// [4..16]  reserved (0)
/// entry i at HDR_SZ + i*ENTRY_SZ:
///   [0..8]  address: u64
///   [8..12] length: u32
///   [12..16] reserved (0)
/// ```
///
/// Result (probe → host), written over each consumed request entry:
/// ```text
/// entry i at HDR_SZ + i*ENTRY_SZ:
///   [0..4]  offset: u32  (byte offset in `io_data` of this range's data)
///   [4..8]  code: u32    (0 = copied, else errno)
///   [8..12] length: u32  (bytes actually copied)
///   [12..16] reserved (0)
/// ```
/// Data is packed downwards from `IO_BUF_SZ`, so the request table and every
/// response payload occupy one buffer without overlapping.
pub mod io_multi {
  use super::IO_BUF_SZ;

  pub const HDR_SZ: usize = 16;
  pub const ENTRY_SZ: usize = 16;
  /// Largest table that fits in `io_data` with no payload at all.
  pub const MAX_RANGES: usize = (IO_BUF_SZ - HDR_SZ) / ENTRY_SZ;

  /// First byte after the request table for `count` entries.
  pub const fn table_end(count: usize) -> usize {
    HDR_SZ + count * ENTRY_SZ
  }

  /// Write the header and one entry per range; returns the table end.
  pub fn write_request(buf: &mut [u8], ranges: &[(u64, u32)]) -> usize {
    let end = table_end(ranges.len());
    if buf.len() < end {
      return 0;
    }
    buf[0..4].copy_from_slice(&(ranges.len() as u32).to_ne_bytes());
    buf[4..HDR_SZ].fill(0);
    for (i, &(address, length)) in ranges.iter().enumerate() {
      let at = HDR_SZ + i * ENTRY_SZ;
      buf[at..at + 8].copy_from_slice(&address.to_ne_bytes());
      buf[at + 8..at + 12].copy_from_slice(&length.to_ne_bytes());
      buf[at + 12..at + ENTRY_SZ].fill(0);
    }
    end
  }

  /// Range count in a request header, or `None` when the table cannot fit in
  /// `buf` (a malformed request the probe must refuse rather than walk).
  pub fn read_count(buf: &[u8]) -> Option<usize> {
    if buf.len() < HDR_SZ {
      return None;
    }
    let count = u32::from_ne_bytes(buf[0..4].try_into().ok()?) as usize;
    if count > MAX_RANGES || table_end(count) > buf.len() {
      return None;
    }
    Some(count)
  }

  /// `(address, length)` of request entry `i`.
  pub fn read_request(buf: &[u8], i: usize) -> (u64, u32) {
    let at = HDR_SZ + i * ENTRY_SZ;
    let address = u64::from_ne_bytes(buf[at..at + 8].try_into().unwrap_or_default());
    let length = u32::from_ne_bytes(buf[at + 8..at + 12].try_into().unwrap_or_default());
    (address, length)
  }

  /// Publish entry `i`'s result over its request slot.
  pub fn write_result(buf: &mut [u8], i: usize, offset: u32, code: u32, length: u32) {
    let at = HDR_SZ + i * ENTRY_SZ;
    buf[at..at + 4].copy_from_slice(&offset.to_ne_bytes());
    buf[at + 4..at + 8].copy_from_slice(&code.to_ne_bytes());
    buf[at + 8..at + 12].copy_from_slice(&length.to_ne_bytes());
    buf[at + 12..at + ENTRY_SZ].fill(0);
  }

  /// `(offset, code, length)` of result entry `i`.
  pub fn read_result(buf: &[u8], i: usize) -> (u32, u32, u32) {
    let at = HDR_SZ + i * ENTRY_SZ;
    let offset = u32::from_ne_bytes(buf[at..at + 4].try_into().unwrap_or_default());
    let code = u32::from_ne_bytes(buf[at + 4..at + 8].try_into().unwrap_or_default());
    let length = u32::from_ne_bytes(buf[at + 8..at + 12].try_into().unwrap_or_default());
    (offset, code, length)
  }

  /// Bytes a request with these ranges needs: the table plus the payload the
  /// answers will occupy.
  pub fn request_bytes(ranges: &[(u64, u32)]) -> usize {
    table_end(ranges.len()) + ranges.iter().map(|&(_, l)| l as usize).sum::<usize>()
  }
}

// ── Bulk-I/O result poison ────────────────────────────────────────────────
// Written into the result fields *before* an op is posted, so a probe that
// sets `io_done` without ever writing a result is distinguishable from one
// that legitimately wrote zero.  That distinction is not academic: a real
// `mmap` can never return 0, so a zero here is never a valid answer and must
// not be read as one.  Far above any real errno (the kernel caps errno at
// 4095) so it can never collide with one.
pub const IO_RESULT_POISON: u32 = 0xDEAD_BE0F;

// `io_code` sentinel, not an errno: the in-target mmap/mmap2 syscall left
// `io_code` clear but returned something that cannot be a mapping.  Kept
// separate from errno so the host can say what actually happened instead of
// reporting a made-up error number.
pub const IO_ERR_NO_BASE: u32 = 0x8000_0001;

// `io_mmap_stage` progress markers, so the host can tell "the probe never
// serviced this request" apart from "the probe serviced it and the syscall
// returned a useless value".  The second is a probe bug or an environment
// quirk; the first is a version skew or a dead channel, and the two need
// completely different fixes.
pub const MMAP_STAGE_UNREACHED: u32 = 0; // host poison: branch never ran
pub const MMAP_STAGE_ENTERED: u32 = 1; // branch taken, syscall about to run
pub const MMAP_STAGE_RETURNED: u32 = 2; // syscall returned, raw value captured
pub const MMAP_STAGE_REJECTED: u32 = 3; // returned a value that is not a base

// Control commands (debugger → probe signal handler).
pub const CTRL_NONE: u32 = 0;
pub const CTRL_CONTINUE: u32 = 1;
pub const CTRL_STEP: u32 = 2;
pub const CTRL_CHAIN: u32 = 3;

// Probe-side watchpoint tracer (arm-and-detach) round control.
pub const TR_CTL_IDLE: u32 = 0;
pub const TR_CTL_ARM: u32 = 1;
pub const TR_CTL_CLEAR: u32 = 2;
pub const TR_CTL_READ: u32 = 3;
pub const TR_STATE_IDLE: u32 = 0;
pub const TR_STATE_BUSY: u32 = 1;
pub const TR_STATE_OK: u32 = 2;
pub const TR_STATE_FAIL: u32 = 3;

// Tracer child execution-stage markers (deepest progress the child reached).
pub const TR_STAGE_NONE: u32 = 0;
pub const TR_STAGE_ENTER: u32 = 1;
pub const TR_STAGE_MANIFEST: u32 = 2;
pub const TR_STAGE_LOOP: u32 = 3;
pub const TR_STAGE_DONE: u32 = 4;

// Hardware watchpoint/breakpoint trap reported by the probe.
pub const EXC_WATCHPOINT_HIT: u32 = 0xCE00_0006;
// Software (INT3) breakpoint installed by the trace step-over owner.
pub const EXC_TRACE_SW_BREAKPOINT: u32 = 0xCE00_0007;

pub const TRAP_BRKPT: i32 = 1;
pub const SI_KERNEL: i32 = 0x80;

pub fn is_trace_sw_bp_hit(si_code: i32, active: u32, rip: u64, bp_addr: u64) -> bool {
  active != 0 && rip.wrapping_sub(1) == bp_addr && (si_code == TRAP_BRKPT || si_code == SI_KERNEL)
}

pub fn trace_sw_skip_int3(si_code: i32, trace_sw_hit: bool) -> bool {
  si_code == TRAP_BRKPT && !trace_sw_hit
}

// Overlay IPC: the entry table the host publishes for the injected GUI to draw,
// and the toggles it writes back.  Sized so a full table fits inside a cache
// line budget a render thread will not notice: 256 entries is far more than a
// scroll list shows, and the extra slots cost nothing but region size.
pub const OVERLAY_MAX_ENTRIES: usize = 256;
pub const OVERLAY_NAME_LEN: usize = 64;
pub const OVERLAY_DESC_LEN: usize = 128;
/// Width of the entry's value *type* label ("32-bit", "float 64-bit", "script").
///
/// Published as text rather than as the numeric `VType` so the names have one
/// owner -- the host's -- and a type added there reaches the overlay without the
/// overlay having to re-derive them.  `VType`'s longest is "float 64-bit", so
/// this leaves room to spare.
pub const OVERLAY_TYPE_LEN: usize = 16;
/// Width of the entry's current value, as the list would show it.
///
/// Long values are clipped, not rejected: an overlay row that drops its value
/// because the byte array behind it is long is worse than one that shows the
/// first `OVERLAY_VALUE_LEN` bytes.  Matches `OVERLAY_CMD_TEXT_LEN` so a value
/// typed into the overlay and the value read back out of shared memory are the
/// same width -- the edit round-trip cannot lose data on one side of it.
pub const OVERLAY_VALUE_LEN: usize = 64;

// Overlay commands (overlay -> host) and the telemetry snapshot the host
// publishes back (host -> overlay).  The entry table above is a one-way
// projection of the scroll list; a mini-GUI needs both directions for
// everything that is not a checkbox, so commands get their own ring and every
// other read-only value the overlay shows travels in one telemetry record.
//
// Every field in both is a 4-byte unit or a fixed-width byte array, so the
// x86_64 host and the i686 overlay agree byte-for-byte, exactly like the entry
// table above.
pub const OVERLAY_CMD_RING: usize = 16;
pub const OVERLAY_CMD_TEXT_LEN: usize = 64;
pub const OVERLAY_DISASM_ROWS: usize = 24;
pub const OVERLAY_DISASM_TEXT_LEN: usize = 48;
pub const OVERLAY_STATUS_LEN: usize = 96;
pub const OVERLAY_SCAN_TEXT_LEN: usize = 64;
/// Number of ids in the two scan enumerations (`ScanType` and `VType`).
///
/// Both are small contiguous reprs and the telemetry carries a name for every
/// id, so the overlay can label whatever the capability masks offer without
/// knowing either enum.  A new variant past this width fails the host's own
/// range check rather than silently disappearing from the pickers.
pub const OVERLAY_SCAN_ENUM_LEN: usize = 11;

pub const OVERLAY_MAX_SHAPES: usize = 256;
pub const OVERLAY_MAX_POINTS: usize = 8192;

// The app-level hotkeys the overlay watches for itself while it is injected.
//
// The overlay is the only half that sits inside the target's input path, so it
// is the only one that can see a key the target's Xwayland is not handed (a
// gamescope window with its own display, or simply the overlay's own active
// keyboard grab).  The host publishes the rows here and the overlay files one
// `OVERLAY_CMD_HOTKEY` per press; the row is an index into `GlobalRow::all()`
// on the host's side, so neither half has to agree on names.
pub const OVERLAY_HOTKEY_SLOTS: usize = 32;
/// `OverlayHotkey::flags`: withhold the key from the target instead of passing
/// it through.  A hotkey with this set behaves like the overlay's own dismiss
/// key; one without it still fires the row and lets the target see the press.
pub const OVERLAY_HOTKEY_CONSUME: u32 = 1;

/// The coordinate space a studio document is authored in.
///
/// Shapes carry absolute coordinates with no display size of their own, so both
/// halves have to agree on what those coordinates mean.  The host authors at
/// this size (its preview draws the same frame) and the overlay maps it onto
/// whatever display it is presenting into, which is why the target's resolution
/// never has to travel back to the host.
pub const STUDIO_BASE_W: u32 = 1920;
pub const STUDIO_BASE_H: u32 = 1080;

#[derive(Clone, Debug, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum ShapeKind {
  Pen = 0,
  Line = 1,
  Rect = 2,
  Ellipse = 3,
  Arrow = 4,
  Highlight = 5,
  Text = 6,
  Erase = 7,
}

#[derive(Clone, Debug, Copy)]
#[repr(C)]
pub struct ShapePoint {
  pub x: f32,
  pub y: f32,
}

#[derive(Clone, Debug, Copy)]
#[repr(C)]
pub struct OverlayShape {
  pub kind: u32,
  pub color: u32,
  pub width: f32,
  pub flags: u32,
  pub point_count: u32,
  pub points: [ShapePoint; 32],
  pub text: [u8; 64],
}

impl Default for OverlayShape {
  fn default() -> Self {
    Self {
      kind: ShapeKind::Pen as u32,
      color: 0xFFFFFFFF,
      width: 2.0,
      flags: 0,
      point_count: 0,
      points: [ShapePoint { x: 0.0, y: 0.0 }; 32],
      text: [0; 64],
    }
  }
}

// Overlay colour themes (`OverlayState::theme`).  The ids are what crosses the
// ABI; the palettes themselves live in the overlay crate, because that is the
// half that draws them -- a new theme is an overlay change, not an ABI change,
// so a host listing them only needs the count.
pub const OVERLAY_THEME_DARK: u32 = 0;
pub const OVERLAY_THEME_LIGHT: u32 = 1;
pub const OVERLAY_THEME_MIDNIGHT: u32 = 2;
pub const OVERLAY_THEME_BLOOD: u32 = 3;
pub const OVERLAY_THEME_TERMINAL: u32 = 4;
pub const OVERLAY_THEME_AMBER: u32 = 5;
pub const OVERLAY_THEME_COUNT: u32 = 6;
/// `OverlayState::opacity_permille` before the host has published one.  The
/// overlay reads "unset" as fully opaque rather than as fully transparent: a
/// half-configured region must never hand back an invisible panel.
pub const OVERLAY_OPACITY_UNSET: u32 = 0;
/// The opacity the overlay falls back on for [`OVERLAY_OPACITY_UNSET`], and the
/// floor it clamps to: below ~30% a panel over a bright scene is unreadable and
/// the user is more likely to think the overlay broke than to notice a slider.
pub const OVERLAY_OPACITY_DEFAULT: u32 = 1000;
pub const OVERLAY_OPACITY_MIN: u32 = 300;

// The shapes the overlay can draw as the pointer (`OverlayState::cursor_style`).
//
// Like the themes, these ids are what crosses the ABI and the shapes themselves
// are the overlay's, which is the half that draws them -- so adding one is an
// overlay change and needs no new ABI constant beyond the id.  The split is
// drawn/undrawn, not decorative: the first nine resolve through ImGui's own
// cursor atlas and cost nothing, the rest have no ImGui equivalent and the
// overlay draws them into the foreground list.  The overlay is free to render
// an id it does not know as [`OVERLAY_CURSOR_ARROW`] rather than failing, for
// the same reason it resolves an unknown theme to dark: it owns the drawing, so
// it owns the answer for an id from a newer host.
pub const OVERLAY_CURSOR_ARROW: u32 = 0;
pub const OVERLAY_CURSOR_TEXT_INPUT: u32 = 1;
pub const OVERLAY_CURSOR_HAND: u32 = 2;
pub const OVERLAY_CURSOR_RESIZE_ALL: u32 = 3;
pub const OVERLAY_CURSOR_RESIZE_NS: u32 = 4;
pub const OVERLAY_CURSOR_RESIZE_EW: u32 = 5;
pub const OVERLAY_CURSOR_RESIZE_NESW: u32 = 6;
pub const OVERLAY_CURSOR_RESIZE_NWSE: u32 = 7;
pub const OVERLAY_CURSOR_NOT_ALLOWED: u32 = 8;
pub const OVERLAY_CURSOR_CROSSHAIR: u32 = 9;
pub const OVERLAY_CURSOR_DOT: u32 = 10;
pub const OVERLAY_CURSOR_SOLID_ARROW: u32 = 11;
pub const OVERLAY_CURSOR_COUNT: u32 = 12;

// `OverlayState::draw_cursor`.  Three states rather than a bool so that a
// region no host has written yet is distinguishable from one whose host asked
// for no pointer -- the difference between "draw the default" and "draw
// nothing", which a zeroed bool cannot express.
pub const OVERLAY_CURSOR_DRAW_UNSET: u32 = 0;
pub const OVERLAY_CURSOR_DRAW_ON: u32 = 1;
pub const OVERLAY_CURSOR_DRAW_OFF: u32 = 2;

// Overlay -> host command kinds (`OverlayCmd::kind`).  `NONE` is the empty
// slot, never dispatched.
pub const OVERLAY_CMD_NONE: u32 = 0;
pub const OVERLAY_CMD_PAUSE: u32 = 1;
pub const OVERLAY_CMD_RESUME: u32 = 2;
pub const OVERLAY_CMD_SCAN_NEW: u32 = 3;
pub const OVERLAY_CMD_SCAN_RESCAN: u32 = 4;
pub const OVERLAY_CMD_SCAN_STOP: u32 = 5;
pub const OVERLAY_CMD_HIDE: u32 = 6;
pub const OVERLAY_CMD_SHOW: u32 = 9;
pub const OVERLAY_CMD_STEP_IN: u32 = 7;
pub const OVERLAY_CMD_STEP_OVER: u32 = 8;
/// Set an entry's value: `arg0` is the entry's slot in the published table, and
/// `text` the new value.  Mirrors the host's own value write, so the overlay
/// changes a number the same way the list's editor does rather than gaining a
/// second, subtly different write path.
pub const OVERLAY_CMD_SET_VALUE: u32 = 10;
/// End the debugee.  `arg0`/`arg1`/`text` unused.
pub const OVERLAY_CMD_TERMINATE: u32 = 11;
/// Terminate the debugee and relaunch it from the launch spec captured just
/// before the terminate, then re-attach and re-inject the overlay.  `arg0`/
/// `arg1`/`text` unused.
pub const OVERLAY_CMD_RESTART: u32 = 12;
/// The toolbar changed the pointer: `arg0` is the new `OVERLAY_CURSOR_*` shape
/// and `arg1` is the new on/off state.
///
/// Both travel together because the host stores them as one setting and
/// republishes them as one, so a command carrying half of it would make the
/// host guess the other half.  This is an overlay-initiated command even though
/// the field it sets is normally the host's: the settings tab and the toolbar
/// are two views of one value, and routing the toolbar's edit through the host
/// is what keeps them from disagreeing.
pub const OVERLAY_CMD_SET_CURSOR: u32 = 13;
/// The overlay saw one of the app-level hotkeys the host published in
/// `OverlayState::hotkeys`: `arg0` is the row's index into the host's
/// `GlobalRow::all()`.  `arg1`/`text` unused.
///
/// It travels as a command rather than as a toggle so the press cannot be lost:
/// the command ring is what the overlay already uses to ask for anything that
/// changes host state, and the host recomputes the row from its own table when
/// it drains the command, so a list that changed under the overlay cannot make
/// the press fire the wrong function.
pub const OVERLAY_CMD_HOTKEY: u32 = 14;
/// Return the scan panel to its initial state -- the same Reset click the
/// main window's scan button performs once results exist.  No comparison, value
/// type or operand is reset here: the user configures the next scan afterwards,
/// exactly as they do in the panel.  `arg0`/`arg1`/`text`/`text2` unused.
pub const OVERLAY_CMD_SCAN_RESET: u32 = 15;
/// Run until the current function returns.  `arg0`/`arg1`/`text` unused.
pub const OVERLAY_CMD_STEP_OUT: u32 = 16;

// Overlay injection recovery record.
//
// What an injection changed lives in the host that performed it, so a host that
// did not -- a relaunched Muramasa re-attaching to a target that is still
// running the overlay -- cannot tell the overlay is there, and injecting again
// would map a second copy that fights the first for the frame loop.  The record
// below is where the injecting host writes what an undo needs, inside the
// region the *probe* owns; that region outlives the host, so the re-attaching
// host reads the record back, rebuilds its handle, and can both report the
// overlay as injected and take it out cleanly.
//
// Every field is a 4-byte unit or a fixed-width byte array, like the rest of
// this ABI: a 64-bit address is two `u32`s so the x86_64 host and the i686
// overlay agree byte-for-byte.  `OVERLAY_INJ_ORIG_LEN` is the injector's own
// prologue buffer width (`raw = [0u8; 32]` in `install_inline_hook`), so the
// ceiling here is the injector's rather than a guess.
pub const OVERLAY_INJ_MAGIC: u32 = 0x4F56_4C59;
pub const OVERLAY_INJ_MAX_PATCHED: usize = 64;
pub const OVERLAY_INJ_MAX_INLINE: usize = 16;
pub const OVERLAY_INJ_ORIG_LEN: usize = 32;

// The backend that actually stuck, so a rebuilt handle carries the same label
// the injecting host logged.  Mirrors `overlay_host::Backend`.
pub const OVERLAY_INJ_BACKEND_NONE: u32 = 0;
pub const OVERLAY_INJ_BACKEND_VULKAN: u32 = 1;
pub const OVERLAY_INJ_BACKEND_VULKAN_NATIVE: u32 = 2;
pub const OVERLAY_INJ_BACKEND_OPENGL: u32 = 3;
pub const OVERLAY_INJ_BACKEND_D3D: u32 = 4;
pub const OVERLAY_INJ_BACKEND_METAL: u32 = 5;

/// One redirected GOT slot, split into 4-byte units.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OverlayInjSlot {
  pub slot_lo: u32,
  pub slot_hi: u32,
  pub original_lo: u32,
  pub original_hi: u32,
  /// Whether the slot is eight bytes wide (x86-64) or four (i386).
  pub is_64: u32,
  pub _pad: u32,
}

/// One redirected function prologue, split into 4-byte units.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OverlayInjHook {
  pub addr_lo: u32,
  pub addr_hi: u32,
  pub trampoline_lo: u32,
  pub trampoline_hi: u32,
  /// How many bytes of `original` are live; the rest is zero padding.
  pub len: u32,
  pub original: [u8; OVERLAY_INJ_ORIG_LEN],
}

/// What an injection changed, so a host that did not perform it can undo it.
///
/// `magic == OVERLAY_INJ_MAGIC` is the whole "an overlay is injected" claim; a
/// zero record means none.  `complete` is false when the injection did not fit
/// the fixed arrays below -- the host may still *see* that an overlay is
/// injected (and so must not inject a second), but must not attempt an undo
/// from a truncated record.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OverlayInjectionRecord {
  pub magic: u32,
  pub backend: u32,
  pub is_64: u32,
  pub patched_count: u32,
  pub inline_count: u32,
  pub complete: u32,
  pub base_addr_lo: u32,
  pub base_addr_hi: u32,
  pub end_addr_lo: u32,
  pub end_addr_hi: u32,
  pub stop_lo: u32,
  pub stop_hi: u32,
  pub inflight_lo: u32,
  pub inflight_hi: u32,
  pub patched: [OverlayInjSlot; OVERLAY_INJ_MAX_PATCHED],
  pub inline: [OverlayInjHook; OVERLAY_INJ_MAX_INLINE],
}

impl OverlayInjectionRecord {
  /// A record that claims no injection.
  pub const NONE: Self = Self {
    magic: 0,
    backend: OVERLAY_INJ_BACKEND_NONE,
    is_64: 0,
    patched_count: 0,
    inline_count: 0,
    complete: 0,
    base_addr_lo: 0,
    base_addr_hi: 0,
    end_addr_lo: 0,
    end_addr_hi: 0,
    stop_lo: 0,
    stop_hi: 0,
    inflight_lo: 0,
    inflight_hi: 0,
    patched: [OverlayInjSlot { slot_lo: 0, slot_hi: 0, original_lo: 0, original_hi: 0, is_64: 0, _pad: 0 }; OVERLAY_INJ_MAX_PATCHED],
    inline: [OverlayInjHook { addr_lo: 0, addr_hi: 0, trampoline_lo: 0, trampoline_hi: 0, len: 0, original: [0u8; OVERLAY_INJ_ORIG_LEN] }; OVERLAY_INJ_MAX_INLINE],
  };

  /// Split a 64-bit target address into the record's two 4-byte units.
  pub fn split_addr(a: u64) -> (u32, u32) { ((a & 0xFFFF_FFFF) as u32, (a >> 32) as u32) }

  /// Reassemble a target address written by [`Self::split_addr`].
  pub fn join_addr(lo: u32, hi: u32) -> u64 { (lo as u64) | ((hi as u64) << 32) }
}

// Host -> overlay scan lifecycle (`OverlayTelemetry::scan_state`).
pub const OVERLAY_SCAN_IDLE: u32 = 0;
pub const OVERLAY_SCAN_RUNNING: u32 = 1;
pub const OVERLAY_SCAN_DONE: u32 = 2;
pub const OVERLAY_SCAN_ERROR: u32 = 3;

/// One app-level hotkey the overlay watches for itself while it is injected.
///
/// `keysym`/`mods` are the binding, exactly like the dismiss/cursor pair, and
/// `row` is the host's index into `GlobalRow::all()` rather than a name so an
/// overlay build never has to know the host's function ids.  `flags` is a bit
/// set of `OVERLAY_HOTKEY_*`; zero means "fire the row and pass the key on".
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OverlayHotkey {
  pub keysym: u32,
  pub mods: u32,
  pub row: u32,
  pub flags: u32,
}

/// One overlay command, written by the injected half and drained by the host.
///
/// The fields are plain (non-atomic) on purpose: the ring is single-producer
/// (the overlay writes from its present hook) and single-consumer (the host's
/// one sync tick), and the `cmd_prod`/`cmd_cons` counters carry the
/// happens-before edge.  A slot is only rewritten once the consumer has moved
/// `cmd_cons` past it, so no field needs its own handshake the way an entry's
/// toggle does.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OverlayCmd {
  pub kind: u32,
  /// Command-specific 32-bit operands.  For a scan, `arg0` is the comparison
  /// (`ScanType::to_u32()`) and `arg1` the value type (`VType` repr); both are
  /// always explicit, because zero is a real comparison (`Unknown`) and a real
  /// value type (`Bit8`) rather than "keep the panel's".
  pub arg0: u32,
  pub arg1: u32,
  /// Command-specific text operand, NUL-padded (the scan operand).
  pub text: [u8; OVERLAY_CMD_TEXT_LEN],
  /// The second text operand, NUL-padded (only a `Between` scan uses it).
  pub text2: [u8; OVERLAY_CMD_TEXT_LEN],
}

/// One disassembly line in the host's published telemetry.
///
/// The overlay cannot disassemble; the host formats these and the overlay only
/// lays them out.  `current` marks the instruction the debugger is sitting on.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct OverlayDisasm {
  pub addr_lo: u32,
  pub addr_hi: u32,
  pub current: u32,
  /// Pre-rendered "mnemonic operand" text, NUL-padded.
  pub text: [u8; OVERLAY_DISASM_TEXT_LEN],
}

/// Host -> overlay snapshot of everything that is not the entry table.
///
/// `seq` is bumped by the host at the end of every publish with a `Release`
/// store; the overlay reads it with `Acquire` and only re-decodes the payload
/// when it changed, which is what keeps a 60 Hz frame from re-allocating every
/// string in the snapshot.
#[repr(C)]
#[derive(Debug)]
pub struct OverlayTelemetry {
  pub seq: AtomicU32,
  /// A debugger session is attached and the process is live.
  pub attached: u32,
  /// The target's threads are parked.
  pub paused: u32,
  pub scan_state: u32,

  /// The scan panel's current comparison and value type, echoed as their
  /// `ScanType` id and `VType` repr.  The overlay's pickers start from these and
  /// then echo an explicit choice back, so neither side has to guess what "zero"
  /// means.
  pub scan_kind: u32,
  pub scan_vtype: u32,
  /// 1 when the panel is in its initial phase, so its next scan is a new scan
  /// rather than a rescan.
  pub scan_initial: u32,
  /// Progress in per-mille (0..=1000), so it stays a 4-byte field.
  pub scan_progress: u32,
  pub scan_results_lo: u32,
  pub scan_results_hi: u32,
  pub disasm_count: u32,
  pub disasm_base_lo: u32,
  pub disasm_base_hi: u32,
  /// The operand the panel currently holds, NUL-padded.
  pub scan_value: [u8; OVERLAY_SCAN_TEXT_LEN],
  /// Free-text status line under the header, NUL-padded.
  pub status: [u8; OVERLAY_STATUS_LEN],
  pub disasm: [OverlayDisasm; OVERLAY_DISASM_ROWS],

  /// 1 while a scanner panel exists, so the overlay can tell "no panel" from a
  /// panel that merely has nothing to report yet.
  pub scan_panel: u32,
  /// Comparison ids (`ScanType::to_u32()`) the panel offers for a numeric scan
  /// in its current phase -- initial or rescan.  A bit set means the id is in
  /// the panel's own model, so the overlay never keeps a second copy of the
  /// four comparison lists.
  pub scan_types_numeric: u32,
  /// The same mask for a byte-array or string scan.
  pub scan_types_aob: u32,
  /// Bits set for the comparisons that take an operand
  /// (`ScanType::needs_value()`).
  pub scan_needs_value: u32,
  /// Bits set for the comparisons that take a second operand
  /// (`ScanType::needs_value2()`).
  pub scan_needs_value2: u32,
  /// Value-type reprs the picker offers (`VType::list_scanable()`).
  pub scan_vtypes: u32,
  /// The subset of `scan_vtypes` that scans as bytes rather than as a scalar;
  /// it decides which comparison mask applies and whether the operand stays
  /// visible for comparisons that take none.
  pub scan_byte_types: u32,
  /// Display name per comparison id, indexed by `ScanType::to_u32()`.
  pub scan_type_names: [[u8; OVERLAY_TYPE_LEN]; OVERLAY_SCAN_ENUM_LEN],
  /// Display name per value-type repr, indexed by the repr.
  pub scan_vtype_names: [[u8; OVERLAY_TYPE_LEN]; OVERLAY_SCAN_ENUM_LEN],
}

/// One published overlay entry.
///
/// `active` and `enabled` are separate on purpose.  `enabled` is the host's
/// statement about whether the entry may be touched at all right now -- an
/// entry mid-write, or one whose backing memory went away -- while `active` is
/// the value a checkbox shows.  Collapsing them would mean an entry the host is
/// holding could not also be *shown* as on, and the user would be told the
/// entry is off when it is not.
///
/// # How a toggle gets back to the host without a lost update
///
/// The naive shape is "the overlay writes `active`; the host notices `active`
/// differs from what it last published".  That cannot be made safe: the host's
/// publish pass writes `active` itself, so a click landing in the middle of a
/// pass is either overwritten before it is read (the toggle is silently lost and
/// re-applied every tick, so the checkbox springs back) or read as the host's
/// own value.  Neither is detectable from either side.
///
/// So a toggle is a separate two-counter handshake per slot:
///
/// * the overlay writes `req_active` and bumps `req_seq` -- but only when
///   `req_seq != ack_seq`, meaning the previous toggle has been taken,
/// * the host, when it drains the slot, copies `req_active` out and sets
///   `ack_seq = req_seq`.
///
/// Because the host never writes `req_*` during a publish pass, there is no
/// window in which a click can be clobbered, and because the overlay refuses to
/// overwrite an unacknowledged request, there is no window in which a toggle
/// can be dropped for being "too recent".  The counters only ever need to be
/// unequal, never ordered.
///
/// `name`, `desc`, `typ` and `value` are fixed-width and NUL-padded: shared
/// memory is a fixed-width record, so a writer cannot size a string.  Readers
/// must stop at the first NUL (or at the field end) before treating the bytes
/// as text.
#[repr(C)]
#[derive(Debug)]
pub struct OverlayEntry {
  pub active: AtomicBool,
  pub enabled: AtomicBool,
  /// Toggle requested by the overlay, valid only while `req_seq != ack_seq`.
  pub req_active: AtomicBool,
  /// Whether the overlay may write this entry's `value` at all.
  ///
  /// Separate from `enabled` because the two say different things: `enabled` is
  /// whether the entry may be *toggled*, and `writable` is whether it has a
  /// value in the first place.  A script has no value to write but is still
  /// toggleable, and an entry with no address has neither.
  pub writable: AtomicBool,
  /// Bumped by the overlay when it files a request.
  pub req_seq: AtomicU32,
  /// Set by the host to the `req_seq` it drained.
  pub ack_seq: AtomicU32,
  pub name: [u8; OVERLAY_NAME_LEN],
  /// The entry's address line, as the host's list would show it -- empty for
  /// entries that have no address, such as scripts.
  pub desc: [u8; OVERLAY_DESC_LEN],
  /// The entry's value type, as text ("32-bit", "script").  Empty when the
  /// host's list hides the type label.
  pub typ: [u8; OVERLAY_TYPE_LEN],
  /// The entry's current value, as the host's list would show it.
  pub value: [u8; OVERLAY_VALUE_LEN],
}

/// The overlay's half of the region.
///
/// `generation` is the generation counter: the host bumps it whenever it republishes,
/// including for an edit to an entry that is already there, so a reader that
/// only wants to know "has anything changed" needs one load rather than a
/// checksum over 49 KiB of entry table.
///
/// `used` is how many of the leading `entries` the host filled on the last
/// publish, and is the only bound on the table.  It is deliberately a separate
/// field from `generation`: the host bumps `generation` by an odd stride, so a
/// field doubling as both would land on an arbitrary number every tick and let a
/// reader index slots that were never written.
///
/// `frames` is the overlay's own heartbeat: it counts the frames it has
/// submitted.  It exists because "the overlay says it injected" and "the
/// overlay is actually drawing" are entirely different claims, and nothing else
/// in this region can tell them apart -- the host has no way to see into the
/// target's frame loop.  A host watching it stay at zero knows the present hook
/// never fired, which is the difference between a target that presents through
/// EGL or Vulkan and a bug.
#[repr(C)]
#[derive(Debug)]
pub struct OverlayState {
  pub generation: AtomicU32,
  pub used: AtomicU32,
  pub frames: AtomicU32,
  pub visible: AtomicBool,
  pub entries: [OverlayEntry; OVERLAY_MAX_ENTRIES],
  /// Whether the *user* wants the overlay on screen.
  ///
  /// Deliberately separate from `visible`, which means "the injected half got a
  /// render context up" and is the overlay's to write.  `shown` is the host's
  /// to write and the overlay's to obey: the ✕ in the overlay's own header
  /// files a hide command, the host clears `shown`, and the next frame draws
  /// nothing -- without either side having to unmap anything.
  pub shown: AtomicBool,
  /// Command ring head/tail.  `cmd_prod` is written only by the overlay, once
  /// per command, after the slot fields; `cmd_cons` only by the host, after it
  /// has copied the slot out.  `cmd_prod - cmd_cons` is the number of commands
  /// the host has yet to take; the producer drops rather than overwrites when
  /// that reaches `OVERLAY_CMD_RING`, because a render frame must never block
  /// on the host.
  pub cmd_prod: AtomicU32,
  pub cmd_cons: AtomicU32,
  pub cmds: [OverlayCmd; OVERLAY_CMD_RING],
  pub telemetry: OverlayTelemetry,
  /// The injection recovery record: written by the host that injected the
  /// overlay, read back by any later host that re-attaches, and cleared when the
  /// overlay is taken out.  Lives here rather than in a copy the host keeps
  /// because this region belongs to the target's probe and so outlives every
  /// host that talks to it -- which is exactly the property a relaunched host
  /// needs.  See [`OverlayInjectionRecord`].
  pub injection: OverlayInjectionRecord,
  /// The X11 keysym the host's overlay hotkey currently maps to, or 0 when the
  /// hotkey is unbound.
  ///
  /// The overlay honours this key directly.  It cannot rely on the host seeing
  /// it: while the overlay is up it holds the keyboard actively, and the host's
  /// passive grab never activates against a client that did.  So the same press
  /// both summons the overlay (the host sees it while the overlay is hidden) and
  /// dismisses it (the overlay sees it while it is shown), and the key follows a
  /// rebind without any reinjection -- the host writes this field and the
  /// overlay reads it on its next frame.
  ///
  /// Written only by the host; the overlay only reads it.  0 means "no key
  /// configured", in which case the overlay falls back to `Home`.  The mask the
  /// binding carries is [`Self::dismiss_mods`]; the two are a pair.
  pub dismiss_keysym: AtomicU32,
  /// The panel's opacity in per-mille of fully opaque, or
  /// [`OVERLAY_OPACITY_UNSET`] for "no host has published one yet".
  ///
  /// Written only by the host, read only by the overlay -- same ownership as
  /// `dismiss_keysym`, so a re-theming lands on the next frame without a
  /// reinjection.  It multiplies the overlay's *background* colours rather than
  /// the whole style stack, so the target stays visible behind the panel while
  /// the text on it stays readable.
  pub opacity_permille: AtomicU32,
  /// The colour theme the overlay draws its panel in, one of `OVERLAY_THEME_*`.
  /// An id the host published but this build does not know falls back to
  /// [`OVERLAY_THEME_DARK`] in the overlay rather than being clamped by the
  /// host: the overlay owns the palette, so it also owns the answer for an
  /// id it has never heard of.  Written only by the host.
  pub theme: AtomicU32,
  /// Whether the overlay draws the pointer as part of its own frame, one of
  /// the `OVERLAY_CURSOR_DRAW_*` values.
  ///
  /// Written by the host from the settings window and by the overlay from its
  /// own toolbar checkbox, so it is the one field here with two writers; both
  /// write the same meaning ("the user wants the pointer drawn"), and a relaxed
  /// load is all either side needs to render the next frame.
  ///
  /// Three states rather than a bool, because a fresh region must come up with
  /// the pointer *drawn*: under a rootless Xwayland the visible pointer belongs
  /// to the compositor and a target that hides its own cursor leaves nothing to
  /// aim with, so "no host has said anything yet" has to mean "draw it".  A
  /// plain `AtomicBool` would read false there and silently do the opposite.
  pub draw_cursor: AtomicU32,
  /// Which pointer shape the overlay draws, one of `OVERLAY_CURSOR_*`.  Read
  /// only while `draw_cursor` is set.  An unknown id draws as
  /// [`OVERLAY_CURSOR_ARROW`]; see the constant block for why the overlay, and
  /// not the host, decides that.
  pub cursor_style: AtomicU32,
  /// How many times the overlay's present hook has been *entered*, whether or
  /// not the frame it was handed reached the GPU.
  ///
  /// `frames` answers "did the overlay draw", and each backend bumps it at the
  /// point that makes sense for its own mechanism -- the Vulkan paths on entry,
  /// the GL path only once the draw completed.  That makes a flat `frames`
  /// ambiguous for a host trying to decide whether a redirect is correct: it
  /// reads the same whether the hook never fired (wrong backend) or fired and
  /// the framebuffer was not reachable (right backend, draw not reached).
  ///
  /// `entered` removes the ambiguity by counting the one thing every backend
  /// does before it can do anything else: taking the hooked call.  A host that
  /// sees `entered` advance while `frames` stays flat has positive evidence the
  /// redirect is *live but wrong* for this target, which is the difference
  /// between a target presenting through another API and a target that simply
  /// was not drawing during the observation window.  Bumped by the injected
  /// half at hook entry; read only.
  pub entered: AtomicU32,
  /// Whether the user wants the studio's output drawn over the target.
  ///
  /// A third gate, separate from `shown` (the overlay panel) and `visible`
  /// (the overlay's own render context): the studio's drawing and the debug
  /// panel are two different outputs the user turns on and off separately.
  /// Written only by the host.
  pub studio_enabled: AtomicBool,
  pub _studio_pad: [u8; 3],
  /// How many entries of `studio_shapes` the host filled, written after the
  /// shapes themselves.
  pub studio_count: AtomicU32,
  /// Bumped by the host after every publish, with the same release/acquire
  /// pairing as `telemetry.seq`: the overlay copies the shapes only when it
  /// changes rather than walking the array every frame.
  pub studio_seq: AtomicU32,
  /// The studio's compiled shapes, in the host's painter order.
  pub studio_shapes: [OverlayShape; OVERLAY_MAX_SHAPES],
  /// The X11 keysym the host's cursor hotkey currently maps to, or 0 when that
  /// hotkey is unbound.
  ///
  /// The overlay honours this key itself while it holds the keyboard, exactly
  /// as it does [`Self::dismiss_keysym`]: an active keyboard grab is what stops
  /// the host's passive grab from seeing the press, so a cursor toggle that only
  /// the host knew about would be inert for the whole time the overlay is up --
  /// which is the only time the cursor is on screen.  The overlay toggles the
  /// drawn pointer through the command ring, so the host still owns the value
  /// and still persists it.
  ///
  /// Written only by the host; the overlay only reads it.  0 means "no key
  /// configured", in which case the overlay does nothing for it.
  pub cursor_keysym: AtomicU32,
  /// The X11 modifier mask [`Self::dismiss_keysym`] is bound with.
  ///
  /// Zero for a bare key.  The overlay withholds a key only when the mask
  /// matches as well as the keysym, because a `Control+Home` binding must not
  /// take plain `Home` away from the target -- the whole reason the overlay
  /// forwards everything it has no exact use for.
  ///
  /// Read as the real modifiers only (`SHIFT | CONTROL | MOD1 | MOD4`); the
  /// lock bits are ignored on both sides, so CapsLock and NumLock neither break
  /// the binding nor make it fire when it should not.
  ///
  /// Two words rather than one packed word because `OverlayState` is asserted to
  /// be 4-byte aligned; the host writes the mask before the keysym, so a rebind
  /// can be read as new-mask-with-old-keysym for the one frame that straddles
  /// it, which at worst forwards a press the overlay could have consumed.
  pub dismiss_mods: AtomicU32,
  /// The X11 modifier mask [`Self::cursor_keysym`] is bound with.  Same rules as
  /// [`Self::dismiss_mods`].
  pub cursor_mods: AtomicU32,
  /// How many times the host has republished [`Self::hotkeys`].
  ///
  /// Bumped with a `Release` store after the slots and [`Self::hotkey_count`]
  /// are written; a reader loads it with `Acquire` and copies the table only
  /// when it changed, so a 60 Hz frame does not walk the slots every tick.
  pub hotkey_seq: AtomicU32,
  /// How many leading [`Self::hotkeys`] slots are live.  Stored `Release` after
  /// the slots themselves, for the same reason [`Self::used`] follows the entry
  /// table.
  pub hotkey_count: AtomicU32,
  /// The app-level hotkeys the overlay watches for itself.
  ///
  /// The overlay is the half inside the target's input path: while it holds the
  /// keyboard the host's own grab never fires, and while the target's Xwayland
  /// is a private display (gamescope, a nested server) the host's poller never
  /// sees the key either.  Publishing the rows here makes the overlay the one
  /// global hotkey source for as long as it is injected, and its command ring
  /// carries the press back.  The two overlay-owned rows are deliberately not
  /// in this table: they already travel as [`Self::dismiss_keysym`] and
  /// [`Self::cursor_keysym`], which have their own behaviour.
  pub hotkeys: [OverlayHotkey; OVERLAY_HOTKEY_SLOTS],
}

/// Shared-memory state region.  Layout is locked by the const assertions below
/// so the x86_64 host and the i686 probe agree on every byte offset.
#[repr(C)]
#[derive(Debug)]
pub struct SharedMem {
  pub magic: u32,
  pub version: u32,
  pub event_ready: AtomicBool,
  pub ack: AtomicBool,
  pub heartbeat: AtomicU32,
  pub alive: AtomicBool,
  pub exception_code: u32,
  pub _pad0: u32,
  // On i686, u64 aligns to 4 bytes (not 8), which would shift every downstream
  // field (exception_address, context, old_handlers, …) vs the x86_64 host's
  // view of the same struct.  This pad forces i686 onto the identical layout
  // so host and 32-bit probe agree on shared-memory offsets.
  #[cfg(target_pointer_width = "32")]
  pub _pad_b: u32,
  pub exception_address: u64,
  pub faulting_tid: u64,
  pub process_id: u32,
  pub _pad1: u32,
  pub context_size: u32,
  pub _pad2: u32,
  pub context: [u8; 1024],
  pub control: u32,
  pub _pad3: u32,
  pub thread_count: u32,
  pub _pad4: u32,
  pub thread_ids: [u64; 512],
  pub dr0: u64,
  pub dr1: u64,
  pub dr2: u64,
  pub dr3: u64,
  pub dr7: u64,
  pub debugger_ready: u8,
  pub _pad5: [u8; 7],
  pub old_handlers: [u8; 768],
  // Bulk I/O request-response channel (host → probe), appended at the END so
  // every offset above stays byte-identical across x86_64 and i686 (the
  // pre-existing `_pad_b` already locked them).  The base (6016) is 8-aligned
  // on both arches and all fields up to the first u64 are 4-byte units, so
  // `io_addr` lands at the same offset on both without an extra pad.
  pub io_magic: u32,
  pub io_seq: u32,
  pub io_op: u32,
  pub io_code: u32,
  pub io_addr: u64,
  pub io_len: u64,
  pub io_pending: AtomicBool,
  pub io_done: AtomicBool,
  pub io_data: [u8; IO_BUF_SZ],
  // The untraced bulk-I/O service thread records its own tid here on first
  // service iteration.  A `u32` (align 4 on both arches) keeps this byte
  // offset identical across host/probe (a `u64` would diverge by trailing
  // alignment).
  pub service_tid: u32,
  // FPU/SSE snapshot copied from the signal frame on every trap (raw xstate
  // or legacy fxstate), plus an xsave-header magic flag for host dispatch.
  pub fpu_size: u32,
  pub fpu_is_xsave: u32,
  pub fpu: [u8; FPU_BUF_SZ],
  // Cooperative pause (park): host sets `park_control`, SIGIO pokes park
  // each thread; `parked_count` reports how many are parked.
  pub park_control: u32,
  pub parked_count: AtomicU32,
  // Probe-side hardware watchpoint tracer: host writes a DrImage into
  // dr0..dr3/dr7 and requests a short-lived tracer child (ctl=1 arm /
  // ctl=2 clear) that SEIZE→POKEUSER→DETACHes each listed thread, leaving
  // DRs armed with NO long-term ptrace.  `tracer_pid` is the forked child's
  // pid (grant target for PR_SET_PTRACER); `tracer_seq`/`tracer_ack` pair
  // each request round with its completion echo.
  pub tracer_ctl: u32,
  pub tracer_state: u32,
  pub tracer_pid: u32,
  pub tracer_seq: u32,
  pub tracer_ack: u32,
  // Arm/trap diagnostics (host-side verification; appended so the base and
  // io/tracer offsets above stay stable).  The tracer child writes the READBACK
  // verification counts; the probe signal handler records every SIGTRAP it
  // sees so the host can distinguish "no debug exception fired" from "trap
  // fired but not surfaced".
  pub tracer_verified: u32,
  pub tracer_skipped: u32,
  pub tracer_errno: u32,
  pub trap_count: u32,
  pub trap_si_code: u32,
  pub trap_tid: u32,
  // Child ground truth: the tid count the child saw, the first tid it
  // attempted, and how the parent's wait for the child ended (raw status /
  // whether it was actually reaped).  Together these split "child saw no
  // threads" from "child crashed before reporting".
  pub tracer_n: u32,
  pub tracer_first_tid: u32,
  pub tracer_child_status: u32,
  pub tracer_child_reaped: u32,
  // Execution trail for the tracer child: a stage marker the child advances
  // as it runs (so a crash mid-pass is visible), the raw thread_count the
  // child read at entry, and the parent's raw_fork + first waitpid returns.
  pub tracer_stage: u32,
  pub tracer_seen: u32,
  pub tracer_fork_ret: u32,
  pub tracer_wait_ret0: u32,
  // Raw echo of the first thread_ids slot the child read (even if zero), so
  // the host can tell "manifest didn't land" from "child read a different
  // region" in one round.
  pub tracer_raw_tid: u32,
  // Fatal-fault recorder: the probe's signal handler first-wins-records an
  // unexpected fatal-class signal (SEGV/BUS/ILL/FPE) with its si_code,
  // faulting address, faulting RIP and tid BEFORE chaining to the old
  // handler.  The host reads this from the SHM mirror while the target is
  // still alive (or during the brief death window), so the killer is
  // identifiable without reaping (parent is wineserver/init) and without
  // dmesg (restricted).  `fault_recorded` flips 0→1 on the first fault.
  pub fault_recorded: u32,
  pub fault_sig: u32,
  pub fault_si_code: u32,
  pub fault_addr: u32,
  pub fault_rip: u32,
  pub fault_tid: u32,
  // Service-loop phase the service thread was in at the fault (see
  // probe SVC_PHASE_* constants): which subm-call was running when it died.
  // Written by the service loop every iteration, so a frozen loop shows the
  // phase of the last completed service step regardless of the SHM mirror.
  pub fault_phase: u32,
  // Faulting stack pointer + coarse caller dump (service thread only).  The
  // return addresses let the host locate the crash site in the probe .so.
  pub fault_rsp: u32,
  pub fault_stack_count: u32,
  pub fault_stack: [u32; FAULT_STACK_WORDS],
  // Full x86_64 SIGILL sigframe dump (first-fatal diagnostic).  The frame is
  // intact at fault_rsp - 8; the probe copies [frame-0x20, frame+0x3E0) into
  // `fault_frame` so the host can reconstruct the corruption (pretcode /
  // saved rip / fpstate region) after the target dies.  Bytes copied, 0=none.
  pub fault_frame_len: u32,
  pub fault_frame: [u8; 0x400],
  // Live kernel sigactions read back via `rt_sigaction(sig, NULL, oact)` at
  // fatal-fault time.  Each is 32 bytes in the x86_64 kernel `struct
  // sigaction` layout (handler@0, flags@8, restorer@16, mask@24).
  // `fault_acts[0..32]` = the SIGILL act (the handler currently running),
  // `fault_acts[32..64]` = the SIGIO act (the parked-poke signal whose frame
  // pretcode is the +7 suspect).  Prints the split "the delivering act really
  // carried sa_restorer = base+0x184b7" vs "the frame's pretcode word was
  // overwritten after delivery".  `fault_acts_rc` = packed syscall returns
  // (low byte = SIGILL rc, next byte = SIGIO rc; 0x0000 = both succeeded).
  pub fault_acts_rc: u32,
  pub fault_acts: [u8; 64],
  // Captured Rust panic on the TLS-less service thread (P4).  A panic hook
  // installed by the probe ctor records the location + message here before
  // terminating the process; a panic reaching the default `HOOK` static
  // (uninitialized under manual mapping) would jump to EIP 0.  The host logs
  // these on the next read after target death.  Zeroed NUL buffer semantics.
  pub panic_has: u32,
  pub panic_line: u32,
  pub panic_path: [u8; 48],
  pub panic_msg: [u8; 192],
  // Per-thread alternate-stack slot claim counter (i386 probe): each Wine
  // thread claims its ALTSTACK_POOL window exactly once (latched per tid) so
  // every signal frame builds on fresh space instead of a thread parked at
  // the bottom of its platform stack.  Monotonic; never reset by the host.
  pub alt_slot: AtomicU32,
  // Signal-handler install progress, written by the x86_64 init shellcode's
  // untraced installer thread.  `install_stage` advances after every
  // rt_sigaction syscall (1..=6); `install_ok` flips to 1 once all installs
  // returned.  Host reads these at attach time to split "installer never
  // finished" from "installer finished but the io thread failed".
  pub install_stage: u32,
  pub install_ok: u32,
  // Service-thread roadmap + heartbeat: written by `io_thread_x86_64`.
  // svc_stage: 1 = entered, 2 = raw gettid ok (service_tid set), 3 = first
  // loop iteration observed.  svc_polls: iteration counter (proves the poll
  // loop is running at all).  Host reads these on a bulk-I/O timeout to
  // locate exactly where the service thread stopped.
  pub svc_stage: AtomicU32,
  pub svc_polls: AtomicU32,
  // memfd fd number of the SHM backing, recorded in-target by the
  // injector right after creation.  A reconnecting host reads it from the
  // existing probe's SHM, pidfd_getfd's a copy while briefly attached, and
  // mmaps the SAME physical pages as the target (true shared memory).
  pub shm_fd: u32,
  // Number of non-service threads the service thread expects to park for the
  // current pause round.  The service thread enumerates `/proc/self/task`
  // in-target and records (app_thread_count - 1) here BEFORE poking, so the
  // host can gauge park progress with no host-side `/proc/pid/task` read.
  // Written 0 at idle/resume so a stale value can't mislead the next pause.
  pub parked_expected: u32,
  // Probe-published memory maps (P3).  The service thread enumerates its OWN
  // `/proc/self/maps` in-target and publishes the snapshot here; the host
  // never reads `/proc/<pid>/maps`.  The probe `maps_gen` starts 0 and is
  // bumped after every publish; when the host wants a fresh snapshot it sets
  // `maps_req`=1 and waits for `maps_gen` to advance.  `maps_count` is the
  // number of live 8-word entries at the head of `maps_table`;
  // `maps_status` is MAPS_STATUS_*.  All fields are 4-byte units so the
  // offsets stay byte-identical across the x86_64 host and i686 probe.
  pub maps_gen: u32,
  pub maps_count: u32,
  pub maps_req: u32,
  pub maps_status: u32,
  // Each entry is 8 x u32 words (32 bytes):
  //   w0 start low, w1 start high, w2 end low, w3 end high,
  //   w4 offset low, w5 offset high, w6 perms (4 char bytes, LE),
  //   w7 path_off into `maps_paths` (0xFFFFFFFF = anonymous).
  pub maps_table: [u32; MAPS_TABLE_WORDS],
  // NUL-terminated pathname blob referenced by `path_off`.
  pub maps_paths: [u8; MAPS_PATH_BUF],
  // Signal-handler trap ground truth (host-side diag): `trap_phase` is the
  // handler's stage when the host reads it — 0 idle, 1 = trap_count/class
  // written (pre-capture), 2 = captured + event_ready set (spinning for
  // ack), 3 = acked and cleared.  `spin_exit` records how the spin for the
  // last trap ended: 0 = never spun (or still spinning), 1 = ack, 2 = alive
  // went false, 3 = heartbeat stall, 4 = attach/init bounded spin.  This
  // splits "trap never fired" from "trap fired but silently released".
  pub trap_phase: u32,
  pub spin_exit: u32,
  // In-target private mmap result (IO_OP_MMAP): the probe records the
  // returned base address here and `io_code` holds 0 or negative errno.
  // 4-byte unit so byte-identical offsets across x86_64 host / i686 probe.
  pub alloc_addr: u32,
  // High 32 bits of the mmap result (0 for a 32-bit target).  Split into two
  // 4-byte words so the offsets stay byte-identical across the x86_64 host
  // and i686 probe (identical design for both bitnesses).
  pub alloc_addr_hi: u32,
  // ── IO_OP_MMAP diagnostics ──────────────────────────────────────────────
  // `io_mmap_stage` is one of the `MMAP_STAGE_*` markers; `io_mmap_raw_*` is
  // the raw syscall return split into two 4-byte words (same reason as
  // `alloc_addr`: byte-identical offsets across the x86_64 host and the i686
  // probe).  Splitting it means a negative errno and a 64-bit base both
  // survive the crossing, which is the whole point — the host previously only
  // saw the *composed* result and could not tell an impossible 0 from a
  // result the probe never wrote.
  pub io_mmap_stage: u32,
  pub io_mmap_raw_lo: u32,
  pub io_mmap_raw_hi: u32,
  // TEMP-DIAG: SIGIO-handler pretcode-corruption stage ring.  The signal
  // handler records (stage, rsp, [rsp], &trampoline) every time diag_pretcode
  // fires; the host dumps the last 4 entries with the crash record.  4 slots
  // x 32 bytes = 128 bytes, all u32-aligned, no divergence across arches.
  pub diag_pc_count: u32,
  pub diag_pc_slots: [u8; 128],
  // TEMP-DIAG: recover-stub landing capture.  `rt_sigreturn_trampoline`
  // records, at its entry (right after the handler `ret` lands there) and
  // just before its trailing `ud2`, two 8-byte values:
  //   rec_cap_entry_w / rec_cap_tail_w  = the word at `[rsp-8]` at that
  //       instant — i.e. the exact pretcode the handler's `ret` popped from
  //       the frame (== the land-on value; subtract &trampoline for the byte
  //       offset a +7/+0x27-style corruption produces).  Capturing it at the
  //       stub entry pins down the landing address before any recovery code
  //       runs, and the tail capture re-reads it right before the SIGILL so
  //       the host can see whether the recover block itself shifted it.
  //   rec_cap_entry_rip / rec_cap_tail_rip = the absolute address of the
  //       capture instruction (constant identity marker for which capture
  //       fired, and lets the host recompute the trampoline base).
  // Split into u32 lo/hi pairs so the offsets stay byte-identical across the
  // x86_64 host and i686 probe (same pattern as every other tail field).
  pub rec_cap_entry_rip_lo: u32,
  pub rec_cap_entry_rip_hi: u32,
  pub rec_cap_entry_w_lo: u32,
  pub rec_cap_entry_w_hi: u32,
  pub rec_cap_tail_rip_lo: u32,
  pub rec_cap_tail_rip_hi: u32,
  pub rec_cap_tail_w_lo: u32,
  pub rec_cap_tail_w_hi: u32,
  // PARK straggler snapshot.  The target's service thread fills these on every
  // (re-)poke round while paused: `park_stragglers[0..park_stragglers_n]` holds
  // the tids that still had PARKED_TAB clear at that instant — i.e. the threads
  // that did not answer the SIGIO poke.  The host reads them when its park
  // deadline expires so it can report exactly WHO never parked and where each
  // straggler is blocked (state/wchan/SigBlk) instead of guessing from the
  // aggregate parked counter alone.  Single writer (service thread), read only
  // by the host after the deadline; no atomics needed.
  pub park_stragglers_n: u32,
  pub park_stragglers: [u32; 64],
  // PARK no-re-poke latch.  Once the host has inspected the straggler snapshot
  // and judged every unparked thread effectively frozen (blocked in-kernel with
  // the SIGIO poke queued behind a blocked mask), it sets this to 1 and the
  // service thread stops the ~250 ms re-poke stream.  That stream is what
  // drives nested SIGIO deliveries into the handler→trampoline window and
  // corrupts the delivered frame's `pretcode` (→ trampoline `ud2` → SIGILL).
  // Written by the host, read by the probe.  The probe resets it to 0 on the
  // next 0→1 park transition so a later pause always starts re-poking fresh.
  pub park_no_repoke: u32,
  pub overlay: OverlayState,
  // FATAL-dispatch post-mortem ring.  The probe's signal handler appends one
  // entry for EVERY fatal-class signal (SEGV/BUS/ILL/FPE) at each dispatch
  // decision (swallow / chain / record) before acting.  This is a wrap-around
  // ring, deliberately NOT first-wins: when a chained fault double-faults
  // inside Wine's ntdll handler and the process dies by a SIG_DFL re-raise —
  // or a SIGPIPE from the diagnostic writer — that never re-enters our
  // handler, the host still sees the last FAULT_RING_CAP dispatches that led
  // to the kill.  The host prints this ring with the BULK I/O TIMEOUT dump.
  pub fault_ring_head: u32,
  pub fault_ring: [FaultRingEntry; FAULT_RING_CAP],
  // Instruction bytes captured IN-TARGET by the probe's SIGTRAP handler at the
  // trap RIP.  Trace/export decodes from these instead of issuing a second
  // bulk-I/O round trip, which the probe's service thread cannot complete while
  // the trapping handler is still spinning for the host's ack.  Both fields are
  // appended at the very end so every existing host/probe offset is unchanged.
  // The copy is bounded to the page containing RIP, so the raw in-target read
  // cannot cross into an unmapped page (the page is mapped — we execute from it).
  pub trap_code_len: u32,
  pub trap_code: [u8; 16],
  pub trace_sw_bp_addr_lo: u32,
  pub trace_sw_bp_addr_hi: u32,
  pub trace_sw_bp_original: u32,
  pub trace_sw_bp_install: u32,
  pub trace_sw_bp_restore: u32,
  pub trace_sw_bp_active: u32,
  pub trace_sw_bp_hit: u32,
  pub diag_prod: AtomicU32,
  pub diag_cons: AtomicU32,
  pub diag_entries: [ProbeDiagEntry; DIAG_RING_CAP],
  pub trap_code_before_len: u32,
  pub trap_code_before: [u8; 256],
  pub hw_read_dr0_lo: u32,
  pub hw_read_dr0_hi: u32,
  pub hw_read_dr1_lo: u32,
  pub hw_read_dr1_hi: u32,
  pub hw_read_dr2_lo: u32,
  pub hw_read_dr2_hi: u32,
  pub hw_read_dr3_lo: u32,
  pub hw_read_dr3_hi: u32,
  pub hw_read_dr7_lo: u32,
  pub hw_read_dr7_hi: u32,
  pub hw_read_tid: u32,
  pub hw_read_valid: u32,
}

unsafe impl Send for SharedMem {}
unsafe impl Sync for SharedMem {}

impl SharedMem {
  pub const SHM_SIZE: usize = core::mem::size_of::<SharedMem>();

  pub fn is_valid(&self) -> bool { self.magic == SHM_MAGIC && self.version >= INTERNAL_VERSION }
}

// Header-region offsets must be identical for the x86_64 host and the i686
// probe (the injector's shellcode and shm_offsets rely on them).
const _: () = assert!(core::mem::offset_of!(SharedMem, event_ready) == 8);
const _: () = assert!(core::mem::offset_of!(SharedMem, ack) == 9);
const _: () = assert!(core::mem::offset_of!(SharedMem, exception_code) == 20);
const _: () = assert!(core::mem::offset_of!(SharedMem, exception_address) == 32);
const _: () = assert!(core::mem::offset_of!(SharedMem, process_id) == 48);
const _: () = assert!(core::mem::offset_of!(SharedMem, context) == 64);
const _: () = assert!(core::mem::offset_of!(SharedMem, debugger_ready) == 5240);
const _: () = assert!(core::mem::offset_of!(SharedMem, old_handlers) == 5248);

// Bulk I/O channel offsets must be byte-identical across x86_64 and i686.
// (Overall size differs by trailing alignment, which is fine: the host's
// x86_64 view sizes the allocation and the i686 probe's `io_data` fits.)
const _: () = assert!(core::mem::offset_of!(SharedMem, io_addr) == 6032);
const _: () = assert!(core::mem::offset_of!(SharedMem, io_len) == 6040);
const _: () = assert!(core::mem::offset_of!(SharedMem, io_data) == 6050);
const _: () = assert!(core::mem::size_of::<SharedMem>() >= 6050 + IO_BUF_SZ);
const _: () = assert!(core::mem::offset_of!(SharedMem, service_tid) == core::mem::offset_of!(SharedMem, io_data) + IO_BUF_SZ + 2);
const _: () = assert!(core::mem::offset_of!(SharedMem, fpu) == core::mem::offset_of!(SharedMem, service_tid) + 12);
const _: () = assert!(core::mem::size_of::<SharedMem>() >= core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ);
const _: () = assert!(core::mem::offset_of!(SharedMem, park_control) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ);
const _: () = assert!(core::mem::offset_of!(SharedMem, parked_count) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_ctl) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 8);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_state) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 12);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_pid) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 16);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_seq) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 20);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_ack) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 24);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_verified) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 28);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_skipped) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 32);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_errno) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 36);
const _: () = assert!(core::mem::offset_of!(SharedMem, trap_count) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 40);
const _: () = assert!(core::mem::offset_of!(SharedMem, trap_si_code) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 44);
const _: () = assert!(core::mem::offset_of!(SharedMem, trap_tid) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 48);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_n) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 52);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_first_tid) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 56);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_child_status) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 60);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_child_reaped) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 64);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_stage) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 68);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_seen) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 72);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_fork_ret) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 76);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_wait_ret0) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 80);
const _: () = assert!(core::mem::offset_of!(SharedMem, tracer_raw_tid) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 84);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_recorded) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 88);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_sig) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 92);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_si_code) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 96);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_addr) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 100);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_rip) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 104);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_tid) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 108);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_phase) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 112);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_rsp) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 116);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_stack_count) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 120);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_stack) == core::mem::offset_of!(SharedMem, fpu) + FPU_BUF_SZ + 124);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_stack) + FAULT_STACK_WORDS * 4 == core::mem::offset_of!(SharedMem, fault_frame_len));
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_frame) == core::mem::offset_of!(SharedMem, fault_frame_len) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_frame) + 0x400 == core::mem::offset_of!(SharedMem, fault_acts_rc));
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_acts) == core::mem::offset_of!(SharedMem, fault_acts_rc) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_acts) + 64 == core::mem::offset_of!(SharedMem, panic_has));
const _: () = assert!(core::mem::offset_of!(SharedMem, panic_has) == core::mem::offset_of!(SharedMem, fault_stack) + FAULT_STACK_WORDS * 4 + 4 + 0x400 + 68);
const _: () = assert!(core::mem::offset_of!(SharedMem, panic_line) == core::mem::offset_of!(SharedMem, panic_has) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, panic_path) == core::mem::offset_of!(SharedMem, panic_has) + 8);
const _: () = assert!(core::mem::offset_of!(SharedMem, panic_msg) == core::mem::offset_of!(SharedMem, panic_has) + 56);
const _: () = assert!(core::mem::offset_of!(SharedMem, panic_has) % 4 == 0);
const _: () = assert!(core::mem::offset_of!(SharedMem, alt_slot) == core::mem::offset_of!(SharedMem, fault_tid) + 1424);
const _: () = assert!(core::mem::offset_of!(SharedMem, install_stage) == core::mem::offset_of!(SharedMem, alt_slot) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, install_ok) == core::mem::offset_of!(SharedMem, alt_slot) + 8);
const _: () = assert!(core::mem::offset_of!(SharedMem, svc_stage) == core::mem::offset_of!(SharedMem, alt_slot) + 12);
const _: () = assert!(core::mem::offset_of!(SharedMem, svc_polls) == core::mem::offset_of!(SharedMem, alt_slot) + 16);
const _: () = assert!(core::mem::offset_of!(SharedMem, shm_fd) == core::mem::offset_of!(SharedMem, svc_polls) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, parked_expected) == core::mem::offset_of!(SharedMem, shm_fd) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, maps_gen) == core::mem::offset_of!(SharedMem, parked_expected) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, maps_count) == core::mem::offset_of!(SharedMem, parked_expected) + 8);
const _: () = assert!(core::mem::offset_of!(SharedMem, maps_req) == core::mem::offset_of!(SharedMem, parked_expected) + 12);
const _: () = assert!(core::mem::offset_of!(SharedMem, maps_status) == core::mem::offset_of!(SharedMem, parked_expected) + 16);
const _: () = assert!(core::mem::offset_of!(SharedMem, maps_table) == core::mem::offset_of!(SharedMem, parked_expected) + 20);
const _: () = assert!(core::mem::offset_of!(SharedMem, maps_paths) == core::mem::offset_of!(SharedMem, maps_table) + MAPS_TABLE_WORDS * 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, maps_gen) % 4 == 0);
const _: () = assert!(core::mem::offset_of!(SharedMem, maps_table) % 4 == 0);
// `io_prot` used to sit between the maps blob and the trap ground truth, and
// is gone: the probe now resolves the protection it restores out of its own
// `/proc/self/maps` read at write time, so the word the host used to tell it
// was both stale and unnecessary.  The trap fields moved up to take its place.
const _: () = assert!(core::mem::offset_of!(SharedMem, trap_phase) == core::mem::offset_of!(SharedMem, maps_paths) + MAPS_PATH_BUF);
const _: () = assert!(core::mem::offset_of!(SharedMem, spin_exit) == core::mem::offset_of!(SharedMem, trap_phase) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, alloc_addr) == core::mem::offset_of!(SharedMem, spin_exit) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, alloc_addr_hi) == core::mem::offset_of!(SharedMem, spin_exit) + 8);
const _: () = assert!(core::mem::offset_of!(SharedMem, alloc_addr) % 4 == 0);
const _: () = assert!(core::mem::offset_of!(SharedMem, io_mmap_stage) == core::mem::offset_of!(SharedMem, alloc_addr_hi) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, io_mmap_raw_lo) == core::mem::offset_of!(SharedMem, alloc_addr_hi) + 8);
const _: () = assert!(core::mem::offset_of!(SharedMem, io_mmap_raw_hi) == core::mem::offset_of!(SharedMem, alloc_addr_hi) + 12);
const _: () = assert!(core::mem::offset_of!(SharedMem, io_mmap_stage) % 4 == 0);
const _: () = assert!(core::mem::offset_of!(SharedMem, diag_pc_count) == core::mem::offset_of!(SharedMem, io_mmap_raw_hi) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, diag_pc_slots) == core::mem::offset_of!(SharedMem, io_mmap_raw_hi) + 8);
const _: () = assert!(core::mem::offset_of!(SharedMem, alloc_addr_hi) % 4 == 0);
const _: () = assert!(core::mem::offset_of!(SharedMem, rec_cap_entry_rip_lo) == core::mem::offset_of!(SharedMem, diag_pc_slots) + 128);
const _: () = assert!(core::mem::offset_of!(SharedMem, rec_cap_entry_rip_hi) == core::mem::offset_of!(SharedMem, diag_pc_slots) + 132);
const _: () = assert!(core::mem::offset_of!(SharedMem, rec_cap_entry_w_lo) == core::mem::offset_of!(SharedMem, diag_pc_slots) + 136);
const _: () = assert!(core::mem::offset_of!(SharedMem, rec_cap_entry_w_hi) == core::mem::offset_of!(SharedMem, diag_pc_slots) + 140);
const _: () = assert!(core::mem::offset_of!(SharedMem, rec_cap_tail_rip_lo) == core::mem::offset_of!(SharedMem, diag_pc_slots) + 144);
const _: () = assert!(core::mem::offset_of!(SharedMem, rec_cap_tail_rip_hi) == core::mem::offset_of!(SharedMem, diag_pc_slots) + 148);
const _: () = assert!(core::mem::offset_of!(SharedMem, rec_cap_tail_w_lo) == core::mem::offset_of!(SharedMem, diag_pc_slots) + 152);
const _: () = assert!(core::mem::offset_of!(SharedMem, rec_cap_tail_w_hi) == core::mem::offset_of!(SharedMem, diag_pc_slots) + 156);
const _: () = assert!(core::mem::offset_of!(SharedMem, park_stragglers_n) == core::mem::offset_of!(SharedMem, rec_cap_tail_w_hi) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, park_stragglers) == core::mem::offset_of!(SharedMem, rec_cap_tail_w_hi) + 8);
const _: () = assert!(core::mem::offset_of!(SharedMem, park_no_repoke) == core::mem::offset_of!(SharedMem, park_stragglers) + 256);
const _: () = assert!(core::mem::offset_of!(SharedMem, park_no_repoke) % 4 == 0);

// The overlay half sits at the very end of the region, after every offset above,
// so adding it did not move a single byte that the host and probe already
// agreed on.
const _: () = assert!(core::mem::offset_of!(SharedMem, overlay) == core::mem::offset_of!(SharedMem, park_no_repoke) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, overlay) % 4 == 0);

// The fatal-dispatch ring is a diagnostic append behind the overlay half; it
// must not overlap it.  (The exact byte is `overlay` size plus trailing
// alignment differences between the arches, so `>=` is the pinned fact; the
// ring writes go only through `offset_of!`, never hardcoded addresses.)
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_ring_head) >= core::mem::offset_of!(SharedMem, overlay) + core::mem::size_of::<OverlayState>());
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_ring_head) % 4 == 0);
const _: () = assert!(core::mem::offset_of!(SharedMem, fault_ring) == core::mem::offset_of!(SharedMem, fault_ring_head) + 4);
const _: () = assert!(core::mem::size_of::<SharedMem>() >= core::mem::offset_of!(SharedMem, fault_ring) + FAULT_RING_CAP * core::mem::size_of::<FaultRingEntry>());
// Trap-code capture sits behind the diagnostic ring; u32-then-u8 keeps its
// offsets byte-identical across x86_64 host and i686 probe.
const _: () = assert!(core::mem::offset_of!(SharedMem, trap_code_len) >= core::mem::offset_of!(SharedMem, fault_ring) + FAULT_RING_CAP * core::mem::size_of::<FaultRingEntry>());
const _: () = assert!(core::mem::offset_of!(SharedMem, trap_code_len) % 4 == 0);
const _: () = assert!(core::mem::offset_of!(SharedMem, trap_code) == core::mem::offset_of!(SharedMem, trap_code_len) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, trace_sw_bp_addr_lo) == core::mem::offset_of!(SharedMem, trap_code) + 16);
const _: () = assert!(core::mem::offset_of!(SharedMem, trace_sw_bp_addr_hi) == core::mem::offset_of!(SharedMem, trace_sw_bp_addr_lo) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, trace_sw_bp_original) == core::mem::offset_of!(SharedMem, trace_sw_bp_addr_lo) + 8);
const _: () = assert!(core::mem::offset_of!(SharedMem, trace_sw_bp_install) == core::mem::offset_of!(SharedMem, trace_sw_bp_addr_lo) + 12);
const _: () = assert!(core::mem::offset_of!(SharedMem, trace_sw_bp_restore) == core::mem::offset_of!(SharedMem, trace_sw_bp_addr_lo) + 16);
const _: () = assert!(core::mem::offset_of!(SharedMem, trace_sw_bp_active) == core::mem::offset_of!(SharedMem, trace_sw_bp_addr_lo) + 20);
const _: () = assert!(core::mem::offset_of!(SharedMem, trace_sw_bp_hit) == core::mem::offset_of!(SharedMem, trace_sw_bp_addr_lo) + 24);
const _: () = assert!(DIAG_RING_CAP.is_power_of_two());
const _: () = assert!(core::mem::size_of::<ProbeDiagEntry>() == 12 + DIAG_MSG_LEN);
const _: () = assert!(core::mem::offset_of!(SharedMem, diag_prod) == core::mem::offset_of!(SharedMem, trace_sw_bp_hit) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, diag_cons) == core::mem::offset_of!(SharedMem, diag_prod) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, diag_entries) == core::mem::offset_of!(SharedMem, diag_prod) + 8);
const _: () = assert!(core::mem::size_of::<SharedMem>() >= core::mem::offset_of!(SharedMem, diag_entries) + DIAG_RING_CAP * core::mem::size_of::<ProbeDiagEntry>());
const _: () = assert!(core::mem::offset_of!(SharedMem, trap_code_before_len) >= core::mem::offset_of!(SharedMem, diag_entries) + DIAG_RING_CAP * core::mem::size_of::<ProbeDiagEntry>());
const _: () = assert!(core::mem::offset_of!(SharedMem, trap_code_before_len) % 4 == 0);
const _: () = assert!(core::mem::offset_of!(SharedMem, trap_code_before) == core::mem::offset_of!(SharedMem, trap_code_before_len) + 4);
const _: () = assert!(core::mem::size_of::<SharedMem>() >= core::mem::offset_of!(SharedMem, trap_code_before) + 256);
const _: () = assert!(core::mem::offset_of!(SharedMem, hw_read_dr0_lo) == core::mem::offset_of!(SharedMem, trap_code_before) + 256);
const _: () = assert!(core::mem::offset_of!(SharedMem, hw_read_dr0_hi) == core::mem::offset_of!(SharedMem, hw_read_dr0_lo) + 4);
const _: () = assert!(core::mem::offset_of!(SharedMem, hw_read_dr7_hi) == core::mem::offset_of!(SharedMem, hw_read_dr0_lo) + 36);
const _: () = assert!(core::mem::offset_of!(SharedMem, hw_read_tid) == core::mem::offset_of!(SharedMem, hw_read_dr0_lo) + 40);
const _: () = assert!(core::mem::offset_of!(SharedMem, hw_read_valid) == core::mem::offset_of!(SharedMem, hw_read_dr0_lo) + 44);

// Inside the overlay half: the generation counter, the row count and the frame
// counter sit ahead of the flag, then the table.  All are atomic, so the table
// stays 4-byte aligned and a reader can touch `entries` without re-aligning
// anything.
const _: () = assert!(core::mem::offset_of!(OverlayState, generation) == 0);
const _: () = assert!(core::mem::offset_of!(OverlayState, used) == core::mem::offset_of!(OverlayState, generation) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, frames) == core::mem::offset_of!(OverlayState, used) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, visible) == core::mem::offset_of!(OverlayState, frames) + 4);
// `entries` is an array of 4-byte-aligned records, so it starts after three bytes
// of padding rather than immediately after the flag.
const _: () = assert!(core::mem::offset_of!(OverlayState, entries) == core::mem::offset_of!(OverlayState, visible) + 4);

// The command ring and telemetry sit *after* the entry table, so adding them
// moved no byte the host and overlay already agreed on: `visible` and `entries`
// keep their offsets, and only the diagnostic ring behind the overlay half
// shifts.
const _: () = assert!(core::mem::size_of::<OverlayEntry>() % 4 == 0);
const _: () = assert!(core::mem::offset_of!(OverlayState, shown) == core::mem::offset_of!(OverlayState, entries) + OVERLAY_MAX_ENTRIES * core::mem::size_of::<OverlayEntry>());
// `shown` is one byte, so the ring counters start in the padding that realigns
// them to 4 -- the same shape as `visible` ahead of `entries`.
const _: () = assert!(core::mem::offset_of!(OverlayState, cmd_prod) == core::mem::offset_of!(OverlayState, shown) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, cmd_cons) == core::mem::offset_of!(OverlayState, cmd_prod) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, cmds) == core::mem::offset_of!(OverlayState, cmd_cons) + 4);
const _: () = assert!(core::mem::size_of::<OverlayCmd>() % 4 == 0);
// The second operand is appended directly after the first: both are the same
// width, so the pair is contiguous and the record still ends 4-byte aligned.
const _: () = assert!(core::mem::offset_of!(OverlayCmd, text2) == core::mem::offset_of!(OverlayCmd, text) + OVERLAY_CMD_TEXT_LEN);
const _: () = assert!(core::mem::size_of::<OverlayCmd>() == 12 + 2 * OVERLAY_CMD_TEXT_LEN);
const _: () = assert!(core::mem::offset_of!(OverlayState, telemetry) == core::mem::offset_of!(OverlayState, cmds) + OVERLAY_CMD_RING * core::mem::size_of::<OverlayCmd>());
const _: () = assert!(core::mem::offset_of!(OverlayState, telemetry) % 4 == 0);

// The injection record is appended after the telemetry snapshot, so no byte the
// host and overlay already agreed on moves.  Its layout must be identical on
// both arches too: every field is a 4-byte unit or a byte array, and the whole
// record is 4-byte aligned, which is what keeps a `u64` address from being
// placed differently by the two ABIs.  The element sizes are pinned because a
// stray `u64` field would silently widen them on x86_64 only.
const _: () = assert!(core::mem::offset_of!(OverlayState, injection) == core::mem::offset_of!(OverlayState, telemetry) + core::mem::size_of::<OverlayTelemetry>());
// The dismiss key is appended after the injection record for the same reason the
// record follows the telemetry: nothing the host and overlay already agreed on
// moves, and the two arches place the single 4-byte unit identically.
const _: () = assert!(core::mem::offset_of!(OverlayState, dismiss_keysym) == core::mem::offset_of!(OverlayState, injection) + core::mem::size_of::<OverlayInjectionRecord>());
// The appearance pair is appended after the dismiss key for the same reason
// again: nothing already published moves, and both arches place the two 4-byte
// units identically, so the overlay reads them at the host's offsets.
const _: () = assert!(core::mem::offset_of!(OverlayState, opacity_permille) == core::mem::offset_of!(OverlayState, dismiss_keysym) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, theme) == core::mem::offset_of!(OverlayState, opacity_permille) + 4);
// The cursor pair, appended for the same reason as everything above it: both
// are hot-path fields the host re-publishes while the target runs, and neither
// may move an offset that is already being read.  `draw_cursor` and
// `cursor_style` are written as one pair and read as one pair, so `entered` is
// chained off the *style* rather than off `theme` -- there is no ordering
// requirement between the two, only that both are seen within a frame.
const _: () = assert!(core::mem::offset_of!(OverlayState, draw_cursor) == core::mem::offset_of!(OverlayState, theme) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, cursor_style) == core::mem::offset_of!(OverlayState, draw_cursor) + 4);
// The entry counter is appended after the theme for the same reason once more:
// nothing already published moves, and both arches place the 4-byte unit
// identically.  It has to sit here rather than beside `frames` because the head
// of the struct is pinned by the assertions above.
const _: () = assert!(core::mem::offset_of!(OverlayState, entered) == core::mem::offset_of!(OverlayState, cursor_style) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, studio_enabled) == core::mem::offset_of!(OverlayState, entered) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, studio_count) == core::mem::offset_of!(OverlayState, _studio_pad) + 3);
const _: () = assert!(core::mem::offset_of!(OverlayState, studio_seq) == core::mem::offset_of!(OverlayState, studio_count) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, studio_shapes) == core::mem::offset_of!(OverlayState, studio_seq) + 4);
// The cursor hotkey key is appended after the shape array: it is a hot-path
// field the host re-publishes on a rebind, and putting it at the tail moves no
// offset that is already being read.
const _: () = assert!(core::mem::offset_of!(OverlayState, cursor_keysym) == core::mem::offset_of!(OverlayState, studio_shapes) + core::mem::size_of::<[OverlayShape; OVERLAY_MAX_SHAPES]>());
// The masks follow their keysyms, so a hotkey is published as one pair of
// adjacent fields and the overlay reads both from the same cache line.
const _: () = assert!(core::mem::offset_of!(OverlayState, dismiss_mods) == core::mem::offset_of!(OverlayState, cursor_keysym) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, cursor_mods) == core::mem::offset_of!(OverlayState, dismiss_mods) + 4);
// The app-level hotkey table is appended after the masks: it is the last thing
// the host republishes on a bind change, so putting it at the tail moves no
// offset that is already being read.  `OverlayHotkey` is four 4-byte units, so
// the array starts where the count ends and the two arches place it identically.
const _: () = assert!(core::mem::size_of::<OverlayHotkey>() == 16);
const _: () = assert!(core::mem::offset_of!(OverlayState, hotkey_seq) == core::mem::offset_of!(OverlayState, cursor_mods) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, hotkey_count) == core::mem::offset_of!(OverlayState, hotkey_seq) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, hotkeys) == core::mem::offset_of!(OverlayState, hotkey_count) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayState, hotkeys) % 4 == 0);
const _: () = assert!(core::mem::align_of::<OverlayState>() == 4);
const _: () = assert!(core::mem::align_of::<OverlayInjectionRecord>() == 4);
const _: () = assert!(core::mem::size_of::<OverlayInjSlot>() == 24);
const _: () = assert!(core::mem::size_of::<OverlayInjHook>() == 52);

// Inside the telemetry snapshot: every field is a 4-byte unit so the payload is
// byte-identical on both arches, and the two byte arrays land where a reader
// expects them.
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, seq) == 0);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, attached) == 4);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_state) == 12);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_value) == 52);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, status) == 116);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, disasm) == 212);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, disasm) % 4 == 0);
// The scan picker's fields are appended after the disassembly rows: nothing
// already published moves, and the seven masks are the 4-byte units the two
// arches place identically before the two name tables.
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_panel) == core::mem::offset_of!(OverlayTelemetry, disasm) + core::mem::size_of::<[OverlayDisasm; OVERLAY_DISASM_ROWS]>());
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_types_numeric) == core::mem::offset_of!(OverlayTelemetry, scan_panel) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_types_aob) == core::mem::offset_of!(OverlayTelemetry, scan_types_numeric) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_needs_value) == core::mem::offset_of!(OverlayTelemetry, scan_types_aob) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_needs_value2) == core::mem::offset_of!(OverlayTelemetry, scan_needs_value) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_vtypes) == core::mem::offset_of!(OverlayTelemetry, scan_needs_value2) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_byte_types) == core::mem::offset_of!(OverlayTelemetry, scan_vtypes) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_type_names) == core::mem::offset_of!(OverlayTelemetry, scan_byte_types) + 4);
const _: () = assert!(core::mem::offset_of!(OverlayTelemetry, scan_vtype_names) == core::mem::offset_of!(OverlayTelemetry, scan_type_names) + OVERLAY_SCAN_ENUM_LEN * OVERLAY_TYPE_LEN);
const _: () = assert!(core::mem::size_of::<OverlayTelemetry>() % 4 == 0);
const _: () = assert!(core::mem::offset_of!(OverlayDisasm, text) == 12);
const _: () = assert!(core::mem::size_of::<OverlayDisasm>() % 4 == 0);

#[cfg(test)]
mod tests {
  extern crate std;

  use super::io_multi;

  /// The request/result table is the whole contract between host and probe:
  /// pin its shape so a field reorder cannot pass as an unrelated change.
  #[test]
  fn multi_request_round_trip() {
    let mut buf = [0u8; io_multi::table_end(2) + 8];
    let end = io_multi::write_request(&mut buf, &[(0x1234_5678_9abc_def0, 4), (0x2000, 16)]);
    assert_eq!(end, io_multi::table_end(2));
    assert_eq!(io_multi::read_count(&buf), Some(2));
    assert_eq!(io_multi::read_request(&buf, 0), (0x1234_5678_9abc_def0, 4));
    assert_eq!(io_multi::read_request(&buf, 1), (0x2000, 16));

    io_multi::write_result(&mut buf, 0, 24, 0, 4);
    io_multi::write_result(&mut buf, 1, 8, 14, 0);
    assert_eq!(io_multi::read_result(&buf, 0), (24, 0, 4));
    assert_eq!(io_multi::read_result(&buf, 1), (8, 14, 0));
  }

  /// A count that cannot fit the buffer is refused, not walked past its end.
  #[test]
  fn multi_count_beyond_the_buffer_is_refused() {
    let mut buf = [0u8; io_multi::table_end(2)];
    io_multi::write_request(&mut buf, &[(1, 1), (2, 1)]);
    buf[0..4].copy_from_slice(&(io_multi::MAX_RANGES as u32).to_ne_bytes());
    assert_eq!(io_multi::read_count(&buf), None);
  }

  /// The command record grew a second text operand, and both fields stay the
  /// same width so a `Between` scan can carry its upper bound.  A host built
  /// against the old record would read the first operand correctly and the rest
  /// of the ring at the wrong stride, which is why the version below changed.
  #[test]
  fn the_overlay_command_carries_two_text_operands() {
    use super::{OverlayCmd, OVERLAY_CMD_TEXT_LEN};
    use core::mem::{offset_of, size_of};
    assert_eq!(offset_of!(OverlayCmd, text2), offset_of!(OverlayCmd, text) + OVERLAY_CMD_TEXT_LEN);
    assert_eq!(size_of::<OverlayCmd>(), 12 + 2 * OVERLAY_CMD_TEXT_LEN);
  }

  /// A peer only adopts a resident probe whose region has this exact version,
  /// so the constant and the layout above have to move together.  Pinned so a
  /// later tail edit cannot forget the bump.
  #[test]
  fn the_region_version_covers_the_scan_picker_tables() {
    assert_eq!(super::INTERNAL_VERSION, 0x0001_002a);
    assert_eq!(super::OVERLAY_SCAN_ENUM_LEN, 11, "one name slot per ScanType and VType id");
  }

  #[test]
  fn probe_diag_ring_is_bounded_and_wraps_with_a_mask() {
    use super::{DIAG_MSG_LEN, DIAG_RING_CAP, ProbeDiagEntry};
    assert_eq!(DIAG_RING_CAP, 256);
    assert_eq!(DIAG_MSG_LEN, 192);
    assert_eq!(core::mem::size_of::<ProbeDiagEntry>(), 12 + DIAG_MSG_LEN);
    assert_eq!(300usize & (DIAG_RING_CAP - 1), 44);
  }

  #[test]
  fn trace_sw_bp_hit_accepts_kernel_si_code() {
    use super::{is_trace_sw_bp_hit, SI_KERNEL, TRAP_BRKPT};
    let bp = 0x50acb1u64;
    assert!(is_trace_sw_bp_hit(TRAP_BRKPT, 1, bp + 1, bp));
    assert!(is_trace_sw_bp_hit(SI_KERNEL, 1, bp + 1, bp));
    assert!(!is_trace_sw_bp_hit(2, 1, bp + 1, bp));
  }

  #[test]
  fn trace_sw_bp_hit_requires_active_and_exact_address() {
    use super::{is_trace_sw_bp_hit, SI_KERNEL};
    let bp = 0x50acb1u64;
    assert!(!is_trace_sw_bp_hit(SI_KERNEL, 0, bp + 1, bp));
    assert!(!is_trace_sw_bp_hit(SI_KERNEL, 1, bp + 2, bp));
    assert!(is_trace_sw_bp_hit(SI_KERNEL, 1, 0, u64::MAX));
  }

  #[test]
  fn trace_sw_int3_skip_never_applies_to_our_breakpoint() {
    use super::{SI_KERNEL, TRAP_BRKPT, trace_sw_skip_int3};
    assert!(trace_sw_skip_int3(TRAP_BRKPT, false));
    assert!(!trace_sw_skip_int3(TRAP_BRKPT, true));
    assert!(!trace_sw_skip_int3(SI_KERNEL, false));
    assert!(!trace_sw_skip_int3(SI_KERNEL, true));
    assert!(!trace_sw_skip_int3(2, false));
  }
}
