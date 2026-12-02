//! Host half of the overlay protocol.
//!
//! The injected library in the `overlay` crate draws whatever this module
//! publishes; this module never draws and never learns that ImGui exists.  The
//! two halves meet only in `shm_abi::OverlayState`.
//!
//! # The order that matters
//!
//! A tick is **collect, then publish**, never the other way round, and the
//! reason is a lost update rather than a cosmetic one:
//!
//! * The user clicks a checkbox.  The overlay files a request on the slot.
//! * The host's tick fires.
//! * If the host published first and drained afterwards, the request would
//!   still be there -- the per-slot handshake in `shm_abi` means a request is
//!   never clobbered by a publish pass.  But the *reverse* mistake is the real
//!   one: a host that reads its own freshly-published `active` values to
//!   decide what changed has nothing to compare against, and reports the
//!   user's click back as "the user turned this on" a second time, fighting the
//!   user on every tick.
//!
//! So a tick calls [`collect`] first and [`publish`] second, and the collected
//! requests are the only thing the caller applies.  There is no host-side shadow
//! copy of what it published to diff against, because a shadow copy is exactly
//! what reintroduces the race.  [`commands`] and [`publish_telemetry`] belong to
//! the same tick and the same direction: commands are read before anything is
//! written, telemetry after, so what the overlay reads back is the state its own
//! commands produced rather than the state from the frame before.
//!
//! This module deliberately publishes no single "sync everything" entry point.
//! The streams share a frame and an order, and a caller that could reach the
//! table without the command ring is a caller that would publish rows while
//! leaving a command unread -- so the composition lives with the host, in
//! `Muramasa`'s `ui::gtk::overlay`, where the row projection is.

use std::sync::atomic::Ordering;

use shm_abi::{
  OVERLAY_CMD_RING, OVERLAY_CMD_TEXT_LEN, OVERLAY_DESC_LEN, OVERLAY_DISASM_ROWS, OVERLAY_DISASM_TEXT_LEN, OVERLAY_HOTKEY_SLOTS, OVERLAY_MAX_ENTRIES, OVERLAY_MAX_SHAPES, OVERLAY_NAME_LEN, OVERLAY_OPACITY_UNSET,
  OVERLAY_SCAN_TEXT_LEN, OVERLAY_STATUS_LEN, OVERLAY_TYPE_LEN, OVERLAY_VALUE_LEN,
};

use super::internal::overlay_region;

/// The injection record the host writes when it injects the overlay.
///
/// Re-exported here so the scripting [`HostApi`] can name it without the
/// `script` crate taking a direct dependency on `shm_abi`.
///
/// [`HostApi`]: ../api/trait.HostApi.html
pub use shm_abi::OverlayInjectionRecord;

/// Re-exported so a host can size its scan pickers to the ABI's enumeration
/// width without taking a direct dependency on `shm_abi`.
pub use shm_abi::OVERLAY_SCAN_ENUM_LEN;

/// Re-exported so a host can name the overlay's appearance values -- the theme
/// ids and the opacity floor -- without taking a direct dependency on
/// `shm_abi`, the same reason [`OverlayInjectionRecord`] is re-exported above.
pub use shm_abi::{
  OVERLAY_CURSOR_ARROW, OVERLAY_CURSOR_COUNT, OVERLAY_CURSOR_CROSSHAIR, OVERLAY_CURSOR_DOT, OVERLAY_CURSOR_HAND, OVERLAY_CURSOR_NOT_ALLOWED, OVERLAY_CURSOR_RESIZE_ALL, OVERLAY_CURSOR_RESIZE_EW,
  OVERLAY_CURSOR_RESIZE_NESW, OVERLAY_CURSOR_RESIZE_NS, OVERLAY_CURSOR_RESIZE_NWSE, OVERLAY_CURSOR_SOLID_ARROW, OVERLAY_CURSOR_TEXT_INPUT, OVERLAY_OPACITY_DEFAULT, OVERLAY_OPACITY_MIN,
  OVERLAY_THEME_AMBER, OVERLAY_THEME_BLOOD, OVERLAY_THEME_COUNT, OVERLAY_THEME_DARK, OVERLAY_THEME_LIGHT, OVERLAY_THEME_MIDNIGHT, OVERLAY_THEME_TERMINAL, STUDIO_BASE_H, STUDIO_BASE_W,
};

/// One entry as the host describes it to the overlay.
///
/// Borrowed rather than owned because the caller already has the scroll list in
/// hand, and a tick runs often enough that cloning every name would dominate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayRow<'a> {
  pub name: &'a str,
  /// Second line under the checkbox: the entry's address.  May be empty, and
  /// is empty for entries that have no address -- a script has a name and a
  /// type and nothing to point at, and an address under it would be a number
  /// the row's own type says cannot exist.
  pub desc: &'a str,
  /// The entry's value type, as the host's list labels it.  Empty when the
  /// list hides the type label.
  pub typ: &'a str,
  /// The entry's current value, as the host's list would show it.  May be empty
  /// when the entry has no value to show.
  pub value: &'a str,
  /// Whether the overlay may toggle this entry right now.
  pub enabled: bool,
  /// Whether the overlay may write this entry's value.
  pub writable: bool,
  /// The entry's current state, as the host sees it.
  pub active: bool,
}

/// Copy `src` into a fixed-width, NUL-padded field.
///
/// The caller is responsible for having already fitted `src` (see [`clip`]);
/// this returns false rather than truncating, so a field can never be written
/// one byte past its end and into the next entry's name.
///
/// Strictly less than the field width, not less than or equal: a field filled
/// edge to edge has no terminator, and the reader stops at the first NUL, so
/// such an entry would decode as its full width plus whatever the next entry's
/// first bytes happen to be.
fn put_field(dst: &mut [u8], src: &str) -> bool {
  if src.len() >= dst.len() {
    return false;
  }
  dst.fill(0);
  dst[..src.len()].copy_from_slice(src.as_bytes());
  true
}

/// Read a fixed-width, NUL-padded field back as text.
///
/// The mirror of [`put_field`], and the reason both exist: shared memory is a
/// fixed-width record, so the reader stops at the first NUL rather than trusting
/// a length.  Invalid UTF-8 decodes to nothing rather than to a replacement
/// character, matching how the overlay reads the entry table.
fn take_field(bytes: &[u8]) -> &str {
  let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
  std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

/// Shorten `src` to at most `cap` bytes without splitting a codepoint.
///
/// Leaves room for the NUL terminator, which is why callers pass
/// `LEN - 1`.  A split codepoint would not just shorten the label: the overlay
/// decodes these bytes as UTF-8, so a split one is a decode failure that
/// blanks the entry entirely.
pub fn clip(src: &str, cap: usize) -> &str {
  if src.len() <= cap {
    return src;
  }
  // `floor_char_boundary` is the right cut: everything before it is a whole
  // number of codepoints, so the result is always valid UTF-8.
  src.get(..src.floor_char_boundary(cap)).unwrap_or("")
}

/// Take every toggle the overlay has requested, acknowledging each.
///
/// Acknowledging is what makes a slot writable again, so it happens for every
/// slot drained -- including one the caller then decides not to act on.  A
/// request the host declines to apply is still *received*; leaving it
/// unacknowledged would wedge that slot permanently.
///
/// Returns `(slot, active)` for each entry the overlay toggled since the last
/// call.  Slot numbers index the rows to be published this tick, so the caller
/// applies them to its own list without re-deriving identity.
pub fn collect() -> Result<Vec<(usize, bool)>, String> {
  let (_life, region) = overlay_region()?;
  let state = &mut region.overlay;
  // `used` is the only bound on the table; clamp it so a torn or stale value
  // cannot walk off the array.
  let count = (state.used.load(Ordering::Acquire) as usize).min(OVERLAY_MAX_ENTRIES);
  let mut out = Vec::new();
  for i in 0..count {
    let slot = &state.entries[i];
    let req = slot.req_seq.load(Ordering::Acquire);
    if req == slot.ack_seq.load(Ordering::Acquire) {
      continue;
    }
    out.push((i, slot.req_active.load(Ordering::Acquire)));
    slot.ack_seq.store(req, Ordering::Release);
  }
  Ok(out)
}

/// Slots to clear after a publish: the tail the last publish filled and this one
/// does not.
///
/// Returns an empty range when the list grew, never a reversed one.  A reversed
/// range is a slice-index panic, and the obvious way to reach it is a `previous`
/// read from the wrong field -- the generation counter, which lands on an
/// arbitrary value every tick and so is below `now` about half the time.
fn stale_slots(previous: usize, now: usize) -> core::ops::Range<usize> {
  stale_range(previous, now, OVERLAY_MAX_ENTRIES)
}

/// [`stale_slots`] for any fixed-capacity table.
///
/// The entry table and the studio's shape array are both "N of a fixed capacity,
/// republished whole", so they share the arithmetic rather than each carrying a
/// copy of it.
fn stale_range(previous: usize, now: usize, capacity: usize) -> core::ops::Range<usize> {
  let start = now.min(capacity);
  let end = previous.max(now).min(capacity);
  start..end
}

/// Write one published row into one slot.
///
/// Its own function because this is the write that fails *silently* when it
/// does not happen: `used` is bumped regardless, so a host that never copied
/// the names reports a published table just the same, and only the reader
/// notices -- it drops the all-zero slot as one that was never filled, leaving
/// an empty list against a `rows=N` health line. That is exactly the bug this
/// was split out of, and it hid behind `debug_assert!`, which expands to
/// nothing in a release build and so compiled the copy away precisely in the
/// profile that ships.
fn put_row(slot: &mut shm_abi::OverlayEntry, row: &OverlayRow<'_>) {
  // Names and addresses are clipped rather than rejected: a long address
  // expression or a generated entry name is still useful in the overlay, just
  // shorter.  A value is clipped for the same reason, but one that outgrows the
  // field is a row showing its first bytes rather than nothing at all.
  let name = clip(row.name, OVERLAY_NAME_LEN - 1);
  let desc = clip(row.desc, OVERLAY_DESC_LEN - 1);
  let typ = clip(row.typ, OVERLAY_TYPE_LEN - 1);
  let value = clip(row.value, OVERLAY_VALUE_LEN - 1);
  // The calls run unconditionally and only their results are asserted; wrapping
  // `put_field` itself in a `debug_assert!` would take the write with it.
  let wrote_name = put_field(&mut slot.name, name);
  let wrote_desc = put_field(&mut slot.desc, desc);
  let wrote_typ = put_field(&mut slot.typ, typ);
  let wrote_value = put_field(&mut slot.value, value);
  debug_assert!(wrote_name, "clip must leave room for the terminator");
  debug_assert!(wrote_desc, "clip must leave room for the terminator");
  debug_assert!(wrote_typ, "clip must leave room for the terminator");
  debug_assert!(wrote_value, "clip must leave room for the terminator");
  slot.enabled.store(row.enabled, Ordering::Release);
  slot.writable.store(row.writable, Ordering::Release);
  slot.active.store(row.active, Ordering::Release);
}

/// Write `rows` into the shared region and bump the generation counter.
///
/// Never touches `req_*` or `ack_seq`: the handshake in `shm_abi` depends on
/// the host leaving those alone, which is what makes a publish pass unable to
/// clobber an in-flight request.
pub fn publish(rows: &[OverlayRow<'_>]) -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  let state = &mut region.overlay;

  let n = rows.len().min(OVERLAY_MAX_ENTRIES);
  let previous = (state.used.load(Ordering::Acquire) as usize).min(OVERLAY_MAX_ENTRIES);
  for i in 0..n {
    put_row(&mut state.entries[i], &rows[i]);
  }
  // Blank slots the list no longer has, so a shrinking list does not leave the
  // previous run's names visible past the new end.
  for slot in state.entries[stale_slots(previous, n)].iter_mut() {
    slot.name.fill(0);
    slot.desc.fill(0);
    slot.typ.fill(0);
    slot.value.fill(0);
    slot.active.store(false, Ordering::Release);
    slot.enabled.store(false, Ordering::Release);
    slot.writable.store(false, Ordering::Release);
  }
  // Publish the row count before the generation bump: a reader that sees the new
  // generation is guaranteed to see both the rows and the count describing them.
  state.used.store(n as u32, Ordering::Release);
  // Generation bump last.  Bumped by a large odd stride rather than by one so a
  // reader that missed a tick cannot mistake "same as two ticks ago" for
  // "unchanged".
  state.generation.fetch_add(0x9E37_79B9, Ordering::AcqRel);
  state.visible.store(true, Ordering::Release);
  Ok(())
}

/// Whether an overlay is currently drawing inside the target.
///
/// False when nothing is attached, when the injected half never came up, or
/// when no render backend was compiled into it -- so the host can say which.
pub fn is_visible() -> bool {
  match overlay_region() {
    Ok((_life, region)) => region.overlay.visible.load(Ordering::Acquire),
    Err(_) => false,
  }
}

/// How many frames have reached the overlay since the target resumed.
///
/// Bumped by the overlay's present/acquire hooks, which any presenting target
/// runs every frame, so it is the one signal that says "the redirect is live
/// and the frame loop is reaching it" rather than "an image was mapped".  A
/// value that stays at its baseline across a few seconds means the target is
/// not rendering through the hooked call at all; no other host-side read can
/// tell that from a backend that failed to bind.  This is deliberately not
/// `visible`: the Vulkan build starts a render context unconditionally, so
/// `visible` turns true on inject even when nothing will ever be drawn.
pub fn frames() -> u32 {
  match overlay_region() {
    Ok((_life, region)) => region.overlay.frames.load(Ordering::Acquire),
    Err(_) => 0,
  }
}

/// How many rows the host's most recent publish pass wrote into the region.
///
/// Written by the host rather than the overlay, so it answers "is the host
/// publishing the scroll list right now" (an overlay sync tick running against
/// this region), which the overlay's drawing cannot.  Stays at zero when the
/// publish tick is not running or never resolves the region.
pub fn rows() -> u32 {
  match overlay_region() {
    Ok((_life, region)) => region.overlay.used.load(Ordering::Acquire),
    Err(_) => 0,
  }
}

/// How many times the overlay's present hook has been entered, drawn or not.
///
/// The companion to [`frames`], and the pair exists because one counter cannot
/// answer the question a host actually has: whether the redirect it just put in
/// place is the right one for this target.
///
/// `frames` says the overlay drew.  That is proof the redirect works, but its
/// absence proves nothing: the hook may never have fired (wrong backend), or it
/// may have fired and the frame not reached the GPU (right backend, not ready
/// yet), and `frames` reads the same either way.  `entered` separates them.
/// `entered` advancing while `frames` stays put means the target is calling the
/// hooked present and the overlay cannot service it -- positive evidence the
/// redirect is wrong for this target, which no amount of waiting for `frames`
/// could have established.
///
/// Both flat means the target simply did not present during the observation,
/// which says nothing about the redirect either way.
pub fn entered() -> u32 {
  match overlay_region() {
    Ok((_life, region)) => region.overlay.entered.load(Ordering::Acquire),
    Err(_) => 0,
  }
}

/// Record what an injection changed, so a host that did not perform it can undo
/// it.
///
/// The record lives in the target's region, not in this process, because the
/// region outlives the host: a relaunched Muramasa re-attaches to the same
/// region (through the probe's existing reconnect) and reads it back.  Written
/// only by the host that injected, and only while attached -- see
/// [`read_injection_record`] and [`clear_injection_record`].
pub fn write_injection_record(record: &shm_abi::OverlayInjectionRecord) -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  region.overlay.injection = *record;
  Ok(())
}

/// The injection record of the overlay currently in the target, if any.
///
/// `None` covers both "no region" and "no overlay injected": a record whose
/// magic does not match was never written or has been cleared, and either way
/// the host must treat the overlay as absent.
pub fn read_injection_record() -> Result<Option<shm_abi::OverlayInjectionRecord>, String> {
  let (_life, region) = overlay_region()?;
  let record = region.overlay.injection;
  if record.magic == shm_abi::OVERLAY_INJ_MAGIC {
    Ok(Some(record))
  } else {
    Ok(None)
  }
}

/// Forget the injection record after the overlay has been taken back out.
///
/// Must be called on every path that actually removes the overlay: a stale
/// record would make a later host believe an overlay is injected (and so refuse
/// to inject one) when in fact the present slots point at the real library
/// again.
pub fn clear_injection_record() -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  region.overlay.injection = shm_abi::OverlayInjectionRecord::NONE;
  Ok(())
}

/// Hide the overlay without detaching.
///
/// Clears `shown`, not `visible`: `visible` is the injected half's claim that it
/// got a render context up, so clearing it here would make the health check
/// report a failed context that is not.  The overlay obeys `shown` on its next
/// frame: it draws nothing, which leaves the target's frame alone, and it gives
/// the pointer and keyboard back, so hiding is also how the target becomes
/// playable again.
pub fn hide() -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  region.overlay.shown.store(false, Ordering::Release);
  Ok(())
}

/// Show the overlay after a [`hide`], which is also what hands it the input.
pub fn show() -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  region.overlay.shown.store(true, Ordering::Release);
  Ok(())
}

/// Whether the user currently wants the overlay on screen.
pub fn is_shown() -> bool {
  match overlay_region() {
    Ok((_life, region)) => region.overlay.shown.load(Ordering::Acquire),
    Err(_) => false,
  }
}

/// Tell the overlay which key dismisses it, so a rebind takes effect without
/// re-injecting it.
///
/// `keysym` is an X11 keysym and `mods` the X11 modifier mask it is bound with
/// (real modifiers only; the lock bits are the overlay's to ignore).  A zero
/// keysym records "no key configured", which the overlay reads as its built-in
/// default.  The mask is published with the keysym because the overlay withholds
/// a key only on an exact match: a `Control+Home` binding must leave plain
/// `Home` to the target, and "the keysym matched" is not enough to say that.
///
/// Fails with the same "no process attached" the show/hide calls do when there
/// is no region yet; the caller is expected to retry the next time the binds
/// change or the overlay is shown, so a missing region is not an error worth
/// surfacing.
pub fn set_dismiss_hotkey(keysym: u32, mods: u32) -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  region.overlay.dismiss_mods.store(mods, Ordering::Release);
  region.overlay.dismiss_keysym.store(keysym, Ordering::Release);
  Ok(())
}

/// The dismiss hotkey most recently published to the overlay; `(0, 0)` when none
/// has been written (or no region exists).
pub fn dismiss_hotkey() -> (u32, u32) {
  match overlay_region() {
    Ok((_life, region)) => (region.overlay.dismiss_keysym.load(Ordering::Acquire), region.overlay.dismiss_mods.load(Ordering::Acquire)),
    Err(_) => (0, 0),
  }
}

/// Tell the overlay which key toggles its drawn pointer, so that key works while
/// the overlay holds the keyboard -- and follows a rebind without a
/// re-injection.
///
/// A zero keysym records "no key configured"; the overlay then leaves the key
/// alone and the host's own binding is the only one that acts on it.  The mask
/// travels with the keysym for the reason given on [`set_dismiss_hotkey`].
pub fn set_cursor_hotkey(keysym: u32, mods: u32) -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  region.overlay.cursor_mods.store(mods, Ordering::Release);
  region.overlay.cursor_keysym.store(keysym, Ordering::Release);
  Ok(())
}

/// The cursor-toggle hotkey most recently published to the overlay; `(0, 0)`
/// when none has been written (or no region exists).
pub fn cursor_hotkey() -> (u32, u32) {
  match overlay_region() {
    Ok((_life, region)) => (region.overlay.cursor_keysym.load(Ordering::Acquire), region.overlay.cursor_mods.load(Ordering::Acquire)),
    Err(_) => (0, 0),
  }
}

/// One app-level hotkey published for the overlay to watch itself.
///
/// `row` is the host's index into its own `GlobalRow::all()`; the overlay echoes
/// it back in `OVERLAY_CMD_HOTKEY` rather than naming the function, so the two
/// halves never have to agree on a list of ids.  `consume` is the user's
/// "overlay captures hotkeys" choice: with it set the press is withheld from the
/// target, exactly like the overlay's own dismiss key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverlayHotkeyBind {
  pub keysym: u32,
  pub mods: u32,
  pub row: u32,
  pub consume: bool,
}

/// Publish the app-level hotkeys the overlay should watch while it is injected.
///
/// The overlay is the one half inside the target's input path, so it is the only
/// global hotkey source that still works while the overlay holds the keyboard or
/// the target's Xwayland is a private display.  The slots are written first, then
/// the count that bounds them, then the sequence a reader waits on; the overlay
/// copies the table only when that sequence changes.
///
/// Fails with the same "no process attached" the rest of the overlay calls do;
/// the caller retries on the next bind change or the next injection.
pub fn set_hotkeys(binds: &[OverlayHotkeyBind]) -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  let state = &mut region.overlay;
  let n = binds.len().min(OVERLAY_HOTKEY_SLOTS);
  for (slot, bind) in state.hotkeys[..n].iter_mut().zip(&binds[..n]) {
    *slot = shm_abi::OverlayHotkey {
      keysym: bind.keysym,
      mods: bind.mods,
      row: bind.row,
      flags: if bind.consume { shm_abi::OVERLAY_HOTKEY_CONSUME } else { 0 },
    };
  }
  for slot in state.hotkeys[n..].iter_mut() {
    *slot = shm_abi::OverlayHotkey { keysym: 0, mods: 0, row: 0, flags: 0 };
  }
  state.hotkey_count.store(n as u32, Ordering::Release);
  state.hotkey_seq.fetch_add(1, Ordering::AcqRel);
  Ok(())
}

/// The overlay's look: how opaque its panel is, which colour theme it draws it
/// in, and the pointer it draws over it.
///
/// Fields that change together from the user's point of view (one settings
/// section, one "apply" moment) and that the overlay needs together on every
/// frame, so they travel as one value rather than as separate writes the overlay
/// could catch half-updated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Appearance {
  /// Panel opacity in per-mille of fully opaque.  [`OVERLAY_OPACITY_UNSET`]
  /// until a host publishes one, which the overlay reads as "fully opaque" --
  /// never as "invisible", so a region the host has not configured yet still
  /// draws a usable panel.
  pub opacity_permille: u32,
  /// One of `shm_abi::OVERLAY_THEME_*`.  An id outside the published range is
  /// left alone here and resolved by the overlay, which is the half that owns
  /// the palettes and so owns the answer for an id it does not know.
  pub theme: u32,
  /// Whether the overlay draws the pointer as part of its own frame.
  ///
  /// Part of the appearance rather than a setting of its own because it decides
  /// whether the overlay contributes anything to the screen at a point the user
  /// is looking at, which is the same question the opacity answers.
  pub draw_cursor: bool,
  /// One of `shm_abi::OVERLAY_CURSOR_*`, read only while `draw_cursor` is set.
  /// Resolved by the overlay for the same reason the theme is: the shapes are
  /// drawn there, so an id this build does not know is answered there.
  pub cursor_style: u32,
}

impl Default for Appearance {
  fn default() -> Self {
    Self {
      opacity_permille: OVERLAY_OPACITY_UNSET,
      theme: OVERLAY_THEME_DARK,
      draw_cursor: true,
      cursor_style: OVERLAY_CURSOR_ARROW,
    }
  }
}

/// Publish the overlay's appearance so a change takes effect on the target's
/// next frame, without a re-injection.
///
/// The theme is stored as published rather than clamped to
/// `OVERLAY_THEME_COUNT`: the palettes live in the overlay, and a host newer
/// than the injected build must get "falls back to dark" from the half that
/// decides it rather than a clamp applied to a list this host cannot know is
/// the same list.  The cursor style is stored the same way, for the same
/// reason.  Fails like [`set_dismiss_hotkey`] when there is no region yet; the
/// caller retries on the next tick.
pub fn set_appearance(appearance: Appearance) -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  region.overlay.opacity_permille.store(appearance.opacity_permille, Ordering::Release);
  region.overlay.theme.store(appearance.theme, Ordering::Release);
  // A bool in Rust, three states on the wire: the host always has an opinion
  // (the setting is a bool), and the unset state exists only so a region no
  // host has written yet does not read as "off".  So this side only ever
  // publishes the two real states.
  let draw = if appearance.draw_cursor { shm_abi::OVERLAY_CURSOR_DRAW_ON } else { shm_abi::OVERLAY_CURSOR_DRAW_OFF };
  region.overlay.draw_cursor.store(draw, Ordering::Release);
  region.overlay.cursor_style.store(appearance.cursor_style, Ordering::Release);
  Ok(())
}

/// The appearance most recently published to the overlay, or
/// [`Appearance::default`] when none has been written (or no region exists).
pub fn appearance() -> Appearance {
  match overlay_region() {
    Ok((_life, region)) => {
      let draw = region.overlay.draw_cursor.load(Ordering::Acquire);
      Appearance {
        opacity_permille: region.overlay.opacity_permille.load(Ordering::Acquire),
        theme: region.overlay.theme.load(Ordering::Acquire),
        // Same rule the overlay applies, so a host reading back what it never
        // wrote reports the value the overlay is actually drawing with.
        draw_cursor: draw != shm_abi::OVERLAY_CURSOR_DRAW_OFF,
        cursor_style: region.overlay.cursor_style.load(Ordering::Acquire),
      }
    }
    Err(_) => Appearance::default(),
  }
}

/// Publish the studio's compiled shapes, and whether they should be drawn.
///
/// The shape array is written whole and the count and sequence last, so an
/// overlay that sees the new sequence is guaranteed to see the shapes that
/// belong to it.  The tail from a longer previous publish is blanked rather than
/// left behind, so a shrinking document does not keep drawing the shapes it no
/// longer has.
///
/// `enabled` is the user's separate show/hide for the studio's output; the
/// overlay panel has its own gate (`shown`) and the two must not be conflated.
/// Publishing both in one call keeps them describing the same document at the
/// same moment, which is the property a separate toggle call could not give.
pub fn publish_studio(shapes: &[shm_abi::OverlayShape], enabled: bool) -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  write_studio_shapes(&mut region.overlay, shapes);
  region.overlay.studio_enabled.store(enabled, Ordering::Release);
  Ok(())
}

/// Flip the studio's show/hide without republishing the shapes.
///
/// For the toggle paths -- the studio's own button and its hotkey -- where the
/// document has not changed and rewriting its whole shape array would be work
/// for nothing.
pub fn set_studio_enabled(enabled: bool) -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  region.overlay.studio_enabled.store(enabled, Ordering::Release);
  Ok(())
}

/// Whether the user currently wants the studio's output drawn in the target.
pub fn is_studio_enabled() -> bool {
  match overlay_region() {
    Ok((_life, region)) => region.overlay.studio_enabled.load(Ordering::Acquire),
    Err(_) => false,
  }
}

/// Write `shapes` into the region and bump the sequence.
///
/// Split out from [`publish_studio`] so the write order is visible in one place:
/// shapes first, then the count that bounds them, then the sequence a reader
/// waits on.
fn write_studio_shapes(state: &mut shm_abi::OverlayState, shapes: &[shm_abi::OverlayShape]) {
  let n = shapes.len().min(OVERLAY_MAX_SHAPES);
  let previous = (state.studio_count.load(Ordering::Acquire) as usize).min(OVERLAY_MAX_SHAPES);
  state.studio_shapes[..n].copy_from_slice(&shapes[..n]);
  for slot in state.studio_shapes[stale_range(previous, n, OVERLAY_MAX_SHAPES)].iter_mut() {
    *slot = shm_abi::OverlayShape::default();
  }
  state.studio_count.store(n as u32, Ordering::Release);
  state.studio_seq.fetch_add(1, Ordering::AcqRel);
}

/// One command the overlay filed for the host to act on.
///
/// `kind` is one of the `shm_abi::OVERLAY_CMD_*` constants, resolved to an
/// [`OverlayAction`] before dispatch.  The operands are the overlay echoing the
/// host's own enumerations back: a comparison and a value type for a scan.  They
/// are always explicit, because zero names a real comparison (`Unknown`) and a
/// real value type (`Bit8`); a command that has no use for them leaves them zero
/// and never reads them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayCommand {
  pub kind: u32,
  pub arg0: u32,
  pub arg1: u32,
  /// Command-specific text operand (the scan operand).  Empty when the command
  /// has none.
  pub text: String,
  /// The second text operand (only a `Between` scan uses it).
  pub text2: String,
}

/// What a command asks the host to do, with the protocol's numbers resolved.
///
/// The overlay writes one of `shm_abi`'s `OVERLAY_CMD_*` values; the host
/// matches on this instead, so the dispatcher never names a wire constant and a
/// kind from a newer overlay is `None` rather than "some number that happened to
/// equal `HIDE`".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlayAction {
  Pause,
  Resume,
  /// Start a new scan, throwing away the panel's current results.
  ScanNew,
  /// Rescan the panel's current results.
  ScanRescan,
  ScanStop,
  /// Return the panel to its initial state, exactly as its own Reset button
  /// does.  Nothing else is reset: the user picks the next scan afterwards.
  ScanReset,
  Hide,
  Show,
  StepIn,
  StepOver,
  StepOut,
  /// Set an entry's value.  The slot and the new value are not part of this
  /// variant on purpose: they are in the [`OverlayCommand`] the action came
  /// from, and carrying them here would mean every other dispatch site had to
  /// construct a variant it can never act on.
  SetValue,
  /// End the debugee.
  Terminate,
  /// End the debugee and relaunch it from a launch spec captured just before
  /// the terminate.  The relaunch is preflighted: an unreconstructable launch
  /// leaves the debugee running.
  Restart,
  /// The overlay's toolbar changed the pointer.  Like [`OverlayAction::SetValue`]
  /// the payload stays in the [`OverlayCommand`]: the shape is its `arg0` and
  /// the on/off state its `arg1`.
  SetCursor,
  /// The overlay saw one of the app-level hotkeys the host published.  The row
  /// index is the command's `arg0`; the host resolves it against its own table
  /// when it dispatches, so the overlay never carries an id it could not know.
  Hotkey,
}

impl OverlayCommand {
  /// The action this command names, or `None` for `NONE` and anything newer
  /// than this host knows.
  pub fn action(&self) -> Option<OverlayAction> {
    use shm_abi::*;
    Some(match self.kind {
      OVERLAY_CMD_PAUSE => OverlayAction::Pause,
      OVERLAY_CMD_RESUME => OverlayAction::Resume,
      OVERLAY_CMD_SCAN_NEW => OverlayAction::ScanNew,
      OVERLAY_CMD_SCAN_RESCAN => OverlayAction::ScanRescan,
      OVERLAY_CMD_SCAN_STOP => OverlayAction::ScanStop,
      OVERLAY_CMD_SCAN_RESET => OverlayAction::ScanReset,
      OVERLAY_CMD_HIDE => OverlayAction::Hide,
      OVERLAY_CMD_SHOW => OverlayAction::Show,
      OVERLAY_CMD_STEP_IN => OverlayAction::StepIn,
      OVERLAY_CMD_STEP_OVER => OverlayAction::StepOver,
      OVERLAY_CMD_STEP_OUT => OverlayAction::StepOut,
      OVERLAY_CMD_SET_VALUE => OverlayAction::SetValue,
      OVERLAY_CMD_TERMINATE => OverlayAction::Terminate,
      OVERLAY_CMD_RESTART => OverlayAction::Restart,
      OVERLAY_CMD_SET_CURSOR => OverlayAction::SetCursor,
      OVERLAY_CMD_HOTKEY => OverlayAction::Hotkey,
      _ => return None,
    })
  }
}

/// Which of the overlay's scan states the host's panels are in.
///
/// An enum rather than the wire number because the host's scanner tracks
/// "running" and "has results", not the protocol's four names, and the mapping
/// belongs on this side of the boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScanState {
  Idle,
  Running,
  Done,
}

/// One disassembly line the host publishes for the overlay to lay out.
///
/// The text is owned, unlike [`OverlayRow`]'s: the only source of these rows is
/// the debug window's virtual listing, which is a GTK model.  Its rows cannot be
/// borrowed past the call that read them, and what it holds is Pango markup
/// rather than the plain text a row here needs, so there is always a `String` to
/// build before the row exists.  A page is a few dozen short lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisasmLine {
  pub addr: u64,
  /// Marks the instruction the debugger is currently sitting on.
  pub current: bool,
  pub text: String,
}

/// Everything the overlay shows that is not the entry table.
#[derive(Debug, Clone, Copy)]
pub struct Telemetry<'a> {
  pub attached: bool,
  pub paused: bool,
  /// One status line under the overlay's header.  May be empty.
  pub status: &'a str,
  pub scan_state: ScanState,
  /// The panel's current comparison, as a `ScanType` id.
  pub scan_kind: u32,
  /// The panel's current value type, as a `VType` repr.
  pub scan_vtype: u32,
  /// 1 when the panel is in its initial phase.
  pub scan_initial: bool,
  /// Progress in `0.0..=1.0`.
  pub progress: f64,
  pub results: u64,
  /// The operand the scan panel currently holds.
  pub scan_value: &'a str,
  pub disasm: &'a [DisasmLine],
  /// A scanner panel exists.
  pub scan_panel: bool,
  /// Comparison ids the panel offers for a numeric scan in its current phase.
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
  pub scan_type_names: &'a [String],
  /// Display name per value-type repr, indexed by the repr.
  pub scan_vtype_names: &'a [String],
}

/// Take every command the overlay has filed, advancing the consumer.
///
/// Every command read is acknowledged, including one the caller then declines to
/// act on: an unread slot is an unwritable one, and the ring is the overlay's to
/// fill.  Nothing here blocks, so a command the caller ignores is simply gone and
/// the user files another.
pub fn commands() -> Result<Vec<OverlayCommand>, String> {
  let (_life, region) = overlay_region()?;
  let state = &mut region.overlay;
  let prod = state.cmd_prod.load(Ordering::Acquire);
  let cons = state.cmd_cons.load(Ordering::Acquire);
  // `wrapping_sub` because the counters are meant to wrap, and the clamp means a
  // torn producer value cannot make this walk past the ring.
  let pending = prod.wrapping_sub(cons).min(OVERLAY_CMD_RING as u32);
  let out = decode_commands(&state.cmds, cons, pending);
  state.cmd_cons.store(cons.wrapping_add(pending), Ordering::Release);
  Ok(out)
}

/// Decode `pending` commands starting at ring position `cons`.
///
/// Split out from [`commands`] so the ring arithmetic is testable without a live
/// shared-memory region, which is the only thing the wrapper needs.
fn decode_commands(cmds: &[shm_abi::OverlayCmd; OVERLAY_CMD_RING], cons: u32, pending: u32) -> Vec<OverlayCommand> {
  let mut out = Vec::with_capacity(pending as usize);
  for i in 0..pending {
    let slot = &cmds[(cons.wrapping_add(i) as usize) % OVERLAY_CMD_RING];
    out.push(OverlayCommand { kind: slot.kind, arg0: slot.arg0, arg1: slot.arg1, text: take_field(&slot.text).to_string(), text2: take_field(&slot.text2).to_string() });
  }
  out
}

/// Write the telemetry snapshot and bump its sequence.
///
/// Written every tick rather than diffed against a host-side shadow: a shadow
/// copy is exactly what reintroduces the "host fights the user" race the module
/// docs describe, and the payload is a couple of kilobytes into memory both
/// sides already have hot.
pub fn publish_telemetry(t: &Telemetry<'_>) -> Result<(), String> {
  let (_life, region) = overlay_region()?;
  let tel = &mut region.overlay.telemetry;
  write_telemetry(tel, t)?;
  // Sequence bump last: a reader that sees the new value is then guaranteed by
  // the release/acquire pair to see the payload that goes with it.
  tel.seq.fetch_add(1, Ordering::AcqRel);
  Ok(())
}

/// Fill a telemetry record from the host's snapshot.
///
/// Separate from [`publish_telemetry`] so the field mapping -- including the
/// capability masks and name tables the overlay's pickers are built from -- is
/// testable without a mapped overlay region.
fn write_telemetry(tel: &mut shm_abi::OverlayTelemetry, t: &Telemetry<'_>) -> Result<(), String> {
  tel.attached = u32::from(t.attached);
  tel.paused = u32::from(t.paused);
  tel.scan_state = match t.scan_state {
    ScanState::Idle => shm_abi::OVERLAY_SCAN_IDLE,
    ScanState::Running => shm_abi::OVERLAY_SCAN_RUNNING,
    ScanState::Done => shm_abi::OVERLAY_SCAN_DONE,
  };
  tel.scan_kind = t.scan_kind;
  tel.scan_vtype = t.scan_vtype;
  tel.scan_initial = u32::from(t.scan_initial);
  tel.scan_progress = (t.progress.clamp(0.0, 1.0) * 1000.0).round() as u32;
  tel.scan_results_lo = t.results as u32;
  tel.scan_results_hi = (t.results >> 32) as u32;

  if !put_field(&mut tel.scan_value, clip(t.scan_value, OVERLAY_SCAN_TEXT_LEN - 1)) {
    return Err("scan value did not fit the telemetry field".into());
  }
  if !put_field(&mut tel.status, clip(t.status, OVERLAY_STATUS_LEN - 1)) {
    return Err("status line did not fit the telemetry field".into());
  }

  tel.scan_panel = u32::from(t.scan_panel);
  tel.scan_types_numeric = t.scan_types_numeric;
  tel.scan_types_aob = t.scan_types_aob;
  tel.scan_needs_value = t.scan_needs_value;
  tel.scan_needs_value2 = t.scan_needs_value2;
  tel.scan_vtypes = t.scan_vtypes;
  tel.scan_byte_types = t.scan_byte_types;
  // Every id the enumeration can name gets its slot; a table that is short
  // leaves the rest blank rather than keeping the previous publish's name.
  for (i, slot) in tel.scan_type_names.iter_mut().enumerate() {
    let name = t.scan_type_names.get(i).map_or("", String::as_str);
    if !put_field(slot, clip(name, OVERLAY_TYPE_LEN - 1)) {
      return Err("scan comparison name did not fit the telemetry field".into());
    }
  }
  for (i, slot) in tel.scan_vtype_names.iter_mut().enumerate() {
    let name = t.scan_vtype_names.get(i).map_or("", String::as_str);
    if !put_field(slot, clip(name, OVERLAY_TYPE_LEN - 1)) {
      return Err("scan value-type name did not fit the telemetry field".into());
    }
  }

  let n = t.disasm.len().min(OVERLAY_DISASM_ROWS);
  for i in 0..n {
    let src = &t.disasm[i];
    let dst = &mut tel.disasm[i];
    dst.addr_lo = src.addr as u32;
    dst.addr_hi = (src.addr >> 32) as u32;
    dst.current = u32::from(src.current);
    if !put_field(&mut dst.text, clip(&src.text, OVERLAY_DISASM_TEXT_LEN - 1)) {
      return Err("disasm line did not fit the telemetry field".into());
    }
  }
  // Lines the list no longer has are blanked, so a shorter list does not leave
  // the previous run's addresses under the new one.
  for dst in tel.disasm[n..].iter_mut() {
    dst.addr_lo = 0;
    dst.addr_hi = 0;
    dst.current = 0;
    dst.text.fill(0);
  }
  tel.disasm_count = n as u32;
  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use shm_abi::OVERLAY_CMD_TEXT_LEN;

  /// A name one byte over the field must be shortened, not rejected: the entry
  /// still belongs in the list.
  #[test]
  fn a_name_one_byte_over_the_field_is_clipped_not_dropped() {
    let name = "n".repeat(OVERLAY_NAME_LEN);
    let clipped = clip(&name, OVERLAY_NAME_LEN - 1);
    assert_eq!(clipped.len(), OVERLAY_NAME_LEN - 1);
    let mut dst = [0u8; OVERLAY_NAME_LEN];
    assert!(put_field(&mut dst, clipped));
    assert_eq!(dst[OVERLAY_NAME_LEN - 1], 0, "no room left for the terminator");
  }

  /// Clipping must never split a codepoint, because the overlay decodes these
  /// bytes as UTF-8 and a split one blanks the entry rather than shortening it.
  #[test]
  fn clipping_never_splits_a_codepoint() {
    // Four-byte emoji, clipped to a cap that lands mid-character.
    let name = "\u{1F600}".repeat(8);
    for cap in 0..name.len() {
      let clipped = clip(&name, cap);
      assert!(clipped.len() <= cap, "clip returned {} bytes for a cap of {}", clipped.len(), cap);
      // Walking back to a boundary is what keeps this valid UTF-8.
      assert!(std::str::from_utf8(clipped.as_bytes()).is_ok());
    }
  }

  /// A field written at exactly full width has no room for the terminator, so
  /// `put_field` must refuse -- otherwise it would write one byte past the
  /// field and into the next entry's name.
  #[test]
  fn a_full_width_field_is_refused_rather_than_overrun() {
    let name = "n".repeat(OVERLAY_NAME_LEN);
    let mut dst = [7u8; OVERLAY_NAME_LEN];
    assert!(!put_field(&mut dst, &name));
    assert_eq!(dst, [7u8; OVERLAY_NAME_LEN], "a refused write still modified the field");
  }

  /// Clipping to `LEN - 1` and writing must always fit: this is the invariant
  /// `publish` asserts in debug builds, and it is the one that would otherwise
  /// corrupt the neighbouring entry silently in release.
  #[test]
  fn clipping_to_the_field_minus_one_always_fits_with_a_terminator() {
    let samples = ["", "x", &"n".repeat(OVERLAY_NAME_LEN), "\u{1F600}\u{1F600}", "\u{1F600}x"];
    for s in samples {
      let clipped = clip(s, OVERLAY_NAME_LEN - 1);
      let mut dst = [0u8; OVERLAY_NAME_LEN];
      assert!(put_field(&mut dst, clipped), "clip({:?}) did not fit", s);
    }
  }

  /// The row's text and state have to reach the slot, and the check has to be
  /// one a release build also performs.
  ///
  /// This is the regression test for `put_field` having been called from inside
  /// a `debug_assert!`: in release the call vanished, `used` still counted the
  /// slot, and the reader dropped the zeroed name as unfilled -- an empty list
  /// against a `rows=N` health line. Run this in release too
  /// (`cargo test --release -p dbg --lib`): that is the only profile where the
  /// original bug shows, which is why `cargo test` alone kept passing.
  #[test]
  fn a_published_row_writes_its_text_and_state_into_the_slot() {
    use std::sync::atomic::{AtomicBool, AtomicU32};

    let mut slot = shm_abi::OverlayEntry {
      active: AtomicBool::new(false),
      enabled: AtomicBool::new(false),
      req_active: AtomicBool::new(false),
      writable: AtomicBool::new(false),
      req_seq: AtomicU32::new(0),
      ack_seq: AtomicU32::new(0),
      name: [0; OVERLAY_NAME_LEN],
      desc: [0; OVERLAY_DESC_LEN],
      typ: [0; OVERLAY_TYPE_LEN],
      value: [0; OVERLAY_VALUE_LEN],
    };
    put_row(
      &mut slot,
      &OverlayRow { name: "money 1", desc: "0x1234", typ: "32-bit", value: "42", enabled: true, writable: true, active: true },
    );
    assert_eq!(take_field(&slot.name), "money 1");
    assert_eq!(take_field(&slot.desc), "0x1234");
    assert_eq!(take_field(&slot.typ), "32-bit");
    assert_eq!(take_field(&slot.value), "42");
    assert!(slot.active.load(Ordering::Acquire));
    assert!(slot.enabled.load(Ordering::Acquire));
    assert!(slot.writable.load(Ordering::Acquire));
  }

  /// The four text fields are the ones a row draws from, and a value that does
  /// not fit the field must still leave the field readable rather than running
  /// into the next entry's bytes.  `put_field` refuses a string that outgrows
  /// its field, so the clip is what stops the write, not the assertion.
  #[test]
  fn a_long_value_is_clipped_and_never_overflows_its_field() {
    use std::sync::atomic::{AtomicBool, AtomicU32};

    let mut slot = shm_abi::OverlayEntry {
      active: AtomicBool::new(false),
      enabled: AtomicBool::new(false),
      req_active: AtomicBool::new(false),
      writable: AtomicBool::new(false),
      req_seq: AtomicU32::new(0),
      ack_seq: AtomicU32::new(0),
      name: [0; OVERLAY_NAME_LEN],
      desc: [0; OVERLAY_DESC_LEN],
      typ: [0; OVERLAY_TYPE_LEN],
      value: [0; OVERLAY_VALUE_LEN],
    };
    let long = "v".repeat(OVERLAY_VALUE_LEN * 2);
    let mut row = OverlayRow { name: "money 1", desc: "", typ: "string", value: &long, enabled: true, writable: true, active: true };
    put_row(&mut slot, &row);
    assert_eq!(take_field(&slot.value).len(), OVERLAY_VALUE_LEN - 1);
    // The field still ends in a NUL, so the next entry cannot be read as part
    // of this one's value.
    assert_eq!(slot.value[OVERLAY_VALUE_LEN - 1], 0);

    // A script has a name and a type and no address; publishing it that way
    // must leave `desc` empty rather than inventing one.
    row.desc = "";
    row.value = "";
    row.typ = "script";
    put_row(&mut slot, &row);
    assert_eq!(take_field(&slot.desc), "");
    assert_eq!(take_field(&slot.value), "");
    assert_eq!(take_field(&slot.typ), "script");
  }

  /// The scan pickers live in the overlay but every rule behind them lives on
  /// the host, so the publish has to carry the masks and name tables intact.
  /// The tables always cover the ABI's enumeration width, and a later publish
  /// with a shorter table blanks the unused slots instead of leaving the
  /// previous names in place.
  #[test]
  fn telemetry_carries_the_scan_picker_masks_and_names() {
    let types: Vec<String> = (0..OVERLAY_SCAN_ENUM_LEN).map(|id| format!("type{id}")).collect();
    let vtypes: Vec<String> = (0..OVERLAY_SCAN_ENUM_LEN).map(|id| format!("vt{id}")).collect();
    let t = Telemetry {
      attached: true,
      paused: false,
      status: "",
      scan_state: ScanState::Done,
      scan_kind: 4,
      scan_vtype: 7,
      scan_initial: false,
      progress: 0.5,
      results: 3,
      scan_value: "42",
      disasm: &[],
      scan_panel: true,
      scan_types_numeric: 0b1_0101,
      scan_types_aob: 0b10,
      scan_needs_value: 0b1_0100,
      scan_needs_value2: 0b1_0000,
      scan_vtypes: 0b1_1111_1111,
      scan_byte_types: 0b11_0000_0000,
      scan_type_names: &types,
      scan_vtype_names: &vtypes,
    };

    // SAFETY: every field is an integer, an array of integers or an atomic of
    // one, and all-zero is a valid value for each.
    let mut tel = unsafe { core::mem::zeroed::<shm_abi::OverlayTelemetry>() };
    write_telemetry(&mut tel, &t).expect("telemetry fits");
    assert_eq!(tel.scan_panel, 1);
    assert_eq!(tel.scan_types_numeric, 0b1_0101);
    assert_eq!(tel.scan_types_aob, 0b10);
    assert_eq!(tel.scan_needs_value, 0b1_0100);
    assert_eq!(tel.scan_needs_value2, 0b1_0000);
    assert_eq!(tel.scan_vtypes, 0b1_1111_1111);
    assert_eq!(tel.scan_byte_types, 0b11_0000_0000);
    assert_eq!(take_field(&tel.scan_type_names[4]), "type4");
    assert_eq!(take_field(&tel.scan_vtype_names[7]), "vt7");

    let short: Vec<String> = Vec::new();
    let empty = Telemetry { scan_type_names: &short, scan_vtype_names: &short, ..t };
    write_telemetry(&mut tel, &empty).expect("an empty table fits");
    assert_eq!(take_field(&tel.scan_type_names[4]), "", "a short table must not keep the previous name");
    assert_eq!(take_field(&tel.scan_vtype_names[7]), "");
  }

  /// A list that grew has no stale tail to clear, and the range must still be a
  /// valid slice: `previous` coming back below `now` is the case that panicked
  /// the whole app on the first scroll tick after an overlay sync.
  #[test]
  fn a_grown_list_blanks_nothing() {
    assert_eq!(stale_slots(0, 3), 3..3);
    assert_eq!(stale_slots(3, 3), 3..3);
    assert_eq!(stale_slots(2, 7), 7..7);
  }

  /// A shrinking list blanks exactly the tail the last publish left behind.
  #[test]
  fn a_shrunk_list_blanks_the_tail_it_no_longer_has() {
    assert_eq!(stale_slots(9, 4), 4..9);
    assert_eq!(stale_slots(OVERLAY_MAX_ENTRIES, 0), 0..OVERLAY_MAX_ENTRIES);
  }

  /// A corrupt `previous` must not produce a range the table cannot hold,
  /// whichever way it is wrong.
  #[test]
  fn a_corrupt_previous_count_stays_inside_the_table() {
    for previous in [0u32, 1, OVERLAY_MAX_ENTRIES as u32, u32::MAX] {
      let previous = (previous as usize).min(OVERLAY_MAX_ENTRIES);
      for now in [0usize, 1, 5, OVERLAY_MAX_ENTRIES] {
        let range = stale_slots(previous, now);
        assert!(range.start <= range.end, "reversed range {range:?} from previous={previous} now={now}");
        assert!(range.end <= OVERLAY_MAX_ENTRIES, "{range:?} runs off the table");
      }
    }
  }

  /// The shape array shares the entry table's arithmetic but not its capacity,
  /// so the cap has to be the one that was passed rather than a constant:
  /// blanking a shape with an entry-sized bound would leave the tail of a
  /// shrunken document on screen.
  #[test]
  fn a_shrunk_shape_list_blanks_exactly_its_own_tail() {
    assert_eq!(stale_range(6, 2, 8), 2..6);
    assert_eq!(stale_range(6, 2, 4), 2..4, "a previous count past the capacity is clamped");
    assert_eq!(stale_range(2, 6, 8), 6..6, "a grown list blanks nothing");
    assert_eq!(stale_range(0, 0, 0), 0..0);
  }

  /// The ring read wraps at the end rather than running off the array.  That is
  /// the whole point of indexing by `cons % RING`: `cons` is free to be past the
  /// end, and it starts past the end as soon as the first pass is consumed.
  #[test]
  fn draining_a_ring_wraps_past_the_end() {
    let empty = shm_abi::OverlayCmd { kind: 0, arg0: 0, arg1: 0, text: [0u8; OVERLAY_CMD_TEXT_LEN], text2: [0u8; OVERLAY_CMD_TEXT_LEN] };
    let mut cmds = [empty; OVERLAY_CMD_RING];
    cmds[OVERLAY_CMD_RING - 1] = shm_abi::OverlayCmd { kind: 7, arg0: 1, arg1: 2, text: [0u8; OVERLAY_CMD_TEXT_LEN], text2: [0u8; OVERLAY_CMD_TEXT_LEN] };
    cmds[0] = shm_abi::OverlayCmd { kind: 8, arg0: 3, arg1: 4, text: [0u8; OVERLAY_CMD_TEXT_LEN], text2: [0u8; OVERLAY_CMD_TEXT_LEN] };
    assert!(put_field(&mut cmds[0].text, "hello"));
    assert!(put_field(&mut cmds[0].text2, "upper bound"));

    let out = decode_commands(&cmds, OVERLAY_CMD_RING as u32 - 1, 2);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].kind, 7);
    assert_eq!(out[0].arg0, 1);
    assert_eq!(out[0].arg1, 2);
    assert_eq!(out[0].text, "");
    assert_eq!(out[0].text2, "");
    assert_eq!(out[1].kind, 8);
    assert_eq!(out[1].text, "hello");
    assert_eq!(out[1].text2, "upper bound");
  }

  /// Draining nothing reads nothing, whatever the ring holds: a `pending` of zero
  /// is the steady state on a quiet frame and must not fault.
  #[test]
  fn draining_nothing_reads_nothing() {
    let empty = shm_abi::OverlayCmd { kind: 9, arg0: 0, arg1: 0, text: [0u8; OVERLAY_CMD_TEXT_LEN], text2: [0u8; OVERLAY_CMD_TEXT_LEN] };
    let cmds = [empty; OVERLAY_CMD_RING];
    assert!(decode_commands(&cmds, 5, 0).is_empty());
  }

  /// The command text field is fixed-width and NUL-padded, and invalid UTF-8
  /// decodes to nothing rather than to a replacement character -- the same rule
  /// the entry table's names follow.
  #[test]
  fn a_command_field_decodes_to_its_terminator_or_to_nothing() {
    assert_eq!(take_field(&[0u8; OVERLAY_CMD_TEXT_LEN]), "");
    assert_eq!(take_field(b"scan\x00 junk"), "scan");
    assert_eq!(take_field(&[0xff, 0xfe, 0x00]), "");
    assert_eq!(take_field(b"no terminator"), "no terminator");
  }

  /// Every kind this host knows resolves to its own action, and the two kinds
  /// that are not actions resolve to nothing.  The dispatcher matches on the
  /// action, so a kind that fell through to the wrong arm would fire the wrong
  /// command -- a `HIDE` read as `PAUSE` parks the target.
  #[test]
  fn every_known_command_kind_resolves_to_a_distinct_action() {
    let commands = [
      (shm_abi::OVERLAY_CMD_PAUSE, OverlayAction::Pause),
      (shm_abi::OVERLAY_CMD_RESUME, OverlayAction::Resume),
      (shm_abi::OVERLAY_CMD_SCAN_NEW, OverlayAction::ScanNew),
      (shm_abi::OVERLAY_CMD_SCAN_RESCAN, OverlayAction::ScanRescan),
      (shm_abi::OVERLAY_CMD_SCAN_STOP, OverlayAction::ScanStop),
      (shm_abi::OVERLAY_CMD_SCAN_RESET, OverlayAction::ScanReset),
      (shm_abi::OVERLAY_CMD_HIDE, OverlayAction::Hide),
      (shm_abi::OVERLAY_CMD_SHOW, OverlayAction::Show),
      (shm_abi::OVERLAY_CMD_STEP_IN, OverlayAction::StepIn),
      (shm_abi::OVERLAY_CMD_STEP_OVER, OverlayAction::StepOver),
      (shm_abi::OVERLAY_CMD_STEP_OUT, OverlayAction::StepOut),
      (shm_abi::OVERLAY_CMD_SET_VALUE, OverlayAction::SetValue),
      (shm_abi::OVERLAY_CMD_TERMINATE, OverlayAction::Terminate),
      (shm_abi::OVERLAY_CMD_RESTART, OverlayAction::Restart),
      (shm_abi::OVERLAY_CMD_SET_CURSOR, OverlayAction::SetCursor),
      (shm_abi::OVERLAY_CMD_HOTKEY, OverlayAction::Hotkey),
    ];
    let command = |kind| OverlayCommand { kind, arg0: 0, arg1: 0, text: String::new(), text2: String::new() };
    let mut seen = Vec::new();
    for (kind, expected) in commands {
      assert_eq!(command(kind).action(), Some(expected), "kind {kind} did not resolve");
      assert!(!seen.contains(&expected), "{expected:?} is reachable from two kinds");
      seen.push(expected);
    }
    assert_eq!(seen.len(), commands.len());
    // The empty slot is never dispatched, and a kind from a newer overlay is not
    // mistaken for one of ours.
    assert_eq!(command(shm_abi::OVERLAY_CMD_NONE).action(), None);
    assert_eq!(command(u32::MAX).action(), None);
  }
}
