//! Our first plugin: the script templates, grown into real generators.
//!
//! # What it is
//!
//! A component that answers three questions. Two of them are silent -- what
//! revision are you, what do you offer -- and the third is not: render this
//! one, which stops to ask the user two things first. Everything a template
//! needs to know about the machine it renders for comes from
//! `black-box:plugins/host`, whose seventeen functions are the whole interface
//! a render is allowed to touch. Two of them put a window in front of a person;
//! the other fifteen answer facts about an attached debug snapshot, and a
//! machine with nothing attached answers empty.
//!
//! # What a render does
//!
//! A render performs the substitution the reference tool performs, in the same
//! order:
//!
//!   1. Ask *where*. The box is seeded with the address of the picked
//!      selection, and whatever comes back is run through `resolve-address`,
//!      which understands `"mod"+0xOFF`, `mod+OFF`, plain hex and symbol names.
//!      An address that resolves to zero is a warning and an empty render:
//!      inserting nothing is the only honest answer to a script that would not
//!      know where its own jump goes.
//!   2. Ask *what to call it*. The box is seeded with the symbol at the
//!      address, or `my_script`. The answer is stripped of whitespace and
//!      checked the way the reference tool checks it: it must not be empty,
//!      must not be the word `inject`, and must not already name something the
//!      machine can resolve. Each failed check re-asks; each Cancel aborts
//!      with nothing. One template (`Functions`) generates no symbol and
//!      never asks.
//!   3. Fill. Every `%placeholder%` a body carries is computed from the
//!      machine facts about the resolved address: the byte signature, the run
//!      of instructions a 5-byte jump would destroy and the `reassemble` lines
//!      that undo that, the ORIGINAL CODE window the `[Disable]` section
//!      documents. The whole body is substituted first, then split back into
//!      its `<<INFO>>` / `<<ENABLE>>` / `<<DISABLE>>` sections and re-joined
//!      with `[Enable]`/`[Disable]` headers -- splitting first and substituting
//!      inside each section would re-run the walk for every template.
//!
//! # The exports and the imports are written out by hand, and that is a choice
//!
//! The usual way to build a Rust guest is a `wit-bindgen` proc macro that emits
//! the canonical lowering and the `component-type` custom section. That macro is
//! not reachable from this repository's toolchain, so both of those things are
//! written here instead: the lowering by hand, and the custom section by the
//! build step in `script/build.rs`, which calls the same encoder the ABI gates
//! use.
//!
//! Writing the lowering by hand is only defensible because it is *checked*.
//! `script/tests/plugin_gate.rs` compares the offsets, element size and alignment
//! written here against the ones `wit-bindgen` itself emits for the same WIT, and
//! `script/tests/plugin_dialog_c.rs` builds a C guest from the same WIT and has
//! the host actually serve it, so a hand-written signature that disagrees with
//! the generator's is a failing test rather than a trap in a user's editor.
//!
//! # Why the wire types are spelled out rather than borrowed
//!
//! The canonical ABI is a flat calling convention over linear memory: a string is
//! a pointer and a length, a `list<T>` is a pointer and an element count, and a
//! record is its fields laid end to end. Rust's own types have neither layout, so
//! every type below is a `#[repr(C)]` stand-in whose size and alignment the gate
//! checks. The comment on each one says what gets wrong if it is wrong, because
//! the failure of a wrong offset is a plausible wrong answer rather than a
//! failure: the host multiplies a wrong element size and reads past the end of
//! the array, and gets a template with a name in the wrong field.
//!
//! # Where the memory comes from
//!
//! Two regions, and the difference between them is the whole reason this file
//! still has no allocator.
//!
//!   * Data handed *out* -- the version string, the template array, the template
//!     names -- is borrowed out of read-only data that existed before `main`. The
//!     host copies during the call and is finished with it, so nothing is ever
//!     freed and there is nothing to own.
//!
//!   * The rendered *text* cannot be borrowed, because it depends on what the
//!     user just typed. It is built into a static arena, one per instance,
//!     rewritten from the start on every call. The host copies the result during
//!     the call and does not retain it, so a region that is reused is safe -- and
//!     reusing it is what keeps this guest from needing an allocator at all.
//!
//! One thing did have to change, and it is worth stating because it contradicts
//! what the file used to say. `cabi_realloc` used to be absent, and the reason
//! was that a guest that only ever *gives* strings away never allocates. Asking a
//! question breaks that: the host has to put every answer and every fact
//! somewhere the guest can read it, and the only place a guest can be written to
//! is memory the guest itself provided. So the host calls the guest's
//! `cabi_realloc`, and this guest has to export one. A bump allocator over a
//! static array is enough -- see `cabi_realloc` -- and it still is not a general
//! allocator: it never frees, and it is reset at the start of every render,
//! which is safe for the same reason the output buffer is reused.

#![no_std]

// The data this plugin serves. `TEMPLATES` carries a `body` per template, which
// is not part of what the host is told -- see `render` -- but is what a render
// turns into text.
mod templates;
use templates::TEMPLATES;

// ── What crosses the boundary ──────────────────────────────────────────────

/// A component-model string: a pointer and a length, and specifically not
/// NUL-terminated. On `wasm32` a pointer is 4 bytes, so this is 8 bytes at
/// 4-byte alignment.
///
/// The length is in bytes and excludes any terminator, which is why every
/// producer below takes a `&str` rather than a C string: a NUL-terminated copy
/// would either over-report the length by one or need a second buffer with a
/// different owner.
#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct WireStr {
  ptr: u32,
  len: u32,
}

/// `record template` is three strings in declaration order: 24 bytes, 4-byte
/// alignment.
///
/// The element size is what the host multiplies by to index the returned array,
/// so it is not a detail. A wrong value walks off the end of the array on the
/// second element and yields a plausible-looking wrong template rather than a
/// failure -- which is why the size is asserted against the generator's own in
/// `plugin_gate.rs` and not merely written down here.
#[repr(C, align(4))]
#[derive(Clone, Copy)]
struct WireTemplate {
  name: WireStr,
  shortcut: WireStr,
  language: WireStr,
}

/// What a `list<T>` or `string` return points at: a pointer and an element
/// count. Both are written through the return pointer, never returned by value.
#[repr(C, align(4))]
struct WireRet {
  ptr: u32,
  len: u32,
}

/// `option<string>` as the canonical ABI lays one out: a 4-byte discriminant,
/// then the payload at offset 4 because the payload is 4-aligned and the
/// discriminant is 4 bytes wide. Twelve bytes in all.
///
/// `disc` is 0 for `none` and 1 for `some`, which is the case order the
/// canonical ABI assigns: it numbers a variant's cases in declaration order, and
/// `option` declares `none` first. A guest that guessed 1-for-none would read
/// every cancelled question as an answer whose first byte is a length.
#[repr(C, align(4))]
struct WireOptionStr {
  disc: u32,
  ptr: u32,
  len: u32,
}

/// `static` plus `UnsafeCell` rather than `static mut`, because Rust 2024 turned
/// references to `static mut` into a hard error, and because this way the
/// aliasing story is explicit rather than asserted: a component instance is
/// called from one thread, so there is never a second accessor in flight.
struct SyncCell<T>(core::cell::UnsafeCell<T>);

// SAFETY: no shared memory is imported and the module starts no threads, so the
// only accessor is the one that called in, and it finishes writing before it
// hands the pointer out.
unsafe impl<T> Sync for SyncCell<T> {}

/// A byte array with an alignment the allocator can actually satisfy.
///
/// `align(8)` rather than `align(4)` because a bump allocator rounds the *start*
/// of the next allocation up from the requested alignment, and the first
/// allocation starts at the base of the region. A region with alignment 1 can
/// only ever satisfy alignment 1, and a `string` handed back at an odd address
/// is a guest that reads its own first byte as a length.
#[repr(C, align(8))]
struct Aligned<const N: usize>([u8; N]);

const EMPTY: WireTemplate = WireTemplate {
  name: WireStr { ptr: 0, len: 0 },
  shortcut: WireStr { ptr: 0, len: 0 },
  language: WireStr { ptr: 0, len: 0 },
};

static VERSION_RET: SyncCell<WireRet> = SyncCell(core::cell::UnsafeCell::new(WireRet { ptr: 0, len: 0 }));
static TEMPLATE_ARR: SyncCell<[WireTemplate; TEMPLATES.len()]> = SyncCell(core::cell::UnsafeCell::new([EMPTY; TEMPLATES.len()]));
static LIST_RET: SyncCell<WireRet> = SyncCell(core::cell::UnsafeCell::new(WireRet { ptr: 0, len: 0 }));

/// How much memory a render is allowed to build into.
///
/// Derived rather than guessed, because a buffer with no derivation behind it is
/// a number somebody will raise without knowing what raising it costs.
///
/// A render fills *every* placeholder, not just the name, and the arena is the
/// whole workspace: the host allocates every answer and every fact here first,
/// then the substituted body is built and the output is a second copy of it. The
/// largest fact is the ORIGINAL CODE window, and it is not a separate cost: it
/// lands inside both body copies through `%additionalInfo%`, so a 101-row window
/// is paid for three times -- once as the fact, once in the filled body, once in
/// the output.
///
/// The pathological case is the largest body (4239 bytes, 76 placeholders) with
/// a name of `BYTES_PER_NAME` bytes, which makes each of those two copies
/// roughly 4239 + 76 * (256 - 11) = 23 KiB, and a window row is at worst a
/// module-qualified name, a fifteen-byte byte column and an instruction with two
/// resolved addresses, so 101 rows stay well under 20 KiB per copy. 128 KiB is
/// the next power of two that keeps both at their worst from colliding. Running
/// out is a trap, not a truncation: see `bump`.
const ARENA: usize = 128 * 1024;

/// The most a user's script name is allowed to be, for the arithmetic above.
///
/// A real script name is a handful of characters. This is generous on purpose:
/// the cost of being wrong in this direction is a trap for a user whose name is
/// longer than anyone imagined, and the cost of being wrong in the other
/// direction is a shorter name than someone wanted.
const BYTES_PER_NAME: u32 = 256;

/// The most an address answer is allowed to be. An address is `"mod"+0xOFF` or a
/// hex number, a handful of characters; this is margin for a very long module
/// path. It bounds what `resolve-address` is asked to chew on, which in turn
/// bounds the arena.
const ADDRESS_LIMIT: u32 = 512;

/// The run of instructions a 5-byte jump destroys: walk until this many bytes
/// are covered, then stop mid-stream.
const JUMP_SIZE: u64 = 5;

/// The longest x86 instruction is 15 bytes. Capping the walk at that keeps a
/// broken host from walking the walk off into a page of nothing.
const INSTRUCTION_MAX: u32 = 15;

/// How many instructions the walk may collect. 16 covers the worst reasonable
/// mix (fifteen 1-byte instructions plus a final 15-byte one); a machine that
/// needs more does not exist.
const MAX_REPLACED_LINES: usize = 16;

/// The length of the byte signature the reference tool uses (`getSignature`).
const SIGNATURE_BYTES: u32 = 40;

/// The radius of the ORIGINAL CODE window the `[Disable]` section keeps.
const WINDOW_RADIUS: u32 = 50;

/// The box the template names the injection point, when nothing at the address
/// already has one.
const DEFAULT_NAME: &[u8] = b"my_script";

/// The word `%isModuleScan%` becomes when the injection address is in a module.
const MODULE_WORD: &[u8] = b"module";

/// The empty fill. `BLANK` rather than a literal in each site because a literal
/// is a different type in every arm of a `match`, and the whole point of a fill
/// is to be interchangeable.
const BLANK: &[u8] = b"";

// The dialog text, verbatim where the reference tool has text of its own.
// `WARNING_TITLE` and the prompts below are the reference tool's own wording and
// stay as they are; the title is not, because it is a template's name.
const WARNING_TITLE: &[u8] = b"Caution!";

/// The template names this plugin has to know, taken from `display_name` in the
/// extractor.
///
/// Matched by name, so each name lives in one place: `display_name` is what
/// renames the templates, and every copy of a name is another thing to forget.
/// `TEMPLATE_FUNCTIONS` missed the rename once already.
const TEMPLATE_FUNCTIONS: &str = "Functions";
const TEMPLATE_AOB: &str = "AOB";

/// The title on the dialogs the AOB template asks through.
///
/// This is the template's name, so it is spelled as the extractor spells it
/// rather than as a second literal: it read `b"GHD AOB"` after the rename,
/// which put "GHD AOB" in the title bar of a dialog opened from a template
/// called "AOB".
const DIALOG_TITLE: &[u8] = TEMPLATE_AOB.as_bytes();
const ADDRESS_PROMPT: &[u8] = b"On what address do you want the jump?";
const NAME_PROMPT: &[u8] = b"What do you want to name the symbol for the injection point?";
const UNRESOLVABLE_MESSAGE: &[u8] = b"Could not resolve that address. Nothing was inserted.";
const UGLY_MESSAGE: &[u8] = b"Ugly name. Change it.";
const MSG_COLLIDE_PRE: &[u8] = b"Name \"";
const MSG_COLLIDE_POST: &[u8] = b"\" collides with an existing one. Change it.";

// The section markers a body is split by, and the headers the three sections
// are re-joined under. `<<DISABLE>>` .. `<<DISABLE_END>>` is empty in one
// template, which means no `[Disable]` section at all.
//
// The markers carry no trailing newline. A Windows checkout writes the bodies
// with CRLF, so a marker pinned to `\n` would not match and `section` would
// hand the whole body to every section. `section` trims the line ends the
// marker leaves behind, so the payload is the same under LF and CRLF.
const SK_INFO: &[u8] = b"<<INFO>>";
const SK_INFO_END: &[u8] = b"<<INFO_END>>";
const SK_ENABLE: &[u8] = b"<<ENABLE>>";
const SK_ENABLE_END: &[u8] = b"<<ENABLE_END>>";
const SK_DISABLE: &[u8] = b"<<DISABLE>>";
const SK_DISABLE_END: &[u8] = b"<<DISABLE_END>>";
const ENABLE_HEAD: &[u8] = b"\n\n[Enable]\n\n";
const DISABLE_HEAD: &[u8] = b"\n\n[Disable]\n\n";

// The pieces of a `reassemble` line. The body supplies the leading
// indentation; this fill carries none, or it would be doubled.
//   line 0: `reassemble(aob_X)` + 4 spaces + 2 tabs + `//text`
//   line n: `reassemble(aob_X + OFF)` + 2 tabs + `//text`
const REASSEMBLE_PRE: &[u8] = b"reassemble(aob_";
const REASSEMBLE_CLOSE_0: &[u8] = b")    \t\t//";
const REASSEMBLE_MID: &[u8] = b" + ";
const REASSEMBLE_CLOSE_I: &[u8] = b")\t\t//";

const HEX_DIGITS: &[u8; 16] = b"0123456789ABCDEF";

// ── The one piece of memory this guest owns ────────────────────────────────

static ARENA_MEM: SyncCell<Aligned<ARENA>> = SyncCell(core::cell::UnsafeCell::new(Aligned([0; ARENA])));
static ARENA_USED: SyncCell<u32> = SyncCell(core::cell::UnsafeCell::new(0));

/// The next free byte of the arena.
///
/// A `u32` rather than a `usize` because that is what the canonical ABI's
/// allocator is given and returned: pointers cross the boundary as 4 bytes, and
/// keeping the running total in the same width means the round trip has nothing
/// to truncate.
#[inline]
fn arena_used() -> *mut u32 { ARENA_USED.0.get() }

/// Reserve `n` bytes at `align`, and hand back where they are.
///
/// Out of room is a trap. The alternatives are a truncated script, which is a
/// user pasting something that does not compile, or a silent success with a
/// short result, which is the same thing found later. A trap names the plugin and
/// the moment.
///
/// # SAFETY
/// The caller must not hold an outstanding borrow of the arena. Inside a render
/// that is automatic: the reservation happens before the bytes are read, and the
/// only reservations the host makes are answers and facts, which are read before
/// the next thing is built on top of them.
unsafe fn bump(n: usize, align: usize) -> *mut u8 {
  let used = unsafe { &mut *arena_used() };
  let base = ARENA_MEM.0.get() as *mut u8 as usize;
  // The align is always a power of two, and one is the one that has to work: a
  // caller asking for alignment 1 must not be rounded down to nothing.
  let align = if align == 0 { 1 } else { align };
  let start = (base + *used as usize + align - 1) & !(align - 1);
  let end = start + n;
  let limit = base + ARENA;
  // `start > limit` is checked first: with overflow checks off in this profile,
  // `limit - start` would wrap to a huge number and let an exhausted arena write
  // straight past the region instead of trapping.
  if start > limit || n > limit - start {
    core::arch::wasm32::unreachable()
  }
  *used = (end - base) as u32;
  start as *mut u8
}

/// `cabi_realloc(old, old_size, align, new_size) -> ptr`.
///
/// Required the moment this plugin asks a question or reads a fact, which is a
/// change worth noticing: a guest that only ever hands strings *out* need not
/// export this at all, and the reason is that it never allocates. Asking makes
/// the host write the user's answers into guest memory, and the only way it can
/// get that memory is by calling here. A guest that gets this wrong fails to
/// encode, with a message that names the function and nothing about why.
///
/// `old` and `old_size` are ignored because nothing is ever freed. That is a real
/// limitation and not a trick: this is a bump allocator, so memory is only
/// reclaimed by the reset at the top of every render, which is safe because the
/// host has copied everything it wanted out by the time the next one starts.
/// A plugin that kept results across calls would need a real allocator here, and
/// the WIT says so.
#[unsafe(export_name = "cabi_realloc")]
pub unsafe extern "C" fn cabi_realloc(_old: u32, _old_size: u32, align: u32, new_size: u32) -> u32 { unsafe { bump(new_size as usize, align as usize) as u32 } }

/// Forget everything the arena was holding.
///
/// Called at the start of a render and nowhere else. It is sound for the reason
/// the output buffer is reused: by the time a second render begins, the host has
/// finished with everything the first one produced, because the host copies
/// during the call and the call has returned.
#[inline]
fn arena_reset() { unsafe { *arena_used() = 0 } }

// ── What the host provides ─────────────────────────────────────────────────
//
// Every signature below was read off a C guest built from the same WIT by
// `script/tests/plugin_gate.rs`, and that test is the only reason any of them
// can be written down at all. The pattern is: a result that fits in one value
// (a bool, a u32, a u64) comes back in the return register; a result that does
// not (a string, a list, an option) comes back through a return area the caller
// passes as the last parameter, and the function returns nothing at all.

#[link(wasm_import_module = "black-box:plugins/host@1.0.0")]
unsafe extern "C" {
  /// `input-query(title, prompt, default) -> option<string>`.
  ///
  /// Every string arrives *flat*, as a pointer and a length, and the result
  /// arrives through a return area rather than in a register: an `option<string>`
  /// flattens to three values, and only one of those may come back in a
  /// register, so the other two go through a pointer the caller supplies. This
  /// is why the last parameter is where the answer lands and why the function
  /// returns nothing at all. Reading this as "it returns an option" is the
  /// mistake that produces a guest that links and then writes the answer
  /// somewhere nobody looks.
  ///
  /// `link_name` and not just the identifier, because the import is keyed by the
  /// name the WIT spells and the WIT spells it `input-query` with a hyphen. Rust
  /// uses a function's identifier verbatim, so the import comes out as
  /// `input_query` and the host, which is looking for the WIT's spelling,
  /// reports a missing import -- for a name that looks right in the source.
  #[link_name = "input-query"]
  fn input_query(title_ptr: *const u8, title_len: u32, prompt_ptr: *const u8, prompt_len: u32, default_ptr: *const u8, default_len: u32, ret: *mut WireOptionStr);

  /// `msg-box(title, message, offer-cancel) -> bool`: a modal with an OK and
  /// (when asked) a Cancel. The bool result fits in the one register, so it is
  /// the one call here that returns a value.
  #[link_name = "msg-box"]
  fn msg_box(title_ptr: *const u8, title_len: u32, message_ptr: *const u8, message_len: u32, offer_cancel: u32) -> u32;

  /// `target-address() -> u64`: the address the debugger was on when the host
  /// started the render. The seed of the first box.
  #[link_name = "target-address"]
  fn target_address() -> u64;

  /// `name-for-address(address) -> string`: the name a symbol module or bare
  /// hex would give an address, without the surrounding `"..."` of the CE form.
  #[link_name = "name-for-address"]
  fn name_for_address(address: u64, ret: *mut WireRet);

  /// `inject-address(address) -> string`: the CE form of an address --
  /// `"mod"+0xOFF` in a module, `"sym"+OFF` at a symbol, `{addr:X}` otherwise.
  #[link_name = "inject-address"]
  fn inject_address(address: u64, ret: *mut WireRet);

  /// `module-name(address) -> option<string>`: the module an address belongs
  /// to, or nothing.
  #[link_name = "module-name"]
  fn module_name(address: u64, ret: *mut WireOptionStr);

  /// `module-address(address) -> u64`: the base of the module an address
  /// belongs to, or zero. Reserved for templates that want the base; this one
  /// only reads it to keep the interface honest.
  #[link_name = "module-address"]
  fn module_address(address: u64) -> u64;

  /// `symbol-name(address) -> option<string>`: the user-named symbol at an
  /// address, or nothing. The seed of the second box.
  #[link_name = "symbol-name"]
  fn symbol_name(address: u64, ret: *mut WireOptionStr);

  /// `process-name() -> string`.
  #[link_name = "process-name"]
  fn process_name(ret: *mut WireRet);

  /// `script-date() -> string`: the date the host decided the script was made
  /// on, `YYYY-MM-DD`, fixed for the life of the render.
  #[link_name = "script-date"]
  fn script_date(ret: *mut WireRet);

  /// `author-name() -> string`: who to credit in the header, as the host's
  /// settings spell it. Empty when the host has not been asked to have one.
  #[link_name = "author-name"]
  fn author_name(ret: *mut WireRet);

  /// `exe-version() -> string`.
  #[link_name = "exe-version"]
  fn exe_version(ret: *mut WireRet);

  /// `resolve-address(text) -> u64`: the address a `"mod"+0xOFF`, `mod+OFF`,
  /// hex or symbol name means, or zero when nothing matches.
  #[link_name = "resolve-address"]
  fn resolve_address(text_ptr: *const u8, text_len: u32) -> u64;

  /// `read-bytes(address, length) -> list<u8>`.
  #[link_name = "read-bytes"]
  fn read_bytes(address: u64, length: u32, ret: *mut WireRet);

  /// `instruction-size(address) -> u32`: bytes of the instruction that starts
  /// at `address`, zero when it does not decode.
  #[link_name = "instruction-size"]
  fn instruction_size(address: u64) -> u32;

  /// `instruction-text(address) -> string`: the disassembly of the instruction
  /// at `address`, as a template comment would quote it.
  #[link_name = "instruction-text"]
  fn instruction_text(address: u64, ret: *mut WireRet);

  /// `signature-at(address, count) -> string`: a byte signature up to `count`
  /// bytes, lower-case hex with `xx` for bytes that could not be read. CE's
  /// `getSignature`.
  #[link_name = "signature-at"]
  fn signature_at(address: u64, count: u32, ret: *mut WireRet);

  /// `disassemble-window(address, radius) -> string`: the CE ORIGINAL CODE
  /// block centered on `address`, markers included.
  #[link_name = "disassemble-window"]
  fn disassemble_window(address: u64, radius: u32, ret: *mut WireRet);
}

/// The words, where they land.
fn ret_slice(ret: &WireRet) -> &'static [u8] {
  // SAFETY: the host wrote a real `(pointer, length)` into the return area, and
  // the pointer points into this instance's arena for the life of the call.
  unsafe { core::slice::from_raw_parts(ret.ptr as *const u8, ret.len as usize) }
}

fn opt_slice(ret: &WireOptionStr) -> Option<&'static [u8]> {
  match ret.disc {
    0 => None,
    // SAFETY: as in `ret_slice`.
    _ => Some(unsafe { core::slice::from_raw_parts(ret.ptr as *const u8, ret.len as usize) }),
  }
}

/// Ask the user a question, and get the answer if there was one.
///
/// A None answer is a walk-away: the Cancel button, the Escape key, the closed
/// window -- all the same thing to a script that has nothing decided yet.
fn ask(title: &[u8], prompt: &[u8], default: &[u8]) -> Option<&'static [u8]> {
  let mut out = WireOptionStr { disc: 0, ptr: 0, len: 0 };
  // SAFETY: all three wire strings are real ranges in this instance's memory
  // for the duration of the call, and `out` outlives it -- the caller reads it
  // only after this returns.
  unsafe {
    input_query(
      title.as_ptr(),
      title.len() as u32,
      prompt.as_ptr(),
      prompt.len() as u32,
      default.as_ptr(),
      default.len() as u32,
      &mut out,
    );
  }
  opt_slice(&out)
}

/// Put a warning in front of the user. Returns whether they accepted it.
///
/// `offer_cancel` is off for the one message this generator shows, because it
/// is an explanation, not a choice -- a person can always dismiss the window.
fn ask_msg_box(title: &[u8], message: &[u8], offer_cancel: bool) -> bool {
  // SAFETY: as in `ask`.
  unsafe { msg_box(title.as_ptr(), title.len() as u32, message.as_ptr(), message.len() as u32, offer_cancel as u32) != 0 }
}

fn host_target_address() -> u64 { unsafe { target_address() } }
fn host_name_for(address: u64) -> &'static [u8] {
  let mut r = WireRet { ptr: 0, len: 0 };
  unsafe { name_for_address(address, &mut r) };
  ret_slice(&r)
}
fn host_inject_address(address: u64) -> &'static [u8] {
  let mut r = WireRet { ptr: 0, len: 0 };
  unsafe { inject_address(address, &mut r) };
  ret_slice(&r)
}
fn host_module_name(address: u64) -> Option<&'static [u8]> {
  let mut r = WireOptionStr { disc: 0, ptr: 0, len: 0 };
  unsafe { module_name(address, &mut r) };
  opt_slice(&r)
}
fn host_module_address(address: u64) -> u64 { unsafe { module_address(address) } }
fn host_symbol_name(address: u64) -> Option<&'static [u8]> {
  let mut r = WireOptionStr { disc: 0, ptr: 0, len: 0 };
  unsafe { symbol_name(address, &mut r) };
  opt_slice(&r)
}
fn host_process_name() -> &'static [u8] {
  let mut r = WireRet { ptr: 0, len: 0 };
  unsafe { process_name(&mut r) };
  ret_slice(&r)
}
fn host_script_date() -> &'static [u8] {
  let mut r = WireRet { ptr: 0, len: 0 };
  unsafe { script_date(&mut r) };
  ret_slice(&r)
}
fn host_author_name() -> &'static [u8] {
  let mut r = WireRet { ptr: 0, len: 0 };
  unsafe { author_name(&mut r) };
  ret_slice(&r)
}
fn host_exe_version() -> &'static [u8] {
  let mut r = WireRet { ptr: 0, len: 0 };
  unsafe { exe_version(&mut r) };
  ret_slice(&r)
}
fn host_resolve_address(text: &[u8]) -> u64 { unsafe { resolve_address(text.as_ptr(), text.len() as u32) } }
fn host_read_bytes(address: u64, length: u32) -> &'static [u8] {
  let mut r = WireRet { ptr: 0, len: 0 };
  unsafe { read_bytes(address, length, &mut r) };
  ret_slice(&r)
}
fn host_instruction_size(address: u64) -> u32 { unsafe { instruction_size(address) } }
fn host_instruction_text(address: u64) -> &'static [u8] {
  let mut r = WireRet { ptr: 0, len: 0 };
  unsafe { instruction_text(address, &mut r) };
  ret_slice(&r)
}
fn host_signature_at(address: u64, count: u32) -> &'static [u8] {
  let mut r = WireRet { ptr: 0, len: 0 };
  unsafe { signature_at(address, count, &mut r) };
  ret_slice(&r)
}
fn host_disassemble_window(address: u64, radius: u32) -> &'static [u8] {
  let mut r = WireRet { ptr: 0, len: 0 };
  unsafe { disassemble_window(address, radius, &mut r) };
  ret_slice(&r)
}

// ── Making the text ─────────────────────────────────────────────────────────

/// A tiny output cursor over a reservation the caller has already made.
///
/// The two methods are all any builder here needs, and the struct is what keeps
/// `p.add(n)` from being spelled out at every call site -- where the second
/// spelling of it would be the one that is wrong.
struct Out {
  p: *mut u8,
  n: usize,
}
impl Out {
  fn new(p: *mut u8) -> Out { Out { p, n: 0 } }

  /// Append one byte.
  ///
  /// # SAFETY
  /// `n` must stay under the size the caller reserved when it created `p`.
  fn b(&mut self, b: u8) {
    unsafe { *self.p.add(self.n) = b };
    self.n += 1;
  }

  /// Append a slice.
  ///
  /// # SAFETY
  /// As in `b`.
  fn s(&mut self, s: &[u8]) {
    unsafe { core::ptr::copy_nonoverlapping(s.as_ptr(), self.p.add(self.n), s.len()) };
    self.n += s.len();
  }
}

/// Concatenate two byte strings into the arena.
fn concat(a: &[u8], b: &[u8]) -> &'static [u8] {
  let n = a.len() + b.len();
  // SAFETY: no borrow of the arena is outstanding; the inputs are static.
  let dst = unsafe { bump(n, 1) };
  unsafe {
    core::ptr::copy_nonoverlapping(a.as_ptr(), dst, a.len());
    core::ptr::copy_nonoverlapping(b.as_ptr(), dst.add(a.len()), b.len());
  }
  // SAFETY: `dst` is `n` bytes of this instance's arena, which outlives the call.
  unsafe { core::slice::from_raw_parts(dst, n) }
}

/// The warning for a name the machine can already resolve.
fn collision_msg(name: &[u8]) -> &'static [u8] { concat(concat(MSG_COLLIDE_PRE, name), MSG_COLLIDE_POST) }

/// The user's answer with all whitespace stripped, the way the reference tool
/// strips a name before it checks it.
fn sanitize(input: &[u8]) -> &'static [u8] {
  let mut n = 0usize;
  for b in input {
    if !b.is_ascii_whitespace() {
      n += 1;
    }
  }
  // SAFETY: no borrow of the arena is outstanding.
  let dst = unsafe { bump(n, 1) };
  let mut o = 0usize;
  for b in input {
    if !b.is_ascii_whitespace() {
      // SAFETY: `o` is bounded by `n`, the size of the reservation.
      unsafe { *dst.add(o) = *b };
      o += 1;
    }
  }
  // SAFETY: as in `concat`.
  unsafe { core::slice::from_raw_parts(dst, n) }
}

/// Decimal, no padding.
fn fmt_dec(v: u32) -> &'static [u8] {
  let mut digits = [0u8; 10];
  let mut n = 0usize;
  let mut x = v;
  if x == 0 {
    digits[0] = b'0';
    n = 1;
  }
  while x != 0 {
    digits[n] = b'0' + (x % 10) as u8;
    n += 1;
    x /= 10;
  }
  let dst = unsafe { bump(n, 1) };
  for i in 0..n {
    // SAFETY: `i` is bounded by `n`.
    unsafe { *dst.add(i) = digits[n - 1 - i] };
  }
  // SAFETY: as in `concat`.
  unsafe { core::slice::from_raw_parts(dst, n) }
}

/// Decimal, padded to two digits -- the `%aobAdjust%` slot is `0%aobAdjust%`
/// in every body, so the fill is always two characters wide.
fn fmt_dec02(v: u32) -> &'static [u8] {
  let v = v.min(99);
  // SAFETY: as in `concat`.
  let dst = unsafe { bump(2, 1) };
  unsafe {
    *dst.add(0) = b'0' + (v / 10) as u8;
    *dst.add(1) = b'0' + (v % 10) as u8;
  }
  // SAFETY: as in `concat`.
  unsafe { core::slice::from_raw_parts(dst, 2) }
}

/// Upper-case hex, no `0x`, no padding.
fn hex_upper(v: u64) -> &'static [u8] {
  let mut digits = [0u8; 16];
  let mut n = 0usize;
  let mut x = v;
  if x == 0 {
    digits[0] = b'0';
    n = 1;
  }
  while x != 0 {
    digits[n] = HEX_DIGITS[(x & 0xF) as usize];
    n += 1;
    x >>= 4;
  }
  let dst = unsafe { bump(n, 1) };
  for i in 0..n {
    // SAFETY: `i` is bounded by `n`.
    unsafe { *dst.add(i) = digits[n - 1 - i] };
  }
  // SAFETY: as in `concat`.
  unsafe { core::slice::from_raw_parts(dst, n) }
}

/// Upper-case spaced hex: `8B 01 48` -- the `%searchPattern%` and
/// `%originalBytes%` fills.
fn fmt_bytes_upper(bytes: &[u8]) -> &'static [u8] {
  if bytes.is_empty() {
    return BLANK;
  }
  let n = bytes.len() * 3 - 1;
  // SAFETY: as in `concat`.
  let dst = unsafe { bump(n, 1) };
  let mut o = 0usize;
  for (i, b) in bytes.iter().enumerate() {
    if i > 0 {
      // SAFETY: `o` is bounded by `n`.
      unsafe { *dst.add(o) = b' ' };
      o += 1;
    }
    // SAFETY: as above; two bytes are always free at `o`.
    unsafe {
      *dst.add(o) = HEX_DIGITS[(b >> 4) as usize];
      *dst.add(o + 1) = HEX_DIGITS[(b & 0xF) as usize];
    }
    o += 2;
  }
  // SAFETY: as in `concat`.
  unsafe { core::slice::from_raw_parts(dst, n) }
}

/// The `  nop` lines that pad a jump shorter than the instruction run it
/// replaces. Zero bytes replace nothing; one byte is a single `nop`; more than
/// one is written as a count, the way the bodies expect (`%_nopLines%`,
/// `0%aobAdjust%`).
fn build_nop_lines(count: u32) -> &'static [u8] {
  match count {
    0 => BLANK,
    1 => b"  nop" as &[u8],
    n => concat(NOP_SPACE, fmt_dec(n)),
  }
}
const NOP_SPACE: &[u8] = b"  nop ";

/// The two leading spaces every body puts in front of a multi-line fill.
///
/// A fill stands in for one line of the body, so the body can only indent the
/// first line it produces. Any fill that grows past one line has to indent
/// its own continuation lines with this, or the block comes out ragged.
const BLOCK_INDENT: &[u8] = b"  ";

/// The `reassemble` lines that undo the replaced run, one per instruction.
///
/// Line 0 carries the four-space alignment following the call; every further
/// line carries the running byte offset in upper-case hex. The body supplies
/// the two leading spaces of line 0 and of no other line, so every line after
/// it has to carry `BLOCK_INDENT` itself -- a bare newline would drop the
/// rest of the block out of the alignment the first line set.
fn build_reassemble(cheat: &[u8], address: u64, offsets: &[u64]) -> &'static [u8] {
  if offsets.is_empty() {
    return BLANK;
  }
  let mut texts = [BLANK; MAX_REPLACED_LINES];
  let mut hexes = [BLANK; MAX_REPLACED_LINES];
  let mut line_len = [0usize; MAX_REPLACED_LINES];
  let mut total = 0usize;
  for (i, off) in offsets.iter().enumerate() {
    let text = host_instruction_text(address + *off);
    if !text.is_empty() {
      texts[i] = text;
    }
    if i == 0 {
      line_len[i] = REASSEMBLE_PRE.len() + cheat.len() + REASSEMBLE_CLOSE_0.len() + text.len();
    } else {
      let hex = hex_upper(*off);
      hexes[i] = hex;
      line_len[i] = BLOCK_INDENT.len() + REASSEMBLE_PRE.len() + cheat.len() + REASSEMBLE_MID.len() + hex.len() + REASSEMBLE_CLOSE_I.len() + text.len();
    }
    total += line_len[i];
  }
  total += offsets.len() - 1; // one newline between lines
  // SAFETY: nothing below holds a borrow of the arena across the reservation.
  let dst = unsafe { bump(total, 1) };
  let mut w = Out::new(dst);
  for (i, _) in offsets.iter().enumerate() {
    if i > 0 {
      w.b(b'\n');
      w.s(BLOCK_INDENT);
    }
    w.s(REASSEMBLE_PRE);
    w.s(cheat);
    if i == 0 {
      w.s(REASSEMBLE_CLOSE_0);
    } else {
      w.s(REASSEMBLE_MID);
      w.s(hexes[i]);
      w.s(REASSEMBLE_CLOSE_I);
    }
    w.s(texts[i]);
  }
  // SAFETY: `w.n` is exactly `total`, the size of the reservation.
  unsafe { core::slice::from_raw_parts(dst, w.n) }
}

/// Every `%placeholder%` the bodies carry, and what this render replaces it
/// with. The full union across the seven bodies; a template that does not use a
/// slot simply never asks for it.
struct Fills {
  process_name: &'static [u8],
  module_name: &'static [u8],
  exe_version: &'static [u8],
  script_date: &'static [u8],
  author: &'static [u8],
  is_module_scan: &'static [u8],
  cheat_name: &'static [u8],
  aob_cheat_name: &'static [u8],
  aob_fn_cheat_name: &'static [u8],
  signature: &'static [u8],
  search_pattern: &'static [u8],
  inject_address: &'static [u8],
  replaced_size: &'static [u8],
  aob_adjust: &'static [u8],
  reassemble_lines: &'static [u8],
  nop_lines: &'static [u8],
  original_bytes: &'static [u8],
  additional_info: &'static [u8],
}

impl Fills {
  /// The fill for one placeholder name, nothing if the body asked for
  /// something this generator does not know.
  fn get(&self, name: &[u8]) -> Option<&'static [u8]> {
    Some(match name {
      b"processName" => self.process_name,
      b"moduleName" => self.module_name,
      b"exeVersion" => self.exe_version,
      b"scriptDate" => self.script_date,
      b"author" => self.author,
      b"isModuleScan" => self.is_module_scan,
      b"cheatName" => self.cheat_name,
      b"aob_cheatName" => self.aob_cheat_name,
      b"aob_fn_cheatName" => self.aob_fn_cheat_name,
      b"signature" => self.signature,
      b"searchPattern" => self.search_pattern,
      b"injectAddress" => self.inject_address,
      b"replacedInstructionsSize" => self.replaced_size,
      b"aobAdjust" => self.aob_adjust,
      b"reassemble_lines" => self.reassemble_lines,
      b"_nopLines" => self.nop_lines,
      b"originalBytes" => self.original_bytes,
      b"additionalInfo" => self.additional_info,
      _ => return None,
    })
  }
}

/// How long `body` would be once filled, `%placeholder%` for `%value%`.
///
/// Written as a pass over the body because `fill_body` needs the size before it
/// can reserve, and the two must agree -- a second opinion would be a bug
/// wearing a comment.
fn filled_len(body: &[u8], fills: &Fills) -> usize {
  let mut size = 0usize;
  let mut i = 0usize;
  while i < body.len() {
    if body[i] == b'%' {
      let rest = &body[i + 1..];
      if let Some(j) = rest.iter().position(|&c| c == b'%') {
        if let Some(val) = fills.get(&rest[..j]) {
          size += val.len();
          i += j + 2;
          continue;
        }
      }
    }
    size += 1;
    i += 1;
  }
  size
}

/// Copy `body` into the arena, substituting every known placeholder.
///
/// An unknown `%...%` is copied literally: the bodies are payload this guest
/// does not own, and an untouched placeholder is what the host uses to say "the
/// render did not finish".
///
/// # SAFETY
/// The arena must have room for the filled body. `ARENA` is where the arithmetic
/// behind that is; running out traps in `bump` rather than writing past it.
unsafe fn fill_body(body: &[u8], fills: &Fills) -> (*mut u8, usize) {
  let size = filled_len(body, fills);
  let dst = unsafe { bump(size, 1) };
  let mut w = Out::new(dst);
  let mut i = 0usize;
  while i < body.len() {
    if body[i] == b'%' {
      let rest = &body[i + 1..];
      if let Some(j) = rest.iter().position(|&c| c == b'%') {
        if let Some(val) = fills.get(&rest[..j]) {
          w.s(val);
          i += j + 2;
          continue;
        }
      }
    }
    w.b(body[i]);
    i += 1;
  }
  (dst, w.n)
}

/// The first index of `needle` in `haystack`.
fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
  if needle.is_empty() {
    return Some(0);
  }
  haystack.windows(needle.len()).position(|w| w == needle)
}

/// Drop leading and trailing line ends, leaving the payload a marker block
/// actually carried.
fn trim_line_ends(mut b: &[u8]) -> &[u8] {
  while matches!(b.first(), Some(b'\n') | Some(b'\r')) {
    b = &b[1..];
  }
  while matches!(b.last(), Some(b'\n') | Some(b'\r')) {
    b = &b[..b.len() - 1];
  }
  b
}

/// The bytes of a body between two markers, line ends trimmed.
fn section<'a>(body: &'a [u8], open: &[u8], close: &[u8]) -> &'a [u8] {
  let start = match find(body, open) {
    Some(i) => i + open.len(),
    None => 0,
  };
  let end = match find(&body[start..], close) {
    Some(j) => start + j,
    None => body.len(),
  };
  trim_line_ends(&body[start..end])
}

// ── What the host asks for ─────────────────────────────────────────────────

/// Point a wire string at a byte string we already own.
#[inline]
fn wire(s: &str) -> WireStr { WireStr { ptr: s.as_ptr() as u32, len: s.len() as u32 } }

/// This plugin's own revision.
///
/// Hand-written rather than read from `CARGO_PKG_VERSION` so that bumping it is
/// a deliberate act in the place a reader is already looking, and so the string
/// the host compares is a constant in the source next to the templates it
/// describes. A revision derived automatically from a manifest field nobody
/// edits would drift without anybody deciding to.
const PLUGIN_VERSION: &str = "1.0.0";

/// `black-box:plugins/plugin@1.0.0#version` -- this plugin's own revision.
///
/// The host uses it to decide whether the copy in the config folder is the copy
/// it shipped, and a plugin that could not be asked is indistinguishable from a
/// stale one.
#[unsafe(export_name = "black-box:plugins/plugin@1.0.0#version")]
pub extern "C" fn plugin_version() -> *mut u8 {
  let s = wire(PLUGIN_VERSION);
  // SAFETY: a `static` is valid for the life of the instance and this is the
  // only accessor. Writing the same two words on every call is what makes the
  // export idempotent rather than something the caller must invoke exactly once.
  unsafe { VERSION_RET.0.get().write(WireRet { ptr: s.ptr, len: s.len }) };
  VERSION_RET.0.get() as *mut u8
}

/// `black-box:plugins/plugin@1.0.0#templates` -- every template, in order.
///
/// The host lifts this by copying `len` elements out of the returned pointer, so
/// the array only has to be stable and readable for the duration of the call.
///
/// `body` is not among the fields. That is not an oversight: the text a template
/// produces is not known until the user has been asked about it, so a list of
/// templates that carried their text would be carrying text that had not been
/// decided yet. What the host gets is a name to show, a shortcut, and the
/// language to show it under.
#[unsafe(export_name = "black-box:plugins/plugin@1.0.0#templates")]
pub extern "C" fn plugin_templates() -> *mut u8 {
  {
    // SAFETY: as above -- one accessor, static storage, and every write comes
    // from constant data, so the result does not depend on how often it is called.
    let arr = unsafe { &mut *TEMPLATE_ARR.0.get() };
    for (slot, t) in arr.iter_mut().zip(TEMPLATES.iter()) {
      *slot = WireTemplate { name: wire(t.name), shortcut: wire(t.shortcut), language: wire(t.language) };
    }
  }
  // SAFETY: as above.
  unsafe { LIST_RET.0.get().write(WireRet { ptr: TEMPLATE_ARR.0.get() as u32, len: TEMPLATES.len() as u32 }) };
  LIST_RET.0.get() as *mut u8
}

/// A render's result: an empty string, until there is one.
static RENDER_RET: SyncCell<WireRet> = SyncCell(core::cell::UnsafeCell::new(WireRet { ptr: 0, len: 0 }));

/// `black-box:plugins/plugin@1.0.0#render` -- turn one template into text.
///
/// The flow is fixed, in this order:
///
///   1. Ask where to inject. `target-address` seeds the box; `resolve-address`
///      turns the answer into a number. Zero means the machine cannot find it,
///      which is a warning and no text at all.
///   2. Ask what to call the injection point -- except for `Functions`,
///      whose body names its own symbol. The name is checked, punished and
///      re-asked the way the reference tool does it.
///   3. Compute every fact about the resolved address, fill the body, split the
///      sections back apart, and join them under `[Enable]`/`[Disable]`.
///
/// Cancelling at any question is an empty result, because a plugin that guesses
/// after the user walked away is a plugin that inserts a trap.
#[unsafe(export_name = "black-box:plugins/plugin@1.0.0#render")]
pub unsafe extern "C" fn plugin_render(name_ptr: *const u8, name_len: u32) -> *mut u8 {
  arena_reset();

  // A name the plugin never served is an empty result rather than a trap. The
  // host checks names against the list before it calls, so reaching this is a
  // host bug, and the empty answer is the one that does not take the editor down
  // if it happens.
  // SAFETY: the caller passes a pointer and a length that it received as a
  // `string` argument, so the two describe a real range in this instance's
  // memory for the duration of the call.
  let wanted = unsafe { core::slice::from_raw_parts(name_ptr, name_len as usize) };
  let Some(t) = TEMPLATES.iter().find(|t| t.name.as_bytes() == wanted) else {
    return empty_render();
  };

  // ── Where. ──
  let seed = host_inject_address(host_target_address());
  let Some(typed) = ask(DIALOG_TITLE, ADDRESS_PROMPT, seed) else {
    return empty_render();
  };
  if typed.len() as u32 > ADDRESS_LIMIT {
    return empty_render();
  }
  let address: u64 = host_resolve_address(typed);
  if address == 0 {
    ask_msg_box(DIALOG_TITLE, UNRESOLVABLE_MESSAGE, false);
    return empty_render();
  }

  // ── Name. ──
  let cheat: &'static [u8];
  if t.name == TEMPLATE_FUNCTIONS {
    // This template names its scan `aob_fn_function_#1` in the body and
    // substitutes no name, so there is nothing to ask.  Compared whole,
    // because `Functions Call` and `Functions Lock` are two characters away and
    // do get asked.
    cheat = b"functions";
  } else {
    let fallback = host_symbol_name(address).unwrap_or(DEFAULT_NAME);
    let Some(first) = ask(DIALOG_TITLE, NAME_PROMPT, fallback) else {
      return empty_render();
    };
    let mut name = sanitize(first);
    loop {
      if name.len() as u32 > BYTES_PER_NAME {
        return empty_render();
      }
      if name.is_empty() || name.eq_ignore_ascii_case(b"inject") {
        let Some(next) = ask(WARNING_TITLE, UGLY_MESSAGE, name) else { return empty_render() };
        if next.len() as u32 > BYTES_PER_NAME {
          return empty_render();
        }
        name = sanitize(next);
        continue;
      }
      if host_resolve_address(name) != 0 {
        let message = collision_msg(name);
        let Some(next) = ask(WARNING_TITLE, &message, name) else { return empty_render() };
        if next.len() as u32 > BYTES_PER_NAME {
          return empty_render();
        }
        name = sanitize(next);
        continue;
      }
      break;
    }
    cheat = name;
  }

  // ── Facts. ──
  let module = host_module_name(address);
  let module_name = module.unwrap_or(BLANK);
  let is_module_scan = if module.is_some() { MODULE_WORD } else { BLANK };
  let base = host_module_address(address);
  let process = host_process_name();
  let exe_version = host_exe_version();
  let script_date = host_script_date();
  let author = host_author_name();
  let signature = host_signature_at(address, SIGNATURE_BYTES);
  let inject = if t.language == "lua" { host_name_for(address) } else { host_inject_address(address) };
  let window = host_disassemble_window(address, WINDOW_RADIUS);

  // ── The run of instructions a 5-byte jump would destroy. ──
  let mut offsets = [0u64; MAX_REPLACED_LINES];
  let mut lines = 0usize;
  let mut total: u64 = 0;
  let mut at: u64 = address;
  while total < JUMP_SIZE && lines < offsets.len() {
    let sz = host_instruction_size(at).min(INSTRUCTION_MAX);
    if sz == 0 {
      break;
    }
    offsets[lines] = at - address;
    lines += 1;
    total += sz as u64;
    at += sz as u64;
  }
  let _ = base; // `module-address` is part of the interface this render reserves
  // the right to; today it only reads it so nothing inside the
  // module lookup is ever a guess.

  let pattern = fmt_bytes_upper(host_read_bytes(address, total as u32));
  let adjust = total.saturating_sub(JUMP_SIZE) as u32;

  let fills = Fills {
    process_name: process,
    module_name,
    exe_version,
    script_date,
    author,
    is_module_scan,
    cheat_name: cheat,
    aob_cheat_name: concat(b"aob_", cheat),
    aob_fn_cheat_name: concat(b"aob_fn_", cheat),
    signature,
    search_pattern: pattern,
    inject_address: inject,
    replaced_size: fmt_dec(total as u32),
    aob_adjust: fmt_dec02(adjust),
    reassemble_lines: build_reassemble(cheat, address, &offsets[..lines]),
    nop_lines: build_nop_lines(adjust),
    original_bytes: pattern,
    additional_info: window,
  };

  // ── Substitute, then split, then join. ──
  // SAFETY: `t.body` is a `&'static str`, every fill borrows the static arena,
  // and the host copies the result before it returns.
  let (body_at, body_len) = unsafe { fill_body(t.body.as_bytes(), &fills) };
  // SAFETY: `body_at`..`body_at + body_len` is the arena range just written.
  let filled = unsafe { core::slice::from_raw_parts(body_at, body_len) };

  let info = section(filled, SK_INFO, SK_INFO_END);
  let enable = section(filled, SK_ENABLE, SK_ENABLE_END);
  let disable = section(filled, SK_DISABLE, SK_DISABLE_END);

  let mut size = info.len() + ENABLE_HEAD.len() + enable.len();
  if !disable.is_empty() {
    size += DISABLE_HEAD.len() + disable.len();
  }
  size += 1; // the closing newline

  // SAFETY: as above; the reservation is the whole output and nothing borrows
  // the arena across it.
  let out = unsafe { bump(size, 1) };
  let mut w = Out::new(out);
  w.s(info);
  w.s(ENABLE_HEAD);
  w.s(enable);
  if !disable.is_empty() {
    w.s(DISABLE_HEAD);
    w.s(disable);
  }
  w.b(b'\n');

  // SAFETY: `w.n` is `size`, the reservation; the host copies the result during
  // the call, so the region can hand its pointer back.
  unsafe { RENDER_RET.0.get().write(WireRet { ptr: out as u32, len: w.n as u32 }) };
  RENDER_RET.0.get() as *mut u8
}

/// The result for a render that produced nothing.
fn empty_render() -> *mut u8 {
  // SAFETY: as in `plugin_version`. The two words written here are what the
  // host will read, and both say zero, so an empty result is a real answer and
  // not an uninitialised one.
  unsafe { RENDER_RET.0.get().write(WireRet { ptr: 0, len: 0 }) };
  RENDER_RET.0.get() as *mut u8
}

/// A component that traps is a component that failed, and the reason has to be
/// readable in a log rather than in a debugger nobody has open. `unreachable`
/// traps, which is the only end available to a guest with nowhere to continue.
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! { core::arch::wasm32::unreachable() }
