//! The machine facts a template render can ask the host about.
//!
//! The `host` interface a plugin renders against is deliberately small on the
//! *dialog* side (`input-query`, `msg-box`) and deliberately large on the
//! *fact* side: every `%placeholder%` a GHD-style template carries is supposed
//! to become real text, and each of them is something only a machine can
//! produce — the signature of the bytes at the injection point, the window of
//! instructions around it, the name a module would give an address. This module
//! is the host side of that contract: a read-only snapshot of the debug session
//! a render happens in, plus the pure helpers that turn it into the exact
//! strings the templates pin.
//!
//! # Why a snapshot rather than a live view
//!
//! A render is one synchronous burst inside a plugin instance. It never sees
//! the debugger move (breakpoints hit, registers change, the user steps), so
//! the snapshot cannot go stale partway through a call. Holding no debugger
//! handles also keeps the instance on a worker thread honest: the only thing a
//! machine read can do is block on the target process's memory, which is the
//! same thing any script would do, and there is nothing here that can deadlock
//! against the UI thread.
//!
//! # Who fills the blanks
//!
//! [`Machine::default`] is empty on purpose — no process, no modules, no
//! memory, today's date not even guessed. The application builds a real one
//! from its own state (module list, symbol table, accessor, selected address)
//! at the moment the user picks a template. The tests build the same struct
//! with a fixed [`script_date`](Machine::script_date) and no accessor, which is
//! where determinism in the gate comes from.

use std::sync::Arc;

use parking_lot::RwLock;

/// A byte-array read cap for a single machine read.
///
/// A render asks for small windows (a handful of instructions) and short
/// signatures (40 instructions), so anything in the hundreds of bytes is
/// generous; the cap exists so a caller with a suspicious length cannot walk us
/// across a whole process in one read.
const MAX_READ: usize = 0x4000;

/// Everything a template render can know about the machine it renders for.
#[derive(Clone)]
pub struct Machine {
  /// PID of the attached process, `None` when nothing is attached.
  pub proc: Option<u32>,
  /// The process-memory accessor, when the host has one to lend. Rendering
  /// outside a debug session leaves this `None`, and then every memory-backed
  /// fact is empty (`""`, `0`, an empty list) rather than an error.
  pub accessor: Option<Arc<RwLock<dbg::Accessor>>>,
  /// Address display state: modules, symbols, anchor symbols, display modes.
  ///
  /// This is the same type the debugger view already builds, so the application
  /// can hand it over without reshaping its own state.
  pub display: dbg::DisasmDisplay,
  /// The address the user has selected in the debugger — the default injection
  /// point for a template render.
  pub target_address: u64,
  /// The main executable's own file name (`proc_name`), for `%processName%`.
  pub process_name: String,
  /// Path to the main executable, when it is known; feeds `%exeVersion%` via
  /// [`crate::native_syms::pe_version`].
  pub exe_path: Option<String>,
  /// The date a render stamps, formatted `YYYY-MM-DD`, for `%scriptDate%`.
  ///
  /// Stored rather than read from the clock on every call so a render is a
  /// pure function of the snapshot: two calls inside one render cannot disagree
  /// about what day it is.
  pub script_date: String,
  /// Who the generated script credits, for `%author%`. Empty when the host has
  /// no name set, which is the honest answer for a render nothing named.
  pub author: String,
}

impl Default for Machine {
  fn default() -> Self {
    Self {
      proc: None,
      accessor: None,
      display: dbg::DisasmDisplay::default(),
      target_address: 0,
      process_name: String::new(),
      exe_path: None,
      script_date: String::new(),
      author: String::new(),
    }
  }
}

impl std::fmt::Debug for Machine {
  /// Composite rather than derived: the accessor intentionally has no `Debug`
  /// (it bridges into a raw ptrace/accessor that is not worth printing), so the
  /// derived form would not compile, and the interesting thing about an
  /// accessor is whether one is being lent at all.
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Machine")
      .field("proc", &self.proc)
      .field("accessor", &self.accessor.is_some())
      .field("display", &self.display)
      .field("target_address", &format_args!("{:#X}", self.target_address))
      .field("process_name", &self.process_name)
      .field("exe_path", &self.exe_path)
      .field("script_date", &self.script_date)
      .field("author", &self.author)
      .finish()
  }
}

/// Today's date, formatted `YYYY-MM-DD`.
///
/// A small civil-from-days conversion (the classic Howard Hinnant algorithm)
/// so the crate needs no chrono just to stamp a template.
pub fn today() -> String {
  let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
  let days = secs / 86_400;
  // Civil-from-days: Howard Hinnant's `civil_from_days`.
  let z = days as i64 + 719_468;
  let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
  let doe = (z - era * 146_097) as u64; // [0, 146096]
  let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365; // [0, 399]
  let y = yoe as i64 + era * 400;
  let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
  let mp = (5 * doy + 2) / 153; // [0, 11]
  let d = (doy - (153 * mp + 2) / 5 + 1) as u64; // [1, 31]
  let m = if mp < 10 { mp + 3 } else { mp - 9 } as u64; // [1, 12]
  let y = if m <= 2 { y + 1 } else { y } as u64; // AD
  format!("{y:04}-{m:02}-{d:02}")
}

/// The width of one instruction in bytes, or 0 when it cannot be decoded.
const INSTR_WINDOW: u64 = 16;

impl Machine {
  /// Which bitness the code at `address` is decoded at (32 or 64).
  ///
  /// The process bitness is not the answer. A 32-bit game running under a
  /// 64-bit Wine loader lives in a 64-bit process, and decoding `A2 00 8B 40 0C
  /// 85 C0 74 78` as 64-bit turns three instructions (`mov [0x0C408B00],al`,
  /// `test eax,eax`, `je`) into one bogus nine-byte `mov [imm64],al` that then
  /// drags every row before it out of alignment. `Accessor::resolved_bitness_for`
  /// is the owner of the per-image answer; a process with no accessor has no
  /// code to decode, and 64 is the placeholder every empty-machine fact uses.
  pub fn bitness_at(&self, address: u64) -> u32 {
    let Some(a) = &self.accessor else { return 64 };
    let acc = a.read();
    match acc.pid() {
      Some(pid) => acc.resolved_bitness_for(pid, address).unwrap_or_else(|_| acc.bitness().unwrap_or(64)),
      None => acc.bitness().unwrap_or(64),
    }
  }

  /// Read `len` bytes of target memory at `address`; empty when unreadable.
  pub fn read_bytes(&self, address: u64, len: usize) -> Vec<u8> {
    let Some(a) = &self.accessor else { return Vec::new() };
    a.read().read_memory(address as usize, len.min(MAX_READ)).unwrap_or_default()
  }

  /// Decode the single instruction that starts exactly at `address`.
  ///
  /// `None` when nothing can be read or nothing decodes. The returned `String`
  /// is the CE-style text with address tokens resolved (`mod+0xOFF`, or a symbol
  /// name where one matches) — the exact text the reference templates comment
  /// beside their `reassemble` lines.
  pub fn instruction(&self, address: u64) -> Option<(usize, String)> {
    let bytes = self.read_bytes(address, INSTR_WINDOW as usize);
    let instr = dbg::disassemble_forward(&bytes, address, self.bitness_at(address), dbg::DisasmSyntax::GHD).into_iter().next()?;
    Some((instr.bytes.len(), self.line_text(&instr.tokens)))
  }

  /// `instruction()`'s length half, as a `u32` (0 = undecodable).
  pub fn instruction_size(&self, address: u64) -> u32 { self.instruction(address).map(|(len, _)| len as u32).unwrap_or(0) }

  /// `instruction()`'s text half (`""` = undecodable).
  pub fn instruction_text(&self, address: u64) -> String { self.instruction(address).map(|(_, text)| text).unwrap_or_default() }

  /// Join a token stream into one CE-style instruction string with address
  /// tokens resolved. Rows the reference templates carry:
  ///
  ///   `mov eax,[rcx]`, `lea rdx,[rcx+50]`, `cmp r9d,[tomb3.dll+0x31C590]`.
  fn line_text(&self, tokens: &[dbg::Token]) -> String {
    let mut s = String::new();
    for t in tokens {
      let candidate = matches!(t.kind, dbg::FormatterTextKind::LabelAddress | dbg::FormatterTextKind::FunctionAddress | dbg::FormatterTextKind::Number);
      if candidate {
        if let Some(addr) = parse_hex(&t.text) {
          let name = self.name_for(addr);
          if name != format!("{addr:X}") {
            s.push_str(&name);
            continue;
          }
        }
      }
      s.push_str(&t.text);
    }
    s
  }

  /// Display name for an address: `mod+0xOFF` (uppercase offset), an exact
  /// symbol, or plain uppercase hex.
  ///
  /// This matches the application's `DisasmDisplay::resolve` offset style
  /// (`mod+0xOFF`): every offset here is read by a person, and a bare hex run
  /// beside a module name is easy to mistake for part of the name.
  pub fn name_for(&self, address: u64) -> String {
    for (name, at) in self.symbols() {
      if *at == address {
        return name.clone();
      }
    }
    if let Some((name, base, _size_size)) = self.display.modules.iter().find(|(_, base, size)| address >= *base && address < *base + *size as u64) {
      return format!("{name}+{:#X}", address - base);
    }
    format!("{address:X}")
  }

  /// The quoted `inject-address` form: `"mod"+0xOFF` (uppercase), or plain
  /// `{:X}` uppercase hex when `address` is in no module.
  pub fn inject_address(&self, address: u64) -> String {
    if let Some((name, base, _size)) = self.display.modules.iter().find(|(_, base, size)| address >= *base && address < *base + *size as u64) {
      return format!("\"{name}\"+{:#X}", address - base);
    }
    format!("{address:X}")
  }

  /// The module containing `address`, as `(name, base)`, if any.
  pub fn module_of(&self, address: u64) -> Option<(String, u64)> { self.display.modules.iter().find(|(_, base, size)| address >= *base && address < *base + *size as u64).map(|(n, b, _)| (n.clone(), *b)) }

  /// An exact symbol at `address`, if any.
  pub fn symbol_at(&self, address: u64) -> Option<String> { self.symbols().into_iter().find(|(_, at)| *at == address).map(|(n, _)| n.clone()) }

  /// The symbols this display knows, exact names first then anchors.
  fn symbols(&self) -> std::iter::Chain<std::slice::Iter<'_, (String, u64)>, std::slice::Iter<'_, (String, u64)>> { self.display.symbols.iter().chain(self.display.anchor_symbols.iter()) }

  /// Resolve an exact symbol name to its address.
  pub fn symbol_address(&self, name: &str) -> Option<u64> { self.symbols().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, at)| *at) }

  /// Parse the address a user typed into the box: `"mod"+0xOFF`, `mod+OFF`
  /// unquoted, `0x…`/`$…` hex, plain hex, or an exact symbol name. `0` means
  /// "does not resolve", which is the same convention injected in from the host
  /// side uses.
  pub fn resolve_address(&self, text: &str) -> u64 {
    let t = text.trim();
    if t.is_empty() {
      return 0;
    }
    // Quoted module form, as the box's own default is written: `"tomb3.dll"+D2252`.
    if let Some(end) = t.strip_prefix('"').and_then(|r| r.find('"')) {
      let name = &t[1..1 + end];
      let rest = t[1 + end + 1..].trim_start();
      if let Some(off_text) = rest.strip_prefix('+') {
        if let Some(off) = parse_hex(off_text.trim()) {
          return self.module_base(name).map(|base| base + off).unwrap_or(0);
        }
      }
      return 0;
    }
    // Unquoted `mod+OFF` / `symbol+OFF`.
    if let Some(plus) = t.find('+') {
      let (name, off_text) = (t[..plus].trim(), t[plus + 1..].trim());
      let Some(off) = parse_hex(off_text) else { return 0 };
      if let Some(base) = self.module_base(name) {
        return base + off;
      }
      return self.symbol_address(name).map(|at| at + off).unwrap_or(0);
    }
    if let Some(hex) = parse_hex(t) {
      return hex;
    }
    self.symbol_address(t).unwrap_or(0)
  }

  fn module_base(&self, name: &str) -> Option<u64> { self.display.modules.iter().find(|(n, _, _)| n.eq_ignore_ascii_case(name)).map(|(_, base, _)| *base) }

  /// The git-`OpcodeLength`-solid signature over `count` instructions at
  /// `address`, as the templates spell it: space-less lowercase hex, `xx` for
  /// every byte outside an instruction's opcode span.
  pub fn signature(&self, address: u64, count: usize) -> String {
    if count == 0 {
      return String::new();
    }
    let bytes = self.read_bytes(address, (count * 16).min(MAX_READ));
    if bytes.is_empty() {
      return String::new();
    }
    dbg::signature_opcode_solid(&bytes, address, self.bitness_at(address), count)
      .into_iter()
      .map(|ob| match ob {
        Some(b) => format!("{b:02x}"),
        None => "xx".into(),
      })
      .collect()
  }

  /// The CE "ORIGINAL CODE" comment block a template leaves in its `[Disable]`
  /// section, exactly as `AddSnapshotAsComment` lays it out:
  ///
  /// ```text
  /// {
  /// // ORIGINAL CODE - INJECTION POINT: tomb3.dll+0xD22EA
  ///
  /// tomb3.dll+0xD2252: 44 3B 0D 37 A3 24 00  - cmp r9d,[tomb3.dll+0x31C590]
  /// ...
  /// // ---------- INJECTING HERE ----------
  /// tomb3.dll+0xD22EA: 8B 01                 - mov eax,[rcx]
  /// // ---------- DONE INJECTING  ----------
  /// ...
  /// }
  /// ```
  ///
  /// `radius` instructions are walked back from `address` along real
  /// instruction boundaries and the window runs at most `radius * 2 + 1`
  /// instructions with the injection point in the middle, framed by the two
  /// marker comments. The byte column is padded right to the widest row (each
  /// byte followed by one space), then `" - "`, then the instruction text.
  pub fn window(&self, address: u64, radius: u32) -> String {
    const MAX_INSN: u64 = 16;
    let radius = radius as usize;
    // Lead in far enough that the chain search can find `radius` whole
    // instructions before `address`, and read enough past it for `radius` after.
    // The read is only an input to the anchored decoder below: nothing here
    // assumes the lead-in is itself an instruction boundary.
    let base = address.saturating_sub((radius as u64).saturating_mul(MAX_INSN));
    let bytes = self.read_bytes(base, ((radius as u64 * 2 + 1).saturating_mul(MAX_INSN) as usize).min(MAX_READ));
    self.window_from(&bytes, base, address, self.bitness_at(address), radius)
  }

  /// [`window`](Self::window) over bytes already read, starting at `read_start`.
  ///
  /// Split out so the row selection can be tested from a byte stream instead of
  /// a process: every rule below is about the bytes, the address and the
  /// instruction set the bytes are decoded for, and none of them about where
  /// the bytes came from.  `bitness` is passed in rather than asked from the
  /// accessor for the same reason — a test machine has no process to ask.
  ///
  /// [`dbg::disassemble_around_anchored`] owns the decoding, including the
  /// chain search — an arbitrary lead-in decoded forward from its own random
  /// alignment produces rows from a different instruction stream than the target
  /// is actually running. The marker is then the row whose address *is*
  /// `address`, never the row at `radius`: the two coincide only when the window
  /// happens to be unclamped on both sides, and a marker on a different
  /// instruction is a comment that lies about which code the patch replaced.
  /// When no row carries the address the block is emitted unmarked; it is never
  /// widened to every instruction the read decoded, because that made a comment
  /// block tens of kilobytes long and exhausted the plugin's arena.
  fn window_from(&self, bytes: &[u8], read_start: u64, address: u64, bitness: u32, radius: usize) -> String {
    let instrs = dbg::disassemble_around_anchored(bytes, read_start, address, bitness, dbg::DisasmSyntax::GHD, radius, radius);
    let mark = instrs.iter().position(|i| i.address == address);

    let mut out = String::new();
    out.push_str("{\n");
    out.push_str(&format!("// ORIGINAL CODE - INJECTION POINT: {}\n", self.name_for(address)));
    out.push('\n');

    // One pass to collect rows and the byte-column width, then one pass to
    // emit — matching CE's two passes over the same lists.
    let rows: Vec<_> = instrs.iter().map(|i| (self.name_for(i.address), bytes_hex(&i.bytes), self.line_text(&i.tokens))).collect();
    if !rows.is_empty() {
      let width = rows.iter().map(|(_, bytes, _)| bytes.len()).max().unwrap_or(0);
      for (i, (name, bytes_col, text)) in rows.iter().enumerate() {
        if mark == Some(i) {
          out.push_str("// ---------- INJECTING HERE ----------\n");
        }
        let pad = width - bytes_col.len();
        out.push_str(&format!("{name}: {bytes_col}{} - {text}\n", " ".repeat(pad)));
        if mark == Some(i) {
          // Two spaces before the closing dashes, as CE writes them.
          out.push_str("// ---------- DONE INJECTING  ----------\n");
        }
      }
    }
    out.push_str("}\n");
    out
  }

  /// The main executable's version, `major.minor.build.revision`, or `""` when
  /// it cannot be read (including every ELF — native Linux targets have no PE
  /// resources, matching the empty field in the reference templates).
  pub fn exe_version(&self) -> String { self.exe_path.as_deref().and_then(crate::native_syms::pe_version).unwrap_or_default() }
}

/// A byte string with one trailing space per byte, as CE's `bytesString` is
/// built: `"8B 01 "` for `[0x8B, 0x01]`.
fn bytes_hex(bytes: &[u8]) -> String {
  let mut s = String::with_capacity(bytes.len() * 3);
  for b in bytes {
    s.push_str(&format!("{b:02X} "));
  }
  s
}

/// Parse hex text the way a formatter token or a user's address might spell it:
/// optional `0x` / `0X` / `$`, then hex digits. Numbers of any width are
/// accepted and truncated to `u64` by the radix parse itself.
fn parse_hex(text: &str) -> Option<u64> {
  let mut rest = text.trim();
  if rest.is_empty() {
    return None;
  }
  if let Some(r) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")).or_else(|| rest.strip_prefix("$")) {
    rest = r;
    if let Some(r2) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
      rest = r2;
    }
  }
  if rest.is_empty() {
    return None;
  }
  let hex: String = rest.chars().take_while(|c| c.is_ascii_hexdigit()).collect();
  if hex.is_empty() {
    return None;
  }
  u64::from_str_radix(&hex, 16).ok()
}

#[cfg(test)]
mod tests {
  use super::*;

  /// A real instruction stream whose rows have distinguishable lengths: five
  /// one-byte `nop`s, a three-byte `mov rax,rcx`, a four-byte `add rax,1` and a
  /// one-byte `ret`.
  const WINDOW_BYTES: [u8; 13] = [0x90, 0x90, 0x90, 0x90, 0x90, 0x48, 0x8B, 0xC1, 0x48, 0x83, 0xC0, 0x01, 0xC3];
  const WINDOW_BASE: u64 = 0x1000;

  /// The instruction row between the two marker comments, if the block has one.
  fn marked_row(block: &str) -> Option<&str> {
    let mut lines = block.lines();
    while let Some(line) = lines.next() {
      if line.starts_with("// ---------- INJECTING HERE ----------") {
        return lines.next();
      }
    }
    None
  }

  /// How many instruction rows the block printed, excluding the markers, the
  /// header and the braces.
  fn row_count(block: &str) -> usize { block.lines().filter(|l| !l.starts_with("//") && !l.starts_with('{') && !l.starts_with('}') && !l.is_empty()).count() }

  /// The marker is the row whose address *is* the injection point, never the row
  /// at `radius`.
  ///
  /// The bug that shipped first was a real LibertyCity.exe snapshot: 62 rows
  /// with the marker on the 51st, 105 bytes past the address the block named as
  /// its injection point. Here the address is the sixth row of a thirteen-byte
  /// buffer and the radius is 30, so a marker placed at `radius` would not exist
  /// at all — only deriving it from the address can produce one.
  #[test]
  fn the_marker_is_the_injection_point_not_the_radius() {
    let m = Machine::default();
    let block = m.window_from(&WINDOW_BYTES, WINDOW_BASE, WINDOW_BASE + 5, 64, 30);
    let row = marked_row(&block).expect("the injection point is a decoded instruction");
    assert!(row.starts_with("1005: 48 8B C1"), "marked row is {row:?}");
    assert_eq!(block.matches("// ---------- INJECTING HERE ----------").count(), 1);
  }

  /// An address inside an instruction is decoded from that address, and the
  /// block stays bounded by the radius instead of widening to every row the read
  /// happened to decode.
  ///
  /// The old fallback emitted all decoded rows when no boundary matched the
  /// address: several hundred rows for a 1616-byte read of real code, held three
  /// times inside the plugin's arena, which is the trap that failed every
  /// template render in a live session.
  #[test]
  fn an_address_inside_an_instruction_stays_bounded_by_the_radius() {
    let m = Machine::default();
    let bytes: Vec<u8> = (0..200).flat_map(|_| [0x48u8, 0x8B, 0xC1]).collect();
    let block = m.window_from(&bytes, WINDOW_BASE, WINDOW_BASE + 1, 64, 3);
    let rows = row_count(&block);
    assert!(rows <= 3 * 2 + 1, "window emitted {rows} rows for radius 3");
    assert!(block.len() < 1024, "window is {} bytes", block.len());
  }

  /// The window clamps at the end of the read instead of sliding back to keep
  /// the marker in the middle.
  #[test]
  fn a_window_at_the_end_of_the_read_keeps_the_marker_honest() {
    let m = Machine::default();
    let block = m.window_from(&WINDOW_BYTES, WINDOW_BASE, WINDOW_BASE + 12, 64, 3);
    let row = marked_row(&block).expect("the ret is a decoded instruction");
    assert!(row.starts_with("100C: C3"), "marked row is {row:?}");
    assert_eq!(row_count(&block), 4, "the ret has three rows before it and nothing after");
  }

  /// A 32-bit stream that only lines up when it is decoded as 32-bit: the
  /// five-byte `A2 moffs32` at `0x1006` is a nine-byte `moffs64` under a 64-bit
  /// decoder, so a 64-bit window cannot even find a row starting at `0x100B`.
  ///
  /// `Machine::bitness_at` is not reachable in a test (there is no accessor),
  /// which is why `window_from` takes the bitness instead of asking the
  /// process.  A Wine WoW64 target is exactly this case: the process is 64-bit
  /// while the game image is 32-bit code.
  #[test]
  fn the_window_decodes_the_bitness_it_is_given() {
    let bytes: [u8; 14] = [
      0x90, // nop
      0xB8, 0x78, 0x56, 0x34, 0x12, // mov eax,0x12345678
      0xA2, 0x00, 0x30, 0x00, 0x00, // mov [0x3000],al  (moffs32)
      0x8B, 0x00, // mov eax,[eax]
      0xC3, // ret
    ];
    let m = Machine::default();
    let block = m.window_from(&bytes, WINDOW_BASE, 0x100B, 32, 2);
    assert_eq!(row_count(&block), 4, "32-bit window rows:\n{block}");
    assert!(block.contains("1006: A2 00 30 00 00"), "32-bit window:\n{block}");
    let row = marked_row(&block).expect("0x100B is a decoded instruction");
    assert!(row.starts_with("100B: 8B 00"), "marked row is {row:?}");
    assert!(!block.contains("[rax]"), "the window was decoded as 64-bit:\n{block}");
  }

  #[test]
  fn today_is_iso_date() {
    let d = today();
    assert_eq!(d.len(), 10, "date {d:?} is not YYYY-MM-DD");
    assert_eq!(d.as_bytes()[4], b'-');
    assert_eq!(d.as_bytes()[7], b'-');
  }

  #[test]
  fn parse_hex_accepts_the_spellings_a_user_types() {
    assert_eq!(parse_hex("0xDEADBEEF"), Some(0xDEAD_BEEF));
    assert_eq!(parse_hex("deadbeef"), Some(0xDEAD_BEEF));
    assert_eq!(parse_hex("$1000"), Some(0x1000));
    assert_eq!(parse_hex("D2252"), Some(0xD2252));
    assert_eq!(parse_hex("0x0"), Some(0));
    assert_eq!(parse_hex(""), None);
    assert_eq!(parse_hex("hello"), None);
  }

  #[test]
  fn empty_machine_answers_empty_and_zero() {
    let m = Machine::default();
    assert_eq!(m.bitness_at(0), 64);
    assert!(m.read_bytes(0x1000, 64).is_empty());
    assert_eq!(m.instruction_size(0x1000), 0);
    assert_eq!(m.instruction_text(0x1000), "");
    assert_eq!(m.signature(0x1000, 40), "");
    assert_eq!(m.name_for(0x1000), "1000");
    assert_eq!(m.inject_address(0x1000), "1000");
    assert_eq!(m.resolve_address("deadbeef"), 0xDEAD_BEEF);
    assert_eq!(m.resolve_address("nope"), 0);
    assert_eq!(m.exe_version(), "");
    assert_eq!(m.window(0x1000, 3), "{\n// ORIGINAL CODE - INJECTION POINT: 1000\n\n}\n");
    assert_eq!(m.author, "");
  }

  #[test]
  fn name_and_inject_use_module_offsets_with_0x() {
    let m = Machine {
      display: dbg::DisasmDisplay {
        modules: vec![("tomb3.dll".into(), 0x140000000, 0x400000)],
        ..dbg::DisasmDisplay::default()
      },
      ..Machine::default()
    };
    assert_eq!(m.name_for(0x140000000 + 0xD2252), "tomb3.dll+0xD2252");
    assert_eq!(m.inject_address(0x140000000 + 0xD22EA), "\"tomb3.dll\"+0xD22EA");
    assert_eq!(m.resolve_address("tomb3.dll+D2252"), 0x140000000 + 0xD2252);
    assert_eq!(m.resolve_address("tomb3.dll+0xD2252"), 0x140000000 + 0xD2252);
    assert_eq!(m.resolve_address("\"tomb3.dll\"+D22EA"), 0x140000000 + 0xD22EA);
    assert_eq!(m.resolve_address("\"tomb3.dll\"+0xD22EA"), 0x140000000 + 0xD22EA);
    assert_eq!(m.module_of(0x140000000 + 0xD2252), Some(("tomb3.dll".to_string(), 0x140000000)));
    assert_eq!(m.module_of(0x200000000), None);
  }
}
