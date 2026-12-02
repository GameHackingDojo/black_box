use common::{AddrDisplay, SigWildcard};
use iced_x86::{Code, ConditionCode, Decoder, DecoderOptions, EncodingKind, FlowControl, Formatter, FormatterOutput, GasFormatter, Instruction, IntelFormatter, MemorySize, Mnemonic, NasmFormatter, OpKind, Register, code_asm::{AsmMemoryOperand, AsmRegister8, AsmRegister16, AsmRegister32, AsmRegister64, AsmRegisterBnd, AsmRegisterK, AsmRegisterMm, AsmRegisterSegment, AsmRegisterSt, AsmRegisterTmm, AsmRegisterXmm, AsmRegisterYmm, AsmRegisterZmm, CodeAssembler, byte_ptr, dword_ptr, mmword_ptr, qword_ptr, registers::{bnd, gpr8, gpr16, gpr32, gpr64, k, mm as iced_mm, segment, st as iced_st, tmm, xmm, ymm, zmm}, tbyte_ptr, word_ptr, xmmword_ptr, ymmword_ptr, zmmword_ptr}};
use std::collections::HashMap;

pub mod analysis;
pub(crate) mod fpu;
pub mod inspect;
pub mod xref;
#[cfg(target_os = "linux")]
pub mod hw_threads;
pub mod hw_watchpoints;
pub mod insn;
pub mod internal;
pub mod kernel;
pub mod nav;
mod os;
pub mod overlay;
mod thread;
pub mod trace;
pub use iced_x86::FormatterTextKind;
pub use nav::{NavHistories, NavHistory, NavPane};
pub use os::Accessor;
pub use os::OperationMode;
pub use os::StdDbg;
#[cfg(target_os = "linux")]
pub use os::check_wine_pe_bitness;
pub use os::image_bitness;
pub use os::process_bitness;
pub use os::process_endianness;
pub use thread::{DbgCmd, DbgHandle, run_debugger_thread};

#[derive(Debug, Clone)]
pub struct ProbeDiagnostic {
  pub seq: u32,
  pub tid: u32,
  pub text: String,
}

#[derive(Debug, Clone, Default, Copy, PartialEq, Eq, parse_display::Display, strum_macros::EnumIter, strum_macros::VariantNames)]
pub enum ProcessStatus {
  Running,
  Paused,
  #[default]
  Dead,
}

impl ProcessStatus {
  pub fn list() -> Vec<String> {
    use strum::VariantNames;
    Self::VARIANTS.iter().map(|s| s.to_string()).collect()
  }
}

/// Live, derived state of the attached target, read from sources that always
/// reflect ground truth rather than API-call bookkeeping:
///   - liveness/zombie state from `/proc/<pid>/stat`,
///   - for the park-based internal backend, the SHM memfd (MAP_SHARED, so the
///     host's view *is* the target's memory): `park_control`, `parked_count`,
///     and `parked_expected`.
///
/// [`ProcessStatus`] tracks the outcome of the last `pause()`/`resume()` call
/// for control-flow idempotency; `GroundTruth` is what a status indicator
/// should mirror continuously.  Cheap enough to poll every few hundred ms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroundTruth {
  /// Target is gone from /proc, or a zombie/exiting corpse (state `Z`/`X`).
  Dead,
  /// Alive and not parked (`park_control == 0`), or a non-park backend that
  /// has never been stopped.
  Running,
  /// Stopped via a hard mechanism (e.g. the standard backend's ptrace stop) —
  /// a real freeze, but with no cooperative-park bookkeeping to report.
  Paused,
  /// The whole thread group sits in a kernel stop (`/proc/<pid>/stat` state
  /// `T`/`t`, e.g. a `SIGSTOP` group-stop) that no cooperative release can
  /// clear: `park_control` is `0`, yet nothing in the target runs — including
  /// the probe's service thread, so bulk I/O times out.  Only a `SIGCONT`
  /// (from outside the debugger) brings it back.
  SignalStopped,
  /// Park freeze requested (`park_control == 1`) but not yet fully in place:
  /// the probe has not published `parked_expected`, or parked+held coverage
  /// is still short of it (converging, or drifted).
  Pausing { parked: u32, expected: u32 },
  /// Park freeze fully in place: SIGIO-cooperative `parked` plus ptrace-held
  /// threads covers `expected`.
  Frozen { parked: u32, expected: u32, held: usize },
  /// Cannot derive a state (no pid, or no SHM view yet).
  Unknown,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize, parse_display::Display, strum_macros::EnumIter, strum_macros::VariantNames)]
pub enum DisasmSyntax {
  #[default]
  GHD,
  Intel,
  Gas,
  Nasm,
}

impl DisasmSyntax {
  pub fn list() -> Vec<String> {
    use strum::VariantNames;
    Self::VARIANTS.iter().map(|s| s.to_string()).collect()
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, parse_display::Display, strum_macros::EnumIter, strum_macros::VariantNames)]
pub enum BpType {
  Software,
  Hardware,
}

impl BpType {
  pub fn list() -> Vec<String> {
    use strum::VariantNames;
    Self::VARIANTS.iter().map(|s| s.to_string()).collect()
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, parse_display::Display, strum_macros::EnumIter, strum_macros::VariantNames)]
pub enum HwCondition {
  Execute,
  Write,
  Read,
  ExecuteCount,
  WriteCount,
  ReadCount,
}

impl HwCondition {
  pub fn list() -> Vec<String> {
    use strum::VariantNames;
    Self::VARIANTS.iter().map(|s| s.to_string()).collect()
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HookType {
  /// Overwrite code at the target address; nop extra bytes.
  #[default]
  Patch,
  /// Allocate memory near the target, write a jump + injected code + original
  /// instructions + return jump (full trampoline).
  Detour,
  /// Like Detour but without relocating the original instruction(s).
  DetourNoOrg,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookLookup {
  Name(String),
  Address(usize),
  Index(usize),
}

#[derive(Debug, Clone)]
pub struct HookInfo {
  pub name: String,
  pub address: usize,
  pub typ: HookType,
  pub assembly: String,
  pub org_bytes: Vec<u8>,
  pub jmp_size: usize,
  pub jumping_address: usize,
  pub trampoline_size: usize,
  pub enabled: bool,
}

#[derive(Debug, Clone)]
pub struct Breakpoint {
  pub id: u64,
  pub address: usize,
  pub bp_type: BpType,
  pub size: u8,
  pub condition: Option<String>,
  pub enabled: bool,
  pub hit_count: u64,
  /// True per-trap hit totals keyed by the raw trap RIP.  Unlike `hits`, which
  /// carries a register snapshot per trap, this is incremented on EVERY
  /// watchpoint trap and is the authoritative per-location hit counter.
  pub hit_tallies: HashMap<u64, u64>,
  pub hw_condition: Option<HwCondition>,
  pub(crate) original_byte: u8,
  pub(crate) perf_fd: Option<i32>,
  pub watchpoint: bool,
  pub orphan: bool,
  pub hits: Vec<WatchpointHit>,
}

#[derive(Debug, Clone)]
pub struct WatchpointHit {
  pub rip: u64,
  pub registers: Registers,
  pub fpu: Option<FpuState>,
  pub code_bytes: Vec<u8>,
  pub code_before: Vec<u8>,
  pub timestamp: std::time::Instant,
}

#[derive(Debug, Clone)]
pub enum DebugEvent {
  BreakpointHit { bp_id: u64, address: usize },
  StepComplete,
  HwBreakpointHit { bp_id: u64, address: usize },
  WatchpointHit { bp_id: u64, address: usize },
  HardwareWatchpointAdopted { bp_id: u64, address: usize },
  ConditionFailed { bp_id: u64, address: usize },
  ProcessExited { pid: i32, exit_code: i32 },
  ProcessSignaled { pid: i32, signal: i32 },
  ProcessStopped { addr: u64 },
  Paused,
}

#[derive(Debug, Clone, Default)]
pub struct Registers {
  pub rax: u64,
  pub rbx: u64,
  pub rcx: u64,
  pub rdx: u64,
  pub rsi: u64,
  pub rdi: u64,
  pub rbp: u64,
  pub rsp: u64,
  pub r8: u64,
  pub r9: u64,
  pub r10: u64,
  pub r11: u64,
  pub r12: u64,
  pub r13: u64,
  pub r14: u64,
  pub r15: u64,
  pub rip: u64,
  pub eflags: u64,
  pub cs: u64,
  pub ss: u64,
  pub ds: u64,
  pub es: u64,
  pub fs: u64,
  pub gs: u64,
  pub fs_base: u64,
  pub gs_base: u64,
}

impl Registers {
  pub fn cf(&self) -> u64 { (self.eflags >> 0) & 1 }
  pub fn zf(&self) -> u64 { (self.eflags >> 6) & 1 }
  pub fn sf(&self) -> u64 { (self.eflags >> 7) & 1 }
  pub fn df(&self) -> u64 { (self.eflags >> 10) & 1 }
  pub fn of(&self) -> u64 { (self.eflags >> 11) & 1 }

  pub fn format(&self) -> String {
    use std::fmt::Write;
    let mut t = String::new();
    macro_rules! reg {
      ($n:expr,$v:expr) => {
        let _ = write!(&mut t, "{:8}  {:#018X}\n", $n, $v);
      };
    }
    reg!("RAX", self.rax);
    reg!("RBX", self.rbx);
    reg!("RCX", self.rcx);
    reg!("RDX", self.rdx);
    reg!("RSI", self.rsi);
    reg!("RDI", self.rdi);
    reg!("RBP", self.rbp);
    reg!("RSP", self.rsp);
    reg!("R8", self.r8);
    reg!("R9", self.r9);
    reg!("R10", self.r10);
    reg!("R11", self.r11);
    reg!("R12", self.r12);
    reg!("R13", self.r13);
    reg!("R14", self.r14);
    reg!("R15", self.r15);
    reg!("RIP", self.rip);
    let _ = write!(&mut t, "{:8}  {:#010X}\n", "EFLAGS", self.eflags);
    reg!("CS", self.cs);
    reg!("SS", self.ss);
    reg!("DS", self.ds);
    reg!("ES", self.es);
    reg!("FS", self.fs);
    reg!("GS", self.gs);
    reg!("FS_BASE", self.fs_base);
    reg!("GS_BASE", self.gs_base);
    t
  }
}

#[derive(Debug, Clone)]
pub struct Token {
  pub text: String,
  pub kind: FormatterTextKind,
}

#[derive(Debug, Clone)]
pub struct DisassembledInstr {
  pub address: u64,
  pub bytes: Vec<u8>,
  pub tokens: Vec<Token>,

  pub code: Code,
  pub flow_control: FlowControl,
  pub condition_code: ConditionCode,
  pub op_count: u32,
  pub op_kinds: Vec<OpKind>,
  pub op_registers: Vec<Register>,
  pub immediate: Option<u64>,
  pub near_branch_target: Option<u64>,
  pub stack_pointer_increment: i32,
  pub is_privileged: bool,
  pub is_stack_instruction: bool,
  pub has_rep_prefix: bool,
  pub has_repne_prefix: bool,
  pub has_lock_prefix: bool,
  pub encoding: EncodingKind,
  pub rflags_read: u32,
  pub rflags_written: u32,
  pub memory_segment: Register,
  pub memory_size: MemorySize,
  pub is_ip_relative: bool,
  pub ip_rel_address: Option<u64>,
}

impl DisassembledInstr {
  pub fn formatted(&self) -> String { self.tokens.iter().map(|t| t.text.as_str()).collect() }

  /// The instruction bytes as spaced uppercase hex, e.g. `"68 88 0A 9C 00"`.
  pub fn bytes_text(&self) -> String { self.bytes.iter().map(|b| format!("{:02X}", b)).collect::<Vec<_>>().join(" ") }

  /// `bytes_text()` right-padded to a 16-byte column, followed by the opcode text.
  pub fn bytes_opcode_text(&self) -> String {
    let bytes = self.bytes_text();
    let opcode = self.formatted();
    let pad = (16usize.saturating_sub(self.bytes.len())) * 3;
    format!("{}{}{}", bytes, " ".repeat(pad), opcode)
  }
}

/// A token emitted for display: `text` carries the address-mode substitution
/// when the token is an address; `kind` is the theme category used for
/// coloring; `resolved` flags that the text was rewritten by resolution.
#[derive(Debug, Clone)]
pub struct DisplayToken {
  pub text: String,
  pub kind: FormatterTextKind,
  pub resolved: bool,
}

/// A fully formatted disassembly row: an address cell, one hex cell per byte,
/// and the formatted token cells. Consumers decide how to join / color each
/// cell (GUI markup, CLI plain text).
#[derive(Debug, Clone)]
pub struct DisasmLine {
  pub address: String,
  pub bytes: Vec<String>,
  pub tokens: Vec<DisplayToken>,
}

/// Renders addresses and token streams according to the configured display
/// modes. Construct once per view and reuse for every instruction / row.
#[derive(Debug, Clone, Default)]
pub struct DisasmDisplay {
  pub mode: AddrDisplay,
  pub fallback: AddrDisplay,
  pub modules: Vec<(String, u64, usize)>,
  /// Exact-name symbol pool, may include user-defined variables.
  pub symbols: Vec<(String, u64)>,
  /// Anchor pool for `name+0xOFFSET` resolution — native and script symbols
  /// only. User-defined variables are excluded so a variable never turns every
  /// higher address into `var+0xNNN`.
  pub anchor_symbols: Vec<(String, u64)>,
}

/// Parse a formatter-agnostic numeric token into an absolutable address value.
/// Handles `0x…`/`0X…` prefixes (GHD/Intel/GAS), `$` immediates (GAS) and `h`/`H`
/// suffixes (NASM/Intel), plus bare extended-width branch targets.
fn parse_token_addr(text: &str) -> Option<u64> {
  let mut rest = text.trim();
  if rest.is_empty() {
    return None;
  }
  if let Some(r) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")).or_else(|| rest.strip_prefix("$")) {
    rest = r;
    // A `$`-prefixed GAS immediate may carry a further `0x…`.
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

impl DisasmDisplay {
  /// Resolve a single address to its display text.
  pub fn resolve(&self, addr: u64) -> String { common::resolve_addr_display(addr, self.mode, &self.modules, &self.symbols, &self.anchor_symbols, self.fallback) }

  /// Format a token stream, substituting address tokens (branch/call targets,
  /// absolute memory operands and address-valued immediates) per the display
  /// mode. Non-address tokens pass through unchanged.
  pub fn format_tokens(&self, tokens: &[Token]) -> Vec<DisplayToken> {
    tokens
      .iter()
      .map(|t| {
        let addr_candidate = matches!(t.kind, FormatterTextKind::LabelAddress | FormatterTextKind::FunctionAddress | FormatterTextKind::Number);
        if addr_candidate {
          if let Some(addr) = parse_token_addr(&t.text) {
            let resolved = self.resolve(addr);
            let bare = format!("{:#X}", addr);
            if resolved != bare {
              return DisplayToken { text: resolved, kind: t.kind, resolved: true };
            }
          }
        }
        DisplayToken { text: t.text.clone(), kind: t.kind, resolved: false }
      })
      .collect()
  }

  /// Format a complete disassembly row into its display cells.
  pub fn format(&self, instr: &DisassembledInstr) -> DisasmLine {
    DisasmLine {
      address: self.resolve(instr.address),
      bytes: instr.bytes.iter().map(|b| format!("{:02X}", b)).collect(),
      tokens: self.format_tokens(&instr.tokens),
    }
  }

  /// Render the instruction itself -- mnemonic and operands -- with neither the
  /// address nor the byte column in front.
  ///
  /// For a reader that shows the bytes elsewhere, or has no room for a
  /// sixteen-byte column: the overlay's telemetry carries the address as its own
  /// field and sizes its text field for the instruction alone, so handing it a
  /// full [`Self::line_text`] would spend that field on padding and clip the
  /// mnemonic.
  pub fn instr_text(&self, instr: &DisassembledInstr) -> String { self.format_tokens(&instr.tokens).iter().map(|t| t.text.as_str()).collect() }

  /// Render the row as the canonical plain-text single line
  /// (`address  bytes…  tokens`), the layout used by the GUI and CLI alike.
  pub fn line_text(&self, instr: &DisassembledInstr) -> String {
    let space = "  ";
    let mut s = format!("{:<20}", self.resolve(instr.address));
    s.push_str(space);
    for byte in &instr.bytes {
      s.push_str(&format!("{:02X} ", byte));
    }
    let mut s = s.trim().to_string();
    let spaces = 16usize.saturating_sub(instr.bytes.len());
    s.push_str(&format!("{space} ").repeat(spaces));
    s.push_str(&self.instr_text(instr));
    s
  }
}

/// Build a signature byte pattern from a slice of disassembled instructions.
///
/// Each byte of every instruction is placed into the output as `Some(byte)`.
/// Pass the result through [`wildcard_positions`] (or modify it directly) to
/// mark variable bytes (relative offsets, immediates, …) as `None`.
///
/// # Example
///
/// ```ignore
/// let sig = generate_signature(&instrs);
/// // wildcard the two relative-offset bytes at positions 2 and 3
/// let sig = wildcard_positions(sig, &[2, 3]);
/// let s = format_signature(&sig, SigWildcard::Question);
/// // e.g. "EB ?? ?? 00 00"
/// ```
pub fn generate_signature(instrs: &[DisassembledInstr]) -> Vec<Option<u8>> { instrs.iter().flat_map(|i| i.bytes.iter().copied().map(Some)).collect() }

/// Replace bytes at the given `positions` with `None` (wildcard).
///
/// This is a convenience helper — you can also manipulate the `Vec<Option<u8>>`
/// directly if you need more control.
pub fn wildcard_positions(mut sig: Vec<Option<u8>>, positions: &[usize]) -> Vec<Option<u8>> {
  for &pos in positions {
    if pos < sig.len() {
      sig[pos] = None;
    }
  }
  sig
}

/// Format a signature byte pattern as a hex string.
///
/// `Some(byte)` values are printed as two‑digit uppercase hex
/// (e.g. `"90"`, `"E8"`).  `None` values are replaced with the double
/// wildcard character selected by `wildcard` (e.g. `"??"`, `"**"`).
///
/// The output is suitable for parsing back with [`ms::parse_aob`].
///
/// # Example
///
/// ```ignore
/// let pat = vec![Some(0x90), None, Some(0x00), None];
/// assert_eq!(format_signature(&pat, SigWildcard::Question), "90 ?? 00 ??");
/// assert_eq!(format_signature(&pat, SigWildcard::Star), "90 ** 00 **");
/// assert_eq!(format_signature(&pat, SigWildcard::LowerX), "90 xx 00 xx");
/// ```
pub fn format_signature(sig: &[Option<u8>], wildcard: SigWildcard) -> String {
  use std::fmt::Write;
  let wc = wildcard.char();
  let mut out = String::new();
  for (i, byte) in sig.iter().enumerate() {
    if i > 0 {
      out.push(' ');
    }
    match byte {
      Some(b) => {
        let _ = write!(&mut out, "{:02X}", b);
      }
      None => {
        let _ = write!(&mut out, "{c}{c}", c = wc);
      }
    }
  }
  out
}

/// Read `length` bytes of code from the process identified by `proc` at
/// `address`, decode them with iced‑x86, and automatically wildcard
/// parts that are likely to change between builds or memory layouts.
///
/// The decoder bitness (32 / 64) is derived from the process's own binary
/// header so it always matches the target process.
///
/// The following byte regions are replaced with `None` (wildcard):
///
/// * **Relative branch offsets** — the target address of `call`, `jmp` and
///   conditional jumps (both `rel8` and `rel32` encodings).
/// * **RIP‑relative displacements** — addresses computed as `rip + disp32`,
///   commonly used for accessing global variables.
///
/// # Example
///
/// ```ignore
/// let proc = common::Process::Unix(pid);
/// let sig = auto_signature(&proc, 0x401000, 64).unwrap();
/// let s = format_signature(&sig, SigWildcard::Question);
/// // "48 ?? ?? ?? ?? ?? 48 ?? ?? ?? ?? ??"
/// ```
pub fn auto_signature(proc: &common::Process, address: u64, length: usize) -> Result<Vec<Option<u8>>, Box<dyn std::error::Error>> {
  let bytes = mm::read(proc, address as usize, length)?;
  let bitness = os::image_bitness(proc, address)?.or(os::process_bitness(proc).ok()).unwrap_or(64);

  let mut sig: Vec<Option<u8>> = vec![None; bytes.len()];
  let mut decoder = Decoder::new(bitness, &bytes, DecoderOptions::NONE);
  decoder.set_ip(address);

  while decoder.can_decode() {
    let instr = decoder.decode();
    let start = instr.ip();
    let len = instr.len() as usize;
    let off = (start - address) as usize;

    if off + len > sig.len() {
      break;
    }

    sig[off] = Some(bytes[off]);
  }

  Ok(sig)
}

/// Build an opcode-solid signature from `length` bytes of code at `address`.
///
/// This is the signature the AOB injection templates use. Each complete
/// instruction contributes exactly its opcode bytes -- prefixes included --
/// as solid bytes; everything from the ModRM byte onward (modifiers,
/// displacement, immediate) becomes a wildcard. An instruction that would
/// cross the `length` boundary is left out entirely: a signature always ends
/// on a whole instruction.
///
/// The solid/opcode region is measured with `Instruction::modrm_byte_index`
/// when the instruction carries a ModRM byte, and with
/// `Instruction::opcode_length` otherwise: `0F BF 58 22` yields
/// `0F BF xx xx`, `E8 rel32` yields `E8 xx xx xx xx`, and `B8 imm32` yields
/// `B8 xx xx xx xx`.
///
/// The caller supplies the bytes and the bitness so the function stays pure
/// (testable without a process); the caller reads the bytes with its own
/// accessor. `bitness` must be 32 or 64.
/// Build an opcode-solid signature over `count` instructions of code at
/// `address`.
///
/// This replicates the mode-1 signature the AOB injection templates rely on:
/// each complete instruction contributes exactly its opcode bytes as solid -- a
/// 1-byte opcode `8B` in `8B 53 30` gives `8B xx xx`, the 0F-escaped `0F BF` in
/// `0F BF 58 22` gives `0F BF xx xx` -- and every byte after the opcode becomes
/// a wildcard. Prefix bytes (REX, etc.) sit at the front of the instruction and
/// simply count against the opcode's upfront solid span: `48 8D 51 50`
/// therefore contributes `48 xx xx xx`.
///
/// The `0F 38` / `0F 3A` escape tables contribute three opcode bytes. `count` is
/// the number of whole instructions to include (the GHD templates pass 40); the
/// decode stops when the buffer runs out mid-instruction.
/// Build an opcode-solid signature over the first `count` instructions of code
/// at `address`.
///
/// This replicates the mode-1 `getSignature` of the custom CE build the GHD AOB
/// injection templates rely on. Each whole instruction contributes exactly its
/// opcode span as solid bytes and every byte after the opcode becomes a
/// wildcard:
///
/// * `8B 53 30` contributes `8B xx xx` (solid span 1);
/// * the 0F-escaped `0F BF 58 22` contributes `0F BF xx xx` (solid span 2);
/// * `0F 38` / `0F 3A` escapes contribute a solid span of 3.
///
/// Prefix bytes sit in front of the opcode and simply count against the span, so
/// `48 8D 51 50` contributes `48 xx xx xx` -- mirroring what CE's own
/// `OpcodeLength`-based generator emits for a Rex-prefixed 1-byte opcode. The
/// observed 2.CT / tomb3 signatures confirm every one of these cases.
///
/// `count` is the number of whole instructions to include (the GHD templates
/// pass 40); decoding stops when the supplied buffer runs out mid-instruction.
pub fn signature_opcode_solid(bytes: &[u8], address: u64, bitness: u32, count: usize) -> Vec<Option<u8>> {
  let mut sig: Vec<Option<u8>> = Vec::new();
  let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
  decoder.set_ip(address);

  for _ in 0..count {
    if !decoder.can_decode() {
      break;
    }
    let instr = decoder.decode();
    if instr.is_invalid() {
      break;
    }
    let off = (instr.ip() - address) as usize;
    let len = instr.len() as usize;

    // Never include a partial instruction.
    if off + len > bytes.len() {
      break;
    }

    // Count the opcode span from the raw bytes: skip legacy prefixes and (in
    // 64-bit code) a Rex prefix, then count the primary opcode byte plus any
    // 0F / 0F 38 / 0F 3A escape bytes.
    let ib = &bytes[off..off + len];
    let mut k = 0;
    while k < ib.len()
      && matches!(ib[k], 0xF0 | 0xF2 | 0xF3 | 0x26 | 0x2E | 0x36 | 0x3E | 0x64 | 0x65 | 0x66 | 0x67)
    {
      k += 1;
    }
    if bitness == 64 && k < ib.len() && (0x40..=0x4F).contains(&ib[k]) {
      k += 1;
    }
    let solid_until = if k < ib.len() {
      match ib[k] {
        0x0F => {
          if k + 1 < ib.len() && matches!(ib[k + 1], 0x38 | 0x3A) {
            3
          } else {
            2
          }
        }
        _ => 1,
      }
    } else {
      len
    }
    .min(len);

    sig.resize(off + len, None);
    for i in off..off + solid_until {
      sig[i] = Some(bytes[i]);
    }
  }

  sig
}

/// Disassemble raw bytes as a single instruction and return the text.
///
/// `bitness` must be 32 or 64.  Returns `"??"` when no instruction can be decoded.
pub fn disassemble_bytes(bytes: &[u8], bitness: u32, address: u64) -> String {
  let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
  decoder.set_ip(address);
  if decoder.can_decode() {
    let instr = decoder.decode();
    struct StrOut(String);
    impl FormatterOutput for StrOut {
      fn write(&mut self, text: &str, _kind: FormatterTextKind) { self.0.push_str(text); }
    }
    let mut out = StrOut(String::new());
    let mut formatter = NasmFormatter::new();
    formatter.format(&instr, &mut out);
    out.0
  } else {
    "??".into()
  }
}

/// Decode as many complete instructions as possible from a raw byte buffer,
/// starting at `start_addr`.  Pure CPU decode of the caller-supplied bytes —
/// no process memory, no debugger state.  Stops when an instruction would
/// overrun the buffer.
pub fn disassemble_forward(bytes: &[u8], start_addr: u64, bitness: u32, syntax: DisasmSyntax) -> Vec<DisassembledInstr> {
  let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
  decoder.set_ip(start_addr);

  let mut formatter: FormatterKind = match syntax {
    DisasmSyntax::GHD => {
      let mut f = IntelFormatter::new();
      f.options_mut().set_hex_prefix("0x");
      f.options_mut().set_hex_suffix("");
      FormatterKind::GHD(f)
    }
    DisasmSyntax::Gas => FormatterKind::Gas(GasFormatter::new()),
    DisasmSyntax::Intel => FormatterKind::Intel(IntelFormatter::new()),
    DisasmSyntax::Nasm => FormatterKind::Nasm(NasmFormatter::new()),
  };

  let mut all = Vec::new();
  while decoder.can_decode() {
    let instr = decoder.decode();
    let start = instr.ip();
    let offset = start.saturating_sub(start_addr) as usize;
    let len = instr.len() as usize;
    if offset + len > bytes.len() {
      break;
    }
    all.push(decoded_instr(&instr, &bytes[offset..offset + len], &mut formatter));
  }
  all
}

fn decoded_instr(instr: &Instruction, instr_bytes: &[u8], formatter: &mut FormatterKind) -> DisassembledInstr {
  let mut token_out = TokenOutput(Vec::new());
  formatter.format(instr, &mut token_out);
  let tokens = token_out.0;
  let op_count = instr.op_count();
  let mut op_kinds = Vec::with_capacity(op_count as usize);
  let mut op_registers = Vec::with_capacity(op_count as usize);
  for i in 0..op_count {
    op_kinds.push(instr.op_kind(i));
    op_registers.push(instr.op_register(i));
  }
  let is_ip_rel = instr.is_ip_rel_memory_operand();
  DisassembledInstr {
    address: instr.ip(),
    bytes: instr_bytes.to_vec(),
    tokens,
    code: instr.code(),
    flow_control: instr.flow_control(),
    condition_code: instr.condition_code(),
    op_count,
    op_kinds,
    op_registers,
    immediate: if op_count > 0 && (instr.op_kind(0) == OpKind::Immediate8 || instr.op_kind(0) == OpKind::Immediate16 || instr.op_kind(0) == OpKind::Immediate32 || instr.op_kind(0) == OpKind::Immediate64 || instr.op_kind(0) == OpKind::Immediate8to16 || instr.op_kind(0) == OpKind::Immediate8to32 || instr.op_kind(0) == OpKind::Immediate8to64 || instr.op_kind(0) == OpKind::Immediate32to64) {
      Some(instr.immediate(0))
    } else {
      None
    },
    near_branch_target: match instr.flow_control() {
      FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call => Some(instr.near_branch_target()),
      _ => None,
    },
    stack_pointer_increment: instr.stack_pointer_increment(),
    is_privileged: instr.is_privileged(),
    is_stack_instruction: instr.is_stack_instruction(),
    has_rep_prefix: instr.has_rep_prefix(),
    has_repne_prefix: instr.has_repne_prefix(),
    has_lock_prefix: instr.has_lock_prefix(),
    encoding: instr.encoding(),
    rflags_read: instr.rflags_read(),
    rflags_written: instr.rflags_written(),
    memory_segment: instr.memory_segment(),
    memory_size: instr.memory_size(),
    is_ip_relative: is_ip_rel,
    ip_rel_address: if is_ip_rel { Some(instr.ip_rel_memory_address()) } else { None },
  }
}

/// Reference disassembly of the real instruction stream around a hardware
/// watchpoint / breakpoint trap, from a raw byte window supplied by the caller.
///
/// The kernel strips a data-watchpoint trap only after the access committed, so
/// `raw_rip` is the boundary AFTER the accessing instruction.  For an execution
/// watchpoint it is the faulting instruction start.  Both are real instruction
/// boundaries, so the window is anchored with [`anchored_chain_start`] and then
/// decoded forward; the culprit is the decoded instruction ending at `raw_rip`
/// for data, or the one starting there for exec.
///
/// Returns the trimmed window plus the culprit address so the caller can arrow
/// it.  This is intentionally independent of the UI's `disassemble_around` so
/// it can act as the ground truth when comparing the watchpoint window's
/// snapshot against the real assembly.
pub fn disassemble_reference_around_trap(bytes: &[u8], buf_addr: u64, raw_rip: u64, bitness: u32, is_exec: bool, instr_before: usize, instr_after: usize) -> (Vec<DisassembledInstr>, Option<u64>) {
  let syntax = DisasmSyntax::default();
  let earliest = anchored_chain_start(bytes, buf_addr, raw_rip, bitness).unwrap_or(raw_rip);
  let off = earliest.saturating_sub(buf_addr) as usize;
  if off >= bytes.len() {
    return (Vec::new(), is_exec.then_some(raw_rip));
  }
  let decoded = disassemble_forward(&bytes[off..], earliest, bitness, syntax);
  let culp_addr = if is_exec {
    Some(raw_rip)
  } else {
    decoded.iter().find(|d| d.address.saturating_add(d.bytes.len() as u64) == raw_rip).map(|d| d.address)
  };
  let center = culp_addr.unwrap_or(raw_rip);
  let idx = decoded.iter().position(|d| d.address == center).unwrap_or(0);
  let lo = idx.saturating_sub(instr_before);
  let hi = (idx + 1 + instr_after).min(decoded.len());
  (decoded[lo..hi].to_vec(), culp_addr)
}

/// The earliest start in the window whose forward decode lands exactly on
/// `boundary`.
///
/// Walking back one instruction at a time cannot work: at every step several
/// starts decode to an instruction that terminates on the boundary, and the
/// longest of them is not necessarily real.  In the 32-bit stream behind
/// `generals.exe+0x10AC3D` the real predecessor of `85 C0` is the two-byte
/// `test eax,eax` at `-2`, but the six bytes `00 8B 40 0C 85 C0` also decode to
/// one `add [ebx+disp32],cl` that terminates there — and taking it leaves the
/// walk with no start to continue from, two rows above the marker.
///
/// Forward decode is the evidence instead: a start is usable only if decoding
/// forward from it lands exactly on `boundary`.  Instruction decoding is
/// deterministic, so each start is either a whole chain onto the boundary or
/// nothing; there is no partial credit to weigh.  The earliest such start is
/// taken because it reaches furthest back into the real stream and leaves any
/// misalignment where a misaligned stream cannot survive: at its own head.
/// A start inside the real grid resynchronises with it within a few
/// instructions and then follows it, while a start chosen by the length of its
/// chain can instead end in a spurious tail that lands on the boundary and
/// would place garbage in the rows *adjacent* to the marker.
///
/// `bytes` holds the window; `buf_addr` is the address of `bytes[0]`.  `None`
/// when no chain exists (the boundary is the first byte, past the window, or
/// unreachable), which is the caller's cue to decode from `boundary` itself.
fn anchored_chain_start(bytes: &[u8], buf_addr: u64, boundary: u64, bitness: u32) -> Option<u64> {
  let span = boundary.checked_sub(buf_addr)? as usize;
  if span == 0 || span >= bytes.len() {
    return None;
  }
  // `reaches[i]` is true when decoding forward from `buf_addr + i` lands
  // exactly on `boundary`; computed from the boundary backward, so the entry
  // for the far end of each decoded instruction is already known.
  let mut reaches = vec![false; span + 1];
  reaches[span] = true;
  for i in (0..span).rev() {
    let mut decoder = Decoder::new(bitness, &bytes[i..], DecoderOptions::NONE);
    decoder.set_ip(buf_addr + i as u64);
    if !decoder.can_decode() {
      continue;
    }
    let len = decoder.decode().len() as usize;
    if len == 0 || len > span - i {
      continue;
    }
    reaches[i] = reaches[i + len];
  }
  reaches.iter().position(|reaches| *reaches).map(|i| buf_addr + i as u64)
}

/// Disassemble a window around `address` anchored on the REAL instruction
/// stream.  `address` is taken as a real instruction boundary; the start of the
/// chain of whole instructions that ends exactly on it is found with
/// [`anchored_chain_start`], and the window is decoded forward from there.
/// The window is centered on the instruction starting at `address`
/// (`instr_before` before it, `instr_after` after it).
///
/// `read_start` is the address of `bytes[0]`; the caller must have read enough
/// bytes (≥ `(instr_before + 1) * 15` before `address`) for the chain search.
/// When no chain reaches `address` — it is the first byte of the window, or the
/// caller read past it — the window is decoded from `address` itself, so the
/// answer stays bounded instead of widening to the whole read.
pub fn disassemble_around_anchored(bytes: &[u8], read_start: u64, address: u64, bitness: u32, syntax: DisasmSyntax, instr_before: usize, instr_after: usize) -> Vec<DisassembledInstr> {
  let earliest = anchored_chain_start(bytes, read_start, address, bitness).unwrap_or(address);
  let off = earliest.saturating_sub(read_start) as usize;
  if off >= bytes.len() {
    return Vec::new();
  }
  let decoded = disassemble_forward(&bytes[off..], earliest, bitness, syntax);
  let idx = decoded.iter().position(|d| d.address == address).unwrap_or(0);
  let lo = idx.saturating_sub(instr_before);
  let hi = (idx + 1 + instr_after).min(decoded.len());
  decoded[lo..hi].to_vec()
}

// ── Cross-platform helpers ─────────────────────────────────────────────

struct TokenOutput(Vec<Token>);

impl FormatterOutput for TokenOutput {
  fn write(&mut self, text: &str, kind: FormatterTextKind) {
    if !text.is_empty() {
      self.0.push(Token { text: text.to_string(), kind });
    }
  }
}

const INT3: u8 = 0xCC;

fn decode_instruction(bytes: &[u8], rip: u64, bitness: u32) -> (usize, bool) {
  let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
  decoder.set_ip(rip);
  if decoder.can_decode() {
    let instr = decoder.decode();
    let len = instr.len() as usize;
    let mnem = instr.mnemonic();
    let is_call = mnem == Mnemonic::Call;
    (len, is_call)
  } else {
    (1, false)
  }
}

fn bp_type_for_condition(cond: HwCondition) -> u32 {
  match cond {
    HwCondition::Execute | HwCondition::ExecuteCount => 4,
    HwCondition::Write | HwCondition::WriteCount => 2,
    HwCondition::Read | HwCondition::ReadCount => 3,
  }
}

fn is_counting_condition(cond: HwCondition) -> bool { matches!(cond, HwCondition::ExecuteCount | HwCondition::WriteCount | HwCondition::ReadCount) }

fn hw_bp_length_for_size(size: u8) -> u64 {
  match size {
    1 => 1,
    2 => 2,
    4 => 4,
    8 => 8,
    _ => 4,
  }
}

fn parse_u64(s: &str) -> Option<u64> { if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) { u64::from_str_radix(hex, 16).ok() } else { s.parse::<u64>().ok() } }

enum FormatterKind {
  GHD(IntelFormatter),
  Gas(GasFormatter),
  Intel(IntelFormatter),
  Nasm(NasmFormatter),
}

impl FormatterKind {
  fn format(&mut self, instruction: &Instruction, output: &mut dyn FormatterOutput) {
    match self {
      FormatterKind::GHD(f) => f.format(instruction, output),
      FormatterKind::Gas(f) => f.format(instruction, output),
      FormatterKind::Intel(f) => f.format(instruction, output),
      FormatterKind::Nasm(f) => f.format(instruction, output),
    }
  }
}

// ── Assembler helpers ──────────────────────────────────────────────────

fn reg64(s: &str) -> Option<AsmRegister64> {
  Some(match s.trim().to_lowercase().as_str() {
    "rax" => gpr64::rax,
    "rbx" => gpr64::rbx,
    "rcx" => gpr64::rcx,
    "rdx" => gpr64::rdx,
    "rsi" => gpr64::rsi,
    "rdi" => gpr64::rdi,
    "rbp" => gpr64::rbp,
    "rsp" => gpr64::rsp,
    "r8" => gpr64::r8,
    "r9" => gpr64::r9,
    "r10" => gpr64::r10,
    "r11" => gpr64::r11,
    "r12" => gpr64::r12,
    "r13" => gpr64::r13,
    "r14" => gpr64::r14,
    "r15" => gpr64::r15,
    _ => return None,
  })
}

// Returns the 64-bit register for a name, promoting 32-bit index names
// (eax/ebx/.../r15d) to their full 64-bit register, which is what the SIB
// index slot addresses in 64-bit code.
fn reg64_promote(s: &str) -> Option<AsmRegister64> {
  if let Some(r) = reg64(s) {
    return Some(r);
  }
  Some(match s.trim().to_lowercase().as_str() {
    "eax" => gpr64::rax,
    "ebx" => gpr64::rbx,
    "ecx" => gpr64::rcx,
    "edx" => gpr64::rdx,
    "esi" => gpr64::rsi,
    "edi" => gpr64::rdi,
    "ebp" => gpr64::rbp,
    "esp" => gpr64::rsp,
    "r8d" => gpr64::r8,
    "r9d" => gpr64::r9,
    "r10d" => gpr64::r10,
    "r11d" => gpr64::r11,
    "r12d" => gpr64::r12,
    "r13d" => gpr64::r13,
    "r14d" => gpr64::r14,
    "r15d" => gpr64::r15,
    _ => return None,
  })
}

fn reg32(s: &str) -> Option<AsmRegister32> {
  Some(match s.trim().to_lowercase().as_str() {
    "eax" => gpr32::eax,
    "ebx" => gpr32::ebx,
    "ecx" => gpr32::ecx,
    "edx" => gpr32::edx,
    "esi" => gpr32::esi,
    "edi" => gpr32::edi,
    "ebp" => gpr32::ebp,
    "esp" => gpr32::esp,
    "r8d" => gpr32::r8d,
    "r9d" => gpr32::r9d,
    "r10d" => gpr32::r10d,
    "r11d" => gpr32::r11d,
    "r12d" => gpr32::r12d,
    "r13d" => gpr32::r13d,
    "r14d" => gpr32::r14d,
    "r15d" => gpr32::r15d,
    _ => return None,
  })
}

fn reg16(s: &str) -> Option<AsmRegister16> {
  Some(match s.trim().to_lowercase().as_str() {
    "ax" => gpr16::ax,
    "bx" => gpr16::bx,
    "cx" => gpr16::cx,
    "dx" => gpr16::dx,
    "si" => gpr16::si,
    "di" => gpr16::di,
    "bp" => gpr16::bp,
    "sp" => gpr16::sp,
    _ => return None,
  })
}

fn reg8(s: &str) -> Option<AsmRegister8> {
  Some(match s.trim().to_lowercase().as_str() {
    "al" => gpr8::al,
    "bl" => gpr8::bl,
    "cl" => gpr8::cl,
    "dl" => gpr8::dl,
    "ah" => gpr8::ah,
    "bh" => gpr8::bh,
    "ch" => gpr8::ch,
    "dh" => gpr8::dh,
    "spl" => gpr8::spl,
    "bpl" => gpr8::bpl,
    "sil" => gpr8::sil,
    "dil" => gpr8::dil,
    "r8b" => gpr8::r8b,
    "r9b" => gpr8::r9b,
    "r10b" => gpr8::r10b,
    "r11b" => gpr8::r11b,
    "r12b" => gpr8::r12b,
    "r13b" => gpr8::r13b,
    "r14b" => gpr8::r14b,
    "r15b" => gpr8::r15b,
    _ => return None,
  })
}

fn regxmm(s: &str) -> Option<AsmRegisterXmm> {
  Some(match s.trim().to_lowercase().as_str() {
    "xmm0" => xmm::xmm0,
    "xmm1" => xmm::xmm1,
    "xmm2" => xmm::xmm2,
    "xmm3" => xmm::xmm3,
    "xmm4" => xmm::xmm4,
    "xmm5" => xmm::xmm5,
    "xmm6" => xmm::xmm6,
    "xmm7" => xmm::xmm7,
    "xmm8" => xmm::xmm8,
    "xmm9" => xmm::xmm9,
    "xmm10" => xmm::xmm10,
    "xmm11" => xmm::xmm11,
    "xmm12" => xmm::xmm12,
    "xmm13" => xmm::xmm13,
    "xmm14" => xmm::xmm14,
    "xmm15" => xmm::xmm15,
    "xmm16" => xmm::xmm16,
    "xmm17" => xmm::xmm17,
    "xmm18" => xmm::xmm18,
    "xmm19" => xmm::xmm19,
    "xmm20" => xmm::xmm20,
    "xmm21" => xmm::xmm21,
    "xmm22" => xmm::xmm22,
    "xmm23" => xmm::xmm23,
    "xmm24" => xmm::xmm24,
    "xmm25" => xmm::xmm25,
    "xmm26" => xmm::xmm26,
    "xmm27" => xmm::xmm27,
    "xmm28" => xmm::xmm28,
    "xmm29" => xmm::xmm29,
    "xmm30" => xmm::xmm30,
    "xmm31" => xmm::xmm31,
    _ => return None,
  })
}

fn regymm(s: &str) -> Option<AsmRegisterYmm> {
  Some(match s.trim().to_lowercase().as_str() {
    "ymm0" => ymm::ymm0,
    "ymm1" => ymm::ymm1,
    "ymm2" => ymm::ymm2,
    "ymm3" => ymm::ymm3,
    "ymm4" => ymm::ymm4,
    "ymm5" => ymm::ymm5,
    "ymm6" => ymm::ymm6,
    "ymm7" => ymm::ymm7,
    "ymm8" => ymm::ymm8,
    "ymm9" => ymm::ymm9,
    "ymm10" => ymm::ymm10,
    "ymm11" => ymm::ymm11,
    "ymm12" => ymm::ymm12,
    "ymm13" => ymm::ymm13,
    "ymm14" => ymm::ymm14,
    "ymm15" => ymm::ymm15,
    "ymm16" => ymm::ymm16,
    "ymm17" => ymm::ymm17,
    "ymm18" => ymm::ymm18,
    "ymm19" => ymm::ymm19,
    "ymm20" => ymm::ymm20,
    "ymm21" => ymm::ymm21,
    "ymm22" => ymm::ymm22,
    "ymm23" => ymm::ymm23,
    "ymm24" => ymm::ymm24,
    "ymm25" => ymm::ymm25,
    "ymm26" => ymm::ymm26,
    "ymm27" => ymm::ymm27,
    "ymm28" => ymm::ymm28,
    "ymm29" => ymm::ymm29,
    "ymm30" => ymm::ymm30,
    "ymm31" => ymm::ymm31,
    _ => return None,
  })
}

fn regzmm(s: &str) -> Option<AsmRegisterZmm> {
  Some(match s.trim().to_lowercase().as_str() {
    "zmm0" => zmm::zmm0,
    "zmm1" => zmm::zmm1,
    "zmm2" => zmm::zmm2,
    "zmm3" => zmm::zmm3,
    "zmm4" => zmm::zmm4,
    "zmm5" => zmm::zmm5,
    "zmm6" => zmm::zmm6,
    "zmm7" => zmm::zmm7,
    "zmm8" => zmm::zmm8,
    "zmm9" => zmm::zmm9,
    "zmm10" => zmm::zmm10,
    "zmm11" => zmm::zmm11,
    "zmm12" => zmm::zmm12,
    "zmm13" => zmm::zmm13,
    "zmm14" => zmm::zmm14,
    "zmm15" => zmm::zmm15,
    "zmm16" => zmm::zmm16,
    "zmm17" => zmm::zmm17,
    "zmm18" => zmm::zmm18,
    "zmm19" => zmm::zmm19,
    "zmm20" => zmm::zmm20,
    "zmm21" => zmm::zmm21,
    "zmm22" => zmm::zmm22,
    "zmm23" => zmm::zmm23,
    "zmm24" => zmm::zmm24,
    "zmm25" => zmm::zmm25,
    "zmm26" => zmm::zmm26,
    "zmm27" => zmm::zmm27,
    "zmm28" => zmm::zmm28,
    "zmm29" => zmm::zmm29,
    "zmm30" => zmm::zmm30,
    "zmm31" => zmm::zmm31,
    _ => return None,
  })
}

fn regk(s: &str) -> Option<AsmRegisterK> {
  Some(match s.trim().to_lowercase().as_str() {
    "k0" => k::k0,
    "k1" => k::k1,
    "k2" => k::k2,
    "k3" => k::k3,
    "k4" => k::k4,
    "k5" => k::k5,
    "k6" => k::k6,
    "k7" => k::k7,
    _ => return None,
  })
}

fn regmm(s: &str) -> Option<AsmRegisterMm> {
  Some(match s.trim().to_lowercase().as_str() {
    "mm0" => iced_mm::mm0,
    "mm1" => iced_mm::mm1,
    "mm2" => iced_mm::mm2,
    "mm3" => iced_mm::mm3,
    "mm4" => iced_mm::mm4,
    "mm5" => iced_mm::mm5,
    "mm6" => iced_mm::mm6,
    "mm7" => iced_mm::mm7,
    _ => return None,
  })
}

fn regtmm(s: &str) -> Option<AsmRegisterTmm> {
  Some(match s.trim().to_lowercase().as_str() {
    "tmm0" => tmm::tmm0,
    "tmm1" => tmm::tmm1,
    "tmm2" => tmm::tmm2,
    "tmm3" => tmm::tmm3,
    "tmm4" => tmm::tmm4,
    "tmm5" => tmm::tmm5,
    "tmm6" => tmm::tmm6,
    "tmm7" => tmm::tmm7,
    _ => return None,
  })
}

// x87 FPU stack register: `st(0)`…`st(7)` (CE syntax) or `st0`…`st7`.
fn regst(s: &str) -> Option<AsmRegisterSt> {
  let t = s.trim().to_lowercase();
  let idx = if let Some(rest) = t.strip_prefix("st(").and_then(|r| r.strip_suffix(')')) {
    rest.trim().parse::<u8>().ok()
  } else if let Some(rest) = t.strip_prefix("st") {
    rest.parse::<u8>().ok()
  } else {
    None
  };
  match idx {
    Some(0) => Some(iced_st::st0),
    Some(1) => Some(iced_st::st1),
    Some(2) => Some(iced_st::st2),
    Some(3) => Some(iced_st::st3),
    Some(4) => Some(iced_st::st4),
    Some(5) => Some(iced_st::st5),
    Some(6) => Some(iced_st::st6),
    Some(7) => Some(iced_st::st7),
    _ => None,
  }
}

// MPX bound register: `bnd0`…`bnd3`.
fn regbnd(s: &str) -> Option<AsmRegisterBnd> {
  Some(match s.trim().to_lowercase().as_str() {
    "bnd0" => bnd::bnd0,
    "bnd1" => bnd::bnd1,
    "bnd2" => bnd::bnd2,
    "bnd3" => bnd::bnd3,
    _ => return None,
  })
}

// Segment register: `es`, `cs`, `ss`, `ds`, `fs`, `gs`.
fn regsegment(s: &str) -> Option<AsmRegisterSegment> {
  Some(match s.trim().to_lowercase().as_str() {
    "es" => segment::es,
    "cs" => segment::cs,
    "ss" => segment::ss,
    "ds" => segment::ds,
    "fs" => segment::fs,
    "gs" => segment::gs,
    _ => return None,
  })
}

fn parse_imm(s: &str) -> Option<i64> {
  let s = s.trim();
  if s.is_empty() {
    return None;
  }
  // CE syntax: (int)number → decimal integer
  if let Some(rest) = s.strip_prefix("(int)").or_else(|| s.strip_prefix("(INT)")).or_else(|| s.strip_prefix("(Int)")) {
    return i64::from_str_radix(rest.trim(), 10).ok();
  }
  // CE syntax: (float)number → raw 32-bit IEEE 754 bits
  if let Some(rest) = s.strip_prefix("(float)").or_else(|| s.strip_prefix("(FLOAT)")).or_else(|| s.strip_prefix("(Float)")) {
    let v: f32 = rest.trim().parse().ok()?;
    return Some(v.to_bits() as i64);
  }
  // CE syntax: (double)number → raw 64-bit IEEE 754 bits
  if let Some(rest) = s.strip_prefix("(double)").or_else(|| s.strip_prefix("(DOUBLE)")).or_else(|| s.strip_prefix("(Double)")) {
    let v: f64 = rest.trim().parse().ok()?;
    return Some(v.to_bits() as i64);
  }
  // CE syntax: #number → decimal integer
  if let Some(rest) = s.strip_prefix('#') {
    return i64::from_str_radix(rest.trim(), 10).ok();
  }
  if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
    i64::from_str_radix(hex, 16).ok()
  } else if let Some(oct) = s.strip_prefix("0o").or_else(|| s.strip_prefix("0O")) {
    i64::from_str_radix(oct, 8).ok()
  } else if let Some(bin) = s.strip_prefix("0b").or_else(|| s.strip_prefix("0B")) {
    i64::from_str_radix(bin, 2).ok()
  } else {
    // Assembly numbers are hex by default.
    // Also accept NASM-style "h" suffix: 79A288h
    let s = if s.len() > 1 && s.bytes().last() == Some(b'h') || s.bytes().last() == Some(b'H') {
      let trimmed = s.trim_end_matches(&['h', 'H']);
      if trimmed.chars().all(|c| c.is_ascii_hexdigit() || c == '_') { trimmed } else { s }
    } else {
      s
    };
    i64::from_str_radix(s, 16).ok()
  }
}

/// Parse the CE `nop N` count.  CE (`Assemblerunit.pas`, NOP HEXVALUE) accepts
/// only a hex literal: bare digits/`a-f` with an optional `0x` prefix.  Unlike
/// the general number syntax, `#` (decimal), `h`/`H` suffix, `(int)` and signs
/// are not the hex-count form and are rejected.
fn parse_nop_count(s: &str) -> Option<u64> {
  let s = s.trim();
  if s.is_empty() {
    return None;
  }
  let s = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")).unwrap_or(s);
  if s.is_empty() || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
    return None;
  }
  u64::from_str_radix(s, 16).ok()
}

enum MemBase {
  R64(AsmRegister64),
  R32(AsmRegister32),
  R16(AsmRegister16),
}
type MemIndex = (String, u8);

// Applies a declared size qualifier to a memory operand.  `parse_mem_any`
// accepts any qualifier, so the declared size must be honored (iced dispatches
// on `memory_size` for size-ambiguous encodings like vcvtpd2dq xmm, mem).
fn apply_declared_size(op: AsmMemoryOperand, declared: Option<&str>) -> AsmMemoryOperand {
  match declared {
    Some("byte") => byte_ptr(op),
    Some("word") => word_ptr(op),
    Some("dword") => dword_ptr(op),
    Some("qword") => qword_ptr(op),
    Some("mmword") => mmword_ptr(op),
    Some("xmmword") => xmmword_ptr(op),
    Some("ymmword") => ymmword_ptr(op),
    Some("zmmword") => zmmword_ptr(op),
    Some("tbyte") => tbyte_ptr(op),
    _ => op,
  }
}

fn parse_mem_xmm(s: &str) -> Option<AsmMemoryOperand> { parse_mem_impl(s, |op, _| xmmword_ptr(op), 32, Some(&["xmmword"])) }
fn parse_mem_ymm(s: &str) -> Option<AsmMemoryOperand> { parse_mem_impl(s, |op, _| ymmword_ptr(op), 32, Some(&["ymmword"])) }
fn parse_mem_zmm(s: &str) -> Option<AsmMemoryOperand> { parse_mem_impl(s, |op, _| zmmword_ptr(op), 32, Some(&["zmmword"])) }
fn parse_mem_any(s: &str) -> Option<AsmMemoryOperand> { parse_mem_impl(s, apply_declared_size, 32, None) }
fn parse_mem_qword(s: &str) -> Option<AsmMemoryOperand> { parse_mem_impl(s, |op, _| qword_ptr(op), 64, Some(&["qword"])) }
fn parse_mem_dword(s: &str) -> Option<AsmMemoryOperand> { parse_mem_impl(s, |op, _| dword_ptr(op), 32, Some(&["dword"])) }
fn parse_mem_word(s: &str) -> Option<AsmMemoryOperand> { parse_mem_impl(s, |op, _| word_ptr(op), 16, Some(&["word"])) }
fn parse_mem_byte(s: &str) -> Option<AsmMemoryOperand> { parse_mem_impl(s, |op, _| byte_ptr(op), 8, Some(&["byte"])) }
fn parse_mem_mm(s: &str) -> Option<AsmMemoryOperand> { parse_mem_impl(s, |op, _| mmword_ptr(op), 32, Some(&["qword", "mmword"])) }
fn parse_mem_unsized(s: &str) -> Option<AsmMemoryOperand> {
  let lower = s.trim().to_lowercase();
  if lower.contains("ptr ") {
    return None;
  }
  parse_mem_impl(s, |op, _| dword_ptr(op), 32, None)
}
// x87 real (m32fp/m64fp): dword/qword ptr, unsized defaults to qword.
fn parse_mem_fp(s: &str) -> Option<AsmMemoryOperand> {
  parse_mem_impl(
    s,
    |op, d| match d {
      Some("dword") => dword_ptr(op),
      _ => qword_ptr(op),
    },
    32,
    Some(&["dword", "qword"]),
  )
}
// x87 extended real (m32fp/m64fp/m80fp): dword/qword/tbyte ptr, unsized defaults qword.
fn parse_mem_fpt(s: &str) -> Option<AsmMemoryOperand> {
  parse_mem_impl(
    s,
    |op, d| match d {
      Some("dword") => dword_ptr(op),
      Some("tbyte") => tbyte_ptr(op),
      _ => qword_ptr(op),
    },
    32,
    Some(&["dword", "qword", "tbyte"]),
  )
}
// x87 integer (m16/m32/m64): word/dword/qword ptr, unsized defaults qword.
fn parse_mem_int(s: &str) -> Option<AsmMemoryOperand> {
  parse_mem_impl(
    s,
    |op, d| match d {
      Some("word") => word_ptr(op),
      Some("qword") => qword_ptr(op),
      _ => dword_ptr(op),
    },
    32,
    Some(&["word", "dword", "qword"]),
  )
}
// x87 short integer (m16/m32): word/dword ptr, unsized defaults dword.
fn parse_mem_int2(s: &str) -> Option<AsmMemoryOperand> {
  parse_mem_impl(
    s,
    |op, d| match d {
      Some("word") => word_ptr(op),
      _ => dword_ptr(op),
    },
    32,
    Some(&["word", "dword"]),
  )
}
// x87 BCD (m80bcd): tbyte ptr only.
fn parse_mem_tbyte(s: &str) -> Option<AsmMemoryOperand> { parse_mem_impl(s, |op, _| tbyte_ptr(op), 32, Some(&["tbyte"])) }
fn parse_mem_impl<F>(s: &str, simple: F, min_reg_bits: u32, expected_size: Option<&'static [&'static str]>) -> Option<AsmMemoryOperand>
where
  F: Fn(AsmMemoryOperand, Option<&str>) -> AsmMemoryOperand,
{
  let s = s.trim();
  let (inner, declared_size) = {
    let lower = s.to_lowercase();
    if lower.starts_with("byte ptr ") {
      (&s[9..], Some("byte"))
    } else if lower.starts_with("word ptr ") {
      (&s[9..], Some("word"))
    } else if lower.starts_with("dword ptr ") {
      (&s[10..], Some("dword"))
    } else if lower.starts_with("qword ptr ") {
      (&s[10..], Some("qword"))
    } else if lower.starts_with("mmword ptr ") {
      (&s[11..], Some("mmword"))
    } else if lower.starts_with("xmmword ptr ") {
      (&s[12..], Some("xmmword"))
    } else if lower.starts_with("ymmword ptr ") {
      (&s[12..], Some("ymmword"))
    } else if lower.starts_with("zmmword ptr ") {
      (&s[12..], Some("zmmword"))
    } else if lower.starts_with("tbyte ptr ") {
      (&s[10..], Some("tbyte"))
    } else {
      (s, None)
    }
  };
  let inner = inner.trim();
  if let (Some(d), Some(exp)) = (declared_size, expected_size) {
    if !exp.contains(&d) {
      return None;
    }
  }
  let (inner, segment) = {
    let lower = inner.to_lowercase();
    let segs = ["es:", "cs:", "ss:", "ds:", "fs:", "gs:"];
    match segs.iter().find(|p| lower.starts_with(**p)).map(|p| *p) {
      Some(p) => (inner[p.len()..].trim(), Some(&p[..p.len() - 1])),
      None => (inner, None),
    }
  };
  if !inner.starts_with('[') || !inner.ends_with(']') {
    return None;
  }
  let expr = inner[1..inner.len() - 1].trim();

  // Tokenize into terms on top-level '+'/'-'
  let mut terms: Vec<(i64, String)> = Vec::new();
  let mut cur = String::new();
  let mut sign = 1i64;
  for c in expr.chars() {
    if c == '+' || c == '-' {
      let t = cur.trim();
      if !t.is_empty() {
        terms.push((sign, t.to_string()));
      }
      cur.clear();
      sign = if c == '+' { 1 } else { -1 };
    } else {
      cur.push(c);
    }
  }
  let t = cur.trim();
  if !t.is_empty() {
    terms.push((sign, t.to_string()));
  }
  if terms.is_empty() {
    return None;
  }

  let mut base: Option<MemBase> = None;
  let mut index: Option<MemIndex> = None;
  let mut disp: i64 = 0;

  for (sign, term) in terms {
    if let Some((reg, scale)) = term.split_once('*') {
      let scale: u8 = scale.trim().parse().ok()?;
      if scale != 1 && scale != 2 && scale != 4 && scale != 8 {
        return None;
      }
      if index.is_some() {
        return None;
      }
      let reg = reg.trim().to_lowercase();
      if reg64(&reg).is_some() || reg32(&reg).is_some() || regxmm(&reg).is_some() || regymm(&reg).is_some() || regzmm(&reg).is_some() {
        index = Some((reg, scale));
      } else {
        return None;
      }
    } else if let Some(r) = reg64(&term) {
      if base.is_none() {
        base = Some(MemBase::R64(r));
      } else if index.is_none() {
        index = Some((term.to_lowercase(), 1));
      } else {
        return None;
      }
    } else if let Some(r) = reg32(&term) {
      if base.is_none() {
        base = Some(MemBase::R32(r));
      } else if index.is_none() {
        index = Some((term.to_lowercase(), 1));
      } else {
        return None;
      }
    } else if let Some(r) = reg16(&term) {
      if base.is_none() {
        base = Some(MemBase::R16(r));
      } else if index.is_none() {
        index = Some((term.to_lowercase(), 1));
      } else {
        return None;
      }
    } else if let Some(v) = parse_imm(&term) {
      disp += sign * v;
    } else if regxmm(&term).is_some() || regymm(&term).is_some() || regzmm(&term).is_some() {
      if index.is_none() {
        index = Some((term.to_lowercase(), 1));
      } else {
        return None;
      }
    } else {
      return None;
    }
  }

  if let Some(b) = &base {
    let bits = match b {
      MemBase::R64(_) => 64,
      MemBase::R32(_) => 32,
      MemBase::R16(_) => 16,
    };
    if bits < min_reg_bits {
      return None;
    }
  }

  // The index register must match the base's width: in 64-bit code a 32-bit
  // index name (e.g. `[rbx+ecx*4]`) addresses through the full 64-bit register
  // (SIB index slot is 64-bit), so promote r32 index names to r64 here.
  let mem: AsmMemoryOperand = match (base, index) {
    // r16 base + r16 index → [bx+si] style (iced rejects this in 64-bit mode).
    (Some(MemBase::R16(b)), Some((name, _))) => b + reg16(&name)?,
    (Some(MemBase::R64(b)), Some((name, s))) => {
      let idx = if let Some(r) = reg64_promote(&name) {
        r * s
      } else if let Some(r) = regxmm(&name) {
        r * s
      } else if let Some(r) = regymm(&name) {
        r * s
      } else if let Some(r) = regzmm(&name) {
        r * s
      } else {
        return None;
      };
      b + idx
    }
    (Some(MemBase::R32(b)), Some((name, s))) => {
      let idx = if let Some(r) = reg32(&name) {
        r * s
      } else if let Some(r) = regxmm(&name) {
        r * s
      } else if let Some(r) = regymm(&name) {
        r * s
      } else if let Some(r) = regzmm(&name) {
        r * s
      } else {
        return None;
      };
      b + idx
    }
    (None, Some((name, s))) => {
      if let Some(r) = reg64_promote(&name) {
        r * s
      } else if let Some(r) = reg32(&name) {
        r * s
      } else if let Some(r) = regxmm(&name) {
        r * s
      } else if let Some(r) = regymm(&name) {
        r * s
      } else if let Some(r) = regzmm(&name) {
        r * s
      } else {
        return None;
      }
    }
    (Some(MemBase::R64(b)), None) => AsmMemoryOperand::from(b),
    (Some(MemBase::R32(b)), None) => AsmMemoryOperand::from(b),
    (Some(MemBase::R16(b)), None) => AsmMemoryOperand::from(b),
    (None, None) => AsmMemoryOperand::from(0i64),
  };
  let mem = if disp != 0 { mem + disp } else { mem };
  let mem = match segment {
    Some("fs") => mem.fs(),
    Some("gs") => mem.gs(),
    Some("es") => mem.es(),
    Some("cs") => mem.cs(),
    Some("ss") => mem.ss(),
    Some("ds") => mem.ds(),
    _ => mem,
  };
  Some(simple(mem, declared_size))
}

fn split_operands(s: &str) -> Vec<String> {
  let mut depth = 0u32;
  let mut ops: Vec<String> = Vec::new();
  let mut cur = String::new();
  for c in s.chars() {
    match c {
      '[' => {
        depth += 1;
        cur.push(c);
      }
      ']' => {
        depth = depth.saturating_sub(1);
        cur.push(c);
      }
      ',' if depth == 0 => {
        ops.push(cur.trim().to_string());
        cur = String::new();
      }
      _ => {
        cur.push(c);
      }
    }
  }
  let trimmed = cur.trim().to_string();
  if !trimmed.is_empty() {
    ops.push(trimmed);
  }
  ops
}

// --- EVEX operand modifiers -------------------------------------------------
//
// `{k1}`-`{k7}` opmask, `{z}` zeroing masking, `{sae}` suppress-all-exceptions,
// `{rn-sae}`/`{rd-sae}`/`{ru-sae}`/`{rz-sae}` embedded rounding, and memory
// broadcast `{1to2}`..`{1to64}`.  These suffix a register or memory operand
// (eg. `vaddps zmm0{k1}{z}, zmm1, dword ptr [rax]{1to16}`, `vaddsd xmm0,
// xmm1, xmm2{rn-sae}`) and are turned into the equivalent iced state on the
// operand; the encoder merges op0/op2 state and produces the EVEX bits.

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct OperandMods {
  mask: Option<u8>,
  zeroing: bool,
  sae: bool,
  rounding: Option<u8>,
  broadcast: bool,
}

impl OperandMods {
  fn is_empty(&self) -> bool { self.mask.is_none() && !self.zeroing && !self.sae && self.rounding.is_none() && !self.broadcast }
}

// Splits an operand token into its base form and parsed modifiers.  Returns
// None on malformed modifier syntax or an invalid modifier value.
fn parse_operand_mods(s: &str) -> Option<(String, OperandMods)> {
  let mut token = String::new();
  let mut groups: Vec<&str> = Vec::new();
  let mut in_brace = false;
  let mut brace_start = 0usize;
  for (i, c) in s.char_indices() {
    match c {
      '{' => {
        if in_brace {
          return None;
        }
        in_brace = true;
        brace_start = i;
      }
      '}' => {
        if !in_brace {
          return None;
        }
        in_brace = false;
        groups.push(&s[brace_start + 1..i]);
      }
      _ if !in_brace => token.push(c),
      _ => {}
    }
  }
  if in_brace {
    return None;
  }
  let mut m = OperandMods::default();
  for g in groups {
    let g = g.to_lowercase();
    if let Some(k) = g.strip_prefix('k') {
      if m.mask.is_some() {
        return None;
      }
      let n: u8 = k.parse().ok()?;
      if n < 1 || n > 7 {
        return None;
      }
      m.mask = Some(n);
    } else if g == "z" {
      m.zeroing = true;
    } else if g == "sae" {
      m.sae = true;
    } else if g == "rn-sae" {
      m.sae = true;
      m.rounding = Some(0);
    } else if g == "rd-sae" {
      m.sae = true;
      m.rounding = Some(1);
    } else if g == "ru-sae" {
      m.sae = true;
      m.rounding = Some(2);
    } else if g == "rz-sae" {
      m.sae = true;
      m.rounding = Some(3);
    } else if let Some(n) = g.strip_prefix("1to") {
      let n: u32 = n.parse().ok()?;
      if n != 2 && n != 4 && n != 8 && n != 16 && n != 32 && n != 64 {
        return None;
      }
      m.broadcast = true;
    } else {
      return None;
    }
  }
  if m.zeroing && m.mask.is_none() {
    return None;
  }
  Some((token, m))
}

// Applies opmask/zeroing/rounding state to an EVEX-capable register
// (xmm/ymm/zmm/k), which all carry the matching iced methods.
macro_rules! apply_reg_mods {
  ($reg:expr, $mods:expr) => {{
    let mut r = $reg;
    let m = $mods;
    if let Some(k) = m.mask {
      r = match k {
        1 => r.k1(),
        2 => r.k2(),
        3 => r.k3(),
        4 => r.k4(),
        5 => r.k5(),
        6 => r.k6(),
        _ => r.k7(),
      };
    }
    if m.zeroing {
      r = r.z();
    }
    r = match m.rounding {
      Some(0) => r.rn_sae(),
      Some(1) => r.rd_sae(),
      Some(2) => r.ru_sae(),
      Some(3) => r.rz_sae(),
      _ if m.sae => r.sae(),
      _ => r,
    };
    r
  }};
}

// Applies broadcast/opmask state to a memory operand.  `{1toN}` maps to iced's
// `bcst` (element size comes from the instruction's Code); `{k1}`-`{k7}` mask
// store forms.  Zeroing/rounding never apply to memory.
fn apply_mem_mods(op: AsmMemoryOperand, m: &OperandMods) -> Option<AsmMemoryOperand> {
  if m.zeroing || m.sae || m.rounding.is_some() {
    return None;
  }
  if m.broadcast {
    if m.mask.is_some() {
      return None;
    }
    return Some(iced_x86::code_asm::bcst(op));
  }
  let mut op = op;
  if let Some(k) = m.mask {
    op = match k {
      1 => op.k1(),
      2 => op.k2(),
      3 => op.k3(),
      4 => op.k4(),
      5 => op.k5(),
      6 => op.k6(),
      _ => op.k7(),
    };
  }
  Some(op)
}

fn assemble_line(a: &mut CodeAssembler, line: &str) -> Result<(), Box<dyn std::error::Error>> {
  let line = line.trim();
  if line.is_empty() {
    return Ok(());
  }

  let mut tokens = line.splitn(2, |c: char| c == ' ' || c == '\t');
  let mnemonic = tokens.next().ok_or("empty mnemonic")?.to_lowercase();
  let rest = tokens.next().unwrap_or("").trim();
  let operands: Vec<String> = if rest.is_empty() { vec![] } else { split_operands(rest) };
  let n = operands.len();

  let r64 = |s: &str| -> Option<AsmRegister64> {
    let (clean, m) = parse_operand_mods(s)?;
    if !m.is_empty() {
      return None;
    }
    reg64(&clean)
  };
  let r32 = |s: &str| -> Option<AsmRegister32> {
    let (clean, m) = parse_operand_mods(s)?;
    if !m.is_empty() {
      return None;
    }
    reg32(&clean)
  };
  let r16 = |s: &str| -> Option<AsmRegister16> {
    let (clean, m) = parse_operand_mods(s)?;
    if !m.is_empty() {
      return None;
    }
    reg16(&clean)
  };
  let r8 = |s: &str| -> Option<AsmRegister8> {
    let (clean, m) = parse_operand_mods(s)?;
    if !m.is_empty() {
      return None;
    }
    reg8(&clean)
  };

  let imm_i32 = |s: &str| -> Option<i32> { parse_imm(s).map(|v| v as i32) };
  let imm_u32 = |s: &str| -> Option<u32> { parse_imm(s).and_then(|v| u32::try_from(v).ok()) };
  let imm_u64 = |s: &str| -> Option<u64> { parse_imm(s).map(|v| v as u64) };
  let imm_u8 = |s: &str| -> Option<u8> { parse_imm(s).and_then(|v| u8::try_from(v).ok()) };

  let mem_q = |s: &str| -> Option<AsmMemoryOperand> { parse_mem_qword(s) };
  let mem_d = |s: &str| -> Option<AsmMemoryOperand> { parse_mem_dword(s) };
  let mem_w = |s: &str| -> Option<AsmMemoryOperand> { parse_mem_word(s) };
  let mem_b = |s: &str| -> Option<AsmMemoryOperand> { parse_mem_byte(s) };
  let mem_uq = |s: &str| -> Option<AsmMemoryOperand> { parse_mem_unsized(s) };

  // Memory parsers.  A `{1toN}` broadcast relaxes the size check: the size
  // qualifier then names the broadcast element (dword/qword ptr) rather than
  // the vector size, which the instruction's Code pins down.
  let mem_q = |s: &str| -> Option<AsmMemoryOperand> {
    let (clean, m) = parse_operand_mods(s)?;
    let op = if m.broadcast { parse_mem_any(&clean)? } else { parse_mem_qword(&clean)? };
    apply_mem_mods(op, &m)
  };
  let mem_d = |s: &str| -> Option<AsmMemoryOperand> {
    let (clean, m) = parse_operand_mods(s)?;
    let op = if m.broadcast { parse_mem_any(&clean)? } else { parse_mem_dword(&clean)? };
    apply_mem_mods(op, &m)
  };
  let mem_w = |s: &str| -> Option<AsmMemoryOperand> {
    let (clean, m) = parse_operand_mods(s)?;
    let op = if m.broadcast { parse_mem_any(&clean)? } else { parse_mem_word(&clean)? };
    apply_mem_mods(op, &m)
  };
  let mem_b = |s: &str| -> Option<AsmMemoryOperand> {
    let (clean, m) = parse_operand_mods(s)?;
    let op = if m.broadcast { parse_mem_any(&clean)? } else { parse_mem_byte(&clean)? };
    apply_mem_mods(op, &m)
  };
  let mem_uq = |s: &str| -> Option<AsmMemoryOperand> {
    let (clean, m) = parse_operand_mods(s)?;
    let op = if m.broadcast { parse_mem_any(&clean)? } else { parse_mem_unsized(&clean)? };
    apply_mem_mods(op, &m)
  };
  // x87 memory operand parsers (see the free fns above for the size rules).
  let mem_fp = |s: &str| -> Option<AsmMemoryOperand> {
    let (c, m) = parse_operand_mods(s)?;
    apply_mem_mods(parse_mem_fp(&c)?, &m)
  };
  let mem_fpt = |s: &str| -> Option<AsmMemoryOperand> {
    let (c, m) = parse_operand_mods(s)?;
    apply_mem_mods(parse_mem_fpt(&c)?, &m)
  };
  let mem_int = |s: &str| -> Option<AsmMemoryOperand> {
    let (c, m) = parse_operand_mods(s)?;
    apply_mem_mods(parse_mem_int(&c)?, &m)
  };
  let mem_int2 = |s: &str| -> Option<AsmMemoryOperand> {
    let (c, m) = parse_operand_mods(s)?;
    apply_mem_mods(parse_mem_int2(&c)?, &m)
  };
  let mem_tb = |s: &str| -> Option<AsmMemoryOperand> {
    let (c, m) = parse_operand_mods(s)?;
    apply_mem_mods(parse_mem_tbyte(&c)?, &m)
  };
  // x87 FPU stack register: st(0)…st(7) (CE syntax).
  let rst = |s: &str| -> Option<AsmRegisterSt> {
    let (clean, m) = parse_operand_mods(s)?;
    if !m.is_empty() {
      return None;
    }
    regst(&clean)
  };

  // SIMD register / memory helpers (xmm/ymm/zmm/k, *word ptr mem).
  let rx = |s: &str| -> Option<AsmRegisterXmm> {
    let (clean, m) = parse_operand_mods(s)?;
    Some(apply_reg_mods!(regxmm(&clean)?, m))
  };
  let ry = |s: &str| -> Option<AsmRegisterYmm> {
    let (clean, m) = parse_operand_mods(s)?;
    Some(apply_reg_mods!(regymm(&clean)?, m))
  };
  let rz = |s: &str| -> Option<AsmRegisterZmm> {
    let (clean, m) = parse_operand_mods(s)?;
    Some(apply_reg_mods!(regzmm(&clean)?, m))
  };
  let rk = |s: &str| -> Option<AsmRegisterK> {
    let (clean, m) = parse_operand_mods(s)?;
    Some(apply_reg_mods!(regk(&clean)?, m))
  };
  let rm = |s: &str| -> Option<AsmRegisterMm> {
    let (clean, m) = parse_operand_mods(s)?;
    if !m.is_empty() {
      return None;
    }
    regmm(&clean)
  };
  let rt = |s: &str| -> Option<AsmRegisterTmm> {
    let (clean, m) = parse_operand_mods(s)?;
    if !m.is_empty() {
      return None;
    }
    regtmm(&clean)
  };
  let rbnd = |s: &str| -> Option<AsmRegisterBnd> {
    let (clean, m) = parse_operand_mods(s)?;
    if !m.is_empty() {
      return None;
    }
    regbnd(&clean)
  };
  let rseg = |s: &str| -> Option<AsmRegisterSegment> {
    let (clean, m) = parse_operand_mods(s)?;
    if !m.is_empty() {
      return None;
    }
    regsegment(&clean)
  };
  let mem_m = |s: &str| -> Option<AsmMemoryOperand> {
    let (clean, m) = parse_operand_mods(s)?;
    let op = if m.broadcast { parse_mem_any(&clean)? } else { parse_mem_mm(&clean)? };
    apply_mem_mods(op, &m)
  };
  let mem_x = |s: &str| -> Option<AsmMemoryOperand> {
    let (clean, m) = parse_operand_mods(s)?;
    let op = if m.broadcast { parse_mem_any(&clean)? } else { parse_mem_xmm(&clean)? };
    apply_mem_mods(op, &m)
  };
  let mem_y = |s: &str| -> Option<AsmMemoryOperand> {
    let (clean, m) = parse_operand_mods(s)?;
    let op = if m.broadcast { parse_mem_any(&clean)? } else { parse_mem_ymm(&clean)? };
    apply_mem_mods(op, &m)
  };
  let mem_z = |s: &str| -> Option<AsmMemoryOperand> {
    let (clean, m) = parse_operand_mods(s)?;
    let op = if m.broadcast { parse_mem_any(&clean)? } else { parse_mem_zmm(&clean)? };
    apply_mem_mods(op, &m)
  };
  // Size-agnostic memory (accepts any declared size or none); used for
  // operands whose mnemonic implies the size (vmovd, pmovzx, movnt*, …).
  let mem_a = |s: &str| -> Option<AsmMemoryOperand> {
    let (clean, m) = parse_operand_mods(s)?;
    apply_mem_mods(parse_mem_any(&clean)?, &m)
  };

  macro_rules! alu_2op {
    ($a:ident . $method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r64(o0), imm_i32(o1)) {
        $a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r32(o0), imm_i32(o1)) {
        $a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r16(o0), imm_i32(o1)) {
        $a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r8(o0), r8(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r8(o0), imm_i32(o1)) {
        $a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (mem_q(o0), r64(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (mem_d(o0), r32(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (mem_w(o0), r16(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (mem_b(o0), r8(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_uq(o0), imm_i32(o1)) {
        $a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_q(o0), imm_i32(o1)) {
        $a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_d(o0), imm_i32(o1)) {
        $a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_w(o0), imm_i32(o1)) {
        $a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_b(o0), imm_i32(o1)) {
        $a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), mem_q(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), mem_d(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), mem_w(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r8(o0), mem_b(o1)) {
        $a.$method(d, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  macro_rules! bit_rm_imm {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_q(o0), imm_u32(o1)) {
        a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_d(o0), imm_u32(o1)) {
        a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_w(o0), imm_u32(o1)) {
        a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r64(o0), imm_u32(o1)) {
        a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r32(o0), imm_u32(o1)) {
        a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r16(o0), imm_u32(o1)) {
        a.$method(d, v)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // inc/dec/neg/not: any register or memory operand of any size (CE parity).
  macro_rules! unary_rm {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(r) = r64(o) {
        a.$method(r)?;
        return Ok(());
      }
      if let Some(r) = r32(o) {
        a.$method(r)?;
        return Ok(());
      }
      if let Some(r) = r16(o) {
        a.$method(r)?;
        return Ok(());
      }
      if let Some(r) = r8(o) {
        a.$method(r)?;
        return Ok(());
      }
      if let Some(m) = mem_q(o) {
        a.$method(m)?;
        return Ok(());
      }
      if let Some(m) = mem_d(o) {
        a.$method(m)?;
        return Ok(());
      }
      if let Some(m) = mem_w(o) {
        a.$method(m)?;
        return Ok(());
      }
      if let Some(m) = mem_b(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // shl/shr/sar/sal/rol/ror: r/m with immediate count, or r/m with cl.
  macro_rules! shift_rm {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let is_cl = o1.trim().eq_ignore_ascii_case("cl");
      if let (Some(d), Some(v)) = (r64(o0), imm_i32(o1)) {
        a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r32(o0), imm_i32(o1)) {
        a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r16(o0), imm_i32(o1)) {
        a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r8(o0), imm_i32(o1)) {
        a.$method(d, v)?;
        return Ok(());
      }
      if let (Some(m), Some(v)) = (mem_q(o0), imm_i32(o1)) {
        a.$method(m, v)?;
        return Ok(());
      }
      if let (Some(m), Some(v)) = (mem_d(o0), imm_i32(o1)) {
        a.$method(m, v)?;
        return Ok(());
      }
      if let (Some(m), Some(v)) = (mem_w(o0), imm_i32(o1)) {
        a.$method(m, v)?;
        return Ok(());
      }
      if let (Some(m), Some(v)) = (mem_b(o0), imm_i32(o1)) {
        a.$method(m, v)?;
        return Ok(());
      }
      if is_cl {
        if let Some(d) = r64(o0) {
          a.$method(d, gpr8::cl)?;
          return Ok(());
        }
        if let Some(d) = r32(o0) {
          a.$method(d, gpr8::cl)?;
          return Ok(());
        }
        if let Some(d) = r16(o0) {
          a.$method(d, gpr8::cl)?;
          return Ok(());
        }
        if let Some(d) = r8(o0) {
          a.$method(d, gpr8::cl)?;
          return Ok(());
        }
        if let Some(m) = mem_q(o0) {
          a.$method(m, gpr8::cl)?;
          return Ok(());
        }
        if let Some(m) = mem_d(o0) {
          a.$method(m, gpr8::cl)?;
          return Ok(());
        }
        if let Some(m) = mem_w(o0) {
          a.$method(m, gpr8::cl)?;
          return Ok(());
        }
        if let Some(m) = mem_b(o0) {
          a.$method(m, gpr8::cl)?;
          return Ok(());
        }
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // mul/div/idiv/imul single-operand: r/m of any size.
  macro_rules! muldiv_1op {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(r) = r64(o) {
        a.$method(r)?;
        return Ok(());
      }
      if let Some(r) = r32(o) {
        a.$method(r)?;
        return Ok(());
      }
      if let Some(r) = r16(o) {
        a.$method(r)?;
        return Ok(());
      }
      if let Some(r) = r8(o) {
        a.$method(r)?;
        return Ok(());
      }
      if let Some(m) = mem_q(o) {
        a.$method(m)?;
        return Ok(());
      }
      if let Some(m) = mem_d(o) {
        a.$method(m)?;
        return Ok(());
      }
      if let Some(m) = mem_w(o) {
        a.$method(m)?;
        return Ok(());
      }
      if let Some(m) = mem_b(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // setcc: r8 or m8.
  macro_rules! setcc {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(r) = r8(o) {
        a.$method(r)?;
        return Ok(());
      }
      if let Some(m) = mem_b(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // cmovcc: r16/r32/r64 dest, r/m16/32/64 src.
  macro_rules! cmovcc {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // bsf/bsr: reg ← reg or reg ← mem.
  macro_rules! bsf_bsr {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // xchg: reg↔reg (same size) or reg↔mem.
  macro_rules! xchg_rm {
    () => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.xchg(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.xchg(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.xchg(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r8(o0), r8(o1)) {
        a.xchg(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), r64(o1)) {
        a.xchg(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), r32(o1)) {
        a.xchg(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_w(o0), r16(o1)) {
        a.xchg(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_b(o0), r8(o1)) {
        a.xchg(m, s)?;
        return Ok(());
      }
      // xchg is symmetric; iced only accepts (mem, reg) so flip the operands.
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.xchg(m, d)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.xchg(m, d)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.xchg(m, d)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r8(o0), mem_b(o1)) {
        a.xchg(m, d)?;
        return Ok(());
      }
      Err(format!("invalid xchg operands: {}, {}", o0, o1).into())
    }};
  }

  // ---- SIMD (SSE / AVX / AVX-512) ----
  //
  // These macros read `operands`, `n`, and the `a` CodeAssembler from the
  // enclosing scope, exactly like the ALU macros above.  Each macro is only
  // used for instructions whose iced_x86 impl set matches the shapes emitted.

  // SSE 2-operand compute: `op xmm, xmm/mem` (dest must be a register).
  macro_rules! sse_x2 {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // SSE 2-operand move: `op xmm, xmm/mem` and `op mem, xmm`.
  macro_rules! sse_mv2 {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = ($mem(o0), rx(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // SSE 3-operand immediate: `op xmm, xmm/mem, imm8`.
  macro_rules! sse_x2i {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rx(o0), $mem(o1), imm_u8(o2)) {
        a.$method(d, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  // SSE float→MMX convert (cvtps2pi/cvtpd2pi/cvttps2pi/cvttpd2pi): `op mm, xmm/mem`.
  macro_rules! sse_mm_f2i {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rm(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rm(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // SSE MMX→float convert (cvtpi2ps/cvtpi2pd): `op xmm, mm/mem`.
  macro_rules! sse_i2f_mm {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rm(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // 1-operand memory-only instruction (clflush/xsave/fxsave/…): `op [mem]`.
  macro_rules! mem1 {
    ($($name:literal => $method:ident),+ $(,)?) => {{
      let o0 = &operands[0];
      if let Some(m) = mem_a(o0) {
        match mnemonic.as_str() {
          $($name => { a.$method(m)?; return Ok(()); })+
          _ => {}
        }
      }
      Err(format!("invalid {} operand: {}", mnemonic, o0).into())
    }};
  }

  // AVX 2-operand compute (xmm/ymm/zmm): `op reg, reg/mem`, dest must be reg.
  macro_rules! avx_x2 {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), rz(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), $memz(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX 2-operand only, xmm/ymm (vrcpps/vrsqrtps have no zmm form).
  macro_rules! avx_x2_xy {
    ($method:ident, $memx:expr, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX 3-operand (with 2-operand dup), xmm/ymm only (vpand/vpor/… have no zmm form).
  macro_rules! avx_x3_xy {
    ($method:ident, $memx:expr, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if n == 3 {
        let o2 = &operands[2];
        if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
          a.$method(d, s1, s2)?;
          return Ok(());
        }
        if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), $memx(o2)) {
          a.$method(d, s1, m)?;
          return Ok(());
        }
        if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) {
          a.$method(d, s1, s2)?;
          return Ok(());
        }
        if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), $memy(o2)) {
          a.$method(d, s1, m)?;
          return Ok(());
        }
      } else {
        if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
          a.$method(d, d, s)?;
          return Ok(());
        }
        if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
          a.$method(d, d, m)?;
          return Ok(());
        }
        if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
          a.$method(d, d, s)?;
          return Ok(());
        }
        if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
          a.$method(d, d, m)?;
          return Ok(());
        }
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX 2-operand move both directions, xmm/ymm/zmm (vmovaps/vmovups/…).
  macro_rules! avx_mv2 {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = ($memx(o0), rx(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = ($memy(o0), ry(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), rz(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), $memz(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = ($memz(o0), rz(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX 2-operand move both directions, xmm/ymm only (vmovdqa/vmovdqu/…).
  macro_rules! avx_mv2_xy {
    ($method:ident, $memx:expr, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = ($memx(o0), rx(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = ($memy(o0), ry(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX 3-operand (with 2-operand duplicate form), xmm/ymm/zmm.
  macro_rules! avx_x3 {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if n == 3 {
        let o2 = &operands[2];
        if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
          a.$method(d, s1, s2)?;
          return Ok(());
        }
        if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), $memx(o2)) {
          a.$method(d, s1, m)?;
          return Ok(());
        }
        if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) {
          a.$method(d, s1, s2)?;
          return Ok(());
        }
        if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), $memy(o2)) {
          a.$method(d, s1, m)?;
          return Ok(());
        }
        if let (Some(d), Some(s1), Some(s2)) = (rz(o0), rz(o1), rz(o2)) {
          a.$method(d, s1, s2)?;
          return Ok(());
        }
        if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), $memz(o2)) {
          a.$method(d, s1, m)?;
          return Ok(());
        }
      } else {
        if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
          a.$method(d, d, s)?;
          return Ok(());
        }
        if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
          a.$method(d, d, m)?;
          return Ok(());
        }
        if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
          a.$method(d, d, s)?;
          return Ok(());
        }
        if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
          a.$method(d, d, m)?;
          return Ok(());
        }
        if let (Some(d), Some(s)) = (rz(o0), rz(o1)) {
          a.$method(d, d, s)?;
          return Ok(());
        }
        if let (Some(d), Some(m)) = (rz(o0), $memz(o1)) {
          a.$method(d, d, m)?;
          return Ok(());
        }
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX 3-operand only (no 2-operand form), xmm/ymm/zmm.
  macro_rules! avx_x3o {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), $memx(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), $memy(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (rz(o0), rz(o1), rz(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), $memz(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX 3-operand + imm8 (vpclmulqdq): `op x/y/z, x/y/z, x/y/z/mem, imm8`.
  macro_rules! avx_x3o_i {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), $memx(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (ry(o0), ry(o1), ry(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (ry(o0), ry(o1), $memy(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rz(o0), rz(o1), rz(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rz(o0), rz(o1), $memz(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX 3-operand only, xmm/ymm (no zmm: vphaddw/vphsubw/…).
  macro_rules! avx_x3o_xy {
    ($method:ident, $memx:expr, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), $memx(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), $memy(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX 3-operand reg-only, xmm (vmovlhps/vmovhlps).
  macro_rules! avx_r3 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX 2-operand reg-only, xmm (vmaskmovdqu).
  macro_rules! avx_r2 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX memory-only load, x/ymm (vlddqu).
  macro_rules! avx_ld {
    ($method:ident, $memx:expr, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX low/high element moves (vmovlps/vmovhps/vmovlpd/vmovhpd): iced only
  // exposes the store form `op mem, xmm` and the 3-operand load `op_3 xmm,
  // xmm, mem` (no 2-operand load form).
  macro_rules! avx_lh {
    ($store:ident, $load3:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if n == 2 {
        if let (Some(m), Some(s)) = ($mem(o0), rx(o1)) {
          a.$store(m, s)?;
          return Ok(());
        }
      } else {
        let o2 = &operands[2];
        if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), $mem(o2)) {
          a.$load3(d, s1, m)?;
          return Ok(());
        }
      }
      Err(format!("invalid {} operands: {}", stringify!($store), operands.join(", ")).into())
    }};
  }

  // AVX compare 3-operand: `op k, reg, reg/mem` (AVX-512) or
  // `op reg, reg, reg/mem` (AVX).  Register dest only has xmm/ymm forms.
  macro_rules! avx_x3k {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), rx(o1), rx(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), rx(o1), $memx(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), ry(o1), ry(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), ry(o1), $memy(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), rz(o1), rz(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), rz(o1), $memz(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), $memx(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), $memy(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX 3-operand immediate: `op reg, reg/mem, imm8` (xmm/ymm/zmm).
  macro_rules! avx_2i {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rx(o0), $memx(o1), imm_u8(o2)) {
        a.$method(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (ry(o0), ry(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (ry(o0), $memy(o1), imm_u8(o2)) {
        a.$method(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rz(o0), rz(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rz(o0), $memz(o1), imm_u8(o2)) {
        a.$method(d, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX 3-operand immediate, register source only (vpslldq/vpsrldq).
  macro_rules! avx_2i_reg {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (ry(o0), ry(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rz(o0), rz(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX 4-operand immediate, xmm/ymm only (vblendps/vpblendw/…).
  macro_rules! avx_3i_xy {
    ($method:ident, $memx:expr, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), $memx(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (ry(o0), ry(o1), ry(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (ry(o0), ry(o1), $memy(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX-512 4-operand immediate, ymm/zmm only (vshufi*/vshuff*).
  macro_rules! avx_3i_yz {
    ($method:ident, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (ry(o0), ry(o1), ry(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (ry(o0), ry(o1), $memy(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rz(o0), rz(o1), rz(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rz(o0), rz(o1), $memz(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX-512 4-operand compare immediate (vcmpps/vcmppd): k-dest x/y/z,
  // register dest x/y.
  macro_rules! avx_cmp3i {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(k), Some(s1), Some(s2), Some(i)) = (rk(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(k, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m), Some(i)) = (rk(o0), rx(o1), $memx(o2), imm_u8(o3)) {
        a.$method(k, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(s2), Some(i)) = (rk(o0), ry(o1), ry(o2), imm_u8(o3)) {
        a.$method(k, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m), Some(i)) = (rk(o0), ry(o1), $memy(o2), imm_u8(o3)) {
        a.$method(k, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(s2), Some(i)) = (rk(o0), rz(o1), rz(o2), imm_u8(o3)) {
        a.$method(k, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m), Some(i)) = (rk(o0), rz(o1), $memz(o2), imm_u8(o3)) {
        a.$method(k, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), $memx(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (ry(o0), ry(o1), ry(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (ry(o0), ry(o1), $memy(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX scalar 3-operand (with 2-operand duplicate form), xmm only.
  macro_rules! avx_sc3 {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if n == 3 {
        let o2 = &operands[2];
        if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
          a.$method(d, s1, s2)?;
          return Ok(());
        }
        if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), $mem(o2)) {
          a.$method(d, s1, m)?;
          return Ok(());
        }
      } else {
        if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
          a.$method(d, d, s)?;
          return Ok(());
        }
        if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
          a.$method(d, d, m)?;
          return Ok(());
        }
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX scalar 4-operand immediate (vroundss/vroundsd): xmm only.
  macro_rules! avx_sc3i {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), $mem(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX scalar 3-operand only (FMA3 sd/ss): `op xmm, xmm, xmm/m64-32`.
  macro_rules! avx_sc3o {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), $mem(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX scalar 4-operand compare immediate (vcmpss/vcmpsd): k-dest or reg.
  macro_rules! avx_sc3k {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(k), Some(s1), Some(s2), Some(i)) = (rk(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(k, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m), Some(i)) = (rk(o0), rx(o1), $mem(o2), imm_u8(o3)) {
        a.$method(k, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), $mem(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // FP16: scalar 4-op compare immediate, k-dest only (vcmpsh).
  macro_rules! avx_sc3ko {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(k), Some(s1), Some(s2), Some(i)) = (rk(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(k, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m), Some(i)) = (rk(o0), rx(o1), $mem(o2), imm_u8(o3)) {
        a.$method(k, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX shifts (vpsllw/vpslld/vpsllq/vpsrlw/vpsrld/vpsrlq/vpsraw/vpsrad):
  // `op reg, reg, imm8` or `op reg, reg, xmm/mem`.
  macro_rules! avx_sh {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (ry(o0), ry(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rz(o0), rz(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(c)) = (rx(o0), rx(o1), rx(o2)) {
        a.$method(d, s, c)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(m)) = (rx(o0), rx(o1), $memx(o2)) {
        a.$method(d, s, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(c)) = (ry(o0), ry(o1), rx(o2)) {
        a.$method(d, s, c)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(m)) = (ry(o0), ry(o1), $memx(o2)) {
        a.$method(d, s, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(c)) = (rz(o0), rz(o1), rx(o2)) {
        a.$method(d, s, c)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(m)) = (rz(o0), rz(o1), $memx(o2)) {
        a.$method(d, s, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX pack-converts, widening (vcvtps2pd/vcvtdq2pd/vcvtps2qq):
  // (X,X),(Y,X),(Z,Y) with memory.
  macro_rules! avx_cvt_wide {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), $memz(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX pack-converts, narrowing (vcvtpd2ps/vcvtpd2dq/vcvttpd2dq/vcvtqq2ps):
  // (X,X),(X,Y),(Y,Z).
  macro_rules! avx_cvt_narrow {
    ($method:ident, $memx:expr, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rx(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), rz(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX pack-converts, same width (vcvtps2dq/vcvtdq2ps/vcvtqq2pd/vcvtpd2qq/…):
  // (X,X),(Y,Y),(Z,Z).
  macro_rules! avx_cvt_same {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), rz(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), $memz(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // SSE shifts (psllw/pslld/psllq/psrlw/psrld/psrlq/psraw/psrad):
  // `op xmm, imm8` or `op xmm, xmm/mem` (variable count).
  macro_rules! sse_sh {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(i)) = (rx(o0), imm_u8(o1)) {
        a.$method(d, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(c)) = (rx(o0), rx(o1)) {
        a.$method(d, c)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // SSE shifts, immediate only (pslldq/psrldq): `op xmm, imm8`.
  macro_rules! sse_shq {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(i)) = (rx(o0), imm_u8(o1)) {
        a.$method(d, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // Shared SSE/MMX 2-operand integer op (paddb/psubb/…): try xmm, then mm.
  macro_rules! sse_x2_mm {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rm(o0), rm(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rm(o0), mem_m(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // Shared SSE/MMX shift (psllw/psrlw/psraw/…): xmm or mm, reg/mem/imm.
  macro_rules! sse_sh_mm {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(i)) = (rx(o0), imm_u8(o1)) {
        a.$method(d, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(c)) = (rx(o0), rx(o1)) {
        a.$method(d, c)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(i)) = (rm(o0), imm_u8(o1)) {
        a.$method(d, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(c)) = (rm(o0), rm(o1)) {
        a.$method(d, c)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rm(o0), mem_m(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // Shared SSE/MMX 3-operand immediate (palignr): try xmm, then mm.
  macro_rules! sse_x2i_mm {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rx(o0), $mem(o1), imm_u8(o2)) {
        a.$method(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rm(o0), rm(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rm(o0), mem_m(o1), imm_u8(o2)) {
        a.$method(d, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  // AVX test 2-operand (vptest/vtestps/vtestpd): xmm/ymm, reg or mem.
  macro_rules! avx_test2 {
    ($method:ident, $memx:expr, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX vpmovzx*/vpmovsx*: dest x/y/z, src xmm (or ymm for the Z dest of the
  // bw/wd/dq variants, selected with $srcz).
  macro_rules! avx_pmov {
    ($method:ident, $srcz:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), mem_a(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), $srcz(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), mem_a(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX-512 k-dest 4-operand immediate: `op k, x/y/z, x/y/z/mem, imm8`
  // (vpcmp*/vpcmpu*).
  macro_rules! avx_3ik {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(k), Some(s1), Some(s2), Some(i)) = (rk(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(k, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m), Some(i)) = (rk(o0), rx(o1), $memx(o2), imm_u8(o3)) {
        a.$method(k, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(s2), Some(i)) = (rk(o0), ry(o1), ry(o2), imm_u8(o3)) {
        a.$method(k, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m), Some(i)) = (rk(o0), ry(o1), $memy(o2), imm_u8(o3)) {
        a.$method(k, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(s2), Some(i)) = (rk(o0), rz(o1), rz(o2), imm_u8(o3)) {
        a.$method(k, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m), Some(i)) = (rk(o0), rz(o1), $memz(o2), imm_u8(o3)) {
        a.$method(k, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX-512 narrowing store: `op xmm/ymm/mem, xmm/ymm/zmm` (vpmov*).
  // iced's memory and register destinations are both accepted as-is; the
  // register destination may be xmm or ymm depending on the mnemonic.
  // `yes`/`no` selects whether the (ymm, zmm) form exists (vpmovdw/qd/wb do).
  macro_rules! avx_pmovs {
    ($method:ident, yes) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rx(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), rz(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), rx(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), ry(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), rz(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
    ($method:ident, no) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rx(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rx(o0), rz(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), rx(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), ry(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), rz(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }
  // encodes with its own iced method. The outer match arm guarantees
  // `mnemonic` is one of the listed values, so the `_` arm is unreachable.
  macro_rules! simd {
    ($(($m:literal) => $body:expr),+ $(,)?) => {
      match mnemonic.as_str() {
        $( $m => $body, )+
        _ => unreachable!(),
      }
    };
  }

  // SSE scalar compare (comiss/comisd/ucomiss/ucomisd): `op xmm, xmm/m32-64`.
  macro_rules! sse_cmp {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // SSE scalar int→float convert (cvtsi2ss/cvtsi2sd): `op xmm, r32/r64/m32-64`.
  macro_rules! sse_cvt_i2f {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), r32(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rx(o0), r64(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // SSE scalar float→int convert (cvtss2si/cvttss2si/…): `op r32/r64, xmm/m32-64`.
  macro_rules! sse_cvt_f2i {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r32(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // SSE mask extraction (movmskps/movmskpd/pmovmskb): `op r32/r64, xmm`.
  macro_rules! sse_msk {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r32(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // SSE non-temporal store (movntps/movntpd/movntdq): `op m128, xmm`.
  macro_rules! sse_nt {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(m), Some(s)) = (mem_a(o0), rx(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FP16: scalar 2-operand (vcomish/vucomish): `op xmm, xmm/m64`.
  macro_rules! avx_sc2 {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FP16: k-dest 2-op immediate, vector (vfpclassph): `op k, x/y/z/mem, imm8`.
  macro_rules! avx_2ik {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(k), Some(s), Some(i)) = (rk(o0), rx(o1), imm_u8(o2)) {
        a.$method(k, s, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(m), Some(i)) = (rk(o0), $memx(o1), imm_u8(o2)) {
        a.$method(k, m, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s), Some(i)) = (rk(o0), ry(o1), imm_u8(o2)) {
        a.$method(k, s, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(m), Some(i)) = (rk(o0), $memy(o1), imm_u8(o2)) {
        a.$method(k, m, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(s), Some(i)) = (rk(o0), rz(o1), imm_u8(o2)) {
        a.$method(k, s, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(m), Some(i)) = (rk(o0), $memz(o1), imm_u8(o2)) {
        a.$method(k, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX-512 compress store/reg: dest is reg OR mem, src is reg (vcompress*).
  macro_rules! avx_compress {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = ($memx(o0), rx(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = ($memy(o0), ry(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), rz(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = ($memz(o0), rz(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AVX-512 broadcasts (vbroadcastf32x4/…): 2-op with memory source.  Level
  // `yz` (vbroadcastf32x2/i32x2): `op y/z, xmm/m64`; `yzm`
  // (vbroadcastf32x4/f64x2/i32x4/i64x2): `op y/z, m128`; `zm`
  // (vbroadcastf32x8/f64x4/i32x8/i64x4): `op z, m256`.
  macro_rules! avx_bcast {
    ($method:ident, yz, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (ry(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
    ($method:ident, yzm, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (ry(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
    ($method:ident, zm, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rz(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FMA4 pack: `op x/y, x/y, x/y/mem, x/y/mem` (4 operands, mem in slot 2
  // or 3).
  macro_rules! avx_fma4 {
    ($method:ident, $memx:expr, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(s3)) = (rx(o0), rx(o1), rx(o2), rx(o3)) {
        a.$method(d, s1, s2, s3)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(s3)) = (rx(o0), rx(o1), $memx(o2), rx(o3)) {
        a.$method(d, s1, m, s3)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(m)) = (rx(o0), rx(o1), rx(o2), $memx(o3)) {
        a.$method(d, s1, s2, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(s3)) = (ry(o0), ry(o1), ry(o2), ry(o3)) {
        a.$method(d, s1, s2, s3)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(s3)) = (ry(o0), ry(o1), $memy(o2), ry(o3)) {
        a.$method(d, s1, m, s3)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(m)) = (ry(o0), ry(o1), ry(o2), $memy(o3)) {
        a.$method(d, s1, s2, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // FMA4 scalar: `op xmm, xmm, xmm/mem, xmm/mem` (4 operands).
  macro_rules! avx_fma4s {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(s3)) = (rx(o0), rx(o1), rx(o2), rx(o3)) {
        a.$method(d, s1, s2, s3)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(s3)) = (rx(o0), rx(o1), $mem(o2), rx(o3)) {
        a.$method(d, s1, m, s3)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(m)) = (rx(o0), rx(o1), rx(o2), $mem(o3)) {
        a.$method(d, s1, s2, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX-512 lane extract (vextractf32x4/f64x2/i32x4/i64x2): dest xmm/m128,
  // src ymm/zmm, imm8.
  macro_rules! avx_extract {
    ($method:ident, $memx:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), ry(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(i)) = ($memx(o0), ry(o1), imm_u8(o2)) {
        a.$method(m, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rx(o0), rz(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(i)) = ($memx(o0), rz(o1), imm_u8(o2)) {
        a.$method(m, s, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX-512 lane extract 256 (vextractf32x8/f64x4/i32x8/i64x4): dest ymm/m256,
  // src zmm, imm8.
  macro_rules! avx_extract256 {
    ($method:ident, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (ry(o0), rz(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(i)) = ($memy(o0), rz(o1), imm_u8(o2)) {
        a.$method(m, s, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX-512 lane insert (vinsertf32x4/f64x2/i32x4/i64x2): dest y/z, src1 y/z,
  // src2 xmm/m128, imm8.
  macro_rules! avx_insert {
    ($method:ident, $memx:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (ry(o0), ry(o1), rx(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (ry(o0), ry(o1), $memx(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rz(o0), rz(o1), rx(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rz(o0), rz(o1), $memx(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AVX-512 lane insert 256 (vinsertf32x8/f64x4/i32x8/i64x4): dest zmm,
  // src1 zmm, src2 ymm/m256, imm8.
  macro_rules! avx_insert256 {
    ($method:ident, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rz(o0), rz(o1), ry(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rz(o0), rz(o1), $memy(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // 2-op reg <- k (vpmovm2*, vpbroadcastmb2q/mw2d): dest x/y/z, src k.
  macro_rules! avx_r2k {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(k)) = (rx(o0), rk(o1)) {
        a.$method(d, k)?;
        return Ok(());
      }
      if let (Some(d), Some(k)) = (ry(o0), rk(o1)) {
        a.$method(d, k)?;
        return Ok(());
      }
      if let (Some(d), Some(k)) = (rz(o0), rk(o1)) {
        a.$method(d, k)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // 2-op k <- reg (vpmov*2m): dest k, src x/y/z.
  macro_rules! avx_k2r {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(k), Some(s)) = (rk(o0), rx(o1)) {
        a.$method(k, s)?;
        return Ok(());
      }
      if let (Some(k), Some(s)) = (rk(o0), ry(o1)) {
        a.$method(k, s)?;
        return Ok(());
      }
      if let (Some(k), Some(s)) = (rk(o0), rz(o1)) {
        a.$method(k, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FP16: k-dest 2-op immediate, scalar (vfpclasssh): `op k, xmm/m, imm8`.
  macro_rules! avx_sc2k {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(k), Some(s), Some(i)) = (rk(o0), rx(o1), imm_u8(o2)) {
        a.$method(k, s, i as i32)?;
        return Ok(());
      }
      if let (Some(k), Some(m), Some(i)) = (rk(o0), $mem(o1), imm_u8(o2)) {
        a.$method(k, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // FP16: named-predicate compare, vector: `op k, x/y/z, x/y/z/mem`.
  macro_rules! avx_k3xyz {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), rx(o1), rx(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), rx(o1), $memx(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), ry(o1), ry(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), ry(o1), $memy(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), rz(o1), rz(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), rz(o1), $memz(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // FP16: named-predicate compare, scalar: `op k, xmm, xmm/m`.
  macro_rules! avx_k3 {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), rx(o1), rx(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), rx(o1), $mem(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // Named compare aliases, packed (vcmpeqps/vcmpltpd/…): `op k|x, x, x/m`,
  // k|y/y/m, k|z/z/m.
  macro_rules! avx_cmp3a {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), rx(o1), rx(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), rx(o1), $memx(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), ry(o1), ry(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), ry(o1), $memy(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), rz(o1), rz(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), rz(o1), $memz(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), $memx(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), $memy(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // Named compare aliases, scalar (vcmpeqss/vcmpltss/…): `op k|x, x, x/m`.
  macro_rules! avx_cmp3a_s {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(k), Some(s1), Some(s2)) = (rk(o0), rx(o1), rx(o2)) {
        a.$method(k, s1, s2)?;
        return Ok(());
      }
      if let (Some(k), Some(s1), Some(m)) = (rk(o0), rx(o1), $mem(o2)) {
        a.$method(k, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), $mem(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // Gather: VEX 3-operand form `op dest, mem, mask`.  Level token is `x` or
  // `xy` (vgatherqps_3/vpgatherqd_3 only exist as (X,mem,X)).
  macro_rules! avx_g3 {
    ($method:ident, $method3:ident, x) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(m), Some(k)) = (rx(o0), mem_a(o1), rx(o2)) {
        a.$method3(d, m, k)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
    ($method:ident, $method3:ident, xy) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(m), Some(k)) = (rx(o0), mem_a(o1), rx(o2)) {
        a.$method3(d, m, k)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(k)) = (ry(o0), mem_a(o1), ry(o2)) {
        a.$method3(d, m, k)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // Gather: EVEX 2-operand form `op dest, mem`.  EVEX gathers are always
  // masked (iced hardcodes k1 in the code) and take the opmask state from the
  // destination register, so apply `{k1}` to it.  Level `xy` (vgatherqps/
  // vpgatherqd have no ZMM dest form) or `xyz`.
  macro_rules! avx_g2 {
    ($method:ident, xy) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
        a.$method(d.k1(), m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), mem_a(o1)) {
        a.$method(d.k1(), m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
    ($method:ident, xyz) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
        a.$method(d.k1(), m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), mem_a(o1)) {
        a.$method(d.k1(), m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), mem_a(o1)) {
        a.$method(d.k1(), m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // Scatter: EVEX 2-operand form `op mem, src`.  EVEX scatters are always
  // masked (iced hardcodes k1 in the code), so apply `{k1}` to the memory
  // operand.  Level `xy` (vscatterqps/vpscatterqd have no ZMM src form) or
  // `xyz`.
  macro_rules! avx_s2 {
    ($method:ident, xy) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(m), Some(s)) = (mem_a(o0), rx(o1)) {
        a.$method(m.k1(), s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), ry(o1)) {
        a.$method(m.k1(), s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
    ($method:ident, xyz) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(m), Some(s)) = (mem_a(o0), rx(o1)) {
        a.$method(m.k1(), s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), ry(o1)) {
        a.$method(m.k1(), s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), rz(o1)) {
        a.$method(m.k1(), s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FP16 conversions: dest x/y/z widening from a narrower source.
  // $src_sel selects the second-register matcher (rx for the y form, etc.).
  macro_rules! cvt_zy {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), $memz(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FP16 conversions: dest x/y/z, source always xmm.
  macro_rules! cvt_zx {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), $memz(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FP16 conversions: dest x/y, source wider (vcvtps2phx/vcvtdq2ph).
  macro_rules! cvt_narrow {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rx(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), rz(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $memx(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), $memy(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FP16 conversions: dest always xmm (vcvtqq2ph/vcvtpd2ph and suffixed).
  macro_rules! cvt_xonly {
    ($method:ident, $mem:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rx(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rx(o0), rz(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), $mem(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FP16: memory-only converts (vcvtqq2phx etc.): `op xmm, m`.
  macro_rules! cvt_xm {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FP16: bf16 2-operand memory-only converts (vcvtneoph2ps etc.).
  macro_rules! cvt_ph2ps_mem {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), mem_a(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // vcvtps2ph (VEX): `op xmm/ymm/m, xmm/ymm/zmm, imm8`.
  macro_rules! cvt_ps2ph {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rx(o0), ry(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (ry(o0), rz(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(i)) = (mem_a(o0), rx(o1), imm_u8(o2)) {
        a.$method(m, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(i)) = (mem_a(o0), ry(o1), imm_u8(o2)) {
        a.$method(m, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(i)) = (mem_a(o0), rz(o1), imm_u8(o2)) {
        a.$method(m, s, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // FP16 scalar to integer: `op r32/r64, xmm/m` (vcvtsh2si etc.).
  macro_rules! sc2si {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r32(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // FP16 integer to scalar: `op xmm, xmm, r32/r64/m` (vcvtsi2sh).
  macro_rules! si2sh {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), r32(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), r64(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_a(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // MXCSR load/store (ldmxcsr/stmxcsr): `op m32`.
  macro_rules! sse_xcsr {
    ($method:ident) => {{
      let o0 = &operands[0];
      if let Some(m) = mem_d(o0) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o0).into())
    }};
  }

  // SSE insert (pinsrw/pinsrd/pinsrq): `op xmm, r32/r64|m16-64, imm8`.
  macro_rules! sse_pins {
    ($method:ident, $mem:expr, $reg:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), $reg(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(i)) = ($mem(o1), imm_u8(o2)) {
        if let Some(d) = rx(o0) {
          a.$method(d, m, i as i32)?;
          return Ok(());
        }
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // SSE extract (pextrw/pextrd/pextrq): `op r32/r64|m16-64, xmm, imm8`.
  macro_rules! sse_pext {
    ($method:ident, $mem:expr, $reg:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = ($reg(o0), rx(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(i)) = ($mem(o0), rx(o1), imm_u8(o2)) {
        a.$method(m, s, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // MMX 3-operand immediate (pshufw): `op mm, mm/m64, imm8`.
  macro_rules! mm_x2i {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rm(o0), rm(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rm(o0), mem_m(o1), imm_u8(o2)) {
        a.$method(d, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  // AVX 4-operand immediate, register dest (vpternlogd/vpternlogq): x/y/z.
  macro_rules! avx_3i {
    ($method:ident, $memx:expr, $memy:expr, $memz:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), $memx(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (ry(o0), ry(o1), ry(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (ry(o0), ry(o1), $memy(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rz(o0), rz(o1), rz(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rz(o0), rz(o1), $memz(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // crc32: `crc32 r32/r64, r8/r16/r32/r64|m8/m16/m32/m64`.
  macro_rules! crc32 {
    () => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r32(o0), r8(o1)) {
        a.crc32(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r8(o1)) {
        a.crc32(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r16(o1)) {
        a.crc32(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.crc32(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.crc32(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_b(o1)) {
        a.crc32(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_w(o1)) {
        a.crc32(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.crc32(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.crc32(d, m)?;
        return Ok(());
      }
      Err(format!("invalid crc32 operands: {}, {}", o0, o1).into())
    }};
  }

  // popcnt: `popcnt r16/r32/r64, r/m16/32/64`.
  macro_rules! popcnt {
    () => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.popcnt(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.popcnt(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.popcnt(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.popcnt(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.popcnt(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.popcnt(d, m)?;
        return Ok(());
      }
      Err(format!("invalid popcnt operands: {}, {}", o0, o1).into())
    }};
  }

  // fisttp: 1 memory operand; the size selects fisttpw/fisttpl/fisttpd.
  macro_rules! fisttp {
    () => {{
      let o = &operands[0];
      if let Some(m) = mem_w(o) {
        a.fisttp(m)?;
        return Ok(());
      }
      if let Some(m) = mem_d(o) {
        a.fisttp(m)?;
        return Ok(());
      }
      if let Some(m) = mem_q(o) {
        a.fisttp(m)?;
        return Ok(());
      }
      Err(format!("invalid fisttp operand: {}", o).into())
    }};
  }

  // vpmaskmovd/vpmaskmovq: `op xmm/ymm, xmm/ymm, m128/m256` (load) and
  // `op m128/m256, xmm/ymm, xmm/ymm` (store). No register-only forms.
  macro_rules! avx_maskmov {
    ($method:ident, $memx:expr, $memy:expr) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(mask), Some(m)) = (rx(o0), rx(o1), $memx(o2)) {
        a.$method(d, mask, m)?;
        return Ok(());
      }
      if let (Some(m), Some(mask), Some(s)) = ($memx(o0), rx(o1), rx(o2)) {
        a.$method(m, mask, s)?;
        return Ok(());
      }
      if let (Some(d), Some(mask), Some(m)) = (ry(o0), ry(o1), $memy(o2)) {
        a.$method(d, mask, m)?;
        return Ok(());
      }
      if let (Some(m), Some(mask), Some(s)) = ($memy(o0), ry(o1), ry(o2)) {
        a.$method(m, mask, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // AMX 2-operand load (tileloadd/tileloaddt1): `op tmm, mem`.
  macro_rules! tmm_2ld {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rt(o0), mem_a(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AMX 2-operand store (tilestored): `op mem, tmm`.
  macro_rules! tmm_2st {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(m), Some(s)) = (mem_a(o0), rt(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // AMX 3-operand (tdpbssd/tdpbsud/tdpbusd/tdpbuud/tdpbf16ps): tmm, tmm, tmm.
  macro_rules! tmm_3 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (rt(o0), rt(o1), rt(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // K-register 2-operand (knot*/ktest*/kortest*): `op k, k`.
  macro_rules! kreg2 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rk(o0), rk(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // K-register 3-operand (kand*/kor*/kxor*/kandn*/kadd*/kunpck*): `op k, k, k`.
  macro_rules! kreg3 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (rk(o0), rk(o1), rk(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // K-register shift (kshiftl*/kshiftr*): `op k, k, imm8`.
  macro_rules! kreg2i {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rk(o0), rk(o1), imm_u8(o2)) {
        a.$method(d, s, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // ---- Integer / system / x87 (non-SIMD) ----

  // cmpxchg/xadd: `op r/m, reg` (dest reg or mem, all sizes).
  macro_rules! lockable_2op {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r8(o0), r8(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), r64(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), r32(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_w(o0), r16(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_b(o0), r8(o1)) {
        a.$method(m, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // shld/shrd: `op r/m, reg, imm8` or `op r/m, reg, cl`.
  macro_rules! shld_shrd {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let is_cl = o2.trim().eq_ignore_ascii_case("cl");
      if let (Some(d), Some(s), Some(v)) = (r64(o0), r64(o1), imm_i32(o2)) {
        a.$method(d, s, v)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(v)) = (mem_q(o0), r64(o1), imm_i32(o2)) {
        a.$method(m, s, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(v)) = (r32(o0), r32(o1), imm_i32(o2)) {
        a.$method(d, s, v)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(v)) = (mem_d(o0), r32(o1), imm_i32(o2)) {
        a.$method(m, s, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(v)) = (r16(o0), r16(o1), imm_i32(o2)) {
        a.$method(d, s, v)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(v)) = (mem_w(o0), r16(o1), imm_i32(o2)) {
        a.$method(m, s, v)?;
        return Ok(());
      }
      if is_cl {
        if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
          a.$method(d, s, gpr8::cl)?;
          return Ok(());
        }
        if let (Some(m), Some(s)) = (mem_q(o0), r64(o1)) {
          a.$method(m, s, gpr8::cl)?;
          return Ok(());
        }
        if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
          a.$method(d, s, gpr8::cl)?;
          return Ok(());
        }
        if let (Some(m), Some(s)) = (mem_d(o0), r32(o1)) {
          a.$method(m, s, gpr8::cl)?;
          return Ok(());
        }
        if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
          a.$method(d, s, gpr8::cl)?;
          return Ok(());
        }
        if let (Some(m), Some(s)) = (mem_w(o0), r16(o1)) {
          a.$method(m, s, gpr8::cl)?;
          return Ok(());
        }
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  // movbe: `op reg, mem` and `op mem, reg` (16/32/64).
  macro_rules! movbe_rm {
    () => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.movbe(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.movbe(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.movbe(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), r64(o1)) {
        a.movbe(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), r32(o1)) {
        a.movbe(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_w(o0), r16(o1)) {
        a.movbe(m, s)?;
        return Ok(());
      }
      Err(format!("invalid movbe operands: {}, {}", o0, o1).into())
    }};
  }

  // lzcnt/tzcnt: `op r16/r32/r64, r/m16/32/64` (like popcnt).
  macro_rules! bitcnt {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // BMI1/TBM 2-operand bit ops (blsi/blsmsk/blsr/blcfill/…): `op reg, reg/mem` (32/64).
  macro_rules! bmi_2op {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // BMI2 3-operand (andn/bextr/bzhi/mulx/pdep/pext): `op reg, reg/mem, reg` (32/64).
  macro_rules! bmi_3op {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (r32(o0), r32(o1), r32(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (r64(o0), r64(o1), r64(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(s2)) = (r32(o0), mem_d(o1), r32(o2)) {
        a.$method(d, m, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(s2)) = (r64(o0), mem_q(o1), r64(o2)) {
        a.$method(d, m, s2)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  // BMI2 3-operand with r/m on the LAST operand (andn/mulx/pdep/pext):
  // `op reg, reg, reg/mem` (32/64).
  macro_rules! bmi_3op_r {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (r32(o0), r32(o1), r32(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (r64(o0), r64(o1), r64(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (r32(o0), r32(o1), mem_d(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (r64(o0), r64(o1), mem_q(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  // BMI2 shift-with-mask (sarx/shlx/shrx): `op reg, reg/mem, reg` (32/64).
  macro_rules! bmi_shx {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (r32(o0), r32(o1), r32(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (r64(o0), r64(o1), r64(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(s2)) = (r32(o0), mem_d(o1), r32(o2)) {
        a.$method(d, m, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(s2)) = (r64(o0), mem_q(o1), r64(o2)) {
        a.$method(d, m, s2)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  // BMI2 rorx: `op reg, reg/mem, imm8` (32/64).
  macro_rules! bmi_rorx {
    () => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (r32(o0), r32(o1), imm_u8(o2)) {
        a.rorx(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (r64(o0), r64(o1), imm_u8(o2)) {
        a.rorx(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (r32(o0), mem_d(o1), imm_u8(o2)) {
        a.rorx(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (r64(o0), mem_q(o1), imm_u8(o2)) {
        a.rorx(d, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid rorx operands: {}, {}, {}", o0, o1, o2).into())
    }};
  }

  // x87 no-operand instructions.
  macro_rules! x87_0 {
    ($method:ident) => {{
      a.$method()?;
      Ok(())
    }};
  }

  // x87 one st(i) operand (fld/fst/fstp/ffree).
  macro_rules! x87_r1 {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(s) = rst(o) {
        a.$method(s)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // x87 two st(i) operands (fadd_2/faddp/fcmov*/fucom*/fxch/…).
  macro_rules! x87_r2 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rst(o0), rst(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // x87 memory, real (fld/fst/fstp): dword/qword/tbyte ptr.
  macro_rules! x87_mem_fpt {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(m) = mem_fpt(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // x87 memory, real m32/m64 (fadd/fsub/fmul/fdiv/fcom/…).
  macro_rules! x87_mem_fp {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(m) = mem_fp(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // x87 memory, integer (fild/fistp): word/dword/qword ptr.
  macro_rules! x87_mem_int {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(m) = mem_int(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // x87 memory, short integer (fiadd/ficom/fist/…): word/dword ptr.
  macro_rules! x87_mem_int2 {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(m) = mem_int2(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // x87 memory, BCD (fbld/fbstp): tbyte ptr.
  macro_rules! x87_mem_bcd {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(m) = mem_tb(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // x87 control-word memory (fldcw/fstcw/fnstcw): word ptr.
  macro_rules! x87_mem_cw {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(m) = mem_w(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // x87 environment/state memory (fldenv/fnstenv/fnsave/frstor): any size.
  macro_rules! x87_mem_st {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(m) = mem_a(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // x87 binary with st(i) dst: fadd_2/fsub_2/fmul_2/fdiv_2/fsubr_2/fdivr_2.
  macro_rules! x87_r2b {
    ($method:ident, $method2:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rst(o0), rst(o1)) {
        a.$method2(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rst(o0), mem_fp(o1)) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // x87 compare/store with optional st(i) src: fcom/fcomp accept `[mem]` or `st(i), st(j)`.
  macro_rules! x87_com {
    ($method:ident, $method2:ident) => {{
      let o0 = &operands[0];
      if n == 1 {
        if let Some(m) = mem_fp(o0) {
          a.$method(m)?;
          return Ok(());
        }
      } else {
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (rst(o0), rst(o1)) {
          a.$method2(d, s)?;
          return Ok(());
        }
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // x87 one st(i) or real m32/m64/m80 operand (fld/fst/fstp).
  macro_rules! x87_st_or_mem {
    ($method:ident) => {{
      let o = &operands[0];
      if let Some(s) = rst(o) {
        a.$method(s)?;
        return Ok(());
      }
      if let Some(m) = mem_fpt(o) {
        a.$method(m)?;
        return Ok(());
      }
      Err(format!("invalid {} operand: {}", stringify!($method), o).into())
    }};
  }

  // x87 1- or 2-operand arithmetic (fadd/fsub/fsubr/fmul/fdiv/fdivr):
  // `op m32/m64`, `op st(i), st(j)` (method2), or `op st(i), m32/m64`.
  macro_rules! x87_arith {
    ($method:ident, $method2:ident) => {{
      if n == 1 {
        let o = &operands[0];
        if let Some(m) = mem_fp(o) {
          a.$method(m)?;
          return Ok(());
        }
        Err(format!("invalid {} operand: {}", stringify!($method), o).into())
      } else {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (rst(o0), rst(o1)) {
          a.$method2(d, s)?;
          return Ok(());
        }
        if let (Some(d), Some(m)) = (rst(o0), mem_fp(o1)) {
          a.$method(m)?;
          return Ok(());
        }
        Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
      }
    }};
  }

  // x87 status word to ax (fnstsw ax / fstsw ax): iced exposes only the
  // `fnstsw r16/mem` form, and `fstsw ax` assembles to the same encoding.
  macro_rules! x87_stsw_ax {
    () => {{
      a.fnstsw(gpr16::ax)?;
      Ok(())
    }};
  }

  // 3DNow!/MMX 2-op: `op mm, mm/mem`.
  macro_rules! mm_x2 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rm(o0), rm(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rm(o0), mem_m(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // XOP 2-op x/ymm: vfrczpd/vfrczps (mem_x/mem_y).
  macro_rules! xop_x2 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), mem_x(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
        a.$method(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), mem_y(o1)) {
        a.$method(d, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", stringify!($method), o0, o1).into())
    }};
  }

  // XOP 4-op: vpcmov/vpperm/vpmac* (`op xmm, xmm, xmm/mem, xmm`).
  macro_rules! xop_x4 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(s3)) = (rx(o0), rx(o1), rx(o2), rx(o3)) {
        a.$method(d, s1, s2, s3)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(s3)) = (rx(o0), rx(o1), mem_x(o2), rx(o3)) {
        a.$method(d, s1, m, s3)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(m)) = (rx(o0), rx(o1), rx(o2), mem_x(o3)) {
        a.$method(d, s1, s2, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}, {}", stringify!($method), o0, o1, o2, o3).into())
    }};
  }

  // XOP 4-op where only the 3rd operand may be r/m (vpmac*): `op reg, reg, reg/mem, reg`.
  macro_rules! xop_x4_2 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(s3)) = (rx(o0), rx(o1), rx(o2), rx(o3)) {
        a.$method(d, s1, s2, s3)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(s3)) = (rx(o0), rx(o1), mem_x(o2), rx(o3)) {
        a.$method(d, s1, m, s3)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}, {}", stringify!($method), o0, o1, o2, o3).into())
    }};
  }

  // XOP 4-op + imm8: vpcomb/vpcomd/vpcomq/vpcomw (+ unsigned).
  macro_rules! xop_x4i {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.$method(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), mem_x(o2), imm_u8(o3)) {
        a.$method(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}, {}", stringify!($method), o0, o1, o2, o3).into())
    }};
  }

  // XOP 3-op: vpshab/vpshad/vpshaq/vpshaw/vpshlb/vpshld/vpshlq/vpshlw.
  macro_rules! xop_x3 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_x(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(s2)) = (rx(o0), mem_x(o1), rx(o2)) {
        a.$method(d, m, s2)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  // XOP 3-op + imm8: vprotb/vprotd/vprotq/vprotw.
  macro_rules! xop_x3i {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.$method(d, s1, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rx(o0), mem_x(o1), imm_u8(o2)) {
        a.$method(d, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  // XOP gather (3-op, XMM forms only): vgatherdpd/vgatherqpd/vgatherdps/vgatherqps.
  macro_rules! xop_gather {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(m), Some(s)) = (rx(o0), mem_a(o1), rx(o2)) {
        a.$method(d, m, s)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  // XOP vpermil2pd/vpermil2ps: `op x/y, x/y, x/y/mem, x/y, imm8`.
  macro_rules! xop_vpermil2 {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      let o4 = &operands[4];
      if let (Some(d), Some(s1), Some(s2), Some(s3), Some(i)) = (rx(o0), rx(o1), rx(o2), rx(o3), imm_u8(o4)) {
        a.$method(d, s1, s2, s3, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(s3), Some(i)) = (rx(o0), rx(o1), mem_x(o2), rx(o3), imm_u8(o4)) {
        a.$method(d, s1, m, s3, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(m), Some(i)) = (rx(o0), rx(o1), rx(o2), mem_x(o3), imm_u8(o4)) {
        a.$method(d, s1, s2, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(s3), Some(i)) = (ry(o0), ry(o1), ry(o2), ry(o3), imm_u8(o4)) {
        a.$method(d, s1, s2, s3, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(s3), Some(i)) = (ry(o0), ry(o1), mem_y(o2), ry(o3), imm_u8(o4)) {
        a.$method(d, s1, m, s3, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2), Some(m), Some(i)) = (ry(o0), ry(o1), ry(o2), mem_y(o3), imm_u8(o4)) {
        a.$method(d, s1, s2, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", stringify!($method), operands.join(", ")).into())
    }};
  }

  // XOP vprotb/vprotd/vprotq/vprotw: `op xmm, xmm/m, xmm` (variable) or
  // `op xmm, xmm/m, imm8` (immediate).
  macro_rules! xop_vprot {
    ($method:ident) => {{
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.$method(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(s2)) = (rx(o0), mem_x(o1), rx(o2)) {
        a.$method(d, m, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_x(o2)) {
        a.$method(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.$method(d, s1, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rx(o0), mem_x(o1), imm_u8(o2)) {
        a.$method(d, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}, {}", stringify!($method), o0, o1, o2).into())
    }};
  }

  match (mnemonic.as_str(), n) {
    ("nop", 0) => {
      a.nop()?;
      Ok(())
    }
    // CE: `nop N` fills N bytes with 0x90.  iced_x86's CodeAssembler has no
    // multi-byte nop, so emit the bytes directly via `db`.
    ("nop", 1) => {
      let o = &operands[0];
      let count = parse_nop_count(o).ok_or("invalid nop count: CE `nop N` takes a hex value, e.g. `nop 8`")?;
      if count == 0 {
        return Err("nop count must be positive".into());
      }
      if count > 0x10000 {
        return Err(format!("nop count {} exceeds limit", count).into());
      }
      a.db(&vec![0x90u8; count as usize])?;
      Ok(())
    }
    ("int3", 0) => {
      a.int3()?;
      Ok(())
    }
    ("ret", 0) => {
      a.ret()?;
      Ok(())
    }
    ("ret", 1) => {
      let v = imm_u32(&operands[0]).ok_or("invalid ret immediate")?;
      a.ret_1(v)?;
      Ok(())
    }
    ("syscall", 0) => {
      a.syscall()?;
      Ok(())
    }
    ("cdqe", 0) => {
      a.cdqe()?;
      Ok(())
    }
    ("cqo", 0) => {
      a.cqo()?;
      Ok(())
    }
    ("cbw", 0) => {
      a.cbw()?;
      Ok(())
    }
    ("cwde", 0) => {
      a.cwde()?;
      Ok(())
    }
    ("cdq", 0) => {
      a.cdq()?;
      Ok(())
    }
    ("cwd", 0) => {
      a.cwd()?;
      Ok(())
    }
    ("clc", 0) => {
      a.clc()?;
      Ok(())
    }
    ("stc", 0) => {
      a.stc()?;
      Ok(())
    }
    ("cmc", 0) => {
      a.cmc()?;
      Ok(())
    }
    ("cld", 0) => {
      a.cld()?;
      Ok(())
    }
    ("std", 0) => {
      a.std()?;
      Ok(())
    }
    ("lahf", 0) => {
      a.lahf()?;
      Ok(())
    }
    ("sahf", 0) => {
      a.sahf()?;
      Ok(())
    }
    ("leave", 0) => {
      a.leave()?;
      Ok(())
    }
    ("xlat", 0) | ("xlatb", 0) => {
      a.xlatb()?;
      Ok(())
    }
    ("pushfq", 0) => {
      a.pushfq()?;
      Ok(())
    }
    ("popfq", 0) => {
      a.popfq()?;
      Ok(())
    }
    ("pushfd", 0) => {
      a.pushfd()?;
      Ok(())
    }
    ("popfd", 0) => {
      a.popfd()?;
      Ok(())
    }
    ("pushad", 0) => {
      a.pushad()?;
      Ok(())
    }
    ("popad", 0) => {
      a.popad()?;
      Ok(())
    }
    ("pusha", 0) => {
      a.pusha()?;
      Ok(())
    }
    ("popa", 0) => {
      a.popa()?;
      Ok(())
    }
    ("int", 1) => {
      let v = imm_u32(&operands[0]).ok_or("invalid int immediate")?;
      a.int(v)?;
      Ok(())
    }
    ("enter", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let (Some(a0), Some(a1)) = (imm_u32(o0), imm_u32(o1)) else {
        return Err(format!("invalid enter operands: {}, {}", o0, o1).into());
      };
      a.enter(a0, a1)?;
      Ok(())
    }

    ("push", 1) => {
      let o = &operands[0];
      if let Some(r) = r64(o) {
        a.push(r)?;
        Ok(())
      } else if let Some(r) = r32(o) {
        a.push(r)?;
        Ok(())
      } else if let Some(r) = r16(o) {
        a.push(r)?;
        Ok(())
      } else if let Some(v) = imm_i32(o) {
        a.push(v)?;
        Ok(())
      } else if let Some(m) = mem_q(o) {
        a.push(m)?;
        Ok(())
      } else {
        Err("invalid push operand".into())
      }
    }
    ("pop", 1) => {
      let o = &operands[0];
      if let Some(r) = r64(o) {
        a.pop(r)?;
        Ok(())
      } else if let Some(r) = r32(o) {
        a.pop(r)?;
        Ok(())
      } else if let Some(r) = r16(o) {
        a.pop(r)?;
        Ok(())
      } else if let Some(m) = mem_q(o) {
        // pop [mem] defaults to a qword pop in 64-bit (8F /0)
        a.pop(m)?;
        Ok(())
      } else if let Some(m) = mem_w(o) {
        // 16-bit pop (66 8F /0)
        a.pop(m)?;
        Ok(())
      } else {
        Err("invalid pop operand".into())
      }
    }

    ("jmp", 1) => {
      let o = &operands[0];
      if let Some(r) = r64(o) {
        a.jmp(r)?;
        Ok(())
      } else if let Some(m) = mem_q(o) {
        // In 64-bit an indirect jmp through memory is a qword load; the
        // unsized `mem_uq` default (dword) is rejected by iced in 64-bit mode.
        a.jmp(m)?;
        Ok(())
      } else if let Some(m) = mem_uq(o) {
        // 32-bit fallback: `jmp dword ptr [eax]` in 32-bit code.
        a.jmp(m)?;
        Ok(())
      } else if let Some(m) = mem_d(o) {
        a.jmp(m)?;
        Ok(())
      } else if let Some(v) = imm_u64(o) {
        a.jmp(v)?;
        Ok(())
      } else {
        Err("invalid operand for jmp".into())
      }
    }
    ("call", 1) => {
      let o = &operands[0];
      if let Some(r) = r64(o) {
        a.call(r)?;
        Ok(())
      } else if let Some(m) = mem_q(o) {
        a.call(m)?;
        Ok(())
      } else if let Some(m) = mem_uq(o) {
        // 32-bit fallback: `call dword ptr [eax]` in 32-bit code.
        a.call(m)?;
        Ok(())
      } else if let Some(m) = mem_d(o) {
        a.call(m)?;
        Ok(())
      } else if let Some(v) = imm_u64(o) {
        a.call(v)?;
        Ok(())
      } else {
        Err("invalid operand for call".into())
      }
    }

    ("inc", 1) => unary_rm!(inc),
    ("dec", 1) => unary_rm!(dec),
    ("not", 1) => unary_rm!(not),
    ("neg", 1) => unary_rm!(neg),

    ("mul", 1) => muldiv_1op!(mul),
    ("div", 1) => muldiv_1op!(div),
    ("idiv", 1) => muldiv_1op!(idiv),
    ("imul", 1) => muldiv_1op!(imul),
    ("imul", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.imul_2(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.imul_2(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.imul_2(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.imul_2(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.imul_2(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.imul_2(d, m)?;
        return Ok(());
      }
      Err(format!("invalid imul operands: {}, {}", o0, o1).into())
    }
    ("imul", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(v)) = (r64(o0), r64(o1), imm_i32(o2)) {
        a.imul_3(d, s, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(v)) = (r32(o0), r32(o1), imm_i32(o2)) {
        a.imul_3(d, s, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(v)) = (r16(o0), r16(o1), imm_i32(o2)) {
        a.imul_3(d, s, v)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(v)) = (r64(o0), mem_q(o1), imm_i32(o2)) {
        a.imul_3(d, m, v)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(v)) = (r32(o0), mem_d(o1), imm_i32(o2)) {
        a.imul_3(d, m, v)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(v)) = (r16(o0), mem_w(o1), imm_i32(o2)) {
        a.imul_3(d, m, v)?;
        return Ok(());
      }
      Err(format!("invalid imul operands: {}, {}, {}", o0, o1, o2).into())
    }

    ("movzx", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r8(o1)) {
        a.movzx(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r16(o1)) {
        a.movzx(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r8(o1)) {
        a.movzx(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r16(o1)) {
        a.movzx(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_b(o1)) {
        a.movzx(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_w(o1)) {
        a.movzx(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_b(o1)) {
        a.movzx(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_w(o1)) {
        a.movzx(d, m)?;
        return Ok(());
      }
      Err(format!("invalid movzx operands: {}, {}", o0, o1).into())
    }
    ("movsx", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r8(o1)) {
        a.movsx(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r16(o1)) {
        a.movsx(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r8(o1)) {
        a.movsx(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r16(o1)) {
        a.movsx(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_b(o1)) {
        a.movsx(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_w(o1)) {
        a.movsx(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_b(o1)) {
        a.movsx(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_w(o1)) {
        a.movsx(d, m)?;
        return Ok(());
      }
      Err(format!("invalid movsx operands: {}, {}", o0, o1).into())
    }
    ("movsxd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r32(o1)) {
        a.movsxd(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_d(o1)) {
        a.movsxd(d, m)?;
        return Ok(());
      }
      Err(format!("invalid movsxd operands: {}, {}", o0, o1).into())
    }

    ("xchg", 2) => xchg_rm!(),
    ("bsf", 2) => bsf_bsr!(bsf),
    ("bsr", 2) => bsf_bsr!(bsr),
    ("bswap", 1) => {
      let o = &operands[0];
      if let Some(r) = r64(o) {
        a.bswap(r)?;
        return Ok(());
      }
      if let Some(r) = r32(o) {
        a.bswap(r)?;
        return Ok(());
      }
      Err(format!("invalid bswap operand: {}", o).into())
    }

    ("shl", 2) => shift_rm!(shl),
    ("sal", 2) => shift_rm!(shl),
    ("shr", 2) => shift_rm!(shr),
    ("sar", 2) => shift_rm!(sar),
    ("rol", 2) => shift_rm!(rol),
    ("ror", 2) => shift_rm!(ror),

    ("sete", 1) | ("setz", 1) => setcc!(sete),
    ("setne", 1) | ("setnz", 1) => setcc!(setne),
    ("setl", 1) | ("setnge", 1) => setcc!(setl),
    ("setg", 1) | ("setnle", 1) => setcc!(setg),
    ("setle", 1) | ("setng", 1) => setcc!(setle),
    ("setge", 1) | ("setnl", 1) => setcc!(setge),
    ("setb", 1) | ("setc", 1) | ("setnae", 1) => setcc!(setb),
    ("setae", 1) | ("setnc", 1) | ("setnb", 1) => setcc!(setae),
    ("setbe", 1) | ("setna", 1) => setcc!(setbe),
    ("seta", 1) | ("setnbe", 1) => setcc!(seta),
    ("sets", 1) => setcc!(sets),
    ("setns", 1) => setcc!(setns),
    ("seto", 1) => setcc!(seto),
    ("setno", 1) => setcc!(setno),
    ("setp", 1) | ("setpe", 1) => setcc!(setp),
    ("setnp", 1) | ("setpo", 1) => setcc!(setnp),

    ("cmove", 2) | ("cmovz", 2) => cmovcc!(cmove),
    ("cmovne", 2) | ("cmovnz", 2) => cmovcc!(cmovne),
    ("cmovl", 2) | ("cmovnge", 2) => cmovcc!(cmovl),
    ("cmovg", 2) | ("cmovnle", 2) => cmovcc!(cmovg),
    ("cmovle", 2) | ("cmovng", 2) => cmovcc!(cmovle),
    ("cmovge", 2) | ("cmovnl", 2) => cmovcc!(cmovge),
    ("cmovb", 2) | ("cmovc", 2) | ("cmovnae", 2) => cmovcc!(cmovb),
    ("cmovae", 2) | ("cmovnc", 2) | ("cmovnb", 2) => cmovcc!(cmovae),
    ("cmovbe", 2) | ("cmovna", 2) => cmovcc!(cmovbe),
    ("cmova", 2) | ("cmovnbe", 2) => cmovcc!(cmova),
    ("cmovs", 2) => cmovcc!(cmovs),
    ("cmovns", 2) => cmovcc!(cmovns),
    ("cmovo", 2) => cmovcc!(cmovo),
    ("cmovno", 2) => cmovcc!(cmovno),
    ("cmovp", 2) | ("cmovpe", 2) => cmovcc!(cmovp),
    ("cmovnp", 2) | ("cmovpo", 2) => cmovcc!(cmovnp),

    ("mov", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o0_lower = o0.to_lowercase();
      let is_word_ptr = o0_lower.trim_start().starts_with("word ptr ");
      let is_byte_ptr = o0_lower.trim_start().starts_with("byte ptr ");
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.mov(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r64(o0), imm_u64(o1)) {
        a.mov(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.mov(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.mov(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r32(o0), imm_u32(o1)) {
        a.mov(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.mov(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.mov(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.mov(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r16(o0), imm_u32(o1)) {
        a.mov(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r8(o0), r8(o1)) {
        a.mov(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r8(o0), mem_b(o1)) {
        a.mov(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r8(o0), imm_u32(o1)) {
        a.mov(d, v)?;
        return Ok(());
      }
      // Explicitly-sized memory stores (only match when prefix present)
      if is_word_ptr {
        if let (Some(m), Some(s)) = (mem_w(o0), r16(o1)) {
          a.mov(m, s)?;
          return Ok(());
        }
        if let (Some(m), Some(v)) = (mem_w(o0), imm_i32(o1)) {
          a.mov(m, v)?;
          return Ok(());
        }
      }
      if is_byte_ptr {
        if let (Some(m), Some(s)) = (mem_b(o0), r8(o1)) {
          a.mov(m, s)?;
          return Ok(());
        }
        if let (Some(m), Some(v)) = (mem_b(o0), imm_i32(o1)) {
          a.mov(m, v)?;
          return Ok(());
        }
      }
      // Register-to-memory without a size prefix: the register width decides
      // (CE convention), so `mov [rax],ax` is a word store and `mov [rax],al`
      // is a byte store.
      if let (Some(m), Some(s)) = (mem_w(o0), r16(o1)) {
        a.mov(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_b(o0), r8(o1)) {
        a.mov(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), r32(o1)) {
        a.mov(m, s)?;
        return Ok(());
      }
      // Default — dword for immediate-to-memory (CE convention),
      // qword for register-to-memory (catch-all).
      if let (Some(m), Some(v)) = (mem_d(o0), imm_i32(o1)) {
        a.mov(m, v)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), r64(o1)) {
        a.mov(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(v)) = (mem_q(o0), imm_i32(o1)) {
        a.mov(m, v)?;
        return Ok(());
      }
      Err("invalid mov operands".into())
    }
    ("lea", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.lea(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.lea(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.lea(d, m)?;
        return Ok(());
      }
      Err("invalid lea operands".into())
    }

    ("add", 2) => alu_2op!(a.add),
    ("sub", 2) => alu_2op!(a.sub),
    ("xor", 2) => alu_2op!(a.xor),
    ("and", 2) => alu_2op!(a.and),
    ("or", 2) => alu_2op!(a.or),
    ("cmp", 2) => alu_2op!(a.cmp),
    ("test", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.test(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r64(o0), imm_i32(o1)) {
        a.test(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.test(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (r32(o0), imm_i32(o1)) {
        a.test(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (mem_q(o0), r64(o1)) {
        a.test(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (mem_d(o0), r32(o1)) {
        a.test(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (mem_w(o0), r16(o1)) {
        a.test(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (mem_b(o0), r8(o1)) {
        a.test(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_q(o0), imm_i32(o1)) {
        a.test(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_d(o0), imm_i32(o1)) {
        a.test(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_w(o0), imm_i32(o1)) {
        a.test(d, v)?;
        return Ok(());
      }
      if let (Some(d), Some(v)) = (mem_b(o0), imm_i32(o1)) {
        a.test(d, v)?;
        return Ok(());
      }
      Err(format!("invalid test operands: {}, {}", o0, o1).into())
    }

    ("bts", 2) => bit_rm_imm!(bts),
    ("btr", 2) => bit_rm_imm!(btr),
    ("btc", 2) => bit_rm_imm!(btc),
    ("bt", 2) => bit_rm_imm!(bt),

    // ADC/SBB have an extra operand shape over the plain ALU ops: the
    // register forms allow r/m8 (not just r8) in the dest slot, which the
    // alu_2op macro doesn't cover.
    ("adc", 2) => alu_2op!(a.adc),
    ("sbb", 2) => alu_2op!(a.sbb),

    ("cmpxchg", 2) => lockable_2op!(cmpxchg),
    ("xadd", 2) => lockable_2op!(xadd),
    ("cmpxchg8b", 1) => {
      let o = &operands[0];
      if let Some(m) = mem_q(o) {
        a.cmpxchg8b(m)?;
        return Ok(());
      }
      Err(format!("invalid cmpxchg8b operand: {}", o).into())
    }
    ("cmpxchg16b", 1) => {
      let o = &operands[0];
      if let Some(m) = mem_a(o) {
        a.cmpxchg16b(m)?;
        return Ok(());
      }
      Err(format!("invalid cmpxchg16b operand: {}", o).into())
    }

    ("rcl", 2) => shift_rm!(rcl),
    ("rcr", 2) => shift_rm!(rcr),
    ("shld", 3) => shld_shrd!(shld),
    ("shrd", 3) => shld_shrd!(shrd),

    ("movbe", 2) => movbe_rm!(),
    ("lzcnt", 2) => bitcnt!(lzcnt),
    ("tzcnt", 2) => bitcnt!(tzcnt),

    ("adcx", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.adcx(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.adcx(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.adcx(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.adcx(d, m)?;
        return Ok(());
      }
      Err(format!("invalid adcx operands: {}, {}", o0, o1).into())
    }
    ("adox", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.adox(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.adox(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.adox(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.adox(d, m)?;
        return Ok(());
      }
      Err(format!("invalid adox operands: {}, {}", o0, o1).into())
    }

    // BMI1: andn/bextr/bzhi/mulx/pdep/pext (3-op), blsi/blsmsk/blsr (2-op),
    // rorx (imm), sarx/shlx/shrx (shift-with-mask).
    ("andn", 3) => bmi_3op_r!(andn),
    ("bextr", 3) => bmi_3op!(bextr),
    ("bzhi", 3) => bmi_3op!(bzhi),
    ("mulx", 3) => bmi_3op_r!(mulx),
    ("pdep", 3) => bmi_3op_r!(pdep),
    ("pext", 3) => bmi_3op_r!(pext),
    ("blsi", 2) => bmi_2op!(blsi),
    ("blsmsk", 2) => bmi_2op!(blsmsk),
    ("blsr", 2) => bmi_2op!(blsr),
    ("rorx", 3) => bmi_rorx!(),
    ("sarx", 3) => bmi_shx!(sarx),
    ("shlx", 3) => bmi_shx!(shlx),
    ("shrx", 3) => bmi_shx!(shrx),

    // TBM (AMD): 2-op bit ops.
    ("blcfill", 2) => bmi_2op!(blcfill),
    ("blci", 2) => bmi_2op!(blci),
    ("blcic", 2) => bmi_2op!(blcic),
    ("blcmsk", 2) => bmi_2op!(blcmsk),
    ("blcs", 2) => bmi_2op!(blcs),
    ("blsfill", 2) => bmi_2op!(blsfill),
    ("t1mskc", 2) => bmi_2op!(t1mskc),
    ("tzmsk", 2) => bmi_2op!(tzmsk),

    ("pushf", 0) => {
      a.pushf()?;
      Ok(())
    }
    ("popf", 0) => {
      a.popf()?;
      Ok(())
    }

    ("je", 1) | ("jz", 1) => {
      a.je(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jne", 1) | ("jnz", 1) => {
      a.jne(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jg", 1) | ("jnle", 1) => {
      a.jg(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jl", 1) | ("jnge", 1) => {
      a.jl(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jge", 1) | ("jnl", 1) => {
      a.jge(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jle", 1) | ("jng", 1) => {
      a.jle(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("ja", 1) | ("jnbe", 1) => {
      a.ja(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jb", 1) | ("jc", 1) | ("jnae", 1) => {
      a.jb(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jae", 1) | ("jnc", 1) | ("jnb", 1) => {
      a.jae(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jbe", 1) | ("jna", 1) => {
      a.jbe(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jo", 1) => {
      a.jo(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jno", 1) => {
      a.jno(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("js", 1) => {
      a.js(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jns", 1) => {
      a.jns(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jp", 1) | ("jpe", 1) => {
      a.jp(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jnp", 1) | ("jpo", 1) => {
      a.jnp(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jcxz", 1) => {
      a.jcxz(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jecxz", 1) => {
      a.jecxz(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("jrcxz", 1) => {
      a.jrcxz(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }

    ("loop", 1) | ("loop_", 1) => {
      a.loop_(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("loope", 1) | ("loopz", 1) => {
      a.loope(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("loopne", 1) | ("loopnz", 1) => {
      a.loopne(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }

    ("int1", 0) => {
      a.int1()?;
      Ok(())
    }
    ("into", 0) => {
      a.into()?;
      Ok(())
    }

    ("iret", 0) => {
      a.iret()?;
      Ok(())
    }
    ("iretd", 0) => {
      a.iretd()?;
      Ok(())
    }
    ("iretq", 0) => {
      a.iretq()?;
      Ok(())
    }

    ("sysenter", 0) => {
      a.sysenter()?;
      Ok(())
    }
    ("sysexit", 0) => {
      a.sysexit()?;
      Ok(())
    }
    ("sysexitq", 0) => {
      a.sysexitq()?;
      Ok(())
    }
    ("sysret", 0) => {
      a.sysret()?;
      Ok(())
    }
    ("sysretq", 0) => {
      a.sysretq()?;
      Ok(())
    }
    ("swapgs", 0) => {
      a.swapgs()?;
      Ok(())
    }
    ("wait", 0) => {
      a.wait()?;
      Ok(())
    }

    ("xbegin", 1) => {
      a.xbegin(imm_u64(&operands[0]).ok_or("invalid immediate")?)?;
      Ok(())
    }
    ("xend", 0) => {
      a.xend()?;
      Ok(())
    }
    ("xabort", 1) => {
      a.xabort(imm_u8(&operands[0]).ok_or("invalid immediate")? as i32)?;
      Ok(())
    }
    ("xtest", 0) => {
      a.xtest()?;
      Ok(())
    }

    ("ud0", 0) => {
      a.ud0()?;
      Ok(())
    }
    ("ud1", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.ud1(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.ud1(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.ud1(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_q(o1)) {
        a.ud1(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.ud1(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.ud1(d, m)?;
        return Ok(());
      }
      Err(format!("invalid ud1 operands: {}, {}", o0, o1).into())
    }

    // String instructions (no operands in the legacy forms CE uses).
    ("movsb", 0) => {
      a.movsb()?;
      Ok(())
    }
    ("movsw", 0) => {
      a.movsw()?;
      Ok(())
    }
    ("movsd", 0) => {
      a.movsd()?;
      Ok(())
    }
    ("movsq", 0) => {
      a.movsq()?;
      Ok(())
    }
    ("stosb", 0) => {
      a.stosb()?;
      Ok(())
    }
    ("stosw", 0) => {
      a.stosw()?;
      Ok(())
    }
    ("stosd", 0) => {
      a.stosd()?;
      Ok(())
    }
    ("stosq", 0) => {
      a.stosq()?;
      Ok(())
    }
    ("lodsb", 0) => {
      a.lodsb()?;
      Ok(())
    }
    ("lodsw", 0) => {
      a.lodsw()?;
      Ok(())
    }
    ("lodsd", 0) => {
      a.lodsd()?;
      Ok(())
    }
    ("lodsq", 0) => {
      a.lodsq()?;
      Ok(())
    }
    ("scasb", 0) => {
      a.scasb()?;
      Ok(())
    }
    ("scasw", 0) => {
      a.scasw()?;
      Ok(())
    }
    ("scasd", 0) => {
      a.scasd()?;
      Ok(())
    }
    ("scasq", 0) => {
      a.scasq()?;
      Ok(())
    }
    ("cmpsb", 0) => {
      a.cmpsb()?;
      Ok(())
    }
    ("cmpsw", 0) => {
      a.cmpsw()?;
      Ok(())
    }
    ("cmpsd", 0) => {
      a.cmpsd()?;
      Ok(())
    }
    ("cmpsq", 0) => {
      a.cmpsq()?;
      Ok(())
    }

    ("clts", 0) => {
      a.clts()?;
      Ok(())
    }
    ("invd", 0) => {
      a.invd()?;
      Ok(())
    }
    ("wbinvd", 0) => {
      a.wbinvd()?;
      Ok(())
    }
    ("hlt", 0) => {
      a.hlt()?;
      Ok(())
    }
    ("monitor", 0) => {
      a.monitor()?;
      Ok(())
    }
    ("mwait", 0) => {
      a.mwait()?;
      Ok(())
    }
    ("syscall", 0) => {
      a.syscall()?;
      Ok(())
    }
    ("rdmsr", 0) => {
      a.rdmsr()?;
      Ok(())
    }
    ("wrmsr", 0) => {
      a.wrmsr()?;
      Ok(())
    }
    ("rdtsc", 0) => {
      a.rdtsc()?;
      Ok(())
    }
    ("rdtscp", 0) => {
      a.rdtscp()?;
      Ok(())
    }
    ("rdpmc", 0) => {
      a.rdpmc()?;
      Ok(())
    }
    ("rsm", 0) => {
      a.rsm()?;
      Ok(())
    }
    ("smsw", 1) => {
      let o = &operands[0];
      if let Some(r) = r32(o) {
        a.smsw(r)?;
        return Ok(());
      }
      if let Some(m) = mem_w(o) {
        a.smsw(m)?;
        return Ok(());
      }
      Err(format!("invalid smsw operand: {}", o).into())
    }
    ("lmsw", 1) => {
      let o = &operands[0];
      if let Some(r) = r32(o) {
        a.lmsw(r)?;
        return Ok(());
      }
      if let Some(m) = mem_w(o) {
        a.lmsw(m)?;
        return Ok(());
      }
      Err(format!("invalid lmsw operand: {}", o).into())
    }
    ("sgdt", 1) => {
      let m = mem_w(&operands[0]).ok_or("invalid sgdt operand")?;
      a.sgdt(m)?;
      Ok(())
    }
    ("sidt", 1) => {
      let m = mem_w(&operands[0]).ok_or("invalid sidt operand")?;
      a.sidt(m)?;
      Ok(())
    }
    ("sldt", 1) => {
      let o = &operands[0];
      if let Some(r) = r16(o) {
        a.sldt(r)?;
        return Ok(());
      }
      if let Some(m) = mem_w(o) {
        a.sldt(m)?;
        return Ok(());
      }
      Err(format!("invalid sldt operand: {}", o).into())
    }
    ("lldt", 1) => {
      let o = &operands[0];
      if let Some(r) = r16(o) {
        a.lldt(r)?;
        return Ok(());
      }
      if let Some(m) = mem_w(o) {
        a.lldt(m)?;
        return Ok(());
      }
      Err(format!("invalid lldt operand: {}", o).into())
    }
    ("str", 1) => {
      let o = &operands[0];
      if let Some(r) = r16(o) {
        a.str(r)?;
        return Ok(());
      }
      if let Some(m) = mem_w(o) {
        a.str(m)?;
        return Ok(());
      }
      Err(format!("invalid str operand: {}", o).into())
    }
    ("ltr", 1) => {
      let o = &operands[0];
      if let Some(r) = r16(o) {
        a.ltr(r)?;
        return Ok(());
      }
      if let Some(m) = mem_w(o) {
        a.ltr(m)?;
        return Ok(());
      }
      Err(format!("invalid ltr operand: {}", o).into())
    }
    ("sgdt_d", 1) => {
      let m = mem_d(&operands[0]).ok_or("invalid sgdt operand")?;
      a.sgdt(m)?;
      Ok(())
    }
    ("sidt_d", 1) => {
      let m = mem_d(&operands[0]).ok_or("invalid sidt operand")?;
      a.sidt(m)?;
      Ok(())
    }
    ("lgdt_d", 1) => {
      let m = mem_d(&operands[0]).ok_or("invalid lgdt operand")?;
      a.lgdt(m)?;
      Ok(())
    }
    ("lidt_d", 1) => {
      let m = mem_d(&operands[0]).ok_or("invalid lidt operand")?;
      a.lidt(m)?;
      Ok(())
    }
    ("sgdt_q", 1) => {
      let m = mem_q(&operands[0]).ok_or("invalid sgdt operand")?;
      a.sgdt(m)?;
      Ok(())
    }
    ("sidt_q", 1) => {
      let m = mem_q(&operands[0]).ok_or("invalid sidt operand")?;
      a.sidt(m)?;
      Ok(())
    }
    ("lgdt_q", 1) => {
      let m = mem_q(&operands[0]).ok_or("invalid lgdt operand")?;
      a.lgdt(m)?;
      Ok(())
    }
    ("lidt_q", 1) => {
      let m = mem_q(&operands[0]).ok_or("invalid lidt operand")?;
      a.lidt(m)?;
      Ok(())
    }

    // CET (shadow stack).
    ("rdsspq", 1) => {
      let r = r64(&operands[0]).ok_or("invalid rdsspq operand")?;
      a.rdsspq(r)?;
      Ok(())
    }
    ("rdsspd", 1) => {
      let r = r32(&operands[0]).ok_or("invalid rdsspd operand")?;
      a.rdsspd(r)?;
      Ok(())
    }
    ("rdssp", 1) => {
      let o = &operands[0];
      if let Some(r) = r64(o) {
        a.rdsspq(r)?;
        return Ok(());
      }
      if let Some(r) = r32(o) {
        a.rdsspd(r)?;
        return Ok(());
      }
      Err(format!("invalid rdssp operand: {}", o).into())
    }
    ("incsspq", 1) => {
      let r = r64(&operands[0]).ok_or("invalid incsspq operand")?;
      a.incsspq(r)?;
      return Ok(());
    }
    ("incsspd", 1) => {
      let r = r32(&operands[0]).ok_or("invalid incsspd operand")?;
      a.incsspd(r)?;
      return Ok(());
    }
    ("incssp", 1) => {
      let o = &operands[0];
      if let Some(r) = r64(o) {
        a.incsspq(r)?;
        return Ok(());
      }
      if let Some(r) = r32(o) {
        a.incsspd(r)?;
        return Ok(());
      }
      Err(format!("invalid incssp operand: {}", o).into())
    }
    ("saveprevssp", 0) => {
      a.saveprevssp()?;
      Ok(())
    }
    ("rstorssp", 1) => {
      let m = mem_q(&operands[0]).ok_or("invalid rstorssp operand")?;
      a.rstorssp(m)?;
      Ok(())
    }
    // iced's CodeAssembler takes WRSS/WRUSS operands in (mem, reg) order, so
    // the `wrssq r64, m64` CE syntax maps to a.wrssq(m, r).
    ("wrssq", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(r), Some(m)) = (r64(o0), mem_q(o1)) {
        a.wrssq(m, r)?;
        return Ok(());
      }
      Err(format!("invalid wrssq operands: {}, {}", o0, o1).into())
    }
    ("wrssd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(r), Some(m)) = (r32(o0), mem_d(o1)) {
        a.wrssd(m, r)?;
        return Ok(());
      }
      Err(format!("invalid wrssd operands: {}, {}", o0, o1).into())
    }
    ("wrss", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(r), Some(m)) = (r64(o0), mem_q(o1)) {
        a.wrssq(m, r)?;
        return Ok(());
      }
      if let (Some(r), Some(m)) = (r32(o0), mem_d(o1)) {
        a.wrssd(m, r)?;
        return Ok(());
      }
      Err(format!("invalid wrss operands: {}, {}", o0, o1).into())
    }
    ("wrussq", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(r), Some(m)) = (r64(o0), mem_q(o1)) {
        a.wrussq(m, r)?;
        return Ok(());
      }
      Err(format!("invalid wrussq operands: {}, {}", o0, o1).into())
    }
    ("wrussd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(r), Some(m)) = (r32(o0), mem_d(o1)) {
        a.wrussd(m, r)?;
        return Ok(());
      }
      Err(format!("invalid wrussd operands: {}, {}", o0, o1).into())
    }
    ("wruss", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(r), Some(m)) = (r64(o0), mem_q(o1)) {
        a.wrussq(m, r)?;
        return Ok(());
      }
      if let (Some(r), Some(m)) = (r32(o0), mem_d(o1)) {
        a.wrussd(m, r)?;
        return Ok(());
      }
      Err(format!("invalid wruss operands: {}, {}", o0, o1).into())
    }
    ("setssbsy", 0) => {
      a.setssbsy()?;
      Ok(())
    }
    ("clrssbsy", 1) => {
      let m = mem_q(&operands[0]).ok_or("invalid clrssbsy operand")?;
      a.clrssbsy(m)?;
      Ok(())
    }

    // `lock` is a real x86 instruction prefix: assemble the instruction it
    // prefixes into a scratch assembler, set the lock prefix on it, and add it
    // to the stream. iced emits the F0 prefix; the CPU enforces where lock is
    // actually legal, exactly like a real assembler would.
    ("lock", _) => {
      if n == 0 {
        return Err("lock requires an instruction".into());
      }
      let sub = operands.join(", ");
      let mut tmp = CodeAssembler::new(a.bitness())?;
      assemble_line(&mut tmp, &sub)?;
      let mut insns = tmp.instructions().to_vec();
      if insns.len() != 1 {
        return Err("lock prefix must precede exactly one instruction".into());
      }
      let mut insn = insns.pop().unwrap();
      insn.set_has_lock_prefix(true);
      a.add_instruction(insn)?;
      Ok(())
    }

    // rep/repe/repz (F3) and repne/repnz (F2) string prefixes, handled the
    // same way as `lock`. The F3 byte is only valid in front of string
    // instructions; iced enforces that at encode time.
    ("rep", _) | ("repe", _) | ("repz", _) | ("repne", _) | ("repnz", _) => {
      if n == 0 {
        return Err(format!("{} requires an instruction", mnemonic).into());
      }
      let sub = operands.join(", ");
      let mut tmp = CodeAssembler::new(a.bitness())?;
      assemble_line(&mut tmp, &sub)?;
      let mut insns = tmp.instructions().to_vec();
      if insns.len() != 1 {
        return Err(format!("{} prefix must precede exactly one instruction", mnemonic).into());
      }
      let mut insn = insns.pop().unwrap();
      match mnemonic.as_str() {
        "repne" | "repnz" => insn.set_has_repne_prefix(true),
        _ => insn.set_has_repe_prefix(true),
      }
      a.add_instruction(insn)?;
      Ok(())
    }

    // ======================= x87 =======================
    // Load/store of a real: st(i) or m32/m64/m80.
    ("fld", 1) | ("fld32", 1) | ("fld64", 1) | ("fld80", 1) => x87_st_or_mem!(fld),
    ("fst", 1) | ("fst32", 1) | ("fst64", 1) => x87_st_or_mem!(fst),
    ("fstp", 1) | ("fstp32", 1) | ("fstp64", 1) | ("fstp80", 1) => x87_st_or_mem!(fstp),
    ("fld1", 0) => x87_0!(fld1),
    ("fldz", 0) => x87_0!(fldz),
    ("fldpi", 0) => x87_0!(fldpi),
    ("fldl2e", 0) => x87_0!(fldl2e),
    ("fldl2t", 0) => x87_0!(fldl2t),
    ("fldlg2", 0) => x87_0!(fldlg2),
    ("fldln2", 0) => x87_0!(fldln2),
    ("fldcw", 1) => x87_mem_cw!(fldcw),
    ("fnstcw", 1) => x87_mem_cw!(fnstcw),
    ("fstcw", 1) => x87_mem_cw!(fnstcw),
    ("fnstsw", 1) | ("fstsw", 1) => x87_stsw_ax!(),
    ("fldenv", 1) => x87_mem_st!(fldenv),
    ("fnstenv", 1) => x87_mem_st!(fnstenv),
    ("fstenv", 1) => x87_mem_st!(fnstenv),
    ("fnsave", 1) => x87_mem_st!(fnsave),
    ("fsave", 1) => x87_mem_st!(fnsave),
    ("frstor", 1) => x87_mem_st!(frstor),
    ("fxsave", 1) => x87_mem_st!(fxsave),
    ("fxrstor", 1) => x87_mem_st!(fxrstor),
    ("fxsave64", 1) => x87_mem_st!(fxsave64),
    ("fxrstor64", 1) => x87_mem_st!(fxrstor64),
    ("fbld", 1) => x87_mem_bcd!(fbld),
    ("fbstp", 1) => x87_mem_bcd!(fbstp),
    ("fild", 1) => x87_mem_int!(fild),
    ("fist", 1) => x87_mem_int2!(fist),
    ("fistp", 1) => x87_mem_int!(fistp),
    ("fisttp", 1) => x87_mem_int!(fisttp),
    ("fistp16", 1) => {
      let m = mem_w(&operands[0]).ok_or("invalid fistp16 operand")?;
      a.fistp(m)?;
      Ok(())
    }
    ("fistp32", 1) => {
      let m = mem_d(&operands[0]).ok_or("invalid fistp32 operand")?;
      a.fistp(m)?;
      Ok(())
    }
    ("fistp64", 1) => {
      let m = mem_q(&operands[0]).ok_or("invalid fistp64 operand")?;
      a.fistp(m)?;
      Ok(())
    }
    ("fisttp16", 1) => {
      let m = mem_w(&operands[0]).ok_or("invalid fisttp16 operand")?;
      a.fisttp(m)?;
      Ok(())
    }
    ("fisttp32", 1) => {
      let m = mem_d(&operands[0]).ok_or("invalid fisttp32 operand")?;
      a.fisttp(m)?;
      Ok(())
    }
    ("fisttp64", 1) => {
      let m = mem_q(&operands[0]).ok_or("invalid fisttp64 operand")?;
      a.fisttp(m)?;
      Ok(())
    }
    ("fcom", 1) | ("fcomp", 1) => x87_com!(fcom, fcom_2),
    ("fcomi", 2) => x87_r2!(fcomi),
    ("fcomip", 2) => x87_r2!(fcomip),
    ("fucom", 2) => x87_r2!(fucom),
    ("fucomp", 2) => x87_r2!(fucomp),
    ("fucomi", 2) => x87_r2!(fucomi),
    ("fucomip", 2) => x87_r2!(fucomip),
    ("fcompp", 0) => x87_0!(fcompp),
    ("fucompp", 0) => x87_0!(fucompp),
    ("fcmovb", 2) => x87_r2!(fcmovb),
    ("fcmove", 2) => x87_r2!(fcmove),
    ("fcmovbe", 2) => x87_r2!(fcmovbe),
    ("fcmovu", 2) => x87_r2!(fcmovu),
    ("fcmovnb", 2) => x87_r2!(fcmovnb),
    ("fcmovne", 2) => x87_r2!(fcmovne),
    ("fcmovnbe", 2) => x87_r2!(fcmovnbe),
    ("fcmovnu", 2) => x87_r2!(fcmovnu),
    ("fadd", 1) | ("fadd", 2) | ("fadd32", 1) | ("fadd64", 1) => x87_arith!(fadd, fadd_2),
    ("faddp", 2) => x87_r2!(faddp),
    ("fsub", 1) | ("fsub", 2) | ("fsub32", 1) | ("fsub64", 1) => x87_arith!(fsub, fsub_2),
    ("fsubp", 2) => x87_r2!(fsubp),
    ("fsubr", 1) | ("fsubr", 2) | ("fsubr32", 1) | ("fsubr64", 1) => x87_arith!(fsubr, fsubr_2),
    ("fsubrp", 2) => x87_r2!(fsubrp),
    ("fmul", 1) | ("fmul", 2) | ("fmul32", 1) | ("fmul64", 1) => x87_arith!(fmul, fmul_2),
    ("fmulp", 2) => x87_r2!(fmulp),
    ("fdiv", 1) | ("fdiv", 2) | ("fdiv32", 1) | ("fdiv64", 1) => x87_arith!(fdiv, fdiv_2),
    ("fdivp", 2) => x87_r2!(fdivp),
    ("fdivr", 1) | ("fdivr", 2) | ("fdivr32", 1) | ("fdivr64", 1) => x87_arith!(fdivr, fdivr_2),
    ("fdivrp", 2) => x87_r2!(fdivrp),
    ("fiadd", 1) => x87_mem_int2!(fiadd),
    ("fisub", 1) => x87_mem_int2!(fisub),
    ("fisubr", 1) => x87_mem_int2!(fisubr),
    ("fimul", 1) => x87_mem_int2!(fimul),
    ("fidiv", 1) => x87_mem_int2!(fidiv),
    ("fidivr", 1) => x87_mem_int2!(fidivr),
    ("ficom", 1) => x87_mem_int2!(ficom),
    ("ficomp", 1) => x87_mem_int2!(ficomp),
    ("fabs", 0) => x87_0!(fabs),
    ("fchs", 0) => x87_0!(fchs),
    ("fcos", 0) => x87_0!(fcos),
    ("fsin", 0) => x87_0!(fsin),
    ("fsincos", 0) => x87_0!(fsincos),
    ("fptan", 0) => x87_0!(fptan),
    ("fpatan", 0) => x87_0!(fpatan),
    ("f2xm1", 0) => x87_0!(f2xm1),
    ("fyl2x", 0) => x87_0!(fyl2x),
    ("fyl2xp1", 0) => x87_0!(fyl2xp1),
    ("fprem", 0) => x87_0!(fprem),
    ("fprem1", 0) => x87_0!(fprem1),
    ("frndint", 0) => x87_0!(frndint),
    ("fscale", 0) => x87_0!(fscale),
    ("fsqrt", 0) => x87_0!(fsqrt),
    ("fxtract", 0) => x87_0!(fxtract),
    ("fsetpm", 0) => x87_0!(fsetpm),
    ("fxch", 2) => x87_r2!(fxch),
    ("fnop", 0) => x87_0!(fnop),
    ("fincstp", 0) => x87_0!(fincstp),
    ("fdecstp", 0) => x87_0!(fdecstp),
    ("ffree", 1) => x87_r1!(ffree),
    ("ffreep", 1) => x87_r1!(ffreep),
    ("finit", 0) => x87_0!(finit),
    ("fninit", 0) => x87_0!(fninit),
    ("fclex", 0) => x87_0!(fclex),
    ("fnclex", 0) => x87_0!(fnclex),
    ("fwait", 0) => {
      a.wait()?;
      Ok(())
    }

    // ======================= SSE =======================
    ("addps", 2) | ("addpd", 2) | ("subps", 2) | ("subpd", 2) | ("mulps", 2) | ("mulpd", 2) | ("divps", 2) | ("divpd", 2) | ("sqrtps", 2) | ("sqrtpd", 2) | ("rsqrtps", 2) | ("rcpps", 2) | ("minps", 2) | ("minpd", 2) | ("maxps", 2) | ("maxpd", 2) | ("andps", 2) | ("andpd", 2) | ("andnps", 2) | ("andnpd", 2) | ("orps", 2) | ("orpd", 2) | ("xorps", 2) | ("xorpd", 2) | ("addsubps", 2) | ("addsubpd", 2) | ("haddps", 2) | ("haddpd", 2) | ("hsubps", 2) | ("hsubpd", 2) => simd!(
      ("addps") => sse_x2!(addps, mem_x),
      ("addpd") => sse_x2!(addpd, mem_x),
      ("subps") => sse_x2!(subps, mem_x),
      ("subpd") => sse_x2!(subpd, mem_x),
      ("mulps") => sse_x2!(mulps, mem_x),
      ("mulpd") => sse_x2!(mulpd, mem_x),
      ("divps") => sse_x2!(divps, mem_x),
      ("divpd") => sse_x2!(divpd, mem_x),
      ("sqrtps") => sse_x2!(sqrtps, mem_x),
      ("sqrtpd") => sse_x2!(sqrtpd, mem_x),
      ("rsqrtps") => sse_x2!(rsqrtps, mem_x),
      ("rcpps") => sse_x2!(rcpps, mem_x),
      ("minps") => sse_x2!(minps, mem_x),
      ("minpd") => sse_x2!(minpd, mem_x),
      ("maxps") => sse_x2!(maxps, mem_x),
      ("maxpd") => sse_x2!(maxpd, mem_x),
      ("andps") => sse_x2!(andps, mem_x),
      ("andpd") => sse_x2!(andpd, mem_x),
      ("andnps") => sse_x2!(andnps, mem_x),
      ("andnpd") => sse_x2!(andnpd, mem_x),
      ("orps") => sse_x2!(orps, mem_x),
      ("orpd") => sse_x2!(orpd, mem_x),
      ("xorps") => sse_x2!(xorps, mem_x),
      ("xorpd") => sse_x2!(xorpd, mem_x),
      ("addsubps") => sse_x2!(addsubps, mem_x),
      ("addsubpd") => sse_x2!(addsubpd, mem_x),
      ("haddps") => sse_x2!(haddps, mem_x),
      ("haddpd") => sse_x2!(haddpd, mem_x),
      ("hsubps") => sse_x2!(hsubps, mem_x),
      ("hsubpd") => sse_x2!(hsubpd, mem_x),
    ),

    // SSE scalar: `op xmm, xmm/m32-64`.
    ("addss", 2) | ("addsd", 2) | ("subss", 2) | ("subsd", 2) | ("mulss", 2) | ("mulsd", 2) | ("divss", 2) | ("divsd", 2) | ("minss", 2) | ("minsd", 2) | ("maxss", 2) | ("maxsd", 2) | ("sqrtss", 2) | ("sqrtsd", 2) | ("rcpss", 2) | ("rsqrtss", 2) => simd!(
      ("addss") => sse_x2!(addss, mem_d),
      ("addsd") => sse_x2!(addsd, mem_q),
      ("subss") => sse_x2!(subss, mem_d),
      ("subsd") => sse_x2!(subsd, mem_q),
      ("mulss") => sse_x2!(mulss, mem_d),
      ("mulsd") => sse_x2!(mulsd, mem_q),
      ("divss") => sse_x2!(divss, mem_d),
      ("divsd") => sse_x2!(divsd, mem_q),
      ("minss") => sse_x2!(minss, mem_d),
      ("minsd") => sse_x2!(minsd, mem_q),
      ("maxss") => sse_x2!(maxss, mem_d),
      ("maxsd") => sse_x2!(maxsd, mem_q),
      ("sqrtss") => sse_x2!(sqrtss, mem_d),
      ("sqrtsd") => sse_x2!(sqrtsd, mem_q),
      ("rcpss") => sse_x2!(rcpss, mem_d),
      ("rsqrtss") => sse_x2!(rsqrtss, mem_d),
    ),

    // SSE packed compare: `op xmm, xmm/m128, imm8`.
    ("cmpps", 3) | ("cmppd", 3) | ("cmpss", 3) | ("cmpsd", 3) => simd!(
      ("cmpps") => sse_x2i!(cmpps, mem_x),
      ("cmppd") => sse_x2i!(cmppd, mem_x),
      ("cmpss") => sse_x2i!(cmpss, mem_d),
      ("cmpsd") => sse_x2i!(cmpsd_3, mem_q),
    ),

    // SSE3.
    ("movddup", 2) => sse_x2!(movddup, mem_q),
    ("movshdup", 2) | ("movsldup", 2) => simd!(
      ("movshdup") => sse_x2!(movshdup, mem_x),
      ("movsldup") => sse_x2!(movsldup, mem_x),
    ),
    ("lddqu", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_x(o1)) {
        a.lddqu(d, m)?;
        return Ok(());
      }
      Err(format!("invalid lddqu operands: {}, {}", o0, o1).into())
    }
    ("fisttp", 1) => fisttp!(),

    // SSE4.1: dpps/dppd/pmulld/pmaxsb/pminsb and the byte extract/insert.
    ("dpps", 3) | ("dppd", 3) | ("pmulld", 2) | ("pmaxsb", 2) | ("pminsb", 2) => simd!(
      ("dpps") => sse_x2i!(dpps, mem_x),
      ("dppd") => sse_x2i!(dppd, mem_x),
      ("pmulld") => sse_x2!(pmulld, mem_x),
      ("pmaxsb") => sse_x2!(pmaxsb, mem_x),
      ("pminsb") => sse_x2!(pminsb, mem_x),
    ),
    ("pinsrb", 3) => sse_pins!(pinsrb, mem_b, r32),
    ("pextrb", 3) => sse_pext!(pextrb, mem_b, r32),
    ("pmovsxbq", 2) | ("pmovsxwq", 2) | ("pmovzxbq", 2) | ("pmovzxwq", 2) | ("pmovsxbd", 2) | ("pmovsxwd", 2) | ("pmovsxdq", 2) | ("pmovsxbw", 2) | ("pmovzxbd", 2) | ("pmovzxwd", 2) | ("pmovzxdq", 2) | ("pmovzxbw", 2) => simd!(
      ("pmovsxbq") => sse_x2!(pmovsxbq, mem_a),
      ("pmovsxwq") => sse_x2!(pmovsxwq, mem_a),
      ("pmovzxbq") => sse_x2!(pmovzxbq, mem_a),
      ("pmovzxwq") => sse_x2!(pmovzxwq, mem_a),
      ("pmovsxbd") => sse_x2!(pmovsxbd, mem_a),
      ("pmovsxwd") => sse_x2!(pmovsxwd, mem_a),
      ("pmovsxdq") => sse_x2!(pmovsxdq, mem_a),
      ("pmovsxbw") => sse_x2!(pmovsxbw, mem_a),
      ("pmovzxbd") => sse_x2!(pmovzxbd, mem_a),
      ("pmovzxwd") => sse_x2!(pmovzxwd, mem_a),
      ("pmovzxdq") => sse_x2!(pmovzxdq, mem_a),
      ("pmovzxbw") => sse_x2!(pmovzxbw, mem_a),
    ),

    // Legacy float unpacks (SSE/SSE2): `op xmm, xmm/m128`.
    ("unpcklps", 2) | ("unpckhps", 2) | ("unpcklpd", 2) | ("unpckhpd", 2) => simd!(
      ("unpcklps") => sse_x2!(unpcklps, mem_x),
      ("unpckhps") => sse_x2!(unpckhps, mem_x),
      ("unpcklpd") => sse_x2!(unpcklpd, mem_x),
      ("unpckhpd") => sse_x2!(unpckhpd, mem_x),
    ),

    // SSE4.1: pmuldq (SSE4.1, distinct from MMX pmuludq) and mpsadbw.
    ("pmuldq", 2) => sse_x2!(pmuldq, mem_x),
    ("mpsadbw", 3) => sse_x2i!(mpsadbw, mem_x),

    // Named SSE/SSE2 compare aliases (cmpeqps = cmpps imm0, …).
    ("cmpeqps", 2)
    | ("cmpltps", 2)
    | ("cmpleps", 2)
    | ("cmpunordps", 2)
    | ("cmpordps", 2)
    | ("cmpneqps", 2)
    | ("cmpnltps", 2)
    | ("cmpnleps", 2)
    | ("cmpeqpd", 2)
    | ("cmpltpd", 2)
    | ("cmplepd", 2)
    | ("cmpunordpd", 2)
    | ("cmpordpd", 2)
    | ("cmpneqpd", 2)
    | ("cmpnltpd", 2)
    | ("cmpnlepd", 2)
    | ("cmpeqss", 2)
    | ("cmpltss", 2)
    | ("cmpless", 2)
    | ("cmpunordss", 2)
    | ("cmpordss", 2)
    | ("cmpneqss", 2)
    | ("cmpnltss", 2)
    | ("cmpnless", 2)
    | ("cmpeqsd", 2)
    | ("cmpltsd", 2)
    | ("cmplesd", 2)
    | ("cmpunordsd", 2)
    | ("cmpordsd", 2)
    | ("cmpneqsd", 2)
    | ("cmpnltsd", 2)
    | ("cmpnlesd", 2) => simd!(
      ("cmpeqps") => sse_x2!(cmpeqps, mem_x),
      ("cmpltps") => sse_x2!(cmpltps, mem_x),
      ("cmpleps") => sse_x2!(cmpleps, mem_x),
      ("cmpunordps") => sse_x2!(cmpunordps, mem_x),
      ("cmpordps") => sse_x2!(cmpordps, mem_x),
      ("cmpneqps") => sse_x2!(cmpneqps, mem_x),
      ("cmpnltps") => sse_x2!(cmpnltps, mem_x),
      ("cmpnleps") => sse_x2!(cmpnleps, mem_x),
      ("cmpeqpd") => sse_x2!(cmpeqpd, mem_x),
      ("cmpltpd") => sse_x2!(cmpltpd, mem_x),
      ("cmplepd") => sse_x2!(cmplepd, mem_x),
      ("cmpunordpd") => sse_x2!(cmpunordpd, mem_x),
      ("cmpordpd") => sse_x2!(cmpordpd, mem_x),
      ("cmpneqpd") => sse_x2!(cmpneqpd, mem_x),
      ("cmpnltpd") => sse_x2!(cmpnltpd, mem_x),
      ("cmpnlepd") => sse_x2!(cmpnlepd, mem_x),
      ("cmpeqss") => sse_x2!(cmpeqss, mem_d),
      ("cmpltss") => sse_x2!(cmpltss, mem_d),
      ("cmpless") => sse_x2!(cmpless, mem_d),
      ("cmpunordss") => sse_x2!(cmpunordss, mem_d),
      ("cmpordss") => sse_x2!(cmpordss, mem_d),
      ("cmpneqss") => sse_x2!(cmpneqss, mem_d),
      ("cmpnltss") => sse_x2!(cmpnltss, mem_d),
      ("cmpnless") => sse_x2!(cmpnless, mem_d),
      ("cmpeqsd") => sse_x2!(cmpeqsd, mem_q),
      ("cmpltsd") => sse_x2!(cmpltsd, mem_q),
      ("cmplesd") => sse_x2!(cmplesd, mem_q),
      ("cmpunordsd") => sse_x2!(cmpunordsd, mem_q),
      ("cmpordsd") => sse_x2!(cmpordsd, mem_q),
      ("cmpneqsd") => sse_x2!(cmpneqsd, mem_q),
      ("cmpnltsd") => sse_x2!(cmpnltsd, mem_q),
      ("cmpnlesd") => sse_x2!(cmpnlesd, mem_q),
    ),

    // SHA-1/SHA-256 (sha256rnds2 uses implicit XMM0).
    ("sha1msg1", 2) | ("sha1msg2", 2) | ("sha1nexte", 2) | ("sha256msg1", 2) | ("sha256msg2", 2) | ("sha256rnds2", 2) => simd!(
      ("sha1msg1") => sse_x2!(sha1msg1, mem_x),
      ("sha1msg2") => sse_x2!(sha1msg2, mem_x),
      ("sha1nexte") => sse_x2!(sha1nexte, mem_x),
      ("sha256msg1") => sse_x2!(sha256msg1, mem_x),
      ("sha256msg2") => sse_x2!(sha256msg2, mem_x),
      ("sha256rnds2") => sse_x2!(sha256rnds2, mem_x),
    ),
    ("sha1rnds4", 3) => sse_x2i!(sha1rnds4, mem_x),

    // GFNI (legacy SSE-form).
    ("gf2p8mulb", 2) => sse_x2!(gf2p8mulb, mem_x),
    ("gf2p8affineqb", 3) | ("gf2p8affineinvqb", 3) => simd!(
      ("gf2p8affineqb") => sse_x2i!(gf2p8affineqb, mem_x),
      ("gf2p8affineinvqb") => sse_x2i!(gf2p8affineinvqb, mem_x),
    ),

    // SSE4.2.
    ("pcmpistri", 3) | ("pcmpistrm", 3) | ("pcmpestri", 3) | ("pcmpestrm", 3) => simd!(
      ("pcmpistri") => sse_x2i!(pcmpistri, mem_x),
      ("pcmpistrm") => sse_x2i!(pcmpistrm, mem_x),
      ("pcmpestri") => sse_x2i!(pcmpestri, mem_x),
      ("pcmpestrm") => sse_x2i!(pcmpestrm, mem_x),
    ),

    ("vpcmpistri", 3) | ("vpcmpistrm", 3) | ("vpcmpestri", 3) | ("vpcmpestrm", 3) | ("vpcmpestri64", 3) | ("vpcmpestrm64", 3) => simd!(
      ("vpcmpistri") => sse_x2i!(vpcmpistri, mem_x),
      ("vpcmpistrm") => sse_x2i!(vpcmpistrm, mem_x),
      ("vpcmpestri") => sse_x2i!(vpcmpestri, mem_x),
      ("vpcmpestrm") => sse_x2i!(vpcmpestrm, mem_x),
      ("vpcmpestri64") => sse_x2i!(vpcmpestri64, mem_x),
      ("vpcmpestrm64") => sse_x2i!(vpcmpestrm64, mem_x),
    ),
    ("crc32", 2) => crc32!(),
    ("popcnt", 2) => popcnt!(),

    ("paddb", 2)
    | ("paddw", 2)
    | ("paddd", 2)
    | ("paddq", 2)
    | ("paddsb", 2)
    | ("paddsw", 2)
    | ("paddusb", 2)
    | ("paddusw", 2)
    | ("psubb", 2)
    | ("psubw", 2)
    | ("psubd", 2)
    | ("psubq", 2)
    | ("psubsb", 2)
    | ("psubsw", 2)
    | ("psubusb", 2)
    | ("psubusw", 2)
    | ("pand", 2)
    | ("pandn", 2)
    | ("por", 2)
    | ("pxor", 2)
    | ("pcmpeqb", 2)
    | ("pcmpeqw", 2)
    | ("pcmpeqd", 2)
    | ("pcmpgtb", 2)
    | ("pcmpgtw", 2)
    | ("pcmpgtd", 2)
    | ("pminub", 2)
    | ("pminuw", 2)
    | ("pminsw", 2)
    | ("pminsd", 2)
    | ("pminud", 2)
    | ("pmaxub", 2)
    | ("pmaxuw", 2)
    | ("pmaxsw", 2)
    | ("pmaxsd", 2)
    | ("pmaxud", 2)
    | ("pmuludq", 2)
    | ("pmulhw", 2)
    | ("pmullw", 2)
    | ("pmulhuw", 2)
    | ("pmaddwd", 2)
    | ("pmaddubsw", 2)
    | ("pmulhrsw", 2)
    | ("pavgb", 2)
    | ("pavgw", 2)
    | ("psadbw", 2)
    | ("packsswb", 2)
    | ("packssdw", 2)
    | ("packuswb", 2)
    | ("packusdw", 2)
    | ("punpcklbw", 2)
    | ("punpcklwd", 2)
    | ("punpckldq", 2)
    | ("punpcklqdq", 2)
    | ("punpckhbw", 2)
    | ("punpckhwd", 2)
    | ("punpckhdq", 2)
    | ("punpckhqdq", 2)
    | ("pshufb", 2)
    | ("pabsb", 2)
    | ("pabsw", 2)
    | ("pabsd", 2)
    | ("pblendvb", 2)
    | ("blendvps", 2)
    | ("blendvpd", 2)
    | ("phaddw", 2)
    | ("phaddd", 2)
    | ("phaddsw", 2)
    | ("phsubw", 2)
    | ("phsubd", 2)
    | ("phsubsw", 2)
    | ("psignb", 2)
    | ("psignw", 2)
    | ("psignd", 2)
    | ("pcmpeqq", 2)
    | ("pcmpgtq", 2)
    | ("ptest", 2)
    | ("phminposuw", 2) => simd!(
      ("paddb") => sse_x2_mm!(paddb, mem_x),
      ("paddw") => sse_x2_mm!(paddw, mem_x),
      ("paddd") => sse_x2_mm!(paddd, mem_x),
      ("paddq") => sse_x2_mm!(paddq, mem_x),
      ("paddsb") => sse_x2_mm!(paddsb, mem_x),
      ("paddsw") => sse_x2_mm!(paddsw, mem_x),
      ("paddusb") => sse_x2_mm!(paddusb, mem_x),
      ("paddusw") => sse_x2_mm!(paddusw, mem_x),
      ("psubb") => sse_x2_mm!(psubb, mem_x),
      ("psubw") => sse_x2_mm!(psubw, mem_x),
      ("psubd") => sse_x2_mm!(psubd, mem_x),
      ("psubq") => sse_x2_mm!(psubq, mem_x),
      ("psubsb") => sse_x2_mm!(psubsb, mem_x),
      ("psubsw") => sse_x2_mm!(psubsw, mem_x),
      ("psubusb") => sse_x2_mm!(psubusb, mem_x),
      ("psubusw") => sse_x2_mm!(psubusw, mem_x),
      ("pand") => sse_x2_mm!(pand, mem_x),
      ("pandn") => sse_x2_mm!(pandn, mem_x),
      ("por") => sse_x2_mm!(por, mem_x),
      ("pxor") => sse_x2_mm!(pxor, mem_x),
      ("pcmpeqb") => sse_x2_mm!(pcmpeqb, mem_x),
      ("pcmpeqw") => sse_x2_mm!(pcmpeqw, mem_x),
      ("pcmpeqd") => sse_x2_mm!(pcmpeqd, mem_x),
      ("pcmpgtb") => sse_x2_mm!(pcmpgtb, mem_x),
      ("pcmpgtw") => sse_x2_mm!(pcmpgtw, mem_x),
      ("pcmpgtd") => sse_x2_mm!(pcmpgtd, mem_x),
      ("pminub") => sse_x2_mm!(pminub, mem_x),
      ("pminuw") => sse_x2!(pminuw, mem_x),
      ("pminsw") => sse_x2_mm!(pminsw, mem_x),
      ("pminsd") => sse_x2!(pminsd, mem_x),
      ("pminud") => sse_x2!(pminud, mem_x),
      ("pmaxub") => sse_x2_mm!(pmaxub, mem_x),
      ("pmaxuw") => sse_x2!(pmaxuw, mem_x),
      ("pmaxsw") => sse_x2_mm!(pmaxsw, mem_x),
      ("pmaxsd") => sse_x2!(pmaxsd, mem_x),
      ("pmaxud") => sse_x2!(pmaxud, mem_x),
      ("pmuludq") => sse_x2_mm!(pmuludq, mem_x),
      ("pmulhw") => sse_x2_mm!(pmulhw, mem_x),
      ("pmullw") => sse_x2_mm!(pmullw, mem_x),
      ("pmulhuw") => sse_x2_mm!(pmulhuw, mem_x),
      ("pmaddwd") => sse_x2_mm!(pmaddwd, mem_x),
      ("pmaddubsw") => sse_x2_mm!(pmaddubsw, mem_x),
      ("pmulhrsw") => sse_x2_mm!(pmulhrsw, mem_x),
      ("pavgb") => sse_x2_mm!(pavgb, mem_x),
      ("pavgw") => sse_x2_mm!(pavgw, mem_x),
      ("psadbw") => sse_x2_mm!(psadbw, mem_x),
      ("packsswb") => sse_x2_mm!(packsswb, mem_x),
      ("packssdw") => sse_x2_mm!(packssdw, mem_x),
      ("packuswb") => sse_x2_mm!(packuswb, mem_x),
      ("packusdw") => sse_x2!(packusdw, mem_x),
      ("punpcklbw") => sse_x2_mm!(punpcklbw, mem_x),
      ("punpcklwd") => sse_x2_mm!(punpcklwd, mem_x),
      ("punpckldq") => sse_x2_mm!(punpckldq, mem_x),
      ("punpcklqdq") => sse_x2!(punpcklqdq, mem_x),
      ("punpckhbw") => sse_x2_mm!(punpckhbw, mem_x),
      ("punpckhwd") => sse_x2_mm!(punpckhwd, mem_x),
      ("punpckhdq") => sse_x2_mm!(punpckhdq, mem_x),
      ("punpckhqdq") => sse_x2!(punpckhqdq, mem_x),
      ("pshufb") => sse_x2_mm!(pshufb, mem_x),
      ("pabsb") => sse_x2_mm!(pabsb, mem_x),
      ("pabsw") => sse_x2_mm!(pabsw, mem_x),
      ("pabsd") => sse_x2_mm!(pabsd, mem_x),
      ("pblendvb") => sse_x2!(pblendvb, mem_x),
      ("blendvps") => sse_x2!(blendvps, mem_x),
      ("blendvpd") => sse_x2!(blendvpd, mem_x),
      ("phaddw") => sse_x2_mm!(phaddw, mem_x),
      ("phaddd") => sse_x2_mm!(phaddd, mem_x),
      ("phaddsw") => sse_x2_mm!(phaddsw, mem_x),
      ("phsubw") => sse_x2_mm!(phsubw, mem_x),
      ("phsubd") => sse_x2_mm!(phsubd, mem_x),
      ("phsubsw") => sse_x2_mm!(phsubsw, mem_x),
      ("psignb") => sse_x2_mm!(psignb, mem_x),
      ("psignw") => sse_x2_mm!(psignw, mem_x),
      ("psignd") => sse_x2_mm!(psignd, mem_x),
      ("pcmpeqq") => sse_x2!(pcmpeqq, mem_x),
      ("pcmpgtq") => sse_x2!(pcmpgtq, mem_x),
      ("ptest") => sse_x2!(ptest, mem_x),
      ("phminposuw") => sse_x2!(phminposuw, mem_x),
    ),

    ("movaps", 2) | ("movups", 2) | ("movapd", 2) | ("movupd", 2) | ("movdqa", 2) | ("movdqu", 2) => simd!(
      ("movaps") => sse_mv2!(movaps, mem_x),
      ("movups") => sse_mv2!(movups, mem_x),
      ("movapd") => sse_mv2!(movapd, mem_x),
      ("movupd") => sse_mv2!(movupd, mem_x),
      ("movdqa") => sse_mv2!(movdqa, mem_x),
      ("movdqu") => sse_mv2!(movdqu, mem_x),
    ),

    // MMX-only immediate op: `pshufw mm, mm/m64, imm8`.
    ("pshufw", 3) => mm_x2i!(pshufw),

    ("pinsrw", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), r32(o1), imm_u8(o2)) {
        a.pinsrw(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rx(o0), r64(o1), imm_u8(o2)) {
        a.pinsrw(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rx(o0), mem_w(o1), imm_u8(o2)) {
        a.pinsrw(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rm(o0), r32(o1), imm_u8(o2)) {
        a.pinsrw(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rm(o0), mem_w(o1), imm_u8(o2)) {
        a.pinsrw(d, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid pinsrw operands: {}, {}, {}", o0, o1, o2).into())
    }

    ("pextrw", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (r32(o0), rx(o1), imm_u8(o2)) {
        a.pextrw(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (r64(o0), rx(o1), imm_u8(o2)) {
        a.pextrw(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(i)) = (mem_w(o0), rx(o1), imm_u8(o2)) {
        a.pextrw(m, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (r32(o0), rm(o1), imm_u8(o2)) {
        a.pextrw(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (r64(o0), rm(o1), imm_u8(o2)) {
        a.pextrw(d, s, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid pextrw operands: {}, {}, {}", o0, o1, o2).into())
    }

    ("pmovmskb", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r32(o0), rx(o1)) {
        a.pmovmskb(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), rx(o1)) {
        a.pmovmskb(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), rm(o1)) {
        a.pmovmskb(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), rm(o1)) {
        a.pmovmskb(d, s)?;
        return Ok(());
      }
      Err(format!("invalid pmovmskb operands: {}, {}", o0, o1).into())
    }

    ("movdq2q", 2) | ("movq2dq", 2) | ("maskmovq", 2) | ("movntq", 2) => simd!(
      ("movdq2q") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (rm(o0), rx(o1)) { a.movdq2q(d, s)?; return Ok(()); }
        Err(format!("invalid movdq2q operands: {}, {}", o0, o1).into())
      },
      ("movq2dq") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (rx(o0), rm(o1)) { a.movq2dq(d, s)?; return Ok(()); }
        Err(format!("invalid movq2dq operands: {}, {}", o0, o1).into())
      },
      ("maskmovq") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (rm(o0), rm(o1)) { a.maskmovq(d, s)?; return Ok(()); }
        Err(format!("invalid maskmovq operands: {}, {}", o0, o1).into())
      },
      ("movntq") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(m), Some(s)) = (mem_m(o0), rm(o1)) { a.movntq(m, s)?; return Ok(()); }
        Err(format!("invalid movntq operands: {}, {}", o0, o1).into())
      },
    ),
    ("maskmovdqu", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.maskmovdqu(d, s)?;
        return Ok(());
      }
      Err(format!("invalid maskmovdqu operands: {}, {}", o0, o1).into())
    }

    ("emms", 0) => {
      a.emms()?;
      return Ok(());
    }

    // =================== system instructions ===================
    ("pause", 0) | ("cpuid", 0) | ("rdtsc", 0) | ("rdtscp", 0) | ("lfence", 0) | ("mfence", 0) | ("sfence", 0) | ("hlt", 0) | ("invd", 0) | ("wbinvd", 0) | ("wrmsr", 0) | ("rdmsr", 0) | ("xgetbv", 0) | ("ud2", 0) => {
      match mnemonic.as_str() {
        "pause" => a.pause()?,
        "cpuid" => a.cpuid()?,
        "rdtsc" => a.rdtsc()?,
        "rdtscp" => a.rdtscp()?,
        "lfence" => a.lfence()?,
        "mfence" => a.mfence()?,
        "sfence" => a.sfence()?,
        "hlt" => a.hlt()?,
        "invd" => a.invd()?,
        "wbinvd" => a.wbinvd()?,
        "wrmsr" => a.wrmsr()?,
        "rdmsr" => a.rdmsr()?,
        "xgetbv" => a.xgetbv()?,
        _ => a.ud2()?,
      }
      return Ok(());
    }

    // Cache-control prefetches with a single memory operand.
    ("clflush", 1) | ("clflushopt", 1) | ("clwb", 1) | ("prefetchit0", 1) | ("prefetchit1", 1) => mem1!(
      "clflush" => clflush,
      "clflushopt" => clflushopt,
      "clwb" => clwb,
      "prefetchit0" => prefetchit0,
      "prefetchit1" => prefetchit1,
    ),

    // xsave/xrstor and fxsave/fxrstor families.
    ("xsave", 1) | ("xsave64", 1) | ("xsaveopt", 1) | ("xsaveopt64", 1) | ("xsavec", 1) | ("xsavec64", 1) | ("xsaves", 1) | ("xsaves64", 1) | ("xrstor", 1) | ("xrstor64", 1) | ("xrstors", 1) | ("xrstors64", 1) | ("fxsave", 1) | ("fxsave64", 1) | ("fxrstor", 1) | ("fxrstor64", 1) => mem1!(
      "xsave" => xsave,
      "xsave64" => xsave64,
      "xsaveopt" => xsaveopt,
      "xsaveopt64" => xsaveopt64,
      "xsavec" => xsavec,
      "xsavec64" => xsavec64,
      "xsaves" => xsaves,
      "xsaves64" => xsaves64,
      "xrstor" => xrstor,
      "xrstor64" => xrstor64,
      "xrstors" => xrstors,
      "xrstors64" => xrstors64,
      "fxsave" => fxsave,
      "fxsave64" => fxsave64,
      "fxrstor" => fxrstor,
      "fxrstor64" => fxrstor64,
    ),

    ("tdpbssd", 3) | ("tdpbsud", 3) | ("tdpbusd", 3) | ("tdpbuud", 3) | ("tdpbf16ps", 3) | ("tdpfp16ps", 3) => simd!(
      ("tdpbssd") => tmm_3!(tdpbssd),
      ("tdpbsud") => tmm_3!(tdpbsud),
      ("tdpbusd") => tmm_3!(tdpbusd),
      ("tdpbuud") => tmm_3!(tdpbuud),
      ("tdpbf16ps") => tmm_3!(tdpbf16ps),
      ("tdpfp16ps") => tmm_3!(tdpfp16ps),
    ),

    ("tileloadd", 2) | ("tileloaddt1", 2) | ("tilestored", 2) => simd!(
      ("tileloadd") => tmm_2ld!(tileloadd),
      ("tileloaddt1") => tmm_2ld!(tileloaddt1),
      ("tilestored") => tmm_2st!(tilestored),
    ),

    ("tilezero", 1) => {
      let o0 = &operands[0];
      if let Some(d) = rt(o0) {
        a.tilezero(d)?;
        return Ok(());
      }
      Err(format!("invalid tilezero operand: {}", o0).into())
    }

    ("tilerelease", 0) => {
      a.tilerelease()?;
      return Ok(());
    }

    // AVX2/AVX-512 gather (VSIB) and AVX-512 scatter.
    ("vgatherdps", 3) | ("vgatherdpd", 3) | ("vgatherqps", 3) | ("vgatherqpd", 3) | ("vpgatherdd", 3) | ("vpgatherdq", 3) | ("vpgatherqd", 3) | ("vpgatherqq", 3) => simd!(
      ("vgatherdps") => avx_g3!(vgatherdps, vgatherdps_3, xy),
      ("vgatherdpd") => avx_g3!(vgatherdpd, vgatherdpd_3, xy),
      ("vgatherqps") => avx_g3!(vgatherqps, vgatherqps_3, x),
      ("vgatherqpd") => avx_g3!(vgatherqpd, vgatherqpd_3, xy),
      ("vpgatherdd") => avx_g3!(vpgatherdd, vpgatherdd_3, xy),
      ("vpgatherdq") => avx_g3!(vpgatherdq, vpgatherdq_3, xy),
      ("vpgatherqd") => avx_g3!(vpgatherqd, vpgatherqd_3, x),
      ("vpgatherqq") => avx_g3!(vpgatherqq, vpgatherqq_3, xy),
    ),

    ("vgatherdps", 2) | ("vgatherdpd", 2) | ("vgatherqps", 2) | ("vgatherqpd", 2) | ("vpgatherdd", 2) | ("vpgatherdq", 2) | ("vpgatherqd", 2) | ("vpgatherqq", 2) => simd!(
      ("vgatherdps") => avx_g2!(vgatherdps, xyz),
      ("vgatherdpd") => avx_g2!(vgatherdpd, xyz),
      ("vgatherqps") => avx_g2!(vgatherqps, xy),
      ("vgatherqpd") => avx_g2!(vgatherqpd, xyz),
      ("vpgatherdd") => avx_g2!(vpgatherdd, xyz),
      ("vpgatherdq") => avx_g2!(vpgatherdq, xyz),
      ("vpgatherqd") => avx_g2!(vpgatherqd, xy),
      ("vpgatherqq") => avx_g2!(vpgatherqq, xyz),
    ),

    ("vscatterdps", 2) | ("vscatterdpd", 2) | ("vscatterqps", 2) | ("vscatterqpd", 2) | ("vpscatterdd", 2) | ("vpscatterdq", 2) | ("vpscatterqd", 2) | ("vpscatterqq", 2) => simd!(
      ("vscatterdps") => avx_s2!(vscatterdps, xyz),
      ("vscatterdpd") => avx_s2!(vscatterdpd, xyz),
      ("vscatterqps") => avx_s2!(vscatterqps, xy),
      ("vscatterqpd") => avx_s2!(vscatterqpd, xyz),
      ("vpscatterdd") => avx_s2!(vpscatterdd, xyz),
      ("vpscatterdq") => avx_s2!(vpscatterdq, xyz),
      ("vpscatterqd") => avx_s2!(vpscatterqd, xy),
      ("vpscatterqq") => avx_s2!(vpscatterqq, xyz),
    ),

    ("shufps", 3) | ("shufpd", 3) | ("pshufd", 3) | ("pshufhw", 3) | ("pshuflw", 3) | ("pblendw", 3) | ("blendps", 3) | ("blendpd", 3) | ("roundps", 3) | ("roundpd", 3) | ("roundss", 3) | ("roundsd", 3) | ("insertps", 3) | ("palignr", 3) => simd!(
      ("shufps") => sse_x2i!(shufps, mem_x),
      ("shufpd") => sse_x2i!(shufpd, mem_x),
      ("pshufd") => sse_x2i!(pshufd, mem_x),
      ("pshufhw") => sse_x2i!(pshufhw, mem_x),
      ("pshuflw") => sse_x2i!(pshuflw, mem_x),
      ("pblendw") => sse_x2i!(pblendw, mem_x),
      ("blendps") => sse_x2i!(blendps, mem_x),
      ("blendpd") => sse_x2i!(blendpd, mem_x),
      ("roundps") => sse_x2i!(roundps, mem_x),
      ("roundpd") => sse_x2i!(roundpd, mem_x),
      ("roundss") => sse_x2i!(roundss, mem_x),
      ("roundsd") => sse_x2i!(roundsd, mem_x),
      ("insertps") => sse_x2i!(insertps, mem_x),
      ("palignr") => sse_x2i_mm!(palignr, mem_x),
    ),

    ("psllw", 2) | ("pslld", 2) | ("psllq", 2) | ("psrlw", 2) | ("psrld", 2) | ("psrlq", 2) | ("psraw", 2) | ("psrad", 2) => simd!(
      ("psllw") => sse_sh_mm!(psllw, mem_x),
      ("pslld") => sse_sh_mm!(pslld, mem_x),
      ("psllq") => sse_sh_mm!(psllq, mem_x),
      ("psrlw") => sse_sh_mm!(psrlw, mem_x),
      ("psrld") => sse_sh_mm!(psrld, mem_x),
      ("psrlq") => sse_sh_mm!(psrlq, mem_x),
      ("psraw") => sse_sh_mm!(psraw, mem_x),
      ("psrad") => sse_sh_mm!(psrad, mem_x),
    ),
    ("pslldq", 2) | ("psrldq", 2) => simd!(
      ("pslldq") => sse_shq!(pslldq),
      ("psrldq") => sse_shq!(psrldq),
    ),

    ("movss", 2) => sse_mv2!(movss, mem_d),
    ("movsd", 2) => sse_mv2!(movsd_2, mem_q),
    ("movq", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.movq(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), mem_q(o1)) {
        a.movq(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), rx(o1)) {
        a.movq(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rm(o0), rm(o1)) {
        a.movq(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rm(o0), mem_m(o1)) {
        a.movq(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_m(o0), rm(o1)) {
        a.movq(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rm(o0), r64(o1)) {
        a.movq(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), rm(o1)) {
        a.movq(d, s)?;
        return Ok(());
      }
      Err(format!("invalid movq operands: {}, {}", o0, o1).into())
    }
    ("movlhps", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.movlhps(d, s)?;
        return Ok(());
      }
      Err(format!("invalid movlhps operands: {}, {}", o0, o1).into())
    }
    ("movhlps", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.movhlps(d, s)?;
        return Ok(());
      }
      Err(format!("invalid movhlps operands: {}, {}", o0, o1).into())
    }
    ("movlps", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_q(o1)) {
        a.movlps(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), rx(o1)) {
        a.movlps(m, s)?;
        return Ok(());
      }
      Err(format!("invalid movlps operands: {}, {}", o0, o1).into())
    }
    ("movhps", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_q(o1)) {
        a.movhps(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), rx(o1)) {
        a.movhps(m, s)?;
        return Ok(());
      }
      Err(format!("invalid movhps operands: {}, {}", o0, o1).into())
    }
    ("movlpd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_q(o1)) {
        a.movlpd(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), rx(o1)) {
        a.movlpd(m, s)?;
        return Ok(());
      }
      Err(format!("invalid movlpd operands: {}, {}", o0, o1).into())
    }
    ("movhpd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_q(o1)) {
        a.movhpd(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), rx(o1)) {
        a.movhpd(m, s)?;
        return Ok(());
      }
      Err(format!("invalid movhpd operands: {}, {}", o0, o1).into())
    }
    ("movd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), r32(o1)) {
        a.movd(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), rx(o1)) {
        a.movd(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), mem_d(o1)) {
        a.movd(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), rx(o1)) {
        a.movd(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rm(o0), r32(o1)) {
        a.movd(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), rm(o1)) {
        a.movd(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rm(o0), mem_d(o1)) {
        a.movd(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), rm(o1)) {
        a.movd(m, s)?;
        return Ok(());
      }
      Err(format!("invalid movd operands: {}, {}", o0, o1).into())
    }

    ("comiss", 2) | ("comisd", 2) | ("ucomiss", 2) | ("ucomisd", 2) => simd!(
      ("comiss") => sse_cmp!(comiss, mem_d),
      ("comisd") => sse_cmp!(comisd, mem_q),
      ("ucomiss") => sse_cmp!(ucomiss, mem_d),
      ("ucomisd") => sse_cmp!(ucomisd, mem_q),
    ),

    ("vcomiss", 2) | ("vcomisd", 2) | ("vucomiss", 2) | ("vucomisd", 2) => simd!(
      ("vcomiss") => sse_cmp!(vcomiss, mem_d),
      ("vcomisd") => sse_cmp!(vcomisd, mem_q),
      ("vucomiss") => sse_cmp!(vucomiss, mem_d),
      ("vucomisd") => sse_cmp!(vucomisd, mem_q),
    ),

    ("cvtsi2ss", 2) | ("cvtsi2sd", 2) => simd!(
      ("cvtsi2ss") => sse_cvt_i2f!(cvtsi2ss, mem_d),
      ("cvtsi2sd") => sse_cvt_i2f!(cvtsi2sd, mem_q),
    ),

    ("cvtss2si", 2) | ("cvtsd2si", 2) | ("cvttss2si", 2) | ("cvttsd2si", 2) => simd!(
      ("cvtss2si") => sse_cvt_f2i!(cvtss2si, mem_d),
      ("cvtsd2si") => sse_cvt_f2i!(cvtsd2si, mem_q),
      ("cvttss2si") => sse_cvt_f2i!(cvttss2si, mem_d),
      ("cvttsd2si") => sse_cvt_f2i!(cvttsd2si, mem_q),
    ),

    ("cvtss2sd", 2) | ("cvtsd2ss", 2) => simd!(
      ("cvtss2sd") => sse_x2!(cvtss2sd, mem_d),
      ("cvtsd2ss") => sse_x2!(cvtsd2ss, mem_q),
    ),

    ("cvtps2pd", 2) | ("cvtpd2ps", 2) | ("cvtps2dq", 2) | ("cvtpd2dq", 2) | ("cvtdq2ps", 2) | ("cvtdq2pd", 2) | ("cvttpd2dq", 2) | ("cvttps2dq", 2) => simd!(
      ("cvtps2pd") => sse_x2!(cvtps2pd, mem_a),
      ("cvtpd2ps") => sse_x2!(cvtpd2ps, mem_a),
      ("cvtps2dq") => sse_x2!(cvtps2dq, mem_a),
      ("cvtpd2dq") => sse_x2!(cvtpd2dq, mem_a),
      ("cvtdq2ps") => sse_x2!(cvtdq2ps, mem_a),
      ("cvtdq2pd") => sse_x2!(cvtdq2pd, mem_a),
      ("cvttpd2dq") => sse_x2!(cvttpd2dq, mem_a),
      ("cvttps2dq") => sse_x2!(cvttps2dq, mem_a),
    ),

    ("movmskps", 2) | ("movmskpd", 2) => simd!(
      ("movmskps") => sse_msk!(movmskps),
      ("movmskpd") => sse_msk!(movmskpd),
    ),

    ("movntps", 2) | ("movntpd", 2) | ("movntdq", 2) => simd!(
      ("movntps") => sse_nt!(movntps),
      ("movntpd") => sse_nt!(movntpd),
      ("movntdq") => sse_nt!(movntdq),
    ),
    ("movntdqa", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
        a.movntdqa(d, m)?;
        return Ok(());
      }
      Err(format!("invalid movntdqa operands: {}, {}", o0, o1).into())
    }
    ("movnti", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(m), Some(s)) = (mem_d(o0), r32(o1)) {
        a.movnti(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), r64(o1)) {
        a.movnti(m, s)?;
        return Ok(());
      }
      Err(format!("invalid movnti operands: {}, {}", o0, o1).into())
    }
    ("movntsd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(m), Some(s)) = (mem_q(o0), rx(o1)) {
        a.movntsd(m, s)?;
        return Ok(());
      }
      Err(format!("invalid movntsd operands: {}, {}", o0, o1).into())
    }
    ("movntss", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(m), Some(s)) = (mem_d(o0), rx(o1)) {
        a.movntss(m, s)?;
        return Ok(());
      }
      Err(format!("invalid movntss operands: {}, {}", o0, o1).into())
    }

    // SSE↔MMX converts (cvtps2pi/cvtpd2pi/cvttps2pi/cvttpd2pi and cvtpi2ps/cvtpi2pd).
    ("cvtps2pi", 2) | ("cvtpd2pi", 2) | ("cvttps2pi", 2) | ("cvttpd2pi", 2) => simd!(
      ("cvtps2pi") => sse_mm_f2i!(cvtps2pi, mem_a),
      ("cvtpd2pi") => sse_mm_f2i!(cvtpd2pi, mem_a),
      ("cvttps2pi") => sse_mm_f2i!(cvttps2pi, mem_a),
      ("cvttpd2pi") => sse_mm_f2i!(cvttpd2pi, mem_a),
    ),
    ("cvtpi2ps", 2) | ("cvtpi2pd", 2) => simd!(
      ("cvtpi2ps") => sse_i2f_mm!(cvtpi2ps, mem_a),
      ("cvtpi2pd") => sse_i2f_mm!(cvtpi2pd, mem_a),
    ),

    ("ldmxcsr", 1) | ("stmxcsr", 1) => simd!(
      ("ldmxcsr") => sse_xcsr!(ldmxcsr),
      ("stmxcsr") => sse_xcsr!(stmxcsr),
    ),

    ("vldmxcsr", 1) | ("vstmxcsr", 1) => simd!(
      ("vldmxcsr") => sse_xcsr!(vldmxcsr),
      ("vstmxcsr") => sse_xcsr!(vstmxcsr),
    ),

    ("pinsrd", 3) | ("pinsrq", 3) => simd!(
      ("pinsrd") => sse_pins!(pinsrd, mem_d, r32),
      ("pinsrq") => sse_pins!(pinsrq, mem_q, r64),
    ),

    ("pextrd", 3) | ("pextrq", 3) => simd!(
      ("pextrd") => sse_pext!(pextrd, mem_d, r32),
      ("pextrq") => sse_pext!(pextrq, mem_q, r64),
    ),

    ("extractps", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (r32(o0), rx(o1), imm_u8(o2)) {
        a.extractps(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (r64(o0), rx(o1), imm_u8(o2)) {
        a.extractps(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(i)) = (mem_d(o0), rx(o1), imm_u8(o2)) {
        a.extractps(m, s, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid extractps operands: {}", operands.join(", ")).into())
    }

    // ========================== FMA3 ==========================
    ("vfmadd132pd", 3)
    | ("vfmadd213pd", 3)
    | ("vfmadd231pd", 3)
    | ("vfmadd132ps", 3)
    | ("vfmadd213ps", 3)
    | ("vfmadd231ps", 3)
    | ("vfmsub132pd", 3)
    | ("vfmsub213pd", 3)
    | ("vfmsub231pd", 3)
    | ("vfmsub132ps", 3)
    | ("vfmsub213ps", 3)
    | ("vfmsub231ps", 3)
    | ("vfnmadd132pd", 3)
    | ("vfnmadd213pd", 3)
    | ("vfnmadd231pd", 3)
    | ("vfnmadd132ps", 3)
    | ("vfnmadd213ps", 3)
    | ("vfnmadd231ps", 3)
    | ("vfnmsub132pd", 3)
    | ("vfnmsub213pd", 3)
    | ("vfnmsub231pd", 3)
    | ("vfnmsub132ps", 3)
    | ("vfnmsub213ps", 3)
    | ("vfnmsub231ps", 3)
    | ("vfmaddsub132pd", 3)
    | ("vfmaddsub213pd", 3)
    | ("vfmaddsub231pd", 3)
    | ("vfmaddsub132ps", 3)
    | ("vfmaddsub213ps", 3)
    | ("vfmaddsub231ps", 3)
    | ("vfmsubadd132pd", 3)
    | ("vfmsubadd213pd", 3)
    | ("vfmsubadd231pd", 3)
    | ("vfmsubadd132ps", 3)
    | ("vfmsubadd213ps", 3)
    | ("vfmsubadd231ps", 3) => simd!(
      ("vfmadd132pd") => avx_x3o!(vfmadd132pd, mem_x, mem_y, mem_z),
      ("vfmadd213pd") => avx_x3o!(vfmadd213pd, mem_x, mem_y, mem_z),
      ("vfmadd231pd") => avx_x3o!(vfmadd231pd, mem_x, mem_y, mem_z),
      ("vfmadd132ps") => avx_x3o!(vfmadd132ps, mem_x, mem_y, mem_z),
      ("vfmadd213ps") => avx_x3o!(vfmadd213ps, mem_x, mem_y, mem_z),
      ("vfmadd231ps") => avx_x3o!(vfmadd231ps, mem_x, mem_y, mem_z),
      ("vfmsub132pd") => avx_x3o!(vfmsub132pd, mem_x, mem_y, mem_z),
      ("vfmsub213pd") => avx_x3o!(vfmsub213pd, mem_x, mem_y, mem_z),
      ("vfmsub231pd") => avx_x3o!(vfmsub231pd, mem_x, mem_y, mem_z),
      ("vfmsub132ps") => avx_x3o!(vfmsub132ps, mem_x, mem_y, mem_z),
      ("vfmsub213ps") => avx_x3o!(vfmsub213ps, mem_x, mem_y, mem_z),
      ("vfmsub231ps") => avx_x3o!(vfmsub231ps, mem_x, mem_y, mem_z),
      ("vfnmadd132pd") => avx_x3o!(vfnmadd132pd, mem_x, mem_y, mem_z),
      ("vfnmadd213pd") => avx_x3o!(vfnmadd213pd, mem_x, mem_y, mem_z),
      ("vfnmadd231pd") => avx_x3o!(vfnmadd231pd, mem_x, mem_y, mem_z),
      ("vfnmadd132ps") => avx_x3o!(vfnmadd132ps, mem_x, mem_y, mem_z),
      ("vfnmadd213ps") => avx_x3o!(vfnmadd213ps, mem_x, mem_y, mem_z),
      ("vfnmadd231ps") => avx_x3o!(vfnmadd231ps, mem_x, mem_y, mem_z),
      ("vfnmsub132pd") => avx_x3o!(vfnmsub132pd, mem_x, mem_y, mem_z),
      ("vfnmsub213pd") => avx_x3o!(vfnmsub213pd, mem_x, mem_y, mem_z),
      ("vfnmsub231pd") => avx_x3o!(vfnmsub231pd, mem_x, mem_y, mem_z),
      ("vfnmsub132ps") => avx_x3o!(vfnmsub132ps, mem_x, mem_y, mem_z),
      ("vfnmsub213ps") => avx_x3o!(vfnmsub213ps, mem_x, mem_y, mem_z),
      ("vfnmsub231ps") => avx_x3o!(vfnmsub231ps, mem_x, mem_y, mem_z),
      ("vfmaddsub132pd") => avx_x3o!(vfmaddsub132pd, mem_x, mem_y, mem_z),
      ("vfmaddsub213pd") => avx_x3o!(vfmaddsub213pd, mem_x, mem_y, mem_z),
      ("vfmaddsub231pd") => avx_x3o!(vfmaddsub231pd, mem_x, mem_y, mem_z),
      ("vfmaddsub132ps") => avx_x3o!(vfmaddsub132ps, mem_x, mem_y, mem_z),
      ("vfmaddsub213ps") => avx_x3o!(vfmaddsub213ps, mem_x, mem_y, mem_z),
      ("vfmaddsub231ps") => avx_x3o!(vfmaddsub231ps, mem_x, mem_y, mem_z),
      ("vfmsubadd132pd") => avx_x3o!(vfmsubadd132pd, mem_x, mem_y, mem_z),
      ("vfmsubadd213pd") => avx_x3o!(vfmsubadd213pd, mem_x, mem_y, mem_z),
      ("vfmsubadd231pd") => avx_x3o!(vfmsubadd231pd, mem_x, mem_y, mem_z),
      ("vfmsubadd132ps") => avx_x3o!(vfmsubadd132ps, mem_x, mem_y, mem_z),
      ("vfmsubadd213ps") => avx_x3o!(vfmsubadd213ps, mem_x, mem_y, mem_z),
      ("vfmsubadd231ps") => avx_x3o!(vfmsubadd231ps, mem_x, mem_y, mem_z),
    ),

    ("vfmadd132sd", 3)
    | ("vfmadd213sd", 3)
    | ("vfmadd231sd", 3)
    | ("vfmadd132ss", 3)
    | ("vfmadd213ss", 3)
    | ("vfmadd231ss", 3)
    | ("vfmsub132sd", 3)
    | ("vfmsub213sd", 3)
    | ("vfmsub231sd", 3)
    | ("vfmsub132ss", 3)
    | ("vfmsub213ss", 3)
    | ("vfmsub231ss", 3)
    | ("vfnmadd132sd", 3)
    | ("vfnmadd213sd", 3)
    | ("vfnmadd231sd", 3)
    | ("vfnmadd132ss", 3)
    | ("vfnmadd213ss", 3)
    | ("vfnmadd231ss", 3)
    | ("vfnmsub132sd", 3)
    | ("vfnmsub213sd", 3)
    | ("vfnmsub231sd", 3)
    | ("vfnmsub132ss", 3)
    | ("vfnmsub213ss", 3)
    | ("vfnmsub231ss", 3) => simd!(
      ("vfmadd132sd") => avx_sc3o!(vfmadd132sd, mem_q),
      ("vfmadd213sd") => avx_sc3o!(vfmadd213sd, mem_q),
      ("vfmadd231sd") => avx_sc3o!(vfmadd231sd, mem_q),
      ("vfmadd132ss") => avx_sc3o!(vfmadd132ss, mem_d),
      ("vfmadd213ss") => avx_sc3o!(vfmadd213ss, mem_d),
      ("vfmadd231ss") => avx_sc3o!(vfmadd231ss, mem_d),
      ("vfmsub132sd") => avx_sc3o!(vfmsub132sd, mem_q),
      ("vfmsub213sd") => avx_sc3o!(vfmsub213sd, mem_q),
      ("vfmsub231sd") => avx_sc3o!(vfmsub231sd, mem_q),
      ("vfmsub132ss") => avx_sc3o!(vfmsub132ss, mem_d),
      ("vfmsub213ss") => avx_sc3o!(vfmsub213ss, mem_d),
      ("vfmsub231ss") => avx_sc3o!(vfmsub231ss, mem_d),
      ("vfnmadd132sd") => avx_sc3o!(vfnmadd132sd, mem_q),
      ("vfnmadd213sd") => avx_sc3o!(vfnmadd213sd, mem_q),
      ("vfnmadd231sd") => avx_sc3o!(vfnmadd231sd, mem_q),
      ("vfnmadd132ss") => avx_sc3o!(vfnmadd132ss, mem_d),
      ("vfnmadd213ss") => avx_sc3o!(vfnmadd213ss, mem_d),
      ("vfnmadd231ss") => avx_sc3o!(vfnmadd231ss, mem_d),
      ("vfnmsub132sd") => avx_sc3o!(vfnmsub132sd, mem_q),
      ("vfnmsub213sd") => avx_sc3o!(vfnmsub213sd, mem_q),
      ("vfnmsub231sd") => avx_sc3o!(vfnmsub231sd, mem_q),
      ("vfnmsub132ss") => avx_sc3o!(vfnmsub132ss, mem_d),
      ("vfnmsub213ss") => avx_sc3o!(vfnmsub213ss, mem_d),
      ("vfnmsub231ss") => avx_sc3o!(vfnmsub231ss, mem_d),
    ),

    // =================== AVX-VNNI / AVX512-VNNI / BF16 ===================
    ("vpdpbusd", 3) | ("vpdpbusds", 3) | ("vpdpwssd", 3) | ("vpdpwssds", 3) | ("vpdpbssd", 3) | ("vpdpbssds", 3) | ("vdpbf16ps", 3) | ("vcvtne2ps2bf16", 3) => simd!(
      ("vpdpbusd") => avx_x3o!(vpdpbusd, mem_x, mem_y, mem_z),
      ("vpdpbusds") => avx_x3o!(vpdpbusds, mem_x, mem_y, mem_z),
      ("vpdpwssd") => avx_x3o!(vpdpwssd, mem_x, mem_y, mem_z),
      ("vpdpwssds") => avx_x3o!(vpdpwssds, mem_x, mem_y, mem_z),
      ("vpdpbssd") => avx_x3o_xy!(vpdpbssd, mem_x, mem_y),
      ("vpdpbssds") => avx_x3o_xy!(vpdpbssds, mem_x, mem_y),
      ("vdpbf16ps") => avx_x3o!(vdpbf16ps, mem_x, mem_y, mem_z),
      ("vcvtne2ps2bf16") => avx_x3o!(vcvtne2ps2bf16, mem_x, mem_y, mem_z),
    ),
    ("vcvtneps2bf16", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.vcvtneps2bf16(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rx(o0), ry(o1)) {
        a.vcvtneps2bf16(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), rz(o1)) {
        a.vcvtneps2bf16(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), mem_x(o1)) {
        a.vcvtneps2bf16(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), mem_y(o1)) {
        a.vcvtneps2bf16(d, m)?;
        return Ok(());
      }
      Err(format!("invalid vcvtneps2bf16 operands: {}, {}", o0, o1).into())
    }

    // AVX512_BF16 broadcast and even/odd extract forms (xmm/ymm only).
    ("vbcstnebf162ps", 2) | ("vcvtneebf162ps", 2) | ("vcvtneobf162ps", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      match mnemonic.as_str() {
        "vbcstnebf162ps" => {
          if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
            a.vbcstnebf162ps(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (ry(o0), mem_a(o1)) {
            a.vbcstnebf162ps(d, m)?;
            return Ok(());
          }
        }
        "vcvtneebf162ps" => {
          if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
            a.vcvtneebf162ps(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (ry(o0), mem_a(o1)) {
            a.vcvtneebf162ps(d, m)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
            a.vcvtneobf162ps(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (ry(o0), mem_a(o1)) {
            a.vcvtneobf162ps(d, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into())
    }

    // =================== AES / carry-less multiply ===================
    ("aesenc", 2) | ("aesenclast", 2) | ("aesdec", 2) | ("aesdeclast", 2) | ("aesimc", 2) => simd!(
      ("aesenc") => sse_x2!(aesenc, mem_x),
      ("aesenclast") => sse_x2!(aesenclast, mem_x),
      ("aesdec") => sse_x2!(aesdec, mem_x),
      ("aesdeclast") => sse_x2!(aesdeclast, mem_x),
      ("aesimc") => sse_x2!(aesimc, mem_x),
    ),
    ("aeskeygenassist", 3) => simd!(
      ("aeskeygenassist") => sse_x2i!(aeskeygenassist, mem_x),
    ),
    // VEX forms: 3-op for aesenc/dec (dest, src1, src2/mem), 2-op for aesimc.
    ("vaesenc", 3) | ("vaesenclast", 3) | ("vaesdec", 3) | ("vaesdeclast", 3) => simd!(
      ("vaesenc") => avx_x3o!(vaesenc, mem_x, mem_x, mem_x),
      ("vaesenclast") => avx_x3o!(vaesenclast, mem_x, mem_x, mem_x),
      ("vaesdec") => avx_x3o!(vaesdec, mem_x, mem_x, mem_x),
      ("vaesdeclast") => avx_x3o!(vaesdeclast, mem_x, mem_x, mem_x),
    ),
    ("vaesimc", 2) => simd!(
      ("vaesimc") => sse_x2!(vaesimc, mem_x),
    ),
    ("vaeskeygenassist", 3) => simd!(
      ("vaeskeygenassist") => sse_x2i!(vaeskeygenassist, mem_x),
    ),
    ("pclmulqdq", 3) => simd!(
      ("pclmulqdq") => sse_x2i!(pclmulqdq, mem_x),
    ),
    ("vpclmulqdq", 4) => simd!(
      ("vpclmulqdq") => avx_x3o_i!(vpclmulqdq, mem_x, mem_y, mem_z),
    ),

    // =================== Prefetch ===================
    ("prefetch", 1) | ("prefetchnta", 1) | ("prefetcht0", 1) | ("prefetcht1", 1) | ("prefetcht2", 1) | ("prefetchw", 1) | ("prefetchwt1", 1) => {
      let o0 = &operands[0];
      if let Some(m) = mem_a(o0) {
        match mnemonic.as_str() {
          "prefetch" => a.prefetch(m)?,
          "prefetchnta" => a.prefetchnta(m)?,
          "prefetcht0" => a.prefetcht0(m)?,
          "prefetcht1" => a.prefetcht1(m)?,
          "prefetcht2" => a.prefetcht2(m)?,
          "prefetchw" => a.prefetchw(m)?,
          "prefetchwt1" => a.prefetchwt1(m)?,
          _ => unreachable!(),
        }
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    // =================== AVX-512 2-op expand/compress/conflict ===================
    ("vexpandps", 2) | ("vexpandpd", 2) | ("vpexpandd", 2) | ("vpexpandq", 2) | ("vpconflictd", 2) | ("vpconflictq", 2) | ("vplzcntd", 2) | ("vplzcntq", 2) | ("vpopcntb", 2) | ("vpopcntw", 2) | ("vpopcntd", 2) | ("vpopcntq", 2) => simd!(
      ("vexpandps") => avx_x2!(vexpandps, mem_x, mem_y, mem_z),
      ("vexpandpd") => avx_x2!(vexpandpd, mem_x, mem_y, mem_z),
      ("vpexpandd") => avx_x2!(vpexpandd, mem_x, mem_y, mem_z),
      ("vpexpandq") => avx_x2!(vpexpandq, mem_x, mem_y, mem_z),
      ("vpconflictd") => avx_x2!(vpconflictd, mem_x, mem_y, mem_z),
      ("vpconflictq") => avx_x2!(vpconflictq, mem_x, mem_y, mem_z),
      ("vplzcntd") => avx_x2!(vplzcntd, mem_x, mem_y, mem_z),
      ("vplzcntq") => avx_x2!(vplzcntq, mem_x, mem_y, mem_z),
      ("vpopcntb") => avx_x2!(vpopcntb, mem_x, mem_y, mem_z),
      ("vpopcntw") => avx_x2!(vpopcntw, mem_x, mem_y, mem_z),
      ("vpopcntd") => avx_x2!(vpopcntd, mem_x, mem_y, mem_z),
      ("vpopcntq") => avx_x2!(vpopcntq, mem_x, mem_y, mem_z),
    ),
    // compress store forms: dest reg or mem, src reg.
    ("vcompressps", 2) | ("vcompresspd", 2) | ("vpcompressd", 2) | ("vpcompressq", 2) => simd!(
      ("vcompressps") => avx_compress!(vcompressps, mem_x, mem_y, mem_z),
      ("vcompresspd") => avx_compress!(vcompresspd, mem_x, mem_y, mem_z),
      ("vpcompressd") => avx_compress!(vpcompressd, mem_x, mem_y, mem_z),
      ("vpcompressq") => avx_compress!(vpcompressq, mem_x, mem_y, mem_z),
    ),

    // =================== AVX-512 recip/sqrt/exp/log ===================
    ("vrcp14ps", 2) | ("vrcp14pd", 2) | ("vrsqrt14ps", 2) | ("vrsqrt14pd", 2) | ("vgetexpps", 2) | ("vgetexppd", 2) => simd!(
      ("vrcp14ps") => avx_x2!(vrcp14ps, mem_x, mem_y, mem_z),
      ("vrcp14pd") => avx_x2!(vrcp14pd, mem_x, mem_y, mem_z),
      ("vrsqrt14ps") => avx_x2!(vrsqrt14ps, mem_x, mem_y, mem_z),
      ("vrsqrt14pd") => avx_x2!(vrsqrt14pd, mem_x, mem_y, mem_z),
      ("vgetexpps") => avx_x2!(vgetexpps, mem_x, mem_y, mem_z),
      ("vgetexppd") => avx_x2!(vgetexppd, mem_x, mem_y, mem_z),
    ),
    // zmm-only 2-op (AVX512ER).
    ("vrcp28ps", 2) | ("vrcp28pd", 2) | ("vrsqrt28ps", 2) | ("vrsqrt28pd", 2) | ("vexp2ps", 2) | ("vexp2pd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rz(o0), rz(o1)) {
        match mnemonic.as_str() {
          "vrcp28ps" => a.vrcp28ps(d, s)?,
          "vrcp28pd" => a.vrcp28pd(d, s)?,
          "vrsqrt28ps" => a.vrsqrt28ps(d, s)?,
          "vrsqrt28pd" => a.vrsqrt28pd(d, s)?,
          "vexp2ps" => a.vexp2ps(d, s)?,
          _ => a.vexp2pd(d, s)?,
        }
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), mem_z(o1)) {
        match mnemonic.as_str() {
          "vrcp28ps" => a.vrcp28ps(d, m)?,
          "vrcp28pd" => a.vrcp28pd(d, m)?,
          "vrsqrt28ps" => a.vrsqrt28ps(d, m)?,
          "vrsqrt28pd" => a.vrsqrt28pd(d, m)?,
          "vexp2ps" => a.vexp2ps(d, m)?,
          _ => a.vexp2pd(d, m)?,
        }
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into())
    }
    // scalar ss/sd forms are 3-op (dest, src1, src2/m32-64).
    ("vrcp14ss", 3) | ("vrcp14sd", 3) | ("vrsqrt14ss", 3) | ("vrsqrt14sd", 3) | ("vrcp28ss", 3) | ("vrcp28sd", 3) | ("vrsqrt28ss", 3) | ("vrsqrt28sd", 3) | ("vgetexpss", 3) | ("vgetexpsd", 3) => simd!(
      ("vrcp14ss") => avx_sc3o!(vrcp14ss, mem_d),
      ("vrcp14sd") => avx_sc3o!(vrcp14sd, mem_q),
      ("vrsqrt14ss") => avx_sc3o!(vrsqrt14ss, mem_d),
      ("vrsqrt14sd") => avx_sc3o!(vrsqrt14sd, mem_q),
      ("vrcp28ss") => avx_sc3o!(vrcp28ss, mem_d),
      ("vrcp28sd") => avx_sc3o!(vrcp28sd, mem_q),
      ("vrsqrt28ss") => avx_sc3o!(vrsqrt28ss, mem_d),
      ("vrsqrt28sd") => avx_sc3o!(vrsqrt28sd, mem_q),
      ("vgetexpss") => avx_sc3o!(vgetexpss, mem_d),
      ("vgetexpsd") => avx_sc3o!(vgetexpsd, mem_q),
    ),

    // =================== AVX-512 3-op (vscalef/vperm/pmadd52/etc.) ===================
    ("vscalefps", 3) | ("vscalefpd", 3) | ("vpmadd52luq", 3) | ("vpmadd52huq", 3) | ("vpmultishiftqb", 3) | ("vpermb", 3) | ("vpermw", 3) | ("vpsllvw", 3) | ("vpsrlvw", 3) | ("vpsravq", 3) | ("vprolvd", 3) | ("vprorvd", 3) | ("vgf2p8mulb", 3) => simd!(
      ("vscalefps") => avx_x3o!(vscalefps, mem_x, mem_y, mem_z),
      ("vscalefpd") => avx_x3o!(vscalefpd, mem_x, mem_y, mem_z),
      ("vpmadd52luq") => avx_x3o!(vpmadd52luq, mem_x, mem_y, mem_z),
      ("vpmadd52huq") => avx_x3o!(vpmadd52huq, mem_x, mem_y, mem_z),
      ("vpmultishiftqb") => avx_x3o!(vpmultishiftqb, mem_x, mem_y, mem_z),
      ("vpermb") => avx_x3o!(vpermb, mem_x, mem_y, mem_z),
      ("vpermw") => avx_x3o!(vpermw, mem_x, mem_y, mem_z),
      ("vpsllvw") => avx_x3o!(vpsllvw, mem_x, mem_y, mem_z),
      ("vpsrlvw") => avx_x3o!(vpsrlvw, mem_x, mem_y, mem_z),
      ("vpsravq") => avx_x3o!(vpsravq, mem_x, mem_y, mem_z),
      ("vprolvd") => avx_x3o!(vprolvd, mem_x, mem_y, mem_z),
      ("vprorvd") => avx_x3o!(vprorvd, mem_x, mem_y, mem_z),
      ("vgf2p8mulb") => avx_x3o!(vgf2p8mulb, mem_x, mem_y, mem_z),
    ),
    // scalar ss/sd 3-op (dest, src1, src2/m32-64).
    ("vscalefss", 3) | ("vscalefsd", 3) => simd!(
      ("vscalefss") => avx_sc3!(vscalefss, mem_d),
      ("vscalefsd") => avx_sc3!(vscalefsd, mem_q),
    ),

    // =================== AVX-512 2-op + imm (rotate/round/getmant) ===================
    ("vprold", 3) | ("vprolq", 3) | ("vprord", 3) | ("vprorq", 3) | ("vrndscaleps", 3) | ("vrndscalepd", 3) | ("vgetmantps", 3) | ("vgetmantpd", 3) => simd!(
      ("vprold") => avx_2i!(vprold, mem_x, mem_y, mem_z),
      ("vprolq") => avx_2i!(vprolq, mem_x, mem_y, mem_z),
      ("vprord") => avx_2i!(vprord, mem_x, mem_y, mem_z),
      ("vprorq") => avx_2i!(vprorq, mem_x, mem_y, mem_z),
      ("vrndscaleps") => avx_2i!(vrndscaleps, mem_x, mem_y, mem_z),
      ("vrndscalepd") => avx_2i!(vrndscalepd, mem_x, mem_y, mem_z),
      ("vgetmantps") => avx_2i!(vgetmantps, mem_x, mem_y, mem_z),
      ("vgetmantpd") => avx_2i!(vgetmantpd, mem_x, mem_y, mem_z),
    ),
    // scalar imm forms (3-op + imm8).
    ("vrndscaless", 4) | ("vrndscalesd", 4) | ("vgetmantss", 4) | ("vgetmantsd", 4) => simd!(
      ("vrndscaless") => avx_sc3i!(vrndscaless, mem_d),
      ("vrndscalesd") => avx_sc3i!(vrndscalesd, mem_q),
      ("vgetmantss") => avx_sc3i!(vgetmantss, mem_d),
      ("vgetmantsd") => avx_sc3i!(vgetmantsd, mem_q),
    ),

    // =================== AVX-512 3-op + imm (gf2p8affine/dbpsadbw/fixupimm/shift) ===================
    ("vgf2p8affineqb", 4) | ("vgf2p8affineinvqb", 4) | ("vdbpsadbw", 4) | ("vfixupimmps", 4) | ("vfixupimmpd", 4) | ("vpshldd", 4) | ("vpshldq", 4) | ("vpshldw", 4) | ("vpshrdd", 4) | ("vpshrdq", 4) | ("vpshrdw", 4) => simd!(
      ("vgf2p8affineqb") => avx_3i!(vgf2p8affineqb, mem_x, mem_y, mem_z),
      ("vgf2p8affineinvqb") => avx_3i!(vgf2p8affineinvqb, mem_x, mem_y, mem_z),
      ("vdbpsadbw") => avx_3i!(vdbpsadbw, mem_x, mem_y, mem_z),
      ("vfixupimmps") => avx_3i!(vfixupimmps, mem_x, mem_y, mem_z),
      ("vfixupimmpd") => avx_3i!(vfixupimmpd, mem_x, mem_y, mem_z),
      ("vpshldd") => avx_3i!(vpshldd, mem_x, mem_y, mem_z),
      ("vpshldq") => avx_3i!(vpshldq, mem_x, mem_y, mem_z),
      ("vpshldw") => avx_3i!(vpshldw, mem_x, mem_y, mem_z),
      ("vpshrdd") => avx_3i!(vpshrdd, mem_x, mem_y, mem_z),
      ("vpshrdq") => avx_3i!(vpshrdq, mem_x, mem_y, mem_z),
      ("vpshrdw") => avx_3i!(vpshrdw, mem_x, mem_y, mem_z),
    ),
    ("vfixupimmss", 4) | ("vfixupimmsd", 4) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), rx(o2), imm_u8(o3)) {
        if mnemonic == "vfixupimmss" {
          a.vfixupimmss(d, s1, s2, i as i32)?;
        } else {
          a.vfixupimmsd(d, s1, s2, i as i32)?;
        }
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), mem_d(o2), imm_u8(o3)) {
        if mnemonic == "vfixupimmss" {
          a.vfixupimmss(d, s1, m, i as i32)?;
        } else {
          a.vfixupimmsd(d, s1, m, i as i32)?;
        }
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), mem_q(o2), imm_u8(o3)) {
        if mnemonic == "vfixupimmsd" {
          a.vfixupimmsd(d, s1, m, i as i32)?;
        }
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    // =================== AVX-512 k-dest tests / intersections ===================
    ("vptestmb", 3) | ("vptestmw", 3) | ("vptestmd", 3) | ("vptestmq", 3) | ("vptestnmb", 3) | ("vptestnmw", 3) | ("vptestnmd", 3) | ("vptestnmq", 3) | ("vpshufbitqmb", 3) | ("vp2intersectd", 3) | ("vp2intersectq", 3) => simd!(
      ("vptestmb") => avx_k3xyz!(vptestmb, mem_x, mem_y, mem_z),
      ("vptestmw") => avx_k3xyz!(vptestmw, mem_x, mem_y, mem_z),
      ("vptestmd") => avx_k3xyz!(vptestmd, mem_x, mem_y, mem_z),
      ("vptestmq") => avx_k3xyz!(vptestmq, mem_x, mem_y, mem_z),
      ("vptestnmb") => avx_k3xyz!(vptestnmb, mem_x, mem_y, mem_z),
      ("vptestnmw") => avx_k3xyz!(vptestnmw, mem_x, mem_y, mem_z),
      ("vptestnmd") => avx_k3xyz!(vptestnmd, mem_x, mem_y, mem_z),
      ("vptestnmq") => avx_k3xyz!(vptestnmq, mem_x, mem_y, mem_z),
      ("vpshufbitqmb") => avx_k3xyz!(vpshufbitqmb, mem_x, mem_y, mem_z),
      ("vp2intersectd") => avx_k3xyz!(vp2intersectd, mem_x, mem_y, mem_z),
      ("vp2intersectq") => avx_k3xyz!(vp2intersectq, mem_x, mem_y, mem_z),
    ),
    // k-dest 2-op + imm (vfpclass*).
    ("vfpclassps", 3) | ("vfpclasspd", 3) => simd!(
      ("vfpclassps") => avx_2ik!(vfpclassps, mem_x, mem_y, mem_z),
      ("vfpclasspd") => avx_2ik!(vfpclasspd, mem_x, mem_y, mem_z),
    ),
    ("vfpclassss", 3) | ("vfpclasssd", 3) => simd!(
      ("vfpclassss") => avx_sc2k!(vfpclassss, mem_d),
      ("vfpclasssd") => avx_sc2k!(vfpclasssd, mem_q),
    ),

    // =================== AVX-512 mask <-> reg conversions ===================
    ("vpmovb2m", 2) | ("vpmovw2m", 2) | ("vpmovd2m", 2) | ("vpmovq2m", 2) => simd!(
      ("vpmovb2m") => avx_k2r!(vpmovb2m),
      ("vpmovw2m") => avx_k2r!(vpmovw2m),
      ("vpmovd2m") => avx_k2r!(vpmovd2m),
      ("vpmovq2m") => avx_k2r!(vpmovq2m),
    ),
    ("vpmovm2b", 2) | ("vpmovm2w", 2) | ("vpmovm2d", 2) | ("vpmovm2q", 2) | ("vpbroadcastmb2q", 2) | ("vpbroadcastmw2d", 2) => simd!(
      ("vpmovm2b") => avx_r2k!(vpmovm2b),
      ("vpmovm2w") => avx_r2k!(vpmovm2w),
      ("vpmovm2d") => avx_r2k!(vpmovm2d),
      ("vpmovm2q") => avx_r2k!(vpmovm2q),
      ("vpbroadcastmb2q") => avx_r2k!(vpbroadcastmb2q),
      ("vpbroadcastmw2d") => avx_r2k!(vpbroadcastmw2d),
    ),

    // =================== AVX-512 lane insert/extract ===================
    ("vextractf32x4", 3) | ("vextractf64x2", 3) | ("vextracti32x4", 3) | ("vextracti64x2", 3) => simd!(
      ("vextractf32x4") => avx_extract!(vextractf32x4, mem_x),
      ("vextractf64x2") => avx_extract!(vextractf64x2, mem_x),
      ("vextracti32x4") => avx_extract!(vextracti32x4, mem_x),
      ("vextracti64x2") => avx_extract!(vextracti64x2, mem_x),
    ),
    ("vextractf32x8", 3) | ("vextractf64x4", 3) | ("vextracti32x8", 3) | ("vextracti64x4", 3) => simd!(
      ("vextractf32x8") => avx_extract256!(vextractf32x8, mem_y),
      ("vextractf64x4") => avx_extract256!(vextractf64x4, mem_y),
      ("vextracti32x8") => avx_extract256!(vextracti32x8, mem_y),
      ("vextracti64x4") => avx_extract256!(vextracti64x4, mem_y),
    ),
    ("vinsertf32x4", 4) | ("vinsertf64x2", 4) | ("vinserti32x4", 4) | ("vinserti64x2", 4) => simd!(
      ("vinsertf32x4") => avx_insert!(vinsertf32x4, mem_x),
      ("vinsertf64x2") => avx_insert!(vinsertf64x2, mem_x),
      ("vinserti32x4") => avx_insert!(vinserti32x4, mem_x),
      ("vinserti64x2") => avx_insert!(vinserti64x2, mem_x),
    ),
    ("vinsertf32x8", 4) | ("vinsertf64x4", 4) | ("vinserti32x8", 4) | ("vinserti64x4", 4) => simd!(
      ("vinsertf32x8") => avx_insert256!(vinsertf32x8, mem_y),
      ("vinsertf64x4") => avx_insert256!(vinsertf64x4, mem_y),
      ("vinserti32x8") => avx_insert256!(vinserti32x8, mem_y),
      ("vinserti64x4") => avx_insert256!(vinserti64x4, mem_y),
    ),

    // =================== AVX-512 4FMAPS/4VNNIW (mem-src3 forms) ===================
    ("v4fmaddps", 3) | ("v4fnmaddps", 3) | ("v4fmaddss", 3) | ("v4fnmaddss", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      match mnemonic.as_str() {
        "v4fmaddps" => {
          if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), mem_z(o2)) {
            a.v4fmaddps(d, s1, m)?;
            return Ok(());
          }
        }
        "v4fnmaddps" => {
          if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), mem_z(o2)) {
            a.v4fnmaddps(d, s1, m)?;
            return Ok(());
          }
        }
        "v4fmaddss" => {
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_d(o2)) {
            a.v4fmaddss(d, s1, m)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_d(o2)) {
            a.v4fnmaddss(d, s1, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    // =================== AVX-512 align/blend ===================
    ("valignd", 4) | ("valignq", 4) => simd!(
      ("valignd") => avx_3i!(valignd, mem_x, mem_y, mem_z),
      ("valignq") => avx_3i!(valignq, mem_x, mem_y, mem_z),
    ),
    ("vblendmps", 3) | ("vblendmpd", 3) | ("vpblendmb", 3) | ("vpblendmw", 3) | ("vpblendmd", 3) | ("vpblendmq", 3) => simd!(
      ("vblendmps") => avx_x3o!(vblendmps, mem_x, mem_y, mem_z),
      ("vblendmpd") => avx_x3o!(vblendmpd, mem_x, mem_y, mem_z),
      ("vpblendmb") => avx_x3o!(vpblendmb, mem_x, mem_y, mem_z),
      ("vpblendmw") => avx_x3o!(vpblendmw, mem_x, mem_y, mem_z),
      ("vpblendmd") => avx_x3o!(vpblendmd, mem_x, mem_y, mem_z),
      ("vpblendmq") => avx_x3o!(vpblendmq, mem_x, mem_y, mem_z),
    ),

    // =================== AVX-512 qword logical/mul/rotate ===================
    ("vpandq", 3) | ("vpandnq", 3) | ("vporq", 3) | ("vpxorq", 3) | ("vpmuldq", 3) | ("vpmullq", 3) | ("vprolvq", 3) | ("vprorvq", 3) | ("vpsravw", 3) | ("vpshldvd", 3) | ("vpshldvq", 3) | ("vpshldvw", 3) | ("vpshrdvd", 3) | ("vpshrdvq", 3) | ("vpshrdvw", 3) => simd!(
      ("vpandq") => avx_x3o!(vpandq, mem_x, mem_y, mem_z),
      ("vpandnq") => avx_x3o!(vpandnq, mem_x, mem_y, mem_z),
      ("vporq") => avx_x3o!(vporq, mem_x, mem_y, mem_z),
      ("vpxorq") => avx_x3o!(vpxorq, mem_x, mem_y, mem_z),
      ("vpmuldq") => avx_x3o!(vpmuldq, mem_x, mem_y, mem_z),
      ("vpmullq") => avx_x3o!(vpmullq, mem_x, mem_y, mem_z),
      ("vprolvq") => avx_x3o!(vprolvq, mem_x, mem_y, mem_z),
      ("vprorvq") => avx_x3o!(vprorvq, mem_x, mem_y, mem_z),
      ("vpsravw") => avx_x3o!(vpsravw, mem_x, mem_y, mem_z),
      ("vpshldvd") => avx_x3o!(vpshldvd, mem_x, mem_y, mem_z),
      ("vpshldvq") => avx_x3o!(vpshldvq, mem_x, mem_y, mem_z),
      ("vpshldvw") => avx_x3o!(vpshldvw, mem_x, mem_y, mem_z),
      ("vpshrdvd") => avx_x3o!(vpshrdvd, mem_x, mem_y, mem_z),
      ("vpshrdvq") => avx_x3o!(vpshrdvq, mem_x, mem_y, mem_z),
      ("vpshrdvw") => avx_x3o!(vpshrdvw, mem_x, mem_y, mem_z),
    ),
    ("vpabsq", 2) | ("vpexpandb", 2) | ("vpexpandw", 2) => simd!(
      ("vpabsq") => avx_x2!(vpabsq, mem_x, mem_y, mem_z),
      ("vpexpandb") => avx_x2!(vpexpandb, mem_x, mem_y, mem_z),
      ("vpexpandw") => avx_x2!(vpexpandw, mem_x, mem_y, mem_z),
    ),
    ("vpcompressb", 2) | ("vpcompressw", 2) => simd!(
      ("vpcompressb") => avx_compress!(vpcompressb, mem_x, mem_y, mem_z),
      ("vpcompressw") => avx_compress!(vpcompressw, mem_x, mem_y, mem_z),
    ),

    // =================== AVX-512 broadcasts ===================
    ("vbroadcastf32x2", 2) | ("vbroadcasti32x2", 2) => simd!(
      ("vbroadcastf32x2") => avx_bcast!(vbroadcastf32x2, yz, mem_a),
      ("vbroadcasti32x2") => avx_bcast!(vbroadcasti32x2, yz, mem_a),
    ),
    ("vbroadcastf32x4", 2) | ("vbroadcastf64x2", 2) | ("vbroadcasti32x4", 2) | ("vbroadcasti64x2", 2) => simd!(
      ("vbroadcastf32x4") => avx_bcast!(vbroadcastf32x4, yzm, mem_a),
      ("vbroadcastf64x2") => avx_bcast!(vbroadcastf64x2, yzm, mem_a),
      ("vbroadcasti32x4") => avx_bcast!(vbroadcasti32x4, yzm, mem_a),
      ("vbroadcasti64x2") => avx_bcast!(vbroadcasti64x2, yzm, mem_a),
    ),
    ("vbroadcastf32x8", 2) | ("vbroadcastf64x4", 2) | ("vbroadcasti32x8", 2) | ("vbroadcasti64x4", 2) => simd!(
      ("vbroadcastf32x8") => avx_bcast!(vbroadcastf32x8, zm, mem_a),
      ("vbroadcastf64x4") => avx_bcast!(vbroadcastf64x4, zm, mem_a),
      ("vbroadcasti32x8") => avx_bcast!(vbroadcasti32x8, zm, mem_a),
      ("vbroadcasti64x4") => avx_bcast!(vbroadcasti64x4, zm, mem_a),
    ),

    // =================== AVX-VNNI-INT16 (xmm/ymm only) ===================
    ("vpdpbsud", 3) | ("vpdpbsuds", 3) | ("vpdpbuud", 3) | ("vpdpbuuds", 3) | ("vpdpwsud", 3) | ("vpdpwsuds", 3) | ("vpdpwusd", 3) | ("vpdpwusds", 3) | ("vpdpwuud", 3) | ("vpdpwuuds", 3) => simd!(
      ("vpdpbsud") => avx_x3o_xy!(vpdpbsud, mem_x, mem_y),
      ("vpdpbsuds") => avx_x3o_xy!(vpdpbsuds, mem_x, mem_y),
      ("vpdpbuud") => avx_x3o_xy!(vpdpbuud, mem_x, mem_y),
      ("vpdpbuuds") => avx_x3o_xy!(vpdpbuuds, mem_x, mem_y),
      ("vpdpwsud") => avx_x3o_xy!(vpdpwsud, mem_x, mem_y),
      ("vpdpwsuds") => avx_x3o_xy!(vpdpwsuds, mem_x, mem_y),
      ("vpdpwusd") => avx_x3o_xy!(vpdpwusd, mem_x, mem_y),
      ("vpdpwusds") => avx_x3o_xy!(vpdpwusds, mem_x, mem_y),
      ("vpdpwuud") => avx_x3o_xy!(vpdpwuud, mem_x, mem_y),
      ("vpdpwuuds") => avx_x3o_xy!(vpdpwuuds, mem_x, mem_y),
    ),

    // =================== unsigned converts (pack) ===================
    ("vcvtps2uqq", 2) | ("vcvttps2qq", 2) | ("vcvtudq2pd", 2) => simd!(
      ("vcvtps2uqq") => avx_cvt_wide!(vcvtps2uqq, mem_a, mem_a, mem_a),
      ("vcvttps2qq") => avx_cvt_wide!(vcvttps2qq, mem_a, mem_a, mem_a),
      ("vcvtudq2pd") => avx_cvt_wide!(vcvtudq2pd, mem_a, mem_a, mem_a),
    ),
    ("vcvtuqq2pd", 2) | ("vcvtpd2uqq", 2) | ("vcvttpd2qq", 2) | ("vcvtps2udq", 2) | ("vcvttps2udq", 2) | ("vcvtudq2ps", 2) => simd!(
      ("vcvtuqq2pd") => avx_cvt_same!(vcvtuqq2pd, mem_a, mem_a, mem_a),
      ("vcvtpd2uqq") => avx_cvt_same!(vcvtpd2uqq, mem_a, mem_a, mem_a),
      ("vcvttpd2qq") => avx_cvt_same!(vcvttpd2qq, mem_a, mem_a, mem_a),
      ("vcvtps2udq") => avx_cvt_same!(vcvtps2udq, mem_a, mem_a, mem_a),
      ("vcvttps2udq") => avx_cvt_same!(vcvttps2udq, mem_a, mem_a, mem_a),
      ("vcvtudq2ps") => avx_cvt_same!(vcvtudq2ps, mem_a, mem_a, mem_a),
    ),
    ("vcvtuqq2ps", 2) | ("vcvtpd2udq", 2) | ("vcvttpd2udq", 2) => simd!(
      ("vcvtuqq2ps") => avx_cvt_narrow!(vcvtuqq2ps, mem_a, mem_a),
      ("vcvtpd2udq") => avx_cvt_narrow!(vcvtpd2udq, mem_a, mem_a),
      ("vcvttpd2udq") => avx_cvt_narrow!(vcvttpd2udq, mem_a, mem_a),
    ),

    // =================== unsigned converts (scalar) ===================
    ("vcvtsd2usi", 2) | ("vcvttsd2usi", 2) | ("vcvtss2usi", 2) | ("vcvttss2usi", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      match mnemonic.as_str() {
        "vcvtsd2usi" => {
          if let (Some(d), Some(s)) = (r32(o0), rx(o1)) {
            a.vcvtsd2usi(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(s)) = (r64(o0), rx(o1)) {
            a.vcvtsd2usi(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
            a.vcvtsd2usi(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
            a.vcvtsd2usi(d, m)?;
            return Ok(());
          }
        }
        "vcvttsd2usi" => {
          if let (Some(d), Some(s)) = (r32(o0), rx(o1)) {
            a.vcvttsd2usi(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(s)) = (r64(o0), rx(o1)) {
            a.vcvttsd2usi(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
            a.vcvttsd2usi(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
            a.vcvttsd2usi(d, m)?;
            return Ok(());
          }
        }
        "vcvtss2usi" => {
          if let (Some(d), Some(s)) = (r32(o0), rx(o1)) {
            a.vcvtss2usi(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(s)) = (r64(o0), rx(o1)) {
            a.vcvtss2usi(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
            a.vcvtss2usi(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
            a.vcvtss2usi(d, m)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(s)) = (r32(o0), rx(o1)) {
            a.vcvttss2usi(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(s)) = (r64(o0), rx(o1)) {
            a.vcvttss2usi(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
            a.vcvttss2usi(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
            a.vcvttss2usi(d, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    ("vcvtusi2sd", 3) | ("vcvtusi2ss", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      match mnemonic.as_str() {
        "vcvtusi2sd" => {
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), r32(o2)) {
            a.vcvtusi2sd(d, s1, s2)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), r64(o2)) {
            a.vcvtusi2sd(d, s1, s2)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_q(o2)) {
            a.vcvtusi2sd(d, s1, m)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_d(o2)) {
            a.vcvtusi2sd(d, s1, m)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), r32(o2)) {
            a.vcvtusi2ss(d, s1, s2)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), r64(o2)) {
            a.vcvtusi2ss(d, s1, s2)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_q(o2)) {
            a.vcvtusi2ss(d, s1, m)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_d(o2)) {
            a.vcvtusi2ss(d, s1, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    // =================== sign/zero extend loads ===================
    ("vpmovsxbq", 2) | ("vpmovsxwq", 2) | ("vpmovzxbq", 2) | ("vpmovzxwq", 2) => simd!(
      ("vpmovsxbq") => avx_pmov!(vpmovsxbq, rx),
      ("vpmovsxwq") => avx_pmov!(vpmovsxwq, rx),
      ("vpmovzxbq") => avx_pmov!(vpmovzxbq, rx),
      ("vpmovzxwq") => avx_pmov!(vpmovzxwq, rx),
    ),

    // =================== vpsraq (variable + imm) ===================
    ("vpsraq", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(c)) = (rx(o0), rx(o1), rx(o2)) {
        a.vpsraq(d, s, c)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(c)) = (rx(o0), rx(o1), mem_a(o2)) {
        a.vpsraq(d, s, c)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(c)) = (ry(o0), ry(o1), rx(o2)) {
        a.vpsraq(d, s, c)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(c)) = (ry(o0), ry(o1), mem_a(o2)) {
        a.vpsraq(d, s, c)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(c)) = (rz(o0), rz(o1), rx(o2)) {
        a.vpsraq(d, s, c)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(c)) = (rz(o0), rz(o1), mem_a(o2)) {
        a.vpsraq(d, s, c)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.vpsraq(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rx(o0), mem_x(o1), imm_u8(o2)) {
        a.vpsraq(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (ry(o0), ry(o1), imm_u8(o2)) {
        a.vpsraq(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (ry(o0), mem_y(o1), imm_u8(o2)) {
        a.vpsraq(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rz(o0), rz(o1), imm_u8(o2)) {
        a.vpsraq(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rz(o0), mem_z(o1), imm_u8(o2)) {
        a.vpsraq(d, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid vpsraq operands: {}", operands.join(", ")).into())
    }

    // =================== gather/scatter prefetch (EVEX, 1-op mem) ===================
    ("vgatherpf0dps", 1) | ("vgatherpf0dpd", 1) | ("vgatherpf0qps", 1) | ("vgatherpf0qpd", 1) | ("vgatherpf1dps", 1) | ("vgatherpf1dpd", 1) | ("vgatherpf1qps", 1) | ("vgatherpf1qpd", 1) | ("vscatterpf0dps", 1) | ("vscatterpf0dpd", 1) | ("vscatterpf0qps", 1) | ("vscatterpf0qpd", 1) | ("vscatterpf1dps", 1) | ("vscatterpf1dpd", 1) | ("vscatterpf1qps", 1) | ("vscatterpf1qpd", 1) => {
      let o0 = &operands[0];
      if let Some(m) = mem_a(o0) {
        match mnemonic.as_str() {
          "vgatherpf0dps" => a.vgatherpf0dps(m)?,
          "vgatherpf0dpd" => a.vgatherpf0dpd(m)?,
          "vgatherpf0qps" => a.vgatherpf0qps(m)?,
          "vgatherpf0qpd" => a.vgatherpf0qpd(m)?,
          "vgatherpf1dps" => a.vgatherpf1dps(m)?,
          "vgatherpf1dpd" => a.vgatherpf1dpd(m)?,
          "vgatherpf1qps" => a.vgatherpf1qps(m)?,
          "vgatherpf1qpd" => a.vgatherpf1qpd(m)?,
          "vscatterpf0dps" => a.vscatterpf0dps(m)?,
          "vscatterpf0dpd" => a.vscatterpf0dpd(m)?,
          "vscatterpf0qps" => a.vscatterpf0qps(m)?,
          "vscatterpf0qpd" => a.vscatterpf0qpd(m)?,
          "vscatterpf1dps" => a.vscatterpf1dps(m)?,
          "vscatterpf1dpd" => a.vscatterpf1dpd(m)?,
          "vscatterpf1qps" => a.vscatterpf1qps(m)?,
          _ => a.vscatterpf1qpd(m)?,
        }
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    // =================== VERR/VERW ===================
    ("verr", 1) | ("verw", 1) => {
      let o0 = &operands[0];
      match mnemonic.as_str() {
        "verr" => {
          if let Some(s) = r16(o0) {
            a.verr(s)?;
            return Ok(());
          }
          if let Some(s) = r32(o0) {
            a.verr(s)?;
            return Ok(());
          }
          if let Some(s) = r64(o0) {
            a.verr(s)?;
            return Ok(());
          }
          if let Some(m) = mem_a(o0) {
            a.verr(m)?;
            return Ok(());
          }
        }
        _ => {
          if let Some(s) = r16(o0) {
            a.verw(s)?;
            return Ok(());
          }
          if let Some(s) = r32(o0) {
            a.verw(s)?;
            return Ok(());
          }
          if let Some(s) = r64(o0) {
            a.verw(s)?;
            return Ok(());
          }
          if let Some(m) = mem_a(o0) {
            a.verw(m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    // =================== VMX/SVM virtual machine ===================
    ("vmcall", 0) | ("vmfunc", 0) | ("vmgexit", 0) | ("vmlaunch", 0) | ("vmresume", 0) | ("vmmcall", 0) | ("vmrun", 0) | ("vmload", 0) | ("vmsave", 0) | ("vmxoff", 0) => {
      match mnemonic.as_str() {
        "vmcall" => a.vmcall()?,
        "vmfunc" => a.vmfunc()?,
        "vmgexit" => a.vmgexit()?,
        "vmlaunch" => a.vmlaunch()?,
        "vmresume" => a.vmresume()?,
        "vmmcall" => a.vmmcall()?,
        "vmrun" => a.vmrun()?,
        "vmload" => a.vmload()?,
        "vmsave" => a.vmsave()?,
        _ => a.vmxoff()?,
      }
      Ok(())
    }
    ("vmclear", 1) | ("vmxon", 1) | ("vmptrld", 1) | ("vmptrst", 1) => {
      let o0 = &operands[0];
      if let Some(m) = mem_a(o0) {
        match mnemonic.as_str() {
          "vmclear" => a.vmclear(m)?,
          "vmxon" => a.vmxon(m)?,
          "vmptrld" => a.vmptrld(m)?,
          _ => a.vmptrst(m)?,
        }
        return Ok(());
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }
    ("vmread", 2) | ("vmwrite", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      match mnemonic.as_str() {
        "vmread" => {
          if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
            a.vmread(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
            a.vmread(d, s)?;
            return Ok(());
          }
          if let (Some(m), Some(s)) = (mem_a(o0), r32(o1)) {
            a.vmread(m, s)?;
            return Ok(());
          }
          if let (Some(m), Some(s)) = (mem_a(o0), r64(o1)) {
            a.vmread(m, s)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
            a.vmwrite(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
            a.vmwrite(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
            a.vmwrite(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
            a.vmwrite(d, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    // =================== SHA512 / SM3 / SM4 ===================
    ("vsha512msg1", 2) | ("vsha512msg2", 2) | ("vsha512rnds2", 3) | ("vsm3msg1", 3) | ("vsm3msg2", 3) | ("vsm3rnds2", 4) | ("vsm4key4", 3) | ("vsm4rnds4", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      match mnemonic.as_str() {
        "vsha512msg1" => {
          if let (Some(d), Some(s)) = (ry(o0), rx(o1)) {
            a.vsha512msg1(d, s)?;
            return Ok(());
          }
        }
        "vsha512msg2" => {
          if let (Some(d), Some(s)) = (ry(o0), ry(o1)) {
            a.vsha512msg2(d, s)?;
            return Ok(());
          }
        }
        "vsha512rnds2" => {
          let o2 = &operands[2];
          if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), rx(o2)) {
            a.vsha512rnds2(d, s1, s2)?;
            return Ok(());
          }
        }
        "vsm3msg1" => {
          let o2 = &operands[2];
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
            a.vsm3msg1(d, s1, s2)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_a(o2)) {
            a.vsm3msg1(d, s1, m)?;
            return Ok(());
          }
        }
        "vsm3msg2" => {
          let o2 = &operands[2];
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
            a.vsm3msg2(d, s1, s2)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_a(o2)) {
            a.vsm3msg2(d, s1, m)?;
            return Ok(());
          }
        }
        "vsm3rnds2" => {
          let o2 = &operands[2];
          let o3 = &operands[3];
          if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), rx(o2), imm_u8(o3)) {
            a.vsm3rnds2(d, s1, s2, i as i32)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), mem_a(o2), imm_u8(o3)) {
            a.vsm3rnds2(d, s1, m, i as i32)?;
            return Ok(());
          }
        }
        "vsm4key4" => {
          let o2 = &operands[2];
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
            a.vsm4key4(d, s1, s2)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_x(o2)) {
            a.vsm4key4(d, s1, m)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) {
            a.vsm4key4(d, s1, s2)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), mem_y(o2)) {
            a.vsm4key4(d, s1, m)?;
            return Ok(());
          }
        }
        _ => {
          let o2 = &operands[2];
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
            a.vsm4rnds4(d, s1, s2)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_x(o2)) {
            a.vsm4rnds4(d, s1, m)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) {
            a.vsm4rnds4(d, s1, s2)?;
            return Ok(());
          }
          if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), mem_y(o2)) {
            a.vsm4rnds4(d, s1, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    // =================== VRANGE/VREDUCE ===================
    ("vrangeps", 4) | ("vrangepd", 4) => simd!(
      ("vrangeps") => avx_3i!(vrangeps, mem_x, mem_y, mem_z),
      ("vrangepd") => avx_3i!(vrangepd, mem_x, mem_y, mem_z),
    ),
    ("vrangess", 4) | ("vrangesd", 4) => simd!(
      ("vrangess") => avx_sc3i!(vrangess, mem_d),
      ("vrangesd") => avx_sc3i!(vrangesd, mem_q),
    ),
    ("vreduceps", 3) | ("vreducepd", 3) => simd!(
      ("vreduceps") => avx_2i!(vreduceps, mem_x, mem_y, mem_z),
      ("vreducepd") => avx_2i!(vreducepd, mem_x, mem_y, mem_z),
    ),
    ("vreducess", 4) | ("vreducesd", 4) => simd!(
      ("vreducess") => avx_sc3i!(vreducess, mem_d),
      ("vreducesd") => avx_sc3i!(vreducesd, mem_q),
    ),
    ("vcvttpd2uqq", 2) => avx_cvt_same!(vcvttpd2uqq, mem_a, mem_a, mem_a),
    ("vcvttps2uqq", 2) => avx_cvt_wide!(vcvttps2uqq, mem_a, mem_a, mem_a),

    // =================== 4VNNIW (vp4dpwssd) ===================
    ("vp4dpwssd", 3) | ("vp4dpwssds", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      match mnemonic.as_str() {
        "vp4dpwssd" => {
          if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), mem_x(o2)) {
            a.vp4dpwssd(d, s1, m)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), mem_x(o2)) {
            a.vp4dpwssds(d, s1, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    // =================== FMA4 ===================
    ("vfmaddps", 4) | ("vfmaddpd", 4) | ("vfmaddsubps", 4) | ("vfmaddsubpd", 4) | ("vfmsubaddps", 4) | ("vfmsubaddpd", 4) | ("vfmsubps", 4) | ("vfmsubpd", 4) | ("vfnmaddps", 4) | ("vfnmaddpd", 4) | ("vfnmsubps", 4) | ("vfnmsubpd", 4) => simd!(
      ("vfmaddps") => avx_fma4!(vfmaddps, mem_x, mem_y),
      ("vfmaddpd") => avx_fma4!(vfmaddpd, mem_x, mem_y),
      ("vfmaddsubps") => avx_fma4!(vfmaddsubps, mem_x, mem_y),
      ("vfmaddsubpd") => avx_fma4!(vfmaddsubpd, mem_x, mem_y),
      ("vfmsubaddps") => avx_fma4!(vfmsubaddps, mem_x, mem_y),
      ("vfmsubaddpd") => avx_fma4!(vfmsubaddpd, mem_x, mem_y),
      ("vfmsubps") => avx_fma4!(vfmsubps, mem_x, mem_y),
      ("vfmsubpd") => avx_fma4!(vfmsubpd, mem_x, mem_y),
      ("vfnmaddps") => avx_fma4!(vfnmaddps, mem_x, mem_y),
      ("vfnmaddpd") => avx_fma4!(vfnmaddpd, mem_x, mem_y),
      ("vfnmsubps") => avx_fma4!(vfnmsubps, mem_x, mem_y),
      ("vfnmsubpd") => avx_fma4!(vfnmsubpd, mem_x, mem_y),
    ),
    ("vfmaddss", 4) | ("vfmaddsd", 4) | ("vfmsubss", 4) | ("vfmsubsd", 4) | ("vfnmaddss", 4) | ("vfnmaddsd", 4) | ("vfnmsubss", 4) | ("vfnmsubsd", 4) => simd!(
      ("vfmaddss") => avx_fma4s!(vfmaddss, mem_d),
      ("vfmaddsd") => avx_fma4s!(vfmaddsd, mem_q),
      ("vfmsubss") => avx_fma4s!(vfmsubss, mem_d),
      ("vfmsubsd") => avx_fma4s!(vfmsubsd, mem_q),
      ("vfnmaddss") => avx_fma4s!(vfnmaddss, mem_d),
      ("vfnmaddsd") => avx_fma4s!(vfnmaddsd, mem_q),
      ("vfnmsubss") => avx_fma4s!(vfnmsubss, mem_d),
      ("vfnmsubsd") => avx_fma4s!(vfnmsubsd, mem_q),
    ),

    ("vaddph", 3)
    | ("vsubph", 3)
    | ("vmulph", 3)
    | ("vdivph", 3)
    | ("vmaxph", 3)
    | ("vminph", 3)
    | ("vscalefph", 3)
    | ("vfmaddcph", 3)
    | ("vfmulcph", 3)
    | ("vfcmaddcph", 3)
    | ("vfcmulcph", 3)
    | ("vfmadd132ph", 3)
    | ("vfmadd213ph", 3)
    | ("vfmadd231ph", 3)
    | ("vfmsub132ph", 3)
    | ("vfmsub213ph", 3)
    | ("vfmsub231ph", 3)
    | ("vfnmadd132ph", 3)
    | ("vfnmadd213ph", 3)
    | ("vfnmadd231ph", 3)
    | ("vfnmsub132ph", 3)
    | ("vfnmsub213ph", 3)
    | ("vfnmsub231ph", 3)
    | ("vfmaddsub132ph", 3)
    | ("vfmaddsub213ph", 3)
    | ("vfmaddsub231ph", 3)
    | ("vfmsubadd132ph", 3)
    | ("vfmsubadd213ph", 3)
    | ("vfmsubadd231ph", 3) => simd!(
      ("vaddph") => avx_x3o!(vaddph, mem_x, mem_y, mem_z),
      ("vsubph") => avx_x3o!(vsubph, mem_x, mem_y, mem_z),
      ("vmulph") => avx_x3o!(vmulph, mem_x, mem_y, mem_z),
      ("vdivph") => avx_x3o!(vdivph, mem_x, mem_y, mem_z),
      ("vmaxph") => avx_x3o!(vmaxph, mem_x, mem_y, mem_z),
      ("vminph") => avx_x3o!(vminph, mem_x, mem_y, mem_z),
      ("vscalefph") => avx_x3o!(vscalefph, mem_x, mem_y, mem_z),
      ("vfmaddcph") => avx_x3o!(vfmaddcph, mem_x, mem_y, mem_z),
      ("vfmulcph") => avx_x3o!(vfmulcph, mem_x, mem_y, mem_z),
      ("vfcmaddcph") => avx_x3o!(vfcmaddcph, mem_x, mem_y, mem_z),
      ("vfcmulcph") => avx_x3o!(vfcmulcph, mem_x, mem_y, mem_z),
      ("vfmadd132ph") => avx_x3o!(vfmadd132ph, mem_x, mem_y, mem_z),
      ("vfmadd213ph") => avx_x3o!(vfmadd213ph, mem_x, mem_y, mem_z),
      ("vfmadd231ph") => avx_x3o!(vfmadd231ph, mem_x, mem_y, mem_z),
      ("vfmsub132ph") => avx_x3o!(vfmsub132ph, mem_x, mem_y, mem_z),
      ("vfmsub213ph") => avx_x3o!(vfmsub213ph, mem_x, mem_y, mem_z),
      ("vfmsub231ph") => avx_x3o!(vfmsub231ph, mem_x, mem_y, mem_z),
      ("vfnmadd132ph") => avx_x3o!(vfnmadd132ph, mem_x, mem_y, mem_z),
      ("vfnmadd213ph") => avx_x3o!(vfnmadd213ph, mem_x, mem_y, mem_z),
      ("vfnmadd231ph") => avx_x3o!(vfnmadd231ph, mem_x, mem_y, mem_z),
      ("vfnmsub132ph") => avx_x3o!(vfnmsub132ph, mem_x, mem_y, mem_z),
      ("vfnmsub213ph") => avx_x3o!(vfnmsub213ph, mem_x, mem_y, mem_z),
      ("vfnmsub231ph") => avx_x3o!(vfnmsub231ph, mem_x, mem_y, mem_z),
      ("vfmaddsub132ph") => avx_x3o!(vfmaddsub132ph, mem_x, mem_y, mem_z),
      ("vfmaddsub213ph") => avx_x3o!(vfmaddsub213ph, mem_x, mem_y, mem_z),
      ("vfmaddsub231ph") => avx_x3o!(vfmaddsub231ph, mem_x, mem_y, mem_z),
      ("vfmsubadd132ph") => avx_x3o!(vfmsubadd132ph, mem_x, mem_y, mem_z),
      ("vfmsubadd213ph") => avx_x3o!(vfmsubadd213ph, mem_x, mem_y, mem_z),
      ("vfmsubadd231ph") => avx_x3o!(vfmsubadd231ph, mem_x, mem_y, mem_z),
    ),
    ("vsqrtph", 2) | ("vrcpph", 2) | ("vrsqrtph", 2) | ("vgetexpph", 2) => simd!(
      ("vsqrtph") => avx_x2!(vsqrtph, mem_x, mem_y, mem_z),
      ("vrcpph") => avx_x2!(vrcpph, mem_x, mem_y, mem_z),
      ("vrsqrtph") => avx_x2!(vrsqrtph, mem_x, mem_y, mem_z),
      ("vgetexpph") => avx_x2!(vgetexpph, mem_x, mem_y, mem_z),
    ),
    ("vgetmantph", 3) | ("vreduceph", 3) | ("vrndscaleph", 3) => simd!(
      ("vgetmantph") => avx_2i!(vgetmantph, mem_x, mem_y, mem_z),
      ("vreduceph") => avx_2i!(vreduceph, mem_x, mem_y, mem_z),
      ("vrndscaleph") => avx_2i!(vrndscaleph, mem_x, mem_y, mem_z),
    ),
    ("vfpclassph", 3) => simd!(
      ("vfpclassph") => avx_2ik!(vfpclassph, mem_x, mem_y, mem_z),
    ),
    ("vcmpph", 4) => simd!(
      ("vcmpph") => avx_3ik!(vcmpph, mem_x, mem_y, mem_z),
    ),
    ("vaddsh", 3)
    | ("vsubsh", 3)
    | ("vmulsh", 3)
    | ("vdivsh", 3)
    | ("vmaxsh", 3)
    | ("vminsh", 3)
    | ("vsqrtsh", 3)
    | ("vrcpsh", 3)
    | ("vrsqrtsh", 3)
    | ("vgetexpsh", 3)
    | ("vscalefsh", 3)
    | ("vfmaddcsh", 3)
    | ("vfmulcsh", 3)
    | ("vfcmaddcsh", 3)
    | ("vfcmulcsh", 3)
    | ("vfmadd132sh", 3)
    | ("vfmadd213sh", 3)
    | ("vfmadd231sh", 3)
    | ("vfmsub132sh", 3)
    | ("vfmsub213sh", 3)
    | ("vfmsub231sh", 3)
    | ("vfnmadd132sh", 3)
    | ("vfnmadd213sh", 3)
    | ("vfnmadd231sh", 3)
    | ("vfnmsub132sh", 3)
    | ("vfnmsub213sh", 3)
    | ("vfnmsub231sh", 3) => simd!(
      ("vaddsh") => avx_sc3o!(vaddsh, mem_w),
      ("vsubsh") => avx_sc3o!(vsubsh, mem_d),
      ("vmulsh") => avx_sc3o!(vmulsh, mem_d),
      ("vdivsh") => avx_sc3o!(vdivsh, mem_d),
      ("vmaxsh") => avx_sc3o!(vmaxsh, mem_d),
      ("vminsh") => avx_sc3o!(vminsh, mem_d),
      ("vsqrtsh") => avx_sc3o!(vsqrtsh, mem_d),
      ("vrcpsh") => avx_sc3o!(vrcpsh, mem_d),
      ("vrsqrtsh") => avx_sc3o!(vrsqrtsh, mem_d),
      ("vgetexpsh") => avx_sc3o!(vgetexpsh, mem_d),
      ("vscalefsh") => avx_sc3o!(vscalefsh, mem_d),
      ("vfmaddcsh") => avx_sc3o!(vfmaddcsh, mem_d),
      ("vfmulcsh") => avx_sc3o!(vfmulcsh, mem_d),
      ("vfcmaddcsh") => avx_sc3o!(vfcmaddcsh, mem_d),
      ("vfcmulcsh") => avx_sc3o!(vfcmulcsh, mem_d),
      ("vfmadd132sh") => avx_sc3o!(vfmadd132sh, mem_d),
      ("vfmadd213sh") => avx_sc3o!(vfmadd213sh, mem_d),
      ("vfmadd231sh") => avx_sc3o!(vfmadd231sh, mem_d),
      ("vfmsub132sh") => avx_sc3o!(vfmsub132sh, mem_d),
      ("vfmsub213sh") => avx_sc3o!(vfmsub213sh, mem_d),
      ("vfmsub231sh") => avx_sc3o!(vfmsub231sh, mem_d),
      ("vfnmadd132sh") => avx_sc3o!(vfnmadd132sh, mem_d),
      ("vfnmadd213sh") => avx_sc3o!(vfnmadd213sh, mem_d),
      ("vfnmadd231sh") => avx_sc3o!(vfnmadd231sh, mem_d),
      ("vfnmsub132sh") => avx_sc3o!(vfnmsub132sh, mem_d),
      ("vfnmsub213sh") => avx_sc3o!(vfnmsub213sh, mem_d),
      ("vfnmsub231sh") => avx_sc3o!(vfnmsub231sh, mem_d),
    ),
    ("vgetmantsh", 4) | ("vreducesh", 4) | ("vrndscalesh", 4) => simd!(
      ("vgetmantsh") => avx_sc3i!(vgetmantsh, mem_d),
      ("vreducesh") => avx_sc3i!(vreducesh, mem_d),
      ("vrndscalesh") => avx_sc3i!(vrndscalesh, mem_d),
    ),
    ("vcmpsh", 4) => simd!(
      ("vcmpsh") => avx_sc3ko!(vcmpsh, mem_d),
    ),
    ("vcomish", 2) | ("vucomish", 2) => simd!(
      ("vcomish") => avx_sc2!(vcomish, mem_w),
      ("vucomish") => avx_sc2!(vucomish, mem_w),
    ),
    ("vfpclasssh", 3) => simd!(
      ("vfpclasssh") => avx_sc2k!(vfpclasssh, mem_w),
    ),
    ("vmovsh", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
        a.vmovsh(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), rx(o1)) {
        a.vmovsh(m, s)?;
        return Ok(());
      }
      Err(format!("invalid vmovsh operands: {}, {}", o0, o1).into())
    }
    ("vmovsh", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.vmovsh_3(d, s1, s2)?;
        return Ok(());
      }
      Err(format!("invalid vmovsh operands: {}", operands.join(", ")).into())
    }
    ("vcvtph2ps", 2) | ("vcvtph2psx", 2) | ("vcvtph2dq", 2) | ("vcvtph2udq", 2) | ("vcvttph2dq", 2) | ("vcvttph2udq", 2) => simd!(
      ("vcvtph2ps") => cvt_zy!(vcvtph2ps, mem_a, mem_a, mem_a),
      ("vcvtph2psx") => cvt_zy!(vcvtph2psx, mem_a, mem_a, mem_a),
      ("vcvtph2dq") => cvt_zy!(vcvtph2dq, mem_a, mem_a, mem_a),
      ("vcvtph2udq") => cvt_zy!(vcvtph2udq, mem_a, mem_a, mem_a),
      ("vcvttph2dq") => cvt_zy!(vcvttph2dq, mem_a, mem_a, mem_a),
      ("vcvttph2udq") => cvt_zy!(vcvttph2udq, mem_a, mem_a, mem_a),
    ),
    ("vcvtph2pd", 2) | ("vcvtph2qq", 2) | ("vcvtph2uqq", 2) | ("vcvttph2qq", 2) | ("vcvttph2uqq", 2) => simd!(
      ("vcvtph2pd") => cvt_zx!(vcvtph2pd, mem_a, mem_a, mem_a),
      ("vcvtph2qq") => cvt_zx!(vcvtph2qq, mem_a, mem_a, mem_a),
      ("vcvtph2uqq") => cvt_zx!(vcvtph2uqq, mem_a, mem_a, mem_a),
      ("vcvttph2qq") => cvt_zx!(vcvttph2qq, mem_a, mem_a, mem_a),
      ("vcvttph2uqq") => cvt_zx!(vcvttph2uqq, mem_a, mem_a, mem_a),
    ),
    ("vcvtph2w", 2) | ("vcvtph2uw", 2) | ("vcvttph2w", 2) | ("vcvttph2uw", 2) | ("vcvtw2ph", 2) | ("vcvtuw2ph", 2) => simd!(
      ("vcvtph2w") => avx_x2!(vcvtph2w, mem_x, mem_y, mem_z),
      ("vcvtph2uw") => avx_x2!(vcvtph2uw, mem_x, mem_y, mem_z),
      ("vcvttph2w") => avx_x2!(vcvttph2w, mem_x, mem_y, mem_z),
      ("vcvttph2uw") => avx_x2!(vcvttph2uw, mem_x, mem_y, mem_z),
      ("vcvtw2ph") => avx_x2!(vcvtw2ph, mem_x, mem_y, mem_z),
      ("vcvtuw2ph") => avx_x2!(vcvtuw2ph, mem_x, mem_y, mem_z),
    ),
    ("vcvtps2phx", 2) | ("vcvtdq2ph", 2) | ("vcvtudq2ph", 2) => simd!(
      ("vcvtps2phx") => cvt_narrow!(vcvtps2phx, mem_a, mem_a, mem_a),
      ("vcvtdq2ph") => cvt_narrow!(vcvtdq2ph, mem_a, mem_a, mem_a),
      ("vcvtudq2ph") => cvt_narrow!(vcvtudq2ph, mem_a, mem_a, mem_a),
    ),
    ("vcvtqq2ph", 2) | ("vcvtuqq2ph", 2) | ("vcvtpd2ph", 2) => simd!(
      ("vcvtqq2ph") => cvt_xonly!(vcvtqq2ph, mem_a),
      ("vcvtuqq2ph") => cvt_xonly!(vcvtuqq2ph, mem_a),
      ("vcvtpd2ph") => cvt_xonly!(vcvtpd2ph, mem_a),
    ),
    ("vcvtpd2phx", 2) | ("vcvtpd2phy", 2) | ("vcvtpd2phz", 2) | ("vcvtqq2phx", 2) | ("vcvtqq2phy", 2) | ("vcvtqq2phz", 2) | ("vcvtuqq2phx", 2) | ("vcvtuqq2phy", 2) | ("vcvtuqq2phz", 2) | ("vcvtdq2phx", 2) | ("vcvtdq2phy", 2) | ("vcvtudq2phx", 2) | ("vcvtudq2phy", 2) | ("vcvtps2phxx", 2) | ("vcvtps2phxy", 2) => simd!(
      ("vcvtpd2phx") => cvt_xm!(vcvtpd2phx),
      ("vcvtpd2phy") => cvt_xm!(vcvtpd2phy),
      ("vcvtpd2phz") => cvt_xm!(vcvtpd2phz),
      ("vcvtqq2phx") => cvt_xm!(vcvtqq2phx),
      ("vcvtqq2phy") => cvt_xm!(vcvtqq2phy),
      ("vcvtqq2phz") => cvt_xm!(vcvtqq2phz),
      ("vcvtuqq2phx") => cvt_xm!(vcvtuqq2phx),
      ("vcvtuqq2phy") => cvt_xm!(vcvtuqq2phy),
      ("vcvtuqq2phz") => cvt_xm!(vcvtuqq2phz),
      ("vcvtdq2phx") => cvt_xm!(vcvtdq2phx),
      ("vcvtdq2phy") => cvt_xm!(vcvtdq2phy),
      ("vcvtudq2phx") => cvt_xm!(vcvtudq2phx),
      ("vcvtudq2phy") => cvt_xm!(vcvtudq2phy),
      ("vcvtps2phxx") => cvt_xm!(vcvtps2phxx),
      ("vcvtps2phxy") => cvt_xm!(vcvtps2phxy),
    ),
    ("vcvtps2ph", 3) => cvt_ps2ph!(vcvtps2ph),
    ("vcvtsh2sd", 3) | ("vcvtsh2ss", 3) | ("vcvtss2sh", 3) | ("vcvtsd2sh", 3) => simd!(
      ("vcvtsh2sd") => avx_sc3o!(vcvtsh2sd, mem_q),
      ("vcvtsh2ss") => avx_sc3o!(vcvtsh2ss, mem_d),
      ("vcvtss2sh") => avx_sc3o!(vcvtss2sh, mem_d),
      ("vcvtsd2sh") => avx_sc3o!(vcvtsd2sh, mem_q),
    ),
    ("vcvtsh2si", 2) | ("vcvttsh2si", 2) | ("vcvtsh2usi", 2) | ("vcvttsh2usi", 2) => simd!(
      ("vcvtsh2si") => sc2si!(vcvtsh2si),
      ("vcvttsh2si") => sc2si!(vcvttsh2si),
      ("vcvtsh2usi") => sc2si!(vcvtsh2usi),
      ("vcvttsh2usi") => sc2si!(vcvttsh2usi),
    ),
    ("vcvtsi2sh", 3) | ("vcvtusi2sh", 3) => simd!(
      ("vcvtsi2sh") => si2sh!(vcvtsi2sh),
      ("vcvtusi2sh") => si2sh!(vcvtusi2sh),
    ),
    ("vcvtneoph2ps", 2) | ("vcvtneeph2ps", 2) | ("vbcstnesh2ps", 2) => simd!(
      ("vcvtneoph2ps") => cvt_ph2ps_mem!(vcvtneoph2ps),
      ("vcvtneeph2ps") => cvt_ph2ps_mem!(vcvtneeph2ps),
      ("vbcstnesh2ps") => cvt_ph2ps_mem!(vbcstnesh2ps),
    ),
    ("vcmpeq_osph", 3)
    | ("vcmpeqph", 3)
    | ("vcmpeq_uqph", 3)
    | ("vcmpeq_usph", 3)
    | ("vcmpfalse_osph", 3)
    | ("vcmpfalseph", 3)
    | ("vcmpge_oqph", 3)
    | ("vcmpgeph", 3)
    | ("vcmpgt_oqph", 3)
    | ("vcmpgtph", 3)
    | ("vcmple_oqph", 3)
    | ("vcmpleph", 3)
    | ("vcmplt_oqph", 3)
    | ("vcmpltph", 3)
    | ("vcmpneq_oqph", 3)
    | ("vcmpneq_osph", 3)
    | ("vcmpneqph", 3)
    | ("vcmpneq_usph", 3)
    | ("vcmpngeph", 3)
    | ("vcmpnge_uqph", 3)
    | ("vcmpngtph", 3)
    | ("vcmpngt_uqph", 3)
    | ("vcmpnleph", 3)
    | ("vcmpnle_uqph", 3)
    | ("vcmpnltph", 3)
    | ("vcmpnlt_uqph", 3)
    | ("vcmpordph", 3)
    | ("vcmpord_sph", 3)
    | ("vcmptrueph", 3)
    | ("vcmptrue_usph", 3)
    | ("vcmpunordph", 3)
    | ("vcmpunord_sph", 3) => simd!(
      ("vcmpeq_osph") => avx_k3xyz!(vcmpeq_osph, mem_x, mem_y, mem_z),
      ("vcmpeqph") => avx_k3xyz!(vcmpeqph, mem_x, mem_y, mem_z),
      ("vcmpeq_uqph") => avx_k3xyz!(vcmpeq_uqph, mem_x, mem_y, mem_z),
      ("vcmpeq_usph") => avx_k3xyz!(vcmpeq_usph, mem_x, mem_y, mem_z),
      ("vcmpfalse_osph") => avx_k3xyz!(vcmpfalse_osph, mem_x, mem_y, mem_z),
      ("vcmpfalseph") => avx_k3xyz!(vcmpfalseph, mem_x, mem_y, mem_z),
      ("vcmpge_oqph") => avx_k3xyz!(vcmpge_oqph, mem_x, mem_y, mem_z),
      ("vcmpgeph") => avx_k3xyz!(vcmpgeph, mem_x, mem_y, mem_z),
      ("vcmpgt_oqph") => avx_k3xyz!(vcmpgt_oqph, mem_x, mem_y, mem_z),
      ("vcmpgtph") => avx_k3xyz!(vcmpgtph, mem_x, mem_y, mem_z),
      ("vcmple_oqph") => avx_k3xyz!(vcmple_oqph, mem_x, mem_y, mem_z),
      ("vcmpleph") => avx_k3xyz!(vcmpleph, mem_x, mem_y, mem_z),
      ("vcmplt_oqph") => avx_k3xyz!(vcmplt_oqph, mem_x, mem_y, mem_z),
      ("vcmpltph") => avx_k3xyz!(vcmpltph, mem_x, mem_y, mem_z),
      ("vcmpneq_oqph") => avx_k3xyz!(vcmpneq_oqph, mem_x, mem_y, mem_z),
      ("vcmpneq_osph") => avx_k3xyz!(vcmpneq_osph, mem_x, mem_y, mem_z),
      ("vcmpneqph") => avx_k3xyz!(vcmpneqph, mem_x, mem_y, mem_z),
      ("vcmpneq_usph") => avx_k3xyz!(vcmpneq_usph, mem_x, mem_y, mem_z),
      ("vcmpngeph") => avx_k3xyz!(vcmpngeph, mem_x, mem_y, mem_z),
      ("vcmpnge_uqph") => avx_k3xyz!(vcmpnge_uqph, mem_x, mem_y, mem_z),
      ("vcmpngtph") => avx_k3xyz!(vcmpngtph, mem_x, mem_y, mem_z),
      ("vcmpngt_uqph") => avx_k3xyz!(vcmpngt_uqph, mem_x, mem_y, mem_z),
      ("vcmpnleph") => avx_k3xyz!(vcmpnleph, mem_x, mem_y, mem_z),
      ("vcmpnle_uqph") => avx_k3xyz!(vcmpnle_uqph, mem_x, mem_y, mem_z),
      ("vcmpnltph") => avx_k3xyz!(vcmpnltph, mem_x, mem_y, mem_z),
      ("vcmpnlt_uqph") => avx_k3xyz!(vcmpnlt_uqph, mem_x, mem_y, mem_z),
      ("vcmpordph") => avx_k3xyz!(vcmpordph, mem_x, mem_y, mem_z),
      ("vcmpord_sph") => avx_k3xyz!(vcmpord_sph, mem_x, mem_y, mem_z),
      ("vcmptrueph") => avx_k3xyz!(vcmptrueph, mem_x, mem_y, mem_z),
      ("vcmptrue_usph") => avx_k3xyz!(vcmptrue_usph, mem_x, mem_y, mem_z),
      ("vcmpunordph") => avx_k3xyz!(vcmpunordph, mem_x, mem_y, mem_z),
      ("vcmpunord_sph") => avx_k3xyz!(vcmpunord_sph, mem_x, mem_y, mem_z),
    ),
    ("vcmpeq_ossh", 3)
    | ("vcmpeqsh", 3)
    | ("vcmpeq_uqsh", 3)
    | ("vcmpeq_ussh", 3)
    | ("vcmpfalse_ossh", 3)
    | ("vcmpfalsesh", 3)
    | ("vcmpge_oqsh", 3)
    | ("vcmpgesh", 3)
    | ("vcmpgt_oqsh", 3)
    | ("vcmpgtsh", 3)
    | ("vcmple_oqsh", 3)
    | ("vcmplesh", 3)
    | ("vcmplt_oqsh", 3)
    | ("vcmpltsh", 3)
    | ("vcmpneq_oqsh", 3)
    | ("vcmpneq_ossh", 3)
    | ("vcmpneqsh", 3)
    | ("vcmpneq_ussh", 3)
    | ("vcmpngesh", 3)
    | ("vcmpnge_uqsh", 3)
    | ("vcmpngtsh", 3)
    | ("vcmpngt_uqsh", 3)
    | ("vcmpnlesh", 3)
    | ("vcmpnle_uqsh", 3)
    | ("vcmpnltsh", 3)
    | ("vcmpnlt_uqsh", 3)
    | ("vcmpordsh", 3)
    | ("vcmpord_ssh", 3)
    | ("vcmptruesh", 3)
    | ("vcmptrue_ussh", 3)
    | ("vcmpunordsh", 3)
    | ("vcmpunord_ssh", 3) => simd!(
      ("vcmpeq_ossh") => avx_k3!(vcmpeq_ossh, mem_d),
      ("vcmpeqsh") => avx_k3!(vcmpeqsh, mem_d),
      ("vcmpeq_uqsh") => avx_k3!(vcmpeq_uqsh, mem_d),
      ("vcmpeq_ussh") => avx_k3!(vcmpeq_ussh, mem_d),
      ("vcmpfalse_ossh") => avx_k3!(vcmpfalse_ossh, mem_d),
      ("vcmpfalsesh") => avx_k3!(vcmpfalsesh, mem_d),
      ("vcmpge_oqsh") => avx_k3!(vcmpge_oqsh, mem_d),
      ("vcmpgesh") => avx_k3!(vcmpgesh, mem_d),
      ("vcmpgt_oqsh") => avx_k3!(vcmpgt_oqsh, mem_d),
      ("vcmpgtsh") => avx_k3!(vcmpgtsh, mem_d),
      ("vcmple_oqsh") => avx_k3!(vcmple_oqsh, mem_d),
      ("vcmplesh") => avx_k3!(vcmplesh, mem_d),
      ("vcmplt_oqsh") => avx_k3!(vcmplt_oqsh, mem_d),
      ("vcmpltsh") => avx_k3!(vcmpltsh, mem_d),
      ("vcmpneq_oqsh") => avx_k3!(vcmpneq_oqsh, mem_d),
      ("vcmpneq_ossh") => avx_k3!(vcmpneq_ossh, mem_d),
      ("vcmpneqsh") => avx_k3!(vcmpneqsh, mem_d),
      ("vcmpneq_ussh") => avx_k3!(vcmpneq_ussh, mem_d),
      ("vcmpngesh") => avx_k3!(vcmpngesh, mem_d),
      ("vcmpnge_uqsh") => avx_k3!(vcmpnge_uqsh, mem_d),
      ("vcmpngtsh") => avx_k3!(vcmpngtsh, mem_d),
      ("vcmpngt_uqsh") => avx_k3!(vcmpngt_uqsh, mem_d),
      ("vcmpnlesh") => avx_k3!(vcmpnlesh, mem_d),
      ("vcmpnle_uqsh") => avx_k3!(vcmpnle_uqsh, mem_d),
      ("vcmpnltsh") => avx_k3!(vcmpnltsh, mem_d),
      ("vcmpnlt_uqsh") => avx_k3!(vcmpnlt_uqsh, mem_d),
      ("vcmpordsh") => avx_k3!(vcmpordsh, mem_d),
      ("vcmpord_ssh") => avx_k3!(vcmpord_ssh, mem_d),
      ("vcmptruesh") => avx_k3!(vcmptruesh, mem_d),
      ("vcmptrue_ussh") => avx_k3!(vcmptrue_ussh, mem_d),
      ("vcmpunordsh") => avx_k3!(vcmpunordsh, mem_d),
      ("vcmpunord_ssh") => avx_k3!(vcmpunord_ssh, mem_d),
    ),

    // ======================= AVX / AVX-512 =======================
    ("vaddps", 2)
    | ("vaddps", 3)
    | ("vaddpd", 2)
    | ("vaddpd", 3)
    | ("vsubps", 2)
    | ("vsubps", 3)
    | ("vsubpd", 2)
    | ("vsubpd", 3)
    | ("vmulps", 2)
    | ("vmulps", 3)
    | ("vmulpd", 2)
    | ("vmulpd", 3)
    | ("vdivps", 2)
    | ("vdivps", 3)
    | ("vdivpd", 2)
    | ("vdivpd", 3)
    | ("vminps", 2)
    | ("vminps", 3)
    | ("vminpd", 2)
    | ("vminpd", 3)
    | ("vmaxps", 2)
    | ("vmaxps", 3)
    | ("vmaxpd", 2)
    | ("vmaxpd", 3)
    | ("vandps", 2)
    | ("vandps", 3)
    | ("vandpd", 2)
    | ("vandpd", 3)
    | ("vandnps", 2)
    | ("vandnps", 3)
    | ("vandnpd", 2)
    | ("vandnpd", 3)
    | ("vorps", 2)
    | ("vorps", 3)
    | ("vorpd", 2)
    | ("vorpd", 3)
    | ("vxorps", 2)
    | ("vxorps", 3)
    | ("vxorpd", 2)
    | ("vxorpd", 3)
    | ("vsqrtps", 2)
    | ("vsqrtpd", 2)
    | ("vrsqrtps", 2)
    | ("vrcpps", 2) => simd!(
      ("vaddps") => avx_x3!(vaddps, mem_x, mem_y, mem_z),
      ("vaddpd") => avx_x3!(vaddpd, mem_x, mem_y, mem_z),
      ("vsubps") => avx_x3!(vsubps, mem_x, mem_y, mem_z),
      ("vsubpd") => avx_x3!(vsubpd, mem_x, mem_y, mem_z),
      ("vmulps") => avx_x3!(vmulps, mem_x, mem_y, mem_z),
      ("vmulpd") => avx_x3!(vmulpd, mem_x, mem_y, mem_z),
      ("vdivps") => avx_x3!(vdivps, mem_x, mem_y, mem_z),
      ("vdivpd") => avx_x3!(vdivpd, mem_x, mem_y, mem_z),
      ("vminps") => avx_x3!(vminps, mem_x, mem_y, mem_z),
      ("vminpd") => avx_x3!(vminpd, mem_x, mem_y, mem_z),
      ("vmaxps") => avx_x3!(vmaxps, mem_x, mem_y, mem_z),
      ("vmaxpd") => avx_x3!(vmaxpd, mem_x, mem_y, mem_z),
      ("vandps") => avx_x3!(vandps, mem_x, mem_y, mem_z),
      ("vandpd") => avx_x3!(vandpd, mem_x, mem_y, mem_z),
      ("vandnps") => avx_x3!(vandnps, mem_x, mem_y, mem_z),
      ("vandnpd") => avx_x3!(vandnpd, mem_x, mem_y, mem_z),
      ("vorps") => avx_x3!(vorps, mem_x, mem_y, mem_z),
      ("vorpd") => avx_x3!(vorpd, mem_x, mem_y, mem_z),
      ("vxorps") => avx_x3!(vxorps, mem_x, mem_y, mem_z),
      ("vxorpd") => avx_x3!(vxorpd, mem_x, mem_y, mem_z),
      ("vsqrtps") => avx_x2!(vsqrtps, mem_x, mem_y, mem_z),
      ("vsqrtpd") => avx_x2!(vsqrtpd, mem_x, mem_y, mem_z),
      ("vrsqrtps") => avx_x2_xy!(vrsqrtps, mem_x, mem_y),
      ("vrcpps") => avx_x2_xy!(vrcpps, mem_x, mem_y),
    ),

    ("vaddsubps", 3) | ("vaddsubpd", 3) | ("vhaddps", 3) | ("vhaddpd", 3) | ("vhsubps", 3) | ("vhsubpd", 3) => simd!(
      ("vaddsubps") => avx_x3o_xy!(vaddsubps, mem_x, mem_y),
      ("vaddsubpd") => avx_x3o_xy!(vaddsubpd, mem_x, mem_y),
      ("vhaddps") => avx_x3o_xy!(vhaddps, mem_x, mem_y),
      ("vhaddpd") => avx_x3o_xy!(vhaddpd, mem_x, mem_y),
      ("vhsubps") => avx_x3o_xy!(vhsubps, mem_x, mem_y),
      ("vhsubpd") => avx_x3o_xy!(vhsubpd, mem_x, mem_y),
    ),

    ("vpaddb", 2)
    | ("vpaddb", 3)
    | ("vpaddw", 2)
    | ("vpaddw", 3)
    | ("vpaddd", 2)
    | ("vpaddd", 3)
    | ("vpaddq", 2)
    | ("vpaddq", 3)
    | ("vpaddsb", 2)
    | ("vpaddsb", 3)
    | ("vpaddsw", 2)
    | ("vpaddsw", 3)
    | ("vpaddusb", 2)
    | ("vpaddusb", 3)
    | ("vpaddusw", 2)
    | ("vpaddusw", 3)
    | ("vpsubb", 2)
    | ("vpsubb", 3)
    | ("vpsubw", 2)
    | ("vpsubw", 3)
    | ("vpsubd", 2)
    | ("vpsubd", 3)
    | ("vpsubq", 2)
    | ("vpsubq", 3)
    | ("vpsubsb", 2)
    | ("vpsubsb", 3)
    | ("vpsubsw", 2)
    | ("vpsubsw", 3)
    | ("vpsubusb", 2)
    | ("vpsubusb", 3)
    | ("vpsubusw", 2)
    | ("vpsubusw", 3)
    | ("vpand", 2)
    | ("vpand", 3)
    | ("vpandn", 2)
    | ("vpandn", 3)
    | ("vpor", 2)
    | ("vpor", 3)
    | ("vpxor", 2)
    | ("vpxor", 3)
    | ("vpmuludq", 2)
    | ("vpmuludq", 3)
    | ("vpmulhw", 2)
    | ("vpmulhw", 3)
    | ("vpmullw", 2)
    | ("vpmullw", 3)
    | ("vpmulhuw", 2)
    | ("vpmulhuw", 3)
    | ("vpmulhrsw", 2)
    | ("vpmulhrsw", 3)
    | ("vpmulld", 2)
    | ("vpmulld", 3)
    | ("vpmaddwd", 2)
    | ("vpmaddwd", 3)
    | ("vpmaddubsw", 2)
    | ("vpmaddubsw", 3)
    | ("vpavgb", 2)
    | ("vpavgb", 3)
    | ("vpavgw", 2)
    | ("vpavgw", 3)
    | ("vpsadbw", 2)
    | ("vpsadbw", 3)
    | ("vpacksswb", 2)
    | ("vpacksswb", 3)
    | ("vpackssdw", 2)
    | ("vpackssdw", 3)
    | ("vpackuswb", 2)
    | ("vpackuswb", 3)
    | ("vpackusdw", 2)
    | ("vpackusdw", 3)
    | ("vpunpcklbw", 2)
    | ("vpunpcklbw", 3)
    | ("vpunpcklwd", 2)
    | ("vpunpcklwd", 3)
    | ("vpunpckldq", 2)
    | ("vpunpckldq", 3)
    | ("vpunpcklqdq", 2)
    | ("vpunpcklqdq", 3)
    | ("vpunpckhbw", 2)
    | ("vpunpckhbw", 3)
    | ("vpunpckhwd", 2)
    | ("vpunpckhwd", 3)
    | ("vpunpckhdq", 2)
    | ("vpunpckhdq", 3)
    | ("vpunpckhqdq", 2)
    | ("vpunpckhqdq", 3)
    | ("vpshufb", 2)
    | ("vpshufb", 3)
    | ("vpminub", 2)
    | ("vpminub", 3)
    | ("vpminuw", 2)
    | ("vpminuw", 3)
    | ("vpminsw", 2)
    | ("vpminsw", 3)
    | ("vpminsd", 2)
    | ("vpminsd", 3)
    | ("vpminsq", 2)
    | ("vpminsq", 3)
    | ("vpminsb", 2)
    | ("vpminsb", 3)
    | ("vpminud", 2)
    | ("vpminud", 3)
    | ("vpminuq", 2)
    | ("vpminuq", 3)
    | ("vpmaxub", 2)
    | ("vpmaxub", 3)
    | ("vpmaxuw", 2)
    | ("vpmaxuw", 3)
    | ("vpmaxsw", 2)
    | ("vpmaxsw", 3)
    | ("vpmaxsd", 2)
    | ("vpmaxsd", 3)
    | ("vpmaxsb", 2)
    | ("vpmaxsb", 3)
    | ("vpmaxsq", 2)
    | ("vpmaxsq", 3)
    | ("vpmaxud", 2)
    | ("vpmaxud", 3)
    | ("vpmaxuq", 2)
    | ("vpmaxuq", 3) => simd!(
      ("vpaddb") => avx_x3!(vpaddb, mem_x, mem_y, mem_z),
      ("vpaddw") => avx_x3!(vpaddw, mem_x, mem_y, mem_z),
      ("vpaddd") => avx_x3!(vpaddd, mem_x, mem_y, mem_z),
      ("vpaddq") => avx_x3!(vpaddq, mem_x, mem_y, mem_z),
      ("vpaddsb") => avx_x3!(vpaddsb, mem_x, mem_y, mem_z),
      ("vpaddsw") => avx_x3!(vpaddsw, mem_x, mem_y, mem_z),
      ("vpaddusb") => avx_x3!(vpaddusb, mem_x, mem_y, mem_z),
      ("vpaddusw") => avx_x3!(vpaddusw, mem_x, mem_y, mem_z),
      ("vpsubb") => avx_x3!(vpsubb, mem_x, mem_y, mem_z),
      ("vpsubw") => avx_x3!(vpsubw, mem_x, mem_y, mem_z),
      ("vpsubd") => avx_x3!(vpsubd, mem_x, mem_y, mem_z),
      ("vpsubq") => avx_x3!(vpsubq, mem_x, mem_y, mem_z),
      ("vpsubsb") => avx_x3!(vpsubsb, mem_x, mem_y, mem_z),
      ("vpsubsw") => avx_x3!(vpsubsw, mem_x, mem_y, mem_z),
      ("vpsubusb") => avx_x3!(vpsubusb, mem_x, mem_y, mem_z),
      ("vpsubusw") => avx_x3!(vpsubusw, mem_x, mem_y, mem_z),
      ("vpand") => avx_x3_xy!(vpand, mem_x, mem_y),
      ("vpandn") => avx_x3_xy!(vpandn, mem_x, mem_y),
      ("vpor") => avx_x3_xy!(vpor, mem_x, mem_y),
      ("vpxor") => avx_x3_xy!(vpxor, mem_x, mem_y),
      ("vpmuludq") => avx_x3!(vpmuludq, mem_x, mem_y, mem_z),
      ("vpmulhw") => avx_x3!(vpmulhw, mem_x, mem_y, mem_z),
      ("vpmullw") => avx_x3!(vpmullw, mem_x, mem_y, mem_z),
      ("vpmulld") => avx_x3!(vpmulld, mem_x, mem_y, mem_z),
      ("vpmulhuw") => avx_x3!(vpmulhuw, mem_x, mem_y, mem_z),
      ("vpmulhrsw") => avx_x3!(vpmulhrsw, mem_x, mem_y, mem_z),
      ("vpmaddwd") => avx_x3!(vpmaddwd, mem_x, mem_y, mem_z),
      ("vpmaddubsw") => avx_x3!(vpmaddubsw, mem_x, mem_y, mem_z),
      ("vpavgb") => avx_x3!(vpavgb, mem_x, mem_y, mem_z),
      ("vpavgw") => avx_x3!(vpavgw, mem_x, mem_y, mem_z),
      ("vpsadbw") => avx_x3!(vpsadbw, mem_x, mem_y, mem_z),
      ("vpacksswb") => avx_x3!(vpacksswb, mem_x, mem_y, mem_z),
      ("vpackssdw") => avx_x3!(vpackssdw, mem_x, mem_y, mem_z),
      ("vpackuswb") => avx_x3!(vpackuswb, mem_x, mem_y, mem_z),
      ("vpackusdw") => avx_x3!(vpackusdw, mem_x, mem_y, mem_z),
      ("vpunpcklbw") => avx_x3!(vpunpcklbw, mem_x, mem_y, mem_z),
      ("vpunpcklwd") => avx_x3!(vpunpcklwd, mem_x, mem_y, mem_z),
      ("vpunpckldq") => avx_x3!(vpunpckldq, mem_x, mem_y, mem_z),
      ("vpunpcklqdq") => avx_x3!(vpunpcklqdq, mem_x, mem_y, mem_z),
      ("vpunpckhbw") => avx_x3!(vpunpckhbw, mem_x, mem_y, mem_z),
      ("vpunpckhwd") => avx_x3!(vpunpckhwd, mem_x, mem_y, mem_z),
      ("vpunpckhdq") => avx_x3!(vpunpckhdq, mem_x, mem_y, mem_z),
      ("vpunpckhqdq") => avx_x3!(vpunpckhqdq, mem_x, mem_y, mem_z),
      ("vpshufb") => avx_x3!(vpshufb, mem_x, mem_y, mem_z),
      ("vpminub") => avx_x3!(vpminub, mem_x, mem_y, mem_z),
      ("vpminuw") => avx_x3!(vpminuw, mem_x, mem_y, mem_z),
      ("vpminsw") => avx_x3!(vpminsw, mem_x, mem_y, mem_z),
      ("vpminsb") => avx_x3!(vpminsb, mem_x, mem_y, mem_z),
      ("vpminsd") => avx_x3!(vpminsd, mem_x, mem_y, mem_z),
      ("vpminsq") => avx_x3!(vpminsq, mem_x, mem_y, mem_z),
      ("vpminud") => avx_x3!(vpminud, mem_x, mem_y, mem_z),
      ("vpminuq") => avx_x3!(vpminuq, mem_x, mem_y, mem_z),
      ("vpmaxub") => avx_x3!(vpmaxub, mem_x, mem_y, mem_z),
      ("vpmaxuw") => avx_x3!(vpmaxuw, mem_x, mem_y, mem_z),
      ("vpmaxsw") => avx_x3!(vpmaxsw, mem_x, mem_y, mem_z),
      ("vpmaxsb") => avx_x3!(vpmaxsb, mem_x, mem_y, mem_z),
      ("vpmaxsd") => avx_x3!(vpmaxsd, mem_x, mem_y, mem_z),
      ("vpmaxsq") => avx_x3!(vpmaxsq, mem_x, mem_y, mem_z),
      ("vpmaxud") => avx_x3!(vpmaxud, mem_x, mem_y, mem_z),
      ("vpmaxuq") => avx_x3!(vpmaxuq, mem_x, mem_y, mem_z),
    ),

    ("vpandd", 3) | ("vpandnd", 3) | ("vpord", 3) | ("vpxord", 3) => simd!(
      ("vpandd") => avx_x3o!(vpandd, mem_x, mem_y, mem_z),
      ("vpandnd") => avx_x3o!(vpandnd, mem_x, mem_y, mem_z),
      ("vpord") => avx_x3o!(vpord, mem_x, mem_y, mem_z),
      ("vpxord") => avx_x3o!(vpxord, mem_x, mem_y, mem_z),
    ),

    // AVX unpack high/low (x/ymm/zmm): `op reg, reg, reg/mem`.
    ("vunpcklps", 3) | ("vunpcklpd", 3) | ("vunpckhps", 3) | ("vunpckhpd", 3) => simd!(
      ("vunpcklps") => avx_x3o!(vunpcklps, mem_x, mem_y, mem_z),
      ("vunpcklpd") => avx_x3o!(vunpcklpd, mem_x, mem_y, mem_z),
      ("vunpckhps") => avx_x3o!(vunpckhps, mem_x, mem_y, mem_z),
      ("vunpckhpd") => avx_x3o!(vunpckhpd, mem_x, mem_y, mem_z),
    ),

    ("vphaddw", 3) | ("vphaddd", 3) | ("vphaddsw", 3) | ("vphsubw", 3) | ("vphsubd", 3) | ("vphsubsw", 3) => simd!(
      ("vphaddw") => avx_x3o_xy!(vphaddw, mem_x, mem_y),
      ("vphaddd") => avx_x3o_xy!(vphaddd, mem_x, mem_y),
      ("vphaddsw") => avx_x3o_xy!(vphaddsw, mem_x, mem_y),
      ("vphsubw") => avx_x3o_xy!(vphsubw, mem_x, mem_y),
      ("vphsubd") => avx_x3o_xy!(vphsubd, mem_x, mem_y),
      ("vphsubsw") => avx_x3o_xy!(vphsubsw, mem_x, mem_y),
    ),

    // AVX sign operations (vpsignb/w/d): 3-operand, x/ymm only.
    ("vpsignb", 3) | ("vpsignw", 3) | ("vpsignd", 3) => simd!(
      ("vpsignb") => avx_x3o_xy!(vpsignb, mem_x, mem_y),
      ("vpsignw") => avx_x3o_xy!(vpsignw, mem_x, mem_y),
      ("vpsignd") => avx_x3o_xy!(vpsignd, mem_x, mem_y),
    ),

    ("vpabsb", 2) | ("vpabsw", 2) | ("vpabsd", 2) => simd!(
      ("vpabsb") => avx_x2!(vpabsb, mem_x, mem_y, mem_z),
      ("vpabsw") => avx_x2!(vpabsw, mem_x, mem_y, mem_z),
      ("vpabsd") => avx_x2!(vpabsd, mem_x, mem_y, mem_z),
    ),

    ("vpcmpeqb", 3) | ("vpcmpeqw", 3) | ("vpcmpeqd", 3) | ("vpcmpeqq", 3) | ("vpcmpgtb", 3) | ("vpcmpgtw", 3) | ("vpcmpgtd", 3) | ("vpcmpgtq", 3) => simd!(
      ("vpcmpeqb") => avx_x3k!(vpcmpeqb, mem_x, mem_y, mem_z),
      ("vpcmpeqw") => avx_x3k!(vpcmpeqw, mem_x, mem_y, mem_z),
      ("vpcmpeqd") => avx_x3k!(vpcmpeqd, mem_x, mem_y, mem_z),
      ("vpcmpeqq") => avx_x3k!(vpcmpeqq, mem_x, mem_y, mem_z),
      ("vpcmpgtb") => avx_x3k!(vpcmpgtb, mem_x, mem_y, mem_z),
      ("vpcmpgtw") => avx_x3k!(vpcmpgtw, mem_x, mem_y, mem_z),
      ("vpcmpgtd") => avx_x3k!(vpcmpgtd, mem_x, mem_y, mem_z),
      ("vpcmpgtq") => avx_x3k!(vpcmpgtq, mem_x, mem_y, mem_z),
    ),

    ("vmovaps", 2) | ("vmovups", 2) | ("vmovapd", 2) | ("vmovupd", 2) | ("vmovdqa32", 2) | ("vmovdqa64", 2) | ("vmovdqu8", 2) | ("vmovdqu16", 2) | ("vmovdqu32", 2) | ("vmovdqu64", 2) => simd!(
      ("vmovaps") => avx_mv2!(vmovaps, mem_x, mem_y, mem_z),
      ("vmovups") => avx_mv2!(vmovups, mem_x, mem_y, mem_z),
      ("vmovapd") => avx_mv2!(vmovapd, mem_x, mem_y, mem_z),
      ("vmovupd") => avx_mv2!(vmovupd, mem_x, mem_y, mem_z),
      ("vmovdqa32") => avx_mv2!(vmovdqa32, mem_x, mem_y, mem_z),
      ("vmovdqa64") => avx_mv2!(vmovdqa64, mem_x, mem_y, mem_z),
      ("vmovdqu8") => avx_mv2!(vmovdqu8, mem_x, mem_y, mem_z),
      ("vmovdqu16") => avx_mv2!(vmovdqu16, mem_x, mem_y, mem_z),
      ("vmovdqu32") => avx_mv2!(vmovdqu32, mem_x, mem_y, mem_z),
      ("vmovdqu64") => avx_mv2!(vmovdqu64, mem_x, mem_y, mem_z),
    ),
    ("vmovdqa", 2) | ("vmovdqu", 2) => simd!(
      ("vmovdqa") => avx_mv2_xy!(vmovdqa, mem_x, mem_y),
      ("vmovdqu") => avx_mv2_xy!(vmovdqu, mem_x, mem_y),
    ),

    // AVX low/high moves: 2-op store `op mem, xmm`; 3-op load `op xmm, xmm,
    // m64` (vmovlps/vmovhps) or `m128` (vmovlpd/vmovhpd).
    ("vmovlps", 2) | ("vmovlps", 3) | ("vmovhps", 2) | ("vmovhps", 3) | ("vmovlpd", 2) | ("vmovlpd", 3) | ("vmovhpd", 2) | ("vmovhpd", 3) => simd!(
      ("vmovlps") => avx_lh!(vmovlps, vmovlps_3, mem_q),
      ("vmovhps") => avx_lh!(vmovhps, vmovhps_3, mem_q),
      ("vmovlpd") => avx_lh!(vmovlpd, vmovlpd_3, mem_q),
      ("vmovhpd") => avx_lh!(vmovhpd, vmovhpd_3, mem_q),
    ),
    // AVX register-only element moves (xmm only).
    ("vmovlhps", 3) | ("vmovhlps", 3) => simd!(
      ("vmovlhps") => avx_r3!(vmovlhps),
      ("vmovhlps") => avx_r3!(vmovhlps),
    ),
    // AVX dup loads (vmovddup/vmovsldup/vmovshdup): `op x/y/z, x/y/z/mem`.
    ("vmovddup", 2) | ("vmovsldup", 2) | ("vmovshdup", 2) => simd!(
      ("vmovddup") => avx_x2!(vmovddup, mem_x, mem_y, mem_z),
      ("vmovsldup") => avx_x2!(vmovsldup, mem_x, mem_y, mem_z),
      ("vmovshdup") => avx_x2!(vmovshdup, mem_x, mem_y, mem_z),
    ),
    // AVX unaligned cached load, mem only (vlddqu).
    ("vlddqu", 2) => simd!(
      ("vlddqu") => avx_ld!(vlddqu, mem_x, mem_y),
    ),
    // AVX store mask of dqu (vmaskmovdqu): xmm reg only.
    ("vmaskmovdqu", 2) => simd!(
      ("vmaskmovdqu") => avx_r2!(vmaskmovdqu),
    ),
    // AVX masked load/store of ps/pd: `op dest, mask, mem` or `op mem, mask, src`.
    ("vmaskmovps", 3) | ("vmaskmovpd", 3) => simd!(
      ("vmaskmovps") => avx_maskmov!(vmaskmovps, mem_x, mem_y),
      ("vmaskmovpd") => avx_maskmov!(vmaskmovpd, mem_x, mem_y),
    ),

    ("vshufps", 4) | ("vshufpd", 4) | ("vpalignr", 4) => simd!(
      ("vshufps") => avx_3i!(vshufps, mem_x, mem_y, mem_z),
      ("vshufpd") => avx_3i!(vshufpd, mem_x, mem_y, mem_z),
      ("vpalignr") => avx_3i!(vpalignr, mem_x, mem_y, mem_z),
    ),
    ("vdpps", 4) | ("vmpsadbw", 4) => simd!(
      ("vdpps") => avx_3i_xy!(vdpps, mem_x, mem_y),
      ("vmpsadbw") => avx_3i_xy!(vmpsadbw, mem_x, mem_y),
    ),
    ("vdppd", 4) => simd!(
      ("vdppd") => avx_sc3i!(vdppd, mem_x),
    ),
    ("vblendps", 4) | ("vblendpd", 4) | ("vpblendw", 4) | ("vpblendd", 4) => simd!(
      ("vblendps") => avx_3i_xy!(vblendps, mem_x, mem_y),
      ("vblendpd") => avx_3i_xy!(vblendpd, mem_x, mem_y),
      ("vpblendw") => avx_3i_xy!(vpblendw, mem_x, mem_y),
      ("vpblendd") => avx_3i_xy!(vpblendd, mem_x, mem_y),
    ),

    ("vpshufd", 3) | ("vpshufhw", 3) | ("vpshuflw", 3) => simd!(
      ("vpshufd") => avx_2i!(vpshufd, mem_x, mem_y, mem_z),
      ("vpshufhw") => avx_2i!(vpshufhw, mem_x, mem_y, mem_z),
      ("vpshuflw") => avx_2i!(vpshuflw, mem_x, mem_y, mem_z),
    ),

    ("vroundps", 3) | ("vroundpd", 3) => simd!(
      ("vroundps") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) { a.vroundps(d, s, i as i32)?; return Ok(()); }
        if let (Some(d), Some(m), Some(i)) = (rx(o0), mem_x(o1), imm_u8(o2)) { a.vroundps(d, m, i as i32)?; return Ok(()); }
        Err(format!("invalid vroundps operands: {}", operands.join(", ")).into())
      },
      ("vroundpd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) { a.vroundpd(d, s, i as i32)?; return Ok(()); }
        if let (Some(d), Some(m), Some(i)) = (rx(o0), mem_x(o1), imm_u8(o2)) { a.vroundpd(d, m, i as i32)?; return Ok(()); }
        Err(format!("invalid vroundpd operands: {}", operands.join(", ")).into())
      },
    ),

    ("vpermilps", 3) => {
      // `vpermilps dst, src, ctrl` (ctrl = reg/mem) or `vpermilps dst, src, imm8`.
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.vpermilps(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rx(o0), mem_x(o1), imm_u8(o2)) {
        a.vpermilps(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (ry(o0), ry(o1), imm_u8(o2)) {
        a.vpermilps(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (ry(o0), mem_y(o1), imm_u8(o2)) {
        a.vpermilps(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rz(o0), rz(o1), imm_u8(o2)) {
        a.vpermilps(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rz(o0), mem_z(o1), imm_u8(o2)) {
        a.vpermilps(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.vpermilps(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_x(o2)) {
        a.vpermilps(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) {
        a.vpermilps(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), mem_y(o2)) {
        a.vpermilps(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (rz(o0), rz(o1), rz(o2)) {
        a.vpermilps(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), mem_z(o2)) {
        a.vpermilps(d, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid vpermilps operands: {}", operands.join(", ")).into())
    }
    ("vpermilpd", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (rx(o0), rx(o1), imm_u8(o2)) {
        a.vpermilpd(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rx(o0), mem_x(o1), imm_u8(o2)) {
        a.vpermilpd(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (ry(o0), ry(o1), imm_u8(o2)) {
        a.vpermilpd(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (ry(o0), mem_y(o1), imm_u8(o2)) {
        a.vpermilpd(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (rz(o0), rz(o1), imm_u8(o2)) {
        a.vpermilpd(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(m), Some(i)) = (rz(o0), mem_z(o1), imm_u8(o2)) {
        a.vpermilpd(d, m, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
        a.vpermilpd(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_x(o2)) {
        a.vpermilpd(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) {
        a.vpermilpd(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), mem_y(o2)) {
        a.vpermilpd(d, s1, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(s2)) = (rz(o0), rz(o1), rz(o2)) {
        a.vpermilpd(d, s1, s2)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), mem_z(o2)) {
        a.vpermilpd(d, s1, m)?;
        return Ok(());
      }
      Err(format!("invalid vpermilpd operands: {}", operands.join(", ")).into())
    }
    ("vpermpd", 3) | ("vpermq", 3) => simd!(
      ("vpermpd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s), Some(i)) = (ry(o0), ry(o1), imm_u8(o2)) { a.vpermpd(d, s, i as i32)?; return Ok(()); }
        if let (Some(d), Some(m), Some(i)) = (ry(o0), mem_y(o1), imm_u8(o2)) { a.vpermpd(d, m, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s), Some(i)) = (rz(o0), rz(o1), imm_u8(o2)) { a.vpermpd(d, s, i as i32)?; return Ok(()); }
        if let (Some(d), Some(m), Some(i)) = (rz(o0), mem_z(o1), imm_u8(o2)) { a.vpermpd(d, m, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) { a.vpermpd(d, s1, s2)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), mem_y(o2)) { a.vpermpd(d, s1, m)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(s2)) = (rz(o0), rz(o1), rz(o2)) { a.vpermpd(d, s1, s2)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), mem_z(o2)) { a.vpermpd(d, s1, m)?; return Ok(()); }
        Err(format!("invalid vpermpd operands: {}", operands.join(", ")).into())
      },
      ("vpermq") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s), Some(i)) = (ry(o0), ry(o1), imm_u8(o2)) { a.vpermq(d, s, i as i32)?; return Ok(()); }
        if let (Some(d), Some(m), Some(i)) = (ry(o0), mem_y(o1), imm_u8(o2)) { a.vpermq(d, m, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s), Some(i)) = (rz(o0), rz(o1), imm_u8(o2)) { a.vpermq(d, s, i as i32)?; return Ok(()); }
        if let (Some(d), Some(m), Some(i)) = (rz(o0), mem_z(o1), imm_u8(o2)) { a.vpermq(d, m, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) { a.vpermq(d, s1, s2)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), mem_y(o2)) { a.vpermq(d, s1, m)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(s2)) = (rz(o0), rz(o1), rz(o2)) { a.vpermq(d, s1, s2)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), mem_z(o2)) { a.vpermq(d, s1, m)?; return Ok(()); }
        Err(format!("invalid vpermq operands: {}", operands.join(", ")).into())
      },
    ),
    ("vpermd", 3) | ("vpermps", 3) => simd!(
      ("vpermd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) { a.vpermd(d, s1, s2)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), mem_y(o2)) { a.vpermd(d, s1, m)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(s2)) = (rz(o0), rz(o1), rz(o2)) { a.vpermd(d, s1, s2)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), mem_z(o2)) { a.vpermd(d, s1, m)?; return Ok(()); }
        Err(format!("invalid vpermd operands: {}", operands.join(", ")).into())
      },
      ("vpermps") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s1), Some(s2)) = (ry(o0), ry(o1), ry(o2)) { a.vpermps(d, s1, s2)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m)) = (ry(o0), ry(o1), mem_y(o2)) { a.vpermps(d, s1, m)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(s2)) = (rz(o0), rz(o1), rz(o2)) { a.vpermps(d, s1, s2)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m)) = (rz(o0), rz(o1), mem_z(o2)) { a.vpermps(d, s1, m)?; return Ok(()); }
        Err(format!("invalid vpermps operands: {}", operands.join(", ")).into())
      },
    ),

    ("vcmpps", 4) | ("vcmppd", 4) => simd!(
      ("vcmpps") => avx_cmp3i!(vcmpps, mem_x, mem_y, mem_z),
      ("vcmppd") => avx_cmp3i!(vcmppd, mem_x, mem_y, mem_z),
    ),
    ("vcmpss", 4) | ("vcmpsd", 4) => simd!(
      ("vcmpss") => avx_sc3k!(vcmpss, mem_d),
      ("vcmpsd") => avx_sc3k!(vcmpsd, mem_q),
    ),

    // Named AVX compare aliases (vcmpeqps = vcmpps imm0, ...). Iced
    // exposes each pseudo-name as its own method; packed forms take a
    // k or x/y/z dest, scalar forms a k or xmm dest.
    ("vcmpeq_osps", 3)
    | ("vcmpeq_ospd", 3)
    | ("vcmpeqps", 3)
    | ("vcmpeqpd", 3)
    | ("vcmpeq_uqps", 3)
    | ("vcmpeq_uqpd", 3)
    | ("vcmpeq_usps", 3)
    | ("vcmpeq_uspd", 3)
    | ("vcmpfalse_osps", 3)
    | ("vcmpfalse_ospd", 3)
    | ("vcmpfalseps", 3)
    | ("vcmpfalsepd", 3)
    | ("vcmpge_oqps", 3)
    | ("vcmpge_oqpd", 3)
    | ("vcmpgeps", 3)
    | ("vcmpgepd", 3)
    | ("vcmpgt_oqps", 3)
    | ("vcmpgt_oqpd", 3)
    | ("vcmpgtps", 3)
    | ("vcmpgtpd", 3)
    | ("vcmple_oqps", 3)
    | ("vcmple_oqpd", 3)
    | ("vcmpleps", 3)
    | ("vcmplepd", 3)
    | ("vcmplt_oqps", 3)
    | ("vcmplt_oqpd", 3)
    | ("vcmpltps", 3)
    | ("vcmpltpd", 3)
    | ("vcmpneq_oqps", 3)
    | ("vcmpneq_oqpd", 3)
    | ("vcmpneq_osps", 3)
    | ("vcmpneq_ospd", 3)
    | ("vcmpneqps", 3)
    | ("vcmpneqpd", 3)
    | ("vcmpneq_usps", 3)
    | ("vcmpneq_uspd", 3)
    | ("vcmpngeps", 3)
    | ("vcmpngepd", 3)
    | ("vcmpnge_uqps", 3)
    | ("vcmpnge_uqpd", 3)
    | ("vcmpngtps", 3)
    | ("vcmpngtpd", 3)
    | ("vcmpngt_uqps", 3)
    | ("vcmpngt_uqpd", 3)
    | ("vcmpnleps", 3)
    | ("vcmpnlepd", 3)
    | ("vcmpnle_uqps", 3)
    | ("vcmpnle_uqpd", 3)
    | ("vcmpnltps", 3)
    | ("vcmpnltpd", 3)
    | ("vcmpnlt_uqps", 3)
    | ("vcmpnlt_uqpd", 3)
    | ("vcmpordps", 3)
    | ("vcmpordpd", 3)
    | ("vcmpord_sps", 3)
    | ("vcmpord_spd", 3)
    | ("vcmptrueps", 3)
    | ("vcmptruepd", 3)
    | ("vcmptrue_usps", 3)
    | ("vcmptrue_uspd", 3)
    | ("vcmpunordps", 3)
    | ("vcmpunordpd", 3)
    | ("vcmpunord_sps", 3)
    | ("vcmpunord_spd", 3) => simd!(
      ("vcmpeq_osps") => avx_cmp3a!(vcmpeq_osps, mem_x, mem_y, mem_z),
      ("vcmpeq_ospd") => avx_cmp3a!(vcmpeq_ospd, mem_x, mem_y, mem_z),
      ("vcmpeqps") => avx_cmp3a!(vcmpeqps, mem_x, mem_y, mem_z),
      ("vcmpeqpd") => avx_cmp3a!(vcmpeqpd, mem_x, mem_y, mem_z),
      ("vcmpeq_uqps") => avx_cmp3a!(vcmpeq_uqps, mem_x, mem_y, mem_z),
      ("vcmpeq_uqpd") => avx_cmp3a!(vcmpeq_uqpd, mem_x, mem_y, mem_z),
      ("vcmpeq_usps") => avx_cmp3a!(vcmpeq_usps, mem_x, mem_y, mem_z),
      ("vcmpeq_uspd") => avx_cmp3a!(vcmpeq_uspd, mem_x, mem_y, mem_z),
      ("vcmpfalse_osps") => avx_cmp3a!(vcmpfalse_osps, mem_x, mem_y, mem_z),
      ("vcmpfalse_ospd") => avx_cmp3a!(vcmpfalse_ospd, mem_x, mem_y, mem_z),
      ("vcmpfalseps") => avx_cmp3a!(vcmpfalseps, mem_x, mem_y, mem_z),
      ("vcmpfalsepd") => avx_cmp3a!(vcmpfalsepd, mem_x, mem_y, mem_z),
      ("vcmpge_oqps") => avx_cmp3a!(vcmpge_oqps, mem_x, mem_y, mem_z),
      ("vcmpge_oqpd") => avx_cmp3a!(vcmpge_oqpd, mem_x, mem_y, mem_z),
      ("vcmpgeps") => avx_cmp3a!(vcmpgeps, mem_x, mem_y, mem_z),
      ("vcmpgepd") => avx_cmp3a!(vcmpgepd, mem_x, mem_y, mem_z),
      ("vcmpgt_oqps") => avx_cmp3a!(vcmpgt_oqps, mem_x, mem_y, mem_z),
      ("vcmpgt_oqpd") => avx_cmp3a!(vcmpgt_oqpd, mem_x, mem_y, mem_z),
      ("vcmpgtps") => avx_cmp3a!(vcmpgtps, mem_x, mem_y, mem_z),
      ("vcmpgtpd") => avx_cmp3a!(vcmpgtpd, mem_x, mem_y, mem_z),
      ("vcmple_oqps") => avx_cmp3a!(vcmple_oqps, mem_x, mem_y, mem_z),
      ("vcmple_oqpd") => avx_cmp3a!(vcmple_oqpd, mem_x, mem_y, mem_z),
      ("vcmpleps") => avx_cmp3a!(vcmpleps, mem_x, mem_y, mem_z),
      ("vcmplepd") => avx_cmp3a!(vcmplepd, mem_x, mem_y, mem_z),
      ("vcmplt_oqps") => avx_cmp3a!(vcmplt_oqps, mem_x, mem_y, mem_z),
      ("vcmplt_oqpd") => avx_cmp3a!(vcmplt_oqpd, mem_x, mem_y, mem_z),
      ("vcmpltps") => avx_cmp3a!(vcmpltps, mem_x, mem_y, mem_z),
      ("vcmpltpd") => avx_cmp3a!(vcmpltpd, mem_x, mem_y, mem_z),
      ("vcmpneq_oqps") => avx_cmp3a!(vcmpneq_oqps, mem_x, mem_y, mem_z),
      ("vcmpneq_oqpd") => avx_cmp3a!(vcmpneq_oqpd, mem_x, mem_y, mem_z),
      ("vcmpneq_osps") => avx_cmp3a!(vcmpneq_osps, mem_x, mem_y, mem_z),
      ("vcmpneq_ospd") => avx_cmp3a!(vcmpneq_ospd, mem_x, mem_y, mem_z),
      ("vcmpneqps") => avx_cmp3a!(vcmpneqps, mem_x, mem_y, mem_z),
      ("vcmpneqpd") => avx_cmp3a!(vcmpneqpd, mem_x, mem_y, mem_z),
      ("vcmpneq_usps") => avx_cmp3a!(vcmpneq_usps, mem_x, mem_y, mem_z),
      ("vcmpneq_uspd") => avx_cmp3a!(vcmpneq_uspd, mem_x, mem_y, mem_z),
      ("vcmpngeps") => avx_cmp3a!(vcmpngeps, mem_x, mem_y, mem_z),
      ("vcmpngepd") => avx_cmp3a!(vcmpngepd, mem_x, mem_y, mem_z),
      ("vcmpnge_uqps") => avx_cmp3a!(vcmpnge_uqps, mem_x, mem_y, mem_z),
      ("vcmpnge_uqpd") => avx_cmp3a!(vcmpnge_uqpd, mem_x, mem_y, mem_z),
      ("vcmpngtps") => avx_cmp3a!(vcmpngtps, mem_x, mem_y, mem_z),
      ("vcmpngtpd") => avx_cmp3a!(vcmpngtpd, mem_x, mem_y, mem_z),
      ("vcmpngt_uqps") => avx_cmp3a!(vcmpngt_uqps, mem_x, mem_y, mem_z),
      ("vcmpngt_uqpd") => avx_cmp3a!(vcmpngt_uqpd, mem_x, mem_y, mem_z),
      ("vcmpnleps") => avx_cmp3a!(vcmpnleps, mem_x, mem_y, mem_z),
      ("vcmpnlepd") => avx_cmp3a!(vcmpnlepd, mem_x, mem_y, mem_z),
      ("vcmpnle_uqps") => avx_cmp3a!(vcmpnle_uqps, mem_x, mem_y, mem_z),
      ("vcmpnle_uqpd") => avx_cmp3a!(vcmpnle_uqpd, mem_x, mem_y, mem_z),
      ("vcmpnltps") => avx_cmp3a!(vcmpnltps, mem_x, mem_y, mem_z),
      ("vcmpnltpd") => avx_cmp3a!(vcmpnltpd, mem_x, mem_y, mem_z),
      ("vcmpnlt_uqps") => avx_cmp3a!(vcmpnlt_uqps, mem_x, mem_y, mem_z),
      ("vcmpnlt_uqpd") => avx_cmp3a!(vcmpnlt_uqpd, mem_x, mem_y, mem_z),
      ("vcmpordps") => avx_cmp3a!(vcmpordps, mem_x, mem_y, mem_z),
      ("vcmpordpd") => avx_cmp3a!(vcmpordpd, mem_x, mem_y, mem_z),
      ("vcmpord_sps") => avx_cmp3a!(vcmpord_sps, mem_x, mem_y, mem_z),
      ("vcmpord_spd") => avx_cmp3a!(vcmpord_spd, mem_x, mem_y, mem_z),
      ("vcmptrueps") => avx_cmp3a!(vcmptrueps, mem_x, mem_y, mem_z),
      ("vcmptruepd") => avx_cmp3a!(vcmptruepd, mem_x, mem_y, mem_z),
      ("vcmptrue_usps") => avx_cmp3a!(vcmptrue_usps, mem_x, mem_y, mem_z),
      ("vcmptrue_uspd") => avx_cmp3a!(vcmptrue_uspd, mem_x, mem_y, mem_z),
      ("vcmpunordps") => avx_cmp3a!(vcmpunordps, mem_x, mem_y, mem_z),
      ("vcmpunordpd") => avx_cmp3a!(vcmpunordpd, mem_x, mem_y, mem_z),
      ("vcmpunord_sps") => avx_cmp3a!(vcmpunord_sps, mem_x, mem_y, mem_z),
      ("vcmpunord_spd") => avx_cmp3a!(vcmpunord_spd, mem_x, mem_y, mem_z),
    ),
    ("vcmpeq_osss", 3)
    | ("vcmpeq_ossd", 3)
    | ("vcmpeqss", 3)
    | ("vcmpeqsd", 3)
    | ("vcmpeq_uqss", 3)
    | ("vcmpeq_uqsd", 3)
    | ("vcmpeq_usss", 3)
    | ("vcmpeq_ussd", 3)
    | ("vcmpfalse_osss", 3)
    | ("vcmpfalse_ossd", 3)
    | ("vcmpfalsess", 3)
    | ("vcmpfalsesd", 3)
    | ("vcmpge_oqss", 3)
    | ("vcmpge_oqsd", 3)
    | ("vcmpgess", 3)
    | ("vcmpgesd", 3)
    | ("vcmpgt_oqss", 3)
    | ("vcmpgt_oqsd", 3)
    | ("vcmpgtss", 3)
    | ("vcmpgtsd", 3)
    | ("vcmple_oqss", 3)
    | ("vcmple_oqsd", 3)
    | ("vcmpless", 3)
    | ("vcmplesd", 3)
    | ("vcmplt_oqss", 3)
    | ("vcmplt_oqsd", 3)
    | ("vcmpltss", 3)
    | ("vcmpltsd", 3)
    | ("vcmpneq_oqss", 3)
    | ("vcmpneq_oqsd", 3)
    | ("vcmpneq_osss", 3)
    | ("vcmpneq_ossd", 3)
    | ("vcmpneqss", 3)
    | ("vcmpneqsd", 3)
    | ("vcmpneq_usss", 3)
    | ("vcmpneq_ussd", 3)
    | ("vcmpngess", 3)
    | ("vcmpngesd", 3)
    | ("vcmpnge_uqss", 3)
    | ("vcmpnge_uqsd", 3)
    | ("vcmpngtss", 3)
    | ("vcmpngtsd", 3)
    | ("vcmpngt_uqss", 3)
    | ("vcmpngt_uqsd", 3)
    | ("vcmpnless", 3)
    | ("vcmpnlesd", 3)
    | ("vcmpnle_uqss", 3)
    | ("vcmpnle_uqsd", 3)
    | ("vcmpnltss", 3)
    | ("vcmpnltsd", 3)
    | ("vcmpnlt_uqss", 3)
    | ("vcmpnlt_uqsd", 3)
    | ("vcmpordss", 3)
    | ("vcmpordsd", 3)
    | ("vcmpord_sss", 3)
    | ("vcmpord_ssd", 3)
    | ("vcmptruess", 3)
    | ("vcmptruesd", 3)
    | ("vcmptrue_usss", 3)
    | ("vcmptrue_ussd", 3)
    | ("vcmpunordss", 3)
    | ("vcmpunordsd", 3)
    | ("vcmpunord_sss", 3)
    | ("vcmpunord_ssd", 3) => simd!(
      ("vcmpeq_osss") => avx_cmp3a_s!(vcmpeq_osss, mem_d),
      ("vcmpeq_ossd") => avx_cmp3a_s!(vcmpeq_ossd, mem_q),
      ("vcmpeqss") => avx_cmp3a_s!(vcmpeqss, mem_d),
      ("vcmpeqsd") => avx_cmp3a_s!(vcmpeqsd, mem_q),
      ("vcmpeq_uqss") => avx_cmp3a_s!(vcmpeq_uqss, mem_d),
      ("vcmpeq_uqsd") => avx_cmp3a_s!(vcmpeq_uqsd, mem_q),
      ("vcmpeq_usss") => avx_cmp3a_s!(vcmpeq_usss, mem_d),
      ("vcmpeq_ussd") => avx_cmp3a_s!(vcmpeq_ussd, mem_q),
      ("vcmpfalse_osss") => avx_cmp3a_s!(vcmpfalse_osss, mem_d),
      ("vcmpfalse_ossd") => avx_cmp3a_s!(vcmpfalse_ossd, mem_q),
      ("vcmpfalsess") => avx_cmp3a_s!(vcmpfalsess, mem_d),
      ("vcmpfalsesd") => avx_cmp3a_s!(vcmpfalsesd, mem_q),
      ("vcmpge_oqss") => avx_cmp3a_s!(vcmpge_oqss, mem_d),
      ("vcmpge_oqsd") => avx_cmp3a_s!(vcmpge_oqsd, mem_q),
      ("vcmpgess") => avx_cmp3a_s!(vcmpgess, mem_d),
      ("vcmpgesd") => avx_cmp3a_s!(vcmpgesd, mem_q),
      ("vcmpgt_oqss") => avx_cmp3a_s!(vcmpgt_oqss, mem_d),
      ("vcmpgt_oqsd") => avx_cmp3a_s!(vcmpgt_oqsd, mem_q),
      ("vcmpgtss") => avx_cmp3a_s!(vcmpgtss, mem_d),
      ("vcmpgtsd") => avx_cmp3a_s!(vcmpgtsd, mem_q),
      ("vcmple_oqss") => avx_cmp3a_s!(vcmple_oqss, mem_d),
      ("vcmple_oqsd") => avx_cmp3a_s!(vcmple_oqsd, mem_q),
      ("vcmpless") => avx_cmp3a_s!(vcmpless, mem_d),
      ("vcmplesd") => avx_cmp3a_s!(vcmplesd, mem_q),
      ("vcmplt_oqss") => avx_cmp3a_s!(vcmplt_oqss, mem_d),
      ("vcmplt_oqsd") => avx_cmp3a_s!(vcmplt_oqsd, mem_q),
      ("vcmpltss") => avx_cmp3a_s!(vcmpltss, mem_d),
      ("vcmpltsd") => avx_cmp3a_s!(vcmpltsd, mem_q),
      ("vcmpneq_oqss") => avx_cmp3a_s!(vcmpneq_oqss, mem_d),
      ("vcmpneq_oqsd") => avx_cmp3a_s!(vcmpneq_oqsd, mem_q),
      ("vcmpneq_osss") => avx_cmp3a_s!(vcmpneq_osss, mem_d),
      ("vcmpneq_ossd") => avx_cmp3a_s!(vcmpneq_ossd, mem_q),
      ("vcmpneqss") => avx_cmp3a_s!(vcmpneqss, mem_d),
      ("vcmpneqsd") => avx_cmp3a_s!(vcmpneqsd, mem_q),
      ("vcmpneq_usss") => avx_cmp3a_s!(vcmpneq_usss, mem_d),
      ("vcmpneq_ussd") => avx_cmp3a_s!(vcmpneq_ussd, mem_q),
      ("vcmpngess") => avx_cmp3a_s!(vcmpngess, mem_d),
      ("vcmpngesd") => avx_cmp3a_s!(vcmpngesd, mem_q),
      ("vcmpnge_uqss") => avx_cmp3a_s!(vcmpnge_uqss, mem_d),
      ("vcmpnge_uqsd") => avx_cmp3a_s!(vcmpnge_uqsd, mem_q),
      ("vcmpngtss") => avx_cmp3a_s!(vcmpngtss, mem_d),
      ("vcmpngtsd") => avx_cmp3a_s!(vcmpngtsd, mem_q),
      ("vcmpngt_uqss") => avx_cmp3a_s!(vcmpngt_uqss, mem_d),
      ("vcmpngt_uqsd") => avx_cmp3a_s!(vcmpngt_uqsd, mem_q),
      ("vcmpnless") => avx_cmp3a_s!(vcmpnless, mem_d),
      ("vcmpnlesd") => avx_cmp3a_s!(vcmpnlesd, mem_q),
      ("vcmpnle_uqss") => avx_cmp3a_s!(vcmpnle_uqss, mem_d),
      ("vcmpnle_uqsd") => avx_cmp3a_s!(vcmpnle_uqsd, mem_q),
      ("vcmpnltss") => avx_cmp3a_s!(vcmpnltss, mem_d),
      ("vcmpnltsd") => avx_cmp3a_s!(vcmpnltsd, mem_q),
      ("vcmpnlt_uqss") => avx_cmp3a_s!(vcmpnlt_uqss, mem_d),
      ("vcmpnlt_uqsd") => avx_cmp3a_s!(vcmpnlt_uqsd, mem_q),
      ("vcmpordss") => avx_cmp3a_s!(vcmpordss, mem_d),
      ("vcmpordsd") => avx_cmp3a_s!(vcmpordsd, mem_q),
      ("vcmpord_sss") => avx_cmp3a_s!(vcmpord_sss, mem_d),
      ("vcmpord_ssd") => avx_cmp3a_s!(vcmpord_ssd, mem_q),
      ("vcmptruess") => avx_cmp3a_s!(vcmptruess, mem_d),
      ("vcmptruesd") => avx_cmp3a_s!(vcmptruesd, mem_q),
      ("vcmptrue_usss") => avx_cmp3a_s!(vcmptrue_usss, mem_d),
      ("vcmptrue_ussd") => avx_cmp3a_s!(vcmptrue_ussd, mem_q),
      ("vcmpunordss") => avx_cmp3a_s!(vcmpunordss, mem_d),
      ("vcmpunordsd") => avx_cmp3a_s!(vcmpunordsd, mem_q),
      ("vcmpunord_sss") => avx_cmp3a_s!(vcmpunord_sss, mem_d),
      ("vcmpunord_ssd") => avx_cmp3a_s!(vcmpunord_ssd, mem_q),
    ),

    ("vaddss", 2)
    | ("vaddss", 3)
    | ("vsubss", 2)
    | ("vsubss", 3)
    | ("vmulss", 2)
    | ("vmulss", 3)
    | ("vdivss", 2)
    | ("vdivss", 3)
    | ("vminss", 2)
    | ("vminss", 3)
    | ("vmaxss", 2)
    | ("vmaxss", 3)
    | ("vaddsd", 2)
    | ("vaddsd", 3)
    | ("vsubsd", 2)
    | ("vsubsd", 3)
    | ("vmulsd", 2)
    | ("vmulsd", 3)
    | ("vdivsd", 2)
    | ("vdivsd", 3)
    | ("vminsd", 2)
    | ("vminsd", 3)
    | ("vmaxsd", 2)
    | ("vmaxsd", 3)
    | ("vsqrtss", 2)
    | ("vsqrtss", 3)
    | ("vsqrtsd", 2)
    | ("vsqrtsd", 3)
    | ("vrcpss", 2)
    | ("vrcpss", 3)
    | ("vrsqrtss", 2)
    | ("vrsqrtss", 3) => simd!(
      ("vaddss") => avx_sc3!(vaddss, mem_d),
      ("vsubss") => avx_sc3!(vsubss, mem_d),
      ("vmulss") => avx_sc3!(vmulss, mem_d),
      ("vdivss") => avx_sc3!(vdivss, mem_d),
      ("vminss") => avx_sc3!(vminss, mem_d),
      ("vmaxss") => avx_sc3!(vmaxss, mem_d),
      ("vaddsd") => avx_sc3!(vaddsd, mem_q),
      ("vsubsd") => avx_sc3!(vsubsd, mem_q),
      ("vmulsd") => avx_sc3!(vmulsd, mem_q),
      ("vdivsd") => avx_sc3!(vdivsd, mem_q),
      ("vminsd") => avx_sc3!(vminsd, mem_q),
      ("vmaxsd") => avx_sc3!(vmaxsd, mem_q),
      ("vsqrtss") => avx_sc3!(vsqrtss, mem_d),
      ("vsqrtsd") => avx_sc3!(vsqrtsd, mem_q),
      ("vrcpss") => avx_sc3!(vrcpss, mem_d),
      ("vrsqrtss") => avx_sc3!(vrsqrtss, mem_d),
    ),

    ("vroundss", 4) | ("vroundsd", 4) => simd!(
      ("vroundss") => avx_sc3i!(vroundss, mem_d),
      ("vroundsd") => avx_sc3i!(vroundsd, mem_d),
    ),

    ("vpsllw", 3) | ("vpslld", 3) | ("vpsllq", 3) | ("vpsrlw", 3) | ("vpsrld", 3) | ("vpsrlq", 3) | ("vpsraw", 3) | ("vpsrad", 3) => simd!(
      ("vpsllw") => avx_sh!(vpsllw, mem_x, mem_y, mem_z),
      ("vpslld") => avx_sh!(vpslld, mem_x, mem_y, mem_z),
      ("vpsllq") => avx_sh!(vpsllq, mem_x, mem_y, mem_z),
      ("vpsrlw") => avx_sh!(vpsrlw, mem_x, mem_y, mem_z),
      ("vpsrld") => avx_sh!(vpsrld, mem_x, mem_y, mem_z),
      ("vpsrlq") => avx_sh!(vpsrlq, mem_x, mem_y, mem_z),
      ("vpsraw") => avx_sh!(vpsraw, mem_x, mem_y, mem_z),
      ("vpsrad") => avx_sh!(vpsrad, mem_x, mem_y, mem_z),
    ),
    ("vpslldq", 3) | ("vpsrldq", 3) => simd!(
      ("vpslldq") => avx_2i_reg!(vpslldq),
      ("vpsrldq") => avx_2i_reg!(vpsrldq),
    ),

    // AVX2 variable shifts: `op x/ymm, x/ymm, x/ymm/mem`.
    ("vpsllvd", 3) | ("vpsllvq", 3) | ("vpsrlvd", 3) | ("vpsrlvq", 3) | ("vpsravd", 3) | ("vpsravq", 3) => simd!(
      ("vpsllvd") => avx_x3o!(vpsllvd, mem_x, mem_y, mem_z),
      ("vpsllvq") => avx_x3o!(vpsllvq, mem_x, mem_y, mem_z),
      ("vpsrlvd") => avx_x3o!(vpsrlvd, mem_x, mem_y, mem_z),
      ("vpsrlvq") => avx_x3o!(vpsrlvq, mem_x, mem_y, mem_z),
      ("vpsravd") => avx_x3o!(vpsravd, mem_x, mem_y, mem_z),
      ("vpsravq") => avx_x3o!(vpsravq, mem_x, mem_y, mem_z),
    ),

    // vpmaskmovd/vpmaskmovq: load and store forms.
    ("vpmaskmovd", 3) | ("vpmaskmovq", 3) => simd!(
      ("vpmaskmovd") => avx_maskmov!(vpmaskmovd, mem_x, mem_y),
      ("vpmaskmovq") => avx_maskmov!(vpmaskmovq, mem_x, mem_y),
    ),

    // AVX-512 vpternlogd/vpternlogq: `op x/y/z, x/y/z, x/y/z/mem, imm8`.
    ("vpternlogd", 4) | ("vpternlogq", 4) => simd!(
      ("vpternlogd") => avx_3i!(vpternlogd, mem_x, mem_y, mem_z),
      ("vpternlogq") => avx_3i!(vpternlogq, mem_x, mem_y, mem_z),
    ),

    // AVX-512 vpcmp*/vpcmpu*: `op k, x/y/z, x/y/z/mem, imm8`.
    ("vpcmpb", 4) | ("vpcmpw", 4) | ("vpcmpd", 4) | ("vpcmpq", 4) | ("vpcmpub", 4) | ("vpcmpuw", 4) | ("vpcmpud", 4) | ("vpcmpuq", 4) => simd!(
      ("vpcmpb") => avx_3ik!(vpcmpb, mem_x, mem_y, mem_z),
      ("vpcmpw") => avx_3ik!(vpcmpw, mem_x, mem_y, mem_z),
      ("vpcmpd") => avx_3ik!(vpcmpd, mem_x, mem_y, mem_z),
      ("vpcmpq") => avx_3ik!(vpcmpq, mem_x, mem_y, mem_z),
      ("vpcmpub") => avx_3ik!(vpcmpub, mem_x, mem_y, mem_z),
      ("vpcmpuw") => avx_3ik!(vpcmpuw, mem_x, mem_y, mem_z),
      ("vpcmpud") => avx_3ik!(vpcmpud, mem_x, mem_y, mem_z),
      ("vpcmpuq") => avx_3ik!(vpcmpuq, mem_x, mem_y, mem_z),
    ),

    // AVX-512 vpermi2*/vpermt2*: `op x/y/z, x/y/z, x/y/z/mem`.
    ("vpermi2b", 3) | ("vpermi2w", 3) | ("vpermi2d", 3) | ("vpermi2q", 3) | ("vpermi2ps", 3) | ("vpermi2pd", 3) | ("vpermt2b", 3) | ("vpermt2w", 3) | ("vpermt2d", 3) | ("vpermt2q", 3) | ("vpermt2ps", 3) | ("vpermt2pd", 3) => simd!(
      ("vpermi2b") => avx_x3o!(vpermi2b, mem_x, mem_y, mem_z),
      ("vpermi2w") => avx_x3o!(vpermi2w, mem_x, mem_y, mem_z),
      ("vpermi2d") => avx_x3o!(vpermi2d, mem_x, mem_y, mem_z),
      ("vpermi2q") => avx_x3o!(vpermi2q, mem_x, mem_y, mem_z),
      ("vpermi2ps") => avx_x3o!(vpermi2ps, mem_x, mem_y, mem_z),
      ("vpermi2pd") => avx_x3o!(vpermi2pd, mem_x, mem_y, mem_z),
      ("vpermt2b") => avx_x3o!(vpermt2b, mem_x, mem_y, mem_z),
      ("vpermt2w") => avx_x3o!(vpermt2w, mem_x, mem_y, mem_z),
      ("vpermt2d") => avx_x3o!(vpermt2d, mem_x, mem_y, mem_z),
      ("vpermt2q") => avx_x3o!(vpermt2q, mem_x, mem_y, mem_z),
      ("vpermt2ps") => avx_x3o!(vpermt2ps, mem_x, mem_y, mem_z),
      ("vpermt2pd") => avx_x3o!(vpermt2pd, mem_x, mem_y, mem_z),
    ),

    // AVX-512 vshufi*/vshuff*: `op y/z, y/z, y/z/mem, imm8` (no xmm form).
    ("vshufi32x4", 4) | ("vshufi64x2", 4) | ("vshuff32x4", 4) | ("vshuff64x2", 4) => simd!(
      ("vshufi32x4") => avx_3i_yz!(vshufi32x4, mem_y, mem_z),
      ("vshufi64x2") => avx_3i_yz!(vshufi64x2, mem_y, mem_z),
      ("vshuff32x4") => avx_3i_yz!(vshuff32x4, mem_y, mem_z),
      ("vshuff64x2") => avx_3i_yz!(vshuff64x2, mem_y, mem_z),
    ),

    // AVX-512 narrowing stores vpmov*: `op xmm/ymm/mem, xmm/ymm/zmm`.
    ("vpmovdb", 2) | ("vpmovsdb", 2) | ("vpmovusdb", 2) | ("vpmovqb", 2) | ("vpmovsqb", 2) | ("vpmovusqb", 2) | ("vpmovqw", 2) | ("vpmovsqw", 2) | ("vpmovusqw", 2) | ("vpmovdw", 2) | ("vpmovsdw", 2) | ("vpmovusdw", 2) | ("vpmovqd", 2) | ("vpmovsqd", 2) | ("vpmovusqd", 2) | ("vpmovwb", 2) | ("vpmovswb", 2) | ("vpmovuswb", 2) => simd!(
      ("vpmovdb") => avx_pmovs!(vpmovdb, no),
      ("vpmovsdb") => avx_pmovs!(vpmovsdb, no),
      ("vpmovusdb") => avx_pmovs!(vpmovusdb, no),
      ("vpmovqb") => avx_pmovs!(vpmovqb, no),
      ("vpmovsqb") => avx_pmovs!(vpmovsqb, no),
      ("vpmovusqb") => avx_pmovs!(vpmovusqb, no),
      ("vpmovqw") => avx_pmovs!(vpmovqw, no),
      ("vpmovsqw") => avx_pmovs!(vpmovsqw, no),
      ("vpmovusqw") => avx_pmovs!(vpmovusqw, no),
      ("vpmovdw") => avx_pmovs!(vpmovdw, yes),
      ("vpmovsdw") => avx_pmovs!(vpmovsdw, yes),
      ("vpmovusdw") => avx_pmovs!(vpmovusdw, yes),
      ("vpmovqd") => avx_pmovs!(vpmovqd, yes),
      ("vpmovsqd") => avx_pmovs!(vpmovsqd, yes),
      ("vpmovusqd") => avx_pmovs!(vpmovusqd, yes),
      ("vpmovwb") => avx_pmovs!(vpmovwb, yes),
      ("vpmovswb") => avx_pmovs!(vpmovswb, yes),
      ("vpmovuswb") => avx_pmovs!(vpmovuswb, yes),
    ),

    ("vptest", 2) | ("vtestps", 2) | ("vtestpd", 2) => simd!(
      ("vptest") => avx_test2!(vptest, mem_x, mem_y),
      ("vtestps") => avx_test2!(vtestps, mem_x, mem_y),
      ("vtestpd") => avx_test2!(vtestpd, mem_x, mem_y),
    ),

    ("vphminposuw", 2) => simd!(
      ("vphminposuw") => sse_x2!(vphminposuw, mem_x),
    ),

    ("vmovd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), r32(o1)) {
        a.vmovd(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), rx(o1)) {
        a.vmovd(s, d)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), mem_d(o1)) {
        a.vmovd(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), rx(o1)) {
        a.vmovd(s, m)?;
        return Ok(());
      }
      Err(format!("invalid vmovd operands: {}, {}", o0, o1).into())
    }
    ("vmovq", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), r64(o1)) {
        a.vmovq(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), rx(o1)) {
        a.vmovq(s, d)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.vmovq(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), mem_q(o1)) {
        a.vmovq(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), rx(o1)) {
        a.vmovq(s, m)?;
        return Ok(());
      }
      Err(format!("invalid vmovq operands: {}, {}", o0, o1).into())
    }
    ("vmovss", 2) | ("vmovss", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_d(o1)) {
        a.vmovss(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), rx(o1)) {
        a.vmovss(m, s)?;
        return Ok(());
      }
      if n == 2 {
        if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
          a.vmovss_3(d, d, s)?;
          return Ok(());
        }
      } else {
        let o2 = &operands[2];
        if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
          a.vmovss_3(d, s1, s2)?;
          return Ok(());
        }
      }
      Err(format!("invalid vmovss operands: {}", operands.join(", ")).into())
    }
    ("vmovsd", 2) | ("vmovsd", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_q(o1)) {
        a.vmovsd(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), rx(o1)) {
        a.vmovsd(m, s)?;
        return Ok(());
      }
      if n == 2 {
        if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
          a.vmovsd_3(d, d, s)?;
          return Ok(());
        }
      } else {
        let o2 = &operands[2];
        if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) {
          a.vmovsd_3(d, s1, s2)?;
          return Ok(());
        }
      }
      Err(format!("invalid vmovsd operands: {}", operands.join(", ")).into())
    }

    ("vmovmskps", 2) | ("vmovmskpd", 2) | ("vpmovmskb", 2) => simd!(
      ("vmovmskps") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (r32(o0), rx(o1)) { a.vmovmskps(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r64(o0), rx(o1)) { a.vmovmskps(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r32(o0), ry(o1)) { a.vmovmskps(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r64(o0), ry(o1)) { a.vmovmskps(d, s)?; return Ok(()); }
        Err(format!("invalid vmovmskps operands: {}, {}", o0, o1).into())
      },
      ("vmovmskpd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (r32(o0), rx(o1)) { a.vmovmskpd(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r64(o0), rx(o1)) { a.vmovmskpd(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r32(o0), ry(o1)) { a.vmovmskpd(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r64(o0), ry(o1)) { a.vmovmskpd(d, s)?; return Ok(()); }
        Err(format!("invalid vmovmskpd operands: {}, {}", o0, o1).into())
      },
      ("vpmovmskb") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (r32(o0), rx(o1)) { a.vpmovmskb(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r64(o0), rx(o1)) { a.vpmovmskb(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r32(o0), ry(o1)) { a.vpmovmskb(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r64(o0), ry(o1)) { a.vpmovmskb(d, s)?; return Ok(()); }
        Err(format!("invalid vpmovmskb operands: {}, {}", o0, o1).into())
      },
    ),

    ("vpbroadcastb", 2) | ("vpbroadcastw", 2) | ("vpbroadcastd", 2) | ("vpbroadcastq", 2) => simd!(
      ("vpbroadcastb") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (rx(o0), r32(o1)) { a.vpbroadcastb(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (ry(o0), r32(o1)) { a.vpbroadcastb(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rz(o0), r32(o1)) { a.vpbroadcastb(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rx(o0), rx(o1)) { a.vpbroadcastb(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (ry(o0), rx(o1)) { a.vpbroadcastb(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rz(o0), rx(o1)) { a.vpbroadcastb(d, s)?; return Ok(()); }
        if let (Some(d), Some(m)) = (rx(o0), mem_b(o1)) { a.vpbroadcastb(d, m)?; return Ok(()); }
        if let (Some(d), Some(m)) = (ry(o0), mem_b(o1)) { a.vpbroadcastb(d, m)?; return Ok(()); }
        if let (Some(d), Some(m)) = (rz(o0), mem_b(o1)) { a.vpbroadcastb(d, m)?; return Ok(()); }
        Err(format!("invalid vpbroadcastb operands: {}, {}", o0, o1).into())
      },
      ("vpbroadcastw") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (rx(o0), r32(o1)) { a.vpbroadcastw(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (ry(o0), r32(o1)) { a.vpbroadcastw(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rz(o0), r32(o1)) { a.vpbroadcastw(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rx(o0), rx(o1)) { a.vpbroadcastw(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (ry(o0), rx(o1)) { a.vpbroadcastw(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rz(o0), rx(o1)) { a.vpbroadcastw(d, s)?; return Ok(()); }
        if let (Some(d), Some(m)) = (rx(o0), mem_w(o1)) { a.vpbroadcastw(d, m)?; return Ok(()); }
        if let (Some(d), Some(m)) = (ry(o0), mem_w(o1)) { a.vpbroadcastw(d, m)?; return Ok(()); }
        if let (Some(d), Some(m)) = (rz(o0), mem_w(o1)) { a.vpbroadcastw(d, m)?; return Ok(()); }
        Err(format!("invalid vpbroadcastw operands: {}, {}", o0, o1).into())
      },
      ("vpbroadcastd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (rx(o0), r32(o1)) { a.vpbroadcastd(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (ry(o0), r32(o1)) { a.vpbroadcastd(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rz(o0), r32(o1)) { a.vpbroadcastd(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rx(o0), rx(o1)) { a.vpbroadcastd(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (ry(o0), rx(o1)) { a.vpbroadcastd(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rz(o0), rx(o1)) { a.vpbroadcastd(d, s)?; return Ok(()); }
        if let (Some(d), Some(m)) = (rx(o0), mem_d(o1)) { a.vpbroadcastd(d, m)?; return Ok(()); }
        if let (Some(d), Some(m)) = (ry(o0), mem_d(o1)) { a.vpbroadcastd(d, m)?; return Ok(()); }
        if let (Some(d), Some(m)) = (rz(o0), mem_d(o1)) { a.vpbroadcastd(d, m)?; return Ok(()); }
        Err(format!("invalid vpbroadcastd operands: {}, {}", o0, o1).into())
      },
      ("vpbroadcastq") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (rx(o0), r64(o1)) { a.vpbroadcastq(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (ry(o0), r64(o1)) { a.vpbroadcastq(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rz(o0), r64(o1)) { a.vpbroadcastq(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rx(o0), rx(o1)) { a.vpbroadcastq(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (ry(o0), rx(o1)) { a.vpbroadcastq(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (rz(o0), rx(o1)) { a.vpbroadcastq(d, s)?; return Ok(()); }
        if let (Some(d), Some(m)) = (rx(o0), mem_q(o1)) { a.vpbroadcastq(d, m)?; return Ok(()); }
        if let (Some(d), Some(m)) = (ry(o0), mem_q(o1)) { a.vpbroadcastq(d, m)?; return Ok(()); }
        if let (Some(d), Some(m)) = (rz(o0), mem_q(o1)) { a.vpbroadcastq(d, m)?; return Ok(()); }
        Err(format!("invalid vpbroadcastq operands: {}, {}", o0, o1).into())
      },
    ),

    ("vmovntps", 2) | ("vmovntpd", 2) | ("vmovntdq", 2) => simd!(
      ("vmovntps") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(m), Some(s)) = (mem_a(o0), rx(o1)) { a.vmovntps(m, s)?; return Ok(()); }
        if let (Some(m), Some(s)) = (mem_a(o0), ry(o1)) { a.vmovntps(m, s)?; return Ok(()); }
        if let (Some(m), Some(s)) = (mem_a(o0), rz(o1)) { a.vmovntps(m, s)?; return Ok(()); }
        Err(format!("invalid vmovntps operands: {}, {}", o0, o1).into())
      },
      ("vmovntpd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(m), Some(s)) = (mem_a(o0), rx(o1)) { a.vmovntpd(m, s)?; return Ok(()); }
        if let (Some(m), Some(s)) = (mem_a(o0), ry(o1)) { a.vmovntpd(m, s)?; return Ok(()); }
        if let (Some(m), Some(s)) = (mem_a(o0), rz(o1)) { a.vmovntpd(m, s)?; return Ok(()); }
        Err(format!("invalid vmovntpd operands: {}, {}", o0, o1).into())
      },
      ("vmovntdq") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(m), Some(s)) = (mem_a(o0), rx(o1)) { a.vmovntdq(m, s)?; return Ok(()); }
        if let (Some(m), Some(s)) = (mem_a(o0), ry(o1)) { a.vmovntdq(m, s)?; return Ok(()); }
        if let (Some(m), Some(s)) = (mem_a(o0), rz(o1)) { a.vmovntdq(m, s)?; return Ok(()); }
        Err(format!("invalid vmovntdq operands: {}, {}", o0, o1).into())
      },
    ),
    ("vmovntdqa", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
        a.vmovntdqa(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), mem_a(o1)) {
        a.vmovntdqa(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), mem_a(o1)) {
        a.vmovntdqa(d, m)?;
        return Ok(());
      }
      Err(format!("invalid vmovntdqa operands: {}, {}", o0, o1).into())
    }

    ("vbroadcastss", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.vbroadcastss(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (ry(o0), rx(o1)) {
        a.vbroadcastss(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), rx(o1)) {
        a.vbroadcastss(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
        a.vbroadcastss(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), mem_a(o1)) {
        a.vbroadcastss(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), mem_a(o1)) {
        a.vbroadcastss(d, m)?;
        return Ok(());
      }
      Err(format!("invalid vbroadcastss operands: {}, {}", o0, o1).into())
    }
    ("vbroadcastsd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (ry(o0), rx(o1)) {
        a.vbroadcastsd(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rz(o0), rx(o1)) {
        a.vbroadcastsd(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (ry(o0), mem_q(o1)) {
        a.vbroadcastsd(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rz(o0), mem_q(o1)) {
        a.vbroadcastsd(d, m)?;
        return Ok(());
      }
      Err(format!("invalid vbroadcastsd operands: {}, {}", o0, o1).into())
    }
    ("vbroadcastf128", 2) | ("vbroadcasti128", 2) => simd!(
      ("vbroadcastf128") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(m)) = (ry(o0), mem_x(o1)) { a.vbroadcastf128(d, m)?; return Ok(()); }
        Err(format!("invalid vbroadcastf128 operands: {}, {}", o0, o1).into())
      },
      ("vbroadcasti128") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(m)) = (ry(o0), mem_x(o1)) { a.vbroadcasti128(d, m)?; return Ok(()); }
        Err(format!("invalid vbroadcasti128 operands: {}, {}", o0, o1).into())
      },
    ),

    ("vinsertf128", 4) | ("vinserti128", 4) => simd!(
      ("vinsertf128") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(i)) = (ry(o0), ry(o1), rx(o2), imm_u8(o3)) { a.vinsertf128(d, s1, s2, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(i)) = (ry(o0), ry(o1), mem_x(o2), imm_u8(o3)) { a.vinsertf128(d, s1, m, i as i32)?; return Ok(()); }
        Err(format!("invalid vinsertf128 operands: {}", operands.join(", ")).into())
      },
      ("vinserti128") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(i)) = (ry(o0), ry(o1), rx(o2), imm_u8(o3)) { a.vinserti128(d, s1, s2, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(i)) = (ry(o0), ry(o1), mem_x(o2), imm_u8(o3)) { a.vinserti128(d, s1, m, i as i32)?; return Ok(()); }
        Err(format!("invalid vinserti128 operands: {}", operands.join(", ")).into())
      },
    ),
    ("vextractf128", 3) | ("vextracti128", 3) => simd!(
      ("vextractf128") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s), Some(i)) = (rx(o0), ry(o1), imm_u8(o2)) { a.vextractf128(d, s, i as i32)?; return Ok(()); }
        if let (Some(m), Some(s), Some(i)) = (mem_x(o0), ry(o1), imm_u8(o2)) { a.vextractf128(m, s, i as i32)?; return Ok(()); }
        Err(format!("invalid vextractf128 operands: {}", operands.join(", ")).into())
      },
      ("vextracti128") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s), Some(i)) = (rx(o0), ry(o1), imm_u8(o2)) { a.vextracti128(d, s, i as i32)?; return Ok(()); }
        if let (Some(m), Some(s), Some(i)) = (mem_x(o0), ry(o1), imm_u8(o2)) { a.vextracti128(m, s, i as i32)?; return Ok(()); }
        Err(format!("invalid vextracti128 operands: {}", operands.join(", ")).into())
      },
    ),
    ("vperm2f128", 4) | ("vperm2i128", 4) => simd!(
      ("vperm2f128") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(i)) = (ry(o0), ry(o1), ry(o2), imm_u8(o3)) { a.vperm2f128(d, s1, s2, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(i)) = (ry(o0), ry(o1), mem_y(o2), imm_u8(o3)) { a.vperm2f128(d, s1, m, i as i32)?; return Ok(()); }
        Err(format!("invalid vperm2f128 operands: {}", operands.join(", ")).into())
      },
      ("vperm2i128") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(i)) = (ry(o0), ry(o1), ry(o2), imm_u8(o3)) { a.vperm2i128(d, s1, s2, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(i)) = (ry(o0), ry(o1), mem_y(o2), imm_u8(o3)) { a.vperm2i128(d, s1, m, i as i32)?; return Ok(()); }
        Err(format!("invalid vperm2i128 operands: {}", operands.join(", ")).into())
      },
    ),

    ("vpinsrb", 4) | ("vpinsrw", 4) | ("vpinsrd", 4) | ("vpinsrq", 4) => simd!(
      ("vpinsrb") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), r32(o2), imm_u8(o3)) { a.vpinsrb(d, s1, s2, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), mem_b(o2), imm_u8(o3)) { a.vpinsrb(d, s1, m, i as i32)?; return Ok(()); }
        Err(format!("invalid vpinsrb operands: {}", operands.join(", ")).into())
      },
      ("vpinsrw") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), r32(o2), imm_u8(o3)) { a.vpinsrw(d, s1, s2, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), mem_w(o2), imm_u8(o3)) { a.vpinsrw(d, s1, m, i as i32)?; return Ok(()); }
        Err(format!("invalid vpinsrw operands: {}", operands.join(", ")).into())
      },
      ("vpinsrd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), r32(o2), imm_u8(o3)) { a.vpinsrd(d, s1, s2, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), mem_d(o2), imm_u8(o3)) { a.vpinsrd(d, s1, m, i as i32)?; return Ok(()); }
        Err(format!("invalid vpinsrd operands: {}", operands.join(", ")).into())
      },
      ("vpinsrq") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), r64(o2), imm_u8(o3)) { a.vpinsrq(d, s1, s2, i as i32)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), mem_q(o2), imm_u8(o3)) { a.vpinsrq(d, s1, m, i as i32)?; return Ok(()); }
        Err(format!("invalid vpinsrq operands: {}", operands.join(", ")).into())
      },
    ),
    ("vpextrb", 3) | ("vpextrw", 3) | ("vpextrd", 3) | ("vpextrq", 3) => simd!(
      ("vpextrb") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s), Some(i)) = (r32(o0), rx(o1), imm_u8(o2)) { a.vpextrb(d, s, i as i32)?; return Ok(()); }
        if let (Some(m), Some(s), Some(i)) = (mem_b(o0), rx(o1), imm_u8(o2)) { a.vpextrb(m, s, i as i32)?; return Ok(()); }
        Err(format!("invalid vpextrb operands: {}", operands.join(", ")).into())
      },
      ("vpextrw") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s), Some(i)) = (r32(o0), rx(o1), imm_u8(o2)) { a.vpextrw(d, s, i as i32)?; return Ok(()); }
        if let (Some(m), Some(s), Some(i)) = (mem_w(o0), rx(o1), imm_u8(o2)) { a.vpextrw(m, s, i as i32)?; return Ok(()); }
        Err(format!("invalid vpextrw operands: {}", operands.join(", ")).into())
      },
      ("vpextrd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s), Some(i)) = (r32(o0), rx(o1), imm_u8(o2)) { a.vpextrd(d, s, i as i32)?; return Ok(()); }
        if let (Some(m), Some(s), Some(i)) = (mem_d(o0), rx(o1), imm_u8(o2)) { a.vpextrd(m, s, i as i32)?; return Ok(()); }
        Err(format!("invalid vpextrd operands: {}", operands.join(", ")).into())
      },
      ("vpextrq") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s), Some(i)) = (r64(o0), rx(o1), imm_u8(o2)) { a.vpextrq(d, s, i as i32)?; return Ok(()); }
        if let (Some(m), Some(s), Some(i)) = (mem_q(o0), rx(o1), imm_u8(o2)) { a.vpextrq(m, s, i as i32)?; return Ok(()); }
        Err(format!("invalid vpextrq operands: {}", operands.join(", ")).into())
      },
    ),

    ("vinsertps", 4) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      let o3 = &operands[3];
      if let (Some(d), Some(s1), Some(s2), Some(i)) = (rx(o0), rx(o1), rx(o2), imm_u8(o3)) {
        a.vinsertps(d, s1, s2, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s1), Some(m), Some(i)) = (rx(o0), rx(o1), mem_d(o2), imm_u8(o3)) {
        a.vinsertps(d, s1, m, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid vinsertps operands: {}", operands.join(", ")).into())
    }
    ("vextractps", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      if let (Some(d), Some(s), Some(i)) = (r32(o0), rx(o1), imm_u8(o2)) {
        a.vextractps(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(s), Some(i)) = (r64(o0), rx(o1), imm_u8(o2)) {
        a.vextractps(d, s, i as i32)?;
        return Ok(());
      }
      if let (Some(m), Some(s), Some(i)) = (mem_d(o0), rx(o1), imm_u8(o2)) {
        a.vextractps(m, s, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid vextractps operands: {}", operands.join(", ")).into())
    }

    ("vblendvps", 4) | ("vblendvpd", 4) | ("vpblendvb", 4) => simd!(
      ("vblendvps") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(mk)) = (rx(o0), rx(o1), rx(o2), rx(o3)) { a.vblendvps(d, s1, s2, mk)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(mk)) = (rx(o0), rx(o1), mem_x(o2), rx(o3)) { a.vblendvps(d, s1, m, mk)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(s2), Some(mk)) = (ry(o0), ry(o1), ry(o2), ry(o3)) { a.vblendvps(d, s1, s2, mk)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(mk)) = (ry(o0), ry(o1), mem_y(o2), ry(o3)) { a.vblendvps(d, s1, m, mk)?; return Ok(()); }
        Err(format!("invalid vblendvps operands: {}", operands.join(", ")).into())
      },
      ("vblendvpd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(mk)) = (rx(o0), rx(o1), rx(o2), rx(o3)) { a.vblendvpd(d, s1, s2, mk)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(mk)) = (rx(o0), rx(o1), mem_x(o2), rx(o3)) { a.vblendvpd(d, s1, m, mk)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(s2), Some(mk)) = (ry(o0), ry(o1), ry(o2), ry(o3)) { a.vblendvpd(d, s1, s2, mk)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(mk)) = (ry(o0), ry(o1), mem_y(o2), ry(o3)) { a.vblendvpd(d, s1, m, mk)?; return Ok(()); }
        Err(format!("invalid vblendvpd operands: {}", operands.join(", ")).into())
      },
      ("vpblendvb") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        let o3 = &operands[3];
        if let (Some(d), Some(s1), Some(s2), Some(mk)) = (rx(o0), rx(o1), rx(o2), rx(o3)) { a.vpblendvb(d, s1, s2, mk)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m), Some(mk)) = (rx(o0), rx(o1), mem_x(o2), rx(o3)) { a.vpblendvb(d, s1, m, mk)?; return Ok(()); }
        Err(format!("invalid vpblendvb operands: {}", operands.join(", ")).into())
      },
    ),

    ("vcvtsi2ss", 2) | ("vcvtsi2ss", 3) | ("vcvtsi2sd", 2) | ("vcvtsi2sd", 3) => simd!(
      ("vcvtsi2ss") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if n == 3 {
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), r32(o2)) { a.vcvtsi2ss(d, s1, s2)?; return Ok(()); }
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), r64(o2)) { a.vcvtsi2ss(d, s1, s2)?; return Ok(()); }
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_d(o2)) { a.vcvtsi2ss(d, s1, m)?; return Ok(()); }
        } else {
          if let (Some(d), Some(s2)) = (rx(o0), r32(o1)) { a.vcvtsi2ss(d, d, s2)?; return Ok(()); }
          if let (Some(d), Some(s2)) = (rx(o0), r64(o1)) { a.vcvtsi2ss(d, d, s2)?; return Ok(()); }
          if let (Some(d), Some(m)) = (rx(o0), mem_d(o1)) { a.vcvtsi2ss(d, d, m)?; return Ok(()); }
        }
        Err(format!("invalid vcvtsi2ss operands: {}", operands.join(", ")).into())
      },
      ("vcvtsi2sd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if n == 3 {
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), r32(o2)) { a.vcvtsi2sd(d, s1, s2)?; return Ok(()); }
          if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), r64(o2)) { a.vcvtsi2sd(d, s1, s2)?; return Ok(()); }
          if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_q(o2)) { a.vcvtsi2sd(d, s1, m)?; return Ok(()); }
        } else {
          if let (Some(d), Some(s2)) = (rx(o0), r32(o1)) { a.vcvtsi2sd(d, d, s2)?; return Ok(()); }
          if let (Some(d), Some(s2)) = (rx(o0), r64(o1)) { a.vcvtsi2sd(d, d, s2)?; return Ok(()); }
          if let (Some(d), Some(m)) = (rx(o0), mem_q(o1)) { a.vcvtsi2sd(d, d, m)?; return Ok(()); }
        }
        Err(format!("invalid vcvtsi2sd operands: {}", operands.join(", ")).into())
      },
    ),

    ("vcvtss2si", 2) | ("vcvtsd2si", 2) | ("vcvttss2si", 2) | ("vcvttsd2si", 2) => simd!(
      ("vcvtss2si") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (r32(o0), rx(o1)) { a.vcvtss2si(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r64(o0), rx(o1)) { a.vcvtss2si(d, s)?; return Ok(()); }
        Err(format!("invalid vcvtss2si operands: {}, {}", o0, o1).into())
      },
      ("vcvtsd2si") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (r32(o0), rx(o1)) { a.vcvtsd2si(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r64(o0), rx(o1)) { a.vcvtsd2si(d, s)?; return Ok(()); }
        Err(format!("invalid vcvtsd2si operands: {}, {}", o0, o1).into())
      },
      ("vcvttss2si") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (r32(o0), rx(o1)) { a.vcvttss2si(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r64(o0), rx(o1)) { a.vcvttss2si(d, s)?; return Ok(()); }
        Err(format!("invalid vcvttss2si operands: {}, {}", o0, o1).into())
      },
      ("vcvttsd2si") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        if let (Some(d), Some(s)) = (r32(o0), rx(o1)) { a.vcvttsd2si(d, s)?; return Ok(()); }
        if let (Some(d), Some(s)) = (r64(o0), rx(o1)) { a.vcvttsd2si(d, s)?; return Ok(()); }
        Err(format!("invalid vcvttsd2si operands: {}, {}", o0, o1).into())
      },
    ),

    ("vcvtss2sd", 3) | ("vcvtsd2ss", 3) => simd!(
      ("vcvtss2sd") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) { a.vcvtss2sd(d, s1, s2)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_d(o2)) { a.vcvtss2sd(d, s1, m)?; return Ok(()); }
        Err(format!("invalid vcvtss2sd operands: {}", operands.join(", ")).into())
      },
      ("vcvtsd2ss") => {
        let o0 = &operands[0];
        let o1 = &operands[1];
        let o2 = &operands[2];
        if let (Some(d), Some(s1), Some(s2)) = (rx(o0), rx(o1), rx(o2)) { a.vcvtsd2ss(d, s1, s2)?; return Ok(()); }
        if let (Some(d), Some(s1), Some(m)) = (rx(o0), rx(o1), mem_q(o2)) { a.vcvtsd2ss(d, s1, m)?; return Ok(()); }
        Err(format!("invalid vcvtsd2ss operands: {}", operands.join(", ")).into())
      },
    ),

    ("vcvtps2pd", 2) | ("vcvtdq2pd", 2) | ("vcvtps2qq", 2) => simd!(
      ("vcvtps2pd") => avx_cvt_wide!(vcvtps2pd, mem_a, mem_a, mem_a),
      ("vcvtdq2pd") => avx_cvt_wide!(vcvtdq2pd, mem_a, mem_a, mem_a),
      ("vcvtps2qq") => avx_cvt_wide!(vcvtps2qq, mem_a, mem_a, mem_a),
    ),
    ("vcvtpd2ps", 2) | ("vcvtpd2dq", 2) | ("vcvttpd2dq", 2) | ("vcvtqq2ps", 2) => simd!(
      ("vcvtpd2ps") => avx_cvt_narrow!(vcvtpd2ps, mem_a, mem_a),
      ("vcvtpd2dq") => avx_cvt_narrow!(vcvtpd2dq, mem_a, mem_a),
      ("vcvttpd2dq") => avx_cvt_narrow!(vcvttpd2dq, mem_a, mem_a),
      ("vcvtqq2ps") => avx_cvt_narrow!(vcvtqq2ps, mem_a, mem_a),
    ),
    ("vcvtps2dq", 2) | ("vcvttps2dq", 2) | ("vcvtdq2ps", 2) | ("vcvtqq2pd", 2) | ("vcvtpd2qq", 2) => simd!(
      ("vcvtps2dq") => avx_cvt_same!(vcvtps2dq, mem_a, mem_a, mem_a),
      ("vcvttps2dq") => avx_cvt_same!(vcvttps2dq, mem_a, mem_a, mem_a),
      ("vcvtdq2ps") => avx_cvt_same!(vcvtdq2ps, mem_a, mem_a, mem_a),
      ("vcvtqq2pd") => avx_cvt_same!(vcvtqq2pd, mem_a, mem_a, mem_a),
      ("vcvtpd2qq") => avx_cvt_same!(vcvtpd2qq, mem_a, mem_a, mem_a),
    ),

    ("vpmovzxbd", 2) | ("vpmovsxbd", 2) => simd!(
      ("vpmovzxbd") => avx_pmov!(vpmovzxbd, rx),
      ("vpmovsxbd") => avx_pmov!(vpmovsxbd, rx),
    ),
    ("vpmovzxbw", 2) | ("vpmovsxbw", 2) | ("vpmovzxwd", 2) | ("vpmovsxwd", 2) | ("vpmovzxdq", 2) | ("vpmovsxdq", 2) => simd!(
      ("vpmovzxbw") => avx_pmov!(vpmovzxbw, ry),
      ("vpmovsxbw") => avx_pmov!(vpmovsxbw, ry),
      ("vpmovzxwd") => avx_pmov!(vpmovzxwd, ry),
      ("vpmovsxwd") => avx_pmov!(vpmovsxwd, ry),
      ("vpmovzxdq") => avx_pmov!(vpmovzxdq, ry),
      ("vpmovsxdq") => avx_pmov!(vpmovsxdq, ry),
    ),

    ("vzeroupper", 0) => {
      a.vzeroupper()?;
      Ok(())
    }
    ("vzeroall", 0) => {
      a.vzeroall()?;
      Ok(())
    }

    // ======================= K-registers (AVX-512) =======================
    ("kmovb", 2) | ("kmovw", 2) | ("kmovd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rk(o0), rk(o1)) {
        a.kmovb(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rk(o0), r32(o1)) {
        a.kmovb(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), rk(o1)) {
        a.kmovb(s, d)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rk(o0), mem_a(o1)) {
        a.kmovb(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), rk(o1)) {
        a.kmovb(s, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into())
    }
    ("kmovq", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rk(o0), rk(o1)) {
        a.kmovq(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (rk(o0), r64(o1)) {
        a.kmovq(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), rk(o1)) {
        a.kmovq(s, d)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rk(o0), mem_a(o1)) {
        a.kmovq(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), rk(o1)) {
        a.kmovq(s, m)?;
        return Ok(());
      }
      Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into())
    }
    ("knotb", 2) | ("knotw", 2) | ("knotd", 2) | ("knotq", 2) => simd!(
      ("knotb") => kreg2!(knotb),
      ("knotw") => kreg2!(knotw),
      ("knotd") => kreg2!(knotd),
      ("knotq") => kreg2!(knotq),
    ),
    ("kandb", 3) | ("kandw", 3) | ("kandd", 3) | ("kandq", 3) | ("kandnb", 3) | ("kandnw", 3) | ("kandnd", 3) | ("kandnq", 3) | ("korb", 3) | ("korw", 3) | ("kord", 3) | ("korq", 3) | ("kxorb", 3) | ("kxorw", 3) | ("kxord", 3) | ("kxorq", 3) | ("kxnorb", 3) | ("kxnorw", 3) | ("kxnord", 3) | ("kxnorq", 3) | ("kaddb", 3) | ("kaddw", 3) | ("kaddd", 3) | ("kaddq", 3) | ("kunpckbw", 3) | ("kunpckwd", 3) | ("kunpckdq", 3) => simd!(
      ("kandb") => kreg3!(kandb),
      ("kandw") => kreg3!(kandw),
      ("kandd") => kreg3!(kandd),
      ("kandq") => kreg3!(kandq),
      ("kandnb") => kreg3!(kandnb),
      ("kandnw") => kreg3!(kandnw),
      ("kandnd") => kreg3!(kandnd),
      ("kandnq") => kreg3!(kandnq),
      ("korb") => kreg3!(korb),
      ("korw") => kreg3!(korw),
      ("kord") => kreg3!(kord),
      ("korq") => kreg3!(korq),
      ("kxorb") => kreg3!(kxorb),
      ("kxorw") => kreg3!(kxorw),
      ("kxord") => kreg3!(kxord),
      ("kxorq") => kreg3!(kxorq),
      ("kxnorb") => kreg3!(kxnorb),
      ("kxnorw") => kreg3!(kxnorw),
      ("kxnord") => kreg3!(kxnord),
      ("kxnorq") => kreg3!(kxnorq),
      ("kaddb") => kreg3!(kaddb),
      ("kaddw") => kreg3!(kaddw),
      ("kaddd") => kreg3!(kaddd),
      ("kaddq") => kreg3!(kaddq),
      ("kunpckbw") => kreg3!(kunpckbw),
      ("kunpckwd") => kreg3!(kunpckwd),
      ("kunpckdq") => kreg3!(kunpckdq),
    ),
    ("kshiftlb", 3) | ("kshiftlw", 3) | ("kshiftld", 3) | ("kshiftlq", 3) | ("kshiftrb", 3) | ("kshiftrw", 3) | ("kshiftrd", 3) | ("kshiftrq", 3) => simd!(
      ("kshiftlb") => kreg2i!(kshiftlb),
      ("kshiftlw") => kreg2i!(kshiftlw),
      ("kshiftld") => kreg2i!(kshiftld),
      ("kshiftlq") => kreg2i!(kshiftlq),
      ("kshiftrb") => kreg2i!(kshiftrb),
      ("kshiftrw") => kreg2i!(kshiftrw),
      ("kshiftrd") => kreg2i!(kshiftrd),
      ("kshiftrq") => kreg2i!(kshiftrq),
    ),
    ("ktestb", 2) | ("ktestw", 2) | ("ktestd", 2) | ("ktestq", 2) | ("kortestb", 2) | ("kortestw", 2) | ("kortestd", 2) | ("kortestq", 2) => simd!(
      ("ktestb") => kreg2!(ktestb),
      ("ktestw") => kreg2!(ktestw),
      ("ktestd") => kreg2!(ktestd),
      ("ktestq") => kreg2!(ktestq),
      ("kortestb") => kreg2!(kortestb),
      ("kortestw") => kreg2!(kortestw),
      ("kortestd") => kreg2!(kortestd),
      ("kortestq") => kreg2!(kortestq),
    ),

    // ======================= XOP (AMD) =======================
    ("vfrczpd", 2) | ("vfrczps", 2) => simd!(
      ("vfrczpd") => xop_x2!(vfrczpd),
      ("vfrczps") => xop_x2!(vfrczps),
    ),
    ("vfrczsd", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.vfrczsd(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), mem_x(o1)) {
        a.vfrczsd(d, m)?;
        return Ok(());
      }
      Err(format!("invalid vfrczsd operands: {}, {}", o0, o1).into())
    }
    ("vfrczss", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.vfrczss(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rx(o0), mem_x(o1)) {
        a.vfrczss(d, m)?;
        return Ok(());
      }
      Err(format!("invalid vfrczss operands: {}, {}", o0, o1).into())
    }
    ("vpcmov", 4) => xop_x4!(vpcmov),
    ("vpperm", 4) => xop_x4!(vpperm),
    ("vpmacssdd", 4) | ("vpmacssdqh", 4) | ("vpmacssdql", 4) | ("vpmacsswd", 4) | ("vpmacssww", 4) | ("vpmacsdd", 4) | ("vpmacsdqh", 4) | ("vpmacsdql", 4) | ("vpmacswd", 4) | ("vpmacsww", 4) => simd!(
      ("vpmacssdd") => xop_x4_2!(vpmacssdd),
      ("vpmacssdqh") => xop_x4_2!(vpmacssdqh),
      ("vpmacssdql") => xop_x4_2!(vpmacssdql),
      ("vpmacsswd") => xop_x4_2!(vpmacsswd),
      ("vpmacssww") => xop_x4_2!(vpmacssww),
      ("vpmacsdd") => xop_x4_2!(vpmacsdd),
      ("vpmacsdqh") => xop_x4_2!(vpmacsdqh),
      ("vpmacsdql") => xop_x4_2!(vpmacsdql),
      ("vpmacswd") => xop_x4_2!(vpmacswd),
      ("vpmacsww") => xop_x4_2!(vpmacsww),
    ),
    ("vpcomb", 4) | ("vpcomw", 4) | ("vpcomd", 4) | ("vpcomq", 4) | ("vpcomub", 4) | ("vpcomuw", 4) | ("vpcomud", 4) | ("vpcomuq", 4) => simd!(
      ("vpcomb") => xop_x4i!(vpcomb),
      ("vpcomw") => xop_x4i!(vpcomw),
      ("vpcomd") => xop_x4i!(vpcomd),
      ("vpcomq") => xop_x4i!(vpcomq),
      ("vpcomub") => xop_x4i!(vpcomub),
      ("vpcomuw") => xop_x4i!(vpcomuw),
      ("vpcomud") => xop_x4i!(vpcomud),
      ("vpcomuq") => xop_x4i!(vpcomuq),
    ),
    ("vpshab", 3) | ("vpshaw", 3) | ("vpshad", 3) | ("vpshaq", 3) | ("vpshlb", 3) | ("vpshlw", 3) | ("vpshld", 3) | ("vpshlq", 3) => simd!(
      ("vpshab") => xop_x3!(vpshab),
      ("vpshaw") => xop_x3!(vpshaw),
      ("vpshad") => xop_x3!(vpshad),
      ("vpshaq") => xop_x3!(vpshaq),
      ("vpshlb") => xop_x3!(vpshlb),
      ("vpshlw") => xop_x3!(vpshlw),
      ("vpshld") => xop_x3!(vpshld),
      ("vpshlq") => xop_x3!(vpshlq),
    ),
    ("vprotb", 3) | ("vprotw", 3) | ("vprotd", 3) | ("vprotq", 3) => simd!(
      ("vprotb") => xop_vprot!(vprotb),
      ("vprotw") => xop_vprot!(vprotw),
      ("vprotd") => xop_vprot!(vprotd),
      ("vprotq") => xop_vprot!(vprotq),
    ),
    ("vpermil2pd", 5) | ("vpermil2ps", 5) => simd!(
      ("vpermil2pd") => xop_vpermil2!(vpermil2pd),
      ("vpermil2ps") => xop_vpermil2!(vpermil2ps),
    ),

    // ======================= 3DNow! =======================
    ("pfadd", 2) | ("pfsub", 2) | ("pfsubr", 2) | ("pfmul", 2) | ("pfacc", 2) | ("pfnacc", 2) | ("pfpnacc", 2) | ("pfmax", 2) | ("pfmin", 2) | ("pfcmpge", 2) | ("pfcmpgt", 2) | ("pfcmpeq", 2) | ("pfrcp", 2) | ("pfrsqrt", 2) | ("pfrsqit1", 2) | ("pfrcpit1", 2) | ("pfrcpit2", 2) | ("pmulhrw", 2) | ("pavgusb", 2) | ("pi2fd", 2) | ("pf2id", 2) | ("pf2iw", 2) | ("pi2fw", 2) | ("pswapd", 2) => simd!(
      ("pfadd") => mm_x2!(pfadd),
      ("pfsub") => mm_x2!(pfsub),
      ("pfsubr") => mm_x2!(pfsubr),
      ("pfmul") => mm_x2!(pfmul),
      ("pfacc") => mm_x2!(pfacc),
      ("pfnacc") => mm_x2!(pfnacc),
      ("pfpnacc") => mm_x2!(pfpnacc),
      ("pfmax") => mm_x2!(pfmax),
      ("pfmin") => mm_x2!(pfmin),
      ("pfcmpge") => mm_x2!(pfcmpge),
      ("pfcmpgt") => mm_x2!(pfcmpgt),
      ("pfcmpeq") => mm_x2!(pfcmpeq),
      ("pfrcp") => mm_x2!(pfrcp),
      ("pfrsqrt") => mm_x2!(pfrsqrt),
      ("pfrsqit1") => mm_x2!(pfrsqit1),
      ("pfrcpit1") => mm_x2!(pfrcpit1),
      ("pfrcpit2") => mm_x2!(pfrcpit2),
      ("pmulhrw") => mm_x2!(pmulhrw),
      ("pavgusb") => mm_x2!(pavgusb),
      ("pi2fd") => mm_x2!(pi2fd),
      ("pf2id") => mm_x2!(pf2id),
      ("pf2iw") => mm_x2!(pf2iw),
      ("pi2fw") => mm_x2!(pi2fw),
      ("pswapd") => mm_x2!(pswapd),
    ),
    ("femms", 0) => {
      a.femms()?;
      Ok(())
    }

    // ======================= System / privileged (extended) =======================
    ("cli", 0) => {
      a.cli()?;
      Ok(())
    }
    ("sti", 0) => {
      a.sti()?;
      Ok(())
    }
    ("clac", 0) => {
      a.clac()?;
      Ok(())
    }
    ("stac", 0) => {
      a.stac()?;
      Ok(())
    }
    ("monitorx", 0) => {
      a.monitorx()?;
      Ok(())
    }
    ("mwaitx", 0) => {
      a.mwaitx()?;
      Ok(())
    }
    ("clzero", 0) => {
      a.clzero()?;
      Ok(())
    }
    ("wbnoinvd", 0) => {
      a.wbnoinvd()?;
      Ok(())
    }
    ("serialize", 0) => {
      a.serialize()?;
      Ok(())
    }
    ("pconfig", 0) => {
      a.pconfig()?;
      Ok(())
    }
    ("rdpkru", 0) => {
      a.rdpkru()?;
      Ok(())
    }
    ("wrpkru", 0) => {
      a.wrpkru()?;
      Ok(())
    }
    ("xsetbv", 0) => {
      a.xsetbv()?;
      Ok(())
    }
    ("encls", 0) => {
      a.encls()?;
      Ok(())
    }
    ("enclu", 0) => {
      a.enclu()?;
      Ok(())
    }
    ("enclv", 0) => {
      a.enclv()?;
      Ok(())
    }
    ("getsecq", 0) => {
      a.getsecq()?;
      Ok(())
    }
    ("tdcall", 0) => {
      a.tdcall()?;
      Ok(())
    }
    ("pvalidate", 0) => {
      a.pvalidate()?;
      Ok(())
    }
    ("rmpadjust", 0) => {
      a.rmpadjust()?;
      Ok(())
    }
    ("rmpupdate", 0) => {
      a.rmpupdate()?;
      Ok(())
    }

    ("rdpid", 1) => {
      let o0 = &operands[0];
      if let Some(r) = r32(o0) {
        a.rdpid(r)?;
        return Ok(());
      }
      if let Some(r) = r64(o0) {
        a.rdpid(r)?;
        return Ok(());
      }
      Err(format!("invalid rdpid operand: {}", o0).into())
    }

    ("cldemote", 1) => {
      let m = mem_b(&operands[0]).ok_or("invalid cldemote operand")?;
      a.cldemote(m)?;
      Ok(())
    }
    ("invlpg", 1) => {
      let m = mem_a(&operands[0]).ok_or("invalid invlpg operand")?;
      a.invlpg(m)?;
      Ok(())
    }
    ("lgdt", 1) => {
      let m = mem_a(&operands[0]).ok_or("invalid lgdt operand")?;
      a.lgdt(m)?;
      Ok(())
    }
    ("lidt", 1) => {
      let m = mem_a(&operands[0]).ok_or("invalid lidt operand")?;
      a.lidt(m)?;
      Ok(())
    }

    // ======================= I/O =======================
    ("in", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r8(o0), r16(o1)) {
        a.in_(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.in_(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r16(o1)) {
        a.in_(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(i)) = (r8(o0), imm_u8(o1)) {
        a.in_(d, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(i)) = (r16(o0), imm_u8(o1)) {
        a.in_(d, i as i32)?;
        return Ok(());
      }
      if let (Some(d), Some(i)) = (r32(o0), imm_u8(o1)) {
        a.in_(d, i as i32)?;
        return Ok(());
      }
      Err(format!("invalid in operands: {}, {}", o0, o1).into())
    }
    ("out", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r16(o0), r8(o1)) {
        a.out(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.out(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r32(o1)) {
        a.out(d, s)?;
        return Ok(());
      }
      if let (Some(i), Some(s)) = (imm_u8(o0), r8(o1)) {
        a.out(i as i32, s)?;
        return Ok(());
      }
      if let (Some(i), Some(s)) = (imm_u8(o0), r16(o1)) {
        a.out(i as i32, s)?;
        return Ok(());
      }
      if let (Some(i), Some(s)) = (imm_u8(o0), r32(o1)) {
        a.out(i as i32, s)?;
        return Ok(());
      }
      Err(format!("invalid out operands: {}, {}", o0, o1).into())
    }

    // ======================= Descriptor accessors =======================
    ("lar", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.lar(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.lar(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.lar(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.lar(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.lar(d, s)?;
        return Ok(());
      }
      Err(format!("invalid lar operands: {}, {}", o0, o1).into())
    }
    ("lsl", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.lsl(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.lsl(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.lsl(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.lsl(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r64(o0), r64(o1)) {
        a.lsl(d, s)?;
        return Ok(());
      }
      Err(format!("invalid lsl operands: {}, {}", o0, o1).into())
    }
    ("arpl", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.arpl(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_w(o0), r16(o1)) {
        a.arpl(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.arpl(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), r32(o1)) {
        a.arpl(m, s)?;
        return Ok(());
      }
      Err(format!("invalid arpl operands: {}, {}", o0, o1).into())
    }
    ("bound", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.bound(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.bound(d, m)?;
        return Ok(());
      }
      Err(format!("invalid bound operands: {}, {}", o0, o1).into())
    }

    // ======================= Undocumented (Cyrix/AMD/VIA) =======================
    ("umov", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r8(o0), r8(o1)) {
        a.umov(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r8(o0), mem_b(o1)) {
        a.umov(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_b(o0), r8(o1)) {
        a.umov(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.umov(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.umov(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_w(o0), r16(o1)) {
        a.umov(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.umov(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.umov(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), r32(o1)) {
        a.umov(m, s)?;
        return Ok(());
      }
      Err(format!("invalid umov operands: {}, {}", o0, o1).into())
    }
    ("ibts", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.ibts(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_w(o0), r16(o1)) {
        a.ibts(m, s)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.ibts(d, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_d(o0), r32(o1)) {
        a.ibts(m, s)?;
        return Ok(());
      }
      Err(format!("invalid ibts operands: {}, {}", o0, o1).into())
    }
    ("xbts", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (r16(o0), r16(o1)) {
        a.xbts(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r16(o0), mem_w(o1)) {
        a.xbts(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
        a.xbts(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_d(o1)) {
        a.xbts(d, m)?;
        return Ok(());
      }
      Err(format!("invalid xbts operands: {}, {}", o0, o1).into())
    }
    ("aadd", 2) | ("aand", 2) | ("aor", 2) | ("axor", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      match mnemonic.as_str() {
        "aadd" => {
          if let (Some(m), Some(s)) = (mem_a(o0), r32(o1)) {
            a.aadd(m, s)?;
            return Ok(());
          }
          if let (Some(m), Some(s)) = (mem_a(o0), r64(o1)) {
            a.aadd(m, s)?;
            return Ok(());
          }
        }
        "aand" => {
          if let (Some(m), Some(s)) = (mem_a(o0), r32(o1)) {
            a.aand(m, s)?;
            return Ok(());
          }
          if let (Some(m), Some(s)) = (mem_a(o0), r64(o1)) {
            a.aand(m, s)?;
            return Ok(());
          }
        }
        "aor" => {
          if let (Some(m), Some(s)) = (mem_a(o0), r32(o1)) {
            a.aor(m, s)?;
            return Ok(());
          }
          if let (Some(m), Some(s)) = (mem_a(o0), r64(o1)) {
            a.aor(m, s)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(m), Some(s)) = (mem_a(o0), r32(o1)) {
            a.axor(m, s)?;
            return Ok(());
          }
          if let (Some(m), Some(s)) = (mem_a(o0), r64(o1)) {
            a.axor(m, s)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into())
    }
    ("paddsiw", 2) | ("pmagw", 2) => simd!(
      ("paddsiw") => mm_x2!(paddsiw),
      ("pmagw") => mm_x2!(pmagw),
    ),
    ("pdistib", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rm(o0), mem_m(o1)) {
        a.pdistib(d, m)?;
        return Ok(());
      }
      Err(format!("invalid pdistib operands: {}, {}", o0, o1).into())
    }
    ("pmachriw", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rm(o0), mem_m(o1)) {
        a.pmachriw(d, m)?;
        return Ok(());
      }
      Err(format!("invalid pmachriw operands: {}, {}", o0, o1).into())
    }
    ("pmvgezb", 2) | ("pmvlzb", 2) | ("pmvnzb", 2) | ("pmvzb", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let (d, m) = match (rm(o0), mem_m(o1)) {
        (Some(d), Some(m)) => (d, m),
        _ => return Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into()),
      };
      match mnemonic.as_str() {
        "pmvgezb" => a.pmvgezb(d, m)?,
        "pmvlzb" => a.pmvlzb(d, m)?,
        "pmvnzb" => a.pmvnzb(d, m)?,
        _ => a.pmvzb(d, m)?,
      }
      Ok(())
    }

    // ======================= Memory store / atomic hints =======================
    ("movdiri", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(m), Some(s)) = (mem_d(o0), r32(o1)) {
        a.movdiri(m, s)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_q(o0), r64(o1)) {
        a.movdiri(m, s)?;
        return Ok(());
      }
      Err(format!("invalid movdiri operands: {}, {}", o0, o1).into())
    }
    ("movdir64b", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (r16(o0), mem_a(o1)) {
        a.movdir64b(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
        a.movdir64b(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
        a.movdir64b(d, m)?;
        return Ok(());
      }
      Err(format!("invalid movdir64b operands: {}, {}", o0, o1).into())
    }
    ("enqcmd", 2) | ("enqcmds", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      match mnemonic.as_str() {
        "enqcmd" => {
          if let (Some(d), Some(m)) = (r16(o0), mem_a(o1)) {
            a.enqcmd(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
            a.enqcmd(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
            a.enqcmd(d, m)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(m)) = (r16(o0), mem_a(o1)) {
            a.enqcmds(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
            a.enqcmds(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
            a.enqcmds(d, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into())
    }
    ("invept", 2) | ("invpcid", 2) | ("invvpid", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      match mnemonic.as_str() {
        "invept" => {
          if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
            a.invept(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
            a.invept(d, m)?;
            return Ok(());
          }
        }
        "invpcid" => {
          if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
            a.invpcid(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
            a.invpcid(d, m)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(m)) = (r32(o0), mem_a(o1)) {
            a.invvpid(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (r64(o0), mem_a(o1)) {
            a.invvpid(d, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into())
    }

    // ======================= LWP (AMD) =======================
    ("lwpins", 3) | ("lwpval", 3) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      let o2 = &operands[2];
      match mnemonic.as_str() {
        "lwpins" => {
          if let (Some(d), Some(s), Some(i)) = (r32(o0), r32(o1), imm_u8(o2)) {
            a.lwpins(d, s, i as i32)?;
            return Ok(());
          }
          if let (Some(d), Some(s), Some(i)) = (r64(o0), r32(o1), imm_u8(o2)) {
            a.lwpins(d, s, i as i32)?;
            return Ok(());
          }
          if let (Some(d), Some(m), Some(i)) = (r32(o0), mem_a(o1), imm_u8(o2)) {
            a.lwpins(d, m, i as i32)?;
            return Ok(());
          }
          if let (Some(d), Some(m), Some(i)) = (r64(o0), mem_a(o1), imm_u8(o2)) {
            a.lwpins(d, m, i as i32)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(s), Some(i)) = (r32(o0), r32(o1), imm_u8(o2)) {
            a.lwpval(d, s, i as i32)?;
            return Ok(());
          }
          if let (Some(d), Some(s), Some(i)) = (r64(o0), r32(o1), imm_u8(o2)) {
            a.lwpval(d, s, i as i32)?;
            return Ok(());
          }
          if let (Some(d), Some(m), Some(i)) = (r32(o0), mem_a(o1), imm_u8(o2)) {
            a.lwpval(d, m, i as i32)?;
            return Ok(());
          }
          if let (Some(d), Some(m), Some(i)) = (r64(o0), mem_a(o1), imm_u8(o2)) {
            a.lwpval(d, m, i as i32)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}", mnemonic, operands.join(", ")).into())
    }

    // ======================= MPX (Intel BND) =======================
    ("bndmk", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rbnd(o0), mem_q(o1)) {
        a.bndmk(d, m)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rbnd(o0), mem_d(o1)) {
        a.bndmk(d, m)?;
        return Ok(());
      }
      Err(format!("invalid bndmk operands: {}, {}", o0, o1).into())
    }
    ("bndcl", 2) | ("bndcu", 2) | ("bndcn", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      match mnemonic.as_str() {
        "bndcl" => {
          if let (Some(d), Some(s)) = (rbnd(o0), r32(o1)) {
            a.bndcl(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(s)) = (rbnd(o0), r64(o1)) {
            a.bndcl(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (rbnd(o0), mem_q(o1)) {
            a.bndcl(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (rbnd(o0), mem_d(o1)) {
            a.bndcl(d, m)?;
            return Ok(());
          }
        }
        "bndcu" => {
          if let (Some(d), Some(s)) = (rbnd(o0), r32(o1)) {
            a.bndcu(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(s)) = (rbnd(o0), r64(o1)) {
            a.bndcu(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (rbnd(o0), mem_q(o1)) {
            a.bndcu(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (rbnd(o0), mem_d(o1)) {
            a.bndcu(d, m)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(s)) = (rbnd(o0), r32(o1)) {
            a.bndcn(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(s)) = (rbnd(o0), r64(o1)) {
            a.bndcn(d, s)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (rbnd(o0), mem_q(o1)) {
            a.bndcn(d, m)?;
            return Ok(());
          }
          if let (Some(d), Some(m)) = (rbnd(o0), mem_d(o1)) {
            a.bndcn(d, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into())
    }
    ("bndmov", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rbnd(o0), rbnd(o1)) {
        a.bndmov(d, s)?;
        return Ok(());
      }
      if let (Some(d), Some(m)) = (rbnd(o0), mem_a(o1)) {
        a.bndmov(d, m)?;
        return Ok(());
      }
      if let (Some(m), Some(s)) = (mem_a(o0), rbnd(o1)) {
        a.bndmov(m, s)?;
        return Ok(());
      }
      Err(format!("invalid bndmov operands: {}, {}", o0, o1).into())
    }
    ("bndldx", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(m)) = (rbnd(o0), mem_a(o1)) {
        a.bndldx(d, m)?;
        return Ok(());
      }
      Err(format!("invalid bndldx operands: {}, {}", o0, o1).into())
    }
    ("bndstx", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(m), Some(s)) = (mem_a(o0), rbnd(o1)) {
        a.bndstx(m, s)?;
        return Ok(());
      }
      Err(format!("invalid bndstx operands: {}, {}", o0, o1).into())
    }

    // ======================= AES KL (Key Locker) =======================
    ("aesdec128kl", 2) | ("aesdec256kl", 2) | ("aesenc128kl", 2) | ("aesenc256kl", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      match mnemonic.as_str() {
        "aesdec128kl" => {
          if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
            a.aesdec128kl(d, m)?;
            return Ok(());
          }
        }
        "aesdec256kl" => {
          if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
            a.aesdec256kl(d, m)?;
            return Ok(());
          }
        }
        "aesenc128kl" => {
          if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
            a.aesenc128kl(d, m)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(m)) = (rx(o0), mem_a(o1)) {
            a.aesenc256kl(d, m)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into())
    }
    ("aesdecwide128kl", 1) | ("aesdecwide256kl", 1) | ("aesencwide128kl", 1) | ("aesencwide256kl", 1) => {
      let m = mem_a(&operands[0]).ok_or("invalid operand")?;
      match mnemonic.as_str() {
        "aesdecwide128kl" => a.aesdecwide128kl(m)?,
        "aesdecwide256kl" => a.aesdecwide256kl(m)?,
        "aesencwide128kl" => a.aesencwide128kl(m)?,
        _ => a.aesencwide256kl(m)?,
      }
      Ok(())
    }
    ("encodekey128", 2) | ("encodekey256", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      match mnemonic.as_str() {
        "encodekey128" => {
          if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
            a.encodekey128(d, s)?;
            return Ok(());
          }
        }
        _ => {
          if let (Some(d), Some(s)) = (r32(o0), r32(o1)) {
            a.encodekey256(d, s)?;
            return Ok(());
          }
        }
      }
      Err(format!("invalid {} operands: {}, {}", mnemonic, o0, o1).into())
    }
    ("loadiwkey", 2) => {
      let o0 = &operands[0];
      let o1 = &operands[1];
      if let (Some(d), Some(s)) = (rx(o0), rx(o1)) {
        a.loadiwkey(d, s)?;
        return Ok(());
      }
      Err(format!("invalid loadiwkey operands: {}, {}", o0, o1).into())
    }

    // ======================= AMX =======================
    ("ldtilecfg", 1) => {
      let m = mem_a(&operands[0]).ok_or("invalid ldtilecfg operand")?;
      a.ldtilecfg(m)?;
      Ok(())
    }
    ("sttilecfg", 1) => {
      let m = mem_a(&operands[0]).ok_or("invalid sttilecfg operand")?;
      a.sttilecfg(m)?;
      Ok(())
    }
    ("rsldt", 1) => {
      let m = mem_a(&operands[0]).ok_or("invalid rsldt operand")?;
      a.rsldt(m)?;
      Ok(())
    }
    ("rsts", 1) => {
      let m = mem_a(&operands[0]).ok_or("invalid rsts operand")?;
      a.rsts(m)?;
      Ok(())
    }
    ("svldt", 1) => {
      let m = mem_a(&operands[0]).ok_or("invalid svldt operand")?;
      a.svldt(m)?;
      Ok(())
    }
    ("svts", 1) => {
      let m = mem_a(&operands[0]).ok_or("invalid svts operand")?;
      a.svts(m)?;
      Ok(())
    }
    ("tcmmimfp16ps", 3) | ("tcmmrlfp16ps", 3) => simd!(
      ("tcmmimfp16ps") => tmm_3!(tcmmimfp16ps),
      ("tcmmrlfp16ps") => tmm_3!(tcmmrlfp16ps),
    ),

    // ======================= SSE4.2 64-bit string forms =======================
    ("pcmpestri64", 3) | ("pcmpestrm64", 3) => simd!(
      ("pcmpestri64") => sse_x2i!(pcmpestri64, mem_x),
      ("pcmpestrm64") => sse_x2i!(pcmpestrm64, mem_x),
    ),

    _ => Err(format!("unsupported instruction: {} ({} operands)", mnemonic, n).into()),
  }
}

/// Rewrite instructions that reference a bare absolute address which can't fit in
/// a disp32 (eg. `mov dword ptr [6FFFEE32F288h],3E8h`) to RIP-relative addressing.
/// In 64-bit mode an absolute memory operand is encoded relative to RIP, with the
/// real displacement patched at assembly time. This only works because the caller
/// knows the runtime address of the code block (`address`), which the CE script
/// engine always passes.
///
/// Returns `None` when no conversion is needed. Otherwise the rebuilt block is
/// encoded via iced, which computes `displacement = target - (ip + len)` and errors
/// if the target is more than +/-2GB away.
pub(crate) fn rip_fix_absolute_memory(a: &CodeAssembler, address: u64) -> Option<Result<Vec<u8>, Box<dyn std::error::Error>>> {
  let insns = a.instructions();
  let is_moffs = |i: &Instruction| -> bool { matches!(i.code(), Code::Mov_AL_moffs8 | Code::Mov_AX_moffs16 | Code::Mov_EAX_moffs32 | Code::Mov_RAX_moffs64 | Code::Mov_moffs8_AL | Code::Mov_moffs16_AX | Code::Mov_moffs32_EAX | Code::Mov_moffs64_RAX) };
  let too_big = |i: &Instruction| -> bool {
    let d = i.memory_displacement64() as i64;
    i.memory_base() == Register::None && i.memory_index() == Register::None && (d < i32::MIN as i64 || d > i32::MAX as i64) && !is_moffs(i)
  };
  if !insns.iter().any(too_big) {
    return None;
  }
  let mut na = match CodeAssembler::new(64) {
    Ok(a) => a,
    Err(e) => return Some(Err(Box::new(e))),
  };
  for insn in insns {
    let mut i = *insn;
    if too_big(&i) {
      let target = i.memory_displacement64();
      i.set_memory_base(Register::RIP);
      i.set_memory_displacement64(target);
    }
    if let Err(e) = na.add_instruction(i) {
      return Some(Err(Box::new(e)));
    }
  }
  Some(na.assemble(address).map_err(|e| -> Box<dyn std::error::Error> { Box::new(e) }))
}

// ── Hex helpers ────────────────────────────────────────────────────────

pub fn hex_values_from_bytes(data: &[u8], view: HexViewType) -> Vec<String> { hex_values_from_bytes_e(data, view, common::Endian::machine()) }

pub fn hex_values_from_bytes_e(data: &[u8], view: HexViewType, endian: common::Endian) -> Vec<String> {
  let elem_size = view.size();
  if elem_size == 0 {
    return vec![];
  }
  data.chunks(elem_size).map(|chunk| view.format_value_e(chunk, endian)).collect()
}

fn parse_value_as_bytes(value: &str, view: HexViewType) -> Result<Vec<u8>, Box<dyn std::error::Error>> { parse_value_as_bytes_e(value, view, common::Endian::machine()) }

fn parse_value_as_bytes_e(value: &str, view: HexViewType, endian: common::Endian) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  use common::ToBytes;
  let trimmed = value.trim();
  let bytes = match view {
    HexViewType::I8 => trimmed.parse::<i8>()?.to_bytes(endian),
    HexViewType::U8 => trimmed.parse::<u8>()?.to_bytes(endian),
    HexViewType::I16 => trimmed.parse::<i16>()?.to_bytes(endian),
    HexViewType::U16 => trimmed.parse::<u16>()?.to_bytes(endian),
    HexViewType::I32 => trimmed.parse::<i32>()?.to_bytes(endian),
    HexViewType::U32 => trimmed.parse::<u32>()?.to_bytes(endian),
    HexViewType::I64 => trimmed.parse::<i64>()?.to_bytes(endian),
    HexViewType::U64 => trimmed.parse::<u64>()?.to_bytes(endian),
    HexViewType::I128 => trimmed.parse::<i128>()?.to_bytes(endian),
    HexViewType::U128 => trimmed.parse::<u128>()?.to_bytes(endian),
    HexViewType::F32 => trimmed.parse::<f32>()?.to_bytes(endian),
    HexViewType::F64 => trimmed.parse::<f64>()?.to_bytes(endian),
  };
  Ok(bytes)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HexViewType {
  I8,
  U8,
  I16,
  U16,
  I32,
  U32,
  I64,
  U64,
  I128,
  U128,
  F32,
  F64,
}

impl HexViewType {
  pub fn size(&self) -> usize {
    match self {
      HexViewType::I8 | HexViewType::U8 => 1,
      HexViewType::I16 | HexViewType::U16 => 2,
      HexViewType::I32 | HexViewType::U32 | HexViewType::F32 => 4,
      HexViewType::I64 | HexViewType::U64 | HexViewType::F64 => 8,
      HexViewType::I128 | HexViewType::U128 => 16,
    }
  }

  pub fn is_signed(&self) -> bool { matches!(self, HexViewType::I8 | HexViewType::I16 | HexViewType::I32 | HexViewType::I64 | HexViewType::I128) }

  pub fn is_float(&self) -> bool { matches!(self, HexViewType::F32 | HexViewType::F64) }

  /// Format raw bytes as a display string according to this hex view type.
  ///
  /// Floats are shortened via [`shorten_float`](common::shorten_float);
  /// invalid byte slices return `"??"`.
  pub fn format_value(&self, bytes: &[u8]) -> String { self.format_value_e(bytes, common::Endian::machine()) }

  /// Format raw bytes as a display string, interpreting them in `endian` order.
  pub fn format_value_e(&self, bytes: &[u8], endian: common::Endian) -> String {
    use common::FromBytes;
    if bytes.len() < self.size() {
      return "??".into();
    }
    let s: String = match self {
      HexViewType::I8 => format!("{}", i8::from_bytes(bytes, endian)),
      HexViewType::U8 => format!("{}", u8::from_bytes(bytes, endian)),
      HexViewType::I16 => format!("{}", i16::from_bytes(bytes, endian)),
      HexViewType::U16 => format!("{}", u16::from_bytes(bytes, endian)),
      HexViewType::I32 => format!("{}", i32::from_bytes(bytes, endian)),
      HexViewType::U32 => format!("{}", u32::from_bytes(bytes, endian)),
      HexViewType::I64 => format!("{}", i64::from_bytes(bytes, endian)),
      HexViewType::U64 => format!("{}", u64::from_bytes(bytes, endian)),
      HexViewType::I128 => format!("{}", i128::from_bytes(bytes, endian)),
      HexViewType::U128 => format!("{}", u128::from_bytes(bytes, endian)),
      HexViewType::F32 => common::shorten_float(&f32::from_bytes(bytes, endian).to_string()),
      HexViewType::F64 => common::shorten_float(&f64::from_bytes(bytes, endian).to_string()),
    };
    s
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HexFormat {
  Ascii,
  Utf8,
  None,
}

#[derive(Debug, Clone)]
pub struct HexCell {
  pub address: u64,
  pub byte: u8,
}

#[derive(Debug, Clone)]
pub struct HexLine {
  pub address: u64,
  pub cells: Vec<HexCell>,
  pub text: String,
  pub values: Vec<String>,
}

impl HexLine {
  pub fn hex(&self) -> String { self.cells.iter().map(|c| format!("{:02X}", c.byte)).collect::<Vec<_>>().join(" ") }

  pub fn hex_grouped(&self, view: HexViewType) -> String {
    let gs = view.size();
    self.cells.chunks(gs).map(|chunk| chunk.iter().map(|c| format!("{:02X}", c.byte)).collect::<Vec<_>>().join("")).collect::<Vec<_>>().join(" ")
  }
}

#[derive(Debug, Clone)]
pub struct MemoryEdit {
  pub address: usize,
  pub original_bytes: Vec<u8>,
  pub new_bytes: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct FpuState {
  pub mxcsr: u32,
  pub st: [[u8; 10]; 8],   // ST0-ST7 x87 FPU stack (80-bit IEEE 754 extended, raw in physical slot order)
  pub xmm: [[u8; 16]; 16], // XMM0-XMM15
  pub ymm: [[u8; 32]; 16], // YMM0-YMM15 (upper 128b zero if no AVX)
  pub zmm: [[u8; 64]; 32], // ZMM0-ZMM31 (upper halves zero if no AVX-512)
  pub opmask: [u64; 8],    // k0-k7
}

impl FpuState {
  fn fmt_vec32(bytes: &[u8], count: usize) -> String {
    use std::fmt::Write;
    let mut out = String::new();
    for i in 0..count {
      let off = i * 4;
      if off + 4 <= bytes.len() {
        let v = u32::from_ne_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        if i > 0 {
          out.push(' ');
        }
        let _ = write!(&mut out, "{:08X}", v);
      }
    }
    out
  }

  pub fn format(&self) -> String {
    use std::fmt::Write;
    let mut t = String::new();
    let _ = write!(&mut t, "{:8}  {:#010X}\n", "MXCSR", self.mxcsr);
    for i in 0..16 {
      let _ = write!(&mut t, "XMM{:2}    {}\n", i, Self::fmt_vec32(&self.xmm[i], 4));
    }
    for i in 0..16 {
      if self.ymm[i][16..].iter().any(|&b| b != 0) {
        let _ = write!(&mut t, "YMM{:2}    {}\n", i, Self::fmt_vec32(&self.ymm[i], 8));
      }
    }
    for i in 0..32 {
      if self.zmm[i][32..].iter().any(&|b: &u8| b != &0) {
        let _ = write!(&mut t, "ZMM{:2}    {}\n", i, Self::fmt_vec32(&self.zmm[i], 16));
      }
    }
    if self.opmask.iter().any(|&k| k != 0) {
      let _ = write!(&mut t, "OPMASK   ");
      for (i, k) in self.opmask.iter().enumerate() {
        let _ = write!(&mut t, "k{}=0x{:016X} ", i, k);
      }
      t.push('\n');
    }
    t
  }
}

// ── Memory tracker ──────────────────────────────────────────────────────

fn raw_read(proc: &common::Process, addr: usize, len: usize) -> Option<Vec<u8>> { mm::read(proc, addr, len).ok() }

pub struct MemoryTracker {
  cache: HashMap<u64, Vec<u8>>,
}

impl MemoryTracker {
  pub fn new() -> Self { Self { cache: HashMap::new() } }

  /// Check a range of fixed-size entries (e.g. hex rows of 16 bytes each).
  /// Returns `Some(true)` if any entry changed, `Some(false)` if all unchanged,
  /// `None` if the memory couldn't be read.
  pub fn poll_range(&mut self, proc: &common::Process, base: u64, count: usize, stride: usize) -> Option<bool> {
    let total = count * stride;
    if total == 0 {
      return Some(false);
    }
    let raw = raw_read(proc, base as usize, total)?;

    let mut any_changed = false;
    for i in 0..count {
      let addr = base + (i as u64) * stride as u64;
      let chunk = &raw[i * stride..(i + 1) * stride];
      match self.cache.get(&addr) {
        Some(cached) if cached.as_slice() == chunk => {}
        _ => {
          any_changed = true;
          self.cache.insert(addr, chunk.to_vec());
        }
      }
    }
    Some(any_changed)
  }

  /// Check a set of individual (address, size) pairs (for disasm view).
  /// Returns `Some(true)` if any entry changed.
  pub fn poll_addrs(&mut self, proc: &common::Process, entries: &[(u64, usize)]) -> Option<bool> {
    let mut any_changed = false;
    for &(addr, size) in entries {
      if size == 0 {
        continue;
      }
      match raw_read(proc, addr as usize, size) {
        Some(bytes) => match self.cache.get(&addr) {
          Some(cached) if *cached == bytes => {}
          _ => {
            any_changed = true;
            self.cache.insert(addr, bytes);
          }
        },
        None => {}
      }
    }
    Some(any_changed)
  }

  /// Check cached addresses using their stored byte sizes.
  /// Returns `Some(true)` if all match the cache, `Some(false)` if any changed or uncached,
  /// `None` if reading failed entirely.
  pub fn check_cached(&mut self, proc: &common::Process, addrs: &[u64]) -> Option<bool> {
    if addrs.is_empty() {
      return Some(false);
    }
    let mut all_match = true;
    for &addr in addrs {
      let size = match self.cache.get(&addr) {
        Some(bytes) => bytes.len(),
        None => {
          all_match = false;
          continue;
        }
      };
      match raw_read(proc, addr as usize, size) {
        Some(bytes) => {
          if self.cache.get(&addr).map_or(true, |c| *c != bytes) {
            all_match = false;
            self.cache.insert(addr, bytes);
          }
        }
        None => {}
      }
    }
    Some(all_match)
  }

  /// Store a (address, bytes) pair in the cache.
  pub fn store(&mut self, addr: u64, bytes: Vec<u8>) { self.cache.insert(addr, bytes); }

  pub fn clear(&mut self) { self.cache.clear(); }
}

#[cfg(test)]
mod tests {
  use super::*;
  use iced_x86::code_asm::CodeAssembler;

  #[test]
  fn signature_opcode_solid_keeps_opcode_and_wildcards_the_rest() {
    // `movsx ebx,word ptr [rax+22]` then `test ebx,ebx` then `jns rel8`.
    // 0F BF has its ModRM at index 2, so exactly the 2-byte opcode stays solid.
    let bytes = [0x0F, 0xBF, 0x58, 0x22, 0x85, 0xDB, 0x79, 0x04];
    let sig = signature_opcode_solid(&bytes, 0x1000, 64, 8);
    assert_eq!(
      sig,
      vec![
        Some(0x0F), Some(0xBF), None, None,
        Some(0x85), None, Some(0x79), None,
      ]
    );

    // `call rel32` has no ModRM byte: only its 1-byte opcode is solid.
    let sig = signature_opcode_solid(&[0xE8, 0x5A, 0x65, 0x09, 0x00], 0x4000, 64, 5);
    assert_eq!(sig, vec![Some(0xE8), None, None, None, None]);

    // `mov eax, imm32` (B8) likewise keeps just the opcode.
    let sig = signature_opcode_solid(&[0xB8, 0xB5, 0x81, 0x4E, 0x1B], 0x4000, 64, 5);
    assert_eq!(sig, vec![Some(0xB8), None, None, None, None]);

    // A REX prefix counts against the opcode's solid span, exactly like CE:
    // `48 83 EC 30` (sub rsp, imm8) contributes a single solid `48`.
    let sig = signature_opcode_solid(&[0x48, 0x83, 0xEC, 0x30], 0x4000, 64, 4);
    assert_eq!(sig, vec![Some(0x48), None, None, None]);

    // Instructions are counted, not bytes: the 40-instruction GHD window keeps
    // decoding whole instructions even beyond any byte budget.
    let sig = signature_opcode_solid(&[0xFF, 0x09, 0x48, 0x8B, 0xCE], 0x4000, 64, 2);
    assert_eq!(sig, vec![Some(0xFF), None, Some(0x48), None, None]);

    // The 0F 38 escape table contributes three solid opcode bytes.
    // `66 0F 38 40 01` (pmulld xmm0,[rcx]) -> solid span 3.
    let sig = signature_opcode_solid(&[0x66, 0x0F, 0x38, 0x40, 0x01], 0x5000, 64, 1);
    assert_eq!(sig, vec![Some(0x66), Some(0x0F), Some(0x38), None, None]);
  }

  fn assemble_one(line: &str, address: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    // assemble_line now expands into a very large match (hundreds of inlined
    // SIMD arms), giving it a multi-MB stack frame at opt-level 0. The default
    // 2 MiB test-thread stack overflows, so run on a dedicated big-stack thread.
    let line = line.to_string();
    let r: Result<Vec<u8>, String> = std::thread::Builder::new()
      .stack_size(8 << 20)
      .spawn(move || -> Result<Vec<u8>, String> {
        let mut a = CodeAssembler::new(64).map_err(|e| e.to_string())?;
        assemble_line(&mut a, &line).map_err(|e| e.to_string())?;
        if let Some(res) = rip_fix_absolute_memory(&a, address) {
          return res.map_err(|e| e.to_string());
        }
        a.assemble(address).map_err(|e| e.to_string())
      })
      .unwrap()
      .join()
      .unwrap();
    match r {
      Ok(bytes) => Ok(bytes),
      Err(msg) => Err(msg.into()),
    }
  }

  #[test]
  fn system_privileged_and_exotic_encodings() {
    let check = |line: &str, bytes: Vec<u8>| {
      assert_eq!(assemble_one(line, 0x1000).unwrap(), bytes, "{}", line);
    };
    // Only 16/32-bit-mode encodable in iced; must route past the catch-all.
    let mode_limited = |line: &str| {
      let e = assemble_one(line, 0x1000).unwrap_err().to_string();
      assert!(!e.contains("unsupported instruction"), "{}: {}", line, e);
    };
    // =================== system / privileged ===================
    check("cli", vec![0xFA]);
    check("sti", vec![0xFB]);
    check("clac", vec![0x0F, 0x01, 0xCA]);
    check("stac", vec![0x0F, 0x01, 0xCB]);
    check("monitorx", vec![0x0F, 0x01, 0xFA]);
    check("mwaitx", vec![0x0F, 0x01, 0xFB]);
    check("clzero", vec![0x0F, 0x01, 0xFC]);
    check("wbnoinvd", vec![0xF3, 0x0F, 0x09]);
    check("serialize", vec![0x0F, 0x01, 0xE8]);
    check("pconfig", vec![0x0F, 0x01, 0xC5]);
    check("rdpkru", vec![0x0F, 0x01, 0xEE]);
    check("wrpkru", vec![0x0F, 0x01, 0xEF]);
    check("xsetbv", vec![0x0F, 0x01, 0xD1]);
    check("encls", vec![0x0F, 0x01, 0xCF]);
    check("enclu", vec![0x0F, 0x01, 0xD7]);
    check("enclv", vec![0x0F, 0x01, 0xC0]);
    check("getsecq", vec![0x48, 0x0F, 0x37]);
    check("tdcall", vec![0x66, 0x0F, 0x01, 0xCC]);
    check("pvalidate", vec![0xF2, 0x0F, 0x01, 0xFF]);
    check("rmpadjust", vec![0xF3, 0x0F, 0x01, 0xFE]);
    check("rmpupdate", vec![0xF2, 0x0F, 0x01, 0xFE]);
    check("rdpid rax", vec![0xF3, 0x0F, 0xC7, 0xF8]);
    check("cldemote [rax]", vec![0x0F, 0x1C, 0x00]);
    check("invlpg [rax]", vec![0x0F, 0x01, 0x38]);
    check("lgdt [rax]", vec![0x0F, 0x01, 0x10]);
    check("lidt [rax]", vec![0x0F, 0x01, 0x18]);
    // =================== I/O ===================
    check("in al, dx", vec![0xEC]);
    check("in eax, 5", vec![0xE5, 0x05]);
    check("out dx, al", vec![0xEE]);
    check("out 5, eax", vec![0xE7, 0x05]);
    // =================== descriptor accessors ===================
    check("lar ax, bx", vec![0x66, 0x0F, 0x02, 0xC3]);
    check("lar eax, ebx", vec![0x0F, 0x02, 0xC3]);
    check("lar rax, rbx", vec![0x48, 0x0F, 0x02, 0xC3]);
    check("lsl eax, dword ptr [rax]", vec![0x0F, 0x03, 0x00]);
    check("lsl rax, rbx", vec![0x48, 0x0F, 0x03, 0xC3]);
    mode_limited("arpl eax, ebx");
    mode_limited("bound ax, word ptr [rax]");
    // =================== undocumented ===================
    mode_limited("umov eax, ebx");
    mode_limited("ibts ax, bx");
    mode_limited("xbts eax, dword ptr [rax]");
    check("aadd [rax], ebx", vec![0x0F, 0x38, 0xFC, 0x18]);
    check("aand [rax], rbx", vec![0x66, 0x48, 0x0F, 0x38, 0xFC, 0x18]);
    check("aor [rax], ebx", vec![0xF2, 0x0F, 0x38, 0xFC, 0x18]);
    check("axor [rax], rbx", vec![0xF3, 0x48, 0x0F, 0x38, 0xFC, 0x18]);
    mode_limited("paddsiw mm0, mm1");
    mode_limited("pdistib mm0, qword ptr [rax]");
    // =================== memory store / hints ===================
    check("movdiri [rax], ebx", vec![0x0F, 0x38, 0xF9, 0x18]);
    check("movdiri [rax], rbx", vec![0x48, 0x0F, 0x38, 0xF9, 0x18]);
    check("movdir64b rax, [rbx]", vec![0x66, 0x0F, 0x38, 0xF8, 0x03]);
    check("enqcmd rbx, [rax]", vec![0xF2, 0x0F, 0x38, 0xF8, 0x18]);
    check("enqcmds rbx, [rax]", vec![0xF3, 0x0F, 0x38, 0xF8, 0x18]);
    check("invept rax, [rbx]", vec![0x66, 0x0F, 0x38, 0x80, 0x03]);
    check("invpcid rax, [rbx]", vec![0x66, 0x0F, 0x38, 0x82, 0x03]);
    check("invvpid rax, [rbx]", vec![0x66, 0x0F, 0x38, 0x81, 0x03]);
    // =================== LWP ===================
    check("lwpins eax, ebx, 5", vec![0x8F, 0xEA, 0x78, 0x12, 0xC3, 0x05, 0x00, 0x00, 0x00]);
    check("lwpval rax, [rbx], 5", vec![0x8F, 0xEA, 0xF8, 0x12, 0x0B, 0x05, 0x00, 0x00, 0x00]);
    // =================== MPX (BND) ===================
    check("bndmk bnd0, [rax]", vec![0xF3, 0x0F, 0x1B, 0x00]);
    check("bndcl bnd0, rax", vec![0xF3, 0x0F, 0x1A, 0xC0]);
    check("bndcu bnd0, [rax]", vec![0xF2, 0x0F, 0x1A, 0x00]);
    check("bndcn bnd0, rbx", vec![0xF2, 0x0F, 0x1B, 0xC3]);
    check("bndmov bnd0, bnd1", vec![0x66, 0x0F, 0x1A, 0xC1]);
    check("bndmov bnd0, [rax]", vec![0x66, 0x0F, 0x1A, 0x00]);
    check("bndmov [rax], bnd1", vec![0x66, 0x0F, 0x1B, 0x08]);
    check("bndldx bnd0, [rax]", vec![0x0F, 0x1A, 0x00]);
    check("bndstx [rax], bnd0", vec![0x0F, 0x1B, 0x00]);
    // =================== AES KL ===================
    check("aesdec128kl xmm0, [rax]", vec![0xF3, 0x0F, 0x38, 0xDD, 0x00]);
    check("aesdec256kl xmm0, [rax]", vec![0xF3, 0x0F, 0x38, 0xDF, 0x00]);
    check("aesenc128kl xmm0, [rax]", vec![0xF3, 0x0F, 0x38, 0xDC, 0x00]);
    check("aesenc256kl xmm0, [rax]", vec![0xF3, 0x0F, 0x38, 0xDE, 0x00]);
    check("aesdecwide128kl [rax]", vec![0xF3, 0x0F, 0x38, 0xD8, 0x08]);
    check("aesdecwide256kl [rax]", vec![0xF3, 0x0F, 0x38, 0xD8, 0x18]);
    check("aesencwide128kl [rax]", vec![0xF3, 0x0F, 0x38, 0xD8, 0x00]);
    check("aesencwide256kl [rax]", vec![0xF3, 0x0F, 0x38, 0xD8, 0x10]);
    check("encodekey128 eax, ebx", vec![0xF3, 0x0F, 0x38, 0xFA, 0xC3]);
    check("encodekey256 eax, ebx", vec![0xF3, 0x0F, 0x38, 0xFB, 0xC3]);
    check("loadiwkey xmm0, xmm1", vec![0xF3, 0x0F, 0x38, 0xDC, 0xC1]);
    // =================== AMX ===================
    check("ldtilecfg [rax]", vec![0xC4, 0xE2, 0x78, 0x49, 0x00]);
    check("sttilecfg [rax]", vec![0xC4, 0xE2, 0x79, 0x49, 0x00]);
    check("tcmmimfp16ps tmm0, tmm1, tmm2", vec![0xC4, 0xE2, 0x69, 0x6C, 0xC1]);
    check("tcmmrlfp16ps tmm0, tmm1, tmm2", vec![0xC4, 0xE2, 0x68, 0x6C, 0xC1]);
    mode_limited("rsldt [rax]");
    mode_limited("svts [rax]");
    // =================== SSE string / extend ===================
    check("pcmpestri64 xmm0, xmm1, 5", vec![0x66, 0x48, 0x0F, 0x3A, 0x61, 0xC1, 0x05]);
    check("pcmpestrm64 xmm0, xmmword ptr [rax], 5", vec![0x66, 0x48, 0x0F, 0x3A, 0x60, 0x00, 0x05]);
    check("pmovsxbw xmm0, [rax]", vec![0x66, 0x0F, 0x38, 0x20, 0x00]);
    check("pmovzxbw xmm0, [rax]", vec![0x66, 0x0F, 0x38, 0x30, 0x00]);
  }

  #[test]
  fn big_absolute_store_converts_to_rip_relative() {
    // mov dword ptr [6FFFEE32F288h],3E8h at 0x6FFFEE000000
    // → C7 05 <rel32> E8 03 00 00, rel32 = target - (ip + 10) = 0032F27E
    let bytes = assemble_one("mov dword ptr [6FFFEE32F288h],3E8h", 0x6FFFEE000000).unwrap();
    assert_eq!(bytes, vec![0xC7, 0x05, 0x7E, 0xF2, 0x32, 0x00, 0xE8, 0x03, 0x00, 0x00]);
  }

  #[test]
  fn big_absolute_store_from_register_uses_moffs() {
    // mov dword ptr [6FFFEE32F288h],eax → A3 <64-bit moffs>, the absolute form
    // encodes the full address natively, so no RIP-relative conversion is needed.
    let bytes = assemble_one("mov dword ptr [6FFFEE32F288h],eax", 0x6FFFEE000000).unwrap();
    assert_eq!(bytes, vec![0xA3, 0x88, 0xF2, 0x32, 0xEE, 0xFF, 0x6F, 0x00, 0x00]);
  }

  #[test]
  fn big_absolute_or_converts() {
    // or dword ptr [6FFFEE32F2A4h],2 → 83 0D <rel32> 02, rel32 = target - (ip + 7) = 0032F29D
    let bytes = assemble_one("or dword ptr [6FFFEE32F2A4h],2", 0x6FFFEE000000).unwrap();
    assert_eq!(bytes, vec![0x83, 0x0D, 0x9D, 0xF2, 0x32, 0x00, 0x02]);
  }

  #[test]
  fn small_absolute_address_unchanged() {
    // Fits disp32 → no conversion, plain SIB-absolute encoding as before.
    let bytes = assemble_one("mov dword ptr [123456h],64h", 0x1000).unwrap();
    assert_eq!(bytes, vec![0xC7, 0x04, 0x25, 0x56, 0x34, 0x12, 0x00, 0x64, 0x00, 0x00, 0x00]);
  }

  #[test]
  fn register_addressing_unchanged() {
    // Bare numbers are hex by convention, so 64h = 100 decimal.
    let bytes = assemble_one("mov dword ptr [rax+8],64h", 0x1000).unwrap();
    assert_eq!(bytes, vec![0xC7, 0x40, 0x08, 0x64, 0x00, 0x00, 0x00]);
  }

  #[test]
  fn no_absolute_memory_fast_path() {
    // assemble_line has a huge inlined match needing a big stack (see assemble_one).
    let ok = std::thread::Builder::new()
      .stack_size(8 << 20)
      .spawn(|| {
        let mut a = CodeAssembler::new(64).unwrap();
        assemble_line(&mut a, "mov rax, rbx").unwrap();
        rip_fix_absolute_memory(&a, 0x1000).is_none()
      })
      .unwrap()
      .join()
      .unwrap();
    assert!(ok);
  }

  #[test]
  fn too_far_target_errors_like_ce() {
    // target 0x10000000000 is >2GB from the code at 0x1000 → iced refuses,
    // mirroring CE's "offset too big" behaviour.
    assert!(assemble_one("mov dword ptr [10000000000h],1", 0x1000).is_err());
  }

  #[test]
  fn lock_bts_small_absolute() {
    // lock bts [100h],0 → F0 48 0F BA 2C 25 00 01 00 00 00 (SIB-absolute, no conversion)
    let bytes = assemble_one("lock bts [100h],0", 0x1000).unwrap();
    assert_eq!(bytes, vec![0xF0, 0x48, 0x0F, 0xBA, 0x2C, 0x25, 0x00, 0x01, 0x00, 0x00, 0x00]);
  }

  #[test]
  fn lock_btr_big_absolute_converts() {
    // lock btr [6FFFEE32F288h],0 at 0x6FFFEE000000 → F0 48 0F BA 35 <rel32> 00,
    // rel32 = target - (ip + 10) = 0032F27E
    let bytes = assemble_one("lock btr [6FFFEE32F288h],0", 0x6FFFEE000000).unwrap();
    assert_eq!(bytes, vec![0xF0, 0x48, 0x0F, 0xBA, 0x35, 0x7E, 0xF2, 0x32, 0x00, 0x00]);
  }

  #[test]
  fn nop_with_count_pads_nops() {
    // CE: `nop N` → N bytes of 0x90, where N is hex (bare numbers are hex by
    // convention, exactly like Assemblerunit.pas NOP HEXVALUE).
    assert_eq!(assemble_one("nop 8", 0x1000).unwrap(), vec![0x90u8; 8]);
    assert_eq!(assemble_one("nop 10", 0x1000).unwrap(), vec![0x90u8; 16]);
    assert_eq!(assemble_one("nop 0x10", 0x1000).unwrap(), vec![0x90u8; 16]);
    // `abc` is a valid hex value in CE (HexStrToInt) → 0xabc bytes.
    assert_eq!(assemble_one("nop abc", 0x1000).unwrap().len(), 0xabc);
    assert_eq!(assemble_one("nop", 0x1000).unwrap(), vec![0x90]);
  }

  #[test]
  fn nop_with_invalid_count_errors() {
    // `h`/`H` suffix, `#` decimal and `(int)` prefixes are NOT the CE hex-count
    // form (ConvertHexStrToRealStr rejects them) → error, not hex.
    assert!(assemble_one("nop 0", 0x1000).is_err());
    assert!(assemble_one("nop 10h", 0x1000).is_err());
    assert!(assemble_one("nop 10H", 0x1000).is_err());
    assert!(assemble_one("nop #8", 0x1000).is_err());
    assert!(assemble_one("nop (int)8", 0x1000).is_err());
    assert!(assemble_one("nop foo", 0x1000).is_err());
    assert!(assemble_one("nop -1", 0x1000).is_err());
    // oversized count → bounded by the sanity cap
    assert!(assemble_one("nop 1000000", 0x1000).is_err());
  }

  #[test]
  fn lock_prefix_on_alu_and_errors() {
    // lock add dword ptr [100h],1 → F0 83 04 25 00 01 00 00 01
    let bytes = assemble_one("lock add dword ptr [100h],1", 0x1000).unwrap();
    assert_eq!(bytes, vec![0xF0, 0x83, 0x04, 0x25, 0x00, 0x01, 0x00, 0x00, 0x01]);
    assert!(assemble_one("lock foo", 0x1000).is_err());
    assert!(assemble_one("lock", 0x1000).is_err());
  }

  #[test]
  fn sib_base_index_scale() {
    // mov rax,[rbx+rcx*4] → 48 8B 04 8B (SIB: scale=4, index=rcx, base=rbx)
    assert_eq!(assemble_one("mov rax,[rbx+rcx*4]", 0x1000).unwrap(), vec![0x48, 0x8B, 0x04, 0x8B]);
    // mov dword ptr [rbx+rax*4+8],1 → C7 44 83 08 01 00 00 00
    assert_eq!(assemble_one("mov dword ptr [rbx+rax*4+8],1", 0x1000).unwrap(), vec![0xC7, 0x44, 0x83, 0x08, 0x01, 0x00, 0x00, 0x00]);
    // index term may appear first, with disp (16 is hex → 0x16)
    assert_eq!(assemble_one("mov rax,[rcx*8+rbx+16]", 0x1000).unwrap(), vec![0x48, 0x8B, 0x44, 0xCB, 0x16]);
    // 32-bit index with 64-bit base promotes to the 64-bit index register
    assert_eq!(assemble_one("mov rax,[rbx+ecx*4]", 0x1000).unwrap(), vec![0x48, 0x8B, 0x04, 0x8B]);
    // 32-bit index only, no base → promoted to 64-bit index
    assert_eq!(assemble_one("mov rax,[ecx*4]", 0x1000).unwrap(), vec![0x48, 0x8B, 0x04, 0x8D, 0x00, 0x00, 0x00, 0x00]);
    // 32-bit base + 32-bit index → 67-prefixed 32-bit addressing
    assert_eq!(assemble_one("mov eax,[eax+ecx*4]", 0x1000).unwrap(), vec![0x67, 0x8B, 0x04, 0x88]);
  }

  #[test]
  fn sib_index_only() {
    // mov rax,[rax*2] → 48 8B 04 45 00 00 00 00 (no base → disp32)
    assert_eq!(assemble_one("mov rax,[rax*2]", 0x1000).unwrap(), vec![0x48, 0x8B, 0x04, 0x45, 0x00, 0x00, 0x00, 0x00]);
    // mov rax,[rcx*8+16] → 48 8B 04 CD 16 00 00 00 (16 is hex by convention)
    assert_eq!(assemble_one("mov rax,[rcx*8+16]", 0x1000).unwrap(), vec![0x48, 0x8B, 0x04, 0xCD, 0x16, 0x00, 0x00, 0x00]);
  }

  #[test]
  fn base_plus_index_scale_one() {
    // mov rax,[rax+rbx] → 48 8B 04 18 (no scale)
    assert_eq!(assemble_one("mov rax,[rax+rbx]", 0x1000).unwrap(), vec![0x48, 0x8B, 0x04, 0x18]);
  }

  #[test]
  fn segment_override_prefixes() {
    // mov rax,gs:[rax+8] → 65 48 8B 40 08
    assert_eq!(assemble_one("mov rax,gs:[rax+8]", 0x1000).unwrap(), vec![0x65, 0x48, 0x8B, 0x40, 0x08]);
    // mov rax,fs:[0x30] → 64 48 A1 <moffs64> (iced picks the moffs form for
    // a bare absolute load, with the FS prefix)
    assert_eq!(assemble_one("mov rax,fs:[0x30]", 0x1000).unwrap(), vec![0x64, 0x48, 0xA1, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    // uppercase segment mnemonic
    assert_eq!(assemble_one("mov rax,FS:[rax+8]", 0x1000).unwrap(), vec![0x64, 0x48, 0x8B, 0x40, 0x08]);
  }

  #[test]
  fn r16_sib_addressing() {
    // iced rejects 16-bit addressing ([bx+si]) in 64-bit code, so those fail
    assert!(assemble_one("mov ax,[bx+si]", 0x1000).is_err());
    assert!(assemble_one("mov ax,[bp+di+4]", 0x1000).is_err());
    // neg ax → 66 F7 D8
    assert_eq!(assemble_one("neg ax", 0x1000).unwrap(), vec![0x66, 0xF7, 0xD8]);
  }

  #[test]
  fn invalid_sib_combos_rejected() {
    // 16-bit index scale, r16 index without base, reg*3 etc.
    assert!(assemble_one("mov rax,[bx*2]", 0x1000).is_err());
    assert!(assemble_one("mov rax,[rax*3]", 0x1000).is_err());
    assert!(assemble_one("mov rax,[rax+rbx+rcx]", 0x1000).is_err());
    assert!(assemble_one("mov rax,[rax*2+rbx*4]", 0x1000).is_err());
    // base too narrow for a qword access
    assert!(assemble_one("mov rax,[eax]", 0x1000).is_err());
    assert!(assemble_one("mov rax,[ax]", 0x1000).is_err());
  }

  #[test]
  fn simd_and_k_encodings() {
    let check = |line: &str, bytes: Vec<u8>| {
      assert_eq!(assemble_one(line, 0x1000).unwrap(), bytes, "{}", line);
    };
    // SSE
    check("addps xmm0, xmm1", vec![0x0F, 0x58, 0xC1]);
    check("addps xmm0, xmmword ptr [rax]", vec![0x0F, 0x58, 0x00]);
    check("movsd xmm0, xmm1", vec![0xF2, 0x0F, 0x10, 0xC1]);
    check("comiss xmm0, xmm1", vec![0x0F, 0x2F, 0xC1]);
    check("cvtsi2sd xmm0, eax", vec![0xF2, 0x0F, 0x2A, 0xC0]);
    check("cvttsd2si eax, xmm0", vec![0xF2, 0x0F, 0x2C, 0xC0]);
    check("cvtsd2ss xmm0, xmm1", vec![0xF2, 0x0F, 0x5A, 0xC1]);
    check("pinsrw xmm0, eax, 1", vec![0x66, 0x0F, 0xC4, 0xC0, 0x01]);
    check("pextrw eax, xmm0, 1", vec![0x66, 0x0F, 0xC5, 0xC0, 0x01]);
    check("pinsrd xmm0, eax, 1", vec![0x66, 0x0F, 0x3A, 0x22, 0xC0, 0x01]);
    check("pextrd eax, xmm0, 1", vec![0x66, 0x0F, 0x3A, 0x16, 0xC0, 0x01]);
    check("ldmxcsr dword ptr [rax]", vec![0x0F, 0xAE, 0x10]);
    // AVX packed
    check("vaddps xmm0, xmm1, xmm2", vec![0xC5, 0xF0, 0x58, 0xC2]);
    check("vaddps ymm0, ymm1, ymm2", vec![0xC5, 0xF4, 0x58, 0xC2]);
    check("vaddps zmm0, zmm1, zmm2", vec![0x62, 0xF1, 0x74, 0x48, 0x58, 0xC2]);
    check("vaddps zmm0, zmm1, zmmword ptr [rax]", vec![0x62, 0xF1, 0x74, 0x48, 0x58, 0x00]);
    check("vpermpd ymm0, ymm1, 1", vec![0xC4, 0xE3, 0xFD, 0x01, 0xC1, 0x01]);
    check("vperm2f128 ymm0, ymm1, ymm2, 1", vec![0xC4, 0xE3, 0x75, 0x06, 0xC2, 0x01]);
    check("vcmpps k1, zmm0, zmm1, 0", vec![0x62, 0xF1, 0x7C, 0x48, 0xC2, 0xC9, 0x00]);
    check("vcmpps xmm0, xmm1, xmm2, 0", vec![0xC5, 0xF0, 0xC2, 0xC2, 0x00]);
    check("vsqrtps xmm0, xmm1", vec![0xC5, 0xF8, 0x51, 0xC1]);
    check("vsqrtps zmm0, zmm1", vec![0x62, 0xF1, 0x7C, 0x48, 0x51, 0xC1]);
    check("vrcpps xmm0, xmm1", vec![0xC5, 0xF8, 0x53, 0xC1]);
    check("vpand xmm0, xmm1, xmm2", vec![0xC5, 0xF1, 0xDB, 0xC2]);
    check("vpand ymm0, ymm1, ymm2", vec![0xC5, 0xF5, 0xDB, 0xC2]);
    check("vpandn xmm0, xmm1, xmm2", vec![0xC5, 0xF1, 0xDF, 0xC2]);
    check("vpsllw ymm0, ymm1, 4", vec![0xC5, 0xFD, 0x71, 0xF1, 0x04]);
    check("vpslldq ymm0, ymm1, 4", vec![0xC5, 0xFD, 0x73, 0xF9, 0x04]);
    check("vmovdqu ymm0, ymmword ptr [rax]", vec![0xC5, 0xFE, 0x6F, 0x00]);
    check("vmovdqa64 zmm0, zmm1", vec![0x62, 0xF1, 0xFD, 0x48, 0x6F, 0xC1]);
    check("vmulps zmm0, zmm1, zmm2", vec![0x62, 0xF1, 0x74, 0x48, 0x59, 0xC2]);
    check("vroundsd xmm0, xmm1, xmm2, 1", vec![0xC4, 0xE3, 0x71, 0x0B, 0xC2, 0x01]);
    check("vpmovzxbd xmm0, xmm1", vec![0xC4, 0xE2, 0x79, 0x31, 0xC1]);
    check("vpmovsxbw ymm0, xmm1", vec![0xC4, 0xE2, 0x7D, 0x20, 0xC1]);
    check("vinserti128 ymm0, ymm1, xmm2, 1", vec![0xC4, 0xE3, 0x75, 0x38, 0xC2, 0x01]);
    check("vextracti128 xmm0, ymm1, 1", vec![0xC4, 0xE3, 0x7D, 0x39, 0xC8, 0x01]);
    check("vpinsrb xmm0, xmm1, eax, 3", vec![0xC4, 0xE3, 0x71, 0x20, 0xC0, 0x03]);
    check("vpextrb eax, xmm1, 3", vec![0xC4, 0xE3, 0x79, 0x14, 0xC8, 0x03]);
    check("vpbroadcastd zmm0, eax", vec![0x62, 0xF2, 0x7D, 0x48, 0x7C, 0xC0]);
    check("vblendvps xmm0, xmm1, xmm2, xmm3", vec![0xC4, 0xE3, 0x71, 0x4A, 0xC2, 0x30]);
    // scalar AVX moves
    check("vmovsd xmm0, xmm1, xmm2", vec![0xC5, 0xF3, 0x10, 0xC2]);
    check("vmovss xmm0, xmm1, xmm2", vec![0xC5, 0xF2, 0x10, 0xC2]);
    // K-registers
    check("kmovd k1, eax", vec![0xC5, 0xF9, 0x92, 0xC8]);
    check("kandb k1, k2, k3", vec![0xC5, 0xED, 0x41, 0xCB]);
    check("kandw k1, k2, k3", vec![0xC5, 0xEC, 0x41, 0xCB]);
    check("knotb k1, k2", vec![0xC5, 0xF9, 0x44, 0xCA]);
    check("knotq k1, k2", vec![0xC4, 0xE1, 0xF8, 0x44, 0xCA]);
    check("kshiftlb k1, k2, 1", vec![0xC4, 0xE3, 0x79, 0x32, 0xCA, 0x01]);
    check("kshiftrw k1, k2, 2", vec![0xC4, 0xE3, 0xF9, 0x30, 0xCA, 0x02]);
    check("ktestw k1, k2", vec![0xC5, 0xF8, 0x99, 0xCA]);
    check("kortestd k1, k2", vec![0xC4, 0xE1, 0xF9, 0x98, 0xCA]);
    check("kunpckbw k1, k2, k3", vec![0xC5, 0xED, 0x4B, 0xCB]);
    check("vmovmskps eax, ymm0", vec![0xC5, 0xFC, 0x50, 0xC0]);
    check("vpmovmskb eax, ymm0", vec![0xC5, 0xFD, 0xD7, 0xC0]);
    // MMX
    check("paddb mm0, mm1", vec![0x0F, 0xFC, 0xC1]);
    check("paddw mm0, qword ptr [rax]", vec![0x0F, 0xFD, 0x00]);
    check("psubd mm0, mm1", vec![0x0F, 0xFA, 0xC1]);
    check("pmullw mm0, mm1", vec![0x0F, 0xD5, 0xC1]);
    check("pmuludq mm0, mm1", vec![0x0F, 0xF4, 0xC1]);
    check("pand mm0, mm1", vec![0x0F, 0xDB, 0xC1]);
    check("pxor mm0, mm1", vec![0x0F, 0xEF, 0xC1]);
    check("pcmpeqb mm0, mm1", vec![0x0F, 0x74, 0xC1]);
    check("pcmpgtd mm0, mm1", vec![0x0F, 0x66, 0xC1]);
    check("packsswb mm0, mm1", vec![0x0F, 0x63, 0xC1]);
    check("punpckhbw mm0, mm1", vec![0x0F, 0x68, 0xC1]);
    check("pavgb mm0, mm1", vec![0x0F, 0xE0, 0xC1]);
    check("pminub mm0, mm1", vec![0x0F, 0xDA, 0xC1]);
    check("pmaxsw mm0, mm1", vec![0x0F, 0xEE, 0xC1]);
    check("psadbw mm0, mm1", vec![0x0F, 0xF6, 0xC1]);
    check("pshufb mm0, mm1", vec![0x0F, 0x38, 0x00, 0xC1]);
    check("psignw mm0, mm1", vec![0x0F, 0x38, 0x09, 0xC1]);
    check("phaddd mm0, mm1", vec![0x0F, 0x38, 0x02, 0xC1]);
    check("psllw mm0, mm1", vec![0x0F, 0xF1, 0xC1]);
    check("psllw mm0, 4", vec![0x0F, 0x71, 0xF0, 0x04]);
    check("psrld mm0, 4", vec![0x0F, 0x72, 0xD0, 0x04]);
    check("psraw mm0, mm1", vec![0x0F, 0xE1, 0xC1]);
    check("pshufw mm0, mm1, 0x1B", vec![0x0F, 0x70, 0xC1, 0x1B]);
    check("palignr mm0, mm1, 4", vec![0x0F, 0x3A, 0x0F, 0xC1, 0x04]);
    check("movd mm0, eax", vec![0x0F, 0x6E, 0xC0]);
    check("movd eax, mm0", vec![0x0F, 0x7E, 0xC0]);
    check("movd mm0, dword ptr [rax]", vec![0x0F, 0x6E, 0x00]);
    check("movd dword ptr [rax], mm0", vec![0x0F, 0x7E, 0x00]);
    check("movq mm0, mm1", vec![0x0F, 0x6F, 0xC1]);
    check("movq mm0, rax", vec![0x48, 0x0F, 0x6E, 0xC0]);
    check("movq rax, mm0", vec![0x48, 0x0F, 0x7E, 0xC0]);
    check("movq mm0, qword ptr [rax]", vec![0x0F, 0x6F, 0x00]);
    check("movq qword ptr [rax], mm0", vec![0x0F, 0x7F, 0x00]);
    check("movdq2q mm0, xmm1", vec![0xF2, 0x0F, 0xD6, 0xC1]);
    check("movq2dq xmm0, mm1", vec![0xF3, 0x0F, 0xD6, 0xC1]);
    check("maskmovq mm0, mm1", vec![0x0F, 0xF7, 0xC1]);
    check("movntq qword ptr [rax], mm0", vec![0x0F, 0xE7, 0x00]);
    check("emms", vec![0x0F, 0x77]);
    check("pinsrw mm0, eax, 1", vec![0x0F, 0xC4, 0xC0, 0x01]);
    check("pextrw eax, mm0, 1", vec![0x0F, 0xC5, 0xC0, 0x01]);
    check("pmovmskb eax, mm0", vec![0x0F, 0xD7, 0xC0]);
    // FMA3 (packed)
    check("vfmadd132ps xmm0,xmm1,xmm2", vec![0xC4, 0xE2, 0x71, 0x98, 0xC2]);
    check("vfmadd213pd ymm0,ymm1,ymm2", vec![0xC4, 0xE2, 0xF5, 0xA8, 0xC2]);
    check("vfnmadd231ps zmm0,zmm1,zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0xBC, 0xC2]);
    check("vfmsubadd231pd ymm0,ymm1,ymm2", vec![0xC4, 0xE2, 0xF5, 0xB7, 0xC2]);
    check("vfmadd132ps xmm0,xmm1,xmmword ptr [rax]", vec![0xC4, 0xE2, 0x71, 0x98, 0x00]);
    // FMA3 (scalar)
    check("vfmadd132sd xmm0,xmm1,xmm2", vec![0xC4, 0xE2, 0xF1, 0x99, 0xC2]);
    check("vfmadd213ss xmm0,xmm1,xmm2", vec![0xC4, 0xE2, 0x71, 0xA9, 0xC2]);
    check("vfnmadd231sd xmm0,xmm1,qword ptr [rax]", vec![0xC4, 0xE2, 0xF1, 0xBD, 0x00]);
    // VNNI + BF16
    check("vpdpbusd xmm0,xmm1,xmm2", vec![0xC4, 0xE2, 0x71, 0x50, 0xC2]);
    check("vpdpbusds zmm0,zmm1,zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x51, 0xC2]);
    check("vdpbf16ps ymm0,ymm1,ymm2", vec![0x62, 0xF2, 0x76, 0x28, 0x52, 0xC2]);
    check("vcvtne2ps2bf16 xmm0,xmm1,xmm2", vec![0x62, 0xF2, 0x77, 0x08, 0x72, 0xC2]);
    check("vcvtneps2bf16 ymm0,zmm1", vec![0x62, 0xF2, 0x7E, 0x48, 0x72, 0xC1]);
    check("vcvtneps2bf16 xmm0,xmmword ptr [rax]", vec![0xC4, 0xE2, 0x7A, 0x72, 0x00]);
    // AVX2 variable shifts + maskmov
    check("vpsllvd xmm0,xmm1,xmm2", vec![0xC4, 0xE2, 0x71, 0x47, 0xC2]);
    check("vpsravq zmm0,zmm1,zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x46, 0xC2]);
    check("vpmaskmovd xmm0,xmm1,xmmword ptr [rax]", vec![0xC4, 0xE2, 0x71, 0x8C, 0x00]);
    check("vpmaskmovq ymmword ptr [rax],ymm1,ymm2", vec![0xC4, 0xE2, 0xF5, 0x8E, 0x10]);
    // AVX512 extras
    check("vpternlogd zmm0,zmm1,zmm2,0x96", vec![0x62, 0xF3, 0x75, 0x48, 0x25, 0xC2, 0x96]);
    check("vpcmpd k1,zmm0,zmm1,0", vec![0x62, 0xF3, 0x7D, 0x48, 0x1F, 0xC9, 0x00]);
    check("vpcmpuq k1,zmm0,zmm1,5", vec![0x62, 0xF3, 0xFD, 0x48, 0x1E, 0xC9, 0x05]);
    check("vpermi2b zmm0,zmm1,zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x75, 0xC2]);
    check("vpermt2ps ymm0,ymm1,ymm2", vec![0x62, 0xF2, 0x75, 0x28, 0x7F, 0xC2]);
    check("vshufi32x4 zmm0,zmm1,zmm2,0x1B", vec![0x62, 0xF3, 0x75, 0x48, 0x43, 0xC2, 0x1B]);
    check("vshuff64x2 ymm0,ymm1,ymm2,1", vec![0x62, 0xF3, 0xF5, 0x28, 0x23, 0xC2, 0x01]);
    check("vpmovdb xmm0,zmm1", vec![0x62, 0xF2, 0x7E, 0x48, 0x31, 0xC8]);
    check("vpmovdw ymm0,zmm1", vec![0x62, 0xF2, 0x7E, 0x48, 0x33, 0xC8]);
    check("vpmovusdw ymm0,zmm1", vec![0x62, 0xF2, 0x7E, 0x48, 0x13, 0xC8]);
    check("vpmovqb xmm0,zmm1", vec![0x62, 0xF2, 0x7E, 0x48, 0x32, 0xC8]);
    check("vpmovdb xmmword ptr [rax],zmm1", vec![0x62, 0xF2, 0x7E, 0x48, 0x31, 0x08]);
    // FP16 packed
    check("vaddph zmm0,zmm1,zmm2", vec![0x62, 0xF5, 0x74, 0x48, 0x58, 0xC2]);
    check("vfcmulcph zmm0,zmm1,zmm2", vec![0x62, 0xF6, 0x77, 0x48, 0xD6, 0xC2]);
    check("vgetexpph ymm0,ymm1", vec![0x62, 0xF6, 0x7D, 0x28, 0x42, 0xC1]);
    check("vrndscaleph zmm0,zmm1,4", vec![0x62, 0xF3, 0x7C, 0x48, 0x08, 0xC1, 0x04]);
    check("vfpclassph k1,zmm0,5", vec![0x62, 0xF3, 0x7C, 0x48, 0x66, 0xC8, 0x05]);
    check("vcmpph k1,zmm0,zmm1,0", vec![0x62, 0xF3, 0x7C, 0x48, 0xC2, 0xC9, 0x00]);
    check("vcmpeqph k1,zmm0,zmm1", vec![0x62, 0xF3, 0x7C, 0x48, 0xC2, 0xC9, 0x00]);
    // FP16 scalar
    check("vaddsh xmm0,xmm1,xmm2", vec![0x62, 0xF5, 0x76, 0x08, 0x58, 0xC2]);
    check("vaddsh xmm0,xmm1,word ptr [rax]", vec![0x62, 0xF5, 0x76, 0x08, 0x58, 0x00]);
    check("vfcmulcsh xmm0,xmm1,xmm2", vec![0x62, 0xF6, 0x77, 0x08, 0xD7, 0xC2]);
    check("vcmpsh k1,xmm0,xmm1,0", vec![0x62, 0xF3, 0x7E, 0x08, 0xC2, 0xC9, 0x00]);
    check("vcomish xmm0,word ptr [rax]", vec![0x62, 0xF5, 0x7C, 0x08, 0x2F, 0x00]);
    check("vfpclasssh k1,xmm0,0", vec![0x62, 0xF3, 0x7C, 0x08, 0x67, 0xC8, 0x00]);
    check("vmovsh xmm0,xmm1,xmm2", vec![0x62, 0xF5, 0x76, 0x08, 0x10, 0xC2]);
    check("vmovsh xmm0,word ptr [rax]", vec![0x62, 0xF5, 0x7E, 0x08, 0x10, 0x00]);
    check("vmovsh word ptr [rax],xmm0", vec![0x62, 0xF5, 0x7E, 0x08, 0x11, 0x00]);
    // FP16 conversions
    check("vcvtph2ps ymm0,xmm1", vec![0xC4, 0xE2, 0x7D, 0x13, 0xC1]);
    check("vcvtph2ps zmm0,ymmword ptr [rax]", vec![0x62, 0xF2, 0x7D, 0x48, 0x13, 0x00]);
    check("vcvtdq2ph ymm0,zmmword ptr [rax]", vec![0x62, 0xF5, 0x7C, 0x48, 0x5B, 0x00]);
    check("vcvtps2ph xmm0,ymm1,0", vec![0xC4, 0xE3, 0x7D, 0x1D, 0xC8, 0x00]);
    check("vcvtps2ph xmmword ptr [rax],ymm1,0", vec![0xC4, 0xE3, 0x7D, 0x1D, 0x08, 0x00]);
    check("vcvtqq2ph xmm0,zmm1", vec![0x62, 0xF5, 0xFC, 0x48, 0x5B, 0xC1]);
    check("vcvtph2dq zmm0,ymm1", vec![0x62, 0xF5, 0x7D, 0x48, 0x5B, 0xC1]);
    check("vcvtph2qq zmm0,xmm1", vec![0x62, 0xF5, 0x7D, 0x48, 0x7B, 0xC1]);
    check("vcvtph2udq zmm0,ymm1", vec![0x62, 0xF5, 0x7C, 0x48, 0x79, 0xC1]);
    check("vcvtneoph2ps ymm0,xmmword ptr [rax]", vec![0xC4, 0xE2, 0x7C, 0xB0, 0x00]);
    check("vbcstnesh2ps xmm0,qword ptr [rax]", vec![0xC4, 0xE2, 0x79, 0xB1, 0x00]);
    check("vcvtsh2si eax,xmm0", vec![0x62, 0xF5, 0x7E, 0x08, 0x2D, 0xC0]);
    check("vcvtsh2si rax,xmm0", vec![0x62, 0xF5, 0xFE, 0x08, 0x2D, 0xC0]);
    check("vcvtsi2sh xmm0,xmm1,eax", vec![0x62, 0xF5, 0x76, 0x08, 0x2A, 0xC0]);
    check("vcvtsh2sd xmm0,xmm1,xmm2", vec![0x62, 0xF5, 0x76, 0x08, 0x5A, 0xC2]);
    check("vcvtss2sh xmm0,xmm1,xmm2", vec![0x62, 0xF5, 0x74, 0x08, 0x1D, 0xC2]);
    // AMX (tdpbussd not in iced 1.21)
    check("tdpbssd tmm0,tmm1,tmm2", vec![0xC4, 0xE2, 0x6B, 0x5E, 0xC1]);
    check("tdpbsud tmm0,tmm1,tmm2", vec![0xC4, 0xE2, 0x6A, 0x5E, 0xC1]);
    check("tdpbusd tmm0,tmm1,tmm2", vec![0xC4, 0xE2, 0x69, 0x5E, 0xC1]);
    check("tdpbuud tmm0,tmm1,tmm2", vec![0xC4, 0xE2, 0x68, 0x5E, 0xC1]);
    check("tdpbf16ps tmm0,tmm1,tmm2", vec![0xC4, 0xE2, 0x6A, 0x5C, 0xC1]);
    check("tdpfp16ps tmm0,tmm1,tmm2", vec![0xC4, 0xE2, 0x6B, 0x5C, 0xC1]);
    check("tileloadd tmm0,[rax]", vec![0xC4, 0xE2, 0x7B, 0x4B, 0x04, 0x20]);
    check("tileloaddt1 tmm0,[rax]", vec![0xC4, 0xE2, 0x79, 0x4B, 0x04, 0x20]);
    check("tilestored [rax],tmm0", vec![0xC4, 0xE2, 0x7A, 0x4B, 0x04, 0x20]);
    check("tilezero tmm0", vec![0xC4, 0xE2, 0x7B, 0x49, 0xC0]);
    check("tilerelease", vec![0xC4, 0xE2, 0x78, 0x49, 0xC0]);

    // Gather/scatter (VSIB). VEX gathers are 3-op (dest, mem, mask); EVEX
    // gathers/scatters are 2-op and always masked with {k1}.
    check("vgatherdps xmm0, dword ptr [rax+xmm1*4], xmm2", vec![0xC4, 0xE2, 0x69, 0x92, 0x04, 0x88]);
    check("vgatherdps ymm0, dword ptr [rax+ymm1*4], ymm2", vec![0xC4, 0xE2, 0x6D, 0x92, 0x04, 0x88]);
    check("vgatherdps zmm0, dword ptr [rax+zmm1*4]", vec![0x62, 0xF2, 0x7D, 0x49, 0x92, 0x04, 0x88]);
    check("vgatherdpd xmm0, qword ptr [rax+xmm1*8], xmm2", vec![0xC4, 0xE2, 0xE9, 0x92, 0x04, 0xC8]);
    check("vgatherqps xmm0, dword ptr [rax+xmm1*4], xmm2", vec![0xC4, 0xE2, 0x69, 0x93, 0x04, 0x88]);
    check("vpgatherdd xmm0, dword ptr [rax+xmm1*4], xmm2", vec![0xC4, 0xE2, 0x69, 0x90, 0x04, 0x88]);
    check("vpgatherdq ymm0, qword ptr [rax+xmm1*8], ymm2", vec![0xC4, 0xE2, 0xED, 0x90, 0x04, 0xC8]);
    check("vpgatherqd xmm0, dword ptr [rax+xmm1*4], xmm2", vec![0xC4, 0xE2, 0x69, 0x91, 0x04, 0x88]);
    check("vpgatherqq ymm0, qword ptr [rax+ymm1*8], ymm2", vec![0xC4, 0xE2, 0xED, 0x91, 0x04, 0xC8]);
    check("vscatterdps dword ptr [rax+zmm1*4], zmm0", vec![0x62, 0xF2, 0x7D, 0x49, 0xA2, 0x04, 0x88]);
    check("vpscatterdd dword ptr [rax+zmm1*4], zmm0", vec![0x62, 0xF2, 0x7D, 0x49, 0xA0, 0x04, 0x88]);
    check("vscatterqps dword ptr [rax+zmm1*4], ymm0", vec![0x62, 0xF2, 0x7D, 0x49, 0xA3, 0x04, 0x88]);
    check("vpscatterqd dword ptr [rax+zmm1*4], ymm0", vec![0x62, 0xF2, 0x7D, 0x49, 0xA1, 0x04, 0x88]);
    check("vpscatterqq qword ptr [rax+zmm1*8], zmm0", vec![0x62, 0xF2, 0xFD, 0x49, 0xA1, 0x04, 0xC8]);
    check("vgatherdps xmm0, dword ptr [xmm1*4], xmm2", vec![0xC4, 0xE2, 0x69, 0x92, 0x04, 0x8D, 0x00, 0x00, 0x00, 0x00]);
    check("vgatherdps ymm0, dword ptr [rax+ymm1*4+32], ymm2", vec![0xC4, 0xE2, 0x6D, 0x92, 0x44, 0x88, 0x32]);
  }

  #[test]
  fn evex_modifier_syntax() {
    let check = |line: &str, bytes: Vec<u8>| {
      assert_eq!(assemble_one(line, 0x1000).unwrap(), bytes, "{}", line);
    };
    // {k1}-{k7} opmask / {z} zeroing on register operands.
    check("vaddps zmm0{k1}{z}, zmm1, zmm2", vec![0x62, 0xF1, 0x74, 0xC9, 0x58, 0xC2]);
    check("vaddps zmm0{k2}{z}, zmm1, zmm2", vec![0x62, 0xF1, 0x74, 0xCA, 0x58, 0xC2]);
    check("vmovdqa64 zmm0{k1}, zmm1", vec![0x62, 0xF1, 0xFD, 0x49, 0x6F, 0xC1]);
    check("vmovdqu8 zmm0{k2}{z}, zmm1", vec![0x62, 0xF1, 0x7F, 0xCA, 0x6F, 0xC1]);
    check("vpmovdb xmm0{k1}{z}, zmm1", vec![0x62, 0xF2, 0x7E, 0xC9, 0x31, 0xC8]);
    // Masked k-dest compares take {k}/{sae} on the k register.
    check("vcmpps k1{k2}, zmm0, zmm1, 0", vec![0x62, 0xF1, 0x7C, 0x4A, 0xC2, 0xC9, 0x00]);
    check("vcmpps k1{sae}, zmm0, zmm1, 0", vec![0x62, 0xF1, 0x7C, 0x18, 0xC2, 0xC9, 0x00]);
    // {sae}/{rn-sae}/{rd-sae}/{ru-sae}/{rz-sae} embedded rounding.
    check("vaddps zmm0, zmm1, zmm2{rn-sae}", vec![0x62, 0xF1, 0x74, 0x18, 0x58, 0xC2]);
    // {1toN} memory broadcast (element size named by the ptr qualifier).
    check("vaddps zmm0{k1}, zmm1, dword ptr [rax]{1to16}", vec![0x62, 0xF1, 0x74, 0x59, 0x58, 0x00]);
    check("vaddpd zmm0{k4}, zmm1, qword ptr [rax]{1to8}", vec![0x62, 0xF1, 0xF5, 0x5C, 0x58, 0x00]);
    // Masked store forms ({k} on the memory operand).
    check("vmovdqu8 [rax]{k1}, xmm0", vec![0x62, 0xF1, 0x7F, 0x09, 0x7F, 0x00]);
    check("vmovdqu16 [rax]{k2}, ymm0", vec![0x62, 0xF1, 0xFF, 0x2A, 0x7F, 0x00]);
    // Invalid modifiers are rejected, not silently accepted.
    for line in [
      "vaddps zmm0{z}, zmm1, zmm2",               // {z} without a mask
      "vaddps zmm0, zmm1, dword ptr [rax]{1to3}", // illegal broadcast count
      "vaddps zmm0, zmm1, [rax]{1to16}{k1}",      // broadcast + mask on one operand
      "vaddps zmm0, zmm1, zmm2{bogus}",           // unknown modifier
      "vaddps zmm0, zmm1, zmm2{",                 // unterminated modifier
    ] {
      assert!(assemble_one(line, 0x1000).is_err(), "expected error: {}", line);
    }
  }

  #[test]
  fn avx_completion_encodings() {
    let check = |line: &str, bytes: Vec<u8>| {
      assert_eq!(assemble_one(line, 0x1000).unwrap(), bytes, "{}", line);
    };
    // Unpacks (x/ymm/zmm).
    check("vunpcklps xmm0, xmm1, xmm2", vec![0xC5, 0xF0, 0x14, 0xC2]);
    check("vunpcklps ymm0, ymm1, ymm2", vec![0xC5, 0xF4, 0x14, 0xC2]);
    check("vunpcklps zmm0, zmm1, zmm2", vec![0x62, 0xF1, 0x74, 0x48, 0x14, 0xC2]);
    check("vunpckhpd xmm0, xmm1, xmmword ptr [rax]", vec![0xC5, 0xF1, 0x15, 0x00]);
    check("vunpckhps ymm0, ymm1, ymmword ptr [rax]", vec![0xC5, 0xF4, 0x15, 0x00]);
    // Compare flags (VEX).
    check("vcomiss xmm0, xmm1", vec![0xC5, 0xF8, 0x2F, 0xC1]);
    check("vcomisd xmm0, qword ptr [rax]", vec![0xC5, 0xF9, 0x2F, 0x00]);
    check("vucomiss xmm0, dword ptr [rax]", vec![0xC5, 0xF8, 0x2E, 0x00]);
    // MXCSR.
    check("vldmxcsr dword ptr [rax]", vec![0xC5, 0xF8, 0xAE, 0x10]);
    check("vstmxcsr dword ptr [rax]", vec![0xC5, 0xF8, 0xAE, 0x18]);
    // Low/high moves: 3-op load + 2-op store.
    check("vmovlps xmm0, xmm1, qword ptr [rax]", vec![0xC5, 0xF0, 0x12, 0x00]);
    check("vmovlps qword ptr [rax], xmm0", vec![0xC5, 0xF8, 0x13, 0x00]);
    check("vmovhps xmm0, xmm1, qword ptr [rax]", vec![0xC5, 0xF0, 0x16, 0x00]);
    check("vmovhpd qword ptr [rax], xmm0", vec![0xC5, 0xF9, 0x17, 0x00]);
    check("vmovlhps xmm0, xmm1, xmm2", vec![0xC5, 0xF0, 0x16, 0xC2]);
    check("vmovhlps xmm0, xmm1, xmm2", vec![0xC5, 0xF0, 0x12, 0xC2]);
    // Dup loads.
    check("vmovddup xmm0, xmm1", vec![0xC5, 0xFB, 0x12, 0xC1]);
    check("vmovddup ymm0, ymmword ptr [rax]", vec![0xC5, 0xFF, 0x12, 0x00]);
    check("vmovsldup xmm0, xmm1", vec![0xC5, 0xFA, 0x12, 0xC1]);
    check("vmovshdup ymm0, ymmword ptr [rax]", vec![0xC5, 0xFE, 0x16, 0x00]);
    // Misc loads/moves.
    check("vlddqu xmm0, xmmword ptr [rax]", vec![0xC5, 0xFB, 0xF0, 0x00]);
    check("vlddqu ymm0, ymmword ptr [rax]", vec![0xC5, 0xFF, 0xF0, 0x00]);
    check("vmaskmovdqu xmm0, xmm1", vec![0xC5, 0xF9, 0xF7, 0xC1]);
    // Immediate forms.
    check("vdpps xmm0, xmm1, xmm2, 1", vec![0xC4, 0xE3, 0x71, 0x40, 0xC2, 0x01]);
    check("vdpps ymm0, ymm1, ymmword ptr [rax], 2", vec![0xC4, 0xE3, 0x75, 0x40, 0x00, 0x02]);
    check("vdppd xmm0, xmm1, xmm2, 3", vec![0xC4, 0xE3, 0x71, 0x41, 0xC2, 0x03]);
    check("vmpsadbw xmm0, xmm1, xmm2, 4", vec![0xC4, 0xE3, 0x71, 0x42, 0xC2, 0x04]);
    check("vmpsadbw ymm0, ymm1, ymmword ptr [rax], 5", vec![0xC4, 0xE3, 0x75, 0x42, 0x00, 0x05]);
    // Sign operations.
    check("vpsignb xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x71, 0x08, 0xC2]);
    check("vpsignw ymm0, ymm1, ymm2", vec![0xC4, 0xE2, 0x75, 0x09, 0xC2]);
    check("vpsignd xmm0, xmm1, xmmword ptr [rax]", vec![0xC4, 0xE2, 0x71, 0x0A, 0x00]);
    check("vphminposuw xmm0, xmm1", vec![0xC4, 0xE2, 0x79, 0x41, 0xC1]);
    check("vphminposuw xmm0, xmmword ptr [rax]", vec![0xC4, 0xE2, 0x79, 0x41, 0x00]);
    // String compare (imm), incl. the r64-len forms.
    check("vpcmpistri xmm0, xmm1, 1", vec![0xC4, 0xE3, 0x79, 0x63, 0xC1, 0x01]);
    check("vpcmpistrm xmm0, xmmword ptr [rax], 2", vec![0xC4, 0xE3, 0x79, 0x62, 0x00, 0x02]);
    check("vpcmpestri xmm0, xmm1, 3", vec![0xC4, 0xE3, 0x79, 0x61, 0xC1, 0x03]);
    check("vpcmpestrm64 xmm0, xmmword ptr [rax], 4", vec![0xC4, 0xE3, 0xF9, 0x60, 0x00, 0x04]);
    // New EVEX arms take masks/rounding/broadcast like the rest.
    check("vunpcklps zmm0{k1}{z}, zmm1, zmm2", vec![0x62, 0xF1, 0x74, 0xC9, 0x14, 0xC2]);
    check("vmovddup zmm0{k1}, zmm1", vec![0x62, 0xF1, 0xFF, 0x49, 0x12, 0xC1]);
    // AES: SSE (66 0F 38) and VEX (dest, src1, src2/mem).
    check("aesenc xmm0, xmm1", vec![0x66, 0x0F, 0x38, 0xDC, 0xC1]);
    check("aesenclast xmm0, xmmword ptr [rax]", vec![0x66, 0x0F, 0x38, 0xDD, 0x00]);
    check("aesdec xmm0, xmm1", vec![0x66, 0x0F, 0x38, 0xDE, 0xC1]);
    check("aesdeclast xmm0, xmmword ptr [rax]", vec![0x66, 0x0F, 0x38, 0xDF, 0x00]);
    check("aesimc xmm0, xmm1", vec![0x66, 0x0F, 0x38, 0xDB, 0xC1]);
    check("aeskeygenassist xmm0, xmm1, 1", vec![0x66, 0x0F, 0x3A, 0xDF, 0xC1, 0x01]);
    check("vaesenc xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x71, 0xDC, 0xC2]);
    check("vaesenclast xmm0, xmm1, xmmword ptr [rax]", vec![0xC4, 0xE2, 0x71, 0xDD, 0x00]);
    check("vaesdec xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x71, 0xDE, 0xC2]);
    check("vaesdeclast xmm0, xmm1, xmmword ptr [rax]", vec![0xC4, 0xE2, 0x71, 0xDF, 0x00]);
    check("vaesimc xmm0, xmm1", vec![0xC4, 0xE2, 0x79, 0xDB, 0xC1]);
    check("vaeskeygenassist xmm0, xmm1, 1", vec![0xC4, 0xE3, 0x79, 0xDF, 0xC1, 0x01]);
    // Carry-less multiply.
    check("pclmulqdq xmm0, xmm1, 0", vec![0x66, 0x0F, 0x3A, 0x44, 0xC1, 0x00]);
    check("vpclmulqdq xmm0, xmm1, xmm2, 1", vec![0xC4, 0xE3, 0x71, 0x44, 0xC2, 0x01]);
    // Prefetch (0F 0D /x and 0F 18 /x).
    check("prefetch [rax]", vec![0x0F, 0x0D, 0x00]);
    check("prefetchnta [rax+0x10]", vec![0x0F, 0x18, 0x40, 0x10]);
    check("prefetcht0 [rax]", vec![0x0F, 0x18, 0x08]);
    check("prefetcht1 [rax]", vec![0x0F, 0x18, 0x10]);
    check("prefetcht2 [rax]", vec![0x0F, 0x18, 0x18]);
    check("prefetchw [rax]", vec![0x0F, 0x0D, 0x08]);
    check("prefetchwt1 [rax]", vec![0x0F, 0x0D, 0x10]);
    // Masked AVX loads/stores.
    check("vmaskmovps xmm0, xmm1, xmmword ptr [rax]", vec![0xC4, 0xE2, 0x71, 0x2C, 0x00]);
    check("vmaskmovps ymm0, ymm1, ymmword ptr [rax]", vec![0xC4, 0xE2, 0x75, 0x2C, 0x00]);
    check("vmaskmovps xmmword ptr [rax], xmm1, xmm2", vec![0xC4, 0xE2, 0x71, 0x2E, 0x10]);
    check("vmaskmovpd ymmword ptr [rax], ymm1, ymm2", vec![0xC4, 0xE2, 0x75, 0x2F, 0x10]);
    check("vmaskmovpd ymm0, ymm1, ymmword ptr [rax]", vec![0xC4, 0xE2, 0x75, 0x2D, 0x00]);
    // AVX-VNNI int8 dot product.
    check("vpdpbssd xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x73, 0x50, 0xC2]);
    check("vpdpbssds ymm0, ymm1, ymmword ptr [rax]", vec![0xC4, 0xE2, 0x77, 0x51, 0x00]);
    // Late additions: vpmulld/vpminsb/vpmaxsb (EVEX-capable), vphaddsw/vphsubsw.
    check("vpmulld xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x71, 0x40, 0xC2]);
    check("vpmulld zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x40, 0xC2]);
    check("vpminsb xmm0, xmm1, xmmword ptr [rax]", vec![0xC4, 0xE2, 0x71, 0x38, 0x00]);
    check("vpmaxsb ymm0, ymm1, ymm2", vec![0xC4, 0xE2, 0x75, 0x3C, 0xC2]);
    check("vphaddsw xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x71, 0x03, 0xC2]);
    check("vphsubsw ymm0, ymm1, ymmword ptr [rax]", vec![0xC4, 0xE2, 0x75, 0x07, 0x00]);
    // =================== Phase 4: expand/compress/conflict/count ===================
    check("vexpandps zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x88, 0xC1]);
    check("vexpandpd zmm0, zmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x48, 0x88, 0x00]);
    check("vpexpandd zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x89, 0xC1]);
    check("vpexpandq zmm0, zmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x48, 0x89, 0x00]);
    check("vcompressps xmmword ptr [rax], xmm1", vec![0x62, 0xF2, 0x7D, 0x08, 0x8A, 0x08]);
    check("vcompresspd ymm0, ymm1", vec![0x62, 0xF2, 0xFD, 0x28, 0x8A, 0xC8]);
    check("vpcompressd zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x8B, 0xC8]);
    check("vpcompressq zmmword ptr [rax], zmm1", vec![0x62, 0xF2, 0xFD, 0x48, 0x8B, 0x08]);
    check("vpconflictd zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0xC4, 0xC1]);
    check("vpconflictq zmm0, zmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x48, 0xC4, 0x00]);
    check("vplzcntd zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x44, 0xC1]);
    check("vplzcntq zmm0, zmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x48, 0x44, 0x00]);
    check("vpopcntb zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x54, 0xC1]);
    check("vpopcntw ymm0, ymm1", vec![0x62, 0xF2, 0xFD, 0x28, 0x54, 0xC1]);
    check("vpopcntd xmm0, xmm1", vec![0x62, 0xF2, 0x7D, 0x08, 0x55, 0xC1]);
    check("vpopcntq zmm0, zmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x48, 0x55, 0x00]);
    // =================== Phase 4: recip/sqrt/exp/log ===================
    check("vrcp14ps zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x4C, 0xC1]);
    check("vrcp14pd ymm0, ymmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x28, 0x4C, 0x00]);
    check("vrcp14ss xmm0, xmm1, xmm2", vec![0x62, 0xF2, 0x75, 0x08, 0x4D, 0xC2]);
    check("vrcp14sd xmm0, xmm1, qword ptr [rax]", vec![0x62, 0xF2, 0xF5, 0x08, 0x4D, 0x00]);
    check("vrsqrt14ps zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x4E, 0xC1]);
    check("vrsqrt14pd xmm0, xmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x08, 0x4E, 0x00]);
    check("vrsqrt14ss xmm0, xmm1, xmm2", vec![0x62, 0xF2, 0x75, 0x08, 0x4F, 0xC2]);
    check("vrsqrt14sd xmm0, xmm1, qword ptr [rax]", vec![0x62, 0xF2, 0xF5, 0x08, 0x4F, 0x00]);
    check("vrcp28ps zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0xCA, 0xC1]);
    check("vrcp28pd zmm0, zmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x48, 0xCA, 0x00]);
    check("vrcp28ss xmm0, xmm1, xmm2", vec![0x62, 0xF2, 0x75, 0x08, 0xCB, 0xC2]);
    check("vrcp28sd xmm0, xmm1, qword ptr [rax]", vec![0x62, 0xF2, 0xF5, 0x08, 0xCB, 0x00]);
    check("vrsqrt28ps zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0xCC, 0xC1]);
    check("vrsqrt28pd zmm0, zmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x48, 0xCC, 0x00]);
    check("vrsqrt28ss xmm0, xmm1, xmm2", vec![0x62, 0xF2, 0x75, 0x08, 0xCD, 0xC2]);
    check("vrsqrt28sd xmm0, xmm1, qword ptr [rax]", vec![0x62, 0xF2, 0xF5, 0x08, 0xCD, 0x00]);
    check("vexp2ps zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0xC8, 0xC1]);
    check("vexp2pd zmm0, zmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x48, 0xC8, 0x00]);
    check("vgetexpps zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x42, 0xC1]);
    check("vgetexppd ymm0, ymmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x28, 0x42, 0x00]);
    check("vgetexpss xmm0, xmm1, xmm2", vec![0x62, 0xF2, 0x75, 0x08, 0x43, 0xC2]);
    check("vgetexpsd xmm0, xmm1, qword ptr [rax]", vec![0x62, 0xF2, 0xF5, 0x08, 0x43, 0x00]);
    // =================== Phase 4: 3-op groups ===================
    check("vscalefps zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x2C, 0xC2]);
    check("vscalefpd zmm0, zmm1, zmmword ptr [rax]", vec![0x62, 0xF2, 0xF5, 0x48, 0x2C, 0x00]);
    check("vscalefss xmm0, xmm1, xmm2", vec![0x62, 0xF2, 0x75, 0x08, 0x2D, 0xC2]);
    check("vscalefsd xmm0, xmm1, qword ptr [rax]", vec![0x62, 0xF2, 0xF5, 0x08, 0x2D, 0x00]);
    check("vpmadd52luq zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0xB4, 0xC2]);
    check("vpmadd52huq ymm0, ymm1, ymmword ptr [rax]", vec![0xC4, 0xE2, 0xF5, 0xB5, 0x00]);
    check("vpmultishiftqb zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x83, 0xC2]);
    check("vpermb zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x8D, 0xC2]);
    check("vpermw zmm0, zmm1, zmmword ptr [rax]", vec![0x62, 0xF2, 0xF5, 0x48, 0x8D, 0x00]);
    check("vpsllvw zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x12, 0xC2]);
    check("vpsrlvw ymm0, ymm1, ymm2", vec![0x62, 0xF2, 0xF5, 0x28, 0x10, 0xC2]);
    check("vpsravq zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x46, 0xC2]);
    check("vprolvd zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x15, 0xC2]);
    check("vprorvd zmm0, zmm1, zmmword ptr [rax]", vec![0x62, 0xF2, 0x75, 0x48, 0x14, 0x00]);
    check("vgf2p8mulb zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0xCF, 0xC2]);
    check("vgf2p8mulb ymm0, ymm1, ymmword ptr [rax]", vec![0xC4, 0xE2, 0x75, 0xCF, 0x00]);
    // =================== Phase 4: rotate/round/getmant (imm) ===================
    check("vprold zmm0, zmm1, 1", vec![0x62, 0xF1, 0x7D, 0x48, 0x72, 0xC9, 0x01]);
    check("vprolq zmm0, zmm1, 2", vec![0x62, 0xF1, 0xFD, 0x48, 0x72, 0xC9, 0x02]);
    check("vprord ymm0, ymm1, 3", vec![0x62, 0xF1, 0x7D, 0x28, 0x72, 0xC1, 0x03]);
    check("vprorq zmm0, zmmword ptr [rax], 4", vec![0x62, 0xF1, 0xFD, 0x48, 0x72, 0x00, 0x04]);
    check("vrndscaleps zmm0, zmm1, 5", vec![0x62, 0xF3, 0x7D, 0x48, 0x08, 0xC1, 0x05]);
    check("vrndscalepd ymm0, ymmword ptr [rax], 6", vec![0x62, 0xF3, 0xFD, 0x28, 0x09, 0x00, 0x06]);
    check("vrndscaless xmm0, xmm1, xmm2, 7", vec![0x62, 0xF3, 0x75, 0x08, 0x0A, 0xC2, 0x07]);
    check("vrndscalesd xmm0, xmm1, qword ptr [rax], 8", vec![0x62, 0xF3, 0xF5, 0x08, 0x0B, 0x00, 0x08]);
    check("vgetmantps zmm0, zmm1, 9", vec![0x62, 0xF3, 0x7D, 0x48, 0x26, 0xC1, 0x09]);
    check("vgetmantpd xmm0, xmmword ptr [rax], 10", vec![0x62, 0xF3, 0xFD, 0x08, 0x26, 0x00, 0x10]);
    check("vgetmantss xmm0, xmm1, xmm2, 11", vec![0x62, 0xF3, 0x75, 0x08, 0x27, 0xC2, 0x11]);
    check("vgetmantsd xmm0, xmm1, qword ptr [rax], 12", vec![0x62, 0xF3, 0xF5, 0x08, 0x27, 0x00, 0x12]);
    // =================== Phase 4: 3-op + imm ===================
    check("vgf2p8affineqb xmm0, xmm1, xmm2, 1", vec![0xC4, 0xE3, 0xF1, 0xCE, 0xC2, 0x01]);
    check("vgf2p8affineinvqb zmm0, zmm1, zmm2, 2", vec![0x62, 0xF3, 0xF5, 0x48, 0xCF, 0xC2, 0x02]);
    check("vdbpsadbw zmm0, zmm1, zmm2, 3", vec![0x62, 0xF3, 0x75, 0x48, 0x42, 0xC2, 0x03]);
    check("vfixupimmps zmm0, zmm1, zmm2, 4", vec![0x62, 0xF3, 0x75, 0x48, 0x54, 0xC2, 0x04]);
    check("vfixupimmpd ymm0, ymm1, ymmword ptr [rax], 5", vec![0x62, 0xF3, 0xF5, 0x28, 0x54, 0x00, 0x05]);
    check("vfixupimmss xmm0, xmm1, xmm2, 6", vec![0x62, 0xF3, 0x75, 0x08, 0x55, 0xC2, 0x06]);
    check("vfixupimmsd xmm0, xmm1, qword ptr [rax], 7", vec![0x62, 0xF3, 0xF5, 0x08, 0x55, 0x00, 0x07]);
    check("vpshldd zmm0, zmm1, zmm2, 1", vec![0x62, 0xF3, 0x75, 0x48, 0x71, 0xC2, 0x01]);
    check("vpshldq ymm0, ymm1, ymmword ptr [rax], 2", vec![0x62, 0xF3, 0xF5, 0x28, 0x71, 0x00, 0x02]);
    check("vpshldw zmm0, zmm1, zmm2, 3", vec![0x62, 0xF3, 0xF5, 0x48, 0x70, 0xC2, 0x03]);
    check("vpshrdd zmm0, zmm1, zmm2, 4", vec![0x62, 0xF3, 0x75, 0x48, 0x73, 0xC2, 0x04]);
    check("vpshrdq ymm0, ymm1, ymm2, 5", vec![0x62, 0xF3, 0xF5, 0x28, 0x73, 0xC2, 0x05]);
    check("vpshrdw zmm0, zmm1, zmmword ptr [rax], 6", vec![0x62, 0xF3, 0xF5, 0x48, 0x72, 0x00, 0x06]);
    // =================== Phase 4: k-dest tests/intersect ===================
    check("vptestmb k1, zmm2, zmm3", vec![0x62, 0xF2, 0x6D, 0x48, 0x26, 0xCB]);
    check("vptestmw k1, ymm2, ymmword ptr [rax]", vec![0x62, 0xF2, 0xED, 0x28, 0x26, 0x08]);
    check("vptestmd k1, zmm2, zmm3", vec![0x62, 0xF2, 0x6D, 0x48, 0x27, 0xCB]);
    check("vptestmq k1, xmm2, xmm3", vec![0x62, 0xF2, 0xED, 0x08, 0x27, 0xCB]);
    check("vptestnmb k1, zmm2, zmm3", vec![0x62, 0xF2, 0x6E, 0x48, 0x26, 0xCB]);
    check("vptestnmw k1, ymm2, ymmword ptr [rax]", vec![0x62, 0xF2, 0xEE, 0x28, 0x26, 0x08]);
    check("vptestnmd k1, zmm2, zmm3", vec![0x62, 0xF2, 0x6E, 0x48, 0x27, 0xCB]);
    check("vptestnmq k1, zmm2, zmm3", vec![0x62, 0xF2, 0xEE, 0x48, 0x27, 0xCB]);
    check("vpshufbitqmb k1, zmm2, zmm3", vec![0x62, 0xF2, 0x6D, 0x48, 0x8F, 0xCB]);
    check("vp2intersectd k1, zmm2, zmm3", vec![0x62, 0xF2, 0x6F, 0x48, 0x68, 0xCB]);
    check("vp2intersectq k1, zmm2, zmmword ptr [rax]", vec![0x62, 0xF2, 0xEF, 0x48, 0x68, 0x08]);
    check("vfpclassps k1, zmm2, 1", vec![0x62, 0xF3, 0x7D, 0x48, 0x66, 0xCA, 0x01]);
    check("vfpclasspd k1, ymm2, 2", vec![0x62, 0xF3, 0xFD, 0x28, 0x66, 0xCA, 0x02]);
    check("vfpclassss k1, xmm2, 3", vec![0x62, 0xF3, 0x7D, 0x08, 0x67, 0xCA, 0x03]);
    check("vfpclasssd k1, xmm2, 4", vec![0x62, 0xF3, 0xFD, 0x08, 0x67, 0xCA, 0x04]);
    // =================== Phase 4: mask <-> reg ===================
    check("vpmovb2m k1, zmm2", vec![0x62, 0xF2, 0x7E, 0x48, 0x29, 0xCA]);
    check("vpmovw2m k1, ymm2", vec![0x62, 0xF2, 0xFE, 0x28, 0x29, 0xCA]);
    check("vpmovd2m k1, zmm2", vec![0x62, 0xF2, 0x7E, 0x48, 0x39, 0xCA]);
    check("vpmovq2m k1, zmm2", vec![0x62, 0xF2, 0xFE, 0x48, 0x39, 0xCA]);
    check("vpmovm2b zmm2, k1", vec![0x62, 0xF2, 0x7E, 0x48, 0x28, 0xD1]);
    check("vpmovm2w ymm2, k1", vec![0x62, 0xF2, 0xFE, 0x28, 0x28, 0xD1]);
    check("vpmovm2d zmm2, k1", vec![0x62, 0xF2, 0x7E, 0x48, 0x38, 0xD1]);
    check("vpmovm2q zmm2, k1", vec![0x62, 0xF2, 0xFE, 0x48, 0x38, 0xD1]);
    check("vpbroadcastmb2q zmm2, k1", vec![0x62, 0xF2, 0xFE, 0x48, 0x2A, 0xD1]);
    check("vpbroadcastmw2d ymm2, k1", vec![0x62, 0xF2, 0x7E, 0x28, 0x3A, 0xD1]);
    // =================== Phase 4: lane insert/extract ===================
    check("vextractf32x4 xmm0, zmm1, 1", vec![0x62, 0xF3, 0x7D, 0x48, 0x19, 0xC8, 0x01]);
    check("vextractf64x2 xmm0, ymm1, 1", vec![0x62, 0xF3, 0xFD, 0x28, 0x19, 0xC8, 0x01]);
    check("vextracti32x4 xmm0, zmm1, 2", vec![0x62, 0xF3, 0x7D, 0x48, 0x39, 0xC8, 0x02]);
    check("vextracti64x2 xmm0, ymm1, 2", vec![0x62, 0xF3, 0xFD, 0x28, 0x39, 0xC8, 0x02]);
    check("vextractf32x8 ymm0, zmm1, 1", vec![0x62, 0xF3, 0x7D, 0x48, 0x1B, 0xC8, 0x01]);
    check("vextractf64x4 ymm0, zmm1, 1", vec![0x62, 0xF3, 0xFD, 0x48, 0x1B, 0xC8, 0x01]);
    check("vextracti32x8 ymm0, zmm1, 2", vec![0x62, 0xF3, 0x7D, 0x48, 0x3B, 0xC8, 0x02]);
    check("vextracti64x4 ymm0, zmm1, 2", vec![0x62, 0xF3, 0xFD, 0x48, 0x3B, 0xC8, 0x02]);
    check("vextractf32x4 xmmword ptr [rax], zmm1, 1", vec![0x62, 0xF3, 0x7D, 0x48, 0x19, 0x08, 0x01]);
    check("vextractf32x8 ymmword ptr [rax], zmm1, 1", vec![0x62, 0xF3, 0x7D, 0x48, 0x1B, 0x08, 0x01]);
    check("vinsertf32x4 ymm0, ymm1, xmm2, 1", vec![0x62, 0xF3, 0x75, 0x28, 0x18, 0xC2, 0x01]);
    check("vinsertf64x2 zmm0, zmm1, xmm2, 1", vec![0x62, 0xF3, 0xF5, 0x48, 0x18, 0xC2, 0x01]);
    check("vinserti32x4 ymm0, ymm1, xmm2, 2", vec![0x62, 0xF3, 0x75, 0x28, 0x38, 0xC2, 0x02]);
    check("vinserti64x2 zmm0, zmm1, xmm2, 2", vec![0x62, 0xF3, 0xF5, 0x48, 0x38, 0xC2, 0x02]);
    check("vinsertf32x8 zmm0, zmm1, ymm2, 1", vec![0x62, 0xF3, 0x75, 0x48, 0x1A, 0xC2, 0x01]);
    check("vinsertf64x4 zmm0, zmm1, ymm2, 1", vec![0x62, 0xF3, 0xF5, 0x48, 0x1A, 0xC2, 0x01]);
    check("vinserti32x8 zmm0, zmm1, ymm2, 2", vec![0x62, 0xF3, 0x75, 0x48, 0x3A, 0xC2, 0x02]);
    check("vinserti64x4 zmm0, zmm1, ymm2, 2", vec![0x62, 0xF3, 0xF5, 0x48, 0x3A, 0xC2, 0x02]);
    check("vinsertf32x4 ymm0, ymm1, xmmword ptr [rax], 1", vec![0x62, 0xF3, 0x75, 0x28, 0x18, 0x00, 0x01]);
    check("vinsertf32x8 zmm0, zmm1, ymmword ptr [rax], 1", vec![0x62, 0xF3, 0x75, 0x48, 0x1A, 0x00, 0x01]);
    // =================== Phase 4: 4FMAPS/4VNNIW ===================
    check("v4fmaddps zmm0, zmm1, zmmword ptr [rax]", vec![0x62, 0xF2, 0x77, 0x48, 0x9A, 0x00]);
    check("v4fnmaddps zmm0, zmm1, zmmword ptr [rax]", vec![0x62, 0xF2, 0x77, 0x48, 0xAA, 0x00]);
    check("v4fmaddss xmm0, xmm1, dword ptr [rax]", vec![0x62, 0xF2, 0x77, 0x08, 0x9B, 0x00]);
    check("v4fnmaddss xmm0, xmm1, dword ptr [rax]", vec![0x62, 0xF2, 0x77, 0x08, 0xAB, 0x00]);
    // =================== Phase 4b: align/blend ===================
    check("valignd zmm0, zmm1, zmm2, 2", vec![0x62, 0xF3, 0x75, 0x48, 0x03, 0xC2, 0x02]);
    check("valignq ymm0, ymm1, ymm2, 3", vec![0x62, 0xF3, 0xF5, 0x28, 0x03, 0xC2, 0x03]);
    check("vblendmps zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x65, 0xC2]);
    check("vblendmpd ymm0, ymm1, ymm2", vec![0x62, 0xF2, 0xF5, 0x28, 0x65, 0xC2]);
    check("vpblendmb zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x66, 0xC2]);
    check("vpblendmw ymm0, ymm1, ymm2", vec![0x62, 0xF2, 0xF5, 0x28, 0x66, 0xC2]);
    check("vpblendmd zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x64, 0xC2]);
    check("vpblendmq zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x64, 0xC2]);
    // =================== Phase 4b: qword logical/mul/rotate ===================
    check("vpandq zmm0, zmm1, zmm2", vec![0x62, 0xF1, 0xF5, 0x48, 0xDB, 0xC2]);
    check("vpandnq zmm0, zmm1, zmm2", vec![0x62, 0xF1, 0xF5, 0x48, 0xDF, 0xC2]);
    check("vporq zmm0, zmm1, zmm2", vec![0x62, 0xF1, 0xF5, 0x48, 0xEB, 0xC2]);
    check("vpxorq zmm0, zmm1, zmm2", vec![0x62, 0xF1, 0xF5, 0x48, 0xEF, 0xC2]);
    check("vpmuldq zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x28, 0xC2]);
    check("vpmullq zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x40, 0xC2]);
    check("vprolvq zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x15, 0xC2]);
    check("vprorvq zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x14, 0xC2]);
    check("vpsravw zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x11, 0xC2]);
    check("vpshldvd zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x71, 0xC2]);
    check("vpshldvq zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x71, 0xC2]);
    check("vpshldvw zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x70, 0xC2]);
    check("vpshrdvd zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0x75, 0x48, 0x73, 0xC2]);
    check("vpshrdvq zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x73, 0xC2]);
    check("vpshrdvw zmm0, zmm1, zmm2", vec![0x62, 0xF2, 0xF5, 0x48, 0x72, 0xC2]);
    check("vpabsq zmm0, zmm1", vec![0x62, 0xF2, 0xFD, 0x48, 0x1F, 0xC1]);
    check("vpexpandb zmm0, zmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x62, 0xC1]);
    check("vpexpandw zmm0, zmm1", vec![0x62, 0xF2, 0xFD, 0x48, 0x62, 0xC1]);
    check("vpcompressb [rax], zmm0", vec![0x62, 0xF2, 0x7D, 0x48, 0x63, 0x00]);
    check("vpcompressw [rax], ymm0", vec![0x62, 0xF2, 0xFD, 0x28, 0x63, 0x00]);
    // =================== Phase 4b: broadcasts ===================
    check("vbroadcastf32x2 ymm0, xmm1", vec![0x62, 0xF2, 0x7D, 0x28, 0x19, 0xC1]);
    check("vbroadcastf32x2 zmm0, qword ptr [rax]", vec![0x62, 0xF2, 0x7D, 0x48, 0x19, 0x00]);
    check("vbroadcastf32x4 zmm0, xmmword ptr [rax]", vec![0x62, 0xF2, 0x7D, 0x48, 0x1A, 0x00]);
    check("vbroadcastf64x2 ymm0, xmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x28, 0x1A, 0x00]);
    check("vbroadcasti32x4 zmm0, xmmword ptr [rax]", vec![0x62, 0xF2, 0x7D, 0x48, 0x5A, 0x00]);
    check("vbroadcasti64x2 ymm0, xmmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x28, 0x5A, 0x00]);
    check("vbroadcastf32x8 zmm0, ymmword ptr [rax]", vec![0x62, 0xF2, 0x7D, 0x48, 0x1B, 0x00]);
    check("vbroadcastf64x4 zmm0, ymmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x48, 0x1B, 0x00]);
    check("vbroadcasti32x8 zmm0, ymmword ptr [rax]", vec![0x62, 0xF2, 0x7D, 0x48, 0x5B, 0x00]);
    check("vbroadcasti64x4 zmm0, ymmword ptr [rax]", vec![0x62, 0xF2, 0xFD, 0x48, 0x5B, 0x00]);
    check("vbroadcasti32x2 ymm0, xmm1", vec![0x62, 0xF2, 0x7D, 0x28, 0x59, 0xC1]);
    // =================== Phase 4b: VNNI-INT16 ===================
    check("vpdpbsud xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x72, 0x50, 0xC2]);
    check("vpdpbsuds ymm0, ymm1, ymm2", vec![0xC4, 0xE2, 0x76, 0x51, 0xC2]);
    check("vpdpbuud xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x70, 0x50, 0xC2]);
    check("vpdpwsuds ymm0, ymm1, ymm2", vec![0xC4, 0xE2, 0x76, 0xD3, 0xC2]);
    check("vpdpwusd xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x71, 0xD2, 0xC2]);
    check("vpdpwuuds ymm0, ymm1, ymm2", vec![0xC4, 0xE2, 0x74, 0xD3, 0xC2]);
    // =================== Phase 4b: unsigned converts (pack) ===================
    check("vcvtps2uqq zmm0, ymm1", vec![0x62, 0xF1, 0x7D, 0x48, 0x79, 0xC1]);
    check("vcvttps2qq zmm0, ymm1", vec![0x62, 0xF1, 0x7D, 0x48, 0x7A, 0xC1]);
    check("vcvtudq2pd zmm0, ymm1", vec![0x62, 0xF1, 0x7E, 0x48, 0x7A, 0xC1]);
    check("vcvtuqq2pd zmm0, zmm1", vec![0x62, 0xF1, 0xFE, 0x48, 0x7A, 0xC1]);
    check("vcvtpd2uqq zmm0, zmm1", vec![0x62, 0xF1, 0xFD, 0x48, 0x79, 0xC1]);
    check("vcvttpd2qq zmm0, zmm1", vec![0x62, 0xF1, 0xFD, 0x48, 0x7A, 0xC1]);
    check("vcvtps2udq zmm0, zmm1", vec![0x62, 0xF1, 0x7C, 0x48, 0x79, 0xC1]);
    check("vcvttps2udq zmm0, zmm1", vec![0x62, 0xF1, 0x7C, 0x48, 0x78, 0xC1]);
    check("vcvtudq2ps zmm0, zmm1", vec![0x62, 0xF1, 0x7F, 0x48, 0x7A, 0xC1]);
    check("vcvtuqq2ps ymm0, zmm1", vec![0x62, 0xF1, 0xFF, 0x48, 0x7A, 0xC1]);
    check("vcvtpd2udq ymm0, zmm1", vec![0x62, 0xF1, 0xFC, 0x48, 0x79, 0xC1]);
    check("vcvttpd2udq ymm0, zmm1", vec![0x62, 0xF1, 0xFC, 0x48, 0x78, 0xC1]);
    // =================== Phase 4b: unsigned converts (scalar) ===================
    check("vcvtsd2usi rax, xmm0", vec![0x62, 0xF1, 0xFF, 0x08, 0x79, 0xC0]);
    check("vcvttsd2usi eax, xmm0", vec![0x62, 0xF1, 0x7F, 0x08, 0x78, 0xC0]);
    check("vcvtss2usi rax, xmm0", vec![0x62, 0xF1, 0xFE, 0x08, 0x79, 0xC0]);
    check("vcvttss2usi eax, xmm0", vec![0x62, 0xF1, 0x7E, 0x08, 0x78, 0xC0]);
    check("vcvtsd2usi rax, qword ptr [rax]", vec![0x62, 0xF1, 0xFF, 0x08, 0x79, 0x00]);
    check("vcvtusi2sd xmm0, xmm1, rax", vec![0x62, 0xF1, 0xF7, 0x08, 0x7B, 0xC0]);
    check("vcvtusi2ss xmm0, xmm1, edi", vec![0x62, 0xF1, 0x76, 0x08, 0x7B, 0xC7]);
    check("vcvtusi2sd xmm0, xmm1, qword ptr [rax]", vec![0x62, 0xF1, 0xF7, 0x08, 0x7B, 0x00]);
    // =================== Phase 4b: sign/zero extend ===================
    check("vpmovsxbq zmm0, xmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x22, 0xC1]);
    check("vpmovsxwq ymm0, xmm1", vec![0xC4, 0xE2, 0x7D, 0x24, 0xC1]);
    check("vpmovzxbq zmm0, xmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x32, 0xC1]);
    check("vpmovzxwq zmm0, xmm1", vec![0x62, 0xF2, 0x7D, 0x48, 0x34, 0xC1]);
    check("vpmovsxbq zmm0, qword ptr [rax]", vec![0x62, 0xF2, 0x7D, 0x48, 0x22, 0x00]);
    // =================== Phase 4b: vpsraq ===================
    check("vpsraq zmm0, zmm1, xmm2", vec![0x62, 0xF1, 0xF5, 0x48, 0xE2, 0xC2]);
    check("vpsraq zmm0, zmm1, 3", vec![0x62, 0xF1, 0xFD, 0x48, 0x72, 0xE1, 0x03]);
    check("vpsraq ymm0, ymm1, 2", vec![0x62, 0xF1, 0xFD, 0x28, 0x72, 0xE1, 0x02]);
    check("vpsraq ymm0, ymm1, xmm2", vec![0x62, 0xF1, 0xF5, 0x28, 0xE2, 0xC2]);
    // =================== Phase 4b: gather/scatter prefetch ===================
    check("vgatherpf0dps [rax + zmm0*4] {k1}", vec![0x62, 0xF2, 0x7D, 0x49, 0xC6, 0x0C, 0x80]);
    check("vgatherpf1qpd [rax + zmm0*8] {k1}", vec![0x62, 0xF2, 0xFD, 0x49, 0xC7, 0x14, 0xC0]);
    check("vscatterpf0dps [rax + zmm0*4] {k1}", vec![0x62, 0xF2, 0x7D, 0x49, 0xC6, 0x2C, 0x80]);
    check("vscatterpf1qpd [rax + zmm0*8] {k1}", vec![0x62, 0xF2, 0xFD, 0x49, 0xC7, 0x34, 0xC0]);
    // =================== Phase 4b: VERR/VERW + VMX/SVM ===================
    check("verr ax", vec![0x66, 0x0F, 0x00, 0xE0]);
    check("verw rax", vec![0x48, 0x0F, 0x00, 0xE8]);
    check("verr qword ptr [rax]", vec![0x0F, 0x00, 0x20]);
    check("vmcall", vec![0x0F, 0x01, 0xC1]);
    check("vmxoff", vec![0x0F, 0x01, 0xC4]);
    check("vmlaunch", vec![0x0F, 0x01, 0xC2]);
    check("vmresume", vec![0x0F, 0x01, 0xC3]);
    check("vmfunc", vec![0x0F, 0x01, 0xD4]);
    check("vmmcall", vec![0x0F, 0x01, 0xD9]);
    check("vmrun", vec![0x0F, 0x01, 0xD8]);
    check("vmload", vec![0x0F, 0x01, 0xDA]);
    check("vmsave", vec![0x0F, 0x01, 0xDB]);
    check("vmclear qword ptr [rax]", vec![0x66, 0x0F, 0xC7, 0x30]);
    check("vmxon qword ptr [rax]", vec![0xF3, 0x0F, 0xC7, 0x30]);
    check("vmptrld qword ptr [rax]", vec![0x0F, 0xC7, 0x30]);
    check("vmptrst qword ptr [rax]", vec![0x0F, 0xC7, 0x38]);
    check("vmread rax, rbx", vec![0x0F, 0x78, 0xD8]);
    check("vmread qword ptr [rax], rcx", vec![0x0F, 0x78, 0x08]);
    check("vmwrite rdx, rsi", vec![0x0F, 0x79, 0xD6]);
    check("vmwrite rdx, qword ptr [rax]", vec![0x0F, 0x79, 0x10]);
    // =================== Phase 4b: SHA512/SM3/SM4 ===================
    check("vsha512msg1 ymm0, xmm1", vec![0xC4, 0xE2, 0x7F, 0xCC, 0xC1]);
    check("vsha512msg2 ymm0, ymm1", vec![0xC4, 0xE2, 0x7F, 0xCD, 0xC1]);
    check("vsha512rnds2 ymm0, ymm1, xmm2", vec![0xC4, 0xE2, 0x77, 0xCB, 0xC2]);
    check("vsm3msg1 xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x70, 0xDA, 0xC2]);
    check("vsm3msg2 xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x71, 0xDA, 0xC2]);
    check("vsm3rnds2 xmm0, xmm1, xmm2, 0", vec![0xC4, 0xE3, 0x71, 0xDE, 0xC2, 0x00]);
    check("vsm4key4 ymm0, ymm1, ymm2", vec![0xC4, 0xE2, 0x76, 0xDA, 0xC2]);
    check("vsm4rnds4 xmm0, xmm1, xmm2", vec![0xC4, 0xE2, 0x73, 0xDA, 0xC2]);
    check("vsm4key4 xmm0, xmm1, xmmword ptr [rax]", vec![0xC4, 0xE2, 0x72, 0xDA, 0x00]);
    // =================== Phase 4c: vrange/vreduce ===================
    check("vrangeps xmm0, xmm1, xmm2, 5", vec![0x62, 0xF3, 0x75, 0x08, 0x50, 0xC2, 0x05]);
    check("vrangeps ymm0, ymm1, ymm2, 5", vec![0x62, 0xF3, 0x75, 0x28, 0x50, 0xC2, 0x05]);
    check("vrangeps zmm0, zmm1, zmm2, 5", vec![0x62, 0xF3, 0x75, 0x48, 0x50, 0xC2, 0x05]);
    check("vrangeps xmm0, xmm1, xmmword ptr [rax], 5", vec![0x62, 0xF3, 0x75, 0x08, 0x50, 0x00, 0x05]);
    check("vrangeps ymm0, ymm1, ymmword ptr [rax], 5", vec![0x62, 0xF3, 0x75, 0x28, 0x50, 0x00, 0x05]);
    check("vrangeps zmm0, zmm1, zmmword ptr [rax], 5", vec![0x62, 0xF3, 0x75, 0x48, 0x50, 0x00, 0x05]);
    check("vrangepd xmm0, xmm1, xmm2, 5", vec![0x62, 0xF3, 0xF5, 0x08, 0x50, 0xC2, 0x05]);
    check("vrangepd ymm0, ymm1, ymm2, 5", vec![0x62, 0xF3, 0xF5, 0x28, 0x50, 0xC2, 0x05]);
    check("vrangepd zmm0, zmm1, zmm2, 5", vec![0x62, 0xF3, 0xF5, 0x48, 0x50, 0xC2, 0x05]);
    check("vrangepd zmm0, zmm1, zmmword ptr [rax], 5", vec![0x62, 0xF3, 0xF5, 0x48, 0x50, 0x00, 0x05]);
    check("vrangess xmm0, xmm1, xmm2, 1", vec![0x62, 0xF3, 0x75, 0x08, 0x51, 0xC2, 0x01]);
    check("vrangess xmm0, xmm1, dword ptr [rax], 1", vec![0x62, 0xF3, 0x75, 0x08, 0x51, 0x00, 0x01]);
    check("vrangesd xmm0, xmm1, xmm2, 1", vec![0x62, 0xF3, 0xF5, 0x08, 0x51, 0xC2, 0x01]);
    check("vrangesd xmm0, xmm1, qword ptr [rax], 1", vec![0x62, 0xF3, 0xF5, 0x08, 0x51, 0x00, 0x01]);
    check("vreduceps xmm0, xmm1, 5", vec![0x62, 0xF3, 0x7D, 0x08, 0x56, 0xC1, 0x05]);
    check("vreduceps ymm0, ymm1, 5", vec![0x62, 0xF3, 0x7D, 0x28, 0x56, 0xC1, 0x05]);
    check("vreduceps zmm0, zmm1, 5", vec![0x62, 0xF3, 0x7D, 0x48, 0x56, 0xC1, 0x05]);
    check("vreduceps xmm0, xmmword ptr [rax], 5", vec![0x62, 0xF3, 0x7D, 0x08, 0x56, 0x00, 0x05]);
    check("vreduceps ymm0, ymmword ptr [rax], 5", vec![0x62, 0xF3, 0x7D, 0x28, 0x56, 0x00, 0x05]);
    check("vreduceps zmm0, zmmword ptr [rax], 5", vec![0x62, 0xF3, 0x7D, 0x48, 0x56, 0x00, 0x05]);
    check("vreducepd xmm0, xmm1, 5", vec![0x62, 0xF3, 0xFD, 0x08, 0x56, 0xC1, 0x05]);
    check("vreducepd ymm0, ymm1, 5", vec![0x62, 0xF3, 0xFD, 0x28, 0x56, 0xC1, 0x05]);
    check("vreducepd zmm0, zmm1, 5", vec![0x62, 0xF3, 0xFD, 0x48, 0x56, 0xC1, 0x05]);
    check("vreducepd zmm0, zmmword ptr [rax], 5", vec![0x62, 0xF3, 0xFD, 0x48, 0x56, 0x00, 0x05]);
    check("vreducess xmm0, xmm1, xmm2, 1", vec![0x62, 0xF3, 0x75, 0x08, 0x57, 0xC2, 0x01]);
    check("vreducess xmm0, xmm1, dword ptr [rax], 1", vec![0x62, 0xF3, 0x75, 0x08, 0x57, 0x00, 0x01]);
    check("vreducesd xmm0, xmm1, xmm2, 1", vec![0x62, 0xF3, 0xF5, 0x08, 0x57, 0xC2, 0x01]);
    check("vreducesd xmm0, xmm1, qword ptr [rax], 1", vec![0x62, 0xF3, 0xF5, 0x08, 0x57, 0x00, 0x01]);
    // =================== Phase 4c: truncated unsigned converts ===================
    check("vcvttpd2uqq xmm0, xmm1", vec![0x62, 0xF1, 0xFD, 0x08, 0x78, 0xC1]);
    check("vcvttpd2uqq ymm0, ymm1", vec![0x62, 0xF1, 0xFD, 0x28, 0x78, 0xC1]);
    check("vcvttpd2uqq zmm0, zmm1", vec![0x62, 0xF1, 0xFD, 0x48, 0x78, 0xC1]);
    check("vcvttpd2uqq xmm0, xmmword ptr [rax]", vec![0x62, 0xF1, 0xFD, 0x08, 0x78, 0x00]);
    check("vcvttpd2uqq ymm0, ymmword ptr [rax]", vec![0x62, 0xF1, 0xFD, 0x28, 0x78, 0x00]);
    check("vcvttpd2uqq zmm0, zmmword ptr [rax]", vec![0x62, 0xF1, 0xFD, 0x48, 0x78, 0x00]);
    check("vcvttps2uqq xmm0, xmm1", vec![0x62, 0xF1, 0x7D, 0x08, 0x78, 0xC1]);
    check("vcvttps2uqq ymm0, xmm1", vec![0x62, 0xF1, 0x7D, 0x28, 0x78, 0xC1]);
    check("vcvttps2uqq zmm0, ymm1", vec![0x62, 0xF1, 0x7D, 0x48, 0x78, 0xC1]);
    check("vcvttps2uqq xmm0, xmmword ptr [rax]", vec![0x62, 0xF1, 0x7D, 0x08, 0x78, 0x00]);
    check("vcvttps2uqq ymm0, xmmword ptr [rax]", vec![0x62, 0xF1, 0x7D, 0x28, 0x78, 0x00]);
    check("vcvttps2uqq zmm0, ymmword ptr [rax]", vec![0x62, 0xF1, 0x7D, 0x48, 0x78, 0x00]);
    // =================== Phase 4c: vp4dpwssd ===================
    check("vp4dpwssd zmm0, zmm1, xmmword ptr [rax]", vec![0x62, 0xF2, 0x77, 0x48, 0x52, 0x00]);
    check("vp4dpwssds zmm0, zmm1, xmmword ptr [rax]", vec![0x62, 0xF2, 0x77, 0x48, 0x53, 0x00]);
    // =================== Phase 4c: FMA4 ===================
    check("vfmaddps xmm0, xmm1, xmm2, xmm3", vec![0xC4, 0xE3, 0x71, 0x68, 0xC2, 0x30]);
    check("vfmaddps ymm0, ymm1, ymm2, ymm3", vec![0xC4, 0xE3, 0x75, 0x68, 0xC2, 0x30]);
    check("vfmaddps xmm0, xmm1, xmmword ptr [rax], xmm3", vec![0xC4, 0xE3, 0x71, 0x68, 0x00, 0x30]);
    check("vfmaddps ymm0, ymm1, ymmword ptr [rax], ymm3", vec![0xC4, 0xE3, 0x75, 0x68, 0x00, 0x30]);
    check("vfmaddps xmm0, xmm1, xmm2, xmmword ptr [rax]", vec![0xC4, 0xE3, 0xF1, 0x68, 0x00, 0x20]);
    check("vfmaddps ymm0, ymm1, ymm2, ymmword ptr [rax]", vec![0xC4, 0xE3, 0xF5, 0x68, 0x00, 0x20]);
    check("vfmaddpd xmm0, xmm1, xmm2, xmm3", vec![0xC4, 0xE3, 0x71, 0x69, 0xC2, 0x30]);
    check("vfmaddpd ymm0, ymm1, ymm2, ymm3", vec![0xC4, 0xE3, 0x75, 0x69, 0xC2, 0x30]);
    check("vfmaddpd ymm0, ymm1, ymmword ptr [rax], ymm3", vec![0xC4, 0xE3, 0x75, 0x69, 0x00, 0x30]);
    check("vfmaddpd ymm0, ymm1, ymm2, ymmword ptr [rax]", vec![0xC4, 0xE3, 0xF5, 0x69, 0x00, 0x20]);
    check("vfmaddsubps ymm0, ymm1, ymm2, ymm3", vec![0xC4, 0xE3, 0x75, 0x5C, 0xC2, 0x30]);
    check("vfmaddsubps ymm0, ymm1, ymmword ptr [rax], ymm3", vec![0xC4, 0xE3, 0x75, 0x5C, 0x00, 0x30]);
    check("vfmaddsubps ymm0, ymm1, ymm2, ymmword ptr [rax]", vec![0xC4, 0xE3, 0xF5, 0x5C, 0x00, 0x20]);
    check("vfmsubaddpd ymm0, ymm1, ymmword ptr [rax], ymm3", vec![0xC4, 0xE3, 0x75, 0x5F, 0x00, 0x30]);
    check("vfmsubaddpd ymm0, ymm1, ymm2, ymmword ptr [rax]", vec![0xC4, 0xE3, 0xF5, 0x5F, 0x00, 0x20]);
    check("vfmsubps ymm0, ymm1, ymm2, ymm3", vec![0xC4, 0xE3, 0x75, 0x6C, 0xC2, 0x30]);
    check("vfmsubps ymm0, ymm1, ymmword ptr [rax], ymm3", vec![0xC4, 0xE3, 0x75, 0x6C, 0x00, 0x30]);
    check("vfnmaddps ymm0, ymm1, ymm2, ymm3", vec![0xC4, 0xE3, 0x75, 0x78, 0xC2, 0x30]);
    check("vfnmaddps ymm0, ymm1, ymmword ptr [rax], ymm3", vec![0xC4, 0xE3, 0x75, 0x78, 0x00, 0x30]);
    check("vfnmaddps ymm0, ymm1, ymm2, ymmword ptr [rax]", vec![0xC4, 0xE3, 0xF5, 0x78, 0x00, 0x20]);
    check("vfnmsubpd ymm0, ymm1, ymmword ptr [rax], ymm3", vec![0xC4, 0xE3, 0x75, 0x7D, 0x00, 0x30]);
    check("vfnmsubpd ymm0, ymm1, ymm2, ymmword ptr [rax]", vec![0xC4, 0xE3, 0xF5, 0x7D, 0x00, 0x20]);
    check("vfmaddss xmm0, xmm1, xmm2, xmm3", vec![0xC4, 0xE3, 0x71, 0x6A, 0xC2, 0x30]);
    check("vfmaddss xmm0, xmm1, dword ptr [rax], xmm3", vec![0xC4, 0xE3, 0x71, 0x6A, 0x00, 0x30]);
    check("vfmaddss xmm0, xmm1, xmm2, dword ptr [rax]", vec![0xC4, 0xE3, 0xF1, 0x6A, 0x00, 0x20]);
    check("vfmaddsd xmm0, xmm1, xmm2, xmm3", vec![0xC4, 0xE3, 0x71, 0x6B, 0xC2, 0x30]);
    check("vfmaddsd xmm0, xmm1, qword ptr [rax], xmm3", vec![0xC4, 0xE3, 0x71, 0x6B, 0x00, 0x30]);
    check("vfmaddsd xmm0, xmm1, xmm2, qword ptr [rax]", vec![0xC4, 0xE3, 0xF1, 0x6B, 0x00, 0x20]);
    check("vfmsubss xmm0, xmm1, dword ptr [rax], xmm3", vec![0xC4, 0xE3, 0x71, 0x6E, 0x00, 0x30]);
    check("vfmsubsd xmm0, xmm1, xmm2, qword ptr [rax]", vec![0xC4, 0xE3, 0xF1, 0x6F, 0x00, 0x20]);
    check("vfnmaddss xmm0, xmm1, dword ptr [rax], xmm3", vec![0xC4, 0xE3, 0x71, 0x7A, 0x00, 0x30]);
    check("vfnmaddsd xmm0, xmm1, xmm2, qword ptr [rax]", vec![0xC4, 0xE3, 0xF1, 0x7B, 0x00, 0x20]);
    check("vfnmsubss xmm0, xmm1, dword ptr [rax], xmm3", vec![0xC4, 0xE3, 0x71, 0x7E, 0x00, 0x30]);
    check("vfnmsubsd xmm0, xmm1, xmm2, qword ptr [rax]", vec![0xC4, 0xE3, 0xF1, 0x7F, 0x00, 0x20]);
    // ============== Phase 4c: size-dispatched convert mem forms ==============
    // Dest xmm + m128/m256 memory (iced's base (xmm, mem) overload dispatches
    // on the declared memory size; covers the x/y-suffixed DSL forms).
    check("vcvtpd2dq xmm0, xmmword ptr [rax]", vec![0xC5, 0xFB, 0xE6, 0x00]);
    check("vcvtpd2dq xmm0, ymmword ptr [rax]", vec![0xC5, 0xFF, 0xE6, 0x00]);
    check("vcvtpd2dq ymm0, zmmword ptr [rax]", vec![0x62, 0xF1, 0xFF, 0x48, 0xE6, 0x00]);
    check("vcvtpd2ps xmm0, ymmword ptr [rax]", vec![0xC5, 0xFD, 0x5A, 0x00]);
    check("vcvtpd2udq xmm0, ymmword ptr [rax]", vec![0x62, 0xF1, 0xFC, 0x28, 0x79, 0x00]);
    check("vcvttpd2udq xmm0, ymmword ptr [rax]", vec![0x62, 0xF1, 0xFC, 0x28, 0x78, 0x00]);
    check("vcvtqq2ps xmm0, ymmword ptr [rax]", vec![0x62, 0xF1, 0xFC, 0x28, 0x5B, 0x00]);
    check("vcvtuqq2ps xmm0, ymmword ptr [rax]", vec![0x62, 0xF1, 0xFF, 0x28, 0x7A, 0x00]);
    check("vfpclasspd k1, xmmword ptr [rax], 5", vec![0x62, 0xF3, 0xFD, 0x08, 0x66, 0x08, 0x05]);
    check("vfpclasspd k1, ymmword ptr [rax], 5", vec![0x62, 0xF3, 0xFD, 0x28, 0x66, 0x08, 0x05]);
    check("vfpclasspd k1, zmmword ptr [rax], 5", vec![0x62, 0xF3, 0xFD, 0x48, 0x66, 0x08, 0x05]);
    check("vfpclassps k2, zmmword ptr [rax], 5", vec![0x62, 0xF3, 0x7D, 0x48, 0x66, 0x10, 0x05]);
  }

  #[test]
  fn phase5_legacy_sse_sha_gfni_bf16_system() {
    let check = |line: &str, bytes: Vec<u8>| {
      assert_eq!(assemble_one(line, 0x1000).unwrap(), bytes, "{}", line);
    };
    // Legacy float unpacks.
    check("unpcklps xmm0, xmm1", vec![0x0F, 0x14, 0xC1]);
    check("unpckhps xmm0, xmmword ptr [rax]", vec![0x0F, 0x15, 0x00]);
    check("unpcklpd xmm0, xmm1", vec![0x66, 0x0F, 0x14, 0xC1]);
    check("unpckhpd xmm0, xmm1", vec![0x66, 0x0F, 0x15, 0xC1]);
    // pmovsx/pmovzx bd/wd/dq forms.
    check("pmovsxbd xmm0, xmm1", vec![0x66, 0x0F, 0x38, 0x21, 0xC1]);
    check("pmovzxwd xmm0, xmm1", vec![0x66, 0x0F, 0x38, 0x33, 0xC1]);
    check("pmovzxdq xmm0, xmm1", vec![0x66, 0x0F, 0x38, 0x35, 0xC1]);
    // SSE4.1 pmuldq / mpsadbw.
    check("pmuldq xmm0, xmm1", vec![0x66, 0x0F, 0x38, 0x28, 0xC1]);
    check("mpsadbw xmm0, xmm1, 0", vec![0x66, 0x0F, 0x3A, 0x42, 0xC1, 0x00]);
    // Named compare aliases.
    check("cmpeqps xmm0, xmm1", vec![0x0F, 0xC2, 0xC1, 0x00]);
    check("cmpltps xmm0, xmm1", vec![0x0F, 0xC2, 0xC1, 0x01]);
    check("cmpordps xmm0, xmm1", vec![0x0F, 0xC2, 0xC1, 0x07]);
    check("cmpneqpd xmm0, xmm1", vec![0x66, 0x0F, 0xC2, 0xC1, 0x04]);
    check("cmpless xmm0, xmm1", vec![0xF3, 0x0F, 0xC2, 0xC1, 0x02]);
    check("cmpnlesd xmm0, xmm1", vec![0xF2, 0x0F, 0xC2, 0xC1, 0x06]);
    // SHA.
    check("sha1msg1 xmm0, xmm1", vec![0x0F, 0x38, 0xC9, 0xC1]);
    check("sha1msg2 xmm0, xmm1", vec![0x0F, 0x38, 0xCA, 0xC1]);
    check("sha1nexte xmm0, xmm1", vec![0x0F, 0x38, 0xC8, 0xC1]);
    check("sha1rnds4 xmm0, xmm1, 0", vec![0x0F, 0x3A, 0xCC, 0xC1, 0x00]);
    check("sha256msg1 xmm0, xmm1", vec![0x0F, 0x38, 0xCC, 0xC1]);
    check("sha256msg2 xmm0, xmm1", vec![0x0F, 0x38, 0xCD, 0xC1]);
    check("sha256rnds2 xmm0, xmm1", vec![0x0F, 0x38, 0xCB, 0xC1]);
    // GFNI.
    check("gf2p8mulb xmm0, xmm1", vec![0x66, 0x0F, 0x38, 0xCF, 0xC1]);
    check("gf2p8affineqb xmm0, xmm1, 0", vec![0x66, 0x0F, 0x3A, 0xCE, 0xC1, 0x00]);
    check("gf2p8affineinvqb xmm0, xmm1, 0", vec![0x66, 0x0F, 0x3A, 0xCF, 0xC1, 0x00]);
    // MMX↔SSE converts.
    check("cvtps2pi mm0, xmm0", vec![0x0F, 0x2D, 0xC0]);
    check("cvttps2pi mm0, xmm0", vec![0x0F, 0x2C, 0xC0]);
    check("cvtpd2pi mm0, xmm0", vec![0x66, 0x0F, 0x2D, 0xC0]);
    check("cvttpd2pi mm0, xmm0", vec![0x66, 0x0F, 0x2C, 0xC0]);
    check("cvtpi2ps xmm0, mm0", vec![0x0F, 0x2A, 0xC0]);
    check("cvtpi2pd xmm0, mm0", vec![0x66, 0x0F, 0x2A, 0xC0]);
    // movntsd/movntss, maskmovdqu.
    check("movntsd [rax], xmm0", vec![0xF2, 0x0F, 0x2B, 0x00]);
    check("movntss [rax], xmm0", vec![0xF3, 0x0F, 0x2B, 0x00]);
    check("maskmovdqu xmm0, xmm1", vec![0x66, 0x0F, 0xF7, 0xC1]);
    // kxnor (word/byte use 2-byte VEX, dword/qword use 3-byte VEX).
    check("kxnorb k1, k2, k3", vec![0xC5, 0xED, 0x46, 0xCB]);
    check("kxnorw k1, k2, k3", vec![0xC5, 0xEC, 0x46, 0xCB]);
    check("kxnord k1, k2, k3", vec![0xC4, 0xE1, 0xED, 0x46, 0xCB]);
    check("kxnorq k1, k2, k3", vec![0xC4, 0xE1, 0xEC, 0x46, 0xCB]);
    // AVX512_BF16 broadcast/even-odd extract (VEX xmm/ymm forms).
    check("vbcstnebf162ps xmm0, xmmword ptr [rax]", vec![0xC4, 0xE2, 0x7A, 0xB1, 0x00]);
    check("vbcstnebf162ps ymm0, ymmword ptr [rax]", vec![0xC4, 0xE2, 0x7E, 0xB1, 0x00]);
    check("vcvtneebf162ps xmm0, xmmword ptr [rax]", vec![0xC4, 0xE2, 0x7A, 0xB0, 0x00]);
    check("vcvtneebf162ps ymm0, ymmword ptr [rax]", vec![0xC4, 0xE2, 0x7E, 0xB0, 0x00]);
    check("vcvtneobf162ps xmm0, xmmword ptr [rax]", vec![0xC4, 0xE2, 0x7B, 0xB0, 0x00]);
    check("vcvtneobf162ps ymm0, ymmword ptr [rax]", vec![0xC4, 0xE2, 0x7F, 0xB0, 0x00]);
    // System instructions.
    check("pause", vec![0xF3, 0x90]);
    check("cpuid", vec![0x0F, 0xA2]);
    check("rdtsc", vec![0x0F, 0x31]);
    check("rdtscp", vec![0x0F, 0x01, 0xF9]);
    check("lfence", vec![0x0F, 0xAE, 0xE8]);
    check("mfence", vec![0x0F, 0xAE, 0xF0]);
    check("sfence", vec![0x0F, 0xAE, 0xF8]);
    check("xgetbv", vec![0x0F, 0x01, 0xD0]);
    check("wrmsr", vec![0x0F, 0x30]);
    check("rdmsr", vec![0x0F, 0x32]);
    check("clflush [rax]", vec![0x0F, 0xAE, 0x38]);
    check("clflushopt [rax]", vec![0x66, 0x0F, 0xAE, 0x38]);
    check("clwb [rax]", vec![0x66, 0x0F, 0xAE, 0x30]);
    check("prefetchit0 [rax]", vec![0x0F, 0x18, 0x38]);
    check("prefetchit1 [rax]", vec![0x0F, 0x18, 0x30]);
    check("fxsave [rax]", vec![0x0F, 0xAE, 0x00]);
    check("fxrstor [rax]", vec![0x0F, 0xAE, 0x08]);
    check("xsave [rax]", vec![0x0F, 0xAE, 0x20]);
    check("xrstor [rax]", vec![0x0F, 0xAE, 0x28]);
    check("xsaveopt [rax]", vec![0x0F, 0xAE, 0x30]);
    check("xsavec [rax]", vec![0x0F, 0xC7, 0x20]);
    check("xsaves [rax]", vec![0x0F, 0xC7, 0x28]);
    check("xrstors [rax]", vec![0x0F, 0xC7, 0x18]);
  }

  // ─── disassemble_around_anchored regression tests ──────────────────────
  // Fixture is the real instruction stream from a hardware watchpoint log hit:
  //   imul rcx,rdx,0x178        @0x1000  (48 69 CA 78 01 00 00)
  //   cmp dword[rcx+r14+0x516E158],0xF4240  @0x1007 (42 81 BC 31 58 E1 16 05 40 42 0F 00)
  //   jl short                   @0x1013  (7C 1A)
  fn log_hit1_fixture() -> [u8; 21] {
    [
      0x48, 0x69, 0xCA, 0x78, 0x01, 0x00, 0x00, // imul rcx,rdx,0x178
      0x42, 0x81, 0xBC, 0x31, 0x58, 0xE1, 0x16, 0x05, 0x40, 0x42, 0x0F, 0x00, // cmp dword [..],0xF4240
      0x7C, 0x1A, // jl short
    ]
  }

  const LOG_HIT1_CMP: [u8; 12] = [0x42, 0x81, 0xBC, 0x31, 0x58, 0xE1, 0x16, 0x05, 0x40, 0x42, 0x0F, 0x00];

  #[test]
  fn around_anchored_picks_longest_real_instruction() {
    let bytes = log_hit1_fixture();
    // Data-WP trap boundary at 0x1013 (instruction AFTER the cmp).  The 5-byte
    // tail `05 40 42 0F 00` ALSO decodes to `add eax,0xF4240` ending exactly at
    // 0x1013, but the real 12-byte cmp is longer and must win.
    let win = disassemble_around_anchored(&bytes, 0x1000, 0x1013, 64, DisasmSyntax::default(), 1, 0);
    assert_eq!(win.len(), 2, "expected [cmp, jl], got {:?}", win.iter().map(|d| d.address).collect::<Vec<_>>());
    assert_eq!(win[0].address, 0x1007);
    assert_eq!(win[0].bytes, LOG_HIT1_CMP.to_vec());
    assert_eq!(win[1].address, 0x1013);
  }

  #[test]
  fn around_anchored_window_matches_reference_rows() {
    let bytes = log_hit1_fixture();
    // Centering the 4-before/4-after window on the culprit must reproduce the
    // exact rows the reference decoder emits (imul, cmp, jl).
    let win = disassemble_around_anchored(&bytes, 0x1000, 0x1007, 64, DisasmSyntax::default(), 4, 4);
    let addrs: Vec<u64> = win.iter().map(|d| d.address).collect();
    assert_eq!(addrs, vec![0x1000, 0x1007, 0x1013]);
    assert_eq!(win[0].bytes, vec![0x48, 0x69, 0xCA, 0x78, 0x01, 0x00, 0x00]);
    assert_eq!(win[1].bytes, LOG_HIT1_CMP.to_vec());
  }

  #[test]
  fn around_anchored_exec_center_is_instruction_at_rip() {
    let bytes = log_hit1_fixture();
    // Execution-WP / breakpoint RIP: culprit is the instruction STARTING at
    // the address, so `before=0` must return exactly that instruction.
    let win = disassemble_around_anchored(&bytes, 0x1000, 0x1013, 64, DisasmSyntax::default(), 0, 0);
    assert_eq!(win.len(), 1);
    assert_eq!(win[0].address, 0x1013);
    assert_eq!(win[0].bytes, vec![0x7C, 0x1A]);
  }

  #[test]
  fn around_anchored_falls_back_to_address_on_unknown_area() {
    // No reconstructed boundary behind 0x1000 (start of the buffer): decode
    // from the address itself like the old behavior.
    let bytes = [0x90u8, 0x90, 0x90, 0x90];
    let win = disassemble_around_anchored(&bytes, 0x1000, 0x1000, 64, DisasmSyntax::default(), 0, 2);
    let addrs: Vec<u64> = win.iter().map(|d| d.address).collect();
    assert_eq!(addrs, vec![0x1000, 0x1001, 0x1002]);
  }

  // Real bytes of `generals.exe` (PE32, `.text`, RVA 0x10AC00..0x10AC70), the
  // 32-bit stream that broke the old backward walk.  `A2 00 8B 40 0C 85 C0 74 78`
  // decodes as one 9-byte `mov [imm64],al` at bitness 64, and at bitness 32 the
  // longest-terminating rule still picks the six-byte `00 8B 40 0C 85 C0` that
  // ends on `0x10AC3B` and strands the walk.  The real rows are `mov
  // eax,[0xA2B600]` / `mov eax,[eax+0xC]` / `test eax,eax` / `je`.
  const GENERALS_32BIT: [u8; 112] = [
    0x8C, 0xBF, 0xA2, 0x00, 0x8B, 0x0D, 0x68, 0xBE, 0xA2, 0x00, 0x52, 0x8B, 0xF8, 0x8B, 0x01, 0x6A, //
    0x00, 0xFF, 0x90, 0x28, 0x01, 0x00, 0x00, 0x89, 0x45, 0xD8, 0xA1, 0x58, 0xB6, 0xA2, 0x00, 0x8A, //
    0x88, 0xB4, 0x02, 0x00, 0x00, 0x84, 0xC9, 0x74, 0x08, 0x8B, 0x80, 0xB8, 0x02, 0x00, 0x00, 0xEB, //
    0x08, 0xA1, 0x00, 0xB6, 0xA2, 0x00, 0x8B, 0x40, 0x0C, 0x85, 0xC0, 0x74, 0x78, 0x8B, 0x58, 0x38, //
    0x39, 0x1D, 0xE0, 0x68, 0x9E, 0x00, 0x74, 0x60, 0xC7, 0x45, 0xDC, 0x00, 0x00, 0x00, 0x00, 0x8B, //
    0x0D, 0x24, 0xA2, 0xA2, 0x00, 0x8B, 0x11, 0x53, 0x51, 0x8B, 0xC4, 0x89, 0x65, 0xCC, 0x6A, 0x00, //
    0x68, 0x3C, 0x70, 0x9E, 0x00, 0x50, 0xC7, 0x45, 0xFC, 0x01, 0x00, 0x00, 0x00, 0xFF, 0x52, 0x1C, //
  ];

  #[test]
  fn around_anchored_keeps_the_wine_32bit_rows_aligned() {
    let win = disassemble_around_anchored(&GENERALS_32BIT, 0x10AC00, 0x10AC3D, 32, DisasmSyntax::GHD, 4, 2);
    let rows: Vec<(u64, Vec<u8>)> = win.iter().map(|d| (d.address, d.bytes.clone())).collect();
    assert_eq!(
      rows,
      vec![
        (0x10AC31, vec![0xA1, 0x00, 0xB6, 0xA2, 0x00]),
        (0x10AC36, vec![0x8B, 0x40, 0x0C]),
        (0x10AC39, vec![0x85, 0xC0]),
        (0x10AC3B, vec![0x74, 0x78]),
        (0x10AC3D, vec![0x8B, 0x58, 0x38]),
        (0x10AC40, vec![0x39, 0x1D, 0xE0, 0x68, 0x9E, 0x00]),
        (0x10AC46, vec![0x74, 0x60]),
      ]
    );
  }

  #[test]
  fn reference_trap_still_recovers_real_culprit() {
    let bytes = log_hit1_fixture();
    let (real, culp) = disassemble_reference_around_trap(&bytes, 0x1000, 0x1013, 64, false, 4, 4);
    assert_eq!(culp, Some(0x1007));
    assert!(real.iter().any(|d| d.address == 0x1007 && d.bytes == LOG_HIT1_CMP.to_vec()));
  }
}
