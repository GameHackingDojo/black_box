use iced_x86::{Decoder, DecoderOptions, FlowControl, Formatter, IntelFormatter, Mnemonic, OpKind, Register};
use std::borrow::Cow;

use crate::{DisasmSyntax, DisassembledInstr, FormatterKind, FpuState, Registers, Token, TokenOutput, decode_instruction, parse_u64};

/// Single-decode instruction info returned by [`decode_info`].
/// Holds both the summary fields needed for classification AND the iced
/// `Instruction` so the caller can reuse it for formatting, branch-target
/// extraction, and operand iteration — eliminating redundant re-decodes.
pub struct DecodedInstr {
  pub len: usize,
  pub fc: FlowControl,
  pub mnemonic: Mnemonic,
  pub has_rep: bool,
  pub op_kinds: Vec<OpKind>,
  pub op_regs: Vec<Register>,
  pub iced_instr: iced_x86::Instruction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TraceBreakpointMode {
  Hardware,
  Software,
}

#[derive(Debug, Clone)]
pub struct TraceConfig {
  pub label: Option<String>,
  pub step_count: u64,
  pub depth_level: i32,
  pub start_condition: Option<String>,
  pub stop_condition: Option<String>,
  pub skip_system_modules: bool,
  pub single_module: bool,
  pub step_over_rep: bool,
  pub step_over_syscall: bool,
  pub dereference_pointers: bool,
  pub start_address: Option<u64>,
  pub pause_after_finish: bool,
  pub capture_fpu: bool,
  pub breakpoint_mode: TraceBreakpointMode,
  /// Delay in seconds before recording begins. Hits during the delay are
  /// ignored. `0` = record immediately.
  pub delay: u64,
  pub step_over_timeout_ms: u64,
  pub freeze_other_threads: bool,
}

pub const TRACE_STATUS_STOPPED_PREFIX: &str = "stopped:";

pub fn trace_stop_message(reason: &str) -> String {
  format!("{TRACE_STATUS_STOPPED_PREFIX} {reason}")
}

pub fn trace_step_over_timeout_error(call_address: u64, return_address: u64, timeout_ms: u64) -> String {
  format!("step-over: call at 0x{call_address:x} did not return within {timeout_ms} ms (return=0x{return_address:x})")
}

pub fn trace_sw_return_byte(trap_code: &[u8], instr_len: usize) -> Result<u8, String> {
  trap_code
    .get(instr_len)
    .copied()
    .ok_or_else(|| format!("call trap did not capture return byte at offset {instr_len}"))
}

impl Default for TraceConfig {
  fn default() -> Self {
    Self {
      label: None,
      step_count: 10000,
      depth_level: 0,
      start_condition: None,
      stop_condition: None,
      skip_system_modules: false,
      single_module: false,
      step_over_rep: true,
      step_over_syscall: true,
      dereference_pointers: true,
      start_address: None,
      pause_after_finish: true,
      capture_fpu: true,
      breakpoint_mode: TraceBreakpointMode::Hardware,
      delay: 0,
      step_over_timeout_ms: 10_000,
      freeze_other_threads: false,
    }
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceEntryKind {
  Normal,
  Call { target: u64, stepped_over: bool },
  Ret { return_to: u64 },
  Syscall { number: u64 },
  Rep { iteration_count: u64 },
  ConditionalBranch { taken: bool },
}

#[derive(Debug, Clone)]
pub struct DerefValue {
  pub operand_text: String,
  pub resolved_address: u64,
  pub value: Vec<u8>,
  pub value_text: String,
}

#[derive(Debug, Clone)]
pub struct TraceEntry {
  pub address: u64,
  pub bytes: Vec<u8>,
  pub tokens: Vec<Token>,
  pub disasm_text: String,
  pub registers: Registers,
  pub fpu: Option<FpuState>,
  pub depth: i32,
  pub kind: TraceEntryKind,
  pub dereferenced: Vec<DerefValue>,
  pub parent_address: Option<u64>,
}

impl TraceEntry {
  pub fn formatted_tokens(&self) -> String {
    self.tokens.iter().map(|t| t.text.as_str()).collect()
  }
}

#[derive(Debug, Clone)]
pub struct TraceState {
  pub active: bool,
  pub entries: Vec<TraceEntry>,
  pub start_module: Option<(u64, u64)>,
  pub start_condition_met: bool,
  pub current_depth: i32,
  pub start_rip: u64,
  pub stop_requested: bool,
}

impl Default for TraceState {
  fn default() -> Self {
    Self {
      active: false,
      entries: Vec::new(),
      start_module: None,
      start_condition_met: false,
      current_depth: 0,
      start_rip: 0,
      stop_requested: false,
    }
  }
}

// ── Condition expression evaluator ─────────────────────────────────────

fn reg_value(regs: &Registers, name: &str) -> Option<u64> {
  let n = name.to_lowercase();
  match n.as_str() {
    "rax" | "eax" | "ax" | "al" | "ah" => {
      let v = regs.rax;
      Some(if n == "eax" { v & 0xFFFF_FFFF } else if n == "ax" { v & 0xFFFF } else if n == "al" { v & 0xFF } else if n == "ah" { (v >> 8) & 0xFF } else { v })
    }
    "rbx" | "ebx" | "bx" | "bl" | "bh" => {
      let v = regs.rbx;
      Some(if n == "ebx" { v & 0xFFFF_FFFF } else if n == "bx" { v & 0xFFFF } else if n == "bl" { v & 0xFF } else if n == "bh" { (v >> 8) & 0xFF } else { v })
    }
    "rcx" | "ecx" | "cx" | "cl" | "ch" => {
      let v = regs.rcx;
      Some(if n == "ecx" { v & 0xFFFF_FFFF } else if n == "cx" { v & 0xFFFF } else if n == "cl" { v & 0xFF } else if n == "ch" { (v >> 8) & 0xFF } else { v })
    }
    "rdx" | "edx" | "dx" | "dl" | "dh" => {
      let v = regs.rdx;
      Some(if n == "edx" { v & 0xFFFF_FFFF } else if n == "dx" { v & 0xFFFF } else if n == "dl" { v & 0xFF } else if n == "dh" { (v >> 8) & 0xFF } else { v })
    }
    "rsi" | "esi" | "si" | "sil" => {
      let v = regs.rsi;
      Some(if n == "esi" { v & 0xFFFF_FFFF } else if n == "si" { v & 0xFFFF } else if n == "sil" { v & 0xFF } else { v })
    }
    "rdi" | "edi" | "di" | "dil" => {
      let v = regs.rdi;
      Some(if n == "edi" { v & 0xFFFF_FFFF } else if n == "di" { v & 0xFFFF } else if n == "dil" { v & 0xFF } else { v })
    }
    "rbp" | "ebp" | "bp" | "bpl" => {
      let v = regs.rbp;
      Some(if n == "ebp" { v & 0xFFFF_FFFF } else if n == "bp" { v & 0xFFFF } else if n == "bpl" { v & 0xFF } else { v })
    }
    "rsp" | "esp" | "sp" | "spl" => {
      let v = regs.rsp;
      Some(if n == "esp" { v & 0xFFFF_FFFF } else if n == "sp" { v & 0xFFFF } else if n == "spl" { v & 0xFF } else { v })
    }
    "r8" | "r8d" | "r8w" | "r8b" => {
      let v = regs.r8;
      Some(if n == "r8d" { v & 0xFFFF_FFFF } else if n == "r8w" { v & 0xFFFF } else if n == "r8b" { v & 0xFF } else { v })
    }
    "r9" | "r9d" | "r9w" | "r9b" => {
      let v = regs.r9;
      Some(if n == "r9d" { v & 0xFFFF_FFFF } else if n == "r9w" { v & 0xFFFF } else if n == "r9b" { v & 0xFF } else { v })
    }
    "r10" | "r10d" | "r10w" | "r10b" => {
      let v = regs.r10;
      Some(if n == "r10d" { v & 0xFFFF_FFFF } else if n == "r10w" { v & 0xFFFF } else if n == "r10b" { v & 0xFF } else { v })
    }
    "r11" | "r11d" | "r11w" | "r11b" => {
      let v = regs.r11;
      Some(if n == "r11d" { v & 0xFFFF_FFFF } else if n == "r11w" { v & 0xFFFF } else if n == "r11b" { v & 0xFF } else { v })
    }
    "r12" | "r12d" | "r12w" | "r12b" => {
      let v = regs.r12;
      Some(if n == "r12d" { v & 0xFFFF_FFFF } else if n == "r12w" { v & 0xFFFF } else if n == "r12b" { v & 0xFF } else { v })
    }
    "r13" | "r13d" | "r13w" | "r13b" => {
      let v = regs.r13;
      Some(if n == "r13d" { v & 0xFFFF_FFFF } else if n == "r13w" { v & 0xFFFF } else if n == "r13b" { v & 0xFF } else { v })
    }
    "r14" | "r14d" | "r14w" | "r14b" => {
      let v = regs.r14;
      Some(if n == "r14d" { v & 0xFFFF_FFFF } else if n == "r14w" { v & 0xFFFF } else if n == "r14b" { v & 0xFF } else { v })
    }
    "r15" | "r15d" | "r15w" | "r15b" => {
      let v = regs.r15;
      Some(if n == "r15d" { v & 0xFFFF_FFFF } else if n == "r15w" { v & 0xFFFF } else if n == "r15b" { v & 0xFF } else { v })
    }
    "rip" => Some(regs.rip),
    "eflags" => Some(regs.eflags),
    "cf" => Some((regs.eflags >> 0) & 1),
    "zf" => Some((regs.eflags >> 6) & 1),
    "sf" => Some((regs.eflags >> 7) & 1),
    "of" => Some((regs.eflags >> 11) & 1),
    "df" => Some((regs.eflags >> 10) & 1),
    _ => None,
  }
}

#[derive(Clone)]
enum ExprToken {
  Num(u64),
  Reg(String),
  Lparen,
  Rparen,
  OpCmp(CompOp),
  OpLogic(LogicOp),
  Not,
}

#[derive(Debug, Clone, Copy)]
enum CompOp {
  Eq,
  Ne,
  Lt,
  Le,
  Gt,
  Ge,
}

#[derive(Debug, Clone, Copy)]
enum LogicOp {
  And,
  Or,
}

fn tokenize_expr(cond: &str) -> Result<Vec<ExprToken>, String> {
  let mut tokens = Vec::new();
  let chars: Vec<char> = cond.chars().collect();
  let mut i = 0;
  while i < chars.len() {
    match chars[i] {
      ' ' | '\t' => { i += 1; }
      '(' => { tokens.push(ExprToken::Lparen); i += 1; }
      ')' => { tokens.push(ExprToken::Rparen); i += 1; }
      '!' if i + 1 < chars.len() && chars[i + 1] == '=' => {
        tokens.push(ExprToken::OpCmp(CompOp::Ne));
        i += 2;
      }
      '!' => { tokens.push(ExprToken::Not); i += 1; }
      '<' if i + 1 < chars.len() && chars[i + 1] == '=' => {
        tokens.push(ExprToken::OpCmp(CompOp::Le));
        i += 2;
      }
      '<' if i + 1 < chars.len() && chars[i + 1] == '>' => {
        tokens.push(ExprToken::OpCmp(CompOp::Ne));
        i += 2;
      }
      '<' => { tokens.push(ExprToken::OpCmp(CompOp::Lt)); i += 1; }
      '>' if i + 1 < chars.len() && chars[i + 1] == '=' => {
        tokens.push(ExprToken::OpCmp(CompOp::Ge));
        i += 2;
      }
      '>' => { tokens.push(ExprToken::OpCmp(CompOp::Gt)); i += 1; }
      '=' if i + 1 < chars.len() && chars[i + 1] == '=' => {
        tokens.push(ExprToken::OpCmp(CompOp::Eq));
        i += 2;
      }
      '=' => { tokens.push(ExprToken::OpCmp(CompOp::Eq)); i += 1; }
      '&' if i + 1 < chars.len() && chars[i + 1] == '&' => {
        tokens.push(ExprToken::OpLogic(LogicOp::And));
        i += 2;
      }
      '|' if i + 1 < chars.len() && chars[i + 1] == '|' => {
        tokens.push(ExprToken::OpLogic(LogicOp::Or));
        i += 2;
      }
      c if c.is_ascii_digit() || c == '-' || c == '0' && i + 1 < chars.len() && (chars[i + 1] == 'x' || chars[i + 1] == 'X') => {
        let start = i;
        if c == '-' { i += 1; }
        while i < chars.len() && (chars[i].is_ascii_hexdigit() || chars[i] == 'x' || chars[i] == 'X' || chars[i] == '_') {
          i += 1;
        }
        let s: String = chars[start..i].iter().collect();
        let v = parse_u64(&s).ok_or_else(|| format!("bad number: {s}"))?;
        tokens.push(ExprToken::Num(v));
      }
      c if c.is_ascii_alphabetic() || c == '_' => {
        let start = i;
        while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
          i += 1;
        }
        let name: String = chars[start..i].iter().collect();
        tokens.push(ExprToken::Reg(name));
      }
      c => {
        return Err(format!("unexpected character: '{c}'"));
      }
    }
  }
  Ok(tokens)
}

struct ExprParser {
  tokens: Vec<ExprToken>,
  pos: usize,
}

impl ExprParser {
  fn new(tokens: Vec<ExprToken>) -> Self {
    Self { tokens, pos: 0 }
  }

  fn peek(&self) -> Option<&ExprToken> {
    self.tokens.get(self.pos)
  }

  fn advance(&mut self) -> Option<ExprToken> {
    if self.pos < self.tokens.len() {
      let t = self.tokens[self.pos].clone();
      self.pos += 1;
      Some(t)
    } else {
      None
    }
  }

  fn expect_cmp(&mut self) -> Option<CompOp> {
    match self.peek()? {
      ExprToken::OpCmp(op) => {
        let op = *op;
        self.pos += 1;
        Some(op)
      }
      _ => None,
    }
  }

  fn parse_or(&mut self, regs: &Registers, read_mem: &dyn Fn(u64, usize) -> Option<Vec<u8>>) -> Result<bool, String> {
    let mut left = self.parse_and(regs, read_mem)?;
    while let Some(ExprToken::OpLogic(LogicOp::Or)) = self.peek() {
      self.advance();
      let right = self.parse_and(regs, read_mem)?;
      left = left || right;
    }
    Ok(left)
  }

  fn parse_and(&mut self, regs: &Registers, read_mem: &dyn Fn(u64, usize) -> Option<Vec<u8>>) -> Result<bool, String> {
    let mut left = self.parse_not(regs, read_mem)?;
    while let Some(ExprToken::OpLogic(LogicOp::And)) = self.peek() {
      self.advance();
      let right = self.parse_not(regs, read_mem)?;
      left = left && right;
    }
    Ok(left)
  }

  fn parse_not(&mut self, regs: &Registers, read_mem: &dyn Fn(u64, usize) -> Option<Vec<u8>>) -> Result<bool, String> {
    if let Some(ExprToken::Not) = self.peek() {
      self.advance();
      let val = self.parse_comparison(regs, read_mem)?;
      return Ok(!val);
    }
    self.parse_comparison(regs, read_mem)
  }

  fn parse_comparison(&mut self, regs: &Registers, read_mem: &dyn Fn(u64, usize) -> Option<Vec<u8>>) -> Result<bool, String> {
    let left = self.parse_atom(regs, read_mem)?;
    if let Some(op) = self.expect_cmp() {
      let right = self.parse_atom(regs, read_mem)?;
      Ok(match op {
        CompOp::Eq => left == right,
        CompOp::Ne => left != right,
        CompOp::Lt => left < right,
        CompOp::Le => left <= right,
        CompOp::Gt => left > right,
        CompOp::Ge => left >= right,
      })
    } else {
      Ok(left != 0)
    }
  }

  fn parse_atom(&mut self, regs: &Registers, read_mem: &dyn Fn(u64, usize) -> Option<Vec<u8>>) -> Result<u64, String> {
    match self.advance() {
      Some(ExprToken::Num(v)) => Ok(v),
      Some(ExprToken::Reg(name)) => {
        reg_value(regs, &name).ok_or_else(|| format!("unknown register: {name}"))
      }
      Some(ExprToken::Lparen) => {
        let val = self.parse_or(regs, read_mem)?;
        match self.advance() {
          Some(ExprToken::Rparen) => Ok(val as u64),
          _ => Err("expected ')'".into()),
        }
      }
      Some(ExprToken::OpCmp(CompOp::Lt)) => {
        // treat '<' as unary: parse next atom as memory dereference if bracketed
        self.parse_atom(regs, read_mem)
      }
      _ => Err("unexpected end of expression".into()),
    }
  }
}

pub fn evaluate_trace_condition(
  regs: &Registers,
  condition: &str,
  read_mem: &dyn Fn(u64, usize) -> Option<Vec<u8>>,
) -> bool {
  let condition = condition.trim();
  if condition.is_empty() {
    return true;
  }
  let tokens = match tokenize_expr(condition) {
    Ok(t) => t,
    Err(_) => return true,
  };
  let mut parser = ExprParser::new(tokens);
  parser.parse_or(regs, read_mem).unwrap_or(true)
}

// ── Module map parsing (from /proc/pid/maps) ───────────────────────────

#[derive(Debug, Clone)]
pub struct ModuleRange {
  pub base: u64,
  pub end: u64,
  pub path: String,
}

#[derive(Debug, Clone)]
pub struct ModuleMapView<'a> {
  pub base: u64,
  pub end: u64,
  pub perms: Cow<'a, str>,
  pub path: Cow<'a, str>,
}

fn is_system_module_path(path: &str) -> bool {
  path.starts_with("/usr/")
    || path.starts_with("/lib/")
    || path.starts_with("/lib64/")
    || path.starts_with("/etc/")
    || path.contains("/.local/share/Steam/compatibilitytools.d/")
    || path.contains("/lib/wine/")
    || path.contains("/lib64/wine/")
    || path.contains("/share/wine/")
}

fn proc_module_views(content: &str) -> Vec<ModuleMapView<'_>> {
  let mut views = Vec::new();
  for line in content.lines() {
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 5 {
      continue;
    }
    let addrs: Vec<&str> = parts[0].split('-').collect();
    if addrs.len() != 2 {
      continue;
    }
    let Ok(base) = u64::from_str_radix(addrs[0], 16) else { continue };
    let Ok(end) = u64::from_str_radix(addrs[1], 16) else { continue };
    let path = if parts.len() > 6 {
      Cow::Owned(parts[5..].join(" "))
    } else if parts.len() == 6 {
      Cow::Borrowed(parts[5])
    } else {
      Cow::Borrowed("")
    };
    views.push(ModuleMapView { base, end, perms: Cow::Borrowed(parts[1]), path });
  }
  views
}

pub fn load_module_views(pid: i32) -> Result<Vec<ModuleMapView<'static>>, Box<dyn std::error::Error>> {
  let content = std::fs::read_to_string(format!("/proc/{pid}/maps"))?;
  Ok(proc_module_views(&content)
    .into_iter()
    .map(|view| ModuleMapView {
      base: view.base,
      end: view.end,
      perms: Cow::Owned(view.perms.into_owned()),
      path: Cow::Owned(view.path.into_owned()),
    })
    .collect())
}

pub fn coalesce_module_views<'a, I>(maps: I) -> Vec<ModuleMapView<'a>>
where I: IntoIterator<Item = ModuleMapView<'a>> {
  let mut out = Vec::new();
  let mut last_named_exec: Option<(u64, String)> = None;
  for m in maps {
    let named = !m.path.is_empty() && !m.path.starts_with('[');
    if named {
      last_named_exec = if m.perms.contains('x') {
        Some((m.end, m.path.to_string()))
      } else {
        None
      };
      out.push(m);
      continue;
    }
    if m.perms.contains('x') {
      if let Some((end, path)) = &last_named_exec {
        if m.base == *end {
          let end = m.end;
          let inherited = path.clone();
          out.push(ModuleMapView { base: m.base, end, perms: m.perms, path: Cow::Owned(inherited.clone()) });
          last_named_exec = Some((end, inherited));
          continue;
        }
      }
    }
    last_named_exec = None;
  }
  out
}

pub fn address_in_coalesced_slice(views: &[ModuleMapView<'_>], addr: u64) -> bool {
  views.iter().any(|m| addr >= m.base && addr < m.end)
}

pub fn address_in_coalesced_views<'a, I>(maps: I, addr: u64) -> bool
where I: IntoIterator<Item = ModuleMapView<'a>> {
  let views: Vec<_> = maps.into_iter().collect();
  address_in_coalesced_slice(&views, addr)
}

pub fn address_in_views<'a, I>(maps: I, addr: u64) -> bool
where I: IntoIterator<Item = ModuleMapView<'a>> {
  address_in_coalesced_slice(&coalesce_module_views(maps), addr)
}

pub fn executable_view_range<'a>(views: &[ModuleMapView<'a>], addr: u64) -> Option<(u64, u64)> {
  views.iter()
    .find(|m| m.perms.contains('x') && addr >= m.base && addr < m.end)
    .map(|m| (m.base, m.end))
}

pub fn module_range_from_coalesced_slice(views: &[ModuleMapView<'_>], addr: u64) -> Option<ModuleRange> {
  views.iter()
    .find(|m| addr >= m.base && addr < m.end)
    .map(|m| ModuleRange { base: m.base, end: m.end, path: m.path.to_string() })
}

pub fn module_range_from_coalesced_views<'a, I>(maps: I, addr: u64) -> Option<ModuleRange>
where I: IntoIterator<Item = ModuleMapView<'a>> {
  let views: Vec<_> = maps.into_iter().collect();
  module_range_from_coalesced_slice(&views, addr)
}

pub fn module_range_from_views<'a, I>(maps: I, addr: u64) -> Option<ModuleRange>
where I: IntoIterator<Item = ModuleMapView<'a>> {
  module_range_from_coalesced_slice(&coalesce_module_views(maps), addr)
}

fn main_module_path_from_coalesced_slice(views: &[ModuleMapView<'_>]) -> Option<String> {
  views.iter()
    .find(|m| m.perms.contains('r') && m.perms.contains('x') && !is_system_module_path(&m.path))
    .or_else(|| views.iter().find(|m| m.perms.contains('r') && m.perms.contains('x')))
    .map(|m| m.path.to_string())
}

fn main_module_parent_from_coalesced_slice(views: &[ModuleMapView<'_>]) -> Option<String> {
  let path = main_module_path_from_coalesced_slice(views)?;
  std::path::Path::new(&path)
    .parent()
    .and_then(|p| p.to_str())
    .filter(|p| !p.is_empty())
    .map(str::to_owned)
}

fn main_module_path_from_coalesced_views<'a, I>(maps: I) -> Option<String>
where I: IntoIterator<Item = ModuleMapView<'a>> {
  let views: Vec<_> = maps.into_iter().collect();
  main_module_path_from_coalesced_slice(&views)
}

pub fn main_module_path_from_views<'a, I>(maps: I) -> Option<String>
where I: IntoIterator<Item = ModuleMapView<'a>> {
  main_module_path_from_coalesced_slice(&coalesce_module_views(maps))
}

fn is_native_module_addr_from_coalesced_slice(views: &[ModuleMapView<'_>], addr: u64) -> bool {
  let Some(main_parent) = main_module_parent_from_coalesced_slice(views) else {
    return true;
  };
  match module_range_from_coalesced_slice(views, addr) {
    Some(m) => m.path.starts_with(&main_parent),
    None => false,
  }
}

pub fn is_native_module_addr_from_coalesced_views<'a, I>(maps: I, addr: u64) -> bool
where I: IntoIterator<Item = ModuleMapView<'a>> {
  let views: Vec<_> = maps.into_iter().collect();
  is_native_module_addr_from_coalesced_slice(&views, addr)
}

pub fn is_native_module_addr_from_views<'a, I>(maps: I, addr: u64) -> bool
where I: IntoIterator<Item = ModuleMapView<'a>> {
  is_native_module_addr_from_coalesced_slice(&coalesce_module_views(maps), addr)
}

pub struct ModuleViewCache {
  views: Vec<ModuleMapView<'static>>,
  main_parent: Option<String>,
  trusted_start: Option<(u64, u64)>,
  last_refresh: std::time::Instant,
}

impl Default for ModuleViewCache {
  fn default() -> Self {
    Self { views: Vec::new(), main_parent: None, trusted_start: None, last_refresh: std::time::Instant::now() }
  }
}

impl ModuleViewCache {
  pub fn load(pid: i32) -> Result<Self, Box<dyn std::error::Error>> {
    let views = coalesce_module_views(load_module_views(pid)?.into_iter());
    let main_parent = main_module_parent_from_coalesced_slice(&views);
    Ok(Self { views, main_parent, trusted_start: None, last_refresh: std::time::Instant::now() })
  }

  pub fn from_views<'a, I>(maps: I) -> Self
  where I: IntoIterator<Item = ModuleMapView<'a>> {
    let owned = maps.into_iter().map(|m| ModuleMapView {
      base: m.base,
      end: m.end,
      perms: Cow::Owned(m.perms.into_owned()),
      path: Cow::Owned(m.path.into_owned()),
    });
    let views = coalesce_module_views(owned);
    let main_parent = main_module_parent_from_coalesced_slice(&views);
    Self { views, main_parent, trusted_start: None, last_refresh: std::time::Instant::now() }
  }

  pub fn with_trusted_start(mut self, range: Option<(u64, u64)>) -> Self {
    self.trusted_start = range;
    self
  }

  pub fn len(&self) -> usize {
    self.views.len()
  }

  pub fn views(&self) -> &[ModuleMapView<'static>] {
    &self.views
  }

  pub fn contains(&self, addr: u64) -> bool {
    address_in_coalesced_slice(&self.views, addr)
  }

  pub fn module_range(&self, addr: u64) -> Option<ModuleRange> {
    module_range_from_coalesced_slice(&self.views, addr)
  }

  pub fn is_native_addr(&self, addr: u64) -> bool {
    if self.trusted_start.is_some_and(|(base, end)| addr >= base && addr < end) {
      return true;
    }
    let Some(main_parent) = self.main_parent.as_deref() else {
      return true;
    };
    match module_range_from_coalesced_slice(&self.views, addr) {
      Some(m) => m.path.starts_with(main_parent),
      None => false,
    }
  }

  pub fn maybe_refresh(&mut self, pid: i32, addr: u64, min_interval: std::time::Duration, due_interval: std::time::Duration) -> bool {
    let elapsed = self.last_refresh.elapsed();
    if elapsed < min_interval {
      return false;
    }
    if self.contains(addr) && elapsed < due_interval {
      return false;
    }
    match Self::load(pid) {
      Ok(fresh) => {
        let trusted_start = self.trusted_start;
        *self = fresh;
        self.trusted_start = trusted_start;
        true
      }
      Err(_) => false,
    }
  }
}

/// Parse /proc/pid/maps and return all file-backed module ranges.
pub fn parse_module_ranges(pid: i32) -> Vec<ModuleRange> {
  let Ok(cache) = ModuleViewCache::load(pid) else {
    return Vec::new();
  };
  let mut modules = Vec::new();
  for view in cache.views() {
    if view.path.is_empty() || view.path.starts_with('[') {
      continue;
    }
    if let Some(file_name) = view.path.rsplit('/').next() {
      if file_name.contains(".cache-") {
        continue;
      }
    }
    if !modules.iter().any(|m: &ModuleRange| m.path == view.path) {
      modules.push(ModuleRange { base: view.base, end: view.end, path: view.path.to_string() });
    }
  }
  modules
}

/// Determine the "main" module path — the first non-system module.
pub fn main_module_path(pid: i32) -> Option<String> {
  let cache = ModuleViewCache::load(pid).ok()?;
  main_module_path_from_coalesced_slice(cache.views())
}

/// Check if an address is inside the "main" module's parent directory
/// (i.e. a "native" module — same directory as the main executable).
pub fn is_native_module_addr(pid: i32, addr: u64) -> bool {
  ModuleViewCache::load(pid).map(|cache| cache.is_native_addr(addr)).unwrap_or(true)
}

/// Determine the module containing `addr`, returning (base, end).
pub fn module_for_addr(pid: i32, addr: u64) -> Option<ModuleRange> {
  ModuleViewCache::load(pid).ok()?.module_range(addr)
}

// ── Memory dereference helpers ──────────────────────────────────────────

/// Decode a single instruction at the given address and return it.
pub fn decode_single(bytes: &[u8], rip: u64) -> Option<DisassembledInstr> {
  let bitness = 64;
  let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
  decoder.set_ip(rip);
  if !decoder.can_decode() {
    return None;
  }
  let instr = decoder.decode();
  let len = instr.len() as usize;
  let instr_bytes = bytes[..len].to_vec();
  let mut token_out = TokenOutput(Vec::new());
  let mut formatter = IntelFormatter::new();
  formatter.format(&instr, &mut token_out);

  let op_count = instr.op_count();
  let mut op_kinds = Vec::with_capacity(op_count as usize);
  let mut op_registers = Vec::with_capacity(op_count as usize);
  for i in 0..op_count {
    op_kinds.push(instr.op_kind(i));
    op_registers.push(instr.op_register(i));
  }

  let is_ip_rel = instr.is_ip_rel_memory_operand();

  Some(DisassembledInstr {
    address: rip,
    bytes: instr_bytes,
    tokens: token_out.0,
    code: instr.code(),
    flow_control: instr.flow_control(),
    condition_code: instr.condition_code(),
    op_count,
    op_kinds,
    op_registers,
    immediate: None,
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
  })
}

/// Decode instruction once and return a [`DecodedInstr`] containing both
/// summary fields (length, flow control, mnemonic, …) and the iced
/// `Instruction` for reuse by the caller — no second decode needed.
pub fn decode_info(bytes: &[u8], rip: u64, bitness: u32) -> Option<DecodedInstr> {
  let mut decoder = Decoder::new(bitness, bytes, DecoderOptions::NONE);
  decoder.set_ip(rip);
  if !decoder.can_decode() {
    return None;
  }
  let iced_instr = decoder.decode();
  let len = iced_instr.len() as usize;
  let fc = iced_instr.flow_control();
  let mnem = iced_instr.mnemonic();
  let has_rep = iced_instr.has_rep_prefix();
  let op_count = iced_instr.op_count();
  let mut op_kinds = Vec::with_capacity(op_count as usize);
  let mut op_regs = Vec::with_capacity(op_count as usize);
  for i in 0..op_count {
    op_kinds.push(iced_instr.op_kind(i));
    op_regs.push(iced_instr.op_register(i));
  }
  Some(DecodedInstr { len, fc, mnemonic: mnem, has_rep, op_kinds, op_regs, iced_instr })
}

pub fn should_step_into_call(kind: &TraceEntryKind, config: &TraceConfig, current_depth: i32) -> bool {
  matches!(kind, TraceEntryKind::Call { .. }) && current_depth < config.depth_level.max(0)
}

pub fn classify_trace_instruction(decoded: &DecodedInstr, regs: &Registers, config: &TraceConfig, current_depth: i32) -> TraceEntryKind {
  if decoded.mnemonic == Mnemonic::Syscall {
    return TraceEntryKind::Syscall { number: regs.rax };
  }
  if decoded.mnemonic == Mnemonic::Ret {
    return TraceEntryKind::Ret { return_to: 0 };
  }
  match decoded.fc {
    FlowControl::Call | FlowControl::IndirectCall => {
      let target = if matches!(decoded.fc, FlowControl::Call) { decoded.iced_instr.near_branch_target() } else { 0 };
      let kind = TraceEntryKind::Call { target, stepped_over: false };
      let stepped_over = !should_step_into_call(&kind, config, current_depth);
      TraceEntryKind::Call { target, stepped_over }
    }
    FlowControl::ConditionalBranch => {
      let target = decoded.iced_instr.near_branch_target();
      TraceEntryKind::ConditionalBranch { taken: target != regs.rip.wrapping_add(decoded.len as u64) }
    }
    FlowControl::UnconditionalBranch => TraceEntryKind::Normal,
    _ if decoded.has_rep && config.step_over_rep => TraceEntryKind::Rep { iteration_count: regs.rcx },
    _ => TraceEntryKind::Normal,
  }
}

pub fn update_trace_depth(kind: &TraceEntryKind, depth: &mut i32) {
  match kind {
    TraceEntryKind::Call { stepped_over: false, .. } => *depth += 1,
    TraceEntryKind::Call { stepped_over: true, .. } => {}
    TraceEntryKind::Ret { .. } => *depth = depth.saturating_sub(1).max(0),
    _ => {}
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceFrameSpan {
  pub call_index: usize,
  pub ret_index: Option<usize>,
  pub address: u64,
  pub depth: i32,
  pub parent_call_index: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceNode {
  pub entry_index: usize,
  pub children: Vec<TraceNode>,
}

#[derive(Debug, Default, Clone)]
pub struct TraceCallStack {
  spans: Vec<TraceFrameSpan>,
  open: Vec<(Option<usize>, u64, usize, i32)>,
}

impl TraceCallStack {
  pub fn parent_address(&self) -> Option<u64> {
    self.open.last().map(|(_, address, _, _)| *address)
  }

  pub fn parent_call_index(&self) -> Option<usize> {
    self.open.last().and_then(|(index, _, _, _)| *index)
  }

  pub fn observe(&mut self, index: Option<usize>, address: u64, len: usize, depth: i32, kind: &TraceEntryKind) {
    match kind {
      TraceEntryKind::Call { stepped_over, .. } => {
        let parent_call_index = self.parent_call_index();
        if let Some(call_index) = index {
          self.spans.push(TraceFrameSpan { call_index, ret_index: stepped_over.then_some(call_index), address, depth, parent_call_index });
        }
        if !*stepped_over {
          self.open.push((index, address, len, depth));
        }
      }
      TraceEntryKind::Ret { return_to } => {
        let mut closed = self.open.pop();
        if *return_to != 0 {
          let top_matches = closed.as_ref().is_some_and(|(_, address, len, _)| address.wrapping_add(*len as u64) == *return_to);
          if !top_matches {
            if let Some(pos) = self.open.iter().rposition(|(_, address, len, _)| {
              address.wrapping_add(*len as u64) == *return_to
            }) {
              closed = Some(self.open.remove(pos));
            }
          }
        }
        if let (Some((Some(call_index), _, _, _)), Some(ret_index)) = (closed, index) {
          if let Some(span) = self.spans.iter_mut().find(|s| s.call_index == call_index) {
            span.ret_index = Some(ret_index);
          }
        }
      }
      _ => {}
    }
  }

  pub fn spans(&self) -> &[TraceFrameSpan] {
    &self.spans
  }
}

pub fn build_trace_frame_spans(entries: &[TraceEntry]) -> Vec<TraceFrameSpan> {
  let mut stack = TraceCallStack::default();
  for (index, entry) in entries.iter().enumerate() {
    stack.observe(Some(index), entry.address, entry.bytes.len(), entry.depth, &entry.kind);
  }
  stack.spans().to_vec()
}

pub fn build_trace_tree(entries: &[TraceEntry]) -> Vec<TraceNode> {
  struct ArenaNode {
    entry_index: usize,
    children: Vec<usize>,
  }

  struct OpenCall {
    node_index: usize,
    address: u64,
    len: usize,
  }

  fn build(arena: &[ArenaNode], index: usize) -> TraceNode {
    TraceNode {
      entry_index: arena[index].entry_index,
      children: arena[index].children.iter().map(|&child| build(arena, child)).collect(),
    }
  }

  let mut arena: Vec<ArenaNode> = Vec::with_capacity(entries.len());
  let mut roots = Vec::new();
  let mut stack: Vec<OpenCall> = Vec::new();

  for (index, entry) in entries.iter().enumerate() {
    let matches_ret = |frame: &OpenCall, return_to: u64| {
      frame.address.wrapping_add(frame.len as u64) == return_to
    };
    let parent = match &entry.kind {
      TraceEntryKind::Ret { return_to } if *return_to != 0 => stack.iter()
        .rposition(|frame| matches_ret(frame, *return_to))
        .map(|pos| stack[pos].node_index)
        .or_else(|| stack.last().map(|frame| frame.node_index)),
      _ => stack.last().map(|frame| frame.node_index),
    };
    let node_index = arena.len();
    arena.push(ArenaNode { entry_index: index, children: Vec::new() });
    match parent {
      Some(parent) => arena[parent].children.push(node_index),
      None => roots.push(node_index),
    }

    match &entry.kind {
      TraceEntryKind::Call { stepped_over: false, .. } => stack.push(OpenCall {
        node_index,
        address: entry.address,
        len: entry.bytes.len(),
      }),
      TraceEntryKind::Call { stepped_over: true, .. } => {}
      TraceEntryKind::Ret { return_to } => {
        let close = if *return_to == 0 {
          stack.len().checked_sub(1)
        } else {
          stack.iter().rposition(|frame| matches_ret(frame, *return_to)).or_else(|| stack.len().checked_sub(1))
        };
        if let Some(pos) = close {
          stack.truncate(pos);
        }
      }
      _ => {}
    }
  }

  roots.into_iter().map(|index| build(&arena, index)).collect()
}

pub fn build_trace_entry(
  decoded: &DecodedInstr,
  bytes: &[u8],
  regs: &Registers,
  kind: TraceEntryKind,
  fpu: Option<FpuState>,
  depth: i32,
  parent_address: Option<u64>,
  dereference_pointers: bool,
  read_mem: &dyn Fn(u64, usize) -> Option<Vec<u8>>,
) -> TraceEntry {
  let mut token_out = TokenOutput(Vec::new());
  let mut formatter = FormatterKind::GHD({
    let mut f = IntelFormatter::new();
    f.options_mut().set_hex_prefix("0x");
    f.options_mut().set_hex_suffix("");
    f
  });
  formatter.format(&decoded.iced_instr, &mut token_out);
  let tokens = token_out.0;
  let disasm_text: String = tokens.iter().map(|t| t.text.as_str()).collect();
  let instr_bytes = bytes[..decoded.len.min(bytes.len())].to_vec();

  let mut dereferenced = Vec::new();
  if dereference_pointers {
    for (_, addr, operand_text) in resolve_memory_operands(decoded.iced_instr.op_count(), &decoded.op_kinds, &tokens, regs) {
      let read_size = match decoded.iced_instr.memory_size() {
        iced_x86::MemorySize::Int8 | iced_x86::MemorySize::UInt8 => 1,
        iced_x86::MemorySize::Int16 | iced_x86::MemorySize::UInt16 => 2,
        iced_x86::MemorySize::Int32 | iced_x86::MemorySize::UInt32 => 4,
        iced_x86::MemorySize::Int64 | iced_x86::MemorySize::UInt64 => 8,
        _ => 4,
      };
      if let Some(mem_bytes) = read_mem(addr, read_size) {
        let value_text = mem_bytes.iter().map(|b| format!("{:02X}", b)).collect::<Vec<_>>().join(" ");
        dereferenced.push(DerefValue { operand_text, resolved_address: addr, value: mem_bytes, value_text });
      }
    }
  }

  TraceEntry {
    address: regs.rip,
    bytes: instr_bytes,
    tokens,
    disasm_text,
    registers: regs.clone(),
    fpu,
    depth,
    kind,
    dereferenced,
    parent_address,
  }
}

/// Extract the register value from an iced-x86 Register enum.
fn reg_from_iced(reg: Register, regs: &Registers) -> u64 {
  match reg {
    Register::RAX => regs.rax,
    Register::RBX => regs.rbx,
    Register::RCX => regs.rcx,
    Register::RDX => regs.rdx,
    Register::RSI => regs.rsi,
    Register::RDI => regs.rdi,
    Register::RBP => regs.rbp,
    Register::RSP => regs.rsp,
    Register::R8 => regs.r8,
    Register::R9 => regs.r9,
    Register::R10 => regs.r10,
    Register::R11 => regs.r11,
    Register::R12 => regs.r12,
    Register::R13 => regs.r13,
    Register::R14 => regs.r14,
    Register::R15 => regs.r15,
    Register::RIP => regs.rip,
    Register::EAX => regs.rax & 0xFFFF_FFFF,
    Register::EBX => regs.rbx & 0xFFFF_FFFF,
    Register::ECX => regs.rcx & 0xFFFF_FFFF,
    Register::EDX => regs.rdx & 0xFFFF_FFFF,
    Register::ESI => regs.rsi & 0xFFFF_FFFF,
    Register::EDI => regs.rdi & 0xFFFF_FFFF,
    Register::EBP => regs.rbp & 0xFFFF_FFFF,
    Register::ESP => regs.rsp & 0xFFFF_FFFF,
    Register::R8D => regs.r8 & 0xFFFF_FFFF,
    Register::R9D => regs.r9 & 0xFFFF_FFFF,
    Register::R10D => regs.r10 & 0xFFFF_FFFF,
    Register::R11D => regs.r11 & 0xFFFF_FFFF,
    Register::R12D => regs.r12 & 0xFFFF_FFFF,
    Register::R13D => regs.r13 & 0xFFFF_FFFF,
    Register::R14D => regs.r14 & 0xFFFF_FFFF,
    Register::R15D => regs.r15 & 0xFFFF_FFFF,
    Register::AX => regs.rax & 0xFFFF,
    Register::BX => regs.rbx & 0xFFFF,
    Register::CX => regs.rcx & 0xFFFF,
    Register::DX => regs.rdx & 0xFFFF,
    Register::SI => regs.rsi & 0xFFFF,
    Register::DI => regs.rdi & 0xFFFF,
    Register::BP => regs.rbp & 0xFFFF,
    Register::SP => regs.rsp & 0xFFFF,
    Register::R8W => regs.r8 & 0xFFFF,
    Register::R9W => regs.r9 & 0xFFFF,
    Register::R10W => regs.r10 & 0xFFFF,
    Register::R11W => regs.r11 & 0xFFFF,
    Register::R12W => regs.r12 & 0xFFFF,
    Register::R13W => regs.r13 & 0xFFFF,
    Register::R14W => regs.r14 & 0xFFFF,
    Register::R15W => regs.r15 & 0xFFFF,
    Register::AL => regs.rax & 0xFF,
    Register::BL => regs.rbx & 0xFF,
    Register::CL => regs.rcx & 0xFF,
    Register::DL => regs.rdx & 0xFF,
    Register::AH => (regs.rax >> 8) & 0xFF,
    Register::BH => (regs.rbx >> 8) & 0xFF,
    Register::CH => (regs.rcx >> 8) & 0xFF,
    Register::DH => (regs.rdx >> 8) & 0xFF,
    Register::SIL => regs.rsi & 0xFF,
    Register::DIL => regs.rdi & 0xFF,
    Register::BPL => regs.rbp & 0xFF,
    Register::SPL => regs.rsp & 0xFF,
    Register::R8L => regs.r8 & 0xFF,
    Register::R9L => regs.r9 & 0xFF,
    Register::R10L => regs.r10 & 0xFF,
    Register::R11L => regs.r11 & 0xFF,
    Register::R12L => regs.r12 & 0xFF,
    Register::R13L => regs.r13 & 0xFF,
    Register::R14L => regs.r14 & 0xFF,
    Register::R15L => regs.r15 & 0xFF,
    _ => 0,
  }
}

/// Resolve memory operand addresses from a decoded instruction.
/// Returns list of (operand_index, effective_address, operand_text).
pub fn resolve_memory_operands(
  op_count: u32,
  op_kinds: &[OpKind],
  tokens: &[Token],
  regs: &Registers,
) -> Vec<(u32, u64, String)> {
  let mut result = Vec::new();
  for i in 0..op_count {
    if i as usize >= op_kinds.len() {
      break;
    }
    let kind = op_kinds[i as usize];
    if kind != OpKind::Memory {
      continue;
    }
    let text = tokens
      .iter()
      .skip((i * 2 + 1) as usize) // skip mnem + comma offsets
      .take_while(|t| t.text != "," && !t.text.trim().is_empty())
      .map(|t| t.text.as_str())
      .collect::<Vec<_>>()
      .join("");
    let addr = compute_mem_addr_from_tokens(&text, regs);
    result.push((i, addr, text));
  }
  result
}

/// Compute effective address by parsing the operand text like "[rbx+0x10]".
fn compute_mem_addr_from_tokens(operand: &str, regs: &Registers) -> u64 {
  let inner = operand.trim();
  let inner = if let Some(rest) = inner.strip_prefix('[') {
    if let Some(s) = rest.strip_suffix(']') { s } else { rest }
  } else {
    inner;
    return 0;
  };
  let inner = inner.trim();
  // Try to parse base+disp or base-disp
  if let Some(pos) = inner.find('+') {
    let base_str = inner[..pos].trim();
    let disp_str = inner[pos + 1..].trim();
    let base = resolve_reg_or_num(base_str, regs);
    let disp = resolve_reg_or_num(disp_str, regs);
    return base.wrapping_add(disp);
  }
  if let Some(pos) = inner.find('-') {
    let base_str = inner[..pos].trim();
    let disp_str = inner[pos + 1..].trim();
    let base = resolve_reg_or_num(base_str, regs);
    let disp = resolve_reg_or_num(disp_str, regs);
    return base.wrapping_sub(disp);
  }
  resolve_reg_or_num(inner, regs)
}

fn resolve_reg_or_num(s: &str, regs: &Registers) -> u64 {
  if let Some(v) = reg_value(regs, s) {
    return v;
  }
  parse_u64(s).unwrap_or(0)
}

#[cfg(test)]
mod trace_tests {
  use super::*;

  fn decoded(bytes: &[u8], rip: u64) -> DecodedInstr {
    decode_info(bytes, rip, 64).unwrap()
  }

  fn entry(address: u64, depth: i32, kind: TraceEntryKind) -> TraceEntry {
    TraceEntry {
      address,
      bytes: vec![0; 5],
      tokens: Vec::new(),
      disasm_text: String::new(),
      registers: Registers::default(),
      fpu: None,
      depth,
      kind,
      dereferenced: Vec::new(),
      parent_address: None,
    }
  }

  #[test]
  fn default_trace_config_captures_fpu_and_uses_hardware_step_over() {
    let config = TraceConfig::default();
    assert!(config.capture_fpu);
    assert_eq!(config.breakpoint_mode, TraceBreakpointMode::Hardware);
    assert_eq!(config.step_over_timeout_ms, 10_000);
    assert!(!config.freeze_other_threads);
  }

  #[test]
  fn stop_and_timeout_messages_are_stable() {
    assert_eq!(trace_stop_message("because"), "stopped: because");
    assert_eq!(
      trace_step_over_timeout_error(0x50ac3d, 0x50ac42, 10_000),
      "step-over: call at 0x50ac3d did not return within 10000 ms (return=0x50ac42)"
    );
  }

  #[test]
  fn software_breakpoint_uses_the_byte_after_the_call() {
    let x86_64 = [0xE8, 0x10, 0x00, 0x00, 0x00, 0x5D, 0xC3];
    assert_eq!(trace_sw_return_byte(&x86_64, 5), Ok(0x5D));

    let i386 = [0xE8, 0x10, 0x00, 0x00, 0x00, 0xC3];
    assert_eq!(trace_sw_return_byte(&i386, 5), Ok(0xC3));

    assert_eq!(
      trace_sw_return_byte(&x86_64, 7),
      Err("call trap did not capture return byte at offset 7".to_string())
    );
  }

  #[test]
  fn classify_branch_forms() {
    let config = TraceConfig::default();
    let regs = Registers::default();
    assert_eq!(classify_trace_instruction(&decoded(&[0xC3], 0x1000), &regs, &config, 0), TraceEntryKind::Ret { return_to: 0 });
    assert_eq!(classify_trace_instruction(&decoded(&[0xE8, 0, 0, 0, 0], 0x1000), &regs, &config, 0), TraceEntryKind::Call { target: 0x1005, stepped_over: true });
    assert_eq!(classify_trace_instruction(&decoded(&[0x74, 0x02], 0x1000), &regs, &config, 0), TraceEntryKind::ConditionalBranch { taken: true });
    assert_eq!(classify_trace_instruction(&decoded(&[0xB8, 1, 0, 0, 0], 0x1000), &regs, &config, 0), TraceEntryKind::Normal);
  }

  #[test]
  fn classify_indirect_call_respects_depth_policy() {
    let config = TraceConfig::default();
    let regs = Registers::default();
    let indirect = decoded(&[0xFF, 0x50, 0x10], 0x1000);
    assert_eq!(classify_trace_instruction(&indirect, &regs, &config, 0), TraceEntryKind::Call { target: 0, stepped_over: true });

    let mut stepped_in = config.clone();
    stepped_in.depth_level = 1;
    assert_eq!(classify_trace_instruction(&indirect, &regs, &stepped_in, 0), TraceEntryKind::Call { target: 0, stepped_over: false });
  }

  #[test]
  fn classify_syscall_and_rep_respect_config() {
    let mut config = TraceConfig::default();
    let mut regs = Registers::default();
    regs.rax = 0x1234;
    regs.rcx = 7;
    assert_eq!(classify_trace_instruction(&decoded(&[0x0F, 0x05], 0x1000), &regs, &config, 0), TraceEntryKind::Syscall { number: 0x1234 });
    assert_eq!(classify_trace_instruction(&decoded(&[0xF3, 0xA4], 0x1000), &regs, &config, 0), TraceEntryKind::Rep { iteration_count: 7 });
    config.step_over_rep = false;
    assert_eq!(classify_trace_instruction(&decoded(&[0xF3, 0xA4], 0x1000), &regs, &config, 0), TraceEntryKind::Normal);
  }

  #[test]
  fn depth_zero_marks_every_call_as_stepped_over() {
    let config = TraceConfig::default();
    let regs = Registers::default();
    let call = classify_trace_instruction(&decoded(&[0xE8, 0, 0, 0, 0], 0x1000), &regs, &config, 0);
    assert_eq!(call, TraceEntryKind::Call { target: 0x1005, stepped_over: true });
    assert!(!should_step_into_call(&call, &config, 0));

    let nested = TraceEntryKind::Call { target: 0x2000, stepped_over: true };
    let mut depth = 0;
    update_trace_depth(&nested, &mut depth);
    assert_eq!(depth, 0);
  }

  #[test]
  fn depth_limit_steps_into_outer_call_only() {
    let mut config = TraceConfig::default();
    config.depth_level = 1;
    let target = 0x2000;
    let first = TraceEntryKind::Call { target, stepped_over: false };
    assert!(should_step_into_call(&first, &config, 0));
    let nested = TraceEntryKind::Call { target: 0x1005, stepped_over: true };
    assert!(!should_step_into_call(&nested, &config, 1));
    assert_eq!(classify_trace_instruction(&decoded(&[0xE8, 0, 0, 0, 0], 0x1000), &Registers::default(), &config, 1), nested);
  }

  #[test]
  fn module_views_resolve_addr_and_native_filter() {
    let views = vec![
      ModuleMapView { base: 0x40_0000, end: 0x40_1000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("/opt/game/game.exe") },
      ModuleMapView { base: 0x50_0000, end: 0x50_1000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("/opt/game/plugin.dll") },
      ModuleMapView { base: 0x7F00_0000_0000, end: 0x7F00_0001_0000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("/usr/lib/libc.so.6") },
    ];
    let module = module_range_from_views(views.iter().cloned(), 0x40_0100).unwrap();
    assert_eq!(module.path, "/opt/game/game.exe");
    assert!(is_native_module_addr_from_views(views.iter().cloned(), 0x50_0100));
    assert!(!is_native_module_addr_from_views(views.iter().cloned(), 0x7F00_0000_0100));
  }

  #[test]
  fn module_view_cache_reuses_coalesced_views() {
    let views = vec![
      ModuleMapView { base: 0x40_0000, end: 0x40_1000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("/opt/game/game.exe") },
      ModuleMapView { base: 0x40_1000, end: 0x50_0000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("") },
      ModuleMapView { base: 0x7F00_0000_0000, end: 0x7F00_0001_0000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("/usr/lib/libc.so.6") },
    ];
    let coalesced = coalesce_module_views(views.into_iter());
    let cache = ModuleViewCache {
      main_parent: main_module_parent_from_coalesced_slice(&coalesced),
      trusted_start: None,
      last_refresh: std::time::Instant::now(),
      views: coalesced,
    };

    assert_eq!(cache.len(), 3);
    assert!(cache.contains(0x40_1000));
    assert_eq!(cache.module_range(0x40_1000).unwrap().path, "/opt/game/game.exe");
    assert!(cache.is_native_addr(0x40_1000));
    assert!(!cache.is_native_addr(0x7F00_0000_0100));
    assert!(!cache.is_native_addr(0x60_0000));
  }

  #[test]
  fn trusted_start_range_recovers_unnamed_executable_scope() {
    let raw = vec![
      ModuleMapView { base: 0x40_0000, end: 0x40_1000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("/opt/game/game.exe") },
      ModuleMapView { base: 0x60_0000, end: 0x60_1000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("") },
      ModuleMapView { base: 0x7F00_0000_0000, end: 0x7F00_0001_0000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("/usr/lib/libc.so.6") },
    ];
    let cache = ModuleViewCache::from_views(raw.iter().cloned());
    assert!(cache.module_range(0x60_0100).is_none());
    assert!(!cache.is_native_addr(0x60_0100));
    let trusted = executable_view_range(&raw, 0x60_0100).unwrap();
    let cache = cache.with_trusted_start(Some(trusted));
    assert!(cache.is_native_addr(0x60_0100));
    assert!(!cache.is_native_addr(0x60_2000));
  }

  #[test]
  fn proc_module_views_parses_anonymous_exec_mappings() {
    let content = "\
00400000-00401000 r-xp 00000000 08:00 2222 /home/ken/Games/Generals Zero Hour/Data/generals.exe
00401000-00939000 r-xp 00000000 00:00 0
";
    let views = proc_module_views(content);
    assert_eq!(views.len(), 2);
    assert_eq!(views[0].path, "/home/ken/Games/Generals Zero Hour/Data/generals.exe");
    assert_eq!(views[1].path, "");

    let module = module_range_from_views(views.iter().cloned(), 0x50_ac3d).unwrap();
    assert_eq!(module.path, "/home/ken/Games/Generals Zero Hour/Data/generals.exe");
    assert_eq!(module.base, 0x40_1000);
    assert_eq!(module.end, 0x93_9000);
    assert!(is_native_module_addr_from_views(views.iter().cloned(), 0x50_ac3d));
  }

  #[test]
  fn wine_anonymous_images_inherit_the_executable_path() {
    let views = vec![
      ModuleMapView {
        base: 0x11_0000,
        end: 0x11_f000,
        perms: Cow::Borrowed("r-xp"),
        path: Cow::Borrowed("/home/ken/.local/share/Steam/compatibilitytools.d/GE-Proton11-12/files/lib/wine/x86_64-windows/wow64cpu.dll"),
      },
      ModuleMapView { base: 0x40_0000, end: 0x40_1000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("/home/ken/Games/Game/game.exe") },
      ModuleMapView { base: 0x40_1000, end: 0x93_9000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("") },
      ModuleMapView { base: 0x7f00_0000_0000, end: 0x7f00_0001_0000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("/usr/lib/libc.so.6") },
    ];
    let module = module_range_from_views(views.iter().cloned(), 0x50_ac3d).unwrap();
    assert_eq!(module.path, "/home/ken/Games/Game/game.exe");
    assert_eq!(module.base, 0x40_1000);
    assert_eq!(module.end, 0x93_9000);
    assert_eq!(main_module_path_from_views(views.iter().cloned()).as_deref(), Some("/home/ken/Games/Game/game.exe"));
    assert!(is_native_module_addr_from_views(views.iter().cloned(), 0x50_ac3d));
    assert!(!is_native_module_addr_from_views(views.iter().cloned(), 0x7f00_0000_0100));

    let gapped = vec![
      ModuleMapView { base: 0x40_0000, end: 0x40_1000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("/home/ken/Games/Game/game.exe") },
      ModuleMapView { base: 0x40_2000, end: 0x40_3000, perms: Cow::Borrowed("r-xp"), path: Cow::Borrowed("") },
    ];
    assert!(module_range_from_views(gapped.into_iter(), 0x40_2100).is_none());
  }

  #[test]
  fn trace_depth_never_goes_negative() {
    let mut depth = 0;
    let ret = TraceEntryKind::Ret { return_to: 0x1000 };
    update_trace_depth(&ret, &mut depth);
    update_trace_depth(&ret, &mut depth);
    assert_eq!(depth, 0);

    let call = TraceEntryKind::Call { target: 0x2000, stepped_over: false };
    update_trace_depth(&call, &mut depth);
    assert_eq!(depth, 1);
    update_trace_depth(&ret, &mut depth);
    assert_eq!(depth, 0);
    update_trace_depth(&ret, &mut depth);
    assert_eq!(depth, 0);
  }

  #[test]
  fn depth_recording_matches_call_return_blocks() {
    let call = TraceEntryKind::Call { target: 0x2000, stepped_over: false };
    let ret = TraceEntryKind::Ret { return_to: 0x1005 };
    let normal = TraceEntryKind::Normal;

    let mut depth = 0;
    let mut recorded = vec![depth];
    update_trace_depth(&call, &mut depth);
    recorded.push(depth);
    update_trace_depth(&normal, &mut depth);
    recorded.push(depth);
    update_trace_depth(&ret, &mut depth);
    recorded.push(depth);

    assert_eq!(recorded, vec![0, 1, 1, 0]);
  }

  #[test]
  fn call_stack_tracks_parents_and_frame_spans() {
    let entries = vec![
      entry(0x1000, 0, TraceEntryKind::Call { target: 0x2000, stepped_over: false }),
      entry(0x2000, 1, TraceEntryKind::Normal),
      entry(0x2010, 1, TraceEntryKind::Call { target: 0x3000, stepped_over: false }),
      entry(0x3000, 2, TraceEntryKind::Normal),
      entry(0x3010, 2, TraceEntryKind::Ret { return_to: 0x2015 }),
      entry(0x2015, 1, TraceEntryKind::Ret { return_to: 0x1005 }),
    ];
    let mut stack = TraceCallStack::default();
    for (index, e) in entries.iter().enumerate() {
      stack.observe(Some(index), e.address, 5, e.depth, &e.kind);
    }
    let spans = stack.spans();
    assert_eq!(spans.len(), 2);
    assert_eq!(spans[0].call_index, 0);
    assert_eq!(spans[0].ret_index, Some(5));
    assert_eq!(spans[0].parent_call_index, None);
    assert_eq!(spans[1].call_index, 2);
    assert_eq!(spans[1].ret_index, Some(4));
    assert_eq!(spans[1].parent_call_index, Some(0));
    assert_eq!(build_trace_frame_spans(&entries), spans.to_vec());

    let mut unrecorded = TraceCallStack::default();
    let call = entries[0].kind.clone();
    let ret = entries[5].kind.clone();
    unrecorded.observe(None, 0x9000, 5, 0, &call);
    assert_eq!(unrecorded.parent_address(), Some(0x9000));
    unrecorded.observe(None, 0x9000, 5, 1, &ret);
    assert_eq!(unrecorded.parent_address(), None);
  }

  #[test]
  fn trace_tree_nests_calls_and_holds_ret_inside_the_block() {
    let entries = vec![
      entry(0x1000, 0, TraceEntryKind::Call { target: 0x2000, stepped_over: false }),
      entry(0x2000, 1, TraceEntryKind::Normal),
      entry(0x2010, 1, TraceEntryKind::Call { target: 0x3000, stepped_over: false }),
      entry(0x3000, 2, TraceEntryKind::Normal),
      entry(0x3010, 2, TraceEntryKind::Ret { return_to: 0x2015 }),
      entry(0x2015, 1, TraceEntryKind::Ret { return_to: 0x1005 }),
      entry(0x1005, 0, TraceEntryKind::Normal),
    ];
    let tree = build_trace_tree(&entries);
    assert_eq!(tree.len(), 2);
    assert_eq!(tree[0].entry_index, 0);
    assert_eq!(tree[0].children.len(), 3);
    assert_eq!(tree[0].children[0].entry_index, 1);
    assert_eq!(tree[0].children[1].entry_index, 2);
    assert_eq!(tree[0].children[1].children.len(), 2);
    assert_eq!(tree[0].children[1].children[1].entry_index, 4);
    assert_eq!(tree[0].children[2].entry_index, 5);
    assert_eq!(tree[1].entry_index, 6);
  }

  #[test]
  fn trace_tree_uses_call_ret_sequence_not_recorded_depth() {
    let entries = vec![
      entry(0x1000, 0, TraceEntryKind::Call { target: 0x2000, stepped_over: false }),
      entry(0x2000, 0, TraceEntryKind::Normal),
      entry(0x2010, 0, TraceEntryKind::Ret { return_to: 0x1005 }),
      entry(0x1005, 0, TraceEntryKind::Normal),
    ];
    let tree = build_trace_tree(&entries);
    assert_eq!(tree.len(), 2);
    assert_eq!(tree[0].entry_index, 0);
    assert_eq!(tree[0].children.iter().map(|node| node.entry_index).collect::<Vec<_>>(), vec![1, 2]);
    assert_eq!(tree[1].entry_index, 3);
  }

  #[test]
  fn trace_tree_nests_every_call_layer() {
    let entries = vec![
      entry(0x1000, 0, TraceEntryKind::Call { target: 0x2000, stepped_over: false }),
      entry(0x2000, 1, TraceEntryKind::Normal),
      entry(0x2010, 1, TraceEntryKind::Call { target: 0x3000, stepped_over: false }),
      entry(0x3000, 2, TraceEntryKind::Normal),
      entry(0x3010, 2, TraceEntryKind::Ret { return_to: 0x2015 }),
      entry(0x2015, 1, TraceEntryKind::Ret { return_to: 0x1005 }),
    ];
    let tree = build_trace_tree(&entries);
    assert_eq!(tree.len(), 1);
    assert_eq!(tree[0].entry_index, 0);
    assert_eq!(tree[0].children.iter().map(|node| node.entry_index).collect::<Vec<_>>(), vec![1, 2, 5]);
    assert_eq!(tree[0].children[1].entry_index, 2);
    assert_eq!(tree[0].children[1].children.iter().map(|node| node.entry_index).collect::<Vec<_>>(), vec![3, 4]);
  }

  #[test]
  fn trace_tree_closes_stepped_over_call_immediately() {
    let entries = vec![
      entry(0x1000, 0, TraceEntryKind::Call { target: 0xF9120, stepped_over: true }),
      entry(0x1005, 0, TraceEntryKind::Normal),
      entry(0x1010, 0, TraceEntryKind::Call { target: 0xF9200, stepped_over: true }),
      entry(0x1015, 0, TraceEntryKind::Normal),
    ];
    let tree = build_trace_tree(&entries);
    assert_eq!(tree.iter().map(|node| node.entry_index).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
    assert!(tree.iter().all(|node| node.children.is_empty()));
  }

  #[test]
  fn trace_tree_keeps_stepped_over_call_inside_its_open_caller() {
    let entries = vec![
      entry(0x1000, 0, TraceEntryKind::Call { target: 0x2000, stepped_over: false }),
      entry(0x2000, 1, TraceEntryKind::Normal),
      entry(0x2010, 1, TraceEntryKind::Call { target: 0x3000, stepped_over: true }),
      entry(0x2015, 1, TraceEntryKind::Normal),
      entry(0x2020, 1, TraceEntryKind::Ret { return_to: 0x1005 }),
      entry(0x1005, 0, TraceEntryKind::Normal),
    ];
    let tree = build_trace_tree(&entries);
    assert_eq!(tree.len(), 2);
    assert_eq!(tree[0].entry_index, 0);
    assert_eq!(tree[0].children.iter().map(|node| node.entry_index).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
    assert!(tree[0].children[2].children.is_empty());
    assert_eq!(tree[1].entry_index, 5);
  }

  #[test]
  fn call_stack_closes_matching_frame_on_nonlocal_return() {
    let entries = vec![
      entry(0x1000, 0, TraceEntryKind::Call { target: 0x2000, stepped_over: false }),
      entry(0x2000, 1, TraceEntryKind::Call { target: 0x3000, stepped_over: false }),
      entry(0x2005, 1, TraceEntryKind::Ret { return_to: 0x1005 }),
    ];
    let mut stack = TraceCallStack::default();
    for (index, e) in entries.iter().enumerate() {
      stack.observe(Some(index), e.address, 5, e.depth, &e.kind);
    }
    assert_eq!(stack.parent_address(), None);
    assert_eq!(stack.spans()[0].ret_index, Some(2));
    assert_eq!(stack.spans()[1].ret_index, None);
  }

  #[test]
  fn trace_tree_keeps_unbalanced_ret_at_top_level() {
    let entries = vec![
      entry(0x1000, 0, TraceEntryKind::Normal),
      entry(0x2000, 0, TraceEntryKind::Ret { return_to: 0x9999 }),
      entry(0x3000, 0, TraceEntryKind::Normal),
    ];
    let tree = build_trace_tree(&entries);
    assert_eq!(tree.len(), 3);
    assert_eq!(tree[0].entry_index, 0);
    assert_eq!(tree[1].entry_index, 1);
    assert!(tree[1].children.is_empty());
    assert_eq!(tree[2].entry_index, 2);
  }
}
