//! Exact memory-operand decoding, for callers that must know *how* an address
//! was formed rather than only what it was.
//!
//! Display text is a rendering: `[rbx+0x10]`, `[rip+0x1234]`, `qword ptr
//! [rax+rcx*4+8]` are all produced for humans and re-parsing them is lossy.
//! This module keeps the decoder's own view — base register, index register,
//! scale, displacement, access direction and width — so a watchpoint hit can be
//! attributed to a precise `base + displacement` pair.

use crate::Registers;
use iced_x86::{Decoder, DecoderOptions, Instruction, InstructionInfoFactory, OpAccess, Register};

/// One memory location an instruction touches, as the decoder sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemRef {
  /// Address-forming base register, or [`Register::None`].
  pub base: Register,
  /// Address-forming index register, or [`Register::None`].
  pub index: Register,
  /// Index scale (1, 2, 4, 8); 1 when there is no index.
  pub scale: u32,
  /// Sign-extended displacement.
  pub disp: i64,
  /// Bytes touched at the effective address.
  pub size: u32,
  /// Read, write or both.
  pub access: OpAccess,
  /// Absolute target of a `rip`-relative operand.
  pub ip_rel: Option<u64>,
  /// Width of the address calculation (16, 32 or 64 bits).
  pub address_bits: u8,
}

impl MemRef {
  /// True when the address is a plain `[base + disp]` pair — the only shape a
  /// pointer path can express.
  pub fn is_plain(&self) -> bool { self.index == Register::None && (self.base != Register::None || self.ip_rel.is_some()) }

  /// True when an index register contributes to the address.
  pub fn is_indexed(&self) -> bool { self.index != Register::None }

  /// True when the instruction writes (or reads and writes) this location.
  pub fn writes(&self) -> bool { matches!(self.access, OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite) }

  /// Effective address from the register state observed at the trap.
  pub fn effective_address(&self, regs: &Registers) -> Option<u64> {
    if let Some(target) = self.ip_rel {
      return Some(target);
    }
    let base = if self.base == Register::None { 0 } else { reg_value(self.base, regs)? };
    let index = if self.index == Register::None { 0 } else { reg_value(self.index, regs)? };
    let scaled = index.wrapping_mul(self.scale.max(1) as u64);
    let addr = base.wrapping_add(scaled).wrapping_add(self.disp as u64);
    Some(match self.address_bits {
      16 => addr & 0xFFFF,
      32 => addr & 0xFFFF_FFFF,
      _ => addr,
    })
  }

  /// Address range this access covers, saturating at the address space top.
  pub fn range(&self, regs: &Registers) -> Option<(u64, u64)> {
    let start = self.effective_address(regs)?;
    Some((start, start.saturating_add(self.size.max(1) as u64)))
  }
}

/// Decode the instruction at `bytes` (which live at `address`) and return every
/// memory location it touches, in operand order.
pub fn mem_refs(bytes: &[u8], address: u64, bitness: u32) -> Vec<MemRef> {
  let Some(instr) = first_instruction(bytes, address, bitness) else {
    return Vec::new();
  };
  refs_of(&instr)
}

/// Decode the first instruction, exposing it whole for callers that also want
/// its mnemonics, flow control or flags.
pub fn first_instruction(bytes: &[u8], address: u64, bitness: u32) -> Option<Instruction> {
  let mut decoder = Decoder::with_ip(bitness, bytes, address, DecoderOptions::NONE);
  if !decoder.can_decode() {
    return None;
  }
  let instr = decoder.decode();
  if instr.is_invalid() { None } else { Some(instr) }
}

/// Memory locations of an already-decoded instruction.
pub fn refs_of(instr: &Instruction) -> Vec<MemRef> {
  let ip_rel = if instr.is_ip_rel_memory_operand() { Some(instr.ip_rel_memory_address()) } else { None };
  let mut factory = InstructionInfoFactory::new();
  let info = factory.info(instr);
  let mut out = Vec::new();
  for used in info.used_memory() {
    let address_size = used.address_size();
    let address_bits = match address_size {
      iced_x86::CodeSize::Code16 => 16,
      iced_x86::CodeSize::Code32 => 32,
      _ => 64,
    };
    let raw_disp = used.displacement();
    let disp = match address_size {
      iced_x86::CodeSize::Code16 => (raw_disp as u16 as i16) as i64,
      iced_x86::CodeSize::Code32 => (raw_disp as u32 as i32) as i64,
      _ => raw_disp as i64,
    };
    out.push(MemRef {
      base: used.base(),
      index: used.index(),
      scale: used.scale().max(1),
      disp,
      size: used.memory_size().size() as u32,
      access: used.access(),
      ip_rel,
      address_bits,
    });
  }
  out
}

/// The memory access that covers `[start, end)`, preferring one that wrote.
/// A single instruction can touch several locations (`mov [rdi], [rsi]` is not
/// encodable, but `rep movs`, `push [mem]` and string forms are).  Given the
/// address a watchpoint trapped on, the identifying access is the one whose
/// range contains it; when several do, the writing one is the one that
/// explains a write watchpoint.
pub fn access_covering<'a>(refs: &'a [MemRef], regs: &Registers, address: u64, size: u64) -> Option<&'a MemRef> {
  let end = address.saturating_add(size.max(1));
  let hits: Vec<&MemRef> = refs
    .iter()
    .filter(|r| r.range(regs).map_or(false, |(s, e)| s < end && address < e))
    .collect();
  hits.iter().copied().find(|r| r.writes()).or_else(|| hits.first().copied())
}

/// The instruction that performed an access, found by decoding backwards from
/// where the trap was reported.
///
/// A hardware data breakpoint traps *after* the instruction executes, so the
/// captured `rip` names the next instruction, not the one that accessed the
/// address.  Walking candidate start positions backwards and requiring an
/// instruction to end exactly at `rip` and to cover `[address, address+size)`
/// recovers the real access without guessing its length.
///
/// `code` must end at `end_address`; its first byte is at `end_address -
/// code.len()`.  Returns the covering access and the address of the instruction
/// that contains it.
pub fn access_before(code: &[u8], end_address: u64, address: u64, size: u64, regs: &Registers, bitness: u32) -> Option<(MemRef, u64)> {
  let len = code.len();
  for back in 1..=len.min(15) {
    let start = end_address.checked_sub(back as u64)?;
    let mut decoder = Decoder::with_ip(bitness, &code[len - back..], start, DecoderOptions::NONE);
    while decoder.can_decode() {
      let ip = decoder.ip();
      let instr = decoder.decode();
      if instr.is_invalid() {
        break;
      }
      let next = decoder.ip();
      if next > end_address {
        break;
      }
      if next == end_address {
        let refs = refs_of(&instr);
        if let Some(access) = access_covering(&refs, regs, address, size) {
          return Some((*access, ip));
        }
        break;
      }
    }
  }
  None
}

/// Value of a general-purpose register from a captured register set.
///
/// 32-bit aliases read the low half of the corresponding 64-bit field, so a
/// 32-bit target works through the same table (the upper halves are zero
/// there).
pub fn reg_value(reg: Register, regs: &Registers) -> Option<u64> {
  let value = match reg {
    Register::RAX | Register::EAX => regs.rax,
    Register::RBX | Register::EBX => regs.rbx,
    Register::RCX | Register::ECX => regs.rcx,
    Register::RDX | Register::EDX => regs.rdx,
    Register::RSI | Register::ESI => regs.rsi,
    Register::RDI | Register::EDI => regs.rdi,
    Register::RBP | Register::EBP => regs.rbp,
    Register::RSP | Register::ESP => regs.rsp,
    Register::R8 | Register::R8D => regs.r8,
    Register::R9 | Register::R9D => regs.r9,
    Register::R10 | Register::R10D => regs.r10,
    Register::R11 | Register::R11D => regs.r11,
    Register::R12 | Register::R12D => regs.r12,
    Register::R13 | Register::R13D => regs.r13,
    Register::R14 | Register::R14D => regs.r14,
    Register::R15 | Register::R15D => regs.r15,
    Register::RIP | Register::EIP => regs.rip,
    _ => return None,
  };
  Some(value)
}

/// Human name of a register, for messages and stored path steps.
pub fn reg_name(reg: Register) -> String { format!("{reg:?}").to_lowercase() }

#[cfg(test)]
mod tests {
  use super::*;

  fn regs_with(reg: Register, value: u64) -> Registers {
    let mut r = Registers::default();
    match reg {
      Register::RBX | Register::EBX => r.rbx = value,
      Register::RAX | Register::EAX => r.rax = value,
      Register::RBP | Register::EBP => r.rbp = value,
      Register::RSP | Register::ESP => r.rsp = value,
      Register::RCX | Register::ECX => r.rcx = value,
      _ => {}
    }
    r
  }

  #[test]
  fn base_plus_disp_is_plain() {
    // mov [rbx+0x10], eax
    let bytes = [0x89, 0x43, 0x10];
    let refs = mem_refs(&bytes, 0x1000, 64);
    assert_eq!(refs.len(), 1);
    let m = refs[0];
    assert_eq!(m.base, Register::RBX);
    assert_eq!(m.disp, 0x10);
    assert_eq!(m.size, 4);
    assert!(m.is_plain());
    assert!(m.writes());
    let regs = regs_with(Register::RBX, 0x2000);
    assert_eq!(m.effective_address(&regs), Some(0x2010));
  }

  #[test]
  fn index_is_not_plain() {
    // mov eax, [rax+rcx*4+8]
    let bytes = [0x8B, 0x44, 0x88, 0x08];
    let refs = mem_refs(&bytes, 0x1000, 64);
    assert_eq!(refs.len(), 1);
    let m = refs[0];
    assert_eq!(m.index, Register::RCX);
    assert_eq!(m.scale, 4);
    assert!(!m.is_plain());
    assert!(!m.writes());
    let mut regs = regs_with(Register::RAX, 0x1000);
    regs.rcx = 0x10;
    assert_eq!(m.effective_address(&regs), Some(0x1048));
  }

  #[test]
  fn rip_relative_reports_absolute_target() {
    // mov rax, [rip+0x10]  at 0x1000 -> target 0x1017 (7-byte instruction)
    let bytes = [0x48, 0x8B, 0x05, 0x10, 0x00, 0x00, 0x00];
    let refs = mem_refs(&bytes, 0x1000, 64);
    assert_eq!(refs.len(), 1);
    let m = refs[0];
    assert_eq!(m.ip_rel, Some(0x1017));
    assert_eq!(m.effective_address(&Registers::default()), Some(0x1017));
  }

  #[test]
  fn negative_displacement_keeps_sign() {
    // mov [rbp-8], eax
    let bytes = [0x89, 0x45, 0xF8];
    let refs = mem_refs(&bytes, 0x1000, 64);
    let m = refs[0];
    assert_eq!(m.disp, -8);
    let regs = regs_with(Register::RBP, 0x2000);
    assert_eq!(m.effective_address(&regs), Some(0x1FF8));
  }

  #[test]
  fn negative_displacement_sign_extends_in_32_bit_addressing() {
    // 89 45 E8 = mov [ebp-0x18], eax in 32-bit code.
    let refs = mem_refs(&[0x89, 0x45, 0xE8], 0x1000, 32);
    let m = refs[0];
    assert_eq!(m.disp, -0x18);
    let regs = regs_with(Register::EBP, 0x2000);
    assert_eq!(m.effective_address(&regs), Some(0x1FE8));
  }

  #[test]
  fn effective_address_wraps_at_32_bits() {
    let refs = mem_refs(&[0x89, 0x45, 0xE8], 0x1000, 32);
    let m = refs[0];
    let regs = regs_with(Register::EBP, 0x10);
    assert_eq!(m.effective_address(&regs), Some(0xFFFF_FFF8));
  }

  #[test]
  fn negative_displacement_sign_extends_in_16_bit_addressing() {
    let refs = mem_refs(&[0x89, 0x46, 0xE8], 0x1000, 16);
    let m = refs[0];
    assert_eq!(m.address_bits, 16);
    assert_eq!(m.disp, -0x18);
  }

  #[test]
  fn access_covering_prefers_the_writing_operand() {
    // 89 08 = mov [rax], ecx
    let bytes = [0x89, 0x08];
    let refs = mem_refs(&bytes, 0x1000, 64);
    let regs = regs_with(Register::RAX, 0x3000);
    let hit = access_covering(&refs, &regs, 0x3000, 4).expect("covering access");
    assert!(hit.writes());
  }

  #[test]
  fn access_covering_matches_a_subrange() {
    // 48 89 4b 08 = mov [rbx+8], rcx -> 8 bytes at 0x1008
    let bytes = [0x48, 0x89, 0x4B, 0x08];
    let refs = mem_refs(&bytes, 0x1000, 64);
    let regs = regs_with(Register::RBX, 0x1000);
    // A watchpoint on the second dword of the qword still names this access.
    assert!(access_covering(&refs, &regs, 0x100C, 4).is_some());
    assert!(access_covering(&refs, &regs, 0x1010, 4).is_none());
  }

  #[test]
  fn invalid_bytes_decode_to_nothing() {
    assert!(mem_refs(&[], 0, 64).is_empty());
  }

  #[test]
  fn access_before_recovers_the_trapping_instruction() {
    // mov [rbx+0x10], eax   (89 43 10); the trap reports rip after it.
    let code = [0x89, 0x43, 0x10];
    let end = 0x1003;
    let regs = regs_with(Register::RBX, 0x2000);
    let (access, ip) = access_before(&code, end, 0x2010, 4, &regs, 64).expect("trapping instruction");
    assert_eq!(ip, 0x1000);
    assert_eq!(access.disp, 0x10);
    assert!(access.writes());
  }

  #[test]
  fn access_before_rejects_a_non_covering_access() {
    let code = [0x89, 0x43, 0x10];
    let regs = regs_with(Register::RBX, 0x2000);
    assert!(access_before(&code, 0x1003, 0x3000, 4, &regs, 64).is_none());
  }

  #[test]
  fn register_alias_reads_low_half() {
    let mut regs = Registers::default();
    regs.rax = 0x1122_3344_5566_7788;
    assert_eq!(reg_value(Register::EAX, &regs), Some(0x1122_3344_5566_7788));
    assert_eq!(reg_value(Register::CS, &regs), None);
  }
}
