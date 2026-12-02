use crate::Registers;
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess, OpKind};
pub use iced_x86::Register;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DefSource {
  Memory { address: u64, base: Register, base_value: u64, displacement: i64, width: u32 },
  Immediate { value: u64 },
  Unsupported(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisterDef {
  pub at: u64,
  pub source: DefSource,
}

#[derive(Debug, Clone)]
struct UsedReg {
  reg: Register,
  read: bool,
  write: bool,
}

#[derive(Clone)]
struct Decoded {
  ip: u64,
  instr: Instruction,
  flow: FlowControl,
  used: Vec<UsedReg>,
}

#[derive(Debug, Clone)]
struct Evaluated {
  source: DefSource,
  value: u64,
}

struct Evaluator<'a, R> {
  stream: &'a [Decoded],
  regs: &'a Registers,
  bitness: u32,
  read: &'a mut R,
}

pub fn last_register_def<R>(
  code: &[u8],
  end: u64,
  at: u64,
  reg: Register,
  regs: &Registers,
  bitness: u32,
  read: &mut R,
) -> Result<RegisterDef, String>
where
  R: FnMut(u64, u32) -> Result<u64, String>,
{
  let defs = register_defs(code, end, at, reg, regs, bitness, read)?;
  let first_unsupported = defs.iter().find_map(|d| match &d.source {
    DefSource::Unsupported(reason) => Some((d.at, reason.clone())),
    _ => None,
  });
  defs
    .into_iter()
    .find(|d| !matches!(d.source, DefSource::Unsupported(_)))
    .or_else(|| first_unsupported.map(|(at, reason)| RegisterDef { at, source: DefSource::Unsupported(reason) }))
    .ok_or_else(|| format!("no write to {} between the start of the captured window and {at:#x}", super::insn::reg_name(reg)))
}

pub fn register_defs<R>(
  code: &[u8],
  end: u64,
  at: u64,
  reg: Register,
  regs: &Registers,
  bitness: u32,
  read: &mut R,
) -> Result<Vec<RegisterDef>, String>
where
  R: FnMut(u64, u32) -> Result<u64, String>,
{
  let streams = decode_streams(code, end, bitness)?;
  let target = canonical(reg);
  let mut defs: Vec<RegisterDef> = Vec::new();
  for stream in &streams {
    let Some(idx) = stream.iter().position(|d| d.ip == at) else { continue };
    let Some(j) = (0..idx).rev().find(|&j| writes_at(&stream[j], target)) else { continue };
    let def = &stream[j];
    let source = if def.flow != FlowControl::Next {
      DefSource::Unsupported(format!("control transfer at {:#x} prevents linear register tracing to {at:#x}", def.ip))
    } else if let Some(reason) = modified_source(&stream[j], &stream[j + 1..idx], target, j) {
      DefSource::Unsupported(reason)
    } else {
      let written = def
        .used
        .iter()
        .find(|u| u.write && canonical(u.reg) == target)
        .map(|u| u.reg)
        .unwrap_or(reg);
      let mut evaluator = Evaluator { stream, regs, bitness, read };
      match evaluator.evaluate(j, written, &mut Vec::new(), false) {
        Ok(value) => value.source,
        Err(reason) => DefSource::Unsupported(reason),
      }
    };
    insert_def(&mut defs, RegisterDef { at: def.ip, source });
  }
  if defs.is_empty() {
    Err(format!("no write to {} between the start of the captured window and {at:#x}", super::insn::reg_name(reg)))
  } else {
    Ok(defs)
  }
}

fn insert_def(defs: &mut Vec<RegisterDef>, def: RegisterDef) {
  let valid = !matches!(def.source, DefSource::Unsupported(_));
  if let Some(existing) = defs.iter_mut().find(|d| d.at == def.at) {
    if matches!(existing.source, DefSource::Unsupported(_)) && valid {
      *existing = def;
    }
  } else {
    defs.push(def);
  }
}

fn modified_source(def: &Decoded, between: &[Decoded], target: Register, at: usize) -> Option<String> {
  if let Some(reason) = transfer_between(between) {
    return Some(reason);
  }
  for source in read_regs(&def.instr) {
    let source = canonical(source);
    if source == target || source == canonical(Register::RIP) {
      continue;
    }
    if let Some(modified) = between.iter().find(|d| writes_at(d, source)) {
      return Some(format!(
        "{} used by the writer at {:#x} was modified at {:#x} before the consumer",
        super::insn::reg_name(source),
        def.ip,
        modified.ip
      ));
    }
  }
  let _ = at;
  None
}

fn transfer_between(between: &[Decoded]) -> Option<String> {
  between
    .iter()
    .find(|d| !matches!(d.flow, FlowControl::Next | FlowControl::ConditionalBranch))
    .map(|d| format!("control transfer at {:#x} prevents linear register tracing", d.ip))
}

impl<'a, R> Evaluator<'a, R>
where
  R: FnMut(u64, u32) -> Result<u64, String>,
{
  fn evaluate(&mut self, index: usize, written: Register, visited: &mut Vec<(usize, Register)>, need_value: bool) -> Result<Evaluated, String> {
    let def = &self.stream[index];
    match def.instr.mnemonic() {
      Mnemonic::Mov => {
        let refs = super::insn::refs_of(&def.instr);
        if let Some(reference) = refs.iter().find(|r| matches!(r.access, OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite)) {
          self.evaluate_memory(index, written, reference, visited, need_value)
        } else {
          self.immediate(def, written)
        }
      }
      Mnemonic::Movzx | Mnemonic::Movsx | Mnemonic::Movsxd => {
        let refs = super::insn::refs_of(&def.instr);
        match refs.iter().find(|r| matches!(r.access, OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite)) {
          Some(reference) => self.evaluate_memory(index, written, reference, visited, need_value),
          None => Err(format!("{} at {:#x} reads a register, which is not a pointer source", format!("{:?}", def.instr.mnemonic()).to_lowercase(), def.ip)),
        }
      }
      other => Err(format!("{} at {:#x} writes {} from an unsupported form", format!("{other:?}").to_lowercase(), def.ip, super::insn::reg_name(written))),
    }
  }

  fn immediate(&self, def: &Decoded, written: Register) -> Result<Evaluated, String> {
    for op in 0..def.instr.op_count() {
      if matches!(
        def.instr.op_kind(op),
        OpKind::Immediate8
          | OpKind::Immediate8_2nd
          | OpKind::Immediate16
          | OpKind::Immediate32
          | OpKind::Immediate64
          | OpKind::Immediate8to16
          | OpKind::Immediate8to32
          | OpKind::Immediate8to64
          | OpKind::Immediate32to64
      ) {
        let value = mask(def.instr.immediate(op), written, self.bitness);
        return Ok(Evaluated { source: DefSource::Immediate { value }, value });
      }
    }
    Err(format!("mov at {:#x} has no supported memory or immediate source", def.ip))
  }

  fn evaluate_memory(&mut self, index: usize, written: Register, reference: &super::insn::MemRef, visited: &mut Vec<(usize, Register)>, need_value: bool) -> Result<Evaluated, String> {
    let def = &self.stream[index];
    if reference.index != Register::None {
      return Err(format!("memory source at {:#x} uses an index register", def.ip));
    }
    let (base, base_value, address) = if let Some(target) = reference.ip_rel {
      (Register::None, 0, target)
    } else if reference.base == Register::None {
      (Register::None, 0, reference.disp as u64)
    } else {
      let base = reference.base;
      let value = self.value_before(index, base, visited)?;
      (base, value, value.wrapping_add(reference.disp as u64))
    };
    let address = mask(address, written, self.bitness);
    let width = reference.size.max(1);
    let value = if need_value {
      let raw = (self.read)(address, width).map_err(|e| format!("cannot read memory source at {address:#x} used by {:#x}: {e}", def.ip))?;
      self.load_value(def.instr.mnemonic(), raw, width, written)
    } else {
      0
    };
    Ok(Evaluated {
      source: DefSource::Memory {
        address,
        base,
        base_value: mask(base_value, base, self.bitness),
        displacement: reference.disp,
        width,
      },
      value,
    })
  }

  fn value_before(&mut self, index: usize, reg: Register, visited: &mut Vec<(usize, Register)>) -> Result<u64, String> {
    let target = canonical(reg);
    for j in (0..index).rev() {
      if !writes_at(&self.stream[j], target) {
        continue;
      }
      let key = (j, target);
      if visited.contains(&key) {
        return Err(format!("cyclic register definition at {:#x}", self.stream[j].ip));
      }
      if let Some(reason) = transfer_between(&self.stream[j + 1..index]) {
        return Err(reason);
      }
      visited.push(key);
      let result = self.evaluate(j, reg, visited, true).map(|e| e.value);
      visited.pop();
      return result.map(|value| mask(value, reg, self.bitness));
    }
    super::insn::reg_value(reg, self.regs)
      .map(|value| mask(value, reg, self.bitness))
      .ok_or_else(|| format!("{} used at {:#x} has no captured value", super::insn::reg_name(reg), self.stream[index].ip))
  }

  fn load_value(&self, mnemonic: Mnemonic, raw: u64, width: u32, written: Register) -> u64 {
    let bits = (width.saturating_mul(8)).min(64);
    let value = match mnemonic {
      Mnemonic::Movzx => raw & mask_bits(bits),
      Mnemonic::Movsx | Mnemonic::Movsxd => {
        let sign = 1u64 << (bits.saturating_sub(1));
        if bits > 0 && bits < 64 && raw & sign != 0 {
          raw | !mask_bits(bits)
        } else {
          raw
        }
      }
      _ => raw,
    };
    mask(value, written, self.bitness)
  }
}

fn decode_streams(code: &[u8], end: u64, bitness: u32) -> Result<Vec<Vec<Decoded>>, String> {
  if code.is_empty() {
    return Err("no instruction bytes were captured before the trap".into());
  }
  let mut streams = Vec::new();
  for back in 1..=code.len() {
    let Some(start) = end.checked_sub(back as u64) else { continue };
    let slice = &code[code.len() - back..];
    let mut decoder = Decoder::with_ip(bitness, slice, start, DecoderOptions::NONE);
    let mut decoded = Vec::new();
    let mut complete = true;
    while decoder.can_decode() {
      let ip = decoder.ip();
      let instr = decoder.decode();
      if instr.is_invalid() {
        complete = false;
        break;
      }
      let (flow, used) = usage(&instr);
      decoded.push(Decoded { ip, instr, flow, used });
      let next = decoder.ip();
      if next > end {
        complete = false;
        break;
      }
      if next == end {
        break;
      }
    }
    if complete && decoded.last().map_or(false, |d| d.ip + d.instr.len() as u64 == end) {
      streams.push(decoded);
    }
  }
  if streams.is_empty() {
    Err(format!("could not recover a valid instruction stream ending at {end:#x}"))
  } else {
    streams.reverse();
    Ok(streams)
  }
}

fn usage(instr: &Instruction) -> (FlowControl, Vec<UsedReg>) {
  let mut factory = InstructionInfoFactory::new();
  let info = factory.info(instr);
  let used = info
    .used_registers()
    .iter()
    .map(|u| {
      let access = u.access();
      UsedReg {
        reg: u.register(),
        read: matches!(access, OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite),
        write: matches!(access, OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite),
      }
    })
    .collect();
  (instr.flow_control(), used)
}

fn read_regs(instr: &Instruction) -> Vec<Register> {
  let mut factory = InstructionInfoFactory::new();
  let info = factory.info(instr);
  info
    .used_registers()
    .iter()
    .filter(|u| matches!(u.access(), OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite))
    .map(|u| u.register())
    .filter(|reg| !is_ip(*reg))
    .collect()
}

fn writes_at(decoded: &Decoded, reg: Register) -> bool {
  decoded.used.iter().any(|u| u.write && canonical(u.reg) == reg)
}

fn mask(value: u64, reg: Register, bitness: u32) -> u64 {
  if bitness == 32 || is_32bit(reg) {
    value & u32::MAX as u64
  } else {
    value
  }
}

fn mask_bits(bits: u32) -> u64 {
  if bits >= 64 { u64::MAX } else { (1u64 << bits) - 1 }
}

fn is_ip(reg: Register) -> bool { matches!(reg, Register::RIP | Register::EIP) }

fn is_32bit(reg: Register) -> bool {
  matches!(
    reg,
    Register::EAX | Register::EBX | Register::ECX | Register::EDX | Register::ESI | Register::EDI | Register::EBP | Register::ESP | Register::EIP | Register::R8D | Register::R9D | Register::R10D | Register::R11D | Register::R12D | Register::R13D | Register::R14D | Register::R15D
  )
}

fn canonical(reg: Register) -> Register {
  match reg {
    Register::RAX | Register::EAX | Register::AX | Register::AL | Register::AH => Register::RAX,
    Register::RBX | Register::EBX | Register::BX | Register::BL | Register::BH => Register::RBX,
    Register::RCX | Register::ECX | Register::CX | Register::CL | Register::CH => Register::RCX,
    Register::RDX | Register::EDX | Register::DX | Register::DL | Register::DH => Register::RDX,
    Register::RSI | Register::ESI | Register::SI | Register::SIL => Register::RSI,
    Register::RDI | Register::EDI | Register::DI | Register::DIL => Register::RDI,
    Register::RBP | Register::EBP | Register::BP | Register::BPL => Register::RBP,
    Register::RSP | Register::ESP | Register::SP | Register::SPL => Register::RSP,
    Register::R8 | Register::R8D | Register::R8W | Register::R8L => Register::R8,
    Register::R9 | Register::R9D | Register::R9W | Register::R9L => Register::R9,
    Register::R10 | Register::R10D | Register::R10W | Register::R10L => Register::R10,
    Register::R11 | Register::R11D | Register::R11W | Register::R11L => Register::R11,
    Register::R12 | Register::R12D | Register::R12W | Register::R12L => Register::R12,
    Register::R13 | Register::R13D | Register::R13W | Register::R13L => Register::R13,
    Register::R14 | Register::R14D | Register::R14W | Register::R14L => Register::R14,
    Register::R15 | Register::R15D | Register::R15W | Register::R15L => Register::R15,
    other => other,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn reg(rax: u64, rcx: u64) -> Registers {
    let mut r = Registers::default();
    r.rax = rax;
    r.rcx = rcx;
    r
  }

  fn no_read(_address: u64, _width: u32) -> Result<u64, String> { Err("unexpected memory read".into()) }

  #[test]
  fn rip_relative_load_is_the_last_writer() {
    let mut code = vec![0x8b, 0x05, 0xfa, 0x0f, 0x00, 0x00, 0x8b, 0x58, 0x38];
    let def = last_register_def(&code, 0x1009, 0x1006, Register::EAX, &reg(0, 0), 64, &mut no_read).unwrap();
    assert_eq!(def.at, 0x1000);
    match def.source {
      DefSource::Memory { address, base, base_value, .. } => {
        assert_eq!(address, 0x2000);
        assert_eq!(base, Register::None);
        assert_eq!(base_value, 0);
      }
      other => panic!("unexpected source {other:?}"),
    }
    code[0] = 0x90;
    let def = last_register_def(&code, 0x1009, 0x1006, Register::EAX, &reg(0, 0), 64, &mut no_read).unwrap();
    assert!(matches!(def.source, DefSource::Unsupported(_)));
  }

  #[test]
  fn absolute_load_is_the_last_writer_in_32_bit_code() {
    let code = [0xa1, 0x00, 0x20, 0x00, 0x00, 0x8b, 0x58, 0x38];
    let def = last_register_def(&code, 0x1008, 0x1005, Register::EAX, &reg(0, 0), 32, &mut no_read).unwrap();
    assert_eq!(def.at, 0x1000);
    match def.source {
      DefSource::Memory { address, .. } => assert_eq!(address, 0x2000),
      other => panic!("unexpected source {other:?}"),
    }
  }

  #[test]
  fn register_load_chain_keeps_its_base_register() {
    let code = [0x8b, 0x0d, 0xfa, 0x1f, 0x00, 0x00, 0x8b, 0x41, 0x08, 0x8b, 0x58, 0x38];
    let mut regs = reg(0, 0x3000);
    regs.rcx = 0x3000;
    let def = last_register_def(&code, 0x100c, 0x1009, Register::EAX, &regs, 64, &mut no_read).unwrap();
    assert_eq!(def.at, 0x1006);
    match def.source {
      DefSource::Memory { address, base, base_value, displacement, .. } => {
        assert_eq!(address, 0x3008);
        assert_eq!(base, Register::RCX);
        assert_eq!(base_value, 0x3000);
        assert_eq!(displacement, 8);
      }
      other => panic!("unexpected source {other:?}"),
    }
  }

  #[test]
  fn modified_source_register_is_rejected() {
    let code = [
      0x8b, 0x05, 0xfa, 0x0f, 0x00, 0x00, 0x89, 0xc8, 0xb9, 0x05, 0x00, 0x00, 0x00, 0x8b, 0x58, 0x38,
    ];
    let def = last_register_def(&code, 0x1010, 0x100d, Register::EAX, &reg(0, 0x3000), 64, &mut no_read).unwrap();
    match def.source {
      DefSource::Unsupported(reason) => assert!(reason.contains("modified"), "{reason}"),
      other => panic!("unexpected source {other:?}"),
    }
  }

  #[test]
  fn self_reading_writer_uses_the_pre_writer_value() {
    let code = [
      0xa1, 0x00, 0xb6, 0xa2, 0x00, 0x8b, 0x40, 0x0c, 0x85, 0xc0, 0x74, 0x78, 0x8b, 0x58, 0x38,
    ];
    let regs = reg(0x7569_b94, 0);
    let mut reads = |address: u64, width: u32| -> Result<u64, String> {
      match (address, width) {
        (0xa2b600, 4) => Ok(0x7000_0000),
        (0x7000_000c, 4) => Ok(0x0756_9b94),
        other => Err(format!("unexpected read {other:?}")),
      }
    };
    let def = last_register_def(&code, 0x50ac40, 0x50ac3d, Register::EAX, &regs, 32, &mut reads).unwrap();
    assert_eq!(def.at, 0x50ac36);
    match def.source {
      DefSource::Memory { address, base, base_value, displacement, width } => {
        assert_eq!(address, 0x7000_000c);
        assert_eq!(base, Register::EAX);
        assert_eq!(base_value, 0x7000_0000);
        assert_eq!(displacement, 0xc);
        assert_eq!(width, 4);
      }
      other => panic!("unexpected source {other:?}"),
    }
  }
}
