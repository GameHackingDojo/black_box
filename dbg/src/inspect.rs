use crate::DisasmSyntax;
use iced_x86::{Decoder, DecoderOptions, FlowControl, OpAccess, Register};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowKind {
  Next,
  Call,
  Jump,
  ConditionalJump,
  Return,
  IndirectCall,
  IndirectBranch,
  Other,
}

impl FlowKind {
  pub fn label(self) -> &'static str {
    match self {
      Self::Next => "next",
      Self::Call => "call",
      Self::Jump => "jmp",
      Self::ConditionalJump => "jcc",
      Self::Return => "ret",
      Self::IndirectCall => "call [indirect]",
      Self::IndirectBranch => "jmp [indirect]",
      Self::Other => "other",
    }
  }

  fn from(flow: FlowControl) -> Self {
    match flow {
      FlowControl::Next => Self::Next,
      FlowControl::Call => Self::Call,
      FlowControl::ConditionalBranch => Self::ConditionalJump,
      FlowControl::UnconditionalBranch => Self::Jump,
      FlowControl::Return => Self::Return,
      FlowControl::IndirectCall => Self::IndirectCall,
      FlowControl::IndirectBranch => Self::IndirectBranch,
      _ => Self::Other,
    }
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstructionInfo {
  pub address: u64,
  pub bytes: String,
  pub text: String,
  pub flow: FlowKind,
  pub target: Option<u64>,
  pub ip_relative: Option<u64>,
  pub memory: Vec<String>,
}

pub fn instruction_at(bytes: &[u8], address: u64, bitness: u32) -> Result<InstructionInfo, String> {
  let mut decoder = Decoder::with_ip(bitness, bytes, address, DecoderOptions::NONE);
  if !decoder.can_decode() {
    return Err(format!("no instruction bytes available at {address:#x}"));
  }
  let instr = decoder.decode();
  if instr.is_invalid() {
    return Err(format!("invalid instruction at {address:#x}"));
  }
  let text = crate::disassemble_forward(bytes, address, bitness, DisasmSyntax::default())
    .into_iter()
    .next()
    .map(|d| d.formatted())
    .unwrap_or_default();
  let refs = crate::insn::refs_of(&instr);
  let ip_relative = refs.iter().find_map(|r| r.ip_rel);
  Ok(InstructionInfo {
    address,
    bytes: bytes[..instr.len()].iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(" "),
    text,
    flow: FlowKind::from(instr.flow_control()),
    target: matches!(instr.flow_control(), FlowControl::Call | FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch).then(|| instr.near_branch_target()),
    ip_relative,
    memory: refs.iter().map(format_memory).collect(),
  })
}

fn format_memory(reference: &crate::insn::MemRef) -> String {
  let address = if let Some(ip_rel) = reference.ip_rel {
    format!("[rip -> {ip_rel:#x}]")
  } else if reference.base == Register::None && reference.index == Register::None {
    format!("[{:#x}]", reference.disp as u64)
  } else {
    let base = if reference.base == Register::None { String::new() } else { crate::insn::reg_name(reference.base).to_string() };
    let index = if reference.index == Register::None {
      String::new()
    } else {
      format!("+{}*{}", crate::insn::reg_name(reference.index), reference.scale.max(1))
    };
    format!("[{base}{index}{:+}]", reference.disp)
  };
  let access = match reference.access {
    OpAccess::Read | OpAccess::CondRead => "read",
    OpAccess::Write | OpAccess::CondWrite => "write",
    _ => "read/write",
  };
  format!("{address} ({} byte(s), {access})", reference.size.max(1))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn decodes_flow_target_and_memory_operand() {
    let code = [0xe8, 0x10, 0x00, 0x00, 0x00];
    let info = instruction_at(&code, 0x1000, 64).unwrap();
    assert_eq!(info.target, Some(0x1015));
    assert_eq!(info.flow, FlowKind::Call);
    assert!(info.text.contains("call"));

    let code = [0x8b, 0x05, 0xf6, 0xff, 0xff, 0xff];
    let info = instruction_at(&code, 0x2000, 64).unwrap();
    assert_eq!(info.ip_relative, Some(0x1ffc));
    assert_eq!(info.memory.len(), 1);
    assert!(info.memory[0].contains("rip -> 0x1ffc"));
  }
}
