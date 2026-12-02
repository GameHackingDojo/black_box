use crate::FpuState;

const NT_X86_XSTATE: i32 = 0x202;
const NT_PRFPREG: i32 = 2;

#[cfg(target_os = "linux")]
pub(crate) fn read_fpu_state(pid: i32) -> Result<FpuState, Box<dyn std::error::Error>> {
  let mut buf = vec![0u8; 8192];
  let mut iov = nix::libc::iovec { iov_base: buf.as_mut_ptr() as *mut nix::libc::c_void, iov_len: buf.len() };
  let ret = unsafe { nix::libc::ptrace(nix::libc::PTRACE_GETREGSET, pid, NT_X86_XSTATE, &mut iov as *mut nix::libc::iovec) };
  if ret < 0 {
    let mut fp: nix::libc::user_fpregs_struct = unsafe { std::mem::zeroed() };
    let mut fiov = nix::libc::iovec {
      iov_base: &mut fp as *mut _ as *mut nix::libc::c_void,
      iov_len: std::mem::size_of::<nix::libc::user_fpregs_struct>(),
    };
    let fret = unsafe { nix::libc::ptrace(nix::libc::PTRACE_GETREGSET, pid, NT_PRFPREG, &mut fiov as *mut nix::libc::iovec) };
    if fret < 0 {
      return Err("Failed to read FPU state".into());
    }
    return Ok(parse_fpu_from_fpregs(&fp));
  }
  buf.truncate(iov.iov_len);
  Ok(parse_fpu_from_xsave(&buf))
}

pub(crate) fn parse_shm_fpu(data: &[u8], is_xsave: bool) -> FpuState {
  if is_xsave { parse_fpu_from_xsave(data) } else { parse_fpu_from_fxstate(data) }
}

#[cfg(target_os = "linux")]
fn parse_fpu_from_fpregs(fp: &nix::libc::user_fpregs_struct) -> FpuState {
  let bytes = unsafe { std::slice::from_raw_parts((fp as *const _) as *const u8, std::mem::size_of_val(fp)) };
  parse_fpu_from_fxstate(bytes)
}

fn parse_fpu_from_fxstate(data: &[u8]) -> FpuState {
  let mxcsr = if data.len() >= 28 { u32::from_ne_bytes(data[24..28].try_into().unwrap()) } else { 0 };
  let mut st = [[0u8; 10]; 8];
  for i in 0..8 {
    let off = 32 + i * 16;
    if off + 10 <= data.len() {
      st[i].copy_from_slice(&data[off..off + 10]);
    }
  }
  let mut xmm = [[0u8; 16]; 16];
  for i in 0..16 {
    let off = 160 + i * 16;
    if off + 16 <= data.len() {
      xmm[i].copy_from_slice(&data[off..off + 16]);
    }
  }
  FpuState { mxcsr, st, xmm, ymm: [[0u8; 32]; 16], zmm: [[0u8; 64]; 32], opmask: [0u64; 8] }
}

pub(crate) struct XsaveLayout {
  pub(crate) ymm_hi128: Option<usize>,
  pub(crate) opmask: Option<usize>,
  pub(crate) zmm_hi256: Option<usize>,
  pub(crate) hi16_zmm: Option<usize>,
}

impl XsaveLayout {
  pub(crate) fn new() -> Self {
    let (eax, _, ecx, edx) = cpuid_count(0xD, 0);
    if eax == 0 {
      return XsaveLayout { ymm_hi128: None, opmask: None, zmm_hi256: None, hi16_zmm: None };
    }
    let xfeatures = (ecx as u64) | ((edx as u64) << 32);
    let mut layout = XsaveLayout { ymm_hi128: None, opmask: None, zmm_hi256: None, hi16_zmm: None };
    for &bit in &[2, 5, 6, 7] {
      if xfeatures & (1 << bit) == 0 {
        continue;
      }
      let (size, offset, _, _) = cpuid_count(0xD, bit);
      if size == 0 {
        continue;
      }
      match bit {
        2 => layout.ymm_hi128 = Some(offset as usize),
        5 => layout.opmask = Some(offset as usize),
        6 => layout.zmm_hi256 = Some(offset as usize),
        7 => layout.hi16_zmm = Some(offset as usize),
        _ => {}
      }
    }
    layout
  }
}

pub(crate) fn compacted_offset(xstate_bv: u64, target: u32) -> Option<usize> {
  let regions: &[(u32, usize)] = &[(2, 256), (3, 64), (4, 16), (5, 64), (6, 512), (7, 1024)];
  let mut off = 576usize;
  for &(bit, size) in regions {
    if bit == target {
      return Some(off);
    }
    if xstate_bv & (1 << bit) != 0 {
      off += size;
    }
  }
  None
}

fn parse_fpu_from_xsave(data: &[u8]) -> FpuState {
  let mxcsr = if data.len() >= 28 { u32::from_ne_bytes(data[24..28].try_into().unwrap()) } else { 0 };
  let mut st = [[0u8; 10]; 8];
  for i in 0..8 {
    let off = 32 + i * 16;
    if off + 10 <= data.len() {
      st[i].copy_from_slice(&data[off..off + 10]);
    }
  }
  let mut xmm = [[0u8; 16]; 16];
  for i in 0..16 {
    let off = 160 + i * 16;
    if off + 16 <= data.len() {
      xmm[i].copy_from_slice(&data[off..off + 16]);
    }
  }
  if data.len() < 528 {
    return FpuState { mxcsr, st, xmm, ymm: [[0u8; 32]; 16], zmm: [[0u8; 64]; 32], opmask: [0u64; 8] };
  }
  let xstate_bv = u64::from_ne_bytes(data[512..520].try_into().unwrap());
  let xcomp_bv = u64::from_ne_bytes(data[520..528].try_into().unwrap());
  let compacted = (xcomp_bv >> 63) != 0;

  let layout = XsaveLayout::new();
  let ymm_off = if compacted { compacted_offset(xstate_bv, 2) } else { layout.ymm_hi128 };
  let mut ymm = [[0u8; 32]; 16];
  for i in 0..16 {
    ymm[i][..16].copy_from_slice(&xmm[i]);
    if let Some(base) = ymm_off {
      let off = base + i * 16;
      if off + 16 <= data.len() {
        ymm[i][16..32].copy_from_slice(&data[off..off + 16]);
      }
    }
  }
  let zmm_hi256_off = if compacted { compacted_offset(xstate_bv, 6) } else { layout.zmm_hi256 };
  let hi16_off = if compacted { compacted_offset(xstate_bv, 7) } else { layout.hi16_zmm };
  let opmask_off = if compacted { compacted_offset(xstate_bv, 5) } else { layout.opmask };
  let mut zmm = [[0u8; 64]; 32];
  for i in 0..16 {
    zmm[i][..32].copy_from_slice(&ymm[i]);
    if let Some(base) = zmm_hi256_off {
      let off = base + i * 32;
      if off + 32 <= data.len() {
        zmm[i][32..64].copy_from_slice(&data[off..off + 32]);
      }
    }
  }
  for i in 0..16 {
    if let Some(base) = hi16_off {
      let off = base + i * 64;
      if off + 64 <= data.len() {
        zmm[i + 16].copy_from_slice(&data[off..off + 64]);
      }
    }
  }
  let mut opmask = [0u64; 8];
  if let Some(base) = opmask_off {
    for i in 0..8 {
      let off = base + i * 8;
      if off + 8 <= data.len() {
        opmask[i] = u64::from_ne_bytes(data[off..off + 8].try_into().unwrap());
      }
    }
  }
  FpuState { mxcsr, st, xmm, ymm, zmm, opmask }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn cpuid_count(leaf: u32, subleaf: u32) -> (u32, u32, u32, u32) {
  let eax: u32;
  let ebx: u32;
  let ecx: u32;
  let edx: u32;
  unsafe {
    #[cfg(target_arch = "x86_64")]
    std::arch::asm!(
      "mov {tmp}, rbx",
      "cpuid",
      "xchg {tmp}, rbx",
      tmp = out(reg) ebx,
      inout("eax") leaf => eax,
      inout("ecx") subleaf => ecx,
      out("edx") edx,
      options(nostack),
    );
    #[cfg(target_arch = "x86")]
    std::arch::asm!(
      "mov {tmp}, ebx",
      "cpuid",
      "xchg {tmp}, ebx",
      tmp = out(reg) ebx,
      inout("eax") leaf => eax,
      inout("ecx") subleaf => ecx,
      out("edx") edx,
      options(nostack),
    );
  }
  (eax, ebx, ecx, edx)
}