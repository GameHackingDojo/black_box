#[cfg(target_arch = "x86_64")]
use core::arch::asm;

#[derive(Debug, Clone)]
pub struct CpuFeatures {
  pub vendor: String,
  pub sse: bool,
  pub sse2: bool,
  pub sse3: bool,
  pub ssse3: bool,
  pub sse4_1: bool,
  pub sse4_2: bool,
  pub avx: bool,
  pub avx2: bool,
  pub avx512f: bool,
  pub avx512bw: bool,
  pub avx512cd: bool,
  pub avx512dq: bool,
  pub avx512vl: bool,
  pub fma: bool,
  pub f16c: bool,
  pub aes: bool,
  pub sha: bool,
  pub sha512: bool,
  pub bmi1: bool,
  pub bmi2: bool,
  pub popcnt: bool,
  pub movbe: bool,
  pub rdrand: bool,
  pub rdseed: bool,
  pub adx: bool,
  pub xsave: bool,
  pub osxsave: bool,
  pub mmx: bool,
  pub fpu: bool,
  pub lm: bool,
  pub gfni: bool,
  pub vaes: bool,
  pub vpclmulqdq: bool,
  pub fsgsbase: bool,
  pub smap: bool,
  pub smep: bool,
  pub umip: bool,
  pub pku: bool,
  pub ospke: bool,
  pub avx_vnni: bool,
  pub fxsr: bool,
  pub lzcnt: bool,
}

#[cfg(target_arch = "x86_64")]
fn cpuid(leaf: u32, subleaf: u32) -> (u32, u32, u32, u32) {
  let eax: u32;
  let ebx: u32;
  let ecx: u32;
  let edx: u32;
  unsafe {
    asm!(
      "mov {tmp}, rbx",
      "cpuid",
      "xchg {tmp}, rbx",
      tmp = out(reg) ebx,
      inout("eax") leaf => eax,
      inout("ecx") subleaf => ecx,
      out("edx") edx,
      options(nomem),
    );
  }
  (eax, ebx, ecx, edx)
}

#[cfg(not(target_arch = "x86_64"))]
fn cpuid(_leaf: u32, _subleaf: u32) -> (u32, u32, u32, u32) {
  // CPUID is an x86 instruction; on other architectures all feature flags
  // resolve to false (vendor string is empty).
  (0, 0, 0, 0)
}

fn vendor_str(ebx: u32, ecx: u32, edx: u32) -> String {
  let b = ebx.to_ne_bytes();
  let c = ecx.to_ne_bytes();
  let d = edx.to_ne_bytes();
  String::from_utf8_lossy(&[b[0], b[1], b[2], b[3], d[0], d[1], d[2], d[3], c[0], c[1], c[2], c[3]]).to_string()
}

/// Detect CPU features at runtime via the CPUID instruction.
///
/// This is host‑side detection (the CPU running the debugger itself).
/// To check the *target* process's micro‑architecture, you would need
/// to inject / execute CPUID inside the target — not yet implemented.
pub fn detect_cpu_features() -> CpuFeatures {
  let (max_leaf, vendor_ebx, vendor_ecx, vendor_edx) = cpuid(0, 0);
  let vendor = vendor_str(vendor_ebx, vendor_ecx, vendor_edx);

  let (_, _, ecx1, edx1) = if max_leaf >= 1 { cpuid(1, 0) } else { (0, 0, 0, 0) };

  let fpu = (edx1 >> 0) & 1 == 1;
  let mmx = (edx1 >> 23) & 1 == 1;
  let fxsr = (edx1 >> 24) & 1 == 1;
  let sse = (edx1 >> 25) & 1 == 1;
  let sse2 = (edx1 >> 26) & 1 == 1;

  let sse3 = (ecx1 >> 0) & 1 == 1;
  let ssse3 = (ecx1 >> 9) & 1 == 1;
  let fma = (ecx1 >> 12) & 1 == 1;
  let sse4_1 = (ecx1 >> 19) & 1 == 1;
  let sse4_2 = (ecx1 >> 20) & 1 == 1;
  let movbe = (ecx1 >> 22) & 1 == 1;
  let popcnt = (ecx1 >> 23) & 1 == 1;
  let aes = (ecx1 >> 25) & 1 == 1;
  let xsave = (ecx1 >> 26) & 1 == 1;
  let osxsave = (ecx1 >> 27) & 1 == 1;
  let avx = (ecx1 >> 28) & 1 == 1;
  let f16c = (ecx1 >> 29) & 1 == 1;
  let rdrand = (ecx1 >> 30) & 1 == 1;

  let (_, ebx7, ecx7, _) = if max_leaf >= 7 { cpuid(7, 0) } else { (0, 0, 0, 0) };

  let fsgsbase = (ebx7 >> 0) & 1 == 1;
  let bmi1 = (ebx7 >> 3) & 1 == 1;
  let avx2 = (ebx7 >> 5) & 1 == 1;
  let bmi2 = (ebx7 >> 8) & 1 == 1;
  let avx512f = (ebx7 >> 16) & 1 == 1;
  let avx512dq = (ebx7 >> 17) & 1 == 1;
  let rdseed = (ebx7 >> 18) & 1 == 1;
  let adx = (ebx7 >> 19) & 1 == 1;
  let avx512ifma = (ebx7 >> 21) & 1 == 1;
  let avx512cd = (ebx7 >> 28) & 1 == 1;
  let sha = (ebx7 >> 29) & 1 == 1;
  let avx512bw = (ebx7 >> 30) & 1 == 1;
  let avx512vl = (ebx7 >> 31) & 1 == 1;

  let avx512vbmi = (ecx7 >> 1) & 1 == 1;
  let umip = (ecx7 >> 2) & 1 == 1;
  let pku = (ecx7 >> 3) & 1 == 1;
  let ospke = (ecx7 >> 4) & 1 == 1;
  let avx512vbmi2 = (ecx7 >> 6) & 1 == 1;
  let gfni = (ecx7 >> 8) & 1 == 1;
  let vaes = (ecx7 >> 9) & 1 == 1;
  let vpclmulqdq = (ecx7 >> 10) & 1 == 1;
  let avx_vnni = (ecx7 >> 11) & 1 == 1;

  let (_, _, _, edx_ext) = cpuid(0x80000001, 0);
  let lm = (edx_ext >> 29) & 1 == 1;

  let (_, ebx_ext, _, _) = if max_leaf >= 7 { cpuid(7, 1) } else { (0, 0, 0, 0) };
  let sha512 = (ebx_ext >> 0) & 1 == 1;

  // LZCNT is in leaf 0x80000001 ecx bit 5
  let (_, _, ecx_ext, _) = cpuid(0x80000001, 0);
  let lzcnt = (ecx_ext >> 5) & 1 == 1;

  // SMAP/SMEP
  let smap = (ecx7 >> 20) & 1 == 1;
  let smep = (ebx7 >> 7) & 1 == 1;

  CpuFeatures {
    vendor,
    sse,
    sse2,
    sse3,
    ssse3,
    sse4_1,
    sse4_2,
    avx,
    avx2,
    avx512f,
    avx512bw,
    avx512cd,
    avx512dq,
    avx512vl,
    fma,
    f16c,
    aes,
    sha,
    sha512,
    bmi1,
    bmi2,
    popcnt,
    movbe,
    rdrand,
    rdseed,
    adx,
    xsave,
    osxsave,
    mmx,
    fpu,
    lm,
    gfni,
    vaes,
    vpclmulqdq,
    fsgsbase,
    smap,
    smep,
    umip,
    pku,
    ospke,
    avx_vnni,
    fxsr,
    lzcnt,
  }
}
