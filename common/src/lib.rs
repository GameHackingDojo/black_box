mod cpuid;
pub mod os;
pub use cpuid::*;

/// Represents the wildcard character used in signature byte‑pattern strings.
///
/// Each variant maps to a two‑character placeholder that replaces a single
/// unknown byte in a pattern like `"90 90 ?? 00 00"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, strum_macros::VariantNames)]
pub enum SigWildcard {
  /// `?` — IDA‑style wildcard (e.g. `"??"`, `"??"`).
  #[default]
  Question,
  /// `*` — asterisk wildcard (e.g. `"**"`).
  Star,
  /// `x` — lowercase wildcard (e.g. `"xx"`).
  LowerX,
  /// `X` — uppercase wildcard (e.g. `"XX"`).
  UpperX,
}

impl SigWildcard {
  /// Return the character representing this wildcard variant.
  pub fn char(&self) -> char {
    match self {
      SigWildcard::Question => '?',
      SigWildcard::Star => '*',
      SigWildcard::LowerX => 'x',
      SigWildcard::UpperX => 'X',
    }
  }

  /// returns all the available types
  pub fn list() -> Vec<String> {
    use strum::VariantNames;
    Self::VARIANTS.iter().map(|s| s.to_string()).collect()
  }

  /// Return `true` when `c` matches any of the wildcard characters.
  ///
  /// This is useful for parsers that need to accept any known variant.
  pub fn is_wildcard(c: char) -> bool { matches!(c, '?' | '*' | 'x' | 'X') }
}

#[derive(PartialEq, Eq, Debug, Clone, Copy)]
pub enum Process {
  Windows(*mut std::ffi::c_void),
  Unix(i32),
}

unsafe impl Send for Process {}
unsafe impl Sync for Process {}

impl Default for Process {
  #[cfg(target_os = "windows")]
  fn default() -> Self { Process::Windows(std::ptr::null_mut()) }

  #[cfg(target_os = "linux")]
  fn default() -> Self { Process::Unix(0) }

  #[cfg(target_os = "macos")]
  fn default() -> Self { Process::Unix(0) }
}

impl Process {
  #[cfg(target_os = "windows")]
  pub fn get(&self) -> *mut std::ffi::c_void { if let Process::Windows(ptr) = *self { ptr } else { ntapi::ntpsapi::ZwCurrentProcess as _ } }

  #[cfg(target_os = "linux")]
  pub fn get(self) -> i32 { if let Process::Unix(id) = self { id } else { 0 } }

  #[cfg(target_os = "macos")]
  pub fn get(self) -> i32 { if let Process::Unix(id) = self { id } else { 0 } }

  /// Numeric process id, on every platform.
  ///
  /// [`Process::get`] returns a `HANDLE` on Windows, so callers that need a
  /// real PID (`mm`'s Windows backend, `OpenProcess`, log output) use this
  /// instead of `get()`.
  #[cfg(target_os = "windows")]
  pub fn pid(&self) -> i32 {
    use windows::Win32::{Foundation::HANDLE, System::Threading::{GetCurrentProcessId, GetProcessId}};
    match *self {
      // `Unix(pid)` is the pid-only form used whenever no handle is held: the
      // placeholder `pm::procs` stores, or a target rebuilt from an attach pid.
      Process::Unix(pid) => pid,
      // `Windows(handle)` carries a real kernel handle (or null when unset).
      Process::Windows(ptr) => {
        if ptr.is_null() {
          0
        } else if ptr as isize == -1 {
          unsafe { GetCurrentProcessId() as i32 }
        } else {
          unsafe { GetProcessId(HANDLE(ptr)) as i32 }
        }
      }
    }
  }

  #[cfg(target_os = "linux")]
  pub fn pid(self) -> i32 { self.get() }

  #[cfg(target_os = "macos")]
  pub fn pid(self) -> i32 { self.get() }

  #[cfg(target_os = "windows")]
  pub fn is_null(&self) -> bool {
    match self {
      Process::Windows(ptr) => ptr.is_null(),
      Process::Unix(num) => *num == 0,
    }
  }

  #[cfg(target_os = "macos")]
  pub fn is_null(&self) -> bool {
    match self {
      Process::Unix(num) => *num == 0,
      Process::Windows(ptr) => ptr.is_null(),
    }
  }
}

use bitflags::bitflags;

bitflags! {
    /// Normalized, platform-agnostic page permission flags.
    /// These are derived from OS-specific protection bits at query time.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct PageFlags: u8 {
        const READ    = 0b0001;
        const WRITE   = 0b0010;
        const EXECUTE = 0b0100;
        const GUARD   = 0b1000;
    }
}

/// High-level permission categories derived from [`PageFlags`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PagePermission {
  /// Readable but not writable (e.g. `.text`, `.rodata`).
  ReadOnly,
  /// Readable and writable but not executable (e.g. `.data`, heap).
  ReadWrite,
  /// Readable, writable, and executable (JIT regions, self-modifying code).
  ReadWriteExecute,
  /// Executable only (rare; no read access on some platforms).
  Execute,
  /// No access, or guard page — scanning must not touch this.
  Unreadable,
}

impl Default for PagePermission {
  fn default() -> Self { PagePermission::ReadOnly }
}

impl PageFlags {
  /// Returns `true` when the region is safe to read during a scan.
  #[inline]
  pub fn is_readable(self) -> bool { self.contains(PageFlags::READ) && !self.contains(PageFlags::GUARD) }

  /// Collapse the raw flags into the coarse [`PagePermission`] category
  /// used by the scanner.
  pub fn permission(self) -> PagePermission {
    if !self.is_readable() {
      return PagePermission::Unreadable;
    }
    match (self.contains(PageFlags::WRITE), self.contains(PageFlags::EXECUTE)) {
      (false, false) => PagePermission::ReadOnly,
      (true, false) => PagePermission::ReadWrite,
      (true, true) => PagePermission::ReadWriteExecute,
      (false, true) => PagePermission::Execute,
    }
  }
}

/// Byte order used when converting between raw memory bytes and numeric values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize, parse_display::Display)]
pub enum Endian {
  /// Little-endian (least significant byte first). Native on virtually all
  /// supported hosts.
  #[default]
  #[display("LE")]
  Little,
  /// Big-endian (most significant byte first).
  #[display("BE")]
  Big,
}

impl Endian {
  /// The endianness of the host CPU.
  #[inline]
  pub fn machine() -> Self {
    if cfg!(target_endian = "little") { Endian::Little } else { Endian::Big }
  }

  /// Returns `true` when this is little-endian.
  #[inline]
  pub fn is_little(self) -> bool { matches!(self, Endian::Little) }
}

/// The universal operation mode controlling how black_box accesses a target
/// process.
///
/// Every read/write/breakpoint/watchpoint operation funnels through a single
/// "centric" dispatch that routes to External / Internal / Kernel based on this
/// mode. It is process-wide and persistent (stored in Muramasa's general
/// settings).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize, parse_display::Display, strum_macros::EnumIter, strum_macros::VariantNames)]
pub enum OperationMode {
  /// External / resident — reads via `process_vm_readv`/ptrace from outside.
  #[default]
  #[display("External")]
  External,
  /// Internal — reads/writes via the injected probe (in-target self-read over SHM).
  #[display("Internal")]
  Internal,
  /// Kernel — driver-backed access (not fully implemented yet).
  #[display("Kernel")]
  Kernel,
}

impl OperationMode {
  /// Return the display names of all variants, in declaration order.
  pub fn list() -> Vec<String> {
    use strum::VariantNames;
    Self::VARIANTS.iter().map(|s| s.to_string()).collect()
  }
}

/// How absolute addresses are rendered in disassembly / trace / log output.
///
/// * `Symbol` — nearest-symbol resolution via [`fmt_addr`].
/// * `Module` — module-relative (`moduleName+0xOFFSET`) for in-module addresses.
/// * `Raw` — plain `0xADDRESS`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, serde::Serialize, serde::Deserialize)]
pub enum AddrDisplay {
  /// Nearest symbol (exact symbol, then `symbolName+0xOFFSET`, then module fallback).
  #[default]
  Symbol,
  /// Module-relative `moduleName+0xOFFSET` for addresses inside a module.
  Module,
  /// Plain absolute `0xADDRESS`.
  Raw,
}

impl AddrDisplay {
  /// User-facing display names, in the same order as [`from_index`](Self::from_index).
  pub fn list() -> &'static [&'static str] { &["Symbol", "Module", "Raw Address"] }

  /// Recover a variant from a dropdown index (see [`list`](Self::list)).
  pub fn from_index(i: u32) -> Self {
    match i {
      0 => Self::Symbol,
      1 => Self::Module,
      _ => Self::Raw,
    }
  }

  /// The dropdown index for this variant (see [`list`](Self::list)).
  pub fn to_index(self) -> u32 {
    match self {
      Self::Symbol => 0,
      Self::Module => 1,
      Self::Raw => 2,
    }
  }
}

/// Resolve an address to a display string under the requested mode, with a
/// fallback mode applied when the requested mode cannot name the address.
///
/// `Raw` always yields `0xADDRESS`. `Module` yields `moduleName+0xOFFSET` when
/// the address falls inside a known module, otherwise the fallback. `Symbol`
/// yields the nearest symbol name/offset when one exists, otherwise the fallback.
///
/// `symbols` is the exact-name pool (may include user-defined variables).
/// `anchor_symbols` is the pool allowed to produce `name+0xOFFSET` — native and
/// script symbols only. User-defined variables never anchor, so a variable set
/// at an arbitrary address cannot turn every higher address into `var+0xNNN`;
/// it is only ever shown as its bare name at its own exact address.
pub fn resolve_addr_display(
  addr: u64,
  mode: AddrDisplay,
  modules: &[(String, u64, usize)],
  symbols: &[(String, u64)],
  anchor_symbols: &[(String, u64)],
  fallback: AddrDisplay,
) -> String {
  match mode {
    AddrDisplay::Raw => format!("{:#X}", addr),
    AddrDisplay::Module => {
      if let Some((name, base, _size)) = modules.iter().find(|(_, base, size)| addr >= *base && addr < *base + *size as u64) {
        return format!("{}+{:#X}", name, addr - base);
      }
      resolve_addr_display_fallback(addr, fallback, modules, symbols, anchor_symbols)
    }
    AddrDisplay::Symbol => {
      let s = fmt_addr(addr, symbols, anchor_symbols, modules);
      if s != format!("{:#X}", addr) {
        return s;
      }
      resolve_addr_display_fallback(addr, fallback, modules, symbols, anchor_symbols)
    }
  }
}

fn resolve_addr_display_fallback(
  addr: u64,
  fallback: AddrDisplay,
  modules: &[(String, u64, usize)],
  symbols: &[(String, u64)],
  anchor_symbols: &[(String, u64)],
) -> String {
  match fallback {
    AddrDisplay::Raw => format!("{:#X}", addr),
    AddrDisplay::Module => {
      if let Some((name, base, _size)) = modules.iter().find(|(_, base, size)| addr >= *base && addr < *base + *size as u64) {
        return format!("{}+{:#X}", name, addr - base);
      }
      format!("{:#X}", addr)
    }
    AddrDisplay::Symbol => fmt_addr(addr, symbols, anchor_symbols, modules),
  }
}

/// Per-byte change map for `a` versus a reference buffer `b` (typically the
/// just-read memory the instruction bytes were decoded from): byte `i` is
/// "changed" when it exists in both and differs. Bytes of `a` beyond `b` are
/// considered unchanged (matching the GUI row highlight semantics).
pub fn byte_changes(a: &[u8], b: &[u8]) -> Vec<bool> {
  a.iter()
    .enumerate()
    .map(|(i, &x)| i < b.len() && x != b[i])
    .collect()
}

/// Combine the native / user / script symbol lists into a single table for
/// address resolution. Script symbols at address `0` are placeholders and are
/// dropped so they never shadow a real address in nearest-symbol resolution.
pub fn combined_symbols(
  native: Vec<(String, u64)>,
  user: Vec<(String, u64)>,
  script: Vec<(String, u64)>,
) -> Vec<(String, u64)> {
  let mut s = native;
  s.extend(user);
  s.extend(script.into_iter().filter(|(_, a)| *a != 0));
  s
}

/// Convert a primitive numeric value to its raw byte representation in the
/// given byte order.
pub trait ToBytes {
  fn to_bytes(self, e: Endian) -> Vec<u8>;
}

/// Rebuild a primitive numeric value from its raw byte representation in the
/// given byte order. Out-of-range slices decode as zero.
pub trait FromBytes: Sized {
  fn from_bytes(v: &[u8], e: Endian) -> Self;
}

macro_rules! impl_byte_order {
  ($($ty:ty),*) => {
    $(
      impl ToBytes for $ty {
        fn to_bytes(self, e: Endian) -> Vec<u8> {
          if e.is_little() { self.to_le_bytes().to_vec() } else { self.to_be_bytes().to_vec() }
        }
      }
      impl FromBytes for $ty {
        fn from_bytes(v: &[u8], e: Endian) -> Self {
          let n = core::mem::size_of::<$ty>();
          let mut a = [0u8; core::mem::size_of::<$ty>()];
          if v.len() >= n {
            a.copy_from_slice(&v[..n]);
          }
          if e.is_little() { <$ty>::from_le_bytes(a) } else { <$ty>::from_be_bytes(a) }
        }
      }
    )*
  };
}
impl_byte_order!(u8, u16, u32, u64, u128, i8, i16, i32, i64, i128, f32, f64);

/// One scalar from user text: a plain literal first, then a maths expression.
///
/// The literal has to win because the expression evaluator splits on `-`, and
/// scientific notation carries one (`3.1e-44`).  The fallible form matters for
/// writes: bad text is an error the caller shows, not a panic.
fn scalar_from_text<T>(s: &str) -> Result<T, String>
where
  T: FromStr + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T> + PartialEq + Copy + std::fmt::Debug,
{
  let t = s.trim();
  match from_str::<T>(t) {
    Ok(v) => Ok(v),
    Err(literal) => eval_maths::<T>(t).map_err(|expr| format!("{literal}; {expr:?}")),
  }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, parse_display::Display, strum_macros::FromRepr)]
pub enum VType {
  #[display("8-bit")]
  Bit8 = 0x00,
  #[display("16-bit")]
  Bit16 = 0x01,
  #[display("32-bit")]
  #[default]
  Bit32 = 0x02,
  #[display("64-bit")]
  Bit64 = 0x03,
  #[display("128-bit")]
  Bit128 = 0x04,
  #[display("float 32-bit")]
  Float32 = 0x05,
  #[display("float 64-bit")]
  Float64 = 0x06,
  #[display("byte array")]
  ByteArray = 0x07,
  #[display("string")]
  Str = 0x08,
  #[display("script")]
  Script = 0x09,
  #[display("none")]
  None = 0x0A,
}

impl VType {
  /// returns all the available types in repr order (dropdown index == repr)
  pub fn list() -> Vec<String> {
    [
      VType::Bit8,
      VType::Bit16,
      VType::Bit32,
      VType::Bit64,
      VType::Bit128,
      VType::Float32,
      VType::Float64,
      VType::ByteArray,
      VType::Str,
      VType::Script,
      VType::None,
    ]
    .iter()
    .map(|v| v.to_string())
    .collect()
  }

  /// The value types a scan may use, in repr order.
  ///
  /// The single table behind the value-type dropdown and the scan capability
  /// masks, so a type the panel offers and a type the overlay offers cannot
  /// disagree.  `Script` and `None` are not scans; everything else is.
  pub const SCANABLE: &[VType] = &[VType::Bit8, VType::Bit16, VType::Bit32, VType::Bit64, VType::Bit128, VType::Float32, VType::Float64, VType::ByteArray, VType::Str];

  /// returns all the available types
  pub fn list_scanable() -> Vec<String> {
    Self::SCANABLE.iter().map(ToString::to_string).collect()
  }

  pub fn size(&self) -> usize {
    match self {
      VType::Bit8 => size_of::<u8>(),
      VType::Bit16 => size_of::<u16>(),
      VType::Bit32 => size_of::<u32>(),
      VType::Bit64 => size_of::<u64>(),
      VType::Bit128 => size_of::<u128>(),
      VType::Float32 => size_of::<f32>(),
      VType::Float64 => size_of::<f64>(),
      VType::ByteArray => 0,
      VType::Str => 0,
      VType::Script => 0,
      VType::None => 0,
    }
  }

  pub fn is_float(&self) -> bool { matches!(self, VType::Float32 | VType::Float64) }

  /// Whether this type scans as raw bytes rather than as a scalar.
  ///
  /// One owner for the pair every scan path asks about: a byte array and a
  /// string take a byte operand and only offer the change comparisons, so the
  /// host's models, the overlay's capability masks and the scan code all have to
  /// agree on exactly these two.
  pub fn is_byte_like(&self) -> bool { matches!(self, VType::ByteArray | VType::Str) }

  /// Convert a string value to its raw byte representation using the machine's
  /// native byte order.
  pub fn str_to_vec(&self, s: impl Into<String>) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    self.str_to_vec_e(s, Endian::machine())
  }

  /// Convert a string value to its raw byte representation using the given
  /// byte order.
  pub fn str_to_vec_e(&self, s: impl Into<String>, e: Endian) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let s = s.into();
    let v = match self {
      VType::Bit8 => scalar_from_text::<u8>(&s).map_err(|err| format!("{}{}{}{}", obfstr::obfstr!("Failed to convert "), s, obfstr::obfstr!(" to u8: "), err))?.to_bytes(e),
      VType::Bit16 => scalar_from_text::<u16>(&s).map_err(|err| format!("{}{}{}{}", obfstr::obfstr!("Failed to convert "), s, obfstr::obfstr!(" to u16: "), err))?.to_bytes(e),
      VType::Bit32 => scalar_from_text::<u32>(&s).map_err(|err| format!("{}{}{}{}", obfstr::obfstr!("Failed to convert "), s, obfstr::obfstr!(" to u32: "), err))?.to_bytes(e),
      VType::Bit64 => scalar_from_text::<u64>(&s).map_err(|err| format!("{}{}{}{}", obfstr::obfstr!("Failed to convert "), s, obfstr::obfstr!(" to u64: "), err))?.to_bytes(e),
      VType::Bit128 => scalar_from_text::<u128>(&s).map_err(|err| format!("{}{}{}{}", obfstr::obfstr!("Failed to convert "), s, obfstr::obfstr!(" to u128: "), err))?.to_bytes(e),
      VType::Float32 => scalar_from_text::<f32>(&s).map_err(|err| format!("{}{}{}{}", obfstr::obfstr!("Failed to convert "), s, obfstr::obfstr!(" to f32: "), err))?.to_bytes(e),
      VType::Float64 => scalar_from_text::<f64>(&s).map_err(|err| format!("{}{}{}{}", obfstr::obfstr!("Failed to convert "), s, obfstr::obfstr!(" to f64: "), err))?.to_bytes(e),
      VType::ByteArray | VType::Str => s.as_bytes().to_vec(),
      _ => return Err(format!("Unsupported value type {}", self).into()),
    };

    Ok(v)
  }

  /// Convert raw bytes to a display string using the machine's native byte
  /// order.
  pub fn vec_to_str(&self, v: &[u8]) -> Result<String, Box<dyn std::error::Error>> {
    self.vec_to_str_e(v, Endian::machine())
  }

  /// Convert raw bytes to a display string using the given byte order.
  pub fn vec_to_str_e(&self, v: &[u8], e: Endian) -> Result<String, Box<dyn std::error::Error>> {
    self.vec_to_str_impl(v, e, true)
  }

  /// Same as [`Self::vec_to_str`] but floats keep their full round-trip
  /// representation instead of the shortened display form.
  pub fn vec_to_str_exact(&self, v: &[u8]) -> Result<String, Box<dyn std::error::Error>> {
    self.vec_to_str_impl(v, Endian::machine(), false)
  }

  /// Same as [`Self::vec_to_str_e`] but floats keep their full round-trip
  /// representation instead of the shortened display form.
  pub fn vec_to_str_exact_e(&self, v: &[u8], e: Endian) -> Result<String, Box<dyn std::error::Error>> {
    self.vec_to_str_impl(v, e, false)
  }

  fn vec_to_str_impl(&self, v: &[u8], e: Endian, shorten: bool) -> Result<String, Box<dyn std::error::Error>> {
    if v.len() < self.size() && self != &VType::ByteArray && self != &VType::Str {
      return Err(format!("{}{}", obfstr::obfstr!("Vec size is smaller than desired VType size "), self).into());
    }

    let v = match self {
      VType::Bit8 => u8::from_bytes(v, e).to_string(),
      VType::Bit16 => u16::from_bytes(v, e).to_string(),
      VType::Bit32 => u32::from_bytes(v, e).to_string(),
      VType::Bit64 => u64::from_bytes(v, e).to_string(),
      VType::Bit128 => u128::from_bytes(v, e).to_string(),
      VType::Float32 => {
        let f = f32::from_bytes(v, e);
        if shorten { shorten_float(&f.to_string()) } else { exact_float(f, f.abs() as f64) }
      }
      VType::Float64 => {
        let f = f64::from_bytes(v, e);
        if shorten { shorten_float(&f.to_string()) } else { exact_float(f, f.abs()) }
      }
      VType::ByteArray | VType::Str => v.iter().map(|b| format!("{:02X}", b)).collect::<Vec<_>>().join(" "),
      _ => return Err(format!("Unsupported value type {}", self).into()),
    };

    Ok(v)
  }

  /// Format raw bytes as a display string according to this value type.
  ///
  /// Floats are shortened via [`shorten_float`]; errors return `"??"`.
  pub fn format_value(&self, bytes: &[u8]) -> String {
    self.vec_to_str(bytes).unwrap_or_else(|_| "??".into())
  }

  /// Same as [`Self::format_value`] but floats keep their exact round-trip
  /// representation.
  pub fn format_value_exact(&self, bytes: &[u8]) -> String {
    self.vec_to_str_exact(bytes).unwrap_or_else(|_| "??".into())
  }

  /// Format raw bytes as a display string using the given byte order.
  ///
  /// Floats are shortened via [`shorten_float`]; errors return `"??"`.
  pub fn format_value_e(&self, bytes: &[u8], e: Endian) -> String {
    self.vec_to_str_e(bytes, e).unwrap_or_else(|_| "??".into())
  }

  /// Same as [`vec_to_str`] but formats integer types as uppercase hex.
  pub fn vec_to_str_hex(&self, v: &[u8]) -> Result<String, Box<dyn std::error::Error>> {
    self.vec_to_str_hex_e(v, Endian::machine())
  }

  /// Same as [`vec_to_str_e`] but formats integer types as uppercase hex.
  pub fn vec_to_str_hex_e(&self, v: &[u8], e: Endian) -> Result<String, Box<dyn std::error::Error>> {
    if v.len() < self.size() && self != &VType::ByteArray && self != &VType::Str {
      return Err(format!("{}{}", obfstr::obfstr!("Vec size is smaller than desired VType size "), self).into());
    }
    let v = match self {
      VType::Bit8 => format!("{:02X}", u8::from_bytes(v, e)),
      VType::Bit16 => format!("{:04X}", u16::from_bytes(v, e)),
      VType::Bit32 => format!("{:08X}", u32::from_bytes(v, e)),
      VType::Bit64 => format!("{:016X}", u64::from_bytes(v, e)),
      VType::Bit128 => format!("{:032X}", u128::from_bytes(v, e)),
      VType::Float32 => format!("{:08X}", f32::from_bytes(v, e).to_bits()),
      VType::Float64 => format!("{:016X}", f64::from_bytes(v, e).to_bits()),
      VType::ByteArray | VType::Str => v.iter().map(|b| format!("{:02X}", b)).collect::<Vec<_>>().join(" "),
      _ => return Err(format!("Unsupported value type {}", self).into()),
    };
    Ok(v)
  }

  /// Like [`format_value`] but uses hex formatting for integer types.
  pub fn format_value_hex(&self, bytes: &[u8]) -> String {
    self.vec_to_str_hex(bytes).unwrap_or_else(|_| "??".into())
  }

  /// Like [`format_value_e`] but uses hex formatting for integer types.
  pub fn format_value_hex_e(&self, bytes: &[u8], e: Endian) -> String {
    self.vec_to_str_hex_e(bytes, e).unwrap_or_else(|_| "??".into())
  }
}

// Trait for types that can be constructed from a hex string.
pub trait FromStr: Sized {
  fn from_str(s: impl AsRef<str>) -> Result<Self, String>;
}

// Implement the trait for all standard integer types via a macro.
macro_rules! impl_from_str {
  ($($ty:ty),*) => {
    $(
      impl FromStr for $ty {
        fn from_str(s: impl AsRef<str>) -> Result<Self, String> { let s = s.as_ref(); if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) { <$ty>::from_str_radix(hex, 16).map_err(|e| e.to_string()) } else { s.parse::<$ty>().map_err(|e| e.to_string()) } }
      }
    )*
  };
}

impl_from_str!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize);

impl FromStr for f32 {
  fn from_str(s: impl AsRef<str>) -> Result<Self, String> { s.as_ref().parse::<f32>().map_err(|e| e.to_string()) }
}
impl FromStr for f64 {
  fn from_str(s: impl AsRef<str>) -> Result<Self, String> { s.as_ref().parse::<f64>().map_err(|e| e.to_string()) }
}

// The generic conversion function.
pub fn from_str<T: FromStr>(s: impl AsRef<str>) -> Result<T, String> { T::from_str(s.as_ref()) }

#[derive(Debug, PartialEq, Eq)]
pub enum EvalError {
  ParseError(String),
  InvalidExpression,
  DivisionByZero,
  UnknownSymbol(String),
  ReadError,
}

impl std::fmt::Display for EvalError {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    match self {
      EvalError::ParseError(e) => write!(f, "parse error: {}", e),
      EvalError::InvalidExpression => write!(f, "invalid expression"),
      EvalError::DivisionByZero => write!(f, "division by zero"),
      EvalError::UnknownSymbol(s) => write!(f, "unknown symbol '{}'", s),
      EvalError::ReadError => write!(f, "memory read error"),
    }
  }
}
impl std::error::Error for EvalError {}

impl From<String> for EvalError {
  fn from(e: String) -> Self { EvalError::ParseError(e) }
}

use std::{fmt::Debug, ops::{Add, Div, Mul, Sub}};

/// Evaluate a string containing basic math with +, -, *, /
pub fn eval_maths<T>(expr: impl AsRef<str>) -> Result<T, EvalError>
where
  T: FromStr + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T> + PartialEq + Copy + Debug,
{
  // Trim outer whitespace
  let expr = expr.as_ref().trim();
  if expr.is_empty() {
    return Err(EvalError::InvalidExpression);
  }

  // Helper to find the split point: operator with lowest precedence
  // We scan from right to left so that left-to-right associativity holds
  // for same precedence.
  let mut paren_count = 0;
  let mut best_op_pos = None;
  let mut best_prec = u8::MAX;

  // Precedence: +,- = 1; *,/ = 2
  let bytes = expr.as_bytes();
  for (i, &ch) in bytes.iter().enumerate() {
    match ch {
      b'(' => paren_count += 1,
      b')' => paren_count -= 1,
      b'+' | b'-' | b'*' | b'/' if paren_count == 0 => {
        let prec = match ch {
          b'+' | b'-' => 1,
          _ => 2,
        };
        // We want the **last** operator of the **lowest** precedence.
        // Because we scan from left to right, if we see an operator with
        // lower or equal precedence, we can update our choice.
        // For equal precedence, this keeps the rightmost one (correct associativity).
        if prec <= best_prec {
          best_prec = prec;
          best_op_pos = Some(i);
        }
      }
      _ => {}
    }
  }

  // If no operator found outside parentheses, check for parentheses
  if let Some(op_pos) = best_op_pos {
    let left = &expr[..op_pos].trim();
    let right = &expr[op_pos + 1..].trim();
    let left_val: T = eval_maths(left)?;
    let right_val: T = eval_maths(right)?;

    match bytes[op_pos] {
      b'+' => Ok(left_val + right_val),
      b'-' => Ok(left_val - right_val),
      b'*' => Ok(left_val * right_val),
      b'/' => {
        if right_val == T::from_str("0").unwrap() {
          // Using from_str_auto("0") ensures we have a zero of type T
          return Err(EvalError::DivisionByZero);
        }
        Ok(left_val / right_val)
      }
      _ => unreachable!(),
    }
  } else {
    // No operator -> must be a plain number or a parenthesized expression
    if expr.starts_with('(') && expr.ends_with(')') {
      // Remove outer parentheses and recurse
      let inner = &expr[1..expr.len() - 1].trim();
      eval_maths(inner)
    } else {
      // It should be a number (decimal or hex)
      let num = T::from_str(expr)?;
      Ok(num)
    }
  }
}

/// Evaluate a CE‑style expression with symbol resolution and `[...]` dereference.
///
/// * Plain numbers (`0x1234`, `1234`) → parsed directly.
/// * Symbolic names (`aob_player`, `newmem`) → looked up via `resolve_symbol`.
/// * Module names (`target.dll`) → looked up via `resolve_symbol`.
/// * Arithmetic (`sym + 0x100`, `base - 0x10`) → standard math.
/// * Dereference (`[sym]`, `[sym + 0x10]`) → evaluates inner expr, reads pointer.
/// * Nested dereference (`[[sym]]`) → supported via recursion.
///
/// `resolve_symbol(name)` returns `Some(addr)` for known symbol names.
/// `read_ptr(addr)` reads a pointer‑sized value at the given address.
/// `bitness` controls pointer size (4 or 8).
pub fn eval_expr(
  expr: &str,
  resolve_symbol: &dyn Fn(&str) -> Option<u64>,
  read_ptr: &dyn Fn(u64) -> Option<u64>,
  bitness: u32,
) -> Result<u64, EvalError> {
  let expr = expr.trim();
  if expr.is_empty() {
    return Err(EvalError::InvalidExpression);
  }

  // ── Handle [ ... ] dereference ──
  if expr.starts_with('[') {
    let inner = expr.strip_prefix('[').and_then(|s| s.strip_suffix(']')).ok_or(EvalError::InvalidExpression)?;
    let addr = eval_expr(inner, resolve_symbol, read_ptr, bitness)?;
    return read_ptr(addr).ok_or(EvalError::ReadError);
  }

  // ── Handle parenthesized sub-expressions ──
  if expr.starts_with('(') && expr.ends_with(')') {
    let inner = &expr[1..expr.len() - 1].trim();
    return eval_expr(inner, resolve_symbol, read_ptr, bitness);
  }

  // ── Find lowest-precedence operator outside brackets/parens ──
  let mut depth = 0i32;
  let mut best_op_pos = None;
  let mut best_prec = u8::MAX;
  let bytes = expr.as_bytes();
  for (i, &ch) in bytes.iter().enumerate() {
    match ch {
      b'[' | b'(' => depth += 1,
      b']' | b')' => depth -= 1,
      b'+' | b'-' | b'*' | b'/' if depth == 0 => {
        let prec = match ch { b'+' | b'-' => 1, _ => 2 };
        if prec <= best_prec { best_prec = prec; best_op_pos = Some(i); }
      }
      _ => {}
    }
  }

  if let Some(op_pos) = best_op_pos {
    let left = &expr[..op_pos].trim();
    let right = &expr[op_pos + 1..].trim();
    let left_val = eval_expr(left, resolve_symbol, read_ptr, bitness)?;
    let right_val = eval_expr(right, resolve_symbol, read_ptr, bitness)?;
    return match bytes[op_pos] {
      b'+' => Ok(left_val.wrapping_add(right_val)),
      b'-' => Ok(left_val.wrapping_sub(right_val)),
      b'*' => Ok(left_val.wrapping_mul(right_val)),
      b'/' => {
        if right_val == 0 { return Err(EvalError::DivisionByZero); }
        Ok(left_val / right_val)
      }
      _ => unreachable!(),
    };
  }

  // ── Leaf: try number (decimal or 0x-hex), bare hex, then symbol lookup ──
  if let Ok(n) = u64::from_str(expr) {
    return Ok(n);
  }
  if let Ok(n) = u64::from_str_radix(expr, 16) {
    return Ok(n);
  }
  resolve_symbol(expr).ok_or_else(|| EvalError::UnknownSymbol(expr.to_string()))
}

/// Resolve a name to an address. Tries exact symbol match first, then
/// case‑insensitive module name match.
///
/// * `symbols` — `(name, absolute_address)` pairs from the script host.
/// * `modules` — `(name, base_address, size)` triples from `ModuleInfo`.
pub fn resolve_name(
  name: &str,
  symbols: &[(String, u64)],
  modules: &[(String, u64, usize)],
) -> Option<u64> {
  let name = name.trim_matches(|c: char| c == '"' || c == '\'');
  if let Some((_, addr)) = symbols.iter().find(|(n, _)| n == name) {
    return Some(*addr);
  }
  if let Some((_, base, _)) = modules.iter().find(|(n, _, _)| n.eq_ignore_ascii_case(name)) {
    return Some(*base);
  }
  None
}

/// Evaluate a CE‑style expression with built‑in symbol + module resolution.
///
/// Combines [`resolve_name`] + [`eval_expr`] in a single call.
/// Returns `0` when the expression cannot be resolved.
pub fn resolve_expr(
  expr: &str,
  symbols: &[(String, u64)],
  modules: &[(String, u64, usize)],
  read_ptr: &dyn Fn(u64) -> Option<u64>,
  bitness: u32,
) -> u64 {
  let resolve = |name: &str| resolve_name(name, symbols, modules);
  eval_expr(expr, &resolve, read_ptr, bitness).unwrap_or(0)
}

/// Format an address as a human‑readable string with symbol / module fallback.
///
/// Resolution order:
/// 1. Exact symbol match → symbol name.
/// 2. Nearest symbol ≤ addr → `"symbolName+0xOFFSET"`.
/// 3. Module containing addr → `"moduleName+0xOFFSET"`.
/// 4. Fallback → `"0xADDRESS"`.
/// Maximum distance (in bytes) an address may sit above an anchor symbol for
/// the `symbolName+0xOFFSET` form to be used. Beyond this the address falls back
/// to module-relative / raw display — a lone symbol must not rebrand every
/// higher address as `sym+0x7ff...`.
pub const SYMBOL_ANCHOR_SPAN: u64 = 0x100000; // 1 MiB

/// Format an absolute address for display.
///
/// Resolution order: exact symbol match (from `symbols`, which may include user
/// variables) → nearest anchor symbol at-or-below within [`SYMBOL_ANCHOR_SPAN`]
/// (from `anchor_symbols` only, so user variables never produce `var+0xOFFSET`)
/// → containing module → bare `0xADDRESS`.
pub fn fmt_addr(
  addr: u64,
  symbols: &[(String, u64)],
  anchor_symbols: &[(String, u64)],
  modules: &[(String, u64, usize)],
) -> String {
  if let Some((name, _)) = symbols.iter().find(|(_, a)| *a == addr) {
    return name.clone();
  }
  if let Some((name, sym_addr)) = anchor_symbols
    .iter()
    .filter(|(_, a)| *a <= addr && addr - *a <= SYMBOL_ANCHOR_SPAN)
    .max_by_key(|(_, a)| *a)
  {
    let offset = addr - sym_addr;
    if offset == 0 {
      return name.clone();
    }
    return format!("{}+{:#X}", name, offset);
  }
  if let Some((name, base, _size)) = modules
    .iter()
    .find(|(_, base, size)| addr >= *base && addr < *base + *size as u64)
  {
    return format!("{}+{:#X}", name, addr - base);
  }
  format!("{:#X}", addr)
}

#[cfg(test)]
mod addr_display_tests {
    use super::*;

    #[test]
    fn user_variable_shows_only_at_exact_address() {
        // User variables are in the exact-name pool but NOT in the anchor pool:
        // their own address shows the variable name, everything else is
        // unaffected (raw, since there is no module/symbol to resolve to).
        let syms = vec![("money".to_string(), 0x1000u64)];
        let anchor: Vec<(String, u64)> = Vec::new();
        assert_eq!(fmt_addr(0x1000, &syms, &anchor, &[]), "money");
        assert_eq!(fmt_addr(0x1032, &syms, &anchor, &[]), format!("{:#X}", 0x1032));
        assert_eq!(fmt_addr(0x1_FFFF_0000, &syms, &anchor, &[]), format!("{:#X}", 0x1_FFFF_0000u64));
    }

    #[test]
    fn nearest_anchor_symbol_within_span_wins() {
        // Native/script symbols still anchor over the whole span.
        let syms = vec![("func".to_string(), 0x4000u64)];
        let anchor = syms.clone();
        assert_eq!(fmt_addr(0x4050, &syms, &anchor, &[]), "func+0x50");
        assert_eq!(fmt_addr(0x4000, &syms, &anchor, &[]), "func");
        let far = 0x4000 + SYMBOL_ANCHOR_SPAN + 1;
        assert_eq!(fmt_addr(far, &syms, &anchor, &[]), format!("{:#X}", far));
    }

    #[test]
    fn user_variable_does_not_hijack_a_native_anchor() {
        // Even a far user variable never becomes the nearest anchor when a
        // native symbol is within span.
        let syms = vec![
            ("money".to_string(), 0x1000u64),
            ("func".to_string(), 0x4000u64),
        ];
        let anchor = vec![("func".to_string(), 0x4000u64)];
        assert_eq!(fmt_addr(0x4050, &syms, &anchor, &[]), "func+0x50");
    }

    #[test]
    fn module_fallback_beyond_anchor_span() {
        // Beyond the anchor span but inside a module -> module+offset.
        let syms = vec![("func".to_string(), 0x4000u64)];
        let anchor = syms.clone();
        let mods = vec![("target.exe".to_string(), 0x4000u64, 0x400000usize)];
        let far = 0x4000 + SYMBOL_ANCHOR_SPAN + 0x100;
        assert_eq!(fmt_addr(far, &syms, &anchor, &mods), format!("target.exe+{:#X}", far - 0x4000));
    }
}

/// Return the pointer size (in bytes) for the given process bitness.
///
/// Returns `4` for 32‑bit, `8` for any other value (assumed 64‑bit).
pub fn pointer_size(bitness: u32) -> usize {
  match bitness {
    32 => 4,
    _ => 8,
  }
}

/// Read a pointer‑sized value from a byte slice, respecting process bitness.
///
/// * 32‑bit: reads 4 bytes as `u32`, then zero‑extends to `u64`
/// * 64‑bit: reads 8 bytes as `u64`
pub fn bytes_to_ptr(bytes: &[u8], bitness: u32) -> u64 {
  match bitness {
    32 => u64::from(u32::from_le_bytes(bytes[..4].try_into().unwrap_or([0u8; 4]))),
    _ => u64::from_le_bytes(bytes[..8].try_into().unwrap_or([0u8; 8])),
  }
}

/// Shorten a float value string for display.
///
/// * Zero → `"0"`
/// * Subnormal / infinity / NaN → `"{:.6e}"`
/// * Values in `[1e-4, 1e10)` → fixed‑point with up to 6 digits, trailing zeros trimmed
/// * Everything else → scientific notation with 6 digits
pub fn shorten_float(s: &str) -> String {
  if let Ok(v) = s.parse::<f64>() {
    let abs = v.abs();
    if abs == 0.0 {
      return "0".to_string();
    }
    if !abs.is_normal() {
      return format!("{:.6e}", v);
    }
    if abs >= 1e-4 && abs < 1e10 {
      let s = format!("{:.6}", v);
      if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
      } else {
        s
      }
    } else {
      format!("{:.6e}", v)
    }
  } else {
    s.to_string()
  }
}

// ── Generic format conversion helpers ──────────────────────────────────

/// The exact, shortest round-trip text for a float.
///
/// Values the display would render in scientific notation keep that shape, so
/// a copied value looks like `3.1e-44` rather than a screen-wide expansion.
/// Parsing the result yields the same bits in the stored type.
fn exact_float<T: std::fmt::Display + std::fmt::LowerExp>(v: T, abs: f64) -> String {
  if abs == 0.0 {
    "0".to_string()
  } else if abs.is_finite() && abs >= 1e-4 && abs < 1e10 {
    v.to_string()
  } else {
    format!("{v:e}")
  }
}

#[cfg(test)]
mod exact_format_tests {
  use super::*;

  #[test]
  fn exact_floats_round_trip_the_stored_value() {
    let bits = 3.1e-44f32.to_ne_bytes();
    assert_eq!(VType::Float32.format_value(&bits), "3.100000e-44");
    assert_eq!(VType::Float32.format_value_exact(&bits), "3.1e-44");
    assert_eq!(VType::Float32.vec_to_str_exact(&bits).unwrap().parse::<f32>().unwrap(), 3.1e-44f32);

    let bits = 1.2345678901234567f64.to_ne_bytes();
    assert_eq!(VType::Float64.format_value_exact(&bits), "1.2345678901234567");
  }

  #[test]
  fn exact_integers_and_hex_match_the_display_form() {
    let bits = 123456789u32.to_ne_bytes();
    assert_eq!(VType::Bit32.format_value_exact(&bits), VType::Bit32.format_value(&bits));
    assert_eq!(VType::Float32.format_value_exact(&1.0f32.to_ne_bytes()), "1");
  }

  /// The exact text a copy writes has to be readable back by the same type, so
  /// scientific notation is accepted as a plain literal rather than being cut
  /// apart by the expression evaluator.
  #[test]
  fn exact_float_text_reads_back_through_str_to_vec() {
    let bits = 3.1e-44f32.to_ne_bytes();
    let text = VType::Float32.format_value_exact(&bits);
    assert_eq!(VType::Float32.str_to_vec(&text).unwrap(), bits);
    assert_eq!(VType::Float32.str_to_vec("3.1e-44").unwrap(), bits);
    for text in ["-0.0", "1e10", "1.5", "1/4"] {
      let bytes = VType::Float32.str_to_vec(text).unwrap();
      assert_eq!(bytes.len(), 4, "{text}");
    }
    assert_eq!(VType::Bit32.str_to_vec("0x10").unwrap(), 16u32.to_ne_bytes());
    assert_eq!(VType::Float64.str_to_vec("2.5e-300").unwrap().len(), 8);
    // Bad text is an error, not a panic.
    assert!(VType::Float32.str_to_vec("nonsense").is_err());
    assert!(VType::Bit32.str_to_vec("nonsense").is_err());
  }
}

/// Interpret little-endian bytes as a `u128` (pads with zeroes on the right).
pub fn bytes_to_u128(bytes: &[u8]) -> u128 {
  let mut arr = [0u8; 16];
  let n = bytes.len().min(16);
  arr[..n].copy_from_slice(&bytes[..n]);
  u128::from_le_bytes(arr)
}

/// Convert a `u128` to a byte vector of exactly `n` bytes (little-endian).
pub fn u128_to_bytes(val: u128, n: usize) -> Vec<u8> {
  let arr = val.to_le_bytes();
  arr[..n.min(16)].to_vec()
}

/// Parse a decimal, hex (`0x`/`0X`), or binary (`0b`/`0B`) string to a `u128`.
pub fn parse_numeric(s: &str) -> Option<u128> {
  let s = s.trim();
  if s.is_empty() {
    return None;
  }
  if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
    u128::from_str_radix(h, 16).ok()
  } else if s.starts_with("0b") || s.starts_with("0B") {
    let bin = &s[2..];
    let mut val: u128 = 0;
    for c in bin.chars() {
      match c {
        '0' => val = val.wrapping_shl(1),
        '1' => val = (val.wrapping_shl(1)) | 1,
        _ => return None,
      }
    }
    Some(val)
  } else {
    s.parse::<u128>().ok()
  }
}

/// Format raw bytes as a hex string, MSB first, uppercase, colon‑separated.
///
/// Example: `&[0xAB, 0xCD]` → `"CD AB"`
pub fn format_hex(bytes: &[u8]) -> String {
  bytes.iter()
    .rev()
    .map(|b| format!("{:02X}", b))
    .collect::<Vec<_>>()
    .join(" ")
}

/// Format raw bytes as a binary string, MSB first, space‑separated groups of 8.
///
/// Example: `&[0xAB]` → `"10101011"`
pub fn format_binary(bytes: &[u8]) -> String {
  bytes.iter()
    .rev()
    .map(|b| format!("{:08b}", b))
    .collect::<Vec<_>>()
    .join(" ")
}

// ── Type system (mirrors CE's TVariableType + TdisplayMethod) ──────

/// Display format categories for the type selection menu.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeCategory { Decimal, Hex, Float, String }

/// How a value cell is displayed. One of these per row/field.
///
/// Organized by display format (Decimal / Hex / Float / String) so the
/// context menu can present them as nested submenus. Auto-detection
/// picks the most likely initial type; the user can override via
/// right-click on the type area.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
  // Decimal Unsigned
  DecU8, DecU16, DecU32, DecU64, DecU128,
  // Decimal Signed
  DecI8, DecI16, DecI32, DecI64, DecI128,
  // Hex
  Hex8, Hex16, Hex32, Hex64, Hex128,
  // Float
  F32, F64,
  // String
  StrUtf8, StrUtf16, StrUtf16BE,
  // Pointer
  Pointer,
}

impl ValueType {
  pub fn category(self) -> TypeCategory {
    match self {
      Self::DecU8 | Self::DecU16 | Self::DecU32 | Self::DecU64 | Self::DecU128
      | Self::DecI8 | Self::DecI16 | Self::DecI32 | Self::DecI64 | Self::DecI128 => TypeCategory::Decimal,
      Self::Hex8 | Self::Hex16 | Self::Hex32 | Self::Hex64 | Self::Hex128 => TypeCategory::Hex,
      Self::F32 | Self::F64 => TypeCategory::Float,
      Self::StrUtf8 | Self::StrUtf16 | Self::StrUtf16BE => TypeCategory::String,
      Self::Pointer => TypeCategory::Hex,
    }
  }

  pub fn byte_count(self) -> usize {
    match self {
      Self::DecU8 | Self::DecI8 | Self::Hex8 => 1,
      Self::DecU16 | Self::DecI16 | Self::Hex16 | Self::StrUtf16 | Self::StrUtf16BE => 2,
      Self::DecU32 | Self::DecI32 | Self::Hex32 | Self::F32 => 4,
      Self::DecU64 | Self::DecI64 | Self::Hex64 | Self::F64 | Self::Pointer => 8,
      Self::DecU128 | Self::DecI128 | Self::Hex128 => 16,
      Self::StrUtf8 => 32,
    }
  }

  pub fn is_string(self) -> bool {
    matches!(self, Self::StrUtf8 | Self::StrUtf16 | Self::StrUtf16BE)
  }

  /// Stride used for display: strings use a fixed display width, others use
  /// their native byte count.
  pub fn stride_for_display(self) -> usize {
    if self.is_string() { 32 } else { self.byte_count() }
  }

  pub fn from_index(i: usize) -> Self {
    match i {
      0 => Self::DecU8, 1 => Self::DecU16, 2 => Self::DecU32, 3 => Self::DecU64, 4 => Self::DecU128,
      5 => Self::DecI8, 6 => Self::DecI16, 7 => Self::DecI32, 8 => Self::DecI64, 9 => Self::DecI128,
      10 => Self::Hex8, 11 => Self::Hex16, 12 => Self::Hex32, 13 => Self::Hex64, 14 => Self::Hex128,
      15 => Self::F32, 16 => Self::F64,
      17 => Self::StrUtf8, 18 => Self::StrUtf16, 19 => Self::StrUtf16BE,
      20 => Self::Pointer,
      _ => Self::DecU32,
    }
  }

  pub fn to_index(self) -> usize { self as usize }

  /// Short name for display in the type area of each row.
  pub fn name(self) -> &'static str {
    match self {
      Self::DecU8 => "DecU8", Self::DecU16 => "DecU16", Self::DecU32 => "DecU32",
      Self::DecU64 => "DecU64", Self::DecU128 => "DecU128",
      Self::DecI8 => "DecI8", Self::DecI16 => "DecI16", Self::DecI32 => "DecI32",
      Self::DecI64 => "DecI64", Self::DecI128 => "DecI128",
      Self::Hex8 => "Hex8", Self::Hex16 => "Hex16", Self::Hex32 => "Hex32",
      Self::Hex64 => "Hex64", Self::Hex128 => "Hex128",
      Self::F32 => "F32", Self::F64 => "F64",
      Self::StrUtf8 => "UTF-8", Self::StrUtf16 => "UTF-16", Self::StrUtf16BE => "UTF-16BE",
      Self::Pointer => "Pointer",
    }
  }

  /// Label shown in the context menu submenu (with size description).
  pub fn menu_label(self) -> &'static str {
    match self {
      Self::DecU8 => "8-bit Unsigned", Self::DecU16 => "16-bit Unsigned",
      Self::DecU32 => "32-bit Unsigned", Self::DecU64 => "64-bit Unsigned",
      Self::DecU128 => "128-bit Unsigned",
      Self::DecI8 => "8-bit Signed", Self::DecI16 => "16-bit Signed",
      Self::DecI32 => "32-bit Signed", Self::DecI64 => "64-bit Signed",
      Self::DecI128 => "128-bit Signed",
      Self::Hex8 => "8-bit", Self::Hex16 => "16-bit",
      Self::Hex32 => "32-bit", Self::Hex64 => "64-bit",
      Self::Hex128 => "128-bit",
      Self::F32 => "32-bit", Self::F64 => "64-bit",
      Self::StrUtf8 => "UTF-8", Self::StrUtf16 => "UTF-16", Self::StrUtf16BE => "UTF-16BE",
      Self::Pointer => "Pointer",
    }
  }

  /// Unique action name for the context menu (no spaces, safe for GAction).
  pub fn action_name(self) -> &'static str {
    match self {
      Self::DecU8 => "dec-u8", Self::DecU16 => "dec-u16", Self::DecU32 => "dec-u32",
      Self::DecU64 => "dec-u64", Self::DecU128 => "dec-u128",
      Self::DecI8 => "dec-i8", Self::DecI16 => "dec-i16", Self::DecI32 => "dec-i32",
      Self::DecI64 => "dec-i64", Self::DecI128 => "dec-i128",
      Self::Hex8 => "hex-8", Self::Hex16 => "hex-16", Self::Hex32 => "hex-32",
      Self::Hex64 => "hex-64", Self::Hex128 => "hex-128",
      Self::F32 => "f32", Self::F64 => "f64",
      Self::StrUtf8 => "str-utf8", Self::StrUtf16 => "str-utf16", Self::StrUtf16BE => "str-utf16be",
      Self::Pointer => "pointer",
    }
  }

  /// All types in index order (matches `from_index` / `to_index`).
  pub fn all() -> &'static [ValueType] {
    &[
      Self::DecU8, Self::DecU16, Self::DecU32, Self::DecU64, Self::DecU128,
      Self::DecI8, Self::DecI16, Self::DecI32, Self::DecI64, Self::DecI128,
      Self::Hex8, Self::Hex16, Self::Hex32, Self::Hex64, Self::Hex128,
      Self::F32, Self::F64,
      Self::StrUtf8, Self::StrUtf16, Self::StrUtf16BE,
      Self::Pointer,
    ]
  }

  /// All types belonging to a given category, in menu order.
  pub fn for_category(cat: TypeCategory) -> &'static [ValueType] {
    match cat {
      TypeCategory::Decimal => &[
        Self::DecU8, Self::DecU16, Self::DecU32, Self::DecU64, Self::DecU128,
        Self::DecI8, Self::DecI16, Self::DecI32, Self::DecI64, Self::DecI128,
      ],
      TypeCategory::Hex => &[
        Self::Hex8, Self::Hex16, Self::Hex32, Self::Hex64, Self::Hex128,
      ],
      TypeCategory::Float => &[Self::F32, Self::F64],
      TypeCategory::String => &[Self::StrUtf8, Self::StrUtf16, Self::StrUtf16BE],
    }
  }

  pub fn format_bytes(self, bytes: &[u8], bitness: u32) -> String {
    match self {
      Self::StrUtf8 => {
        let s: String = bytes.iter().take(32).map(|&b| {
          if b >= 0x20 && b < 0x7F { (b as char).to_string() } else { format!("\\x{:02X}", b) }
        }).collect();
        format!("\"{}\"", s)
      }
      Self::StrUtf16 => {
        let chunks: Vec<u16> = bytes.chunks_exact(2).take(16).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let s: String = chunks.iter().flat_map(|&u| char::from_u32(u as u32)).collect();
        let escaped: String = s.chars().map(|c| {
          if c.is_control() { format!("\\x{:04X}", c as u32) } else { c.to_string() }
        }).collect();
        format!("\"{}\"", escaped)
      }
      Self::StrUtf16BE => {
        let chunks: Vec<u16> = bytes.chunks_exact(2).take(16).map(|c| u16::from_be_bytes([c[0], c[1]])).collect();
        let s: String = chunks.iter().flat_map(|&u| char::from_u32(u as u32)).collect();
        let escaped: String = s.chars().map(|c| {
          if c.is_control() { format!("\\x{:04X}", c as u32) } else { c.to_string() }
        }).collect();
        format!("\"{}\"", escaped)
      }
      _ if bytes.len() < self.byte_count() => "?".into(),
      Self::DecU8 => format!("{}", bytes[0]),
      Self::DecU16 => format!("{}", u16::from_le_bytes(bytes[..2].try_into().unwrap())),
      Self::DecU32 => format!("{}", u32::from_le_bytes(bytes[..4].try_into().unwrap())),
      Self::DecU64 => format!("{}", u64::from_le_bytes(bytes[..8].try_into().unwrap())),
      Self::DecU128 => {
        let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let val = (hi as u128) << 64 | lo as u128;
        format!("{}", val)
      }
      Self::DecI8 => format!("{}", bytes[0] as i8),
      Self::DecI16 => format!("{}", i16::from_le_bytes(bytes[..2].try_into().unwrap())),
      Self::DecI32 => format!("{}", i32::from_le_bytes(bytes[..4].try_into().unwrap())),
      Self::DecI64 => format!("{}", i64::from_le_bytes(bytes[..8].try_into().unwrap())),
      Self::DecI128 => {
        let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let val = ((hi as i128) << 64) | (lo as i128);
        format!("{}", val)
      }
      Self::Hex8 => format!("0x{:02X}", bytes[0]),
      Self::Hex16 => format!("0x{:04X}", u16::from_le_bytes(bytes[..2].try_into().unwrap())),
      Self::Hex32 => format!("0x{:08X}", u32::from_le_bytes(bytes[..4].try_into().unwrap())),
      Self::Hex64 => format!("0x{:016X}", u64::from_le_bytes(bytes[..8].try_into().unwrap())),
      Self::Hex128 => {
        let lo = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        let hi = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        format!("0x{:016X}{:016X}", hi, lo)
      }
      Self::F32 => format!("{:.6}", f32::from_le_bytes(bytes[..4].try_into().unwrap())),
      Self::F64 => format!("{:.10}", f64::from_le_bytes(bytes[..8].try_into().unwrap())),
      Self::Pointer => {
        if bitness == 32 {
          format!("0x{:08X}", u32::from_le_bytes(bytes[..4].try_into().unwrap()))
        } else {
          format!("0x{:016X}", u64::from_le_bytes(bytes[..8].try_into().unwrap()))
        }
      }
    }
  }

  /// Parse a user-typed string into raw bytes for this type.
  pub fn parse_from_str(self, text: &str, bitness: u32) -> Option<Vec<u8>> {
    match self {
      Self::StrUtf8 => {
        let text = text.trim().trim_matches('"');
        Some(text.as_bytes().to_vec())
      }
      Self::StrUtf16 => {
        let text = text.trim().trim_matches('"');
        let mut out = Vec::new();
        for c in text.chars() {
          out.extend_from_slice(&(c as u16).to_le_bytes());
        }
        Some(out)
      }
      Self::StrUtf16BE => {
        let text = text.trim().trim_matches('"');
        let mut out = Vec::new();
        for c in text.chars() {
          out.extend_from_slice(&(c as u16).to_be_bytes());
        }
        Some(out)
      }
      _ => {
        let text = text.trim();
        let text = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")).unwrap_or(text);
        match self {
          Self::DecU8 | Self::Hex8 => u8::from_str_radix(text, if matches!(self, Self::Hex8) { 16 } else { 10 })
            .ok().map(|v| vec![v]),
          Self::DecU16 | Self::Hex16 => u16::from_str_radix(text, if matches!(self, Self::Hex16) { 16 } else { 10 })
            .ok().map(|v| v.to_le_bytes().to_vec()),
          Self::DecU32 | Self::Hex32 => u32::from_str_radix(text, if matches!(self, Self::Hex32) { 16 } else { 10 })
            .ok().map(|v| v.to_le_bytes().to_vec()),
          Self::DecU64 | Self::Hex64 => u64::from_str_radix(text, if matches!(self, Self::Hex64) { 16 } else { 10 })
            .ok().map(|v| v.to_le_bytes().to_vec()),
          Self::DecU128 | Self::Hex128 => u128::from_str_radix(text, if matches!(self, Self::Hex128) { 16 } else { 10 })
            .ok().map(|v| {
              let mut out = vec![0u8; 16];
              out[..8].copy_from_slice(&(v as u64).to_le_bytes());
              out[8..16].copy_from_slice(&((v >> 64) as u64).to_le_bytes());
              out
            }),
          Self::DecI8 => text.parse::<i8>().ok().map(|v| vec![v as u8]),
          Self::DecI16 => text.parse::<i16>().ok().map(|v| v.to_le_bytes().to_vec()),
          Self::DecI32 => text.parse::<i32>().ok().map(|v| v.to_le_bytes().to_vec()),
          Self::DecI64 => text.parse::<i64>().ok().map(|v| v.to_le_bytes().to_vec()),
          Self::DecI128 => text.parse::<i128>().ok().map(|v| {
            let mut out = vec![0u8; 16];
            out[..8].copy_from_slice(&(v as u64).to_le_bytes());
            out[8..16].copy_from_slice(&((v >> 64) as u64).to_le_bytes());
            out
          }),
          Self::F32 => text.parse::<f32>().ok().map(|v| v.to_le_bytes().to_vec()),
          Self::F64 => text.parse::<f64>().ok().map(|v| v.to_le_bytes().to_vec()),
          Self::Pointer => {
            if bitness == 32 {
              u32::from_str_radix(text, 16).ok().map(|v| v.to_le_bytes().to_vec())
            } else {
              u64::from_str_radix(text, 16).ok().map(|v| v.to_le_bytes().to_vec())
            }
          }
          Self::StrUtf8 | Self::StrUtf16 | Self::StrUtf16BE => unreachable!(),
        }
      }
    }
  }
}

/// Heuristic type detection on a small byte slice.
///
/// Walks a priority chain inspired by CE's `FindTypeOfData`:
/// ASCII string → Unicode string → Float → Double → Pointer candidate → DecU32.
///
/// `bitness` is 32 or 64 and is only used for pointer range checks.
pub fn detect_type(bytes: &[u8], bitness: u32) -> ValueType {
  if bytes.is_empty() {
    return ValueType::DecU32;
  }

  // 1. ASCII string: first 4+ bytes all in printable ASCII range
  if bytes.len() >= 4 {
    let is_ascii = bytes[..4].iter().all(|&b| b >= 0x20 && b < 0x7F);
    if is_ascii {
      // Check unicode pattern: ASCII + 0x00 alternating
      if bytes.len() >= 8 {
        let is_unicode = bytes[..8].iter().enumerate().all(|(i, &b)| {
          if i % 2 == 0 { b >= 0x20 && b < 0x7F } else { b == 0 }
        });
        if is_unicode {
          return ValueType::StrUtf16;
        }
      }
      let printable_count = bytes.iter().take(32).take_while(|&&b| b >= 0x20 && b < 0x7F).count();
      if printable_count >= 2 {
        return ValueType::StrUtf8;
      }
    }
  }

  // 2. Float check (4 bytes)
  if bytes.len() >= 4 {
    let v = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    if v.is_finite() && v != 0.0 && v.abs() > 0.0001 && v.abs() < 100_000.0 {
      let s = format!("{:.6}", v);
      if s.contains('.') && !s.contains('e') && !s.contains('E') {
        return ValueType::F32;
      }
    }
  }

  // 3. Double check (8 bytes)
  if bytes.len() >= 8 {
    let v = f64::from_le_bytes(bytes[..8].try_into().unwrap());
    if v.is_finite() && v != 0.0 && v.abs() > 0.0001 && v.abs() < 100_000.0 {
      let s = format!("{:.10}", v);
      if s.contains('.') && !s.contains('e') && !s.contains('E') {
        if bytes.len() >= 8 {
          let f4 = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
          if f4.is_finite() && f4 != 0.0 && f4.abs() > 0.0001 && f4.abs() < 100_000.0 {
            let s4 = format!("{:.6}", f4);
            if s4.contains('.') && !s4.contains('e') && !s4.contains('E') {
              return ValueType::F32;
            }
          }
        }
        return ValueType::F64;
      }
    }
  }

  // 4. Pointer candidate: aligned, non-zero, in user-space range
  if bitness == 64 && bytes.len() >= 8 {
    let val = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    if val != 0 && val % 8 == 0 && val >= 0x10000 && val < 0x7FFFFFFFFFFF {
      return ValueType::Pointer;
    }
  } else if bitness == 32 && bytes.len() >= 4 {
    let val = u32::from_le_bytes(bytes[..4].try_into().unwrap());
    if val != 0 && val % 4 == 0 && val >= 0x10000 && val < 0x7FFFFFFF {
      return ValueType::Pointer;
    }
  }

  // 5. Default: DecU32
  ValueType::DecU32
}

// ── Structure compare data model ──────────────────────────────────

/// One field/row in the structure layout.
///
/// Offsets are fixed at generation time — manually changing a row's
/// `type_val` does **not** shift subsequent offsets.
#[derive(Clone, Debug)]
pub struct StructField {
  pub offset: usize,
  pub type_val: ValueType,
}

/// One memory column in a structure comparison.
///
/// Each column holds its base address, fetched bytes, and group membership.
/// Within a group the first (lowest index) column is the diff reference.
#[derive(Clone, Debug)]
pub struct StructColumn {
  pub address: u64,
  pub bytes: Vec<u8>,
  pub group: u32,
  pub paused: bool,
  pub failed: bool,
}

impl StructColumn {
  pub fn new(address: u64, byte_count: usize) -> Self {
    Self { address, bytes: vec![0u8; byte_count], group: 0, paused: false, failed: false }
  }

  pub fn byte_count(&self) -> usize { self.bytes.len() }
}

/// Compute the layout (field list) from raw bytes using auto type detection.
///
/// Walks through `bytes` with variable strides based on detected types.
/// Returns the field list and a list of byte-offsets that were detected
/// as pointer candidates (useful for follow-up pointer validation).
pub fn detect_layout(bytes: &[u8], bitness: u32) -> (Vec<StructField>, Vec<usize>) {
  let mut fields = Vec::new();
  let mut ptr_offsets = Vec::new();
  let mut offset = 0;
  while offset < bytes.len() {
    let sample = if offset + 8 <= bytes.len() { &bytes[offset..offset + 8] } else { &bytes[offset..] };
    let vt = detect_type(sample, bitness);
    if matches!(vt, ValueType::Pointer) {
      ptr_offsets.push(offset);
    }
    let stride = vt.stride_for_display();
    fields.push(StructField { offset, type_val: vt });
    offset += stride;
  }
  (fields, ptr_offsets)
}
