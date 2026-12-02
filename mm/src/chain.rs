//! Pointer-chain resolution: the one place a `base + [offsets]` path is turned
//! into a live address.
//!
//! Everything that displays or evaluates a pointer path goes through here —
//! pointer-scan results, entry lists, the assistant's tools and (via
//! them) `script::address` — so a chain can never mean two different things in
//! two windows.

use common::Process;

/// Read one pointer of `width` bytes (4 for i386 targets, 8 for x86_64).
pub fn read_ptr_w(proc: &Process, address: u64, width: u8) -> Result<u64, Box<dyn std::error::Error>> {
  match width {
    4 => Ok(crate::read_u32(proc, address as usize)? as u64),
    8 => crate::read_u64(proc, address as usize),
    other => Err(format!("unsupported pointer width {other}").into()),
  }
}

/// Resolve `[[[base] + o0] + o1] … + oN`.
///
/// The base is the *address of a static pointer slot*: it is dereferenced
/// first, exactly as `[module+offset]` reads in a pointer row.  The last offset
/// is not dereferenced — it lands on the data.
pub fn resolve_path(proc: &Process, base: u64, offsets: &[i32], width: u8) -> Result<u64, Box<dyn std::error::Error>> {
  resolve_path_reason(proc, base, offsets, width).map_err(Into::into)
}

/// Resolve a path while preserving why a read or dereference failed.
pub fn resolve_path_reason(proc: &Process, base: u64, offsets: &[i32], width: u8) -> Result<u64, String> {
  resolve_path_from(base, offsets, width, |slot, width| {
    read_ptr_w(proc, slot, width).map_err(|e| e.to_string())
  })
}

fn resolve_path_from<F>(base: u64, offsets: &[i32], width: u8, read: F) -> Result<u64, String>
where
  F: Fn(u64, u8) -> Result<u64, String>,
{
  if base == 0 {
    return Err("pointer path has no base".into());
  }
  let mut slot = base;
  let mut addr = read(slot, width).map_err(|e| format!("cannot read slot {slot:#x}: {e}"))?;
  for (i, off) in offsets.iter().enumerate() {
    if addr == 0 {
      return Err(format!("slot {slot:#x} holds zero after {i} dereference(s)"));
    }
    addr = addr.wrapping_add(*off as i64 as u64);
    if i + 1 < offsets.len() {
      slot = addr;
      addr = read(slot, width).map_err(|e| format!("cannot read slot {slot:#x}: {e}"))?;
    }
  }
  if addr == 0 {
    return Err(format!("slot {slot:#x} resolved to a null address"));
  }
  Ok(addr)
}

#[cfg(test)]
mod tests {
  // `resolve_path` needs a live target to read from, so the arithmetic is what
  // is covered here: an offset is a signed 32-bit delta applied to the pointer.
  #[test]
  fn offset_arithmetic_is_signed() {
    let base: u64 = 0x1000_0000;
    for &(off, want) in &[(0x10i32, 0x1000_0010u64), (-0x10, 0x0FFF_FFF0)] {
      assert_eq!(base.wrapping_add(off as i64 as u64), want);
    }
  }

  #[test]
  fn zero_base_is_rejected() {
    let proc = common::Process::default();
    assert!(super::resolve_path(&proc, 0, &[], 8).is_err());
  }

  #[test]
  fn resolution_reports_the_slot_that_holds_zero() {
    let err = super::resolve_path_from(0x1000, &[0x10], 8, |_, _| Ok(0)).unwrap_err();
    assert!(err.contains("slot 0x1000 holds zero"), "{err}");
  }

  #[test]
  fn resolution_reports_the_slot_that_failed_to_read() {
    let err = super::resolve_path_from(0x1000, &[0x10, 0x20], 8, |slot, _| match slot {
      0x1000 => Ok(0x2000),
      _ => Err("io timeout".into()),
    })
    .unwrap_err();
    assert!(err.contains("cannot read slot 0x2010"), "{err}");
    assert!(err.contains("io timeout"), "{err}");
  }
}
