//! Reverse lookup: which slots in the target hold a given value, right now.
//!
//! The pointer map answers this for values it recorded at build time; this
//! answers it for values that appeared afterwards, with no map at all.  That is
//! the mechanism hardware-assisted chain discovery needs: a write watchpoint
//! names the field that changed, and the reverse lookup names whatever currently
//! points at that field without requiring a full pointer map first.

use super::region::{RegionSet, walk_windows};
use common::{Endian, Process, ToBytes};
use kutility::consts::mem_size::MIB;
use memchr::memmem;
use std::time::Instant;

/// What a reverse lookup found.
#[derive(Debug, Clone, Default)]
pub struct ReverseReport {
  /// Slot addresses whose contents equal the value, ascending.
  pub holders: Vec<u64>,
  /// Bytes actually searched.
  pub bytes_walked: u64,
  /// Addresses dropped because they were not aligned to the requested step.
  pub misaligned: u64,
  /// Read windows walked, including those salvaged to all zeros.
  pub windows: u64,
  /// Bytes that had to be zero-filled because a read failed.
  pub unreadable: u64,
  /// Windows skipped because the provider was not servicing reads.
  pub skipped_windows: u64,
  pub elapsed_ms: u128,
}

/// Chunk size for the walk when the provider does not dictate one.
const CHUNK_CEIL: usize = 16 * MIB;

/// Every `alignment`-aligned slot in `set` whose pointer-width contents equal
/// `value`.
///
/// `value` is compared exactly, so this is the right tool for "who points at
/// 0x7f2a…" and the wrong one for "who points near it".  Alignment is an
/// option: `1` searches every byte offset, `width` searches only naturally
/// aligned slots.
pub fn holders_of(proc: &Process, set: &RegionSet, value: u64, alignment: u64) -> ReverseReport {
  let started = Instant::now();
  let mut report = ReverseReport::default();
  if value == 0 {
    return report;
  }
  let width = set.pointer_width.max(1) as usize;
  if width == 4 && value > u32::MAX as u64 {
    return report;
  }
  let needle = match width {
    4 => (value as u32).to_bytes(Endian::Little),
    8 => value.to_bytes(Endian::Little),
    _ => return report,
  };
  let align = alignment.max(1);
  let provider = mm::provider_max_read();
  let chunk = if provider > 0 { provider.min(CHUNK_CEIL) } else { CHUNK_CEIL }.max(0x1000);
  let ok = || mm::internal_provider_ok();

  for (start, end) in walk_windows(set, &[]) {
    for window in mm::segment_windows(start as usize, end as usize, chunk, needle.len()) {
      let Some((buf, bad)) = mm::read_salvaged(proc, window.offset, window.size, 0, &ok) else {
        report.skipped_windows += 1;
        break;
      };
      report.windows += 1;
      report.bytes_walked += buf.len() as u64;
      report.unreadable += bad as u64;
      let base = window.offset as u64;
      for rel in memmem::find_iter(&buf, &needle) {
        let addr = base + rel as u64;
        if addr + width as u64 > base + buf.len() as u64 {
          continue;
        }
        if addr % align != 0 {
          report.misaligned += 1;
          continue;
        }
        report.holders.push(addr);
      }
    }
  }

  report.holders.sort_unstable();
  report.holders.dedup();
  report.elapsed_ms = started.elapsed().as_millis();
  report
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn zero_value_is_not_searched() {
    let proc = Process::default();
    let set = RegionSet::default();
    let r = holders_of(&proc, &set, 0, 8);
    assert!(r.holders.is_empty());
    assert_eq!(r.bytes_walked, 0);
  }

  #[test]
  fn value_too_wide_for_the_target_is_rejected() {
    let proc = Process::default();
    let mut set = RegionSet::default();
    set.pointer_width = 4;
    let r = holders_of(&proc, &set, 0x1_0000_0000, 4);
    assert!(r.holders.is_empty());
  }
}
