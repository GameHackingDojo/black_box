//! Read-path primitives shared by every region walker (scanner, pointer scan).
//!
//! Everything here is a *mechanism*, not a policy: the callers own the region
//! list, the alignment, the needle and the abort condition.  Keeping the
//! mechanisms in one place is what lets `ms` and `ms::ptr` walk memory the same
//! way through the selected operation mode, without either owning a copy.

use common::Process;

/// One read window produced by [`segment_windows`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
  /// Address the read starts at.
  pub offset: usize,
  /// How many bytes it reads.
  pub size: usize,
  /// Addresses below this were already searched by an earlier window.  A match
  /// is only "found" when every byte of it is inside the haystack it was found
  /// in, so an earlier window covered addresses up to one match short of where
  /// its data ended.
  pub frontier: usize,
}

/// How a segment is walked: successive [`Window`]s from `region_start` up to
/// `region_end`, never overlapping each other by less than `match_len - 1`.
///
/// `chunk_cap` is a ceiling this must respect, not a target: on the internal
/// provider it is that provider's own per-read limit.  The stride gives up the
/// overlap so a window is never larger than the cap.
pub fn segment_windows(region_start: usize, region_end: usize, chunk_cap: usize, match_len: usize) -> impl Iterator<Item = Window> {
  // The cap wins where the two conflict.  A needle longer than a window cannot be
  // found whole no matter how the stride is chosen, and pretending otherwise by
  // reading past the cap would fail the read outright rather than scan more.
  let overlap = match_len.saturating_sub(1).min(chunk_cap.saturating_sub(1));
  let chunk_sz = std::cmp::min(region_end.saturating_sub(region_start), chunk_cap);
  let stride = chunk_sz.saturating_sub(overlap).max(1);
  let mut offset = region_start;
  let mut prev_end = 0usize;
  let mut first = true;
  std::iter::from_fn(move || {
    if offset >= region_end {
      return None;
    }
    let size = std::cmp::min(stride + overlap, region_end - offset);
    let w = Window {
      offset,
      size,
      // The first window starts the segment, so everything in it is new.
      frontier: if first { offset } else { prev_end.saturating_sub(match_len.saturating_sub(1)) },
    };
    first = false;
    let end = offset + size;
    prev_end = end;
    // Once a window reaches the end, the segment is done: advancing by `stride`
    // would emit a redundant overlap-only tail window.
    offset = if end >= region_end { region_end } else { offset + stride };
    Some(w)
  })
}

/// Read `len` bytes at `base`, salvaging what is readable when the range is not.
///
/// A single `process_vm_readv` iovec fails the WHOLE read (`EFAULT`) if any byte
/// in the range is temporarily unmapped or inaccessible — common in 32-bit /
/// Wine targets that thrash mappings during a scan.  Walking the range
/// chunk-by-chunk without this hides whole spans.  This helper binary-searches
/// the range so unreadable sub-ranges are zero-filled while readable bytes are
/// still returned.  Returns a buffer of exactly `len` bytes, so the caller's
/// `base_addr + offset` addressing stays correct, plus the number of bytes that
/// had to be zero-filled.
pub fn read_salvaged(
  proc: &Process,
  base: usize,
  len: usize,
  depth: usize,
  ok: &(dyn Fn() -> bool + Sync),
) -> Option<(Vec<u8>, usize)> {
  if !ok() {
    return None;
  }
  match crate::read(proc, base, len) {
    Ok(v) => Some((v, 0)),
    Err(_) => {
      if len <= 0x1000 || depth >= 12 {
        return Some((vec![0u8; len], len));
      }
      if depth == 0 {
        let probe = crate::read(proc, base, 0x1000);
        if probe.is_err() {
          return Some((vec![0u8; len], len));
        }
      }
      let mid = len / 2;
      let mut out = vec![0u8; len];
      let (low, lc) = read_salvaged(proc, base, mid, depth + 1, ok)?;
      let (high, hc) = read_salvaged(proc, base + mid, len - mid, depth + 1, ok)?;
      out[..mid].copy_from_slice(&low);
      out[mid..].copy_from_slice(&high);
      Some((out, lc + hc))
    }
  }
}

/// Subtract `excl` ranges from `segments` (both are start, exclusive-end
/// pairs). Splits overlap instead of dropping a whole segment, so a large
/// region the kernel merged with a probe mapping keeps its non-injected part.
pub fn subtract_ranges(segments: Vec<(usize, usize)>, excl: &[(usize, usize)]) -> Vec<(usize, usize)> {
  let mut out = segments;
  for &(es, ee) in excl {
    let mut next = Vec::new();
    for (s, e) in out {
      if s < es {
        next.push((s, es.min(e)));
      }
      if ee < e {
        next.push((ee.max(s), e));
      }
    }
    out = next;
  }
  out
}

/// Sort and merge overlapping ranges.  Adjacent (touching) ranges are left
/// separate: a caller that needs them merged can ask for it explicitly.
pub fn coalesce_overlaps(ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
  if ranges.is_empty() {
    return Vec::new();
  }
  let mut sorted = ranges;
  sorted.sort_unstable();
  let mut out: Vec<(usize, usize)> = Vec::with_capacity(sorted.len());
  for (s, e) in sorted {
    if s >= e {
      continue;
    }
    if let Some(last) = out.last_mut() {
      if s < last.1 {
        last.1 = last.1.max(e);
        continue;
      }
    }
    out.push((s, e));
  }
  out
}

#[cfg(test)]
mod subtract_ranges_tests {
  use super::subtract_ranges;

  #[test]
  fn splits_middle_overlap() {
    assert_eq!(
      subtract_ranges(vec![(0x1000, 0x5000)], &[(0x2000, 0x4000)]),
      vec![(0x1000, 0x2000), (0x4000, 0x5000)]
    );
  }

  #[test]
  fn keeps_segments_outside_exclusion() {
    assert_eq!(
      subtract_ranges(vec![(0x1000, 0x2000), (0x5000, 0x6000)], &[(0x3000, 0x4000)]),
      vec![(0x1000, 0x2000), (0x5000, 0x6000)]
    );
  }

  #[test]
  fn fully_contained_segment_is_dropped() {
    assert_eq!(subtract_ranges(vec![(0x2000, 0x3000)], &[(0x1000, 0x4000)]), Vec::<(usize, usize)>::new());
  }

  #[test]
  fn end_exclusive_exclusion_splits_segment() {
    assert_eq!(
      subtract_ranges(vec![(0xd7000000, 0xd8000000)], &[(0xd7656000, 0xd76af000)]),
      vec![(0xd7000000, 0xd7656000), (0xd76af000, 0xd8000000)]
    );
  }

  #[test]
  fn exclusion_inside_repeated() {
    let segs = subtract_ranges(vec![(0x0, 0x4000), (0x8000, 0xC000)], &[(0x1000, 0x2000), (0x9000, 0xA000)]);
    assert_eq!(segs, vec![(0x0, 0x1000), (0x2000, 0x4000), (0x8000, 0x9000), (0xA000, 0xC000)]);
  }
}

#[cfg(test)]
mod coalesce_overlaps_tests {
  use super::coalesce_overlaps;

  #[test]
  fn disjoint_passes_through_sorted() {
    assert_eq!(
      coalesce_overlaps(vec![(0x1000, 0x2000), (0x3000, 0x4000), (0x5000, 0x6000)]),
      vec![(0x1000, 0x2000), (0x3000, 0x4000), (0x5000, 0x6000)]
    );
  }

  #[test]
  fn unsorted_input_is_sorted() {
    assert_eq!(
      coalesce_overlaps(vec![(0x5000, 0x6000), (0x1000, 0x2000), (0x3000, 0x4000)]),
      vec![(0x1000, 0x2000), (0x3000, 0x4000), (0x5000, 0x6000)]
    );
  }

  #[test]
  fn overlaps_merge_extremes() {
    assert_eq!(coalesce_overlaps(vec![(0x0, 0x20000), (0x10000, 0x30000)]), vec![(0x0, 0x30000)]);
  }

  #[test]
  fn exact_duplicate_merges() {
    assert_eq!(coalesce_overlaps(vec![(0x1000, 0x2000), (0x1000, 0x2000)]), vec![(0x1000, 0x2000)]);
  }

  #[test]
  fn nest_merges_to_outer_bounds() {
    assert_eq!(coalesce_overlaps(vec![(0x0, 0x10000), (0x1000, 0x2000)]), vec![(0x0, 0x10000)]);
  }

  #[test]
  fn adjacent_not_merged() {
    assert_eq!(coalesce_overlaps(vec![(0x1000, 0x2000), (0x2000, 0x3000)]), vec![(0x1000, 0x2000), (0x2000, 0x3000)]);
  }

  #[test]
  fn degenerate_ranges_dropped() {
    assert_eq!(coalesce_overlaps(vec![(0x3000, 0x2000), (0x1000, 0x1000)]), Vec::<(usize, usize)>::new());
  }

  #[test]
  fn empty_input() {
    assert_eq!(coalesce_overlaps(Vec::<(usize, usize)>::new()), Vec::<(usize, usize)>::new());
  }
}

#[cfg(test)]
mod segment_windows_tests {
  use super::segment_windows;

  #[test]
  fn covers_whole_segment_with_overlap() {
    let w: Vec<_> = segment_windows(0x1000, 0x3000, 0x100, 8).collect();
    assert_eq!(w.first().unwrap().offset, 0x1000);
    let last = w.last().unwrap();
    assert_eq!(last.offset + last.size, 0x3000);
    for pair in w.windows(2) {
      assert!(pair[1].offset <= pair[0].offset + pair[0].size, "windows must overlap by match_len-1");
    }
  }

  #[test]
  fn frontier_skips_already_seen_bytes() {
    let w: Vec<_> = segment_windows(0, 0x1000, 0x100, 8).collect();
    assert_eq!(w[0].frontier, 0);
    for pair in w.windows(2) {
      assert_eq!(pair[1].frontier, pair[0].offset + pair[0].size - 7);
    }
  }

  #[test]
  fn empty_segment_yields_nothing() {
    assert_eq!(segment_windows(0x1000, 0x1000, 0x100, 8).count(), 0);
  }

  #[test]
  fn chunk_larger_than_segment_reads_once() {
    let w: Vec<_> = segment_windows(0x1000, 0x1800, 0x10000, 8).collect();
    assert_eq!(w.len(), 1);
    assert_eq!((w[0].offset, w[0].size), (0x1000, 0x800));
  }
}
