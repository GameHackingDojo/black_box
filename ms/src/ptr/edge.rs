//! Pointer edges and the reverse index built over them.
//!
//! An edge is "the slot at `(region, slot)` holds the address `(target_region,
//! target_off)`".  Storing both ends region-relative is what makes a saved map
//! survive ASLR: an image that moves shifts `region.base`, and every edge that
//! refers to it follows without being rewritten.
//!
//! The index is the edges themselves, sorted by target, with a per-target-region
//! block table.  That keeps the whole structure at 12 bytes per edge plus one
//! `(start, len)` pair per region — the footprint that decides whether a map of
//! a large target is usable.

use super::region::RegionSet;

/// One pointer slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Edge {
  /// Region holding the slot.
  pub region: u16,
  /// Target region the held value points at.
  pub target_region: u16,
  /// Byte offset of the slot from `region`'s base.
  pub slot: u32,
  /// Byte offset of the held value from `target_region`'s base.
  pub target_off: u32,
}

impl Edge {
  pub fn slot_address(&self, set: &RegionSet) -> Option<u64> { set.address(self.region, self.slot as u64) }
  pub fn target_address(&self, set: &RegionSet) -> Option<u64> { set.address(self.target_region, self.target_off as u64) }
}

/// Reverse index: target address → slots holding it.
#[derive(Debug, Clone, Default)]
pub struct PointerIndex {
  /// Sorted by `(target_region, target_off)`.
  pub edges: Vec<Edge>,
  /// `(start, len)` into `edges`, indexed by target region id.
  blocks: Vec<(u32, u32)>,
}

impl PointerIndex {
  /// Sort `edges` by target and build the block table.
  pub fn build(edges: &mut Vec<Edge>, region_count: usize) -> Self {
    edges.sort_unstable_by_key(|e| (e.target_region, e.target_off, e.region, e.slot));
    let mut blocks = vec![(0u32, 0u32); region_count];
    let mut i = 0usize;
    while i < edges.len() {
      let region = edges[i].target_region as usize;
      let start = i;
      while i < edges.len() && edges[i].target_region as usize == region {
        i += 1;
      }
      if region < blocks.len() {
        blocks[region] = (start as u32, (i - start) as u32);
      }
    }
    Self { edges: std::mem::take(edges), blocks }
  }

  /// Edges whose held value lies in `[lo, hi]`, as `(slot_address, held_value)`.
  ///
  /// Region addressing turns a value range into a set of per-region offset
  /// ranges, so the common case (a few regions overlap the window) costs one
  /// binary search each instead of a walk of the whole index.
  pub fn holders_in_range(&self, set: &RegionSet, lo: u64, hi: u64) -> Vec<Holder> {
    let mut out = Vec::new();
    if lo > hi {
      return out;
    }
    for region in &set.regions {
      let r_lo = region.base;
      let r_hi = region.end();
      if r_hi <= lo || hi < r_lo {
        continue;
      }
      let block = match self.blocks.get(region.id as usize) {
        Some(&(start, len)) if len > 0 => (start as usize, len as usize),
        _ => continue,
      };
      let (start, len) = block;
      let slice = &self.edges[start..start + len];
      let from = lo.max(r_lo) - r_lo;
      let to = hi.min(r_hi - 1) - r_lo;
      let mut i = slice.partition_point(|e| (e.target_off as u64) < from);
      while i < slice.len() {
        let e = &slice[i];
        let off = e.target_off as u64;
        if off > to {
          break;
        }
        if let Some(slot) = e.slot_address(set) {
          out.push(Holder { slot, value: r_lo + off, edge: *e });
        }
        i += 1;
      }
    }
    out
  }

  /// Slots holding exactly `value`.
  pub fn holders_of(&self, set: &RegionSet, value: u64) -> Vec<u64> {
    self.holders_in_range(set, value, value).into_iter().map(|h| h.slot).collect()
  }

  /// Edges whose slot lies inside `[lo, hi]` (used to drop dead slots on rescan).
  pub fn edges_in_slot_range(&self, set: &RegionSet, lo: u64, hi: u64) -> impl Iterator<Item = &Edge> {
    self.edges.iter().filter(move |e| e.slot_address(set).map(|a| a >= lo && a < hi).unwrap_or(false))
  }

  /// Number of edges.
  pub fn len(&self) -> usize { self.edges.len() }
  pub fn is_empty(&self) -> bool { self.edges.is_empty() }

  /// Approximate resident bytes.
  pub fn bytes(&self) -> usize { self.edges.len() * std::mem::size_of::<Edge>() + self.blocks.len() * std::mem::size_of::<(u32, u32)>() }
}

/// A slot that holds a value of interest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Holder {
  /// Address of the slot itself.
  pub slot: u64,
  /// Value held there (the address the slot points at).
  pub value: u64,
  pub edge: Edge,
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::ptr::region::{Region, RegionAnchor, RegionSet};

  fn set_of(regions: &[(u64, u64)]) -> RegionSet {
    let mut set = RegionSet {
      regions: regions
        .iter()
        .enumerate()
        .map(|(i, &(base, size))| Region { id: i as u16, base, size, perms: "rw-p".into(), anchor: RegionAnchor::Private })
        .collect(),
      bitness: 64,
      pointer_width: 8,
      ..Default::default()
    };
    for (i, r) in set.regions.iter_mut().enumerate() {
      r.id = i as u16;
    }
    set
  }

  fn edge(region: u16, slot: u32, target_region: u16, target_off: u32) -> Edge {
    Edge { region, slot, target_region, target_off }
  }

  #[test]
  fn index_finds_holders_by_value() {
    let set = set_of(&[(0x1000, 0x1000), (0x3000, 0x1000)]);
    let mut edges = vec![edge(1, 0x0, 0, 0x40), edge(0, 0x8, 0, 0x40), edge(1, 0x10, 0, 0x40)];
    let index = PointerIndex::build(&mut edges, set.len());
    let mut holders = index.holders_of(&set, 0x1040);
    holders.sort();
    assert_eq!(holders, vec![0x1008, 0x3000, 0x3010]);
  }

  #[test]
  fn index_respects_range_bounds() {
    let set = set_of(&[(0x1000, 0x1000)]);
    let mut edges = vec![edge(0, 0x0, 0, 0x10), edge(0, 0x8, 0, 0x20), edge(0, 0x10, 0, 0x30)];
    let index = PointerIndex::build(&mut edges, set.len());
    let got: Vec<u64> = index.holders_in_range(&set, 0x1010, 0x1020).into_iter().map(|h| h.value).collect();
    assert_eq!(got, vec![0x1010, 0x1020]);
    assert!(index.holders_in_range(&set, 0x2000, 0x3000).is_empty());
    assert!(index.holders_in_range(&set, 0x1100, 0x1000).is_empty());
  }

  #[test]
  fn empty_index_is_safe() {
    let set = set_of(&[(0x1000, 0x1000)]);
    let index = PointerIndex::build(&mut Vec::new(), set.len());
    assert!(index.is_empty());
    assert!(index.holders_of(&set, 0x1000).is_empty());
  }

  #[test]
  fn blocks_are_per_target_region() {
    let set = set_of(&[(0x1000, 0x1000), (0x3000, 0x1000)]);
    let mut edges = vec![edge(0, 0, 1, 0x10), edge(0, 8, 0, 0x10), edge(0, 16, 1, 0x20)];
    let index = PointerIndex::build(&mut edges, set.len());
    assert_eq!(index.holders_of(&set, 0x3010), vec![0x1000]);
    assert_eq!(index.holders_of(&set, 0x3020), vec![0x1010]);
    assert_eq!(index.holders_of(&set, 0x1010), vec![0x1008]);
  }

  #[test]
  fn sorting_is_target_major() {
    let set = set_of(&[(0x1000, 0x1000), (0x3000, 0x1000)]);
    let mut edges = vec![edge(0, 0, 1, 0x20), edge(0, 8, 0, 0x30), edge(0, 16, 1, 0x10)];
    let index = PointerIndex::build(&mut edges, set.len());
    let keys: Vec<(u16, u32)> = index.edges.iter().map(|e| (e.target_region, e.target_off)).collect();
    assert_eq!(keys, vec![(0, 0x30), (1, 0x10), (1, 0x20)]);
  }
}
