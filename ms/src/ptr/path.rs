//! A pointer path: a static root plus the offsets that reach the value.
//!
//! The representation is deliberately identical to what an entry list stores
//! (`Game.exe+1234 -> 10 -> 20`), so a scan result, a saved row and a chain
//! found by hardware watchpoints are the same value, not three variants of one.

use super::region::{RegionSet, RegionAnchor};
use common::Process;

/// Where a path starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PathBase {
  /// `module+offset`: restart-stable, the only kind worth saving.
  Module { name: String, offset: u64 },
  /// A live address with no restart-stable anchor.  Displayable, not savable
  /// as anything but a session note.
  Absolute(u64),
}

impl PathBase {
  pub fn absolute(&self, set: &RegionSet) -> Option<u64> {
    self.absolute_checked(set).ok()
  }

  /// Resolve a base while preserving why a module anchor is unavailable.
  pub fn absolute_checked(&self, set: &RegionSet) -> Result<u64, String> {
    match self {
      PathBase::Module { name, offset } => {
        // The region table carries the image base through its anchors, so the
        // module base is the start of any region whose anchor is this image.
        set.regions.iter().find_map(|r| match &r.anchor {
          RegionAnchor::Image { name: rn, offset: ro } if rn == name => Some(r.base - ro),
          _ => None,
        }).map(|base| base + offset).ok_or_else(|| format!("module {name} is missing from the region table"))
      }
      PathBase::Absolute(addr) => Ok(*addr),
    }
  }

  pub fn is_static(&self) -> bool { matches!(self, PathBase::Module { .. }) }
}

/// A discovered chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PointerPath {
  pub base: PathBase,
  /// Offsets in dereference order: the first is applied to `[base]`, the last
  /// lands on the value.
  pub offsets: Vec<i32>,
  /// Offset from the root pointer slot to the final value, cached for scoring
  /// and for "must end with offset" checks (== `offsets.last()`).
  pub score: i32,
}

impl PointerPath {
  pub fn new(base: PathBase, mut offsets: Vec<i32>) -> Self {
    let score = offsets.last().copied().unwrap_or(0);
    Self { base, offsets: std::mem::take(&mut offsets), score }
  }

  /// Depth in pointer levels (the root slot is not a level).
  pub fn depth(&self) -> usize { self.offsets.len() }

  /// Resolve against the live target.
  pub fn resolve(&self, proc: &Process, set: &RegionSet) -> Option<u64> {
    self.resolve_reason(proc, set).ok()
  }

  /// Resolve against the live target while preserving the failing stage.
  pub fn resolve_reason(&self, proc: &Process, set: &RegionSet) -> Result<u64, String> {
    let base = self.base.absolute_checked(set)?;
    mm::resolve_path_reason(proc, base, &self.offsets, set.pointer_width)
  }

  /// `Game.exe+1234 -> 10 -> 20`, matching the chain column.
  pub fn display(&self) -> String {
    let mut out = match &self.base {
      PathBase::Module { name, offset } => format!("{name}+{offset:X}"),
      PathBase::Absolute(addr) => format!("{addr:016X}"),
    };
    for off in &self.offsets {
      if *off < 0 {
        out.push_str(&format!(" -> -{:X}", -(*off as i64)));
      } else {
        out.push_str(&format!(" -> {off:X}"));
      }
    }
    out
  }

  /// Offsets as a `Vec<i64>` for serialisation.
  pub fn offsets_i64(&self) -> Vec<i64> { self.offsets.iter().map(|o| *o as i64).collect() }

  /// Whether this path survives a restart: needs a module root.
  pub fn is_stable(&self) -> bool { self.base.is_static() }

  /// Last offset, for the "must end with" filter.
  pub fn last_offset(&self) -> Option<i32> { self.offsets.last().copied() }
}

/// Default ordering for result lists: static roots first, then shallow paths,
/// then small offsets.  Deterministic, so two runs that find the same paths show
/// them in the same order.
pub fn rank(a: &PointerPath, b: &PointerPath) -> std::cmp::Ordering {
  b.is_stable()
    .cmp(&a.is_stable())
    .then(a.offsets.len().cmp(&b.offsets.len()))
    .then_with(|| a.score.unsigned_abs().cmp(&b.score.unsigned_abs()))
    .then_with(|| a.display().cmp(&b.display()))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn display_matches_chain_shape() {
    let p = PointerPath::new(PathBase::Module { name: "app.exe".into(), offset: 0x1234 }, vec![0x10, -0x20]);
    assert_eq!(p.display(), "app.exe+1234 -> 10 -> -20");
  }

  #[test]
  fn absolute_paths_display_as_addresses() {
    let p = PointerPath::new(PathBase::Absolute(0xDEAD_BEEF), vec![0x8]);
    assert_eq!(p.display(), "00000000DEADBEEF -> 8");
    assert!(!p.is_stable());
  }

  #[test]
  fn depth_and_last_offset() {
    let p = PointerPath::new(PathBase::Absolute(0x1000), vec![1, 2, 3]);
    assert_eq!(p.depth(), 3);
    assert_eq!(p.last_offset(), Some(3));
    assert_eq!(p.score, 3);
  }

  #[test]
  fn ranking_prefers_static_then_shallow() {
    let deep_static = PointerPath::new(PathBase::Module { name: "a".into(), offset: 0 }, vec![1, 2, 3]);
    let shallow_abs = PointerPath::new(PathBase::Absolute(0x1000), vec![1]);
    let shallow_static = PointerPath::new(PathBase::Module { name: "a".into(), offset: 0x20 }, vec![1]);
    let mut v = vec![deep_static, shallow_abs, shallow_static.clone()];
    v.sort_by(rank);
    assert_eq!(v[0], shallow_static);
    assert_eq!(v[1].depth(), 3);
    assert!(!v[2].is_stable());
  }

  #[test]
  fn module_base_resolves_through_the_region_table() {
    let mut set = RegionSet::default();
    set.regions.push(crate::ptr::region::Region {
      id: 0,
      base: 0x400100,
      size: 0x1000,
      perms: "rw-p".into(),
      anchor: RegionAnchor::Image { name: "app.exe".into(), offset: 0x100 },
    });
    let base = PathBase::Module { name: "app.exe".into(), offset: 0x200 };
    assert_eq!(base.absolute(&set), Some(0x400200));
  }

  #[test]
  fn missing_module_base_reports_the_module() {
    let base = PathBase::Module { name: "app.exe".into(), offset: 0x200 };
    let err = base.absolute_checked(&RegionSet::default()).unwrap_err();
    assert!(err.contains("module app.exe is missing"), "{err}");
  }
}
