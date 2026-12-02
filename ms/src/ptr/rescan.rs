//! Rescanning: re-validate a result list against the live target.
//!
//! A pointer path is a prediction.  Resolving it is the only way to know the
//! prediction still holds, so every consumer that keeps paths across a restart,
//! a level change or a save/load round-trip goes through this one function.

use super::path::PointerPath;
use super::region::RegionSet;
use common::Process;
use std::time::Instant;

/// How strict a rescan is.
#[derive(Debug, Clone, Default)]
pub struct RescanOptions {
  /// Require the path to resolve to this address.  `None` only requires that it
  /// resolves to *something* non-null and inside the region table.
  pub expected: Option<u64>,
  /// Keep paths that fail to resolve, marked in the report instead of dropped.
  /// Useful for a map loaded before the target is attached.
  pub keep_failures: bool,
  /// Require the final address to be inside the region table.  On by default;
  /// a path that lands outside every mapping is stale, not merely different.
  pub require_mapped: bool,
}

/// What a rescan did.
#[derive(Debug, Clone, Default)]
pub struct RescanReport {
  pub kept: Vec<PointerPath>,
  /// Paths that no longer resolve, with the reason.
  pub dropped: Vec<(PointerPath, String)>,
  pub elapsed_ms: u128,
}

impl RescanOptions {
  /// Strict: the path must resolve to exactly `expected`.
  pub fn expecting(expected: u64) -> Self { Self { expected: Some(expected), ..Self::default() } }
}

/// Resolve every path and keep the ones that still point where they should.
pub fn rescan(proc: &Process, set: &RegionSet, paths: &[PointerPath], opts: &RescanOptions) -> RescanReport {
  let started = Instant::now();
  let mut report = RescanReport { kept: Vec::with_capacity(paths.len()), ..Default::default() };
  for path in paths {
    match path.resolve(proc, set) {
      Some(addr) => {
        if let Some(want) = opts.expected {
          if addr != want {
            report.dropped.push((path.clone(), format!("resolves to {addr:#x}, expected {want:#x}")));
            continue;
          }
        }
        if opts.require_mapped && set.find(addr).is_none() {
          report.dropped.push((path.clone(), format!("{addr:#x} is not inside any mapped region")));
          continue;
        }
        report.kept.push(path.clone());
      }
      None => {
        if opts.keep_failures {
          report.kept.push(path.clone());
        } else {
          report.dropped.push((path.clone(), "path no longer resolves".into()));
        }
      }
    }
  }
  report.elapsed_ms = started.elapsed().as_millis();
  report
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::ptr::path::PathBase;
  use crate::ptr::region::{Region, RegionAnchor};

  fn set_with(regions: &[(u64, u64)]) -> RegionSet {
    RegionSet {
      regions: regions
        .iter()
        .enumerate()
        .map(|(i, (base, size))| Region { id: i as u16, base: *base, size: *size, perms: "rw-p".into(), anchor: RegionAnchor::Private })
        .collect(),
      bitness: 64,
      pointer_width: 8,
      ..Default::default()
    }
  }

  #[test]
  fn unmapped_base_drops_the_path() {
    let set = set_with(&[(0x1000, 0x1000)]);
    let paths = vec![PointerPath::new(PathBase::Absolute(0x9000), vec![0x10])];
    let report = rescan(&Process::default(), &set, &paths, &RescanOptions::default());
    assert!(report.kept.is_empty());
    assert_eq!(report.dropped.len(), 1);
  }

  #[test]
  fn keep_failures_retains_unresolved_paths() {
    let set = set_with(&[(0x1000, 0x1000)]);
    let paths = vec![PointerPath::new(PathBase::Absolute(0x9000), vec![0x10])];
    let opts = RescanOptions { keep_failures: true, ..RescanOptions::default() };
    let report = rescan(&Process::default(), &set, &paths, &opts);
    assert_eq!(report.kept.len(), 1);
  }

  #[test]
  fn empty_input_is_an_empty_report() {
    let report = rescan(&Process::default(), &RegionSet::default(), &[], &RescanOptions::default());
    assert!(report.kept.is_empty());
    assert!(report.dropped.is_empty());
  }
}
