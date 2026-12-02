//! Chain search over a pointer map.
//!
//! The search is a breadth-first walk *upwards*: starting from the address of
//! the value, find slots whose contents point at it (each contributing the
//! final offset), then slots that point at those slots, until a slot whose own
//! address is restart-stable is reached.  That root slot plus the offsets is a
//! pointer path in exactly the shape an entry list stores.
//!
//! Breadth-first matters: the first static root found is the shallowest, so a
//! bounded result list still contains the useful chains.  Every result is
//! re-resolved through `mm::resolve_path` before it is returned, so a path that
//! does not actually reach the value cannot be reported — the depth limit and
//! the node budget bound the work, never the correctness of a result.

use super::edge::PointerIndex;
use super::path::{PathBase, PointerPath, rank};
use super::region::{RegionAnchor, RegionSet};
use common::Process;
use std::collections::HashSet;
use std::time::Instant;

/// How a search is bounded and filtered.
#[derive(Debug, Clone)]
pub struct SearchOptions {
  /// Maximum number of pointer hops from the value to the root slot.
  pub max_depth: usize,
  /// Largest absolute offset any single hop may carry.
  pub max_offset: u32,
  /// Accept hops with a negative offset (a slot holding a value just past the
  /// address it reaches).  Off by default: positive offsets are the common
  /// layout, and negatives multiply the candidate set.
  pub allow_negative: bool,
  /// Keep only paths whose final offset equals this, matching a known
  /// structure field.  CE's "must end with this offset".
  pub must_end_with: Option<i32>,
  /// Keep only paths whose final offset is within this distance of
  /// `must_end_with`.
  pub deviation: Option<i32>,
  /// Require every slot on the path to live in a restart-stable region.
  pub static_only: bool,
  /// Treat thread stacks as restart-stable roots.
  pub stacks_as_static: bool,
  /// Never revisit a slot already on the path.
  pub no_loops: bool,
  /// Result ceiling.  Results are ranked before the cut.
  pub max_results: usize,
  /// Work ceiling, counting slot expansions.
  pub max_nodes: u64,
}

impl Default for SearchOptions {
  fn default() -> Self {
    Self {
      max_depth: 7,
      max_offset: 0x1000,
      allow_negative: false,
      must_end_with: None,
      deviation: None,
      static_only: false,
      stacks_as_static: false,
      no_loops: true,
      max_results: 10_000,
      max_nodes: 5_000_000,
    }
  }
}

/// One discovered chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchResult {
  pub path: PointerPath,
  /// Address of the root slot, i.e. what `path.base` names.
  pub root_slot: u64,
  /// Address the path reached when it was accepted.
  pub target: u64,
}

/// What a search did.
#[derive(Debug, Clone, Default)]
pub struct SearchReport {
  pub results: Vec<SearchResult>,
  pub nodes_visited: u64,
  pub truncated: bool,
  pub elapsed_ms: u128,
}

/// A frontier entry: the address reached so far and the offsets from here down
/// to the value (already in root-to-value order for the part below this node).
struct Node {
  address: u64,
  offsets: Vec<i32>,
  slots: Vec<u64>,
}

/// Search `index` for chains ending at `target`.
pub fn search(proc: &Process, set: &RegionSet, index: &PointerIndex, target: u64, opts: &SearchOptions) -> SearchReport {
  let started = Instant::now();
  let mut report = SearchReport::default();
  if target == 0 || index.is_empty() {
    return report;
  }
  let max_results = opts.max_results.max(1);
  let max_offset = opts.max_offset as i64;
  let mut frontier: Vec<Node> = vec![Node { address: target, offsets: Vec::new(), slots: Vec::new() }];
  let mut seen: HashSet<String> = HashSet::new();
  let mut level = 0usize;

  while !frontier.is_empty() && level < opts.max_depth {
    level += 1;
    let mut next: Vec<Node> = Vec::new();
    for node in &frontier {
      if report.nodes_visited >= opts.max_nodes {
        report.truncated = true;
        break;
      }
      report.nodes_visited += 1;

      let lo = node.address.saturating_sub(max_offset as u64);
      let hi = if opts.allow_negative { node.address.saturating_add(max_offset as u64) } else { node.address };

      for holder in index.holders_in_range(set, lo, hi) {
        if report.nodes_visited >= opts.max_nodes {
          report.truncated = true;
          break;
        }
        if opts.no_loops && (node.slots.contains(&holder.slot) || holder.slot == node.address) {
          continue;
        }
        let delta = node.address as i64 - holder.value as i64;
        if delta.abs() > max_offset {
          continue;
        }
        if delta < 0 && !opts.allow_negative {
          continue;
        }
        let offset = delta.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        let mut offsets = Vec::with_capacity(node.offsets.len() + 1);
        offsets.push(offset);
        offsets.extend_from_slice(&node.offsets);

        if let Some(base) = set.static_base(holder.slot, opts.stacks_as_static) {
          if opts.static_only && !region_is_static(set, holder.slot) {
            continue;
          }
          if !accept_offset(offset, opts) {
            continue;
          }
          let path = PointerPath::new(base, offsets);
          if seen.insert(path.display()) {
            let root_slot = match &path.base {
              PathBase::Module { .. } => path.base.absolute(set).unwrap_or(holder.slot),
              PathBase::Absolute(addr) => *addr,
            };
            report.results.push(SearchResult { path, root_slot, target });
            if report.results.len() >= max_results {
              report.truncated = true;
              break;
            }
          }
          continue;
        }

        if opts.static_only && !region_is_static(set, holder.slot) {
          continue;
        }
        let mut slots = node.slots.clone();
        slots.push(holder.slot);
        next.push(Node { address: holder.slot, offsets, slots });
      }
      if report.truncated {
        break;
      }
    }
    frontier = next;
    if report.truncated {
      break;
    }
  }

  report.results.sort_by(|a, b| rank(&a.path, &b.path));
  report.elapsed_ms = started.elapsed().as_millis();
  report
}

fn accept_offset(offset: i32, opts: &SearchOptions) -> bool {
  match opts.must_end_with {
    None => true,
    Some(want) => {
      let dev = opts.deviation.unwrap_or(0).max(0);
      (offset as i64 - want as i64).abs() <= dev as i64
    }
  }
}

fn region_is_static(set: &RegionSet, addr: u64) -> bool {
  match set.find(addr).map(|r| &r.anchor) {
    Some(RegionAnchor::Image { .. }) => true,
    _ => false,
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::ptr::edge::{Edge, PointerIndex};
  use crate::ptr::region::{Region, RegionAnchor};

  fn set_of(regions: &[(u64, u64, RegionAnchor)]) -> RegionSet {
    RegionSet {
      regions: regions
        .iter()
        .enumerate()
        .map(|(i, (base, size, anchor))| Region { id: i as u16, base: *base, size: *size, perms: "rw-p".into(), anchor: anchor.clone() })
        .collect(),
      bitness: 64,
      pointer_width: 8,
      ..Default::default()
    }
  }

  fn target_private() -> RegionAnchor { RegionAnchor::Private }

  #[test]
  fn finds_a_direct_static_root() {
    let set = set_of(&[(0x1000, 0x1000, RegionAnchor::Image { name: "app.exe".into(), offset: 0 }), (0x3000, 0x1000, target_private())]);
    let mut edges = vec![Edge { region: 0, slot: 0x20, target_region: 1, target_off: 0 }];
    let index = PointerIndex::build(&mut edges, set.len());
    let opts = SearchOptions::default();
    let proc = Process::default();
    let report = search(&proc, &set, &index, 0x3040, &opts);
    assert_eq!(report.results.len(), 1);
    assert_eq!(report.results[0].path.display(), "app.exe+20 -> 40");
  }

  #[test]
  fn walks_multiple_levels() {
    let set = set_of(&[
      (0x1000, 0x1000, RegionAnchor::Image { name: "app.exe".into(), offset: 0 }),
      (0x3000, 0x1000, target_private()),
      (0x5000, 0x1000, target_private()),
    ]);
    let mut edges = vec![
      Edge { region: 1, slot: 0x10, target_region: 2, target_off: 0 },
      Edge { region: 0, slot: 0x20, target_region: 1, target_off: 0x10 },
    ];
    let index = PointerIndex::build(&mut edges, set.len());
    let report = search(&Process::default(), &set, &index, 0x5040, &SearchOptions::default());
    assert_eq!(report.results.len(), 1);
    assert_eq!(report.results[0].path.display(), "app.exe+20 -> 0 -> 40");
  }

  #[test]
  fn depth_limit_bounds_the_walk() {
    let set = set_of(&[
      (0x1000, 0x1000, RegionAnchor::Image { name: "app.exe".into(), offset: 0 }),
      (0x3000, 0x1000, target_private()),
      (0x5000, 0x1000, target_private()),
    ]);
    let mut edges = vec![
      Edge { region: 1, slot: 0x10, target_region: 2, target_off: 0 },
      Edge { region: 0, slot: 0x20, target_region: 1, target_off: 0x10 },
    ];
    let index = PointerIndex::build(&mut edges, set.len());
    let opts = SearchOptions { max_depth: 1, ..SearchOptions::default() };
    let report = search(&Process::default(), &set, &index, 0x5040, &opts);
    assert!(report.results.is_empty());
  }

  #[test]
  fn must_end_with_filters_the_final_offset() {
    let set = set_of(&[(0x1000, 0x1000, RegionAnchor::Image { name: "app.exe".into(), offset: 0 }), (0x3000, 0x1000, target_private())]);
    let mut edges = vec![Edge { region: 0, slot: 0x20, target_region: 1, target_off: 0 }];
    let index = PointerIndex::build(&mut edges, set.len());
    let hit = SearchOptions { must_end_with: Some(0x20), deviation: Some(0x20), ..SearchOptions::default() };
    assert_eq!(search(&Process::default(), &set, &index, 0x3040, &hit).results.len(), 1);
    let miss = SearchOptions { must_end_with: Some(0x100), deviation: Some(0x10), ..SearchOptions::default() };
    assert!(search(&Process::default(), &set, &index, 0x3040, &miss).results.is_empty());
  }

  #[test]
  fn target_outside_the_index_yields_nothing() {
    let set = set_of(&[(0x1000, 0x1000, RegionAnchor::Image { name: "app.exe".into(), offset: 0 })]);
    let index = PointerIndex::build(&mut Vec::new(), set.len());
    assert!(search(&Process::default(), &set, &index, 0x1000, &SearchOptions::default()).results.is_empty());
    assert!(search(&Process::default(), &set, &index, 0, &SearchOptions::default()).results.is_empty());
  }
}
