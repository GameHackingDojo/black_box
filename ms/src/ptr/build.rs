//! Pointer-map construction: walk every readable region once, record every
//! aligned slot that holds a value landing inside a region.
//!
//! Build cost is one pass over the target.  What keeps it bounded is the same
//! machinery the scanner uses (provider-sized windows, salvage reads, rayon per
//! batch), plus an edge ceiling so a pathological target cannot exhaust memory:
//! when the ceiling is hit the build stops cleanly and says so.

use super::edge::{Edge, PointerIndex};
use super::region::{Region, RegionFilter, RegionSet, walk_windows};
use common::{Endian, FromBytes, Process};
use kutility::consts::mem_size::MIB;
use rayon::prelude::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Instant, SystemTime};

/// Upper bound on a single read window, regardless of what the provider allows.
const WINDOW_CAP_CEIL: usize = 8 * MIB;
/// Slab size for the resident-page probe: a dead reserve is dropped in one read.
const PROBE_SLAB: u64 = 64 * MIB as u64;

/// How a map is built.
#[derive(Debug, Clone)]
pub struct BuildOptions {
  /// 32 or 64.
  pub bitness: u32,
  /// Slot width in bytes (4 on i386, 8 on x86_64).
  pub pointer_width: u8,
  /// Slot address alignment.  `pointer_width` mirrors "aligned pointers";
  /// 4 on a 64-bit target is CE's "addresses must be 32-bit aligned".
  pub alignment: u64,
  /// Which regions take part.
  pub filter: RegionFilter,
  /// Ceiling on recorded edges.  `0` means "no ceiling" (not recommended).
  pub max_edges: u64,
  /// Read window ceiling; `0` uses the operation mode's own limit.
  pub chunk: usize,
  /// Regions handled per parallel batch, before progress is reported.
  pub threads: usize,
  /// Pause the target for the duration of the build (the caller does the
  /// pausing; this is only recorded for the report).
  pub paused: bool,
}

impl Default for BuildOptions {
  fn default() -> Self {
    Self {
      bitness: 64,
      pointer_width: 8,
      alignment: 8,
      filter: RegionFilter::default(),
      max_edges: 20_000_000,
      chunk: 0,
      threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4),
      paused: true,
    }
  }
}

impl BuildOptions {
  /// Options that match a target's bitness, keeping the rest at defaults.
  pub fn for_bitness(bitness: u32) -> Self {
    let mut o = Self { bitness, pointer_width: if bitness == 32 { 4 } else { 8 }, ..Self::default() };
    o.alignment = o.pointer_width as u64;
    o
  }
}

/// Live progress, published once per batch.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuildProgress {
  pub bytes_done: u64,
  pub bytes_total: u64,
  pub edges: u64,
  pub regions_done: usize,
  pub regions_total: usize,
}

/// A region that could not be walked, with the reason, so the caller can log it
/// instead of silently producing a map with a hole.
#[derive(Debug, Clone)]
pub struct SkippedRegion {
  pub base: u64,
  pub size: u64,
  pub reason: String,
}

/// What a build did.
#[derive(Debug, Clone, Default)]
pub struct BuildReport {
  pub regions: usize,
  pub edges: u64,
  pub bytes_walked: u64,
  pub skipped: Vec<SkippedRegion>,
  pub truncated: bool,
  pub elapsed_ms: u128,
}

/// A built map: region table, reverse index, and what it took to get it.
#[derive(Debug, Clone)]
pub struct PointerMap {
  pub set: RegionSet,
  pub index: PointerIndex,
  pub report: BuildReport,
  pub built_at: SystemTime,
  /// Module table captured with the map, so a loaded map can be re-anchored.
  pub modules: Vec<(String, u64, u64)>,
}

impl PointerMap {
  pub fn bytes(&self) -> usize { self.index.bytes() }

  /// Drop the parts that cannot survive a restart (anonymous roots).
  pub fn retain_stable(&mut self) {
    let stable: Vec<bool> = self.set.regions.iter().map(|r| r.anchor.is_static()).collect();
    self.index.edges.retain(|e| stable.get(e.region as usize).copied().unwrap_or(false));
    let mut edges = std::mem::take(&mut self.index.edges);
    self.index = PointerIndex::build(&mut edges, self.set.len());
  }
}

/// Build a map.  `cancel` is polled between batches; `progress` is called once
/// per batch on the calling thread.
pub fn build(
  proc: &Process,
  opts: &BuildOptions,
  cancel: &Arc<AtomicBool>,
  progress: &(dyn Fn(BuildProgress) + Sync),
) -> Result<PointerMap, String> {
  if opts.pointer_width != 4 && opts.pointer_width != 8 {
    return Err(format!("unsupported pointer width {}", opts.pointer_width));
  }
  if opts.alignment == 0 {
    return Err("alignment must be at least 1".into());
  }
  let started = Instant::now();
  let _ = mm::refresh_maps(proc, std::time::Duration::from_millis(500));

  let maps = super::region::maps_of(proc)?;
  let self_ranges: Vec<(u64, u64)> = mm::internal_self_ranges().into_iter().map(|(a, b)| (a as u64, b as u64)).collect();
  let set = RegionSet::from_maps(&maps, &opts.filter, &self_ranges, opts.bitness)?;
  let modules: Vec<(String, u64, u64)> = if opts.filter.include_images {
    pm::ModuleInfo::modules(*proc)
      .map(|m| pm::ModuleInfo::display_triples(&m).into_iter().map(|(n, b, s)| (n, b, s as u64)).collect())
      .unwrap_or_default()
  } else {
    Vec::new()
  };

  let total: u64 = walk_windows(&set, &[]).iter().map(|(a, b)| b - a).sum();
  let chunk = window_cap(opts);
  let done = AtomicU64::new(0);
  let edge_count = AtomicU64::new(0);
  let regions_done = AtomicU64::new(0);
  let mut skipped: Vec<SkippedRegion> = Vec::new();
  let mut edges: Vec<Edge> = Vec::new();
  let mut truncated = false;

  let batch = (set.regions.len() / (opts.threads.max(1) * 4)).max(1);
  for group in set.regions.chunks(batch) {
    if cancel.load(Ordering::Relaxed) {
      return Err("pointer map build cancelled".into());
    }
    let per_region: Vec<Result<Vec<Edge>, SkippedRegion>> = group
      .par_iter()
      .map(|r| scan_region(proc, &set, r, opts, chunk, cancel, &done, &edge_count))
      .collect();
    for result in per_region {
      match result {
        Ok(mut e) => edges.append(&mut e),
        Err(skip) => {
          mm::log_mm!("[ptr] skipped region {:#x}..{:#x}: {}", skip.base, skip.base + skip.size, skip.reason);
          skipped.push(skip);
        }
      }
    }
    regions_done.fetch_add(group.len() as u64, Ordering::Relaxed);

    if opts.max_edges > 0 && edges.len() as u64 >= opts.max_edges {
      edges.truncate(opts.max_edges as usize);
      truncated = true;
      mm::log_mm!("[ptr] edge ceiling reached ({}), stopping the build", opts.max_edges);
      break;
    }
    progress(BuildProgress {
      bytes_done: done.load(Ordering::Relaxed),
      bytes_total: total,
      edges: edges.len() as u64,
      regions_done: regions_done.load(Ordering::Relaxed) as usize,
      regions_total: set.regions.len(),
    });
  }

  let bytes_walked = done.load(Ordering::Relaxed);
  let index = PointerIndex::build(&mut edges, set.len());
  let report = BuildReport {
    regions: set.len(),
    edges: index.len() as u64,
    bytes_walked,
    skipped,
    truncated,
    elapsed_ms: started.elapsed().as_millis(),
  };
  mm::log_mm!(
    "[ptr] map built: {} regions, {} edges, {:.1} MiB walked in {} ms{}",
    report.regions,
    report.edges,
    bytes_walked as f64 / (1024.0 * 1024.0),
    report.elapsed_ms,
    if truncated { " (truncated)" } else { "" }
  );
  Ok(PointerMap { set, index, report, built_at: SystemTime::now(), modules })
}

fn window_cap(opts: &BuildOptions) -> usize {
  let provider = mm::provider_max_read();
  let cap = if opts.chunk > 0 { opts.chunk } else if provider > 0 { provider } else { 64 * MIB };
  cap.clamp(0x1000, WINDOW_CAP_CEIL)
}

/// Probe a slab start; a dead reserve rejects the first byte.
fn slab_readable(proc: &Process, base: u64) -> bool { mm::read(proc, base as usize, 1).is_ok() }

#[allow(clippy::too_many_arguments)]
fn scan_region(
  proc: &Process,
  set: &RegionSet,
  region: &Region,
  opts: &BuildOptions,
  chunk: usize,
  cancel: &Arc<AtomicBool>,
  done: &AtomicU64,
  edges: &AtomicU64,
) -> Result<Vec<Edge>, SkippedRegion> {
  let skip = |reason: &str| SkippedRegion { base: region.base, size: region.size, reason: reason.to_string() };
  let width = opts.pointer_width as u64;
  let align = opts.alignment.max(1);

  if region.size < width {
    return Ok(Vec::new());
  }
  if opts.filter.resident_only {
    // Walk the region slab by slab and drop slabs that reject their first
    // byte, so an uncommitted reserve costs one read instead of thousands.
    let mut out = Vec::new();
    let mut slab = region.base;
    let mut failures = 0usize;
    let mut slabs = 0usize;
    while slab < region.end() {
      if cancel.load(Ordering::Relaxed) {
        return Ok(out);
      }
      let end = region.base + region.size;
      let slab_end = (slab + PROBE_SLAB).min(end);
      slabs += 1;
      if slab_readable(proc, slab) {
        out.extend(scan_span(proc, set, slab, slab_end, opts, chunk, cancel, done, edges, align, width));
      } else {
        failures += 1;
      }
      slab = slab_end;
    }
    if failures > 0 && failures == slabs {
      return Err(skip("no committed pages (resident-only)"));
    }
    if failures > 0 {
      mm::log_mm!("[ptr] {:#x}..{:#x}: {} of {} slabs unreadable, skipped", region.base, region.end(), failures, slabs);
    }
    return Ok(out);
  }

  Ok(scan_span(proc, set, region.base, region.end(), opts, chunk, cancel, done, edges, align, width))
}

#[allow(clippy::too_many_arguments)]
fn scan_span(
  proc: &Process,
  set: &RegionSet,
  start: u64,
  end: u64,
  opts: &BuildOptions,
  chunk: usize,
  cancel: &Arc<AtomicBool>,
  done: &AtomicU64,
  edge_counter: &AtomicU64,
  align: u64,
  width: u64,
) -> Vec<Edge> {
  let mut out: Vec<Edge> = Vec::new();
  let real_end = end as usize;
  let ok = || !cancel.load(Ordering::Relaxed) && mm::internal_provider_ok();
  let needle = width as usize;

  for window in mm::segment_windows(start as usize, real_end, chunk, needle) {
    if cancel.load(Ordering::Relaxed) {
      break;
    }
    let Some((buf, unreadable)) = mm::read_salvaged(proc, window.offset, window.size, 0, &ok) else {
      break;
    };
    if unreadable > 0 {
      mm::log_mm!("[ptr] partial read at {:#x} ({} of {} bytes unreadable)", window.offset, unreadable, window.size);
    }
    let base = window.offset as u64;
    let first = align_up(base.max(window.frontier as u64), align);
    let last = base + buf.len() as u64;
    let mut slot = first;
    while slot + width <= last {
      let at = (slot - base) as usize;
      let value = read_slot(&buf[at..at + width as usize], width);
      if value != 0 {
        if let Some(target) = set.find(value) {
          let source = set.find(slot);
          if let Some(source) = source {
            if source.id != target.id || value != slot {
              let e = Edge {
                region: source.id,
                target_region: target.id,
                slot: (slot - source.base) as u32,
                target_off: (value - target.base) as u32,
              };
              out.push(e);
              edge_counter.fetch_add(1, Ordering::Relaxed);
              if opts.max_edges > 0 && out.len() as u64 >= opts.max_edges {
                done.fetch_add(buf.len() as u64, Ordering::Relaxed);
                return out;
              }
            }
          }
        }
      }
      slot += align;
    }
    done.fetch_add(buf.len() as u64, Ordering::Relaxed);
  }
  out
}

fn align_up(value: u64, align: u64) -> u64 {
  if align <= 1 {
    value
  } else {
    value.div_ceil(align) * align
  }
}

fn read_slot(bytes: &[u8], width: u64) -> u64 {
  match width {
    4 => u32::from_bytes(bytes, Endian::Little) as u64,
    8 => u64::from_bytes(bytes, Endian::Little),
    _ => 0,
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn align_up_rounds_forward() {
    assert_eq!(align_up(0x1001, 8), 0x1008);
    assert_eq!(align_up(0x1000, 8), 0x1000);
    assert_eq!(align_up(0x1001, 1), 0x1001);
    assert_eq!(align_up(0, 4), 0);
  }

  #[test]
  fn slot_decoding_is_little_endian() {
    assert_eq!(read_slot(&[0x78, 0x56, 0x34, 0x12], 4), 0x1234_5678);
    assert_eq!(read_slot(&[0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01], 8), 0x0102_0304_0506_0708);
  }

  #[test]
  fn for_bitness_sets_width_and_alignment() {
    let o = BuildOptions::for_bitness(32);
    assert_eq!(o.pointer_width, 4);
    assert_eq!(o.alignment, 4);
    let o = BuildOptions::for_bitness(64);
    assert_eq!(o.pointer_width, 8);
    assert_eq!(o.alignment, 8);
  }

  #[test]
  fn build_rejects_bad_width_and_alignment() {
    let proc = common::Process::default();
    let cancel = Arc::new(AtomicBool::new(false));
    let mut o = BuildOptions::default();
    o.pointer_width = 3;
    assert!(build(&proc, &o, &cancel, &|_| {}).is_err());
    let mut o = BuildOptions::default();
    o.alignment = 0;
    assert!(build(&proc, &o, &cancel, &|_| {}).is_err());
  }
}
