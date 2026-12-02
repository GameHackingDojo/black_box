//! Region table for pointer work: every readable mapping, classified by what it
//! is anchored to.
//!
//! A pointer map only survives a restart because its region table does: an edge
//! is `(region, offset) → (region, offset)`, so a module that loads at a
//! different base shifts the whole graph instead of invalidating it.  The
//! classification below is therefore the load-bearing part of the format, not
//! decoration — anything that cannot be anchored honestly is marked
//! [`RegionAnchor::Absolute`] and becomes runtime-only.

use common::Process;
use mm::{MemoryMap, coalesce_overlaps, subtract_ranges};
use std::collections::HashMap;

/// What a region is anchored to, i.e. what makes its addresses meaningful in a
/// later session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegionAnchor {
  /// A file-backed mapping inside an image.  `offset` is the region's byte
  /// offset from the image base, so `image_base + offset` is the region start
  /// in any session.
  Image { name: String, offset: u64 },
  /// A thread stack.  Restart-stable only when the caller opts into treating
  /// stacks as static.
  Stack,
  /// Anonymous private memory: heap, arena, JIT buffer.
  Private,
  /// Anything else (vdso, shared anonymous, unusual flags).  Not restart-stable.
  Absolute,
}

impl RegionAnchor {
  /// Stable across a restart?  Module-relative data is, anonymous data is not.
  pub fn is_static(&self) -> bool { matches!(self, RegionAnchor::Image { .. }) }

  /// Short tag used by the on-disk format.
  pub fn tag(&self) -> u8 {
    match self {
      RegionAnchor::Image { .. } => 0,
      RegionAnchor::Stack => 1,
      RegionAnchor::Private => 2,
      RegionAnchor::Absolute => 3,
    }
  }
}

/// One readable region of the target.
#[derive(Debug, Clone)]
pub struct Region {
  pub id: u16,
  pub base: u64,
  pub size: u64,
  pub perms: String,
  pub anchor: RegionAnchor,
}

impl Region {
  pub fn end(&self) -> u64 { self.base.saturating_add(self.size) }
  pub fn contains(&self, addr: u64) -> bool { addr >= self.base && addr < self.end() }
  pub fn is_writable(&self) -> bool { self.perms.contains('w') }
}

/// Which regions take part in a scan.
#[derive(Debug, Clone)]
pub struct RegionFilter {
  /// Only regions the target can write: a pointer that can never change is not
  /// a pointer the target uses.
  pub writable_only: bool,
  /// Include file-backed image regions as *sources* of edges.  Turning this off
  /// makes the map heap-only (CE: "only allow static and heap addresses in the
  /// path" with modules excluded).
  pub include_images: bool,
  /// Skip the target's own system images (`ld.so`, `libc`, `ntdll`…) as edge
  /// sources.
  pub include_system_images: bool,
  /// Restrict the whole table to one address window.
  pub window: Option<(u64, u64)>,
  /// Walk only committed pages (probe the first byte of every slab and drop
  /// dead reserves instead of reading them page by page).
  pub resident_only: bool,
}

impl Default for RegionFilter {
  fn default() -> Self {
    Self { writable_only: false, include_images: true, include_system_images: false, window: None, resident_only: true }
  }
}

/// The region table plus everything needed to map an address to an anchor.
#[derive(Debug, Clone, Default)]
pub struct RegionSet {
  pub regions: Vec<Region>,
  pub bitness: u32,
  pub pointer_width: u8,
}

fn basename(path: &str) -> String {
  std::path::Path::new(path)
    .file_name()
    .map(|n| n.to_string_lossy().to_string())
    .unwrap_or_else(|| path.to_string())
}

/// System images are anchor points but never interesting pointer sources.
fn is_system_image(name: &str) -> bool {
  const SYSTEM: &[&str] = &[
    "libc.so.6", "libm.so.6", "libpthread.so.0", "libdl.so.2", "librt.so.1", "ld-linux-x86-64.so.2", "ld-linux.so.2", "libgcc_s.so.1",
    "libstdc++.so.6", "libX11.so.6", "libwayland-client.so.0", "libgio-2.0.so.0", "libglib-2.0.so.0", "libgobject-2.0.so.0",
    "libgtk-4.so.1", "libgdk_pixbuf-2.0.so.0", "ntdll.so", "kernel32.so", "user32.so", "kernelbase.so",
  ];
  let lower = name.to_ascii_lowercase();
  SYSTEM.iter().any(|s| lower == *s || lower.starts_with(&format!("{s}."))) || lower.starts_with("libc.so") || lower.starts_with("ld-linux")
}

impl RegionSet {
  /// Build the table from a live map list, dropping the ranges the debugger
  /// itself owns (the probe's shared channel must never look like target data).
  pub fn from_maps(maps: &[MemoryMap], filter: &RegionFilter, self_ranges: &[(u64, u64)], bitness: u32) -> Result<Self, String> {
    let pointer_width = if bitness == 32 { 4 } else { 8 };

    let mut image_bases: HashMap<String, u64> = HashMap::new();
    for m in maps {
      if let Some(path) = image_path(m) {
        let entry = image_bases.entry(path).or_insert(m.address.0 as u64);
        *entry = (*entry).min(m.address.0 as u64);
      }
    }

    let modules: Vec<pm::ModuleInfo> = if filter.include_images {
      let rows: Vec<pm::MapSpan> = maps
        .iter()
        .map(|m| pm::MapSpan {
          start: m.address.0,
          end: m.address.1,
          file_off: m.offset,
          shared: m.perms.as_bytes().get(3) == Some(&b's'),
          path: m.pathname.clone(),
        })
        .collect();
      pm::ModuleInfo::module_spans_from_rows(&rows)
    } else {
      Vec::new()
    };
    let excluded: Vec<(usize, usize)> = self_ranges.iter().map(|&(a, b)| (a as usize, b as usize)).collect();
    let mut regions: Vec<Region> = Vec::new();
    for m in maps {
      if !m.perms.contains('r') {
        continue;
      }
      if filter.writable_only && !m.perms.contains('w') {
        continue;
      }
      let anchor = classify(m, &image_bases);
      if matches!(anchor, RegionAnchor::Image { .. }) {
        if !filter.include_images {
          continue;
        }
        if !filter.include_system_images {
          if let RegionAnchor::Image { name, .. } = &anchor {
            if is_system_image(name) {
              continue;
            }
          }
        }
      }
      let module_base = if matches!(anchor, RegionAnchor::Image { .. }) {
        None
      } else {
        image_module_base(m, &modules, filter.include_system_images)
      };
      let (start, end) = m.address;
      let mut pieces = vec![(start, end)];
      if !excluded.is_empty() {
        pieces = subtract_ranges(pieces, &excluded);
      }
      for (a, b) in pieces {
        if b <= a {
          continue;
        }
        let (a, b) = (a as u64, b as u64);
        if let Some((lo, hi)) = filter.window {
          let a2 = a.max(lo);
          let b2 = b.min(hi);
          if a2 >= b2 {
            continue;
          }
          let mut r = Region { id: 0, base: a2, size: b2 - a2, perms: m.perms.clone(), anchor: anchor.clone() };
          r.anchor = reanchor(m, &image_bases, r.base);
          if !matches!(r.anchor, RegionAnchor::Image { .. }) {
            if let Some((name, base)) = &module_base {
              r.anchor = RegionAnchor::Image { name: name.clone(), offset: (r.base as u64).saturating_sub(*base) };
            }
          }
          regions.push(r);
        } else {
          let mut r = Region { id: 0, base: a, size: b - a, perms: m.perms.clone(), anchor: anchor.clone() };
          r.anchor = reanchor(m, &image_bases, r.base);
          if !matches!(r.anchor, RegionAnchor::Image { .. }) {
            if let Some((name, base)) = &module_base {
              r.anchor = RegionAnchor::Image { name: name.clone(), offset: (r.base as u64).saturating_sub(*base) };
            }
          }
          regions.push(r);
        }
      }
    }

    regions.sort_by_key(|r| r.base);
    let merged = merge_touching(regions);
    if merged.len() > u16::MAX as usize {
      return Err(format!("too many regions for a pointer map ({} > {})", merged.len(), u16::MAX));
    }
    let mut regions = merged;
    for (i, r) in regions.iter_mut().enumerate() {
      r.id = i as u16;
    }
    Ok(Self { regions, bitness, pointer_width })
  }

  pub fn len(&self) -> usize { self.regions.len() }
  pub fn is_empty(&self) -> bool { self.regions.is_empty() }

  /// Rebuild a table from a stored region list (map load).  Image bases are
  /// recovered from the anchors themselves, so nothing else needs storing.
  pub fn from_regions(regions: Vec<Region>, bitness: u32, pointer_width: u8) -> Self {
    Self { regions, bitness, pointer_width }
  }

  /// Total bytes the table covers.
  pub fn bytes(&self) -> u64 { self.regions.iter().map(|r| r.size).sum() }

  /// Region containing `addr`, by binary search over the sorted table.
  pub fn find(&self, addr: u64) -> Option<&Region> {
    let idx = self.regions.partition_point(|r| r.base <= addr);
    if idx == 0 {
      return None;
    }
    let r = &self.regions[idx - 1];
    if addr < r.end() { Some(r) } else { None }
  }

  pub fn region(&self, id: u16) -> Option<&Region> { self.regions.get(id as usize) }

  /// Absolute address of `offset` inside region `id`.
  pub fn address(&self, id: u16, offset: u64) -> Option<u64> { self.region(id).map(|r| r.base + offset) }

  /// Classify an address for path roots: module-relative when it lives in an
  /// image, otherwise nothing.
  pub fn static_base(&self, addr: u64, stacks_as_static: bool) -> Option<crate::ptr::path::PathBase> {
    let r = self.find(addr)?;
    match &r.anchor {
      RegionAnchor::Image { name, offset } => Some(crate::ptr::path::PathBase::Module { name: name.clone(), offset: offset + (addr - r.base) }),
      RegionAnchor::Stack if stacks_as_static => Some(crate::ptr::path::PathBase::Absolute(addr)),
      _ => None,
    }
  }

  /// Re-anchor every region against a fresh map list, keeping ids stable.
  ///
  /// Used when a map file is loaded into a target that has restarted: matching
  /// by `(anchor, offset)` means a module's new base is picked up without
  /// touching the edges at all.
  pub fn rebase(&mut self, maps: &[MemoryMap]) -> usize {
    let mut image_bases: HashMap<String, u64> = HashMap::new();
    for m in maps {
      if let Some(path) = image_path(m) {
        let entry = image_bases.entry(path).or_insert(m.address.0 as u64);
        *entry = (*entry).min(m.address.0 as u64);
      }
    }
    let mut matched = 0usize;
    for r in &mut self.regions {
      let anchor_name = match &r.anchor {
        RegionAnchor::Image { name, .. } => Some(name.clone()),
        _ => None,
      };
      if let Some(name) = anchor_name {
        if let Some(base) = image_bases.iter().find(|(p, _)| basename(p) == name).map(|(_, b)| *b) {
          if let RegionAnchor::Image { offset, .. } = r.anchor {
            r.base = base + offset;
            matched += 1;
          }
        }
      }
    }
    matched
  }

  /// Whether a region's anchor survives a restart.
  pub fn is_static_region(&self, id: u16) -> bool { self.region(id).map(|r| r.anchor.is_static()).unwrap_or(false) }
}

fn image_path(m: &MemoryMap) -> Option<String> {
  let p = m.pathname.as_ref()?;
  if p.starts_with('[') || p.starts_with("/memfd:") || p.starts_with("memfd:") || p.starts_with("/dev/") {
    return None;
  }
  if p.contains(" (deleted)") {
    return None;
  }
  Some(p.clone())
}

fn is_stack(m: &MemoryMap) -> bool {
  m.pathname.as_deref().map(|p| p.starts_with("[stack")).unwrap_or(false)
}

fn classify(m: &MemoryMap, image_bases: &HashMap<String, u64>) -> RegionAnchor {
  if is_stack(m) {
    return RegionAnchor::Stack;
  }
  match image_path(m) {
    Some(path) => {
      let name = basename(&path);
      let base = image_bases.get(&path).copied().unwrap_or(m.address.0 as u64);
      RegionAnchor::Image { name, offset: (m.address.0 as u64).saturating_sub(base) }
    }
    None => {
      if m.pathname.as_deref().map(|p| p == "[heap]").unwrap_or(false) || m.is_anonymous() || m.pathname.is_none() {
        RegionAnchor::Private
      } else {
        RegionAnchor::Absolute
      }
    }
  }
}

fn reanchor(m: &MemoryMap, image_bases: &HashMap<String, u64>, base: u64) -> RegionAnchor {
  match classify(m, image_bases) {
    RegionAnchor::Image { name, .. } => {
      let img_base = image_path(m).and_then(|p| image_bases.get(&p).copied()).unwrap_or(base);
      RegionAnchor::Image { name, offset: base.saturating_sub(img_base) }
    }
    other => other,
  }
}

fn image_module_base(m: &MemoryMap, modules: &[pm::ModuleInfo], include_system_images: bool) -> Option<(String, u64)> {
  let start = m.address.0 as u64;
  let end = m.address.1 as u64;
  modules
    .iter()
    .find(|module| {
      let base = module.address as u64;
      let module_end = base.saturating_add(module.size as u64);
      base <= start && end <= module_end
    })
    .and_then(|module| {
      if !include_system_images && is_system_image(&module.name) {
        return None;
      }
      Some((module.name.clone(), module.address as u64))
    })
}

fn merge_touching(regions: Vec<Region>) -> Vec<Region> {
  let mut out: Vec<Region> = Vec::with_capacity(regions.len());
  for r in regions {
    match out.last_mut() {
      Some(last) if last.end() == r.base && last.anchor == r.anchor && last.perms == r.perms => {
        last.size += r.size;
      }
      _ => out.push(r),
    }
  }
  // The sort is by base; overlapping regions can only come from the map list
  // itself, so normalise them with the shared coalescer semantics.
  let ranges: Vec<(usize, usize)> = out.iter().map(|r| (r.base as usize, r.end() as usize)).collect();
  if ranges.iter().any(|(a, b)| a >= b) {
    out.retain(|r| r.size > 0);
  }
  out
}

/// The address windows a build should walk: the region table minus anything the
/// caller wants excluded, coalesced so adjacent regions read once.
pub fn walk_windows(set: &RegionSet, extra_exclude: &[(u64, u64)]) -> Vec<(u64, u64)> {
  let mut ranges: Vec<(usize, usize)> = set.regions.iter().map(|r| (r.base as usize, r.end() as usize)).collect();
  if !extra_exclude.is_empty() {
    let ex: Vec<(usize, usize)> = extra_exclude.iter().map(|&(a, b)| (a as usize, b as usize)).collect();
    ranges = subtract_ranges(ranges, &ex);
  }
  coalesce_overlaps(ranges).into_iter().map(|(a, b)| (a as u64, b as u64)).collect()
}

/// Convenience: are all `addr`s inside the set?  Used to reject stale edges.
pub fn all_mapped(set: &RegionSet, addrs: &[u64]) -> bool { addrs.iter().all(|a| set.find(*a).is_some()) }

/// Maps for the attached process, through the selected operation mode.
pub fn maps_of(proc: &Process) -> Result<Vec<MemoryMap>, String> {
  mm::maps(proc, mm::MapsGroup::Used).map(|d| d.into_iter().collect()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
  use super::*;
  use mm::MemoryMap;

  fn map(start: usize, end: usize, perms: &str, path: Option<&str>, flags: i32) -> MemoryMap {
    MemoryMap::new((start, end), perms, 0, "00:00", 0, path.map(|s| s.to_string()), flags, true)
  }

  fn image_bases(maps: &[MemoryMap]) -> HashMap<String, u64> {
    let mut out = HashMap::new();
    for m in maps {
      if let Some(p) = image_path(m) {
        let e = out.entry(p).or_insert(m.address.0 as u64);
        *e = (*e).min(m.address.0 as u64);
      }
    }
    out
  }

  #[test]
  fn image_regions_carry_image_relative_offsets() {
    let maps = vec![
      map(0x400000, 0x401000, "r--p", Some("/games/app.exe"), 2),
      map(0x401000, 0x410000, "r-xp", Some("/games/app.exe"), 2),
      map(0x410000, 0x420000, "rw-p", Some("/games/app.exe"), 2),
    ];
    let bases = image_bases(&maps);
    let a = classify(&maps[2], &bases);
    assert_eq!(a, RegionAnchor::Image { name: "app.exe".into(), offset: 0x10000 });
  }

  #[test]
  fn pathless_region_inside_a_module_span_is_image_anchored() {
    let maps = vec![map(0xA2B000, 0xA2C000, "rw-p", None, 2)];
    let modules = vec![pm::ModuleInfo { name: "generals.exe".into(), path: Some("/games/generals.exe".into()), address: 0x400000, size: 0x700000 }];
    assert_eq!(image_module_base(&maps[0], &modules, false), Some(("generals.exe".into(), 0x400000)));
  }

  #[test]
  fn system_module_spans_keep_the_existing_filter() {
    let maps = vec![map(0xA2B000, 0xA2C000, "rw-p", None, 2)];
    let modules = vec![pm::ModuleInfo { name: "libc.so.6".into(), path: Some("/lib/libc.so.6".into()), address: 0x400000, size: 0x700000 }];
    assert_eq!(image_module_base(&maps[0], &modules, false), None);
    assert_eq!(image_module_base(&maps[0], &modules, true), Some(("libc.so.6".into(), 0x400000)));
  }

  #[test]
  fn heap_and_stack_are_distinguished() {
    let maps = vec![
      map(0x1000, 0x2000, "rw-p", Some("[heap]"), 2),
      map(0x3000, 0x4000, "rw-p", Some("[stack]"), 2),
    ];
    let bases = image_bases(&maps);
    assert_eq!(classify(&maps[0], &bases), RegionAnchor::Private);
    assert_eq!(classify(&maps[1], &bases), RegionAnchor::Stack);
  }

  #[test]
  fn anonymous_is_private_not_absolute() {
    let maps = vec![map(0x1000, 0x2000, "rw-p", None, 2)];
    let bases = image_bases(&maps);
    assert_eq!(classify(&maps[0], &bases), RegionAnchor::Private);
  }

  #[test]
  fn table_sorts_and_finds() {
    let maps = vec![
      map(0x3000, 0x4000, "rw-p", None, 2),
      map(0x1000, 0x2000, "rw-p", None, 2),
    ];
    let set = RegionSet::from_maps(&maps, &RegionFilter::default(), &[], 64).unwrap();
    assert_eq!(set.len(), 2);
    assert_eq!(set.regions[0].base, 0x1000);
    assert_eq!(set.find(0x1500).unwrap().base, 0x1000);
    assert!(set.find(0x5000).is_none());
    assert!(set.find(0x0).is_none());
  }

  #[test]
  fn self_ranges_are_excluded() {
    let maps = vec![map(0x1000, 0x4000, "rw-p", None, 2)];
    let set = RegionSet::from_maps(&maps, &RegionFilter::default(), &[(0x1800, 0x2000)], 64).unwrap();
    assert_eq!(set.len(), 2);
    assert_eq!((set.regions[0].base, set.regions[0].size), (0x1000, 0x800));
    assert_eq!((set.regions[1].base, set.regions[1].size), (0x2000, 0x2000));
  }

  #[test]
  fn system_images_can_be_excluded() {
    let maps = vec![
      map(0x1000, 0x2000, "rw-p", Some("/usr/lib/libc.so.6"), 2),
      map(0x3000, 0x4000, "rw-p", Some("/games/app.exe"), 2),
    ];
    let set = RegionSet::from_maps(&maps, &RegionFilter::default(), &[], 64).unwrap();
    assert_eq!(set.len(), 1);
    assert_eq!(set.regions[0].base, 0x3000);
  }

  #[test]
  fn adjacent_same_anchor_regions_merge() {
    let maps = vec![
      map(0x1000, 0x2000, "rw-p", Some("[heap]"), 2),
      map(0x2000, 0x3000, "rw-p", Some("[heap]"), 2),
    ];
    let set = RegionSet::from_maps(&maps, &RegionFilter::default(), &[], 64).unwrap();
    assert_eq!(set.len(), 1);
    assert_eq!(set.regions[0].size, 0x2000);
  }

  #[test]
  fn static_base_reports_module_offset() {
    let maps = vec![map(0x400000, 0x410000, "rw-p", Some("/games/app.exe"), 2)];
    let set = RegionSet::from_maps(&maps, &RegionFilter::default(), &[], 64).unwrap();
    match set.static_base(0x400100, false) {
      Some(crate::ptr::path::PathBase::Module { name, offset }) => {
        assert_eq!(name, "app.exe");
        assert_eq!(offset, 0x100);
      }
      other => panic!("expected module base, got {other:?}"),
    }
    assert!(set.static_base(0x400100, false).is_some());
  }

  #[test]
  fn heap_has_no_static_base() {
    let maps = vec![map(0x1000, 0x2000, "rw-p", Some("[heap]"), 2)];
    let set = RegionSet::from_maps(&maps, &RegionFilter::default(), &[], 64).unwrap();
    assert!(set.static_base(0x1000, false).is_none());
  }

  #[test]
  fn walk_windows_coalesces_across_regions() {
    let maps = vec![
      map(0x1000, 0x2000, "rw-p", None, 2),
      map(0x2000, 0x3000, "rw-p", Some("[heap]"), 2),
    ];
    let set = RegionSet::from_maps(&maps, &RegionFilter::default(), &[], 64).unwrap();
    assert_eq!(walk_windows(&set, &[]), vec![(0x1000, 0x3000)]);
  }
}
