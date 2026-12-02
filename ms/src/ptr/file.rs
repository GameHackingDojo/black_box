//! The on-disk pointer-map format.
//!
//! A map is worth saving only because it can be loaded into a *different
//! session* of the same target: regions are stored by anchor (module name plus
//! image-relative offset), not by absolute address, so a module that moves is
//! re-anchored on load and the edges keep pointing where they pointed.  Edges
//! are compressed in chunks, because a map of a large target is tens of millions
//! of 12-byte records and compresses extremely well (they are highly repetitive
//! small integers).
//!
//! The format is versioned from the first byte.  Loading rejects a version it
//! does not know rather than guessing, and validates every count and region id
//! before allocating anything derived from it.

use super::build::{BuildReport, PointerMap};
use super::edge::{Edge, PointerIndex};
use super::region::{Region, RegionAnchor, RegionSet};
use std::path::Path;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// File magic.  Four bytes so a truncated file fails immediately.
pub const MAGIC: [u8; 4] = *b"MPTR";
/// Current format version.
pub const VERSION: u32 = 1;

const EDGES_PER_CHUNK: usize = 256 * 1024;
const EDGE_WIRE: usize = 12;

/// Write `map` to `path`.
pub fn save(map: &PointerMap, path: impl AsRef<Path>) -> Result<(), String> {
  let bytes = to_bytes(map);
  let path = path.as_ref();
  let tmp = path.with_extension("mptr.tmp");
  std::fs::write(&tmp, &bytes).map_err(|e| format!("write {}: {e}", tmp.display()))?;
  std::fs::rename(&tmp, path).map_err(|e| format!("rename onto {}: {e}", path.display()))?;
  let _ = mm::log_mm!(
    "[ptr] map saved to {}: {} regions, {} edges, {:.1} KiB",
    path.display(),
    map.set.len(),
    map.index.len(),
    bytes.len() as f64 / 1024.0
  );
  Ok(())
}

/// Read a map from `path`.
pub fn load(path: impl AsRef<Path>) -> Result<PointerMap, String> {
  let path = path.as_ref();
  let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
  let map = from_bytes(&bytes)?;
  let _ = mm::log_mm!(
    "[ptr] map loaded from {}: {} regions, {} edges",
    path.display(),
    map.set.len(),
    map.index.len()
  );
  Ok(map)
}

/// Serialise a map.  Split out from [`save`] so it is testable without a file.
pub fn to_bytes(map: &PointerMap) -> Vec<u8> {
  let mut w = Writer::default();
  w.bytes(&MAGIC);
  w.u32(VERSION);
  w.u32(map.set.bitness);
  w.u8(map.set.pointer_width);
  let (secs, nanos) = unix_parts(map.built_at);
  w.u64(secs);
  w.u32(nanos);
  w.u64(map.report.bytes_walked);
  w.u32(map.set.len() as u32);
  w.u32(map.modules.len() as u32);
  w.u64(map.index.len() as u64);
  for r in &map.set.regions {
    w.u64(r.base);
    w.u64(r.size);
    w.u8(r.anchor.tag());
    w.string(&r.perms);
    match &r.anchor {
      RegionAnchor::Image { name, offset } => {
        w.string(name);
        w.u64(*offset);
      }
      _ => {
        w.string("");
        w.u64(0);
      }
    }
  }
  for (name, base, size) in &map.modules {
    w.string(name);
    w.u64(*base);
    w.u64(*size);
  }
  for chunk in map.index.edges.chunks(EDGES_PER_CHUNK) {
    let mut raw = Vec::with_capacity(chunk.len() * EDGE_WIRE);
    for e in chunk {
      raw.extend_from_slice(&e.region.to_le_bytes());
      raw.extend_from_slice(&e.target_region.to_le_bytes());
      raw.extend_from_slice(&e.slot.to_le_bytes());
      raw.extend_from_slice(&e.target_off.to_le_bytes());
    }
    let packed = lz4_flex::compress_prepend_size(&raw);
    w.u32(raw.len() as u32);
    w.u32(packed.len() as u32);
    w.bytes(&packed);
  }
  w.0
}

/// Deserialise a map, validating structure before allocating.
pub fn from_bytes(bytes: &[u8]) -> Result<PointerMap, String> {
  let mut r = Reader { buf: bytes, pos: 0 };
  if r.take(4)? != MAGIC {
    return Err("not a pointer map (bad magic)".into());
  }
  let version = r.u32()?;
  if version != VERSION {
    return Err(format!("unsupported pointer map version {version} (expected {VERSION})"));
  }
  let bitness = r.u32()?;
  let pointer_width = r.u8()?;
  if bitness != 32 && bitness != 64 {
    return Err(format!("pointer map declares unsupported bitness {bitness}"));
  }
  if pointer_width != 4 && pointer_width != 8 {
    return Err(format!("pointer map declares unsupported pointer width {pointer_width}"));
  }
  let secs = r.u64()?;
  let nanos = r.u32()?;
  let bytes_walked = r.u64()?;
  let region_count = r.u32()? as usize;
  let module_count = r.u32()? as usize;
  let edge_count = r.u64()? as usize;
  if region_count > u16::MAX as usize + 1 {
    return Err(format!("pointer map declares {region_count} regions (ceiling {})", u16::MAX as usize + 1));
  }
  if region_count > 0 && region_count.saturating_mul(64) > bytes.len() {
    return Err("pointer map region count exceeds file size".into());
  }

  let mut regions = Vec::with_capacity(region_count);
  for id in 0..region_count {
    let base = r.u64()?;
    let size = r.u64()?;
    let tag = r.u8()?;
    let perms = r.string()?;
    let name = r.string()?;
    let offset = r.u64()?;
    let anchor = match tag {
      0 => RegionAnchor::Image { name, offset },
      1 => RegionAnchor::Stack,
      2 => RegionAnchor::Private,
      3 => RegionAnchor::Absolute,
      other => return Err(format!("pointer map region {id} has unknown anchor tag {other}")),
    };
    regions.push(Region { id: id as u16, base, size, perms, anchor });
  }

  let mut modules = Vec::with_capacity(module_count.min(1 << 16));
  for _ in 0..module_count {
    let name = r.string()?;
    let base = r.u64()?;
    let size = r.u64()?;
    modules.push((name, base, size));
  }

  let mut edges: Vec<Edge> = Vec::with_capacity(edge_count.min(1 << 22));
  while edges.len() < edge_count {
    let raw_len = r.u32()? as usize;
    let packed_len = r.u32()? as usize;
    if raw_len == 0 || raw_len % EDGE_WIRE != 0 {
      return Err(format!("pointer map edge chunk declares invalid raw length {raw_len}"));
    }
    let packed = r.take(packed_len)?;
    let raw = lz4_flex::decompress_size_prepended(packed).map_err(|e| format!("pointer map edge chunk: {e}"))?;
    if raw.len() != raw_len {
      return Err(format!("pointer map edge chunk decompressed to {} bytes, expected {raw_len}", raw.len()));
    }
    let want = edge_count - edges.len();
    let in_chunk = raw_len / EDGE_WIRE;
    if in_chunk > want {
      return Err("pointer map edge chunk overruns the declared edge count".into());
    }
    for rec in raw.chunks_exact(EDGE_WIRE) {
      let edge = Edge {
        region: u16::from_le_bytes([rec[0], rec[1]]),
        target_region: u16::from_le_bytes([rec[2], rec[3]]),
        slot: u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]),
        target_off: u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]),
      };
      if edge.region as usize >= region_count || edge.target_region as usize >= region_count {
        return Err(format!("pointer map edge names out-of-range region {}/{}", edge.region, edge.target_region));
      }
      if let Some(region) = regions.get(edge.region as usize) {
        if edge.slot as u64 + pointer_width as u64 > region.size {
          return Err(format!("pointer map edge slot {:#x} lies outside region {}", edge.slot, edge.region));
        }
      }
      edges.push(edge);
    }
  }
  if edges.len() != edge_count {
    return Err(format!("pointer map declares {edge_count} edges but stores {}", edges.len()));
  }

  let index = PointerIndex::build(&mut edges, region_count);
  let set = RegionSet::from_regions(regions, bitness, pointer_width);
  let report = BuildReport { regions: set.len(), edges: index.len() as u64, bytes_walked, ..Default::default() };
  Ok(PointerMap { set, index, report, built_at: from_unix_parts(secs, nanos), modules })
}

fn unix_parts(t: SystemTime) -> (u64, u32) {
  match t.duration_since(UNIX_EPOCH) {
    Ok(d) => (d.as_secs(), d.subsec_nanos()),
    Err(_) => (0, 0),
  }
}

fn from_unix_parts(secs: u64, nanos: u32) -> SystemTime { UNIX_EPOCH + Duration::new(secs, nanos.min(999_999_999)) }

#[derive(Default)]
struct Writer(Vec<u8>);

impl Writer {
  fn u8(&mut self, v: u8) { self.0.push(v); }
  fn u32(&mut self, v: u32) { self.0.extend_from_slice(&v.to_le_bytes()); }
  fn u64(&mut self, v: u64) { self.0.extend_from_slice(&v.to_le_bytes()); }
  fn bytes(&mut self, v: &[u8]) { self.0.extend_from_slice(v); }
  fn string(&mut self, s: &str) {
    let b = s.as_bytes();
    let n = b.len().min(u16::MAX as usize);
    self.0.extend_from_slice(&(n as u16).to_le_bytes());
    self.0.extend_from_slice(&b[..n]);
  }
}

struct Reader<'a> {
  buf: &'a [u8],
  pos: usize,
}

impl<'a> Reader<'a> {
  fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
    let end = self.pos.checked_add(n).ok_or("pointer map offset overflow")?;
    if end > self.buf.len() {
      return Err(format!("pointer map truncated at byte {} (needed {n})", self.pos));
    }
    let out = &self.buf[self.pos..end];
    self.pos = end;
    Ok(out)
  }
  fn u8(&mut self) -> Result<u8, String> { Ok(self.take(1)?[0]) }
  fn u16(&mut self) -> Result<u16, String> { Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap())) }
  fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
  fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
  fn string(&mut self) -> Result<String, String> {
    let n = self.u16()? as usize;
    Ok(String::from_utf8_lossy(self.take(n)?).to_string())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn sample_map() -> PointerMap {
    let regions = vec![
      Region { id: 0, base: 0x400000, size: 0x2000, perms: "rw-p".into(), anchor: RegionAnchor::Image { name: "app.exe".into(), offset: 0x1000 } },
      Region { id: 1, base: 0x700000, size: 0x4000, perms: "rw-p".into(), anchor: RegionAnchor::Private },
      Region { id: 2, base: 0x900000, size: 0x1000, perms: "rw-p".into(), anchor: RegionAnchor::Stack },
    ];
    let mut edges = vec![
      Edge { region: 0, slot: 0x10, target_region: 1, target_off: 0x40 },
      Edge { region: 0, slot: 0x20, target_region: 2, target_off: 0x8 },
      Edge { region: 1, slot: 0x100, target_region: 1, target_off: 0x200 },
    ];
    let index = PointerIndex::build(&mut edges, regions.len());
    let set = RegionSet::from_regions(regions, 64, 8);
    let report = BuildReport { regions: set.len(), edges: index.len() as u64, bytes_walked: 0x9000, ..Default::default() };
    PointerMap { set, index, report, built_at: UNIX_EPOCH + Duration::new(1_700_000_000, 123), modules: vec![("app.exe".into(), 0x400000, 0x2000)] }
  }

  #[test]
  fn round_trip_preserves_every_edge_and_anchor() {
    let map = sample_map();
    let bytes = to_bytes(&map);
    let loaded = from_bytes(&bytes).expect("load");
    assert_eq!(loaded.set.len(), map.set.len());
    assert_eq!(loaded.index.edges, map.index.edges);
    assert_eq!(loaded.report.bytes_walked, 0x9000);
    assert_eq!(loaded.modules, map.modules);
    assert_eq!(loaded.set.regions[0].anchor, map.set.regions[0].anchor);
    assert_eq!(loaded.set.regions[1].anchor, RegionAnchor::Private);
    assert_eq!(loaded.set.regions[2].anchor, RegionAnchor::Stack);
    assert_eq!(loaded.built_at, map.built_at);
  }

  #[test]
  fn wrong_magic_is_rejected() {
    assert!(from_bytes(b"XXXX").is_err());
  }

  #[test]
  fn truncated_file_is_rejected() {
    let bytes = to_bytes(&sample_map());
    for cut in [4usize, 12, 30, bytes.len() - 1] {
      assert!(from_bytes(&bytes[..cut]).is_err(), "cut at {cut} should fail");
    }
  }

  #[test]
  fn unknown_version_is_rejected() {
    let mut bytes = to_bytes(&sample_map());
    bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
    assert!(from_bytes(&bytes).is_err());
  }

  #[test]
  fn unsupported_pointer_width_is_rejected() {
    let mut bytes = to_bytes(&sample_map());
    bytes[12] = 3;
    assert!(from_bytes(&bytes).is_err());
  }
}
