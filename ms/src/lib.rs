mod os;
pub mod ptr;
mod range;

pub use range::*;
use bitflags::bitflags;
use bytemuck_derive::{Pod, Zeroable};
use common::{Process, SigWildcard, ToBytes, VType};
use derive_more::derive::Display;
use memchr::memmem;
use mm;
use mm::{coalesce_overlaps, read_salvaged, segment_windows, subtract_ranges};
use num_format::{Locale, ToFormattedString};
use pm;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::{env, fs::{self, File}, io::{BufReader, Read, Seek, SeekFrom, Write}, path::PathBuf};
use strum_macros::EnumIter;

// ── Varint encoding (unsigned LEB128) ────────────────────────────────────

#[inline]
fn varint_encode(mut value: u64, buf: &mut Vec<u8>) {
    loop {
        if value < 0x80 {
            buf.push(value as u8);
            return;
        }
        buf.push((value as u8 & 0x7f) | 0x80);
        value >>= 7;
    }
}

#[inline]
fn varint_decode(buf: &[u8], offset: &mut usize) -> u64 {
    let mut result = 0u64;
    let mut shift = 0;
    loop {
        let byte = buf[*offset];
        *offset += 1;
        result |= ((byte & 0x7f) as u64) << shift;
        if byte & 0x80 == 0 {
            return result;
        }
        shift += 7;
    }
}

// ── Scan file format constants ───────────────────────────────────────────

const SCAN_MAGIC: [u8; 4] = *b"BBMS";
const SCAN_VERSION_V1: u32 = 1;
const SCAN_VERSION_V2: u32 = 2;
const SCAN_VERSION_V3: u32 = 3;
const SCAN_FLAG_COMPRESSED: u32 = 1 << 0;
const SCAN_FLAG_SNAPSHOT: u32 = 1 << 1;

#[repr(C, packed)]
#[derive(Pod, Zeroable, Clone, Copy)]
struct FileHeaderV1 {
    magic: [u8; 4],
    version: u32,
    flags: u32,
    value_type: u32,
    entry_count: u64,
    data_offset: u64,
    compressed_size: u64,
    uncompressed_size: u64,
    _reserved: [u8; 24],
}

#[repr(C, packed)]
#[derive(Pod, Zeroable, Clone, Copy)]
struct FileHeaderV2 {
    magic: [u8; 4],           // 0
    version: u32,              // 4
    flags: u32,                // 8
    value_type: u32,           // 12
    entry_count: u64,          // 16
    scan_type: u32,            // 24
    cmp_mode: u32,             // 28
    protection: u32,           // 32
    saddress: u64,             // 36
    eaddress: u64,             // 44
    alignment: u32,            // 52
    hex: u32,                  // 56
    utf16: u32,                // 60
    case_sen: u32,             // 64
    compress: u32,             // 68 — whether compression was used during scan
    chunk_count: u32,          // 72
    chunk_index_offset: u64,   // 76
    value: [u8; 64],           // 84..148
    value2: [u8; 64],          // 148..212
    module_count: u32,         // 212..216 — V3 module name table length
    _reserved: [u8; 40],       // 216..256
}

// ── Value filter in the header's reserved bytes ──────────────────────────

/// The value filter as the header stores it.
///
/// The header cannot grow without breaking the format, but its 40 reserved bytes
/// have always been zero and the whole filter fits in them.  Zeroes still mean
/// [`ValueFilter::ANY`], so files written before the filter existed keep exactly
/// their old meaning and no version bump is needed.
#[repr(C)]
#[derive(Pod, Zeroable, Clone, Copy)]
struct FilterBlock {
    class: u32,
    flags: u32,
    tol_abs: f64,
    tol_rel: f64,
    min_abs: f64,
    max_abs: f64,
}

const FILTER_BLOCK_LEN: usize = std::mem::size_of::<FilterBlock>();
const FILTER_FLAG_FINITE: u32 = 1;

fn write_filter(reserved: &mut [u8; 40], f: ValueFilter) {
    let block = FilterBlock {
        class: f.class.to_u32(),
        flags: if f.finite_only { FILTER_FLAG_FINITE } else { 0 },
        tol_abs: f.tol_abs,
        tol_rel: f.tol_rel,
        min_abs: f.min_abs,
        max_abs: f.max_abs,
    };
    reserved[..FILTER_BLOCK_LEN].copy_from_slice(bytemuck::bytes_of(&block));
}

fn read_filter(reserved: &[u8; 40]) -> ValueFilter {
    let block: FilterBlock = bytemuck::pod_read_unaligned(&reserved[..FILTER_BLOCK_LEN]);
    ValueFilter::new(ValueClass::from_u32(block.class), block.tol_abs, block.tol_rel)
        .with_noise(block.min_abs, block.max_abs, block.flags & FILTER_FLAG_FINITE != 0)
}

// ── Chunk index entry ───────────────────────────────────────────────────

#[repr(C, packed)]
#[derive(Pod, Zeroable, Clone, Copy, Debug)]
struct ChunkIndexEntry {
    first_entry_idx: u32,
    entry_count: u32,
    file_offset: u64,
    compressed_bytes: u32,
    uncompressed_bytes: u32,
}

// ── Scan file reader (on-demand chunk decompression) ────────────────────

pub struct ScanFileReader {
    path: PathBuf,
    pub vt: VType,
    pub entry_count: usize,
    pub scan_type: ScanType,
    pub cmp_mode: CompareMode,
    pub protection: Protection,
    pub saddress: usize,
    pub eaddress: usize,
    pub alignment: usize,
    pub hex: bool,
    pub utf16: bool,
    pub case_sen: bool,
    pub compress: bool,
    pub value: String,
    pub value2: String,
    /// Value class and tolerance this file was written with.  Files predating
    /// the filter carry zeroes in the header's reserved bytes, which read back
    /// as [`ValueFilter::ANY`].
    pub filter: ValueFilter,
    version: u32,
    flags: u32,
    module_names: Vec<String>,
    chunk_index: Vec<ChunkIndexEntry>,
    chunk_cache: Arc<std::sync::Mutex<Vec<(u32, Vec<StoredEntry>)>>>, // (chunk_idx, entries)
    max_cached_chunks: usize,
}

impl ScanFileReader {
    pub fn open(path: &std::path::Path) -> Result<Self, Box<dyn std::error::Error>> {
        let mut file = std::fs::File::open(path)?;
        let mut peek = [0u8; 8];
        file.read_exact(&mut peek)?;
        if &peek[..4] != SCAN_MAGIC {
            return Err("Invalid scan file: bad magic".into());
        }
        let version = u32::from_le_bytes(peek[4..8].try_into().unwrap());
        if version < SCAN_VERSION_V2 {
            return Err("Old format scan file — use read_scan_file_entries instead".into());
        }

        // Read V2/V3 header
        let header_size = std::mem::size_of::<FileHeaderV2>();
        let mut header_bytes = vec![0u8; header_size];
        // We already read 8 bytes, read the rest
        header_bytes[..8].copy_from_slice(&peek);
        file.read_exact(&mut header_bytes[8..])?;
        let h: &FileHeaderV2 = bytemuck::from_bytes(&header_bytes);

        // V3 files carry a module-name table right after the header.
        let mut module_names = Vec::new();
        if version >= SCAN_VERSION_V3 {
            let count = h.module_count as usize;
            if count > 0 {
                file.seek(SeekFrom::Start(header_size as u64))?;
                let mut names = Vec::with_capacity(count);
                for _ in 0..count {
                    let mut name = Vec::new();
                    loop {
                        let mut byte = [0u8; 1];
                        file.read_exact(&mut byte)?;
                        if byte[0] == 0 {
                            break;
                        }
                        name.push(byte[0]);
                    }
                    names.push(String::from_utf8_lossy(&name).into_owned());
                }
                module_names = names;
            }
        }

        let vt = VType::from_repr(h.value_type as usize).unwrap_or(VType::Bit32);
        let st = ScanType::from_u32(h.scan_type);
        let cmp = CompareMode::from_u32(h.cmp_mode);

        let value_len = h.value.iter().position(|&b| b == 0).unwrap_or(64);
        let value = String::from_utf8_lossy(&h.value[..value_len]).to_string();
        let value2_len = h.value2.iter().position(|&b| b == 0).unwrap_or(64);
        let value2 = String::from_utf8_lossy(&h.value2[..value2_len]).to_string();
        let reserved = h._reserved;
        let filter = read_filter(&reserved);

        // Read chunk index
        let chunk_count = h.chunk_count as usize;
        let chunk_index_offset = h.chunk_index_offset as u64;
        let mut chunk_index = Vec::with_capacity(chunk_count);
        if chunk_count > 0 {
            let file_len = file.metadata()?.len();
            let index_len = chunk_count as u64 * std::mem::size_of::<ChunkIndexEntry>() as u64;
            if chunk_index_offset < header_size as u64 || chunk_index_offset.saturating_add(index_len) > file_len {
                return Err(format!(
                    "chunk index [{chunk_index_offset:#x}, {:#x}) does not fit the {file_len:#x}-byte file",
                    chunk_index_offset.saturating_add(index_len)
                )
                .into());
            }
            file.seek(SeekFrom::Start(chunk_index_offset))?;
            let index_size = chunk_count * std::mem::size_of::<ChunkIndexEntry>();
            let mut index_bytes = vec![0u8; index_size];
            file.read_exact(&mut index_bytes)?;
            let entries: &[ChunkIndexEntry] = bytemuck::cast_slice(&index_bytes);
            chunk_index.extend_from_slice(entries);
            // Every chunk names a data range that must sit between the header and
            // the index.  Checking it here means a truncated or offset-mangled
            // file is refused before any reader seeks into it.
            for (i, ci) in chunk_index.iter().enumerate() {
                let start = ci.file_offset;
                let end = start.saturating_add(ci.compressed_bytes as u64);
                if start < header_size as u64 || end > chunk_index_offset {
                    return Err(format!(
                        "chunk {i} data [{start:#x}, {end:#x}) is outside [{header_size:#x}, {chunk_index_offset:#x})"
                    )
                    .into());
                }
            }
            // Sort by first_entry_idx for binary search
            chunk_index.sort_by_key(|e| e.first_entry_idx);
        }

        Ok(Self {
            path: path.to_path_buf(),
            vt,
            entry_count: h.entry_count as usize,
            scan_type: st,
            cmp_mode: cmp,
            protection: Protection::from_bits_truncate(h.protection as u8),
            saddress: h.saddress as usize,
            eaddress: h.eaddress as usize,
            alignment: h.alignment as usize,
            hex: h.hex != 0,
            utf16: h.utf16 != 0,
            case_sen: h.case_sen != 0,
            compress: h.compress != 0,
            value,
            value2,
            filter,
            version,
            flags: h.flags,
            module_names,
            chunk_index,
            chunk_cache: Arc::new(std::sync::Mutex::new(Vec::new())),
            max_cached_chunks: 4,
        })
    }

    pub fn module_names(&self) -> &[String] {
        &self.module_names
    }

    /// Materialise absolute addresses for V3 module-anchored entries against a
    /// current module list. Raw (`module_name == None`) entries are untouched.
    pub fn anchor(&self, entries: &mut [StoredEntry], modules: &[(String, u64, usize)]) {
        anchor_entries(entries, modules);
    }

    /// Read entries in a range from the file, using chunk-level on-demand decompression.
    pub fn read_entries_range(&self, start: usize, count: usize) -> Result<Vec<StoredEntry>, Box<dyn std::error::Error>> {
        if start >= self.entry_count || count == 0 {
            return Ok(Vec::new());
        }
        let end = std::cmp::min(start + count, self.entry_count);

        // Find which chunks cover [start..end)
        let first_chunk = match self.chunk_index.binary_search_by_key(&(start as u32), |e| e.first_entry_idx) {
            Ok(i) => i,
            Err(i) => {
                if i == 0 { return Ok(Vec::new()); }
                i - 1 // previous chunk may contain the entry
            }
        };

        let mut result = Vec::with_capacity(end - start);
        // Try chunk cache first
        let cached = {
            let cache = self.chunk_cache.lock().unwrap();
            cache.clone()
        };

        let mut chunk_idx = first_chunk;
        while chunk_idx < self.chunk_index.len() {
            let e = &self.chunk_index[chunk_idx];
            let chunk_start = e.first_entry_idx as usize;
            let chunk_end = chunk_start + e.entry_count as usize;
            if chunk_start >= end { break; }

            // Get entries from this chunk
            let chunk_entries = if let Some(pos) = cached.iter().position(|(i, _)| *i == chunk_idx as u32) {
                cached[pos].1.clone()
            } else {
                // Read and decompress from file
                let entries = self.read_chunk(chunk_idx)?;
                // Cache it
                let mut cache = self.chunk_cache.lock().unwrap();
                if cache.len() >= self.max_cached_chunks {
                    cache.remove(0);
                }
                cache.push((chunk_idx as u32, entries.clone()));
                entries
            };

            // Extract the relevant portion from this chunk
            let local_start = if start > chunk_start { start - chunk_start } else { 0 };
            let local_end = std::cmp::min(end - chunk_start, chunk_entries.len());
            if local_start < local_end {
                result.extend_from_slice(&chunk_entries[local_start..local_end]);
            }

            chunk_idx += 1;
        }

        Ok(result)
    }

    fn read_chunk(&self, idx: usize) -> Result<Vec<StoredEntry>, Box<dyn std::error::Error>> {
        let e = &self.chunk_index[idx];
        let mut file = std::fs::File::open(&self.path)?;
        file.seek(SeekFrom::Start(e.file_offset))?;
        let mut raw = vec![0u8; e.compressed_bytes as usize];
        file.read_exact(&mut raw)?;

        let data: Vec<u8> = if e.compressed_bytes != e.uncompressed_bytes && e.compressed_bytes > 0 {
            lz4_flex::decompress_size_prepended(&raw)?
        } else {
            raw
        };

        let val_size = self.vt.size();
        let mut entries = Vec::with_capacity(e.entry_count as usize);
        let mut off = 0;
        let is_v3 = self.version >= SCAN_VERSION_V3;
        // Decodes one reference into (address-to-be, module name, module offset,
        // module table slot).  The slot is the file's own module identity: the
        // table holds one row per mapping in base order, so it is what separates
        // two mappings of one file name.  The name alone cannot, and an entry
        // from the second mapping would then re-anchor onto the first and collapse
        // onto its address -- two results for one address, refused as a duplicate.
        let decode_ref = |off: &mut usize| {
            if !is_v3 {
                let a = varint_decode(&data, off) as usize;
                return (a, None, 0usize, 0usize);
            }
            let r = varint_decode(&data, off) as usize;
            let a = varint_decode(&data, off) as usize;
            if r == 0 {
                (a, None, 0usize, 0usize)
            } else {
                let name = self.module_names.get(r - 1).cloned().unwrap_or_default();
                (a, Some(name), a, r)
            }
        };
        while off < data.len() {
            let (addr, module_name, module_offset, module_index) = decode_ref(&mut off);
            if val_size > 0 {
                if off + val_size * 3 > data.len() { break; }
                let cur = data[off..off + val_size].to_vec(); off += val_size;
                let prev = data[off..off + val_size].to_vec(); off += val_size;
                let init = data[off..off + val_size].to_vec(); off += val_size;
                entries.push(StoredEntry { address: addr, module_name, module_index, module_offset, cur_value: cur, prev_value: prev, init_value: init });
            } else {
                let val_len = varint_decode(&data, &mut off) as usize;
                if off + val_len > data.len() { break; }
                let cur = data[off..off + val_len].to_vec(); off += val_len;
                entries.push(StoredEntry { address: addr, module_name, module_index, module_offset, cur_value: cur.clone(), prev_value: cur.clone(), init_value: cur });
            }
        }
        Ok(entries)
    }

    pub fn read_all_entries(&self) -> Result<Vec<StoredEntry>, Box<dyn std::error::Error>> {
        self.read_all_entries_with_progress(|_| {}, &|| true)
    }

    /// Read every entry, invoking `progress` with a 0.0→1.0 fraction after each
    /// chunk. Used by rescan so the file-reload phase reports visible progress
    /// (that phase dominates for large result sets).
    ///
    /// `is_alive` is the same liveness hook the rescan loops use: reloading a
    /// multi-million entry file is not instantaneous, so a Stop pressed during
    /// this phase has to end *this* phase rather than only the one after it.
    pub fn read_all_entries_with_progress(
        &self,
        mut progress: impl FnMut(f64),
        is_alive: &(dyn Fn() -> bool + Sync),
    ) -> Result<Vec<StoredEntry>, Box<dyn std::error::Error>> {
        let mut result = Vec::with_capacity(self.entry_count);
        let total_chunks = self.chunk_index.len().max(1);
        for i in 0..self.chunk_index.len() {
            if !is_alive() {
                return Err(rescan_aborted().into());
            }
            let entries = self.read_chunk(i)?;
            result.extend(entries);
            progress(((i + 1) as f64 / total_chunks as f64).clamp(0.0, 1.0));
        }
        Ok(result)
    }

    /// Structural integrity over the chunk index: chunks must tile the entry
    /// space `[0, entry_count)` with no gaps, no overlaps, in `first_entry_idx`
    /// order, and `Σ chunk.entry_count == entry_count`.
    pub fn check_seams(&self) -> Result<(), Box<dyn std::error::Error>> {
        self.check_chunk_continuity()?;
        let total: u64 = self.chunk_index.iter().map(|ci| ci.entry_count as u64).sum();
        if total != self.entry_count as u64 {
            return Err(format!(
                "entry count mismatch: chunk index sums to {} but header claims {}",
                total, self.entry_count
            )
            .into());
        }
        Ok(())
    }

    /// Structural integrity over the chunk index of a snapshot: chunks must
    /// still tile `[0, Σ chunk.entry_count)` without gaps or overlaps, but that
    /// total counts *windows*, not the values the header counts, so the entry
    /// total is deliberately not compared here.  Whether the windows themselves
    /// are disjoint and cover the header's value count is decided by
    /// [`snapshot_windows_integrity`], which has the decoded windows in hand.
    pub fn check_snapshot_container(&self) -> Result<(), String> {
        if self.chunk_index.is_empty() {
            return if self.entry_count == 0 { Ok(()) } else { Err("snapshot file has no windows".to_string()) };
        }
        self.check_chunk_continuity()
    }

    fn check_chunk_continuity(&self) -> Result<(), String> {
        let mut prev_end: u64 = 0;
        for ci in &self.chunk_index {
            let first = ci.first_entry_idx;
            if first as u64 != prev_end {
                return Err(format!("chunk index gap: chunk starts at {} but expected {}", first, prev_end));
            }
            prev_end += ci.entry_count as u64;
        }
        Ok(())
    }

    /// Whether this file holds snapshot windows instead of per-value entries.
    pub fn is_snapshot(&self) -> bool {
        self.flags & SCAN_FLAG_SNAPSHOT != 0
    }

    pub fn clone_non_cached(&self) -> Self {
        Self {
            path: self.path.clone(),
            vt: self.vt,
            entry_count: self.entry_count,
            scan_type: self.scan_type,
            cmp_mode: self.cmp_mode,
            protection: self.protection,
            saddress: self.saddress,
            eaddress: self.eaddress,
            alignment: self.alignment,
            hex: self.hex,
            utf16: self.utf16,
            case_sen: self.case_sen,
            compress: self.compress,
            value: self.value.clone(),
            value2: self.value2.clone(),
            filter: self.filter,
            version: self.version,
            flags: self.flags,
            module_names: self.module_names.clone(),
            chunk_index: self.chunk_index.clone(),
            chunk_cache: Arc::new(std::sync::Mutex::new(Vec::new())),
            max_cached_chunks: self.max_cached_chunks,
        }
    }

    pub fn clear_cache(&self) {
        let mut cache = self.chunk_cache.lock().unwrap();
        cache.clear();
    }
}

// ── Shared writer for chunked/compressed output ─────────────────────────

struct SharedWriter {
    file: File,
    chunks: Vec<ChunkIndexEntry>,
    global_count: u64,
}

impl SharedWriter {
    fn new(file: File) -> Self {
        Self { file, chunks: Vec::new(), global_count: 0 }
    }
}

// ── Stored entry (per-value, used for rescan from entries) ───────────────

/// One found value. When V3 anchored the address to a module, `module_name` is
/// set and the file holds a module-relative `module_offset`; `address` then
/// starts as that offset until [`ScanFileReader::anchor`] materialises it
/// against a current module list (so results survive process relaunches).  An
/// offset no live mapping covers leaves `address` at 0 instead of a guessed
/// base -- [`anchor_entries`] and [`StoredEntry::is_resolved`] say why.
///
/// `module_index` is that entry's slot in the file's module table (1-based, 0
/// when raw).  A module table row is one mapping of a file in base order, so the
/// slot names the very mapping the entry came from -- the only thing that can,
/// since one file name can be mapped several times and the name is shared.
#[derive(Debug, Clone)]
pub struct StoredEntry {
    pub address: usize,
    pub module_name: Option<String>,
    /// 1-based slot in the file's module table; 0 for entries with no module.
    pub module_index: usize,
    pub module_offset: usize,
    pub cur_value: Vec<u8>,
    pub prev_value: Vec<u8>,
    pub init_value: Vec<u8>,
}

impl StoredEntry {
    pub fn is_module(&self) -> bool {
        self.module_name.is_some()
    }

    /// Whether `address` names memory the target can be read at.
    ///
    /// Raw entries always do.  A module entry does only once
    /// [`anchor_entries`] has replaced the stored offset with a materialised
    /// base: address 0 is its marker for a result whose module no longer
    /// resolves (see there), and display, refresh, edit and watch all skip it.
    pub fn is_resolved(&self) -> bool {
        self.module_name.is_none() || self.address != 0
    }
}

/// Resolve module-anchored entries (V3) to absolute addresses against a
/// current `(name, base, size)` module list.
///
/// The list is ordered by base, exactly like the file's module table, so an
/// entry's own slot identifies its mapping even when several mappings share a
/// file name.  It is preferred when it still holds that name and covers the
/// offset; older files, and a module list that has shifted since, fall back to a
/// name search for a copy whose size covers the offset.
///
/// The offset has to land *inside* the mapping it anchors to: a base that
/// places the result outside every copy of the name would hand the caller an
/// address in unrelated memory, which a write would then corrupt.  When no
/// copy covers the offset -- the mapping is gone, or the file was anchored
/// against a run the map parser no longer reports, as with the shared
/// `memfd:wine-mapping` buffers that used to swallow whole heap spans -- the
/// entry keeps its stored identity but is left at address 0 (the stored
/// address *is* the offset, so it is cleared, not kept) and
/// [`StoredEntry::is_resolved`] reports it.  Consumers must not touch it; a
/// rescan reads each entry first, so such a result simply drops out of it.
pub fn anchor_entries(entries: &mut [StoredEntry], modules: &[(String, u64, usize)]) {
    for e in entries.iter_mut() {
        if let Some(name) = e.module_name.as_deref() {
            let own = e
                .module_index
                .checked_sub(1)
                .and_then(|i| modules.get(i))
                .filter(|(n, _, size)| n == name && e.module_offset < *size);
            let hit = own.or_else(|| modules.iter().find(|(n, _, size)| n == name && e.module_offset < *size));
            e.address = match hit {
                Some((_, base, _)) => base.wrapping_add(e.module_offset as u64) as usize,
                None => 0,
            };
        }
    }
}

fn fetch_module_triples(proc: &Process) -> Vec<(String, u64, usize)> {
    let mut triples = pm::ModuleInfo::modules(*proc)
        .map(|ms| pm::ModuleInfo::display_triples(&ms))
        .unwrap_or_default();
    triples.sort_by_key(|(_, base, _)| *base);
    triples
}

/// The one abort a rescan reports, so a target that went away and a user who
/// asked to stop read the same and the caller can tell neither from a real
/// failure by inspecting its own hook.
fn rescan_aborted() -> std::io::Error {
    std::io::Error::other("[rescan] aborted: target exited or the rescan was stopped")
}

/// Addresses per batched rescan read.
///
/// `process_vm_readv` accepts at most `IOV_MAX` (1024) iovecs, so 512 leaves
/// headroom while still collapsing a multi-million entry rescan into a few
/// thousand syscalls.  It is also the cadence for the liveness check inside the
/// loop, which is what makes Stop land in milliseconds rather than chunk-seconds.
const RESCAN_READ_BATCH: usize = 512;

/// Aligned slots between liveness checks on the snapshot rescan inner loop.
const RESCAN_SLOT_CHECK: u64 = 4096;

/// Share of the whole rescan the file-reload phase reports, `0.0..=1.0`.
///
/// The entry-based rescan has two phases (reload the previous results, then
/// compare them against live memory), and each reports its own `0..=1` range.
/// Publishing them raw made the bar hit 100% on the reload and then jump back
/// down when the comparisons started; this maps the reload into the front of a
/// single monotonic run. The comparison phase owns the rest.
const RESCAN_RELOAD_SHARE: f64 = 0.1;

// ── Snapshot entry (per-region, used for Unknown scan) ───────────────────

#[derive(Debug, Clone)]
pub struct SnapshotEntry {
    pub address: usize,
    pub size: usize,
    pub data: Vec<u8>,
}

// ── Protection filtering ─────────────────────────────────────────────────

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct Protection: u8 {
        const WRITABLE      = 0b001;
        const EXECUTABLE    = 0b010;
        const COPY_ON_WRITE = 0b100;
    }
}

impl Protection {
    pub fn matches(&self, perms: &str, is_private: bool) -> bool {
        Self::matches_with(self, &Protection::empty(), perms, is_private)
    }

    /// Match a region against required (must-be) and forbidden (must-not-be) protection flags.
    pub fn matches_with(required: &Protection, forbidden: &Protection, perms: &str, is_private: bool) -> bool {
        if !required.is_empty() {
            if required.contains(Protection::WRITABLE) && !perms.contains('w') {
                return false;
            }
            if required.contains(Protection::EXECUTABLE) && !perms.contains('x') {
                return false;
            }
            if required.contains(Protection::COPY_ON_WRITE) && !(perms.contains('w') && is_private) {
                return false;
            }
        }
        if !forbidden.is_empty() {
            if forbidden.contains(Protection::WRITABLE) && perms.contains('w') {
                return false;
            }
            if forbidden.contains(Protection::EXECUTABLE) && perms.contains('x') {
                return false;
            }
            if forbidden.contains(Protection::COPY_ON_WRITE) && perms.contains('w') && is_private {
                return false;
            }
        }
        true
    }
}

// ── Scan type ────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, EnumIter, Display, Default, strum_macros::VariantNames)]
pub enum ScanType {
    #[default]
    Unknown,
    Equal,
    #[display("Less")]
    Less,
    #[display("Greater")]
    Greater,
    Between,
    Increased,
    IncreasedBy,
    Decreased,
    DecreasedBy,
    Changed,
    Unchanged,
}

impl ScanType {
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Unknown,
            1 => Self::Equal,
            2 => Self::Less,
            3 => Self::Greater,
            4 => Self::Between,
            5 => Self::Increased,
            6 => Self::IncreasedBy,
            7 => Self::Decreased,
            8 => Self::DecreasedBy,
            9 => Self::Changed,
            10 => Self::Unchanged,
            _ => Self::Unknown,
        }
    }

    pub fn to_u32(self) -> u32 {
        self as u32
    }

    pub fn list() -> Vec<String> {
        use strum::VariantNames;
        Self::VARIANTS.iter().map(|s| s.to_string()).collect()
    }

    pub fn is_initial(&self) -> bool {
        matches!(self, ScanType::Unknown | ScanType::Equal | ScanType::Less | ScanType::Greater | ScanType::Between)
    }

    pub fn uses_compare_base(&self) -> bool {
        matches!(
            self,
            ScanType::Increased | ScanType::IncreasedBy | ScanType::Decreased | ScanType::DecreasedBy | ScanType::Changed | ScanType::Unchanged
        )
    }

    pub fn needs_value(&self) -> bool {
        matches!(self, ScanType::Equal | ScanType::Less | ScanType::Greater | ScanType::Between | ScanType::IncreasedBy | ScanType::DecreasedBy)
    }

    pub fn needs_value2(&self) -> bool {
        matches!(self, ScanType::Between)
    }
}

// ── Compare mode ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CompareMode {
    #[default]
    Default,
    Initial,
    Previous,
}

impl CompareMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Initial,
            2 => Self::Previous,
            _ => Self::Default,
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            Self::Default => 0,
            Self::Initial => 1,
            Self::Previous => 2,
        }
    }

}

// ── Value filter (value class + tolerance) ───────────────────────────────

/// Which values a scan accepts, as a class of the value itself rather than a
/// relation to a target.
///
/// The class is applied to the value as it was scanned, never to a
/// tolerance-adjusted one.  `NaN` and the infinities belong to no class: they
/// only pass [`ValueClass::Any`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum ValueClass {
    #[default]
    Any = 0,
    Integral = 1,
    Fractional = 2,
}

impl ValueClass {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Integral,
            2 => Self::Fractional,
            _ => Self::Any,
        }
    }

    pub fn to_u32(self) -> u32 {
        self as u32
    }

    /// The class names in dropdown order.
    pub fn list() -> [&'static str; 3] {
        ["Any", "Integral", "Fractional"]
    }

    #[inline]
    pub fn accepts(self, v: f64) -> bool {
        match self {
            Self::Any => true,
            Self::Integral => v.is_finite() && v == v.trunc(),
            Self::Fractional => v.is_finite() && v != v.trunc(),
        }
    }
}

/// A scan's value filter: one value class plus one tolerance.
///
/// The tolerance has two independent parts — an absolute `± value` and a
/// relative `± %` — and both apply at once.  At a reference `r` the effective
/// tolerance is `max(tol_abs, tol_rel * |r|)`, where `r` is the typed target
/// when the comparison has one and the previous value when it does not.  Zero
/// on both is *exact*, which is what every scan file written before the filter
/// existed means.
///
/// `tol_rel` is a fraction (`0.01` is one percent); the UI divides its
/// percentage field by 100.
///
/// The tolerance widens a comparison with a typed target and sets the smallest
/// move the change comparisons accept, evaluated at that reference:
///
/// | comparison | accepted |
/// |---|---|
/// | `Equal` | `abs(cur - r) <= tol(r)` |
/// | `Less` | `cur < r + tol(r)` |
/// | `Greater` | `cur > r - tol(r)` |
/// | `Between` | `cur >= v1 - tol(v1)` and `cur <= v2 + tol(v2)` |
/// | `Increased` | `cur > base + tol(base)` |
/// | `Decreased` | `cur < base - tol(base)` |
/// | `IncreasedBy` / `DecreasedBy` | `abs(delta - v) <= tol(v)` |
/// | `Unchanged` / `Changed` | within / beyond `tol(base)` |
///
/// One meaning runs through all of them: the tolerance is how far a value may
/// drift and still count as unchanged.  So `Increased`, `Decreased` and
/// `Unchanged` are a partition -- exactly one of the three accepts any value but
/// NaN, which compares to nothing -- and `Changed` is the complement of
/// `Unchanged`.
///
/// The class is judged on the value as scanned, never on a widened one, and it
/// applies to every comparison alike.
///
/// The noise gate is independent of the class: `finite_only` drops NaN and the
/// infinities, and the optional magnitude window keeps only values whose
/// absolute value lies in `[min_abs, max_abs]`.  A bound implies a finite
/// value, so a corrupt header cannot smuggle NaN past a window.  A bound at or
/// below zero is no bound at all — the window may name only one side — and zero
/// bounds with a false flag mean no noise gate at all.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ValueFilter {
    pub class: ValueClass,
    pub tol_abs: f64,
    pub tol_rel: f64,
    pub min_abs: f64,
    pub max_abs: f64,
    pub finite_only: bool,
}

impl ValueFilter {
    pub const ANY: Self = Self { class: ValueClass::Any, tol_abs: 0.0, tol_rel: 0.0, min_abs: 0.0, max_abs: 0.0, finite_only: false };

    /// A filter with non-finite and negative tolerances rejected: a tolerance is
    /// a distance, and a corrupt header must not be able to turn every
    /// comparison into `false` (or into `true`).
    pub fn new(class: ValueClass, tol_abs: f64, tol_rel: f64) -> Self {
        let sane = |t: f64| if t.is_finite() && t > 0.0 { t } else { 0.0 };
        Self { class, tol_abs: sane(tol_abs), tol_rel: sane(tol_rel), min_abs: 0.0, max_abs: 0.0, finite_only: false }
    }

    /// The noise gate: a finite-only flag and an optional absolute-value
    /// window.  A magnitude is never negative, so a bound at or below zero is
    /// no bound; it is kept as written, and only a non-finite value is
    /// normalised away, so a window written before bounds were unsigned still
    /// reads back as the no-bound it always meant and can never empty the scan
    /// by itself.
    pub fn with_noise(mut self, min_abs: f64, max_abs: f64, finite_only: bool) -> Self {
        let sane = |t: f64| if t.is_finite() { t } else { 0.0 };
        self.min_abs = sane(min_abs);
        self.max_abs = sane(max_abs);
        self.finite_only = finite_only;
        self
    }

    /// Whether the filter can change any result at all.
    #[inline]
    pub fn is_exact(self) -> bool {
        self.class == ValueClass::Any && !self.has_tolerance() && !self.has_noise()
    }

    #[inline]
    pub fn has_tolerance(self) -> bool {
        self.tol_abs != 0.0 || self.tol_rel != 0.0
    }

    #[inline]
    pub fn has_noise(self) -> bool {
        self.min_abs != 0.0 || self.max_abs != 0.0 || self.finite_only
    }

    /// The allowed distance from `reference`.
    #[inline]
    pub fn tolerance(self, reference: f64) -> f64 {
        self.tol_abs.max(self.tol_rel * reference.abs())
    }

    #[inline]
    fn eq<T: CmpNum>(self, a: T, b: T) -> bool {
        if !self.has_tolerance() || a == b {
            return a == b;
        }
        (a.to_f64() - b.to_f64()).abs() <= self.tolerance(b.to_f64())
    }

    #[inline]
    fn ne<T: CmpNum>(self, a: T, b: T) -> bool {
        if !self.has_tolerance() {
            return a != b;
        }
        (a.to_f64() - b.to_f64()).abs() > self.tolerance(b.to_f64())
    }

    #[inline]
    fn lt<T: CmpNum>(self, a: T, b: T) -> bool {
        if !self.has_tolerance() {
            return a < b;
        }
        a.to_f64() < b.to_f64() + self.tolerance(b.to_f64())
    }

    #[inline]
    fn gt<T: CmpNum>(self, a: T, b: T) -> bool {
        if !self.has_tolerance() {
            return a > b;
        }
        a.to_f64() > b.to_f64() - self.tolerance(b.to_f64())
    }

    #[inline]
    fn ge<T: CmpNum>(self, a: T, b: T) -> bool {
        if !self.has_tolerance() {
            return a >= b;
        }
        a.to_f64() >= b.to_f64() - self.tolerance(b.to_f64())
    }

    #[inline]
    fn le<T: CmpNum>(self, a: T, b: T) -> bool {
        if !self.has_tolerance() {
            return a <= b;
        }
        a.to_f64() <= b.to_f64() + self.tolerance(b.to_f64())
    }

    /// `cur` moved up from `base` by more than the tolerance at `base`.
    /// `Unchanged` is the rest of that band, so the two never overlap.
    #[inline]
    fn increased<T: CmpNum>(self, cur: T, base: T) -> bool {
        if !self.has_tolerance() {
            return cur > base;
        }
        cur.to_f64() > base.to_f64() + self.tolerance(base.to_f64())
    }

    /// `cur` moved down from `base` by more than the tolerance at `base`.
    #[inline]
    fn decreased<T: CmpNum>(self, cur: T, base: T) -> bool {
        if !self.has_tolerance() {
            return cur < base;
        }
        cur.to_f64() < base.to_f64() - self.tolerance(base.to_f64())
    }

    /// `a - b == v`, with `a >= b` already established by the caller.
    #[inline]
    fn delta_eq<T: CmpNum>(self, a: T, b: T, v: T) -> bool {
        if !self.has_tolerance() {
            return a - b == v;
        }
        ((a.to_f64() - b.to_f64()) - v.to_f64()).abs() <= self.tolerance(v.to_f64())
    }
}

/// The arithmetic the comparison owner needs from a scanned value.  Only the
/// tolerant path converts to `f64`; the exact path compares the values
/// themselves so a wide integer never loses precision.
trait CmpNum: Copy + PartialEq + PartialOrd + std::ops::Sub<Output = Self> {
    fn to_f64(self) -> f64;
}

macro_rules! impl_cmp_num {
    ($($t:ty),*) => {
        $(impl CmpNum for $t {
            #[inline]
            fn to_f64(self) -> f64 { self as f64 }
        })*
    };
}
impl_cmp_num!(u8, u16, u32, u64, u128, f32, f64);

/// Whether a value passes the filter's class, which is the part of the filter
/// that needs no target to judge.  `Any` short-circuits, so an unfiltered scan
/// never converts a value it would not have converted anyway.
#[inline]
fn class_passes<T: CmpNum>(f: ValueFilter, v: T) -> bool {
    f.class == ValueClass::Any || f.class.accepts(v.to_f64())
}

/// Whether a value passes the filter's noise gate.  A window is a bound on
/// `abs(value)`, so a non-finite value cannot pass one; `finite_only` rejects
/// the same values without a window.
#[inline]
fn noise_passes<T: CmpNum>(f: ValueFilter, v: T) -> bool {
    if !f.has_noise() {
        return true;
    }
    let a = v.to_f64().abs();
    if !a.is_finite() {
        return false;
    }
    if f.min_abs > 0.0 && a < f.min_abs {
        return false;
    }
    if f.max_abs > 0.0 && a > f.max_abs {
        return false;
    }
    true
}

/// The one meaning of "no target": `Equal` with an empty value and a class to
/// apply.  A first scan then lists every value of that class, and a rescan keeps
/// the rows whose live value still has it.
///
/// Public because a caller that validates its own inputs (the UI) must refuse an
/// empty value exactly when this would: the rule has one owner.
pub fn is_class_only(st: ScanType, value: &str, filter: ValueFilter) -> bool {
    st == ScanType::Equal && filter.class != ValueClass::Any && value.trim().is_empty()
}

/// The single owner of comparison semantics: does `cur` pass `st` under `f`?
///
/// `base` is what the change comparisons are relative to — the previous or
/// initial value on a rescan.  The comparisons with a typed target ignore it.
///
/// Tolerance widens the comparisons with a typed target and widens the band
/// [`ScanType::Unchanged`] accepts, which makes `Increased`, `Decreased` and
/// `Changed` accept *less*: they are the rest of that partition.
#[inline]
fn accepts<T: CmpNum>(st: ScanType, cur: T, base: T, v1: Option<T>, v2: Option<T>, f: ValueFilter) -> bool {
    if !class_passes(f, cur) || !noise_passes(f, cur) {
        return false;
    }
    match st {
        ScanType::Unknown => true,
        ScanType::Equal => v1.map_or(f.class != ValueClass::Any, |v| f.eq(cur, v)),
        ScanType::Less => v1.is_some_and(|v| f.lt(cur, v)),
        ScanType::Greater => v1.is_some_and(|v| f.gt(cur, v)),
        ScanType::Between => v1.zip(v2).is_some_and(|(a, b)| f.ge(cur, a) && f.le(cur, b)),
        ScanType::Increased => f.increased(cur, base),
        ScanType::Decreased => f.decreased(cur, base),
        ScanType::IncreasedBy => v1.is_some_and(|v| f.ge(cur, base) && f.delta_eq(cur, base, v)),
        ScanType::DecreasedBy => v1.is_some_and(|v| f.ge(base, cur) && f.delta_eq(base, cur, v)),
        ScanType::Changed => f.ne(cur, base),
        ScanType::Unchanged => f.eq(cur, base),
    }
}

// ── Backward-compatible ScanEntry (old fixed-size format) ────────────────

#[repr(C, packed)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ScanEntry<T: bytemuck::Pod> {
    pub address: usize,
    pub value: T,
    pub pvalue: T,
    pub ivalue: T,
}

impl<T: bytemuck::Pod> ScanEntry<T> {
    pub fn to_vec(&self) -> Vec<u8> { bytemuck::bytes_of(self).to_vec() }
    pub fn from_bytes(v: &[u8]) -> Self { *bytemuck::from_bytes(v) }
}

// ── Accumulator with auto-flush (chunked compressed writes) ─────────────

const ACCUM_THRESHOLD: usize = 4 * 1024 * 1024; // 4 MB

struct EntryAccum {
    data: Vec<u8>,
    writer: Arc<std::sync::Mutex<SharedWriter>>,
    threshold: usize,
    compress: bool,
    entry_count: u64,
    last_addr: Option<usize>,
    /// Addresses below this were already covered by the previous window of the
    /// same segment.  A match straddling a window boundary is found twice by
    /// design, and letting the address-order check swallow the second copy would
    /// file a benign overlap under "address-order skip", which is a real
    /// diagnostic and would drown in them.
    frontier: usize,
    seg: Option<(usize, usize)>,
    region: Option<(usize, usize)>,
    violation: Arc<std::sync::Mutex<Option<String>>>,
    skips: Arc<AtomicU64>,
    modules: Arc<Vec<(String, u64, usize)>>,
    module_cursor: usize,
}

impl EntryAccum {
    fn new(
        writer: Arc<std::sync::Mutex<SharedWriter>>,
        compress: bool,
        violation: Arc<std::sync::Mutex<Option<String>>>,
        skips: Arc<AtomicU64>,
        region: Option<(usize, usize)>,
        modules: Arc<Vec<(String, u64, usize)>>,
    ) -> Self {
        Self {
            data: Vec::new(),
            writer,
            threshold: ACCUM_THRESHOLD,
            compress,
            entry_count: 0,
            last_addr: None,
            frontier: 0,
            seg: None,
            region,
            violation,
            skips,
            modules,
            module_cursor: 0,
        }
    }

    fn module_ref(&mut self, addr: usize) -> (u64, u64) {
        while let Some((_, base, size)) = self.modules.get(self.module_cursor) {
            let end = base.saturating_add(*size as u64);
            if addr as u64 >= *base {
                if (addr as u64) < end {
                    return ((self.module_cursor + 1) as u64, addr as u64 - *base);
                }
                self.module_cursor += 1;
                continue;
            }
            break;
        }
        (0, addr as u64)
    }

    fn push_entry(&mut self, addr: usize, cur: &[u8], prev: &[u8], init: &[u8]) {
        // Already found by the window before this one.  Dropped here rather than
        // counted, because it is the expected cost of the overlap and not a
        // finding.
        if addr < self.frontier {
            return;
        }
        if !self.check_increasing(addr) {
            self.record_violation(addr);
            return;
        }
        let (r, off) = self.module_ref(addr);
        varint_encode(r, &mut self.data);
        varint_encode(off, &mut self.data);
        self.data.extend_from_slice(cur);
        self.data.extend_from_slice(prev);
        self.data.extend_from_slice(init);
        self.entry_count += 1;
        self.maybe_flush();
    }

    fn check_increasing(&mut self, addr: usize) -> bool {
        match self.last_addr {
            Some(last) if addr <= last => false,
            _ => {
                self.last_addr = Some(addr);
                true
            }
        }
    }

    fn record_violation(&mut self, addr: usize) {
        let last = self.last_addr.unwrap_or(0);
        let detail = match (self.region, self.seg) {
            (Some((rs, re)), Some((ss, se))) => format!(
                "region=0x{rs:x}-0x{re:x}, segment=0x{ss:x}-0x{se:x}, addr=0x{addr:x}, last=0x{last:x}"
            ),
            _ => format!("addr=0x{addr:x}, last=0x{last:x}"),
        };
        let mut v = self.violation.lock().unwrap();
        if v.is_none() {
            *v = Some(detail.clone());
        }
        let n = self.skips.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 8 {
            eprintln!("[scan] address order skip: {detail}");
        }
    }

    fn flush_to_file(&mut self) -> std::io::Result<()> {
        if self.data.is_empty() { return Ok(()); }
        let mut w = self.writer.lock().unwrap();
        let file_offset = w.file.stream_position()?;
        let uncompressed_bytes = self.data.len() as u32;

        let global_count = w.global_count;
        let entry_count = self.entry_count as u32;
        let (to_write, compressed_bytes) = if self.compress {
            let compressed = lz4_flex::compress_prepend_size(&self.data);
            let size = compressed.len() as u32;
            (compressed, size)
        } else {
            (std::mem::take(&mut self.data), uncompressed_bytes)
        };
        // Write chunk data
        w.file.write_all(&to_write)?;
        w.chunks.push(ChunkIndexEntry {
            first_entry_idx: global_count as u32,
            entry_count,
            file_offset,
            compressed_bytes,
            uncompressed_bytes,
        });
        w.global_count += entry_count as u64;
        self.data.clear();
        self.entry_count = 0;
        Ok(())
    }

    fn maybe_flush(&mut self) {
        if self.data.len() >= self.threshold {
            let _ = self.flush_to_file();
        }
    }
}

// ── Scan ─────────────────────────────────────────────────────────────────

#[derive(Clone)]
pub struct Scan {
    pub name: String,
    pub value: String,
    pub value2: String,
    pub vt: VType,
    pub st: ScanType,
    pub saddress: usize,
    pub eaddress: usize,
    pub protection: Protection,
    pub prot_not: Protection,
    pub ranges: Vec<(usize, usize)>,
    pub path: PathBuf,
    pub count: crossbeam::channel::Sender<u64>,
    pub prog: crossbeam::channel::Sender<f64>,
    pub hex: bool,
    pub utf16: bool,
    pub case_sen: bool,
    pub compress: bool,
    pub alignment: Option<usize>,
    pub cmp_mode: CompareMode,
    /// Byte order used to interpret scan values. Defaults to machine native.
    pub endianness: common::Endian,
    /// Persisted range selection: an optional live preset plus explicit
    /// additions. Resolved into concrete [`Scan::ranges`] via
    /// [`resolve_selection`] against the live maps.
    pub range_selection: RangeSelection,
    /// Value class and tolerance. [`ValueFilter::ANY`] is an exact scan, which
    /// is what a caller that never sets this field gets.
    pub filter: ValueFilter,
}

impl Default for Scan {
    fn default() -> Self {
        let (count, _) = crossbeam::channel::unbounded();
        let (prog, _) = crossbeam::channel::unbounded();
        Self {
            name: String::new(),
            value: String::new(),
            value2: String::new(),
            vt: VType::default(),
            st: ScanType::Equal,
            saddress: 0,
            eaddress: usize::MAX,
            protection: Protection::empty(),
            prot_not: Protection::empty(),
            ranges: Vec::new(),
            path: PathBuf::new(),
            count,
            prog,
            hex: false,
            utf16: false,
            case_sen: false,
            compress: false,
            alignment: None,
            cmp_mode: CompareMode::Default,
            range_selection: RangeSelection::default(),
            endianness: common::Endian::machine(),
            filter: ValueFilter::ANY,
        }
    }
}

impl Scan {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: String, value: String, value2: String, vt: VType, st: ScanType,
        saddress: usize, eaddress: usize, _pagep: common::PagePermission,
        path: PathBuf, count: crossbeam::channel::Sender<u64>,
        prog: crossbeam::channel::Sender<f64>, hex: bool, utf16: bool, case_sen: bool,
    ) -> Self {
        Self {
            name, value, value2, vt, st, saddress, eaddress,
            protection: Protection::empty(),
            prot_not: Protection::empty(),
            ranges: Vec::new(),
            path, count, prog, hex, utf16, case_sen,
            compress: false, alignment: None, cmp_mode: CompareMode::Default,
            range_selection: RangeSelection::default(),
            endianness: common::Endian::machine(),
            filter: ValueFilter::ANY,
        }
    }

    pub fn parse_aob(s: &str) -> Vec<Option<u8>> {
        let s: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        let mut bytes = Vec::new();
        let mut chars = s.chars();
        while let Some(c1) = chars.next() {
            if SigWildcard::is_wildcard(c1) {
                chars.next();
                bytes.push(None);
            } else {
                let c2 = chars.next().expect("AOB string must have an even number of hex chars/wildcards");
                bytes.push(Some(u8::from_str_radix(&format!("{c1}{c2}"), 16).expect("Invalid hex byte in AOB string")));
            }
        }
        bytes
    }

    /// Whether this scan's comparison has no target to compare against.
    ///
    /// `Equal` with an empty value on a class-filtered scan means "every value
    /// that passes the class", which is the only way to ask for that class
    /// without inventing a range around it.  Without a class there is nothing to
    /// find and the empty value stays the error it always was.
    fn class_only(&self) -> bool {
        is_class_only(self.st, &self.value, self.filter)
    }

    pub fn uses_compare_mode(&self) -> bool {
        matches!(
            self.vt,
            VType::Bit8 | VType::Bit16 | VType::Bit32 | VType::Bit64 | VType::Bit128 | VType::Float32 | VType::Float64
        ) && self.st.uses_compare_base() && !Self::is_snapshot_file(&self.path)
    }

    fn needle_bytes(&self) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        parse_str_to_bytes(&self.value, self.vt, self.endianness)
    }

    fn needle2_bytes(&self) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        parse_str_to_bytes(&self.value2, self.vt, self.endianness)
    }

    // ── Detect file type ────────────────────────────────────────────────

    fn read_header(path: &PathBuf) -> Result<Option<FileHeaderV1>, Box<dyn std::error::Error>> {
        let mut file = match File::open(path) {
            Ok(f) => f,
            Err(_) => return Ok(None),
        };
        let header_size = std::mem::size_of::<FileHeaderV1>();
        let mut header_bytes = vec![0u8; header_size];
        if file.read_exact(&mut header_bytes).is_err() {
            return Ok(None);
        }
        let header: &FileHeaderV1 = bytemuck::from_bytes(&header_bytes);
        if header.magic != SCAN_MAGIC {
            return Ok(None);
        }
        Ok(Some(*header))
    }

    fn is_snapshot_file(path: &PathBuf) -> bool {
        Self::read_header(path).ok().flatten().map_or(false, |h| h.flags & SCAN_FLAG_SNAPSHOT != 0)
    }

    // ── Initial scan ────────────────────────────────────────────────────

    pub fn scan(&self, proc: &Process) -> Result<(), Box<dyn std::error::Error>> {
        self.scan_with(proc, &|| true)
    }

    /// Run the scan, aborting early when `is_alive` reports the target went away
    /// (or the internal provider unregisters mid-scan). Needed for Internal
    /// mode scans while the target runs: death must stop the scan with one
    /// clear message instead of grinding zeros across the whole address space.
    pub fn scan_with(&self, proc: &Process, is_alive: &(dyn Fn() -> bool + Sync)) -> Result<(), Box<dyn std::error::Error>> {
        fs::create_dir_all(self.path.parent().unwrap())?;

        // Re-publish the probe's maps snapshot before building the region list:
        // after a target restart (or any churn since attach) the snapshot can
        // describe regions the process no longer maps, and walking those stale
        // spans costs a read round-trip per chunk for zero results.  With a
        // fresh snapshot the region/range intersect below skips whatever is
        // currently unavailable on the fly.
        if let Err(e) = mm::refresh_maps(proc, std::time::Duration::from_secs(5)) {
            eprintln!("[scan] maps refresh skipped (using existing snapshot): {e}");
        }

        let maps = mm::maps(proc, mm::MapsGroup::Used)?;
        let region_count = maps.len();
        let regions: Vec<(usize, usize)> = maps
            .iter()
            .filter(|m| Protection::matches_with(&self.protection, &self.prot_not, &m.perms, m.is_private()))
            .filter(|m| m.perms.contains('r'))
            .map(|m| m.address)
            .collect();
        let readable_before_coalesce = regions.len();
        let regions = coalesce_overlaps(regions);
        if regions.len() < readable_before_coalesce {
            eprintln!(
                "[scan] overlap detected: {} readable regions coalesced to {} before scan",
                readable_before_coalesce,
                regions.len()
            );
        }
        // Narrow to the requested window HERE, before the probe pass below.
        //
        // `scan_aob_range` sets `self.saddress`/`self.eaddress`, and until now those were only
        // applied inside the per-region loop further down -- which runs after every
        // readable region in the process has already been enumerated and probed one
        // 256 MB slab at a time.  So a module scan read only the module and still
        // paid full-address-space setup on every single call, which is the entire
        // cost of a bounded scan on a large target.  "Bounded" did not mean cheap.
        let (saddress, eaddress) = (self.saddress, self.eaddress);
        let bounded = saddress > 0 || eaddress < usize::MAX;
        let regions = if bounded {
          let kept: Vec<(usize, usize)> = regions
            .into_iter()
            .filter_map(|(ra, rb)| {
              let s = ra.max(saddress);
              let e = rb.min(eaddress);
              if s < e { Some((s, e)) } else { None }
            })
            .collect();
          eprintln!(
            "[scan] window {saddress:#x}..{eaddress:#x} covers {} of {} readable regions",
            kept.len(),
            readable_before_coalesce
          );
          kept
        } else {
          regions
        };

        // Probe candidate regions up front and drop the ones with no readable
        // pages.  The emulated runtime reserves huge arenas that show up as
        // mapped (often rw-p) but have no committed pages: without this pass
        // the scan would grind chunk-by-chunk through every dead arena and
        // time out on each one (the probe's bulk I/O can't fault the pages
        // in).  A single first-byte probe is not enough: an arena whose FIRST
        // page is committed while the rest is a dead reserve survives it, and
        // the walker then grinds 1 MB chunks through the whole reserve
        // (observed: 477K+ fully-unreadable skips in one session).  Split
        // large regions into fixed slabs and keep only the slabs that probe
        // readable, so dead reserves are dropped up front instead of walked.
        const DROP_SLAB_BYTES: usize = 256 * kutility::mem_size::MIB;
        // DIAG: a first-byte probe that fails drops the whole slab from the scan, so
        // a region layout that probes badly loses real matches silently. Record what
        // failed and why -- bounded scans only, so an unbounded scan stays quiet.
        let mut probe_fail: Vec<(usize, usize, String)> = Vec::new();
        let probe_candidates = regions.len();
        let mut probed: Vec<(usize, usize)> = Vec::new();
        for &(ra, rb) in &regions {
            if rb <= ra {
                continue;
            }
            if rb - ra <= DROP_SLAB_BYTES {
                match mm::read(proc, ra, 1) {
                    Ok(_) => probed.push((ra, rb)),
                    Err(e) => probe_fail.push((ra, rb, e.to_string())),
                }
                continue;
            }
            let mut start = ra;
            while start < rb {
                let end = start
                    .checked_add(DROP_SLAB_BYTES)
                    .unwrap_or(usize::MAX)
                    .min(rb);
                match mm::read(proc, start, 1) {
                    Ok(_) => probed.push((start, end)),
                    Err(e) => probe_fail.push((start, end, e.to_string())),
                }
                start = end;
            }
        }
        let regions = probed;

        let readable = regions.len();
        if readable < readable_before_coalesce {
            eprintln!(
                "[scan] dropped {} fully-unreadable regions; {} readable regions remain",
                readable_before_coalesce - readable,
                readable
            );
        }

        // DIAG: report what the probe pass actually decided for a bounded scan.
        if bounded && probe_candidates > 0 {
            eprintln!(
                "[scan] probe: {probe_candidates} in-window region(s), {} kept, {} failed first-byte probe",
                regions.len(),
                probe_fail.len()
            );
            let perms_of = |addr: usize| -> String {
                maps.iter()
                    .find(|m| m.address.0 == addr)
                    .map(|m| format!("{} {:#x}", m.perms, m.address.1 - m.address.0))
                    .unwrap_or_else(|| "?".to_string())
            };
            for &(ka, kb) in regions.iter().take(24) {
                eprintln!("[scan]   kept {ka:#x}..{kb:#x} {}", perms_of(ka));
            }
            if regions.len() > 24 {
                eprintln!("[scan]   ... {} more kept region(s)", regions.len() - 24);
            }
            for (fa, fb, ferr) in probe_fail.iter().take(24) {
                eprintln!("[scan]   LOST {fa:#x}..{fb:#x} {} : {ferr}", perms_of(*fa));
            }
            if probe_fail.len() > 24 {
                eprintln!("[scan]   ... {} more lost region(s)", probe_fail.len() - 24);
            }
        }
        let self_ranges = coalesce_overlaps(mm::internal_self_ranges());
        let max_read = mm::provider_max_read();
        let chunk_cap = if max_read > 0 { max_read } else { kutility::mem_size::MIB * 64 };
        let sane = || is_alive() && mm::internal_provider_ok();
        if !self_ranges.is_empty() {
            eprintln!("[scan] excluding {} probe-owned ranges from scan", self_ranges.len());
        }
        if max_read > 0 {
            eprintln!("[scan] chunk size capped at {:#x} (internal provider limit)", max_read);
        }
        let is_unknown = self.st == ScanType::Unknown;
        let modules: Arc<Vec<(String, u64, usize)>> = if is_unknown {
            Arc::new(Vec::new())
        } else {
            Arc::new(fetch_module_triples(proc))
        };
        let file_version = if is_unknown { SCAN_VERSION_V2 } else { SCAN_VERSION_V3 };
        eprintln!(
            "[scan] ms_scan_v={} st={} vt={} value={:?} regions={} coalesced={} self_ranges_excluded={} chunk_cap={:#x} modules={}",
            file_version, self.st, self.vt, self.value, region_count, regions.len(), self_ranges.len(), chunk_cap, modules.len()
        );

        let aob_pattern: Arc<[Option<u8>]> = match self.vt {
            VType::ByteArray => Self::parse_aob(&self.value).into(),
            _ => Arc::new([]),
        };

        let needle = if self.class_only() {
            None
        } else if self.st.needs_value() && !self.vt.is_byte_like() {
            Some(self.needle_bytes()?)
        } else if self.vt == VType::Str {
            Some(self.needle_bytes()?)
        } else {
            None
        };

        let needle2 = if self.st == ScanType::Between {
            Some(self.needle2_bytes()?)
        } else {
            None
        };

        let step = self.alignment.unwrap_or(self.vt.size()).max(1);

        // Write header placeholder + V3 module table (will finalize after scan)
        let header_size = std::mem::size_of::<FileHeaderV2>();
        let mut file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&self.path)?;
        file.set_len(header_size as u64)?;
        use std::io::Seek as _;
        file.seek(std::io::SeekFrom::Start(header_size as u64))?;
        if !is_unknown {
            for (name, _, _) in modules.iter() {
                file.write_all(name.as_bytes())?;
                file.write_all(&[0u8])?;
            }
        }

        let writer = Arc::new(std::sync::Mutex::new(SharedWriter::new(file)));
        let violation = Arc::new(std::sync::Mutex::new(None::<String>));
        let skips = Arc::new(AtomicU64::new(0));
        let progress = Arc::new(AtomicU64::new(0));
        let counter = Arc::new(AtomicU64::new(0));
        let prog_sender = self.prog.clone();
        let total = regions.len();
        let vt = self.vt;
        let st = self.st;
        let saddress = self.saddress;
        let eaddress = self.eaddress;
        let compress = self.compress;
        let scan_ranges = merge_ranges(&self.ranges);
        let scan_ranges_ref = &scan_ranges;
        let t0 = std::time::Instant::now();

        regions.par_iter().enumerate().try_for_each(|(i, &(ra, rb))| {
            let segments: Vec<(usize, usize)> = if scan_ranges_ref.is_empty() {
                if saddress > 0 && rb < saddress {
                    return Ok(());
                }
                if ra > eaddress {
                    return Ok(());
                }
                let s = ra.max(saddress);
                let e = rb.min(eaddress);
                if s < e { vec![(s, e)] } else { return Ok(()); }
            } else {
                scan_ranges_ref
                    .iter()
                    .filter_map(|&(rs, re)| {
                        let s = ra.max(rs);
                        let e = rb.min(re);
                        if s < e { Some((s, e)) } else { None }
                    })
                    .collect()
            };
            if segments.is_empty() {
                return Ok(());
            }

            let mut acc = EntryAccum::new(writer.clone(), compress, violation.clone(), skips.clone(), Some((ra, rb)), modules.clone());

            // Carve the probe's own injected ranges out of the scan window
            // (self-scan never sees the injected library / SHM region).
            let segments: Vec<(usize, usize)> = subtract_ranges(segments, &self_ranges);
            if segments.is_empty() {
                return Ok(());
            }
            let segments = coalesce_overlaps(segments);

            for (region_start, region_end) in segments {
                acc.seg = Some((region_start, region_end));
                // Every needle here has a fixed length, so `len - 1` is exactly how far a
                // match can hang over a window edge, and that is how far past its stride
                // each window is read.  Fixed-width values top out at 16 bytes; `Unknown`
                // has no width to hang over and snaps to the stride anyway.
                let match_len = if is_unknown {
                    0
                } else {
                    match vt {
                        VType::ByteArray => aob_pattern.len(),
                        VType::Str => needle.as_deref().map_or(0, |n| if self.utf16 { n.len() * 2 } else { n.len() }),
                        _ => vt.size(),
                    }
                };

                for window in segment_windows(region_start, region_end, chunk_cap, match_len) {
                    let offset = window.offset;
                    let current_sz = window.size;
                    acc.frontier = window.frontier;
                    let Some((haystack, unreadable)) = read_salvaged(proc, offset, current_sz, 0, &sane) else {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::Other,
                            "[scan] aborted: target exited or internal backend lost mid-scan",
                        ));
                    };
                    if unreadable >= current_sz {
                        eprintln!("[scan] skipping fully-unreadable window @ {offset:#x}+{current_sz:#x}");
                        continue;
                    }
                    if unreadable > 0 {
                        eprintln!(
                            "[scan] partially unreadable @ {offset:#x}+{current_sz:#x}: {unreadable:#x}/{current_sz:#x} bytes unreadable, salvaged rest"
                        );
                    }

                let n = if is_unknown {
                    if vt.size() > 0 {
                        scan_unknown_snapshot(&haystack, offset, vt, step, &mut acc)
                    } else {
                        0
                    }
                } else {
                    match vt {
                        VType::Bit8 => scan_value::<u8>(&haystack, offset, needle.as_deref(), needle2.as_deref(), st, step, &mut acc, self.endianness, self.filter),
                        VType::Bit16 => scan_value::<u16>(&haystack, offset, needle.as_deref(), needle2.as_deref(), st, step, &mut acc, self.endianness, self.filter),
                        VType::Bit32 => scan_value::<u32>(&haystack, offset, needle.as_deref(), needle2.as_deref(), st, step, &mut acc, self.endianness, self.filter),
                        VType::Bit64 => scan_value::<u64>(&haystack, offset, needle.as_deref(), needle2.as_deref(), st, step, &mut acc, self.endianness, self.filter),
                        VType::Bit128 => scan_value::<u128>(&haystack, offset, needle.as_deref(), needle2.as_deref(), st, step, &mut acc, self.endianness, self.filter),
                        VType::Float32 => scan_value::<f32>(&haystack, offset, needle.as_deref(), needle2.as_deref(), st, step, &mut acc, self.endianness, self.filter),
                        VType::Float64 => scan_value::<f64>(&haystack, offset, needle.as_deref(), needle2.as_deref(), st, step, &mut acc, self.endianness, self.filter),
                        VType::ByteArray => scan_aob_chunk(&haystack, offset, &aob_pattern, &mut acc, st),
                        VType::Str => scan_str_chunk(&haystack, offset, needle.as_deref(), &mut acc, self.utf16, self.case_sen),
                        _ => 0,
                    }
                };

                counter.fetch_add(n, Ordering::Relaxed);
                }
            }

            acc.flush_to_file()?;

            let p = ((i + 1) as u64 * 100) / total as u64;
            let prev = progress.load(Ordering::Relaxed);
            if p > prev {
                progress.compare_exchange(prev, p, Ordering::Relaxed, Ordering::Relaxed).ok();
                prog_sender.send(p as f64 / 100.0).ok();
                println!("{} {:.0} {}", obfstr::obfstr!("progress ="), p as f64, obfstr::obfstr!("%"));
            }

            Ok::<_, std::io::Error>(())
        })?;

        let skipped = skips.load(Ordering::Relaxed);
        if skipped > 0 {
            let first = violation.lock().unwrap().clone().unwrap_or_default();
            eprintln!("[scan] {skipped} address-order skip(s); first: {first}");
        }

        // Finalize: write chunk index and header
        let mut shared = writer.lock().unwrap();
        shared.file.flush()?;
        let data_end = shared.file.stream_position()? as usize;
        let entry_count = counter.load(Ordering::Relaxed);

        // Write chunk index at data_end
        let chunk_index_offset = data_end as u64;
        let chunk_count = shared.chunks.len() as u32;
        if chunk_count > 0 {
            let index_bytes = bytemuck::cast_slice(&shared.chunks).to_vec();
            shared.file.write_all(&index_bytes)?;
        }

        // Build value strings as null-terminated fixed-size arrays.  The header has a
        // fixed layout, so a value longer than the field is cut rather than growing it:
        // say so, because a pattern that comes back truncated from the file looks like
        // the file is describing a different search than the one that was run.
        let mut value_bytes = [0u8; 64];
        let value_src = self.value.as_bytes();
        let copy_len = std::cmp::min(value_src.len(), 63);
        if value_src.len() > copy_len {
            eprintln!(
                "[scan] the search value is {} bytes and the header holds {}; the file records only the first {} — re-enter it from the scan window to see the whole thing",
                value_src.len(),
                copy_len,
                copy_len
            );
        }
        value_bytes[..copy_len].copy_from_slice(&value_src[..copy_len]);

        let mut value2_bytes = [0u8; 64];
        let value2_src = self.value2.as_bytes();
        let copy_len2 = std::cmp::min(value2_src.len(), 63);
        if value2_src.len() > copy_len2 {
            eprintln!(
                "[scan] the second search value is {} bytes and the header holds {}; the file records only the first {}",
                value2_src.len(),
                copy_len2,
                copy_len2
            );
        }
        value2_bytes[..copy_len2].copy_from_slice(&value2_src[..copy_len2]);

        // The header must reflect what was actually stored.  `counter` is every match
        // the search found and can exceed that: an out-of-order entry is skipped, and
        // so is a match sitting in the tail a window re-read for its neighbour.  A
        // header that claimed the larger number would have the GUI show a count the
        // reader cannot materialise.
        let stored_count = shared.global_count;
        let header_entry_count = if is_unknown { entry_count } else { stored_count };
        let mut reserved = [0u8; 40];
        write_filter(&mut reserved, self.filter);
        let header = FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: file_version,
            flags: if is_unknown { SCAN_FLAG_SNAPSHOT } else { 0 },
            value_type: self.vt as u32,
            entry_count: header_entry_count,
            scan_type: self.st.to_u32(),
            cmp_mode: self.cmp_mode.as_u32(),
            protection: self.protection.bits() as u32,
            saddress: self.saddress as u64,
            eaddress: self.eaddress as u64,
            alignment: self.alignment.unwrap_or(0) as u32,
            hex: if self.hex { 1 } else { 0 },
            utf16: if self.utf16 { 1 } else { 0 },
            case_sen: if self.case_sen { 1 } else { 0 },
            compress: if compress { 1 } else { 0 },
            chunk_count,
            chunk_index_offset,
            value: value_bytes,
            value2: value2_bytes,
            module_count: modules.len() as u32,
            _reserved: reserved,
        };

        shared.file.seek(SeekFrom::Start(0))?;
        shared.file.write_all(bytemuck::bytes_of(&header))?;
        shared.file.flush()?;

        self.prog.send(1.0).ok();
        self.count.send(stored_count).ok();
        // Report the stored count, and say so when it is not the count that was
        // found, rather than printing a number that disagrees with the result list.
        if entry_count != stored_count {
            eprintln!(
                "[scan] {} match(es) found but {} stored; the difference was dropped, not written — the header and the result list both use {}",
                entry_count, stored_count, stored_count
            );
        }
        let elapsed = t0.elapsed();
        let (c_bytes, u_bytes): (u64, u64) = shared
            .chunks
            .iter()
            .fold((0, 0), |(c, u), ch| (c + ch.compressed_bytes as u64, u + ch.uncompressed_bytes as u64));
        if u_bytes > 0 {
            let ratio = c_bytes as f64 / u_bytes as f64;
            println!(
                "{} {} {} {} {} {} {} ({:.1}%) {} {:?}",
                obfstr::obfstr!("[scan] count ="),
                stored_count.to_formatted_string(&Locale::en),
                obfstr::obfstr!("|"),
                obfstr::obfstr!("compressed ="),
                c_bytes.to_formatted_string(&Locale::en),
                obfstr::obfstr!("of"),
                u_bytes.to_formatted_string(&Locale::en),
                ratio * 100.0,
                obfstr::obfstr!("|"),
                elapsed,
            );
        }
        println!("{} {}", obfstr::obfstr!("Count ="), stored_count.to_formatted_string(&Locale::en));

        Ok(())
    }

    // ── Rescan ──────────────────────────────────────────────────────────

    pub fn rescan(&self, proc: &Process) -> Result<(), Box<dyn std::error::Error>> {
        self.rescan_with(proc, &|| true)
    }

    /// Run the rescan, aborting early when `is_alive` reports the run may not
    /// continue -- the target went away, or the caller's user asked to stop,
    /// which folds into the same hook.  The rescan equivalent of
    /// [`Scan::scan_with`].
    pub fn rescan_with(&self, proc: &Process, is_alive: &(dyn Fn() -> bool + Sync)) -> Result<(), Box<dyn std::error::Error>> {
        if self.vt == VType::ByteArray || self.vt == VType::Str {
            return Err("Rescan not supported for AOB/str types".into());
        }

        if Self::is_snapshot_file(&self.path) {
            self.rescan_from_snapshot(proc, is_alive)
        } else {
            self.rescan_from_entries(proc, is_alive)
        }
    }

    fn rescan_from_snapshot(&self, proc: &Process, is_alive: &(dyn Fn() -> bool + Sync)) -> Result<(), Box<dyn std::error::Error>> {
        let snapshots = self.read_snapshot_entries()?;
        if snapshots.is_empty() {
            self.prog.send(1.0).ok();
            self.count.send(0).ok();
            return Ok(());
        }

        let vt = self.vt;
        let st = self.st;
        let val_s = &self.value;
        let val2_s = &self.value2;
        let Some(parsed) = Parsed::new(vt, st, val_s, val2_s, self.filter)? else {
            self.prog.send(1.0).ok();
            self.count.send(0).ok();
            return Ok(());
        };
        let step = self.alignment.unwrap_or(vt.size()).max(1);
        let val_size = vt.size();
        let ranges = merge_ranges(&self.ranges);
        let header_count = if scan_version(&self.path) >= Some(SCAN_VERSION_V2) {
            read_scan_file_header(&self.path).ok().map(|(_, count)| count)
        } else {
            None
        };
        snapshot_windows_integrity(&snapshots, header_count, vt, step)?;
        let snapshots: Vec<SnapshotEntry> = if ranges.is_empty() {
            snapshots
        } else {
            let mut filtered = Vec::new();
            for snap in snapshots {
                for (from, to) in window_intersections(snap.address, snap.size, &ranges) {
                    let Some(data) = snap.data.get(from..to) else { continue };
                    if data.is_empty() {
                        continue;
                    }
                    filtered.push(SnapshotEntry {
                        address: snap.address + from,
                        size: data.len(),
                        data: data.to_vec(),
                    });
                }
            }
            filtered
        };
        if snapshots.is_empty() {
            self.prog.send(1.0).ok();
            self.count.send(0).ok();
            return Ok(());
        }
        let snap_count = snapshot_windows_integrity(&snapshots, None, vt, step)?;

        let progress_sender = self.prog.clone();
        // See `rescan_from_entries`: the gate and the send are one step so the
        // panel can never be told about a lower percent after a higher one.
        let progress_gate = Arc::new(std::sync::Mutex::new(0u64));
        // Running total of matches found so far, published with the progress
        // ticks below: the count has to move *while* the rescan runs, not only
        // when the file is rewritten at the end.  Tied to the percent-change
        // gate so the feed stays bounded -- the panel drains one message per
        // tick, so an unthrottled per-chunk count would back up behind it.
        let running = Arc::new(AtomicU64::new(0));
        let count_sender = self.count.clone();
        // Progress is counted in aligned slots, which is exactly what the walk
        // below visits and exactly what `aligned_count` summed above.
        let total_slots = snap_count.max(1);
        let seen = Arc::new(AtomicU64::new(0));

        let chunk_sz = (snapshots.len() / rayon::current_num_threads().max(1)).max(1);

        let results: Result<Vec<Vec<StoredEntry>>, std::io::Error> = snapshots
            .par_chunks(chunk_sz)
            .map(|chunk| {
                if !is_alive() {
                    return Err(rescan_aborted());
                }
                let mut out: Vec<StoredEntry> = Vec::new();
                let mut reported = 0usize;

                for snap in chunk {
                    if !is_alive() {
                        return Err(rescan_aborted());
                    }
                    let current = match mm::read(proc, snap.address, snap.size) {
                        Ok(v) => v,
                        Err(_) => continue,
                    };

                    let min_len = std::cmp::min(snap.data.len(), current.len());
                    let mut pos = 0;
                    let mut slots_done = 0u64;

                    while pos + val_size <= min_len {
                        let addr = snap.address + pos;
                        if step > 1 && addr % step != 0 { pos += 1; continue; }

                        let snapshot_val = &snap.data[pos..pos + val_size];
                        let current_val = &current[pos..pos + val_size];

                        if parsed.accepts_bytes(current_val, snapshot_val) {
                            out.push(StoredEntry {
                                address: addr,
                                module_name: None,
                                module_index: 0,
                                module_offset: 0,
                                cur_value: current_val.to_vec(),
                                prev_value: snapshot_val.to_vec(),
                                init_value: snapshot_val.to_vec(),
                            });
                        }

                        pos += step;
                        slots_done += 1;
                        // A window can be tens of megabytes and so hold millions
                        // of slots: check the liveness hook inside the walk, not
                        // only once per window.
                        if slots_done % RESCAN_SLOT_CHECK == 0 && !is_alive() {
                            return Err(rescan_aborted());
                        }
                    }

                    // Progress per window, not per chunk of windows: a single
                    // window can take a visible amount of wall-clock, and the
                    // bar must move while it does.
                    let done = seen.fetch_add(slots_done, Ordering::Relaxed) + slots_done;
                    let p = ((done * 100) / total_slots).min(100);
                    let mut prev_p = progress_gate.lock().unwrap();
                    if p > *prev_p {
                        *prev_p = p;
                        let delta = out.len() - reported;
                        reported = out.len();
                        let found = running.fetch_add(delta as u64, Ordering::Relaxed) + delta as u64;
                        progress_sender.send(p as f64 / 100.0).ok();
                        count_sender.send(found).ok();
                    }
                }

                Ok(out)
            })
            .collect();
        let results = results?;

        let mut matches = Vec::new();
        for m in results {
            matches.extend(m);
        }
        // Rewriting the file is the point of no return for a cancel.
        if !is_alive() {
            return Err(rescan_aborted().into());
        }
        self.write_entry_file_v3(proc, &matches, matches.len() as u64)
            .map(|stored| {
                self.prog.send(1.0).ok();
                self.count.send(stored).ok();
            })
    }

    fn rescan_from_entries(&self, proc: &Process, is_alive: &(dyn Fn() -> bool + Sync)) -> Result<(), Box<dyn std::error::Error>> {
        // V2/V3 with chunk index: reload with visible progress (this read dominates
        // the wall-clock for large result sets). V1 falls back to a raw read.
        if !is_alive() {
            return Err(rescan_aborted().into());
        }
        let (entries, any_modules) = if let Ok(reader) = ScanFileReader::open(&self.path) {
            reader.check_seams().map_err(|e| format!("scan file corrupt: {e}"))?;
            let header_count = reader.entry_count as u64;
            let entries = reader.read_all_entries_with_progress(
                |p| {
                    self.prog.send((p * RESCAN_RELOAD_SHARE).clamp(0.0, 1.0)).ok();
                },
                is_alive,
            )?;
            if entries.len() as u64 != header_count {
                return Err(format!(
                    "scan file corrupt: {} entries parsed but header claims {}",
                    entries.len(),
                    header_count
                )
                .into());
            }
            (entries, !reader.module_names().is_empty())
        } else {
            (self.read_entries()?, false)
        };
        let vt = self.vt;
        let val_size = vt.size();
        let mut entries = entries;
        if !is_alive() {
            return Err(rescan_aborted().into());
        }
        if any_modules {
            let modules = fetch_module_triples(proc);
            anchor_entries(&mut entries, &modules);
        }
        let selected_ranges = merge_ranges(&self.ranges);
        if !selected_ranges.is_empty() {
            entries.retain(|e| span_in_ranges(e.address, val_size, &selected_ranges));
        }
        check_entries_unique(&entries).map_err(|e| Box::<dyn std::error::Error>::from(std::io::Error::other(e)))?;
        let total = entries.len();
        if total == 0 {
            self.prog.send(1.0).ok();
            self.count.send(0).ok();
            return Ok(());
        }

        let st = self.st;
        let cmp = self.cmp_mode;
        let val_s = &self.value;
        let val2_s = &self.value2;
        let Some(parsed) = Parsed::new(vt, st, val_s, val2_s, self.filter)? else {
            self.prog.send(1.0).ok();
            self.count.send(0).ok();
            return Ok(());
        };

        let progress_sender = self.prog.clone();
        // The last percent actually published.  A mutex, not an atomic: the
        // gate and the send have to be one step, or a worker that wins the
        // compare-exchange can be preempted before its send while the next
        // worker publishes a higher percent first -- the panel then receives
        // 40% and afterwards 33%, which this feed exists to prevent.
        let progress_gate = Arc::new(std::sync::Mutex::new(0u64));
        // Same live count as the snapshot path: published only when the
        // percent advances, so the feed stays bounded to the progress ticks.
        let running = Arc::new(AtomicU64::new(0));
        let count_sender = self.count.clone();
        if val_size == 0 {
            self.prog.send(1.0).ok();
            self.count.send(0).ok();
            return Ok(());
        }
        // Progress is counted in entries examined rather than in chunks finished:
        // a chunk of a million entries used to be one step, so the bar sat still
        // for seconds and then jumped.
        let seen = Arc::new(AtomicU64::new(0));
        let total_u64 = entries.len() as u64;

        let chunk_size = (entries.len() / rayon::current_num_threads().max(1)).max(1);

        let results: Result<Vec<Vec<StoredEntry>>, std::io::Error> = entries
            .par_chunks(chunk_size)
            .map(|chunk| {
                if !is_alive() {
                    return Err(rescan_aborted());
                }
                let mut out: Vec<StoredEntry> = Vec::new();
                let mut reported = 0usize;
                // One batched read per batch: External mode turns this into a
                // single `process_vm_readv`, which is what keeps a multi-million
                // entry rescan from becoming a multi-million syscall crawl.
                for batch in chunk.chunks(RESCAN_READ_BATCH) {
                    if !is_alive() {
                        return Err(rescan_aborted());
                    }
                    let read_ranges: Vec<(usize, usize)> = batch.iter().map(|e| (e.address, val_size)).collect();
                    for (entry, read) in batch.iter().zip(mm::read_multi(proc, &read_ranges)) {
                        let Ok(current) = read else { continue };
                        if !parsed.accepts_bytes(&current, compare_base(entry, cmp)) {
                            continue;
                        }
                        out.push(StoredEntry {
                            address: entry.address,
                            module_name: entry.module_name.clone(),
                            module_index: entry.module_index,
                            module_offset: entry.module_offset,
                            cur_value: current,
                            prev_value: entry.cur_value.clone(),
                            init_value: entry.init_value.clone(),
                        });
                    }
                    let done = seen.fetch_add(batch.len() as u64, Ordering::Relaxed) + batch.len() as u64;
                    let p = ((done * 100) / total_u64).min(100);
                    let mut prev_p = progress_gate.lock().unwrap();
                    if p > *prev_p {
                        *prev_p = p;
                        let delta = out.len() - reported;
                        reported = out.len();
                        let found = running.fetch_add(delta as u64, Ordering::Relaxed) + delta as u64;
                        progress_sender.send(RESCAN_RELOAD_SHARE + (p as f64 / 100.0) * (1.0 - RESCAN_RELOAD_SHARE)).ok();
                        count_sender.send(found).ok();
                    }
                }
                Ok(out)
            })
            .collect();
        let results = results?;

        let mut matches = Vec::new();
        for m in results {
            matches.extend(m);
        }
        let total_count = matches.len() as u64;

        // Rewriting the file is the point of no return: a Stop that landed while
        // the comparisons were finishing would otherwise overwrite the previous
        // results with this run's.
        if !is_alive() {
            return Err(rescan_aborted().into());
        }
        self.write_entry_file_v3(proc, &matches, total_count).map(|stored| {
            self.prog.send(1.0).ok();
            self.count.send(stored).ok();
        })
    }

    fn write_entry_file_v3(&self, proc: &Process, matches: &[StoredEntry], count: u64) -> Result<u64, Box<dyn std::error::Error>> {
        let modules = fetch_module_triples(proc);
        let modules_arc = Arc::new(modules);
        let header_size = std::mem::size_of::<FileHeaderV2>();

        let mut file = File::create(&self.path)?;
        file.set_len(header_size as u64)?;
        file.seek(SeekFrom::Start(header_size as u64))?;
        for (name, _, _) in modules_arc.iter() {
            file.write_all(name.as_bytes())?;
            file.write_all(&[0u8])?;
        }

        // Matches must be strictly ascending: EntryAccum drops (and module_ref
        // mis-assigns) out-of-order addresses. Re-anchoring against the live
        // module list can reorder addresses, so make it explicit here.
        let mut matches = matches.to_vec();
        matches.sort_by_key(|e| e.address);

        let writer = Arc::new(std::sync::Mutex::new(SharedWriter::new(file)));
        let violation = Arc::new(std::sync::Mutex::new(None::<String>));
        let skips = Arc::new(AtomicU64::new(0));
        let mut acc = EntryAccum::new(writer.clone(), self.compress, violation, skips, None, modules_arc.clone());
        for e in &matches {
            acc.push_entry(e.address, &e.cur_value, &e.prev_value, &e.init_value);
        }
        acc.flush_to_file()?;

        let mut shared = writer.lock().unwrap();
        shared.file.flush()?;
        let data_end = shared.file.stream_position()? as usize;
        let chunk_index_offset = data_end as u64;
        let chunk_count = shared.chunks.len() as u32;
        if chunk_count > 0 {
            let index_bytes = bytemuck::cast_slice(&shared.chunks).to_vec();
            shared.file.write_all(&index_bytes)?;
        }

        if shared.global_count != count {
            let n = shared.global_count;
            eprintln!(
                "[scan] entry count mismatch: {} matches requested but {} stored (skips) — header uses {}",
                count, n, n
            );
        }

        let mut value_bytes = [0u8; 64];
        let value_src = self.value.as_bytes();
        let copy_len = std::cmp::min(value_src.len(), 63);
        value_bytes[..copy_len].copy_from_slice(&value_src[..copy_len]);

        let mut value2_bytes = [0u8; 64];
        let value2_src = self.value2.as_bytes();
        let copy_len2 = std::cmp::min(value2_src.len(), 63);
        value2_bytes[..copy_len2].copy_from_slice(&value2_src[..copy_len2]);

        let mut reserved = [0u8; 40];
        write_filter(&mut reserved, self.filter);
        let header = FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V3,
            flags: 0,
            value_type: self.vt as u32,
            entry_count: shared.global_count,
            scan_type: self.st.to_u32(),
            cmp_mode: self.cmp_mode.as_u32(),
            protection: self.protection.bits() as u32,
            saddress: self.saddress as u64,
            eaddress: self.eaddress as u64,
            alignment: self.alignment.unwrap_or(0) as u32,
            hex: if self.hex { 1 } else { 0 },
            utf16: if self.utf16 { 1 } else { 0 },
            case_sen: if self.case_sen { 1 } else { 0 },
            compress: if self.compress { 1 } else { 0 },
            chunk_count,
            chunk_index_offset,
            value: value_bytes,
            value2: value2_bytes,
            module_count: modules_arc.len() as u32,
            _reserved: reserved,
        };

        shared.file.seek(SeekFrom::Start(0))?;
        shared.file.write_all(bytemuck::bytes_of(&header))?;
        shared.file.flush()?;

        let stored = shared.global_count;
        drop(shared);

        self.prog.send(1.0).ok();
        self.count.send(stored).ok();
        println!("{} {}", obfstr::obfstr!("Count ="), stored.to_formatted_string(&Locale::en));

        Ok(stored)
    }

    // ── Read entries from scan file ─────────────────────────────────────

    pub fn read_snapshot_entries(&self) -> Result<Vec<SnapshotEntry>, Box<dyn std::error::Error>> {
        read_snapshot_entries_free(&self.path)
    }

    pub fn read_entries(&self) -> Result<Vec<StoredEntry>, Box<dyn std::error::Error>> {
        // Try V2 format first
        if let Ok(reader) = ScanFileReader::open(&self.path) {
            return reader.read_all_entries();
        }

        // Fall back to V1
        let mut file = File::open(&self.path)?;

        let header_size = std::mem::size_of::<FileHeaderV1>();
        let mut header_bytes = vec![0u8; header_size];
        if file.read_exact(&mut header_bytes).is_err() {
            return self.read_entries_old();
        }
        let header: &FileHeaderV1 = bytemuck::from_bytes(&header_bytes);

        if header.magic != SCAN_MAGIC {
            return self.read_entries_old();
        }

        if header.flags & SCAN_FLAG_SNAPSHOT != 0 {
            return self.convert_snapshot_to_entries();
        }

        let entry_count = header.entry_count;
        if entry_count == 0 {
            return Ok(Vec::new());
        }

        let compressed = header.flags & SCAN_FLAG_COMPRESSED != 0;
        let data_size = if compressed {
            header.compressed_size as usize
        } else {
            let meta = file.metadata()?;
            meta.len().saturating_sub(header_size as u64) as usize
        };

        let mut raw = vec![0u8; data_size];
        file.read_exact(&mut raw)?;

        let data = if compressed {
            lz4_flex::decompress_size_prepended(&raw)?
        } else {
            raw
        };

        let vt = VType::from_repr(header.value_type as usize).unwrap_or(VType::Bit32);
        let val_size = vt.size();
        let mut entries: Vec<StoredEntry> = Vec::with_capacity(entry_count as usize);
        let mut off = 0;

        while off < data.len() {
            let addr = varint_decode(&data, &mut off) as usize;

            if val_size > 0 {
                if off + val_size * 3 > data.len() { break; }
                let cur = data[off..off + val_size].to_vec(); off += val_size;
                let prev = data[off..off + val_size].to_vec(); off += val_size;
                let init = data[off..off + val_size].to_vec(); off += val_size;
                entries.push(StoredEntry { address: addr, module_name: None, module_index: 0, module_offset: 0, cur_value: cur, prev_value: prev, init_value: init });
            } else {
                let val_len = varint_decode(&data, &mut off) as usize;
                if off + val_len > data.len() { break; }
                let cur = data[off..off + val_len].to_vec(); off += val_len;
                entries.push(StoredEntry { address: addr, module_name: None, module_index: 0, module_offset: 0, cur_value: cur.clone(), prev_value: cur.clone(), init_value: cur });
            }
        }

        Ok(entries)
    }

    fn convert_snapshot_to_entries(&self) -> Result<Vec<StoredEntry>, Box<dyn std::error::Error>> {
        let snapshots = self.read_snapshot_entries()?;
        let vt = self.vt;
        let val_size = vt.size();
        let step = self.alignment.unwrap_or(val_size).max(1);
        let mut entries = Vec::new();

        for snap in &snapshots {
            let mut pos = 0;
            while pos + val_size <= snap.size.min(snap.data.len()) {
                let addr = snap.address + pos;
                if step > 1 && addr % step != 0 { pos += 1; continue; }
                let val = &snap.data[pos..pos + val_size];
                entries.push(StoredEntry {
                    address: addr,
                    module_name: None,
                    module_index: 0,
                    module_offset: 0,
                    cur_value: val.to_vec(),
                    prev_value: val.to_vec(),
                    init_value: val.to_vec(),
                });
                pos += step;
            }
        }

        Ok(entries)
    }

    fn read_entries_old(&self) -> Result<Vec<StoredEntry>, Box<dyn std::error::Error>> {
        let data = self.read_temp()?;
        let vt = self.vt;
        let val_size = vt.size();
        let mut entries = Vec::new();

        if val_size > 0 {
            let entry_size = std::mem::size_of::<usize>() + val_size * 3;
            for chunk in data.chunks_exact(entry_size) {
                let addr = usize::from_ne_bytes(chunk[..std::mem::size_of::<usize>()].try_into().unwrap());
                let cur = chunk[std::mem::size_of::<usize>()..std::mem::size_of::<usize>() + val_size].to_vec();
                let prev = chunk[std::mem::size_of::<usize>() + val_size..std::mem::size_of::<usize>() + val_size * 2].to_vec();
                let init = chunk[std::mem::size_of::<usize>() + val_size * 2..std::mem::size_of::<usize>() + val_size * 3].to_vec();
                entries.push(StoredEntry { address: addr, module_name: None, module_index: 0, module_offset: 0, cur_value: cur, prev_value: prev, init_value: init });
            }
        } else {
            let mut off = 0;
            while off + std::mem::size_of::<usize>() + std::mem::size_of::<u64>() <= data.len() {
                let addr = usize::from_ne_bytes(data[off..off + std::mem::size_of::<usize>()].try_into().unwrap());
                off += std::mem::size_of::<usize>();
                let len = u64::from_ne_bytes(data[off..off + std::mem::size_of::<u64>()].try_into().unwrap()) as usize;
                off += std::mem::size_of::<u64>();
                let cur = data[off..off + len].to_vec();
                off += len;
                entries.push(StoredEntry { address: addr, module_name: None, module_index: 0, module_offset: 0, cur_value: cur.clone(), prev_value: cur.clone(), init_value: cur });
            }
        }

        Ok(entries)
    }

    pub fn read_temp(&self) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let temp_dir = env::temp_dir();
        let custom_dir = temp_dir.join("muramasa");
        let file_name = obfstr::obfstring!("scan.bin");
        let temp_file_path = custom_dir.join(file_name);

        let file = File::open(&temp_file_path)?;
        let mut data = Vec::new();
        BufReader::new(file).read_to_end(&mut data)?;

        Ok(data)
    }

    pub fn addresses(&self, proc: &Process) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
        let mut entries = self.read_entries()?;
        if entries.iter().any(|e| e.is_module()) {
            let modules = pm::ModuleInfo::modules(*proc)
                .map(|ms| pm::ModuleInfo::display_triples(&ms))
                .unwrap_or_default();
            anchor_entries(&mut entries, &modules);
        }
        Ok(entries.into_iter().map(|e| e.address).collect())
    }
}

// ── Standalone scan file reader ──────────────────────────────────────────

pub fn scan_version(path: &std::path::Path) -> Option<u32> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut peek = [0u8; 8];
    file.read_exact(&mut peek).ok()?;
    if &peek[..4] != SCAN_MAGIC {
        return None;
    }
    Some(u32::from_le_bytes(peek[4..8].try_into().ok()?))
}

pub fn read_scan_file_header(path: &std::path::Path) -> Result<(VType, u64), Box<dyn std::error::Error>> {
    let mut file = std::fs::File::open(path)?;
    let mut peek = [0u8; 8];
    file.read_exact(&mut peek)?;
    if &peek[..4] != SCAN_MAGIC {
        return Err("Invalid scan file: bad magic".into());
    }
    let version = u32::from_le_bytes(peek[4..8].try_into().unwrap());

    if version >= SCAN_VERSION_V2 {
        let header_size = std::mem::size_of::<FileHeaderV2>();
        let mut header_bytes = vec![0u8; header_size];
        header_bytes[..8].copy_from_slice(&peek);
        file.read_exact(&mut header_bytes[8..])?;
        let h: &FileHeaderV2 = bytemuck::from_bytes(&header_bytes);
        let vt = VType::from_repr(h.value_type as usize).unwrap_or(VType::Bit32);
        Ok((vt, h.entry_count))
    } else {
        let mut v1_bytes = vec![0u8; std::mem::size_of::<FileHeaderV1>()];
        v1_bytes[..8].copy_from_slice(&peek);
        file.read_exact(&mut v1_bytes[8..])?;
        let h: &FileHeaderV1 = bytemuck::from_bytes(&v1_bytes);
        let vt = VType::from_repr(h.value_type as usize).unwrap_or(VType::Bit32);
        Ok((vt, h.entry_count))
    }
}

/// The value class and tolerance a scan file was written with.
///
/// `None` when the file cannot be read or predates the field; both mean the
/// caller should treat the scan as exact ([`ValueFilter::ANY`]).
pub fn read_scan_filter(path: &std::path::Path) -> Option<ValueFilter> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut header_bytes = vec![0u8; std::mem::size_of::<FileHeaderV2>()];
    file.read_exact(&mut header_bytes).ok()?;
    if &header_bytes[..4] != SCAN_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(header_bytes[4..8].try_into().ok()?);
    if version < SCAN_VERSION_V2 {
        return None;
    }
    let h: &FileHeaderV2 = bytemuck::from_bytes(&header_bytes);
    let reserved = h._reserved;
    Some(read_filter(&reserved))
}

pub fn read_snapshot_entries_free(path: &std::path::Path) -> Result<Vec<SnapshotEntry>, Box<dyn std::error::Error>> {
    let mut file = File::open(path)?;

    // Peek magic + version
    let mut peek = [0u8; 8];
    file.read_exact(&mut peek)?;
    if &peek[..4] != SCAN_MAGIC {
        return Err("Unknown snapshot file format".into());
    }
    let version = u32::from_le_bytes(peek[4..8].try_into().unwrap());

    if version >= SCAN_VERSION_V2 {
        // V2 format — read header and chunk index, then parse each chunk
        let header_size = std::mem::size_of::<FileHeaderV2>();
        let mut header_bytes = vec![0u8; header_size];
        header_bytes[..8].copy_from_slice(&peek);
        file.read_exact(&mut header_bytes[8..])?;
        let h: &FileHeaderV2 = bytemuck::from_bytes(&header_bytes);
        if h.flags & SCAN_FLAG_SNAPSHOT == 0 {
            return Err("Not a snapshot file".into());
        }

        let chunk_count = h.chunk_count as usize;
        let chunk_index_offset = h.chunk_index_offset as u64;
        let mut chunk_index = Vec::with_capacity(chunk_count);
        if chunk_count > 0 {
            file.seek(SeekFrom::Start(chunk_index_offset))?;
            let index_size = chunk_count * std::mem::size_of::<ChunkIndexEntry>();
            let mut index_bytes = vec![0u8; index_size];
            file.read_exact(&mut index_bytes)?;
            let entries: &[ChunkIndexEntry] = bytemuck::cast_slice(&index_bytes);
            chunk_index.extend_from_slice(entries);
        }

        let mut entries: Vec<SnapshotEntry> = Vec::new();
        for ci in &chunk_index {
            file.seek(SeekFrom::Start(ci.file_offset))?;
            let mut raw = vec![0u8; ci.compressed_bytes as usize];
            file.read_exact(&mut raw)?;
            let data: Vec<u8> = if ci.compressed_bytes != ci.uncompressed_bytes && ci.compressed_bytes > 0 {
                lz4_flex::decompress_size_prepended(&raw)?
            } else {
                raw
            };

            let mut off = 0;
            while off + 16 <= data.len() {
                let addr = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize; off += 8;
                let size = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize; off += 8;
                if off + size > data.len() { break; }
                let chunk = data[off..off + size].to_vec(); off += size;
                entries.push(SnapshotEntry { address: addr, size, data: chunk });
            }
        }

        Ok(entries)
    } else {
        read_snapshot_entries_v1_free(path, &peek)
    }
}

fn read_snapshot_entries_v1_free(path: &std::path::Path, peek: &[u8]) -> Result<Vec<SnapshotEntry>, Box<dyn std::error::Error>> {
    let mut file = File::open(path)?;

    let header_size = std::mem::size_of::<FileHeaderV1>();
    let mut header_bytes = vec![0u8; header_size];
    header_bytes[..peek.len()].copy_from_slice(peek);
    file.read_exact(&mut header_bytes[peek.len()..])?;
    let header: &FileHeaderV1 = bytemuck::from_bytes(&header_bytes);

    if header.magic != SCAN_MAGIC {
        return Err("Invalid scan file".into());
    }
    if header.flags & SCAN_FLAG_SNAPSHOT == 0 {
        return Err("Not a snapshot file".into());
    }

    let compressed = header.flags & SCAN_FLAG_COMPRESSED != 0;
    let data_size = if compressed {
        header.compressed_size as usize
    } else {
        let meta = file.metadata()?;
        meta.len().saturating_sub(header_size as u64) as usize
    };

    let mut raw = vec![0u8; data_size];
    file.read_exact(&mut raw)?;

    let data = if compressed {
        lz4_flex::decompress_size_prepended(&raw)?
    } else {
        raw
    };

    let mut entries: Vec<SnapshotEntry> = Vec::new();
    let mut off = 0;
    let data_len = data.len();

    while off + 16 <= data_len {
        let addr = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize; off += 8;
        let size = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize; off += 8;
        if off + size > data_len { break; }
        let chunk = data[off..off + size].to_vec(); off += size;
        entries.push(SnapshotEntry { address: addr, size, data: chunk });
    }

    Ok(entries)
}

/// Validate the structure of a scan file before it is reopened.
///
/// This is O(#chunks): magic, version, header, and the chunk index with its
/// seams (or, for a snapshot, the container and the ranges its chunks name).
/// The values are deliberately not decoded.  A result set holds one entry per
/// hit, so decoding one to inspect it would allocate a [`StoredEntry`] per hit —
/// gibibytes for a large scan — on whatever thread called this.
///
/// The entry-level invariants belong where the entries are read anyway:
/// [`ScanFileReader`] re-checks the seams and the entry count, the snapshot's
/// windows are checked by [`snapshot_windows_integrity`], and
/// `rescan_from_entries` refuses duplicate addresses via
/// [`check_entries_unique`] before it rewrites the file.
///
/// Returns the header's entry count on success.
pub fn validate_scan_file(path: &std::path::Path) -> Result<u64, String> {
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut peek = [0u8; 8];
    file.read_exact(&mut peek).map_err(|_| "scan file is too short to hold a header".to_string())?;
    if &peek[..4] != SCAN_MAGIC {
        return Err("invalid scan file: bad magic".into());
    }
    let version = u32::from_le_bytes(peek[4..8].try_into().unwrap());

    if version >= SCAN_VERSION_V2 {
        let reader = ScanFileReader::open(path).map_err(|e| e.to_string())?;
        if reader.is_snapshot() {
            reader.check_snapshot_container()?;
        } else {
            reader.check_seams().map_err(|e| e.to_string())?;
        }
        return Ok(reader.entry_count as u64);
    }

    // V1 is a single blob with no index, so its header is the whole structure.
    let (_, count) = read_scan_file_header(path).map_err(|e| e.to_string())?;
    Ok(count)
}

/// All entry identities must be unique; duplicate addresses would rescan into
/// duplicated rows.  A module-anchored entry's identity is its slot in the
/// file's module table plus its offset: the table holds one row per mapping in
/// base order, so the slot is what tells two mappings of one file name apart.
/// Keying on the name would call them duplicates and refuse a file the rescan
/// handles perfectly well (each entry anchors back onto its own copy).  Raw
/// entries are keyed by absolute address, so V2 and V3 files validate alike.
fn check_entries_unique(entries: &[StoredEntry]) -> Result<(), String> {
    let mut keys: Vec<(usize, Option<&str>, usize)> = entries
        .iter()
        .map(|e| match e.module_name.as_deref() {
            Some(name) => (e.module_index, Some(name), e.module_offset),
            None => (0, None, e.address),
        })
        .collect();
    keys.sort_unstable();
    for w in keys.windows(2) {
        if w[0] == w[1] {
            let (slot, where_p, val) = &w[0];
            let loc = match where_p {
                Some(n) => format!("{n}+{val:#x} (module slot {slot})"),
                None => format!("{val:#x}"),
            };
            return Err(format!("scan file contains duplicate address {loc}"));
        }
    }
    Ok(())
}

/// Integrity of a decoded snapshot: windows must be pairwise disjoint (sort by
/// start, adjacent end <= next start), because overlapping windows would rescan
/// the same bytes twice, and — when the header count is known — the windows must
/// cover exactly the values that header claims.  Returns the value count the
/// windows hold.
fn snapshot_windows_integrity(windows: &[SnapshotEntry], header_count: Option<u64>, vt: VType, step: usize) -> Result<u64, String> {
    check_snapshot_windows_disjoint(windows)?;
    let aligned = windows.iter().map(|w| aligned_count(w.address, w.size, vt.size(), step)).sum::<u64>();
    if let Some(header_count) = header_count {
        if aligned != header_count {
            return Err(format!(
                "snapshot file corrupt: header entry_count {} but windows contain {} aligned values",
                header_count, aligned
            ));
        }
    }
    Ok(aligned)
}

/// Snapshot windows must be pairwise disjoint (sort by start, adjacent end <=
/// next start). Overlapping windows would rescan the same bytes twice.
fn check_snapshot_windows_disjoint(windows: &[SnapshotEntry]) -> Result<(), String> {
    let mut ranges: Vec<(usize, usize)> = windows.iter().map(|w| (w.address, w.address + w.size)).collect();
    ranges.sort_unstable();
    for w in ranges.windows(2) {
        if w[0].1 > w[1].0 {
            return Err(format!(
                "scan snapshot windows overlap: [{:#x}, {:#x}) and [{:#x}, {:#x})",
                w[0].0, w[0].1, w[1].0, w[1].1
            ));
        }
    }
    Ok(())
}

fn aligned_count(start: usize, size: usize, val_size: usize, step: usize) -> u64 {
    if val_size == 0 {
        return 0;
    }
    let mut count = 0;
    let mut pos = 0;
    while pos + val_size <= size {
        if step > 1 && (start + pos) % step != 0 {
            pos += 1;
            continue;
        }
        count += 1;
        pos += step;
    }
    count
}

pub fn read_scan_file_entries(path: &std::path::Path) -> Result<(VType, Vec<StoredEntry>), Box<dyn std::error::Error>> {
    // Try V2 first
    if let Ok(reader) = ScanFileReader::open(path) {
        let vt = reader.vt;
        let entries = reader.read_all_entries()?;
        return Ok((vt, entries));
    }

    // Fall back to V1
    let mut file = std::fs::File::open(path)?;
    let mut peek = [0u8; 8];
    file.read_exact(&mut peek)?;
    if &peek[..4] != SCAN_MAGIC {
        return Err("Invalid scan file: bad magic".into());
    }
    let version = u32::from_le_bytes(peek[4..8].try_into().unwrap());

    if version >= SCAN_VERSION_V2 {
        // Already tried ScanFileReader::open, which failed — shouldn't reach here
        return Err("V2 scan file but ScanFileReader failed to open".into());
    }

    // V1 (old format) — single blob, possibly compressed
    let header_size = std::mem::size_of::<FileHeaderV1>();
    let mut v1_bytes = vec![0u8; header_size];
    v1_bytes[..8].copy_from_slice(&peek);
    file.read_exact(&mut v1_bytes[8..])?;
    let header: &FileHeaderV1 = bytemuck::from_bytes(&v1_bytes);

    let vt = VType::from_repr(header.value_type as usize).unwrap_or(VType::Bit32);
    let val_size = vt.size();

    if header.flags & SCAN_FLAG_SNAPSHOT != 0 {
        let compressed = header.flags & SCAN_FLAG_COMPRESSED != 0;
        let data_size = if compressed { header.compressed_size as usize } else {
            let meta = file.metadata()?;
            meta.len().saturating_sub(header_size as u64) as usize
        };
        let mut raw = vec![0u8; data_size];
        file.read_exact(&mut raw)?;
        let data = if compressed { lz4_flex::decompress_size_prepended(&raw)? } else { raw };
        let step = val_size.max(1);
        let mut entries = Vec::new();
        let mut off = 0;
        while off + 16 <= data.len() {
            let addr = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize; off += 8;
            let size = u64::from_le_bytes(data[off..off + 8].try_into().unwrap()) as usize; off += 8;
            if off + size > data.len() { break; }
            let chunk = &data[off..off + size]; off += size;
            let mut pos = 0;
            while pos + val_size <= size {
                let a = addr + pos;
                if step > 1 && a % step != 0 { pos += 1; continue; }
                let v = chunk[pos..pos + val_size].to_vec();
                entries.push(StoredEntry { address: a, module_name: None, module_index: 0, module_offset: 0, cur_value: v.clone(), prev_value: v.clone(), init_value: v });
                pos += step;
            }
        }
        return Ok((vt, entries));
    }

    let entry_count = header.entry_count;
    if entry_count == 0 {
        return Ok((vt, Vec::new()));
    }

    let compressed = header.flags & SCAN_FLAG_COMPRESSED != 0;
    let data_size = if compressed { header.compressed_size as usize } else {
        let meta = file.metadata()?;
        meta.len().saturating_sub(header_size as u64) as usize
    };

    let mut raw = vec![0u8; data_size];
    file.read_exact(&mut raw)?;
    let data = if compressed { lz4_flex::decompress_size_prepended(&raw)? } else { raw };

    let mut entries = Vec::with_capacity(entry_count as usize);
    let mut off = 0;

    while off < data.len() {
        let addr = varint_decode(&data, &mut off) as usize;

        if val_size > 0 {
            if off + val_size * 3 > data.len() { break; }
            let cur = data[off..off + val_size].to_vec(); off += val_size;
            let prev = data[off..off + val_size].to_vec(); off += val_size;
            let init = data[off..off + val_size].to_vec(); off += val_size;
            entries.push(StoredEntry { address: addr, module_name: None, module_index: 0, module_offset: 0, cur_value: cur, prev_value: prev, init_value: init });
        } else {
            let val_len = varint_decode(&data, &mut off) as usize;
            if off + val_len > data.len() { break; }
            let cur = data[off..off + val_len].to_vec(); off += val_len;
            entries.push(StoredEntry { address: addr, module_name: None, module_index: 0, module_offset: 0, cur_value: cur.clone(), prev_value: cur.clone(), init_value: cur });
        }
    }

    Ok((vt, entries))
}

// ── Public free function ─────────────────────────────────────────────────

pub fn parse_aob(s: &str) -> Vec<Option<u8>> {
    Scan::parse_aob(s)
}

// ── Value parsing ────────────────────────────────────────────────────────

/// Parse an integer scan value.  Plain literals keep full-range `0x` / decimal
/// parsing; anything containing an operator is evaluated as a math expression
/// and range-checked against the target width (so `9230 + 50` works, and a
/// narrow type fails cleanly instead of panicking on overflow).
fn eval_int<T>(s: &str) -> Result<T, String>
where
    T: common::FromStr + TryFrom<i128>,
    <T as TryFrom<i128>>::Error: std::fmt::Display,
{
    let has_op = s.bytes().any(|b| matches!(b, b'+' | b'-' | b'*' | b'/' | b'(' | b')'));
    if has_op {
        let v = common::eval_maths::<i128>(s).map_err(|e| e.to_string())?;
        T::try_from(v).map_err(|e| e.to_string())
    } else {
        common::from_str::<T>(s)
    }
}

/// A numeric scan value type that understands math expressions.  Implemented by
/// every [`VType`] backing type so the initial scan (`needle_bytes`), the
/// snapshot rescan and the entry rescan all parse values identically.
trait ScanValue: Sized {
    fn parse_scan(s: &str) -> Result<Self, String>;
}

macro_rules! impl_scan_value_int {
    ($($t:ty),*) => {
        $(impl ScanValue for $t {
            fn parse_scan(s: &str) -> Result<Self, String> { eval_int::<Self>(s) }
        })*
    };
}
impl_scan_value_int!(u8, u16, u32, u64, u128);

macro_rules! impl_scan_value_float {
    ($($t:ty),*) => {
        $(impl ScanValue for $t {
            fn parse_scan(s: &str) -> Result<Self, String> {
                common::eval_maths::<Self>(s).map_err(|e| e.to_string())
            }
        })*
    };
}
impl_scan_value_float!(f32, f64);

fn parse_str_to_bytes(s: &str, vt: VType, endian: common::Endian) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    // Numeric scan values accept a small math expression (`9230 + 50`,
    // `(0x1000 + 4) * 2`) on top of plain decimal / `0x` literals, matching the
    // debugger's value fields.  `Str` / `ByteArray` are taken verbatim.
    let r = match vt {
        VType::Bit8 => <u8 as ScanValue>::parse_scan(s).map(|v| v.to_bytes(endian)),
        VType::Bit16 => <u16 as ScanValue>::parse_scan(s).map(|v| v.to_bytes(endian)),
        VType::Bit32 => <u32 as ScanValue>::parse_scan(s).map(|v| v.to_bytes(endian)),
        VType::Bit64 => <u64 as ScanValue>::parse_scan(s).map(|v| v.to_bytes(endian)),
        VType::Bit128 => <u128 as ScanValue>::parse_scan(s).map(|v| v.to_bytes(endian)),
        VType::Float32 => <f32 as ScanValue>::parse_scan(s).map(|v| v.to_bytes(endian)),
        VType::Float64 => <f64 as ScanValue>::parse_scan(s).map(|v| v.to_bytes(endian)),
        VType::ByteArray | VType::Str => Ok(s.as_bytes().to_vec()),
        _ => Err("Unsupported value type".to_string()),
    };
    r.map_err(|e| format!("Failed to parse '{}' as {}: {}", s, vt, e).into())
}

// ── Unknown snapshot scan ────────────────────────────────────────────────

fn scan_unknown_snapshot(haystack: &[u8], base_addr: usize, vt: VType, step: usize, acc: &mut EntryAccum) -> u64 {
    let val_size = vt.size();
    if val_size == 0 || haystack.is_empty() { return 0; }
    if !acc.check_increasing(base_addr) {
        acc.record_violation(base_addr);
        return 0;
    }

    // Write one snapshot entry per chunk: address + size + raw bytes
    let addr_bytes = (base_addr as u64).to_le_bytes();
    let size_bytes = (haystack.len() as u64).to_le_bytes();
    acc.data.extend_from_slice(&addr_bytes);
    acc.data.extend_from_slice(&size_bytes);
    acc.data.extend_from_slice(haystack);
    // Increment entry_count so flush_to_file records the correct count
    acc.entry_count += 1;
    acc.maybe_flush();

    // Count how many aligned values are in this chunk
    let mut count = 0;
    let mut pos = 0;
    while pos + val_size <= haystack.len() {
        let addr = base_addr + pos;
        if step > 1 && addr % step != 0 { pos += 1; continue; }
        count += 1;
        pos += step;
    }
    count as u64
}

// ── Scan helpers (per value type) ────────────────────────────────────────

fn write_entry<T: bytemuck::Pod>(addr: usize, val: &T, acc: &mut EntryAccum) {
    let bytes = bytemuck::bytes_of(val);
    acc.push_entry(addr, bytes, bytes, bytes);
}

#[allow(clippy::too_many_arguments)]
fn scan_value<T>(
    haystack: &[u8], base_addr: usize,
    needle: Option<&[u8]>, needle2: Option<&[u8]>,
    st: ScanType, step: usize, acc: &mut EntryAccum, endian: common::Endian,
    filter: ValueFilter,
) -> u64
where
    T: bytemuck::Pod + common::FromBytes + CmpNum,
{
    let val_size = std::mem::size_of::<T>();
    if haystack.len() < val_size { return 0; }

    match st {
        ScanType::Unknown => {
            // Unknown is handled by scan_unknown_snapshot – this arm should not be reached
            // but kept for safety: write entries directly
            let mut count = 0;
            let mut pos = 0;
            while pos + val_size <= haystack.len() {
                let addr = base_addr + pos;
                if step > 1 && addr % step != 0 { pos += 1; continue; }
                let val: T = T::from_bytes(&haystack[pos..pos + val_size], endian);
                write_entry(addr, &val, acc);
                count += 1;
                pos += step;
            }
            count
        }
        ScanType::Equal if !filter.has_tolerance() && needle.is_some() => {
            let Some(n) = needle else { return 0 };
            let mut count = 0;
            for offset in memmem::find_iter(haystack, n) {
                if offset + val_size > haystack.len() { continue; }
                let addr = base_addr + offset;
                if step > 1 && addr % step != 0 { continue; }
                let val: T = T::from_bytes(&haystack[offset..offset + val_size], endian);
                // Every match holds the same value, so the class and noise
                // gate keep them all or drop them all.
                if !class_passes(filter, val) || !noise_passes(filter, val) { continue; }
                write_entry(addr, &val, acc);
                count += 1;
            }
            count
        }
        ScanType::Equal | ScanType::Less | ScanType::Greater | ScanType::Between => {
            let cmp_val: Option<T> = needle.and_then(|n| {
                if n.len() >= val_size { Some(T::from_bytes(&n[..val_size], endian)) } else { None }
            });
            let cmp_val2: Option<T> = needle2.and_then(|n| {
                if n.len() >= val_size { Some(T::from_bytes(&n[..val_size], endian)) } else { None }
            });

            let mut count = 0;
            let mut pos = 0;
            while pos + val_size <= haystack.len() {
                let addr = base_addr + pos;
                if step > 1 && addr % step != 0 { pos += 1; continue; }
                let val: T = T::from_bytes(&haystack[pos..pos + val_size], endian);
                if accepts(st, val, val, cmp_val, cmp_val2, filter) {
                    write_entry(addr, &val, acc);
                    count += 1;
                }
                pos += step;
            }
            count
        }
        _ => 0,
    }
}

// ── Segment windowing ──────────────────────────────────────────────────────
//
// A region is read in windows rather than all at once, and a match that
// straddles two of them is in neither whole.  That failure is invisible from
// outside: the scan completes and reports a count, just a smaller one, and for an
// AOB whose only occurrence happens to cross a boundary the count is zero.  So
// each window is read `match_len - 1` bytes past the distance it advances, and the
// addresses it can still contribute are worked out rather than left to the
// address-order check -- an overlap duplicate reported there as an ordering bug
// would bury the real ones.

fn scan_aob_chunk(
    haystack: &[u8], base_addr: usize,
    pattern: &[Option<u8>], acc: &mut EntryAccum, _st: ScanType,
) -> u64 {
    if pattern.is_empty() || haystack.len() < pattern.len() {
        return 0;
    }
    let mut count = 0;
    for i in 0..=haystack.len() - pattern.len() {
        if pattern.iter().enumerate().all(|(j, p)| p.map_or(true, |b| haystack[i + j] == b)) {
            let addr = base_addr + i;
            if !acc.check_increasing(addr) {
                acc.record_violation(addr);
                continue;
            }
            let (r, off) = acc.module_ref(addr);
            varint_encode(r, &mut acc.data);
            varint_encode(off, &mut acc.data);
            varint_encode(pattern.len() as u64, &mut acc.data);
            acc.data.extend_from_slice(&haystack[i..i + pattern.len()]);
            acc.maybe_flush();
            count += 1;
        }
    }
    count
}

fn scan_str_chunk(
    haystack: &[u8], base_addr: usize,
    needle: Option<&[u8]>, acc: &mut EntryAccum,
    utf16: bool, _case_sen: bool,
) -> u64 {
    let Some(n) = needle else { return 0 };
    if n.is_empty() { return 0; }

    let needle_bytes = if utf16 {
        let utf16: Vec<u16> = String::from_utf8_lossy(n).encode_utf16().collect();
        let mut bytes = Vec::with_capacity(utf16.len() * 2);
        for &c in &utf16 {
            bytes.extend_from_slice(&c.to_le_bytes());
        }
        bytes
    } else {
        n.to_vec()
    };

    let mut count = 0;
    for offset in memmem::find_iter(haystack, &needle_bytes) {
        let addr = base_addr + offset;
        if !acc.check_increasing(addr) {
            acc.record_violation(addr);
            continue;
        }
        let end = std::cmp::min(offset + needle_bytes.len(), haystack.len());
        let data = &haystack[offset..end];
        let (r, off) = acc.module_ref(addr);
        varint_encode(r, &mut acc.data);
        varint_encode(off, &mut acc.data);
        varint_encode(data.len() as u64, &mut acc.data);
        acc.data.extend_from_slice(data);
        acc.maybe_flush();
        count += 1;
    }
    count
}

// ── Rescan comparison ────────────────────────────────────────────────────

/// A scan's comparison, compiled once per rescan.
///
/// The typed target strings are parsed here, outside every loop: a rescan walks
/// millions of slots and re-parsing `"3.14"` in each of them was the most
/// expensive thing the comparison did.  The filter rides along so that both
/// halves of what a scan accepts are decided in one place.
struct Matcher<T> {
    st: ScanType,
    v1: Option<T>,
    v2: Option<T>,
    filter: ValueFilter,
}

impl<T: ScanValue + CmpNum> Matcher<T> {
    fn new(st: ScanType, value: &str, value2: &str, filter: ValueFilter) -> Result<Self, String> {
        let v1 = if st.needs_value() && !is_class_only(st, value, filter) { Some(T::parse_scan(value)?) } else { None };
        let v2 = if st.needs_value2() { Some(T::parse_scan(value2)?) } else { None };
        Ok(Self { st, v1, v2, filter })
    }

    #[inline]
    fn check(&self, cur: T, base: T) -> bool {
        accepts(self.st, cur, base, self.v1, self.v2, self.filter)
    }
}

/// [`Matcher`] resolved against the scan's value type: the one entry point a
/// rescan needs, whatever the type it is walking.
enum Parsed {
    U8(Matcher<u8>),
    U16(Matcher<u16>),
    U32(Matcher<u32>),
    U64(Matcher<u64>),
    U128(Matcher<u128>),
    F32(Matcher<f32>),
    F64(Matcher<f64>),
}

impl Parsed {
    /// `None` for a value type that has no numeric comparison (`AOB`, strings).
    fn new(vt: VType, st: ScanType, value: &str, value2: &str, filter: ValueFilter) -> Result<Option<Self>, String> {
        let parsed = match vt {
            VType::Bit8 => Self::U8(Matcher::new(st, value, value2, filter)?),
            VType::Bit16 => Self::U16(Matcher::new(st, value, value2, filter)?),
            VType::Bit32 => Self::U32(Matcher::new(st, value, value2, filter)?),
            VType::Bit64 => Self::U64(Matcher::new(st, value, value2, filter)?),
            VType::Bit128 => Self::U128(Matcher::new(st, value, value2, filter)?),
            VType::Float32 => Self::F32(Matcher::new(st, value, value2, filter)?),
            VType::Float64 => Self::F64(Matcher::new(st, value, value2, filter)?),
            _ => return Ok(None),
        };
        Ok(Some(parsed))
    }

    /// Does the value in `cur` pass, relative to `base`?
    ///
    /// Both are raw value bytes of the scan's own type: `base` is the snapshot
    /// slot for an unknown-value rescan, and the entry's chosen reference value
    /// for an entry rescan.
    #[inline]
    fn accepts_bytes(&self, cur: &[u8], base: &[u8]) -> bool {
        macro_rules! arm {
            ($m:expr, $t:ty) => {{
                let size = std::mem::size_of::<$t>();
                if cur.len() < size || base.len() < size {
                    return false;
                }
                $m.check(
                    bytemuck::pod_read_unaligned::<$t>(&cur[..size]),
                    bytemuck::pod_read_unaligned::<$t>(&base[..size]),
                )
            }};
        }
        match self {
            Self::U8(m) => arm!(m, u8),
            Self::U16(m) => arm!(m, u16),
            Self::U32(m) => arm!(m, u32),
            Self::U64(m) => arm!(m, u64),
            Self::U128(m) => arm!(m, u128),
            Self::F32(m) => arm!(m, f32),
            Self::F64(m) => arm!(m, f64),
        }
    }
}

/// The stored value a rescan compares against, chosen by the scan's compare
/// mode.
#[inline]
fn compare_base(entry: &StoredEntry, cmp: CompareMode) -> &[u8] {
    match cmp {
        CompareMode::Initial => &entry.init_value,
        CompareMode::Default | CompareMode::Previous => &entry.cur_value,
    }
}

#[cfg(test)]
mod entry_accum_tests {
    use super::*;

    fn make_acc(region: Option<(usize, usize)>) -> (EntryAccum, Arc<std::sync::Mutex<Option<String>>>, Arc<AtomicU64>) {
        let path = std::env::temp_dir().join(format!("ms_entry_accum_{}.bin", std::process::id()));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        let _ = fs::remove_file(&path);
        let writer = Arc::new(std::sync::Mutex::new(SharedWriter::new(file)));
        let violation = Arc::new(std::sync::Mutex::new(None::<String>));
        let skips = Arc::new(AtomicU64::new(0));
        let acc = EntryAccum::new(writer, false, violation.clone(), skips.clone(), region, Arc::new(Vec::new()));
        (acc, violation, skips)
    }

    #[test]
    fn violation_skips_without_moving_last_addr() {
        let (mut acc, _v, skips) = make_acc(Some((0x0, 0x10000)));
        assert!(acc.check_increasing(0x100));
        assert!(!acc.check_increasing(0x100));
        acc.record_violation(0x100);
        assert_eq!(skips.load(Ordering::Relaxed), 1);
        assert_eq!(acc.last_addr, Some(0x100));
        assert!(acc.check_increasing(0x1000));
    }

    #[test]
    fn violation_captures_region_segment_addr_last() {
        let (mut acc, violation, skips) = make_acc(Some((0x0, 0x10000)));
        acc.seg = Some((0x100, 0x500));
        assert!(acc.check_increasing(0x100));
        assert!(!acc.check_increasing(0x100));
        acc.record_violation(0x100);
        assert_eq!(skips.load(Ordering::Relaxed), 1);
        let first = violation.lock().unwrap().clone();
        assert_eq!(first.as_deref(), Some("region=0x0-0x10000, segment=0x100-0x500, addr=0x100, last=0x100"));
    }

    #[test]
    fn violation_keeps_emission_strictly_increasing() {
        let (mut acc, _v, skips) = make_acc(None);
        assert!(acc.check_increasing(0x1000));
        assert!(!acc.check_increasing(0x800));
        acc.record_violation(0x800);
        assert!(!acc.check_increasing(0x1000));
        acc.record_violation(0x1000);
        assert!(acc.check_increasing(0x1001));
        assert_eq!(skips.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn coalesced_segments_are_ascending_and_disjoint() {
        let segs = coalesce_overlaps(vec![(0x8000, 0xC000), (0x0, 0x4000), (0x2000, 0x6000), (0x6000, 0x8000)]);
        let mut last = 0usize;
        for &(s, e) in &segs {
            assert!(s < e);
            assert!(s >= last);
            last = e;
        }
        assert_eq!(segs, vec![(0x0, 0x6000), (0x6000, 0x8000), (0x8000, 0xC000)]);
    }
}

#[cfg(test)]
mod validate_scan_file_tests {
    use super::*;
    use std::io::Write;

    fn write_v2_file(path: &std::path::Path) -> std::io::Result<()> {
        // Minimal but well-formed V2 entry file: 1 chunk, 2 unique addresses.
        let addr1: u64 = 0x1000;
        let addr2: u64 = 0x2000;
        let mut data = Vec::new();
        for addr in [addr1, addr2] {
            varint_encode(addr, &mut data);
            data.extend_from_slice(&1u64.to_le_bytes());
            data.extend_from_slice(&1u64.to_le_bytes());
            data.extend_from_slice(&1u64.to_le_bytes());
        }

        let mut file = std::fs::File::create(path)?;
        let v2 = FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V2,
            flags: 0,
            value_type: VType::Bit64 as u32,
            entry_count: 2,
            scan_type: 0,
            cmp_mode: 0,
            protection: 0,
            saddress: 0,
            eaddress: 0,
            alignment: 0,
            hex: 0,
            utf16: 0,
            case_sen: 0,
            compress: 0,
            chunk_count: 1,
            chunk_index_offset: 0,
            value: [0u8; 64],
            value2: [0u8; 64],
            module_count: 0,
            _reserved: [0u8; 40],
        };
        let header_bytes = bytemuck::bytes_of(&v2).to_vec();
        let data_offset = header_bytes.len() as u64;
        file.write_all(&header_bytes)?;
        let index_offset = data_offset + data.len() as u64;
        file.write_all(&data)?;
        let ci = ChunkIndexEntry {
            first_entry_idx: 0,
            entry_count: 2,
            file_offset: data_offset,
            compressed_bytes: data.len() as u32,
            uncompressed_bytes: data.len() as u32,
        };
        file.write_all(bytemuck::bytes_of(&ci))?;
        // Patch header.chunk_index_offset
        file.seek(SeekFrom::Start(76))?;
        file.write_all(&index_offset.to_le_bytes())?;
        file.flush()?;
        Ok(())
    }

    fn dup_addr_v2_file(path: &std::path::Path) -> std::io::Result<()> {
        // Same address repeated 4 times: the exact shape of the legacy money file.
        let mut data = Vec::new();
        for _ in 0..4 {
            varint_encode(0x3000u64, &mut data);
            data.extend_from_slice(&1u64.to_le_bytes());
            data.extend_from_slice(&1u64.to_le_bytes());
            data.extend_from_slice(&1u64.to_le_bytes());
        }

        let mut file = std::fs::File::create(path)?;
        let v2 = FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V2,
            flags: 0,
            value_type: VType::Bit64 as u32,
            entry_count: 4,
            scan_type: 0,
            cmp_mode: 0,
            protection: 0,
            saddress: 0,
            eaddress: 0,
            alignment: 0,
            hex: 0,
            utf16: 0,
            case_sen: 0,
            compress: 0,
            chunk_count: 1,
            chunk_index_offset: 0,
            value: [0u8; 64],
            value2: [0u8; 64],
            module_count: 0,
            _reserved: [0u8; 40],
        };
        let header_bytes = bytemuck::bytes_of(&v2).to_vec();
        let data_offset = header_bytes.len() as u64;
        file.write_all(&header_bytes)?;
        let index_offset = data_offset + data.len() as u64;
        file.write_all(&data)?;
        let ci = ChunkIndexEntry {
            first_entry_idx: 0,
            entry_count: 4,
            file_offset: data_offset,
            compressed_bytes: data.len() as u32,
            uncompressed_bytes: data.len() as u32,
        };
        file.write_all(bytemuck::bytes_of(&ci))?;
        file.seek(SeekFrom::Start(76))?;
        file.write_all(&index_offset.to_le_bytes())?;
        file.flush()?;
        Ok(())
    }

    fn corrupt_seams_file(path: &std::path::Path) -> std::io::Result<()> {
        // Chunk index claims 2 chunks tiling [0,4), but header entry_count = 2.
        let mut data = Vec::new();
        for addr in [0x1000u64, 0x2000u64] {
            varint_encode(addr, &mut data);
            data.extend_from_slice(&1u64.to_le_bytes());
            data.extend_from_slice(&1u64.to_le_bytes());
            data.extend_from_slice(&1u64.to_le_bytes());
        }

        let mut file = std::fs::File::create(path)?;
        let v2 = FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V2,
            flags: 0,
            value_type: VType::Bit64 as u32,
            entry_count: 2,
            scan_type: 0,
            cmp_mode: 0,
            protection: 0,
            saddress: 0,
            eaddress: 0,
            alignment: 0,
            hex: 0,
            utf16: 0,
            case_sen: 0,
            compress: 0,
            chunk_count: 2,
            chunk_index_offset: 0,
            value: [0u8; 64],
            value2: [0u8; 64],
            module_count: 0,
            _reserved: [0u8; 40],
        };
        let header_bytes = bytemuck::bytes_of(&v2).to_vec();
        let data_offset = header_bytes.len() as u64;
        file.write_all(&header_bytes)?;
        let index_offset = data_offset + data.len() as u64;
        file.write_all(&data)?;
        let cis = [
            ChunkIndexEntry { first_entry_idx: 0, entry_count: 3, file_offset: data_offset, compressed_bytes: 0, uncompressed_bytes: data.len() as u32 },
            ChunkIndexEntry { first_entry_idx: 3, entry_count: 1, file_offset: data_offset, compressed_bytes: 0, uncompressed_bytes: 0 },
        ];
        file.write_all(bytemuck::cast_slice(&cis))?;
        file.seek(SeekFrom::Start(76))?;
        file.write_all(&index_offset.to_le_bytes())?;
        file.flush()?;
        Ok(())
    }

    fn snapshot_v2_file(path: &std::path::Path) -> std::io::Result<()> {
        // Two windows: [0x1000, 0x1010) and [0x2000, 0x2010) — disjoint.
        // Real scans write one chunk-indexed chunk per window.
        let mut data = Vec::new();
        for (addr, size) in [(0x1000u64, 16u64), (0x2000u64, 16u64)] {
            data.extend_from_slice(&addr.to_le_bytes());
            data.extend_from_slice(&size.to_le_bytes());
            data.extend_from_slice(&[0u8; 16]);
        }
        let mut file = std::fs::File::create(path)?;
        let v2 = FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V2,
            flags: SCAN_FLAG_SNAPSHOT,
            value_type: VType::Bit64 as u32,
            entry_count: 4,
            scan_type: 0,
            cmp_mode: 0,
            protection: 0,
            saddress: 0,
            eaddress: 0,
            alignment: 0,
            hex: 0,
            utf16: 0,
            case_sen: 0,
            compress: 0,
            chunk_count: 2,
            chunk_index_offset: 0,
            value: [0u8; 64],
            value2: [0u8; 64],
            module_count: 0,
            _reserved: [0u8; 40],
        };
        let header_bytes = bytemuck::bytes_of(&v2).to_vec();
        let data_offset = header_bytes.len() as u64;
        file.write_all(&header_bytes)?;
        file.write_all(&data)?;

        // Chunk per window, each a single frame at the start of the blob.
        let frame1_offset = header_bytes.len() as u64;
        let frame2_offset = frame1_offset + 16 + 16;
        let cis = [
            ChunkIndexEntry { first_entry_idx: 0, entry_count: 1, file_offset: frame1_offset, compressed_bytes: 32, uncompressed_bytes: 32 },
            ChunkIndexEntry { first_entry_idx: 1, entry_count: 1, file_offset: frame2_offset, compressed_bytes: 32, uncompressed_bytes: 32 },
        ];
        let _ = data_offset;
        let index_offset = header_bytes.len() as u64 + data.len() as u64;
        file.write_all(bytemuck::cast_slice(&cis))?;
        file.seek(SeekFrom::Start(76))?;
        file.write_all(&index_offset.to_le_bytes())?;
        file.flush()?;
        Ok(())
    }

    fn overlapping_snapshot_file(path: &std::path::Path) -> std::io::Result<()> {
        // [0x1000, 0x1020) and [0x1010, 0x1030) — overlap on [0x1010, 0x1020).
        let mut data = Vec::new();
        for (addr, size) in [(0x1000u64, 32u64), (0x1010u64, 32u64)] {
            data.extend_from_slice(&addr.to_le_bytes());
            data.extend_from_slice(&size.to_le_bytes());
            data.extend_from_slice(&[0u8; 32]);
        }
        let mut file = std::fs::File::create(path)?;
        let v2 = FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V2,
            flags: SCAN_FLAG_SNAPSHOT,
            value_type: VType::Bit64 as u32,
            entry_count: 8,
            scan_type: 0,
            cmp_mode: 0,
            protection: 0,
            saddress: 0,
            eaddress: 0,
            alignment: 0,
            hex: 0,
            utf16: 0,
            case_sen: 0,
            compress: 0,
            chunk_count: 2,
            chunk_index_offset: 0,
            value: [0u8; 64],
            value2: [0u8; 64],
            module_count: 0,
            _reserved: [0u8; 40],
        };
        let header_bytes = bytemuck::bytes_of(&v2).to_vec();
        file.write_all(&header_bytes)?;
        file.write_all(&data)?;
        let frame1_offset = header_bytes.len() as u64;
        let frame2_offset = frame1_offset + 16 + 32;
        let cis = [
            ChunkIndexEntry { first_entry_idx: 0, entry_count: 1, file_offset: frame1_offset, compressed_bytes: 48, uncompressed_bytes: 48 },
            ChunkIndexEntry { first_entry_idx: 1, entry_count: 1, file_offset: frame2_offset, compressed_bytes: 48, uncompressed_bytes: 48 },
        ];
        let index_offset = header_bytes.len() as u64 + data.len() as u64;
        file.write_all(bytemuck::cast_slice(&cis))?;
        file.seek(SeekFrom::Start(76))?;
        file.write_all(&index_offset.to_le_bytes())?;
        file.flush()?;
        Ok(())
    }

    #[test]
    fn valid_v2_file_passes() {
        let dir = std::env::temp_dir().join("ms_validate_ok");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("ok.bin");
        write_v2_file(&p).unwrap();
        assert_eq!(validate_scan_file(&p).unwrap(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn duplicate_addresses_are_rejected_where_the_entries_are_read() {
        // Validation is structural, so a duplicate address is caught by the read
        // that feeds a rescan -- which is exactly where duplicate rows would
        // otherwise be written back.
        let dir = std::env::temp_dir().join("ms_validate_dup");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("dup.bin");
        dup_addr_v2_file(&p).unwrap();
        assert_eq!(validate_scan_file(&p).unwrap(), 4, "the container itself is sound");
        let reader = ScanFileReader::open(&p).unwrap();
        let entries = reader.read_all_entries().unwrap();
        let err = check_entries_unique(&entries).unwrap_err();
        assert!(err.contains("duplicate address"), "got: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn broken_seams_are_rejected() {
        let dir = std::env::temp_dir().join("ms_validate_seams");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("seams.bin");
        corrupt_seams_file(&p).unwrap();
        assert!(validate_scan_file(&p).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn valid_snapshot_passes() {
        let dir = std::env::temp_dir().join("ms_validate_snap");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("snap.bin");
        snapshot_v2_file(&p).unwrap();
        assert_eq!(validate_scan_file(&p).unwrap(), 4);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn overlapping_snapshot_windows_are_rejected() {
        let windows = vec![
            SnapshotEntry { address: 0x1000, size: 32, data: vec![0u8; 32] },
            SnapshotEntry { address: 0x1010, size: 32, data: vec![0u8; 32] },
        ];
        let err = snapshot_windows_integrity(&windows, None, VType::Bit64, 8).unwrap_err();
        assert!(err.contains("overlap"), "got: {err}");
    }

    #[test]
    fn snapshot_windows_must_cover_the_header_count() {
        let windows = vec![SnapshotEntry { address: 0x1000, size: 32, data: vec![0u8; 32] }];
        assert_eq!(snapshot_windows_integrity(&windows, Some(4), VType::Bit64, 8).unwrap(), 4);
        let err = snapshot_windows_integrity(&windows, Some(5), VType::Bit64, 8).unwrap_err();
        assert!(err.contains("windows contain 4 aligned values"), "got: {err}");
    }

    #[test]
    fn snapshot_container_validates_without_decoding_the_windows() {
        // The container is sound, so validation accepts it and reports the
        // header's count without touching the payload; the overlapping windows
        // are caught where they are decoded for a rescan.
        let dir = std::env::temp_dir().join("ms_validate_snapovl");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("snapovl.bin");
        overlapping_snapshot_file(&p).unwrap();
        assert_eq!(validate_scan_file(&p).unwrap(), 8);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn snapshot_with_bad_chunk_index(path: &std::path::Path, chunk_offset: i64, compressed: u32) -> std::io::Result<()> {
        let mut data = Vec::new();
        data.extend_from_slice(&0x1000u64.to_le_bytes());
        data.extend_from_slice(&16u64.to_le_bytes());
        data.extend_from_slice(&[0u8; 16]);

        let mut file = std::fs::File::create(path)?;
        let v2 = FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V2,
            flags: SCAN_FLAG_SNAPSHOT,
            value_type: VType::Bit64 as u32,
            entry_count: 2,
            scan_type: 0,
            cmp_mode: 0,
            protection: 0,
            saddress: 0,
            eaddress: 0,
            alignment: 0,
            hex: 0,
            utf16: 0,
            case_sen: 0,
            compress: 0,
            chunk_count: 1,
            chunk_index_offset: 0,
            value: [0u8; 64],
            value2: [0u8; 64],
            module_count: 0,
            _reserved: [0u8; 40],
        };
        let header_bytes = bytemuck::bytes_of(&v2).to_vec();
        file.write_all(&header_bytes)?;
        file.write_all(&data)?;
        let index_offset = header_bytes.len() as u64 + data.len() as u64;
        let file_offset = (index_offset as i64 + chunk_offset) as u64;
        let ci = ChunkIndexEntry { first_entry_idx: 0, entry_count: 1, file_offset, compressed_bytes: compressed, uncompressed_bytes: 32 };
        file.write_all(bytemuck::bytes_of(&ci))?;
        file.seek(SeekFrom::Start(76))?;
        file.write_all(&index_offset.to_le_bytes())?;
        file.flush()?;
        Ok(())
    }

    #[test]
    fn snapshot_chunk_beyond_the_index_is_rejected() {
        let dir = std::env::temp_dir().join("ms_validate_snapchunk");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("snapchunk.bin");
        snapshot_with_bad_chunk_index(&p, 8, 32).unwrap();
        let err = validate_scan_file(&p).unwrap_err();
        assert!(err.contains("is outside"), "got: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn truncated_snapshot_index_is_rejected() {
        let dir = std::env::temp_dir().join("ms_validate_snaptrunc");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("snaptrunc.bin");
        snapshot_with_bad_chunk_index(&p, 0, 32).unwrap();
        // Claim two chunks where only one index entry was written.
        let mut f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f.seek(SeekFrom::Start(72)).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.flush().unwrap();
        drop(f);
        let err = validate_scan_file(&p).unwrap_err();
        assert!(err.contains("does not fit"), "got: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nonscan_file_is_rejected() {
        let dir = std::env::temp_dir().join("ms_validate_garbage");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("garbage.bin");
        std::fs::write(&p, [0xde, 0xad, 0xbe, 0xef, 1, 2, 3, 4]).unwrap();
        let err = validate_scan_file(&p).unwrap_err();
        assert!(err.contains("magic"), "got: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn money_evidence_file_with_a_shared_module_name_is_accepted() {
        // Live evidence: this scan's hits landed in three of the four mappings of
        // one file name (`index`), and the file was refused outright -- the
        // identity was keyed on the name, so every hit in a later copy collapsed
        // onto the first copy's address.  The module table slot tells the copies
        // apart, so the file is a rescan source like any other.
        let p = std::path::Path::new("/tmp/muramasa/money_6ad485452f258.bin");
        if !p.exists() {
            // Not a failure when the evidence file is absent.
            return;
        }
        assert_eq!(validate_scan_file(p).unwrap(), 218_749);
    }
}

#[cfg(test)]
mod v3_format_tests {
    use super::*;

    struct V3Fixture {
        path: std::path::PathBuf,
        writer: Arc<std::sync::Mutex<SharedWriter>>,
        modules: Arc<Vec<(String, u64, usize)>>,
    }

    fn v3_file(modules: &[(String, u64, usize)]) -> V3Fixture {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ms_v3_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("scan_v3_{n}.bin"));
        let header_size = std::mem::size_of::<FileHeaderV2>();
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        use std::io::Seek as _;
        file.set_len(header_size as u64).unwrap();
        file.seek(std::io::SeekFrom::Start(header_size as u64)).unwrap();
        for (name, _, _) in modules {
            file.write_all(name.as_bytes()).unwrap();
            file.write_all(&[0u8]).unwrap();
        }
        let writer = Arc::new(std::sync::Mutex::new(SharedWriter::new(file)));
        let modules_arc = Arc::new(modules.to_vec());
        V3Fixture { path, writer, modules: modules_arc }
    }

    fn finalize_v3(fix: V3Fixture, entry_count: u64, payload: impl Fn(&mut EntryAccum)) -> (std::path::PathBuf, V3Fixture) {
        let violation = Arc::new(std::sync::Mutex::new(None::<String>));
        let skips = Arc::new(AtomicU64::new(0));
        let mut acc = EntryAccum::new(fix.writer.clone(), false, violation, skips, None, fix.modules.clone());
        payload(&mut acc);
        acc.flush_to_file().unwrap();

        let path = fix.path.clone();
        let module_count = fix.modules.len() as u32;
        let mut shared = fix.writer.lock().unwrap();
        shared.file.flush().unwrap();
        shared.file.write_all(&[0u8; 0]).unwrap();
        let chunk_index_offset = shared.file.stream_position().unwrap();
        let chunk_count = shared.chunks.len() as u32;
        let index_bytes = bytemuck::cast_slice(&shared.chunks).to_vec();
        shared.file.write_all(&index_bytes).unwrap();

        let header = FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V3,
            flags: 0,
            value_type: 2,
            entry_count,
            scan_type: 1,
            cmp_mode: 0,
            protection: 0,
            saddress: 0,
            eaddress: 0,
            alignment: 0,
            hex: 0,
            utf16: 0,
            case_sen: 0,
            compress: 0,
            chunk_count,
            chunk_index_offset,
            value: [0u8; 64],
            value2: [0u8; 64],
            module_count,
            _reserved: [0u8; 40],
        };
        shared.file.seek(std::io::SeekFrom::Start(0)).unwrap();
        shared.file.write_all(bytemuck::bytes_of(&header)).unwrap();
        shared.file.flush().unwrap();
        drop(shared);
        (path, fix)
    }

    #[test]
    fn module_v3_roundtrip_reads_offset_then_anchors() {
        let fix = v3_file(&[(String::from("target.so"), 0x100000, 0x2000)]);
        let (path, _) = finalize_v3(fix, 3, |acc| {
            let a = 44u32.to_le_bytes();
            let b = 45u32.to_le_bytes();
            let c = 46u32.to_le_bytes();
            acc.push_entry(0x2000, &a, &a, &a);
            acc.push_entry(0x100100, &b, &b, &b);
            acc.push_entry(0x1001fc, &c, &c, &c);
        });

        let reader = ScanFileReader::open(&path).unwrap();
        assert_eq!(reader.module_names(), &[String::from("target.so")]);
        assert_eq!(reader.version, SCAN_VERSION_V3);
        let mut entries = reader.read_all_entries().unwrap();
        assert_eq!(entries.len(), 3);

        assert_eq!(entries[0].module_name, None);
        assert_eq!(entries[0].address, 0x2000);
        assert_eq!(entries[1].module_name.as_deref(), Some("target.so"));
        assert_eq!(entries[1].address, 0x100);
        assert_eq!(entries[1].module_offset, 0x100);
        assert_eq!(entries[1].cur_value, 45u32.to_le_bytes());
        assert_eq!(entries[2].module_offset, 0x1fc);

        reader.anchor(&mut entries, &[(String::from("target.so"), 0x500000, 0x1000)]);
        assert_eq!(entries[1].address, 0x500100);
        assert_eq!(entries[2].address, 0x5001fc);
        assert_eq!(entries[0].address, 0x2000);

        check_entries_unique(&entries).unwrap();
        assert_eq!(validate_scan_file(&path).unwrap(), 3);
        let _ = std::fs::remove_dir_all(std::env::temp_dir().join("ms_v3"));
    }

    #[test]
    fn one_name_mapped_twice_keeps_the_copies_apart() {
        // Wine maps one file at several disjoint bases, so the module table can
        // hold the same name more than once.  The row each entry was written
        // with is the only thing that names its copy; keying the rescan's
        // identity on the name made the second copy's hit look like a duplicate
        // of the first and refused the whole file.
        let modules = vec![(String::from("index"), 0x100000u64, 0x1000usize), (String::from("index"), 0x200000u64, 0x1000usize)];
        let fix = v3_file(&modules);
        let (path, _) = finalize_v3(fix, 2, |acc| {
            let v = 5u32.to_le_bytes();
            acc.push_entry(0x100100, &v, &v, &v);
            acc.push_entry(0x200100, &v, &v, &v);
        });

        let reader = ScanFileReader::open(&path).unwrap();
        let mut entries = reader.read_all_entries().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].module_index, 1);
        assert_eq!(entries[1].module_index, 2);
        assert_eq!(entries[0].module_offset, 0x100);
        assert_eq!(entries[1].module_offset, 0x100);
        assert_eq!(entries[0].module_name.as_deref(), Some("index"));
        assert_eq!(entries[1].module_name.as_deref(), Some("index"));

        check_entries_unique(&entries).unwrap();
        assert_eq!(validate_scan_file(&path).unwrap(), 2);

        reader.anchor(&mut entries, &modules);
        assert_eq!(entries[0].address, 0x100100);
        assert_eq!(entries[1].address, 0x200100);
        let _ = std::fs::remove_dir_all(std::env::temp_dir().join("ms_v3"));
    }

    #[test]
    fn an_offset_no_live_copy_covers_resolves_to_nothing() {
        // Written against the shared memfd run the old map parser let swallow
        // a whole contiguous heap; that run no longer exists, and the one
        // same-named mapping still reported is far too small to hold the
        // offset.  Anchoring onto it anyway would hand out an address inside
        // unrelated memory -- a write there corrupts whatever lives at it --
        // so the entry resolves to nothing instead, while the module entry
        // that still resolves keeps its address.
        let scan_modules = vec![
            (String::from("generals.exe"), 0x400000u64, 0x67a000usize),
            (String::from("memfd:wine-mapping (deleted)"), 0x6470000u64, 0x1ac90000usize),
        ];
        let fix = v3_file(&scan_modules);
        let (path, _) = finalize_v3(fix, 2, |acc| {
            let v = 3500u32.to_le_bytes();
            acc.push_entry(0x9e68e0, &v, &v, &v);
            acc.push_entry(0x6470000 + 0x10ea39c, &v, &v, &v);
        });

        let reader = ScanFileReader::open(&path).unwrap();
        let mut entries = reader.read_all_entries().unwrap();
        assert_eq!(entries[1].module_name.as_deref(), Some("memfd:wine-mapping (deleted)"));
        assert_eq!(entries[1].module_offset, 0x10ea39c);
        assert_eq!(entries[1].address, 0x10ea39c);

        let live = vec![
            (String::from("generals.exe"), 0x400000u64, 0x67a000usize),
            (String::from("memfd:wine-mapping (deleted)"), 0x1430000u64, 0x144000usize),
        ];
        reader.anchor(&mut entries, &live);
        assert!(entries[0].is_resolved());
        assert_eq!(entries[0].address, 0x9e68e0);
        assert!(!entries[1].is_resolved());
        assert_eq!(entries[1].address, 0);
        assert_eq!(entries[1].module_offset, 0x10ea39c);
        check_entries_unique(&entries).unwrap();
        let _ = std::fs::remove_dir_all(std::env::temp_dir().join("ms_v3"));
    }

    #[test]
    fn raw_v3_roundtrip_without_module_table() {
        let fix = v3_file(&[]);
        let (path, _) = finalize_v3(fix, 2, |acc| {
            let a = 7u32.to_le_bytes();
            acc.push_entry(0x3000, &a, &a, &a);
            acc.push_entry(0x4000, &a, &a, &a);
        });

        let reader = ScanFileReader::open(&path).unwrap();
        assert!(reader.module_names().is_empty());
        let entries = reader.read_all_entries().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].address, 0x3000);
        assert_eq!(entries[1].address, 0x4000);
        assert!(entries.iter().all(|e| e.module_name.is_none()));
        assert_eq!(validate_scan_file(&path).unwrap(), 2);
        let _ = std::fs::remove_dir_all(std::env::temp_dir().join("ms_v3"));
    }
}

#[cfg(test)]
mod write_order_tests {
    use super::*;

    fn make_scan(path: std::path::PathBuf) -> Scan {
        let (count_s, _) = crossbeam::channel::unbounded();
        let (prog_s, _) = crossbeam::channel::unbounded();
        Scan {
            name: "t".into(),
            value: "7".into(),
            value2: String::new(),
            vt: VType::Bit32,
            st: ScanType::Equal,
            saddress: 0,
            eaddress: 0,
            protection: Protection::empty(),
            prot_not: Protection::empty(),
            ranges: Vec::new(),
            path,
            count: count_s,
            prog: prog_s,
            hex: false,
            utf16: false,
            case_sen: false,
            compress: true,
            alignment: Some(4),
            cmp_mode: CompareMode::Default,
            endianness: common::Endian::Little,
            range_selection: RangeSelection::default(),
            filter: ValueFilter::ANY,
        }
    }

    fn entry(addr: usize) -> StoredEntry {
        let v = 3u32.to_le_bytes().to_vec();
        StoredEntry { address: addr, module_name: None, module_index: 0, module_offset: 0, cur_value: v.clone(), prev_value: v.clone(), init_value: v }
    }

    #[test]
    fn scrambled_matches_are_all_stored_and_count_consistent() {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("ms_wt_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("order_{n}.bin"));

        // Deliberately out-of-order (as re-anchoring can produce); the writer
        // must store ALL of them sorted, with header == stored == requested.
        let matches = vec![entry(0x9000), entry(0x1000), entry(0x7000), entry(0x3000)];
        let scan = make_scan(path.clone());
        let stored = scan
            .write_entry_file_v3(&Process::Unix(999_999), &matches, matches.len() as u64)
            .unwrap();

        assert_eq!(stored, 4, "all matches must be stored, none dropped");

        let rdr = ScanFileReader::open(&path).unwrap();
        assert_eq!(rdr.entry_count, 4, "header must equal stored count");
        assert!(rdr.check_seams().is_ok(), "chunk index must be consistent");
        let entries = rdr.read_all_entries().unwrap();
        let addrs: Vec<usize> = entries.iter().map(|e| e.address).collect();
        assert_eq!(addrs, vec![0x1000, 0x3000, 0x7000, 0x9000], "stored sorted by address");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn scan_value_math_reaches_needle_bytes() {
        let mut scan = make_scan(std::env::temp_dir().join("unused_math.bin"));
        scan.vt = VType::Bit32;
        scan.value = "9230+50".into();
        assert_eq!(scan.needle_bytes().unwrap(), 9280u32.to_le_bytes().to_vec());

        scan.value = "0x20 + 0x02".into();
        assert_eq!(scan.needle_bytes().unwrap(), 0x22u32.to_le_bytes().to_vec());

        scan.vt = VType::Bit8;
        scan.value = "200+100".into();
        assert!(scan.needle_bytes().is_err());
    }
}
#[cfg(test)]
mod value_expr_tests {
    use super::*;

    #[test]
    fn numeric_scan_values_accept_math_and_hex() {
        assert_eq!(
            parse_str_to_bytes("9230+50", VType::Bit32, common::Endian::Little).unwrap(),
            9280u32.to_le_bytes().to_vec()
        );
        assert_eq!(
            parse_str_to_bytes("0x1000 + 0x10", VType::Bit32, common::Endian::Little).unwrap(),
            0x1010u32.to_le_bytes().to_vec()
        );
        assert_eq!(
            parse_str_to_bytes("(2+3)*8", VType::Bit64, common::Endian::Little).unwrap(),
            40u64.to_le_bytes().to_vec()
        );
        assert_eq!(
            parse_str_to_bytes("1.5+0.5", VType::Float32, common::Endian::Little).unwrap(),
            2.0f32.to_le_bytes().to_vec()
        );
    }

    #[test]
    fn text_scan_values_are_taken_verbatim() {
        assert_eq!(
            parse_str_to_bytes("1+1", VType::Str, common::Endian::Little).unwrap(),
            b"1+1".to_vec()
        );
    }

    #[test]
    fn plain_hex_literals_still_parse() {
        assert_eq!(
            parse_str_to_bytes("0x10", VType::Bit8, common::Endian::Little).unwrap(),
            16u8.to_le_bytes().to_vec()
        );
    }

    #[test]
    fn invalid_numeric_expression_is_an_error() {
        assert!(parse_str_to_bytes("9230+", VType::Bit32, common::Endian::Little).is_err());
    }

    #[test]
    fn out_of_range_expression_is_an_error_not_a_panic() {
        assert!(parse_str_to_bytes("200+100", VType::Bit8, common::Endian::Little).is_err());
    }
}
#[cfg(test)]
mod rescan_value_tests {
    use super::*;

    #[test]
    fn rescan_value_accepts_math() {
        let m = Matcher::<u32>::new(ScanType::Equal, "9230+50", "", ValueFilter::ANY).unwrap();
        assert!(m.check(9280, 0));

        let m = Matcher::<u32>::new(ScanType::Between, "0x20+2", "60-5", ValueFilter::ANY).unwrap();
        assert!(m.check(50, 0));

        let m = Matcher::<u32>::new(ScanType::IncreasedBy, "25*2", "", ValueFilter::ANY).unwrap();
        assert!(m.check(150, 100));
    }

    #[test]
    fn rescan_value_rejects_out_of_range_expression() {
        assert!(Matcher::<u8>::new(ScanType::Equal, "200+100", "", ValueFilter::ANY).is_err());
    }

    /// Where a match at each position of `haystack` would be reported, given the
    /// windowing `scan_with` uses.  Mirrors what `EntryAccum` does with the
    /// frontier and the ascending-address check, so it can be run without a live
    /// target.
    fn reported(haystack: &[u8], pattern: &[u8], chunk_cap: usize) -> Vec<usize> {
        let mut out = Vec::new();
        // `last` stands in for `EntryAccum::last_addr`: one entry per address, so a
        // duplicate that reached the accumulator would be dropped there.
        let mut last: Option<usize> = None;
        for w in segment_windows(0, haystack.len(), chunk_cap, pattern.len()) {
            // Bounded by the window, because that is all the haystack the real scan
            // hands the matcher: a match has to be whole inside one read.
            let end = w.offset + w.size;
            let mut i = 0;
            while w.offset + i + pattern.len() <= end {
                let at = w.offset + i;
                i += 1;
                if at < w.frontier {
                    continue;
                }
                if last.is_some_and(|l| at <= l) {
                    continue;
                }
                if haystack[at..at + pattern.len()] == *pattern {
                    last = Some(at);
                    out.push(at);
                }
            }
        }
        out
    }

    /// The failure this windowing exists to prevent is invisible from outside: the
    /// scan runs to completion and reports a count, just a smaller one.  For an AOB
    /// whose only occurrence happens to cross a window boundary that count is zero,
    /// and the caller has no way to tell that from "not present".
    ///
    /// Matches packed back to back, so for every chunk size there are matches on both
    /// sides of every window boundary as well as matches straddling one.  The stride
    /// is the pattern's own length: a closer stride would have each placement
    /// overwrite the tail of the one before it, and the haystack would not contain
    /// the matches the test claims to have put there.
    #[test]
    fn windowing_finds_every_match_exactly_once() {
        let pattern: &[u8] = &[0xDE, 0xAD, 0xBE, 0xEF, 0x01];
        let len = 512;
        for chunk_cap in [8usize, 9, 16, 31, 64, 128] {
            let mut hay = vec![0u8; len];
            let mut expected = Vec::new();
            for at in (0..=len - pattern.len()).step_by(pattern.len()) {
                hay[at..at + pattern.len()].copy_from_slice(pattern);
                expected.push(at);
            }
            assert_eq!(reported(&hay, pattern, chunk_cap), expected, "chunk_cap={chunk_cap}");
        }
    }

    /// The same thing stated as the case that used to break: one occurrence, placed
    /// so that it crosses a window boundary.  Without the overlap it is in no window
    /// whole, and the scan reports zero matches while claiming success.
    #[test]
    fn a_match_crossing_a_window_boundary_is_not_missed() {
        let pattern: &[u8] = &[0x11, 0x22, 0x33, 0x44];
        for chunk_cap in [8usize, 12, 16, 32, 100] {
            for cross in 0..pattern.len() {
                // `cross` bytes of the pattern land in the first window, the rest in
                // the next one.
                let at = chunk_cap - cross;
                let hay = {
                    let mut h = vec![0u8; chunk_cap * 3];
                    h[at..at + pattern.len()].copy_from_slice(pattern);
                    h
                };
                assert_eq!(reported(&hay, pattern, chunk_cap), vec![at], "chunk_cap={chunk_cap} cross={cross}");
            }
        }
    }

    /// A window may never exceed `chunk_cap`.  On the internal provider that cap is
    /// the provider's own per-read limit, so a window that overshot it would fail the
    /// read rather than merely scan more.
    #[test]
    fn no_window_exceeds_the_cap() {
        for chunk_cap in [1usize, 2, 5, 16, 64] {
            for match_len in [0usize, 1, 2, 5, 16, 200] {
                for w in segment_windows(0, 4096, chunk_cap, match_len) {
                    assert!(w.size <= chunk_cap, "chunk_cap={chunk_cap} match_len={match_len} size={}", w.size);
                    assert!(w.offset < 4096);
                    // Windows must advance, or the region never finishes being read.
                    assert!(w.size > 0);
                }
            }
        }
    }

    /// Every byte of the region is covered by at least one window.  A hole here is a
    /// stretch of target memory the scan never looks at.
    #[test]
    fn windows_cover_the_whole_region() {
        for chunk_cap in [1usize, 3, 8, 16, 64] {
            for match_len in [0usize, 1, 4, 9] {
                let region = 4096usize;
                let mut covered = vec![false; region];
                for w in segment_windows(0, region, chunk_cap, match_len) {
                    for b in covered.iter_mut().take(w.offset + w.size).skip(w.offset) {
                        *b = true;
                    }
                }
                assert!(covered.iter().all(|c| *c), "chunk_cap={chunk_cap} match_len={match_len} left a hole");
            }
        }
    }
    /// A real `aobscanmodule` pattern from a shipped script: 165 bytes, 71% wildcard.
    /// Fails if `parse_aob` miscounts a wildcard run, because a run of `x` pairs that
    /// does not pair up shifts every later byte and the scan silently finds nothing
    /// in a module where the pattern really is present.
    #[test]
    fn parse_aob_handles_a_165_byte_real_world_pattern() {
        let p = "83xxxxxxxxxxxx8Bxx74xx48xxxxxxxxxxxxxxxxxxxx85xx0F8Exxxxxxxx48xxxx48xxxxFFxxxxxxxxxx85xx0F88xxxxxxxx39xxxxxxxxxx0F8Dxxxxxxxx48xxxxxxxxxxxx0F28xx48xxxxxxxxxxxxF3xxxxxxxxxxxxxx4Cxxxxxx49xxxx74xxxx83xxxx75xx8BxxxxFFxx44xxxx7Dxx41xxxx48xxxxxxxxxxxx8Bxx8Bxx41xxxxxx85xx0F49xx83xxxxE8xxxxxxxx44xxxx66xxxxxx0F5BxxF3xxxxxx49xxxx49xxxx75xx";
        let got = Scan::parse_aob(p);
        assert_eq!(
            got.len(),
            165,
            "165 hex pairs in the pattern must become 165 bytes, got {}",
            got.len()
        );
        assert_eq!(got[0], Some(0x83), "leading fixed byte must survive");
        assert_eq!(
            &got[1..7],
            &[None, None, None, None, None, None],
            "the 12-char wildcard run must become exactly 6 wildcard bytes"
        );
        assert_eq!(got[7], Some(0x8B), "byte after the wildcard run must not shift");
    }

    /// The same script keeps a short hand-written anchor commented out beside the
    /// generated pattern. Fails if the generated pattern is not a superset of that
    /// anchor, because the anchor is what the author knows still matches.
    #[test]
    fn parse_aob_is_compatible_with_the_hand_written_anchor() {
        let generated = Scan::parse_aob("83xxxxxxxxxxxx8Bxx74xx48");
        let anchor = Scan::parse_aob("83 BB C4 2A 01 00 00 8B");
        assert_eq!(
            anchor.len(),
            8,
            "the hand-written anchor is 8 bytes, got {}",
            anchor.len()
        );
        assert!(
            generated.len() >= anchor.len(),
            "generated pattern ({} bytes) must cover the anchor ({} bytes)",
            generated.len(),
            anchor.len()
        );
        for (i, a) in anchor.iter().enumerate() {
            if generated[i].is_some() && generated[i] != *a {
                panic!("byte {i} is {:?} but the hand-written anchor says {a:?}", generated[i]);
            }
        }
    }

    /// A wildcard run of odd length is malformed. Fails if `parse_aob` accepts it
    /// silently, because the parser would consume the next fixed byte as a
    /// wildcard partner and produce a pattern one byte shorter than written.
    #[test]
    fn parse_aob_rejects_an_odd_length_wildcard_run() {
        assert_eq!(
            Scan::parse_aob("83 xx 8B"),
            vec![Some(0x83), None, Some(0x8B)],
            "one wildcard pair must be exactly one wildcard byte between its neighbours"
        );
        let r = std::panic::catch_unwind(|| Scan::parse_aob("83 x 8B"));
        assert!(r.is_err(), "an unpaired wildcard must not parse silently");
    }
}

#[cfg(test)]
mod rescan_batch_tests {
    use super::*;
    use std::path::Path;
    use std::sync::atomic::AtomicU64;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// A path no other test — and no other run of this test — can collide with.
    fn tmp_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        env::temp_dir().join(format!("ms_rescan_{}_{}_{}.bin", tag, std::process::id(), nanos))
    }

    type Feed = (Scan, crossbeam::channel::Receiver<u64>, crossbeam::channel::Receiver<f64>);

    fn test_scan(path: PathBuf, vt: VType, st: ScanType, value: &str) -> Feed {
        let (count, count_rx) = crossbeam::channel::unbounded();
        let (prog, prog_rx) = crossbeam::channel::unbounded();
        let scan = Scan {
            name: "rescan-test".into(),
            value: value.into(),
            value2: String::new(),
            vt,
            st,
            saddress: 0,
            eaddress: 0,
            protection: Protection::empty(),
            prot_not: Protection::empty(),
            ranges: Vec::new(),
            path,
            count,
            prog,
            hex: false,
            utf16: false,
            case_sen: false,
            compress: false,
            alignment: None,
            cmp_mode: CompareMode::Default,
            endianness: common::Endian::Little,
            range_selection: RangeSelection::default(),
            filter: ValueFilter::ANY,
        };
        (scan, count_rx, prog_rx)
    }

    /// One entry whose stored `cur` is `stored` and whose `prev`/`init` are
    /// deliberately different, so a comparison that picks the wrong base value
    /// cannot pass by accident.
    fn stored_entry(addr: usize, stored: u32) -> StoredEntry {
        StoredEntry {
            address: addr,
            module_name: None,
            module_index: 0,
            module_offset: 0,
            cur_value: stored.to_ne_bytes().to_vec(),
            prev_value: (stored.wrapping_mul(3)).to_ne_bytes().to_vec(),
            init_value: stored.wrapping_add(7).to_ne_bytes().to_vec(),
        }
    }

    fn read_back(path: &Path) -> Vec<StoredEntry> {
        ScanFileReader::open(path).unwrap().read_all_entries().unwrap()
    }

    fn self_process() -> Process {
        Process::Unix(std::process::id() as i32)
    }

    fn snapshot_file(path: &Path, address: usize, data: &[u8]) {
        use std::io::Write;
        let mut frame = Vec::new();
        frame.extend_from_slice(&(address as u64).to_le_bytes());
        frame.extend_from_slice(&(data.len() as u64).to_le_bytes());
        frame.extend_from_slice(data);
        let header = FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V2,
            flags: SCAN_FLAG_SNAPSHOT,
            value_type: VType::Bit64 as u32,
            entry_count: (data.len() / 8) as u64,
            scan_type: ScanType::Unchanged.to_u32(),
            cmp_mode: 0,
            protection: 0,
            saddress: 0,
            eaddress: 0,
            alignment: 0,
            hex: 0,
            utf16: 0,
            case_sen: 0,
            compress: 0,
            chunk_count: 1,
            chunk_index_offset: 0,
            value: [0u8; 64],
            value2: [0u8; 64],
            module_count: 0,
            _reserved: [0u8; 40],
        };
        let header_bytes = bytemuck::bytes_of(&header).to_vec();
        let index_offset = (header_bytes.len() + frame.len()) as u64;
        let mut file = File::create(path).unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&frame).unwrap();
        let index = [ChunkIndexEntry {
            first_entry_idx: 0,
            entry_count: 1,
            file_offset: header_bytes.len() as u64,
            compressed_bytes: frame.len() as u32,
            uncompressed_bytes: frame.len() as u32,
        }];
        file.write_all(bytemuck::cast_slice(&index)).unwrap();
        file.seek(SeekFrom::Start(76)).unwrap();
        file.write_all(&index_offset.to_le_bytes()).unwrap();
        file.flush().unwrap();
    }

    /// Batched reads must produce exactly what one read per entry produced, for
    /// every comparison that has a reference value — and the output file must
    /// carry the freshly read `cur` with the input's `prev`/`init`.
    #[test]
    fn batched_rescan_matches_the_per_entry_semantics() {
        let live: Vec<u32> = (0..5000u32).collect();
        let base = live.as_ptr() as usize;
        let proc = self_process();

        // The stored value is half the live one, so "Increased"/"Changed" are
        // true for every index but the first and "Equal 5" is a single hit.
        let cases: [(ScanType, &str, fn(usize) -> bool); 3] = [
            (ScanType::Equal, "5", |i| i == 5),
            (ScanType::Increased, "", |i| i > 0),
            (ScanType::Changed, "", |i| i > 0),
        ];

        for (st, value, keep) in cases {
            let path = tmp_path("semantics");
            let (scan, _count_rx, _prog_rx) = test_scan(path.clone(), VType::Bit32, st, value);
            let entries: Vec<StoredEntry> = (0..live.len())
                .map(|i| stored_entry(base + i * 4, live[i] / 2))
                .collect();
            scan.write_entry_file_v3(&proc, &entries, entries.len() as u64).unwrap();

            scan.rescan_with(&proc, &|| true).unwrap();
            let out = read_back(&path);

            let expected: Vec<usize> = (0..live.len()).filter(|&i| keep(i)).map(|i| base + i * 4).collect();
            let got: Vec<usize> = out.iter().map(|e| e.address).collect();
            assert_eq!(got, expected, "{st:?} kept the wrong addresses");

            for e in &out {
                let i = (e.address - base) / 4;
                assert_eq!(e.cur_value, live[i].to_ne_bytes(), "{st:?} at {i}: cur is not the live value");
                assert_eq!(e.prev_value, (live[i] / 2).to_ne_bytes(), "{st:?} at {i}: prev is not the previous cur");
                assert_eq!(e.init_value, (live[i] / 2 + 7).to_ne_bytes(), "{st:?} at {i}: init was not carried over");
            }

            let _ = fs::remove_file(&path);
        }
    }

    /// A class-only scan lists every value of the class on the first pass; a
    /// rescan has no target to parse, but still holds the rows whose live value
    /// kept the class.
    #[test]
    fn class_only_rescan_filters_on_the_live_value() {
        let live: Vec<f32> = vec![1.0, 2.5, -3.0, 4.25, 5.0, -0.0];
        let base = live.as_ptr() as usize;
        let proc = self_process();
        let path = tmp_path("class_only");
        let (mut scan, _count_rx, _prog_rx) = test_scan(path.clone(), VType::Float32, ScanType::Equal, "");
        scan.filter = ValueFilter::new(ValueClass::Integral, 0.0, 0.0);
        assert!(scan.class_only());
        let entries: Vec<StoredEntry> = live.iter().enumerate().map(|(i, v)| stored_entry(base + i * 4, v.to_bits())).collect();
        scan.write_entry_file_v3(&proc, &entries, entries.len() as u64).unwrap();

        scan.rescan_with(&proc, &|| true).unwrap();

        let kept: Vec<usize> = read_back(&path).iter().map(|e| e.address - base).collect();
        assert_eq!(kept, vec![0, 8, 16, 20], "whole numbers only: 1.0, -3.0, 5.0, -0.0");
        let _ = fs::remove_file(&path);
    }

    /// A tolerance on a rescan is a numeric window around the typed target, on
    /// both sides, not a byte-exact match.
    #[test]
    fn a_tolerance_rescan_keeps_the_window() {
        let live: Vec<f32> = vec![100.2, 100.6, 99.6, 99.4, 100.0];
        let base = live.as_ptr() as usize;
        let proc = self_process();
        let path = tmp_path("tolerance");
        let (mut scan, _count_rx, _prog_rx) = test_scan(path.clone(), VType::Float32, ScanType::Equal, "100");
        scan.filter = ValueFilter::new(ValueClass::Any, 0.5, 0.0);
        let entries: Vec<StoredEntry> = live.iter().enumerate().map(|(i, v)| stored_entry(base + i * 4, v.to_bits())).collect();
        scan.write_entry_file_v3(&proc, &entries, entries.len() as u64).unwrap();

        scan.rescan_with(&proc, &|| true).unwrap();

        let kept: Vec<usize> = read_back(&path).iter().map(|e| e.address - base).collect();
        assert_eq!(kept, vec![0, 8, 16], "100.2, 99.6 and 100.0 are inside ±0.5; 100.6 and 99.4 are not");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rescan_ranges_only_diminish_the_existing_pool() {
        let live: Vec<u32> = (0..16u32).collect();
        let base = live.as_ptr() as usize;
        let proc = self_process();
        let path = tmp_path("range_diminish");
        let (mut scan, _count_rx, _prog_rx) = test_scan(path.clone(), VType::Bit32, ScanType::Unchanged, "");
        scan.ranges = vec![(base + 16, base + 32)];
        let entries: Vec<StoredEntry> = live
            .iter()
            .enumerate()
            .map(|(i, v)| StoredEntry {
                address: base + i * 4,
                module_name: None,
                module_index: 0,
                module_offset: 0,
                cur_value: v.to_ne_bytes().to_vec(),
                prev_value: v.to_ne_bytes().to_vec(),
                init_value: v.to_ne_bytes().to_vec(),
            })
            .collect();
        scan.write_entry_file_v3(&proc, &entries, entries.len() as u64).unwrap();

        scan.rescan_with(&proc, &|| true).unwrap();

        let kept: Vec<usize> = read_back(&path).iter().map(|e| e.address - base).collect();
        assert_eq!(kept, vec![16, 20, 24, 28]);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rescan_previous_compares_against_the_last_scan() {
        let live: Vec<u32> = vec![3];
        let base = live.as_ptr() as usize;
        let proc = self_process();

        let run = |tag: &str, cmp: CompareMode| -> Vec<usize> {
            let path = tmp_path(tag);
            let (mut scan, _count_rx, _prog_rx) = test_scan(path.clone(), VType::Bit32, ScanType::Unchanged, "");
            scan.cmp_mode = cmp;
            let entries = vec![StoredEntry {
                address: base,
                module_name: None,
                module_index: 0,
                module_offset: 0,
                cur_value: 3u32.to_ne_bytes().to_vec(),
                prev_value: 2u32.to_ne_bytes().to_vec(),
                init_value: 1u32.to_ne_bytes().to_vec(),
            }];
            scan.write_entry_file_v3(&proc, &entries, entries.len() as u64).unwrap();
            scan.rescan_with(&proc, &|| true).unwrap();
            let kept: Vec<usize> = read_back(&path).iter().map(|e| e.address - base).collect();
            let _ = fs::remove_file(&path);
            kept
        };

        assert_eq!(run("cmp_previous", CompareMode::Previous), vec![0]);
        assert_eq!(run("cmp_default", CompareMode::Default), vec![0]);
        assert_eq!(run("cmp_initial", CompareMode::Initial), Vec::new());
    }

    #[test]
    fn rescan_ranges_trim_snapshot_windows() {
        let live: Vec<u64> = (0..8u64).collect();
        let base = live.as_ptr() as usize;
        let bytes: Vec<u8> = live.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let proc = self_process();
        let path = tmp_path("range_snapshot");
        snapshot_file(&path, base, &bytes);
        let (mut scan, _count_rx, _prog_rx) = test_scan(path.clone(), VType::Bit64, ScanType::Unchanged, "");
        scan.ranges = vec![(base + 16, base + 32)];

        scan.rescan_with(&proc, &|| true).unwrap();

        let kept: Vec<usize> = read_back(&path).iter().map(|e| e.address - base).collect();
        assert_eq!(kept, vec![16, 24]);
        let _ = fs::remove_file(&path);
    }

    /// A stop that lands while the comparisons run must end the rescan with the
    /// one abort error and leave the previous scan file exactly as it was.
    #[test]
    fn abort_during_comparison_leaves_the_file_untouched() {
        let live: Vec<u32> = (0..2048u32).collect();
        let base = live.as_ptr() as usize;
        let proc = self_process();
        let path = tmp_path("abort");
        let (scan, _count_rx, _prog_rx) = test_scan(path.clone(), VType::Bit32, ScanType::Equal, "5");
        let entries: Vec<StoredEntry> = (0..live.len()).map(|i| stored_entry(base + i * 4, live[i])).collect();
        scan.write_entry_file_v3(&proc, &entries, entries.len() as u64).unwrap();
        let before = fs::read(&path).unwrap();

        // Alive for the reload phase, dead once the comparisons start.
        let calls = AtomicU64::new(0);
        let is_alive = || calls.fetch_add(1, Ordering::Relaxed) < 2;
        let err = scan.rescan_with(&proc, &is_alive).unwrap_err();

        assert!(err.to_string().contains("aborted"), "unexpected error: {err}");
        assert_eq!(before, fs::read(&path).unwrap(), "an aborted rescan rewrote the scan file");
        let _ = fs::remove_file(&path);
    }

    /// The file-reload phase is the longest part of a large rescan, so a stop
    /// pressed there has to abort too — before any chunk is read.
    #[test]
    fn abort_during_reload_leaves_the_file_untouched() {
        let live: Vec<u32> = (0..2048u32).collect();
        let base = live.as_ptr() as usize;
        let proc = self_process();
        let path = tmp_path("reload");
        let (scan, _count_rx, _prog_rx) = test_scan(path.clone(), VType::Bit32, ScanType::Changed, "");
        let entries: Vec<StoredEntry> = (0..live.len()).map(|i| stored_entry(base + i * 4, live[i])).collect();
        scan.write_entry_file_v3(&proc, &entries, entries.len() as u64).unwrap();
        let before = fs::read(&path).unwrap();

        let err = scan.rescan_with(&proc, &|| false).unwrap_err();
        assert!(err.to_string().contains("aborted"), "unexpected error: {err}");
        assert_eq!(before, fs::read(&path).unwrap(), "an aborted reload rewrote the scan file");
        let _ = fs::remove_file(&path);
    }

    /// The feed has to land on 100% and on the final count, or the panel shows a
    /// bar that never fills and a count that never settles.
    #[test]
    fn finished_rescan_reports_full_progress_and_final_count() {
        let live: Vec<u32> = (0..3000u32).collect();
        let base = live.as_ptr() as usize;
        let proc = self_process();
        let path = tmp_path("progress");
        let (scan, count_rx, prog_rx) = test_scan(path.clone(), VType::Bit32, ScanType::Equal, "7");
        let entries: Vec<StoredEntry> = (0..live.len()).map(|i| stored_entry(base + i * 4, live[i])).collect();
        scan.write_entry_file_v3(&proc, &entries, entries.len() as u64).unwrap();
        scan.rescan_with(&proc, &|| true).unwrap();

        let last_prog = prog_rx.try_iter().last();
        assert_eq!(last_prog, Some(1.0), "the bar never reached 100%");
        assert_eq!(count_rx.try_iter().last(), Some(1), "the final count is not the match count");
        let _ = fs::remove_file(&path);
    }

    /// Progress must only ever move forward: the panel renders it directly, and
    /// a step backwards reads as a stalled run.
    #[test]
    fn progress_never_moves_backwards() {
        let live: Vec<u32> = (0..4000u32).collect();
        let base = live.as_ptr() as usize;
        let proc = self_process();
        let path = tmp_path("monotonic");
        let (scan, count_rx, prog_rx) = test_scan(path.clone(), VType::Bit32, ScanType::Changed, "");
        let entries: Vec<StoredEntry> = (0..live.len()).map(|i| stored_entry(base + i * 4, live[i])).collect();
        scan.write_entry_file_v3(&proc, &entries, entries.len() as u64).unwrap();
        // The setup write publishes its own 100%, as it must for a scan; the
        // rescan has to start from a clean feed.
        while prog_rx.try_recv().is_ok() {}

        scan.rescan_with(&proc, &|| true).unwrap();

        let mut prev = 0.0f64;
        for p in prog_rx.try_iter() {
            assert!(p >= prev, "progress went {prev} -> {p}");
            assert!((0.0..=1.0).contains(&p), "progress out of range: {p}");
            prev = p;
        }
        let _ = fs::remove_file(&path);
    }
}

#[cfg(test)]
mod value_filter_tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn filter(class: ValueClass, tol_abs: f64, tol_rel: f64) -> ValueFilter {
        ValueFilter::new(class, tol_abs, tol_rel)
    }

    #[test]
    fn class_table() {
        let cases = [
            (100.0, true, false),
            (-25.0, true, false),
            (0.0, true, false),
            (-0.0, true, false),
            (100.25, false, true),
            (99.999, false, true),
            (1e20, true, false),
            (f64::NAN, false, false),
            (f64::INFINITY, false, false),
            (f64::NEG_INFINITY, false, false),
        ];
        for (v, integral, fractional) in cases {
            assert_eq!(ValueClass::Integral.accepts(v), integral, "integral {v}");
            assert_eq!(ValueClass::Fractional.accepts(v), fractional, "fractional {v}");
            assert!(ValueClass::Any.accepts(v), "any {v}");
        }
    }

    #[test]
    fn class_judges_the_stored_value_not_a_tolerance_window() {
        let m = Matcher::<f64>::new(ScanType::Equal, "100", "", filter(ValueClass::Integral, 0.5, 0.0)).unwrap();
        assert!(m.check(100.0, 0.0));
        assert!(!m.check(100.25, 0.0));
    }

    #[test]
    fn any_and_no_tolerance_is_the_plain_operator() {
        let cur = [5.0f64, 5.5, 4.5, 0.0, -3.25];
        let base = [5.0f64, 5.0, 5.0, 1.0, -3.0];
        for (c, b) in cur.into_iter().zip(base) {
            let target = 5.0f64;
            let oracle = |st: ScanType| match st {
                ScanType::Equal => c == target,
                ScanType::Less => c < target,
                ScanType::Greater => c > target,
                ScanType::Between => c >= 4.0 && c <= 5.0,
                ScanType::Increased => c > b,
                ScanType::Decreased => c < b,
                ScanType::IncreasedBy => c >= b && c - b == 2.0,
                ScanType::DecreasedBy => b >= c && b - c == 2.0,
                ScanType::Changed => c != b,
                ScanType::Unchanged => c == b,
                ScanType::Unknown => true,
            };
            for st in [
                ScanType::Equal, ScanType::Less, ScanType::Greater, ScanType::Between,
                ScanType::Increased, ScanType::Decreased, ScanType::IncreasedBy,
                ScanType::DecreasedBy, ScanType::Changed, ScanType::Unchanged, ScanType::Unknown,
            ] {
                let v1 = st.needs_value().then_some(if st == ScanType::Between { 4.0 } else { target });
                let v2 = st.needs_value2().then_some(5.0);
                assert_eq!(accepts(st, c, b, v1, v2, ValueFilter::ANY), oracle(st), "{st:?} cur={c} base={b}");
            }
        }
    }

    #[test]
    fn equal_accepts_an_inclusive_window() {
        let m = Matcher::<f64>::new(ScanType::Equal, "1000", "", filter(ValueClass::Any, 0.0, 0.01)).unwrap();
        assert!(m.check(1000.0, 0.0));
        assert!(m.check(1005.0, 0.0));
        assert!(m.check(1010.0, 0.0), "boundary is inclusive");
        assert!(!m.check(1011.0, 0.0));
        assert!(m.check(990.0, 0.0));
        assert!(!m.check(989.0, 0.0));
    }

    #[test]
    fn the_wider_of_absolute_and_relative_wins() {
        let wide = Matcher::<f64>::new(ScanType::Equal, "100", "", filter(ValueClass::Any, 0.5, 0.1)).unwrap();
        assert!(wide.check(110.0, 0.0));
        assert!(!wide.check(111.0, 0.0));
        let narrow = Matcher::<f64>::new(ScanType::Equal, "1", "", filter(ValueClass::Any, 0.5, 0.1)).unwrap();
        assert!(narrow.check(1.5, 0.0));
        assert!(!narrow.check(1.6, 0.0));
        let doc = Matcher::<f64>::new(ScanType::Equal, "0.001", "", filter(ValueClass::Any, 1e-4, 0.01)).unwrap();
        assert!(doc.check(0.00105, 0.0));
        assert!(!doc.check(0.0012, 0.0));
    }

    #[test]
    fn less_and_greater_shift_the_target_outwards() {
        let less = Matcher::<f64>::new(ScanType::Less, "100", "", filter(ValueClass::Any, 1.0, 0.0)).unwrap();
        assert!(less.check(100.5, 0.0));
        assert!(!less.check(101.0, 0.0), "the shifted bound is exclusive");
        let greater = Matcher::<f64>::new(ScanType::Greater, "100", "", filter(ValueClass::Any, 1.0, 0.0)).unwrap();
        assert!(greater.check(99.5, 0.0));
        assert!(!greater.check(99.0, 0.0), "the shifted bound is exclusive");
    }

    #[test]
    fn increased_and_decreased_need_a_move_larger_than_the_tolerance() {
        let increased = Matcher::<f64>::new(ScanType::Increased, "", "", filter(ValueClass::Any, 1.0, 0.0)).unwrap();
        assert!(increased.check(101.5, 100.0));
        assert!(!increased.check(101.0, 100.0), "the tolerance is the whole allowance");
        assert!(!increased.check(100.5, 100.0), "drift inside the tolerance is no increase");
        assert!(!increased.check(100.0, 100.0), "standing still is no increase");
        assert!(!increased.check(99.5, 100.0), "a decrease is never an increase");
        let decreased = Matcher::<f64>::new(ScanType::Decreased, "", "", filter(ValueClass::Any, 1.0, 0.0)).unwrap();
        assert!(decreased.check(98.5, 100.0));
        assert!(!decreased.check(99.0, 100.0), "the tolerance is the whole allowance");
        assert!(!decreased.check(99.5, 100.0), "drift inside the tolerance is no decrease");
        assert!(!decreased.check(100.0, 100.0), "standing still is no decrease");
        assert!(!decreased.check(100.5, 100.0), "an increase is never a decrease");
        let by = Matcher::<f64>::new(ScanType::DecreasedBy, "5", "", filter(ValueClass::Any, 0.0, 0.01)).unwrap();
        assert!(by.check(95.0, 100.0));
        assert!(!by.check(95.1, 100.0), "1% of the requested step is the whole allowance");
        assert!(!by.check(100.2, 100.0), "an increase is never a decrease");
    }

    /// The tolerance is one meaning -- how far a value may drift and still count
    /// as unchanged -- so the three change classes never overlap and never leave
    /// a value behind.  A zero that stands still therefore leaves an increased
    /// scan instead of passing both `Increased` and `Decreased` forever.
    #[test]
    fn increased_decreased_and_unchanged_partition_every_move() {
        let f = filter(ValueClass::Any, 1.0, 0.0);
        let up = Matcher::<f64>::new(ScanType::Increased, "", "", f).unwrap();
        let down = Matcher::<f64>::new(ScanType::Decreased, "", "", f).unwrap();
        let still = Matcher::<f64>::new(ScanType::Unchanged, "", "", f).unwrap();
        for cur in [98.0, 98.5, 99.0, 99.5, 100.0, 100.5, 101.0, 101.5, 102.0] {
            let hits = [up.check(cur, 100.0), down.check(cur, 100.0), still.check(cur, 100.0)].into_iter().filter(|hit| *hit).count();
            assert_eq!(hits, 1, "cur={cur} must be exactly one of increased/decreased/unchanged");
        }
        assert!(up.check(101.5, 100.0) && down.check(98.5, 100.0) && still.check(100.5, 100.0));
        assert!(still.check(101.0, 100.0) && still.check(99.0, 100.0), "the boundary is inside the unchanged band");
        // Identical values are unchanged even when they are not finite, so the
        // partition holds for everything except NaN, which compares to nothing.
        for v in [f64::INFINITY, f64::NEG_INFINITY] {
            assert!(still.check(v, v));
            assert!(!up.check(v, v) && !down.check(v, v));
        }
    }

    #[test]
    fn between_widens_both_ends() {
        let m = Matcher::<f64>::new(ScanType::Between, "10", "20", filter(ValueClass::Any, 0.5, 0.0)).unwrap();
        assert!(m.check(9.5, 0.0));
        assert!(m.check(20.5, 0.0));
        assert!(!m.check(9.49, 0.0));
        assert!(!m.check(20.51, 0.0));
    }

    #[test]
    fn increased_by_is_tolerant_around_the_typed_delta() {
        let m = Matcher::<f64>::new(ScanType::IncreasedBy, "5", "", filter(ValueClass::Any, 0.0, 0.01)).unwrap();
        assert!(m.check(105.0, 100.0));
        assert!(m.check(105.04, 100.0));
        assert!(!m.check(105.06, 100.0));
        assert!(!m.check(99.0, 100.0), "a decrease is never an increase");
    }

    #[test]
    fn unchanged_and_changed_are_a_noise_gate() {
        let gate = filter(ValueClass::Any, 1e-5, 0.0);
        let unchanged = Matcher::<f64>::new(ScanType::Unchanged, "", "", gate).unwrap();
        let changed = Matcher::<f64>::new(ScanType::Changed, "", "", gate).unwrap();
        assert!(unchanged.check(1.0 + 1e-7, 1.0));
        assert!(!changed.check(1.0 + 1e-7, 1.0));
        assert!(!unchanged.check(1.0 + 1e-3, 1.0));
        assert!(changed.check(1.0 + 1e-3, 1.0));
        let exact = Matcher::<f64>::new(ScanType::Unchanged, "", "", ValueFilter::ANY).unwrap();
        assert!(!exact.check(1.0 + 1e-9, 1.0));
    }

    #[test]
    fn increased_uses_the_previous_value_as_reference() {
        let m = Matcher::<f64>::new(ScanType::Increased, "", "", filter(ValueClass::Any, 0.0, 0.01)).unwrap();
        assert!(m.check(101.5, 100.0), "1% of 100 is 1, so only a move past 101 counts");
        assert!(!m.check(101.0, 100.0), "the tolerance is the whole allowance");
        assert!(!m.check(99.5, 100.0), "a move down is never an increase");
    }

    #[derive(Clone, Copy, PartialEq, PartialOrd, Debug)]
    struct Counted(u32);

    static PARSES: AtomicUsize = AtomicUsize::new(0);

    impl std::ops::Sub for Counted {
        type Output = Self;
        fn sub(self, other: Self) -> Self {
            Self(self.0 - other.0)
        }
    }

    impl CmpNum for Counted {
        fn to_f64(self) -> f64 {
            self.0 as f64
        }
    }

    impl ScanValue for Counted {
        fn parse_scan(s: &str) -> Result<Self, String> {
            PARSES.fetch_add(1, Ordering::Relaxed);
            s.trim().parse::<u32>().map(Self).map_err(|e| e.to_string())
        }
    }

    #[test]
    fn the_target_is_parsed_once_per_scan_not_once_per_slot() {
        PARSES.store(0, Ordering::Relaxed);
        let m = Matcher::<Counted>::new(ScanType::Between, "10", "20", ValueFilter::ANY).unwrap();
        assert_eq!(PARSES.load(Ordering::Relaxed), 2);
        for i in 0..10_000u32 {
            m.check(Counted(i % 30), Counted(0));
        }
        assert_eq!(PARSES.load(Ordering::Relaxed), 2, "a slot re-parsed the target");
    }

    #[test]
    fn parsed_dispatches_on_the_value_type() {
        assert!(Parsed::new(VType::ByteArray, ScanType::Equal, "", "", ValueFilter::ANY).unwrap().is_none());
        assert!(Parsed::new(VType::Str, ScanType::Equal, "", "", ValueFilter::ANY).unwrap().is_none());
        let p = Parsed::new(VType::Bit8, ScanType::Equal, "7", "", ValueFilter::ANY).unwrap().unwrap();
        assert!(p.accepts_bytes(&[7u8], &[0u8]));
        assert!(!p.accepts_bytes(&[8u8], &[0u8]));
        assert!(!p.accepts_bytes(&[], &[0u8]), "a short buffer is a miss, not a panic");
    }

    #[test]
    fn filter_round_trips_through_the_reserved_bytes() {
        let mut reserved = [0u8; 40];
        assert_eq!(read_filter(&reserved), ValueFilter::ANY);
        let f = filter(ValueClass::Fractional, 0.005, 0.01).with_noise(-1e9, 2048.0, true);
        write_filter(&mut reserved, f);
        assert_eq!(read_filter(&reserved), f);
        assert_eq!(read_filter(&reserved).min_abs, -1e9, "a one-sided window survives the file");
        let mut reserved = [0u8; 40];
        write_filter(&mut reserved, ValueFilter { class: ValueClass::Integral, tol_abs: -1.0, tol_rel: f64::NAN, ..ValueFilter::ANY });
        assert_eq!(read_filter(&reserved), filter(ValueClass::Integral, 0.0, 0.0));
    }

    #[test]
    fn noise_gate_rejects_non_finite_and_out_of_window() {
        let finite = Matcher::<f64>::new(ScanType::Unknown, "", "", ValueFilter::ANY.with_noise(0.0, 0.0, true)).unwrap();
        assert!(finite.check(3.1e-44, 0.0));
        assert!(!finite.check(f64::NAN, 0.0));
        assert!(!finite.check(f64::INFINITY, 0.0));

        let window = Matcher::<f64>::new(ScanType::Unknown, "", "", ValueFilter::ANY.with_noise(1e-3, 2048.0, false)).unwrap();
        assert!(window.check(1e-3, 0.0), "the lower bound is inclusive");
        assert!(window.check(2048.0, 0.0), "the upper bound is inclusive");
        assert!(!window.check(9.9e-4, 0.0));
        assert!(!window.check(2049.0, 0.0));
        assert!(!window.check(f64::NAN, 0.0), "NaN cannot pass a magnitude window");

        let floorless = Matcher::<f64>::new(ScanType::Unknown, "", "", ValueFilter::ANY.with_noise(-1e9, 1e12, false)).unwrap();
        assert!(floorless.check(0.0, 0.0), "a negative floor never excludes zero");
        assert!(floorless.check(-3.0, 0.0), "nor any other magnitude under the ceiling");
        assert!(!floorless.check(1e13, 0.0), "the ceiling still applies");
        assert!(!floorless.check(f64::INFINITY, 0.0), "a window is always finite");
    }

    #[test]
    fn noise_gate_judges_the_stored_type() {
        let window = ValueFilter::ANY.with_noise(0.0, 100.0, false);
        let m = Matcher::<f32>::new(ScanType::Unknown, "", "", window).unwrap();
        assert!(m.check(100.000001f32, 0.0), "an f32 rounds onto the ceiling and stays");
        let m = Matcher::<f64>::new(ScanType::Unknown, "", "", window).unwrap();
        assert!(!m.check(100.000001f64, 0.0), "the same text is above the ceiling as an f64");
    }

    #[test]
    fn noise_gate_composes_with_class_and_tolerance() {
        let f = filter(ValueClass::Integral, 0.0, 0.0).with_noise(0.0, 100.0, false);
        let m = Matcher::<f64>::new(ScanType::Less, "1000", "", f).unwrap();
        assert!(m.check(50.0, 0.0));
        assert!(!m.check(50.5, 0.0), "the class still applies");
        assert!(!m.check(150.0, 0.0), "the ceiling still applies");
    }

    #[test]
    fn empty_noise_gate_is_exact() {
        assert!(ValueFilter::ANY.is_exact());
        assert!(filter(ValueClass::Any, 0.0, 0.0).with_noise(0.0, 0.0, false).is_exact());
        assert!(!ValueFilter::ANY.with_noise(0.0, 0.0, true).is_exact());
        assert!(!ValueFilter::ANY.with_noise(1.0, 0.0, false).is_exact());
        assert!(!ValueFilter::ANY.with_noise(-1.0, 0.0, false).is_exact(), "a one-sided window still rejects non-finite values");
    }

    fn header_with(reserved: [u8; 40]) -> FileHeaderV2 {
        FileHeaderV2 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V3,
            flags: 0,
            value_type: VType::Float32 as u32,
            entry_count: 0,
            scan_type: ScanType::Equal.to_u32(),
            cmp_mode: 0,
            protection: 0,
            saddress: 0,
            eaddress: 0,
            alignment: 4,
            hex: 0,
            utf16: 0,
            case_sen: 0,
            compress: 0,
            chunk_count: 0,
            chunk_index_offset: 0,
            value: [0u8; 64],
            value2: [0u8; 64],
            module_count: 0,
            _reserved: reserved,
        }
    }

    #[test]
    fn read_scan_filter_reads_what_the_header_wrote() {
        let f = filter(ValueClass::Integral, 0.25, 0.0);
        let mut reserved = [0u8; 40];
        write_filter(&mut reserved, f);
        let path = std::env::temp_dir().join(format!("ms_filter_header_{}.bin", std::process::id()));
        std::fs::write(&path, bytemuck::bytes_of(&header_with(reserved))).unwrap();
        assert_eq!(read_scan_filter(&path), Some(f));
        std::fs::write(&path, bytemuck::bytes_of(&header_with([0u8; 40]))).unwrap();
        assert_eq!(read_scan_filter(&path), Some(ValueFilter::ANY), "old files stay exact");
        let _ = std::fs::remove_file(&path);
        assert_eq!(read_scan_filter(&path), None, "a missing file has no filter");
    }

    fn dummy_scan(st: ScanType, value: &str, f: ValueFilter) -> Scan {
        let (count, _) = crossbeam::channel::unbounded();
        let (prog, _) = crossbeam::channel::unbounded();
        let mut scan = Scan::new(
            "filter-test".into(), value.into(), String::new(), VType::Float32, st,
            0, 0, common::PagePermission::default(), std::env::temp_dir().join("ms_filter_class_only.bin"),
            count, prog, false, false, false,
        );
        scan.filter = f;
        scan
    }

    #[test]
    fn class_only_needs_a_class_and_an_empty_value() {
        assert!(dummy_scan(ScanType::Equal, "", filter(ValueClass::Integral, 0.0, 0.0)).class_only());
        assert!(!dummy_scan(ScanType::Equal, "", ValueFilter::ANY).class_only());
        assert!(!dummy_scan(ScanType::Equal, "1", filter(ValueClass::Integral, 0.0, 0.0)).class_only());
        assert!(!dummy_scan(ScanType::Less, "", filter(ValueClass::Integral, 0.0, 0.0)).class_only());
    }

    /// A rescan of a class-only scan has no target to parse, but it still has to
    /// hold the class: rows that drifted into another class drop out.
    #[test]
    fn a_class_only_matcher_needs_no_target() {
        let m = Matcher::<f64>::new(ScanType::Equal, "", "", filter(ValueClass::Integral, 0.0, 0.0)).unwrap();
        assert!(m.check(3.0, 0.0));
        assert!(m.check(-7.0, 0.0));
        assert!(!m.check(3.5, 0.0));
        assert!(Matcher::<f64>::new(ScanType::Equal, "", "", ValueFilter::ANY).is_err(), "without a class an empty value has nothing to find");
    }
}

#[cfg(test)]
mod compare_mode_tests {
    use super::*;

    fn entry() -> StoredEntry {
        StoredEntry {
            address: 0x1000,
            module_name: None,
            module_index: 0,
            module_offset: 0,
            cur_value: 3u32.to_ne_bytes().to_vec(),
            prev_value: 2u32.to_ne_bytes().to_vec(),
            init_value: 1u32.to_ne_bytes().to_vec(),
        }
    }

    #[test]
    fn previous_and_default_both_mean_the_last_scan() {
        let e = entry();
        assert_eq!(compare_base(&e, CompareMode::Default), &e.cur_value);
        assert_eq!(compare_base(&e, CompareMode::Previous), &e.cur_value);
        assert_eq!(compare_base(&e, CompareMode::Initial), &e.init_value);
    }

    #[test]
    fn compare_mode_values_round_trip_through_the_header_mapping() {
        for (v, cmp) in [(0, CompareMode::Default), (1, CompareMode::Initial), (2, CompareMode::Previous), (99, CompareMode::Default)] {
            assert_eq!(CompareMode::from_u32(v), cmp);
        }
        assert_eq!(CompareMode::Default.as_u32(), 0);
        assert_eq!(CompareMode::Initial.as_u32(), 1);
        assert_eq!(CompareMode::Previous.as_u32(), 2);
    }

    #[test]
    fn only_change_comparisons_use_the_compare_base() {
        assert!(!ScanType::Equal.uses_compare_base());
        assert!(!ScanType::Less.uses_compare_base());
        assert!(!ScanType::Greater.uses_compare_base());
        assert!(!ScanType::Between.uses_compare_base());
        assert!(!ScanType::Unknown.uses_compare_base());
        assert!(ScanType::Increased.uses_compare_base());
        assert!(ScanType::IncreasedBy.uses_compare_base());
        assert!(ScanType::Decreased.uses_compare_base());
        assert!(ScanType::DecreasedBy.uses_compare_base());
        assert!(ScanType::Changed.uses_compare_base());
        assert!(ScanType::Unchanged.uses_compare_base());
    }

    fn scan_for(vt: VType, st: ScanType, path: PathBuf) -> Scan {
        let (count, _) = crossbeam::channel::unbounded();
        let (prog, _) = crossbeam::channel::unbounded();
        Scan::new(
            "cmp-test".into(), String::new(), String::new(), vt, st,
            0, 0, common::PagePermission::default(), path, count, prog,
            false, false, false,
        )
    }

    #[test]
    fn compare_mode_control_is_visible_only_when_it_can_affect_a_rescan() {
        let path = env::temp_dir().join(format!("ms_cmp_visible_{}.bin", std::process::id()));
        let mut scan = scan_for(VType::Bit32, ScanType::Equal, path.clone());
        assert!(!scan.uses_compare_mode(), "fixed-target comparisons ignore the compare base");

        scan.st = ScanType::Changed;
        assert!(scan.uses_compare_mode());

        scan.vt = VType::ByteArray;
        assert!(!scan.uses_compare_mode(), "byte-array rescans have no numeric compare base");
        scan.vt = VType::Bit32;

        let header = FileHeaderV1 {
            magic: SCAN_MAGIC,
            version: SCAN_VERSION_V1,
            flags: SCAN_FLAG_SNAPSHOT,
            value_type: VType::Bit32 as u32,
            entry_count: 0,
            data_offset: 0,
            compressed_size: 0,
            uncompressed_size: 0,
            _reserved: [0u8; 24],
        };
        std::fs::write(&path, bytemuck::bytes_of(&header)).unwrap();
        assert!(!scan.uses_compare_mode(), "snapshot rescans compare against the captured snapshot");
        let _ = fs::remove_file(&path);
    }
}
