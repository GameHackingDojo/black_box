use crate::api::HostApi;

/// A build fingerprint for the executable at `path`, as lowercase hex.
///
/// The ELF `NT_GNU_BUILD_ID` where the file carries one.  This is the stand-in
/// for a version string: a PE `VS_VERSION_INFO` reader would be Windows-only
/// and would return nothing on every ELF target, so rather than a version that
/// is silently absent on the platform this actually runs on, this reports the
/// build the binary was made from — which is the part a caller comparing
/// against a stored value needs.
///
/// Returns `None` for a file that cannot be read, is not an ELF, or carries no
/// build-id note.  A missing fingerprint and a failed parse are deliberately
/// the same answer: from the caller's side there is nothing to match on either
/// way, and distinguishing them would only invite a caller to treat absence as
/// meaningful.
pub fn file_id(path: &str) -> Option<String> {
  use goblin::elf::program_header::PT_NOTE;

  let data = std::fs::read(path).ok()?;
  let goblin::Object::Elf(elf) = goblin::Object::parse(&data).ok()? else {
    return None;
  };

  for ph in elf.program_headers.iter() {
    if ph.p_type != PT_NOTE {
      continue;
    }
    // `file_range` comes from the header, so a truncated file can make it name
    // an offset past the end; `get` turns that into "skip this segment"
    // instead of a panic on untrusted input.
    let Some(segment) = data.get(ph.file_range()) else {
      continue;
    };
    if let Some(id) = build_id_in(segment, elf.little_endian) {
      let mut hex = String::with_capacity(id.len() * 2);
      for b in id {
        use std::fmt::Write;
        // Hex into a `String` cannot fail, so the result is dropped rather
        // than threaded out of a signature that returns `Option`.
        let _ = write!(hex, "{b:02x}");
      }
      return Some(hex);
    }
  }
  None
}

/// Pull one note's descriptor out of a `PT_NOTE` segment.
///
/// The note layout — three 4-byte header words, then a NUL-terminated name and
/// an opaque descriptor, each padded to a 4-byte boundary — is part of the ELF
/// specification rather than of any library, so it is read here directly.
/// `goblin` can parse notes but exposes no constructor for its note iterators
/// in this version, and reaching into their public fields would tie us to an
/// internal layout across a `0.9.x` upgrade for twenty lines of arithmetic.
///
/// Every read is bounds-checked and the walk stops at the first thing that does
/// not fit, so a malformed or truncated segment yields `None` rather than a
/// panic or a read of unrelated bytes.
fn build_id_in(segment: &[u8], little_endian: bool) -> Option<&[u8]> {
  /// The GNU build-id note, from the ELF specification.
  const NT_GNU_BUILD_ID: u32 = 3;
  let word = |b: &[u8]| {
    let w = [b[0], b[1], b[2], b[3]];
    if little_endian { u32::from_le_bytes(w) } else { u32::from_be_bytes(w) }
  };
  // Notes are padded to a 4-byte boundary, so a run of `n` bytes is followed by
  // (4 - n % 4) % 4 filler — zero when already aligned, three for a 1-byte run.
  let pad = |n: usize| (4 - (n % 4)) % 4;

  let mut off = 0usize;
  while let Some(header) = segment.get(off..off.checked_add(12)?) {
    let namesz = word(&header[0..4]) as usize;
    let descsz = word(&header[4..8]) as usize;
    let n_type = word(&header[8..12]);
    off += 12;

    // The name is never wanted, but it must be *bounded* or the walk cannot
    // trust where the descriptor starts.
    segment.get(off..off.checked_add(namesz)?)?;
    off += namesz + pad(namesz);
    let desc = segment.get(off..off.checked_add(descsz)?)?;
    off += descsz + pad(descsz);

    if n_type == NT_GNU_BUILD_ID && !desc.is_empty() {
      return Some(desc);
    }
  }
  None
}

/// Read the version of a Windows PE file from its `VS_VERSION_INFO` resource,
/// as `"major.minor.build.revision"` (e.g. `1.0.0.0`).
///
/// Nothing on Linux can call the Windows version APIs a CE script would
/// use, so the version is read out of the binary directly: the `RT_VERSION`
/// resource holds a `VS_FIXEDFILEINFO` block whose `dwFileVersionMS/LS` fields
/// carry the four dot-separated numbers this book reports.
///
/// Returns `None` for a file that cannot be read, is not a PE, or carries no
/// version resource -- the same answer as CE's empty string when it cannot query
/// a version. An ELF (i.e. every process this app actually debugs on Linux)
/// therefore reports no version, matching the empty field in the reference
/// templates.
pub fn pe_version(path: &str) -> Option<String> {
  let data = std::fs::read(path).ok()?;
  let goblin::Object::PE(pe) = goblin::Object::parse(&data).ok()? else {
    return None;
  };

  // Walk the resource tree to the RT_VERSION leaf, then scan its payload for
  // the VS_FIXEDFILEINFO signature.
  let (dir_rva, _) = resource_directory(&data)?;
  let (rva, size) = version_resource(&data, &pe, dir_rva)?;
  let offset = rva_to_offset(&pe, rva)?;
  let until = offset.saturating_add(size as usize).min(data.len());
  fixed_file_version(data.get(offset..until)?)
}

/// Read the resource data directory (index 2) out of the optional header.
///
/// `goblin` in this version does not expose the optional header's data
/// directories from a parsed `PE`, so the two 4-byte values are read from the
/// fixed offsets the PE specification gives them -- the directory lives right
/// after `NumberOfRvaAndSizes`, which sits at offset 92 in a PE32 optional
/// header and at 108 in a PE32+ one.
fn resource_directory(data: &[u8]) -> Option<(u32, u32)> {
  let e_lfanew = u32::from_le_bytes(data.get(0x3C..0x40)?.try_into().ok()?);
  // PE signature (4) + COFF header (20).
  let opt = (e_lfanew as usize).checked_add(24)?;
  let magic = u16::from_le_bytes(data.get(opt..opt + 2)?.try_into().ok()?);
  let array = match magic {
    0x10B => opt + 96,  // PE32
    0x20B => opt + 112, // PE32+
    _ => return None,
  };
  let count = u32::from_le_bytes(data.get(array - 4..array)?.try_into().ok()?);
  if count <= 2 {
    return None;
  }
  let entry = array + 2 * 8; // index 2
  let va = u32::from_le_bytes(data.get(entry..entry + 4)?.try_into().ok()?);
  let size = u32::from_le_bytes(data.get(entry + 4..entry + 8)?.try_into().ok()?);
  Some((va, size))
}

/// Translate an image RVA to a file offset using the section table.
///
/// The image might list a `virtual_size` smaller or larger than what is actually
/// stored; claiming the biggest of the two keeps every byte the data directories
/// can point at reachable.
fn rva_to_offset(pe: &goblin::pe::PE, rva: u32) -> Option<usize> {
  let rva = rva as u64;
  for s in &pe.sections {
    let va = s.virtual_address as u64;
    let size = (s.virtual_size.max(s.size_of_raw_data)) as u64;
    if rva >= va && rva < va + size {
      return Some((rva - va) as usize + s.pointer_to_raw_data as usize);
    }
  }
  None
}

/// The resource table entry id for `RT_VERSION`.
const RT_VERSION: u32 = 16;

/// Return the RVA and byte size of the data behind the `RT_VERSION` resource.
///
/// The tree is walked from the type level down: only the entry whose id is
/// `RT_VERSION` is followed at the top, then the first subdirectory at each
/// deeper level, until a non-directory entry names an
/// `IMAGE_RESOURCE_DATA_ENTRY` whose first two words are the RVA and size of
/// the version blob. This is the layout every compiler emits for a version
/// resource. Every read is bounds-checked, so a truncated or maliciously deep
/// tree walks itself out instead of panicking.
fn version_resource(data: &[u8], pe: &goblin::pe::PE, dir_rva: u32) -> Option<(u32, u32)> {
  // Sub-tree offsets (subdirectory and data-entry fields) are relative to the
  // resource directory's own start; the high bit of each marks a subdirectory.
  const DATA_IS_DIRECTORY: u32 = 0x8000_0000;

  fn walk(data: &[u8], pe: &goblin::pe::PE, base_rva: u32, dir_rva: u32, depth: u32) -> Option<(u32, u32)> {
    let dir = data.get(rva_to_offset(pe, dir_rva)?..)?;
    let named = u16::from_le_bytes(dir.get(12..14)?.try_into().ok()?) as usize;
    let ided = u16::from_le_bytes(dir.get(14..16)?.try_into().ok()?) as usize;

    let mut e = 16usize;
    for _ in 0..named + ided {
      let name_or_id = u32::from_le_bytes(dir.get(e..e + 4)?.try_into().ok()?);
      let offset_to = u32::from_le_bytes(dir.get(e + 4..e + 8)?.try_into().ok()?);
      e += 8;

      if depth == 0 && name_or_id != RT_VERSION {
        // Type level: nothing but RT_VERSION is interesting.
        continue;
      }

      if offset_to & DATA_IS_DIRECTORY != 0 {
        // Child directory: descend, but never deeper than the name/language
        // levels a version resource actually uses.
        if depth < 3 {
          return walk(data, pe, base_rva, base_rva + (offset_to & !DATA_IS_DIRECTORY), depth + 1);
        }
      } else if depth >= 1 {
        // Leaf: `offset_to` names an IMAGE_RESOURCE_DATA_ENTRY record.
        let entry = data.get(rva_to_offset(pe, base_rva + offset_to)?..)?;
        let blob_rva = u32::from_le_bytes(entry.get(0..4)?.try_into().ok()?);
        let blob_size = u32::from_le_bytes(entry.get(4..8)?.try_into().ok()?);
        if blob_rva != 0 {
          return Some((blob_rva, blob_size));
        }
      }
    }
    None
  }

  walk(data, pe, dir_rva, dir_rva, 0)
}

/// Scan a `VS_VERSION_INFO` blob for the `VS_FIXEDFILEINFO` signature and format
/// its version fields as `"major.minor.build.revision"`.
fn fixed_file_version(blob: &[u8]) -> Option<String> {
  use std::fmt::Write;
  let le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
  let mut i = 0usize;
  while i + 16 <= blob.len() {
    if le(&blob[i..i + 4]) == 0xFEEF_04BD {
      let ms = le(&blob[i + 8..i + 12]);
      let ls = le(&blob[i + 12..i + 16]);
      let mut v = String::with_capacity(15);
      let _ = write!(v, "{}.{}.{}.{}", ms >> 16, ms & 0xFFFF, ls >> 16, ls & 0xFFFF);
      return Some(v);
    }
    i += 1;
  }
  None
}

/// Load native (PE/ELF) export symbols from every loaded module
/// and register them as native symbols on the given host.
///
/// Skips modules that cannot be read or parsed.  Errors from individual
/// modules are silently ignored so that one bad file does not prevent
/// symbols from other modules from being loaded.
pub fn load_native_symbols(host: &dyn HostApi) -> Result<(), Box<dyn std::error::Error>> {
  let modules = host.modules()?;
  process_modules(host, &modules, |_, _| {})
}

/// Load native symbols from a user-selected subset of modules, calling
/// `on_progress(current, total)` before processing each module.
pub fn load_native_symbols_selected<F>(
  host: &dyn HostApi,
  modules: &[pm::ModuleInfo],
  on_progress: F,
) -> Result<(), Box<dyn std::error::Error>>
where
  F: Fn(usize, usize),
{
  process_modules(host, modules, on_progress)
}

fn process_modules<F>(
  host: &dyn HostApi,
  modules: &[pm::ModuleInfo],
  on_progress: F,
) -> Result<(), Box<dyn std::error::Error>>
where
  F: Fn(usize, usize),
{
  let total = modules.len();
  for (i, module) in modules.iter().enumerate() {
    on_progress(i, total);
    let path = match &module.path {
      Some(p) => p,
      None => continue,
    };
    let data = match std::fs::read(path) {
      Ok(d) => d,
      Err(_) => continue,
    };
    match goblin::Object::parse(&data) {
      Ok(goblin::Object::Elf(elf)) => load_elf_symbols(host, module.address as u64, &elf),
      Ok(goblin::Object::PE(pe)) => load_pe_symbols(host, module.address as u64, &pe),
      _ => {}
    }
  }
  on_progress(total, total);
  Ok(())
}

fn load_elf_symbols(host: &dyn HostApi, base: u64, elf: &goblin::elf::Elf) {
  use goblin::elf::sym::STB_LOCAL;

  let is_global = |sym: &goblin::elf::Sym| goblin::elf::sym::st_bind(sym.st_info) != STB_LOCAL;

  for sym in elf.syms.iter() {
    if let Some(Ok(name)) = elf.strtab.get(sym.st_name) {
      if sym.st_value != 0 && !name.is_empty() && is_global(&sym) {
        host.set_native_symbol(name, base + sym.st_value);
      }
    }
  }
  for sym in elf.dynsyms.iter() {
    if let Some(Ok(name)) = elf.dynstrtab.get(sym.st_name) {
      if sym.st_value != 0 && !name.is_empty() && is_global(&sym) {
        host.set_native_symbol(name, base + sym.st_value);
      }
    }
  }
}

fn load_pe_symbols(host: &dyn HostApi, base: u64, pe: &goblin::pe::PE) {
  for entry in &pe.exports {
    if let Some(ref name) = entry.name {
      if entry.rva != 0 {
        host.set_native_symbol(name, base + entry.rva as u64);
      }
    }
  }
}


#[cfg(test)]
mod tests {
  use super::*;

  /// Build a minimal PE32: DOS stub, COFF + optional headers declaring exactly
  /// one `.rsrc` section, and a three-level resource tree carrying one
  /// `RT_VERSION` resource whose payload is `blob`.
  fn min_pe(blob: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();

    // DOS header + stub; e_lfanew at 0x3C.
    b.extend_from_slice(b"MZ");
    b.resize(0x3C, 0);
    b.extend_from_slice(&0x80u32.to_le_bytes());
    b.resize(0x80, 0);

    // PE signature.
    b.extend_from_slice(b"PE\0\0");

    // COFF header: one section, valid machine + characteristics.
    write_u16(&mut b, 0x14C); // Machine
    write_u16(&mut b, 1);     // NumberOfSections
    b.extend_from_slice(&[0; 4]); // TimeDateStamp
    b.extend_from_slice(&[0; 4]); // PointerToSymbolTable
    b.extend_from_slice(&[0; 4]); // NumberOfSymbols
    write_u16(&mut b, 0xE0);  // SizeOfOptionalHeader
    write_u16(&mut b, 0x102); // Characteristics

    // Optional header PE32 (0xE0 bytes).
    let opts_start = b.len();
    write_u16(&mut b, 0x10B); // Magic
    write_u8(&mut b, 0);      // MajorLinkerVersion
    write_u8(&mut b, 0);      // MinorLinkerVersion
    write_u32(&mut b, 0);     // SizeOfCode
    write_u32(&mut b, 0);     // SizeOfInitializedData
    write_u32(&mut b, 0);     // SizeOfUninitializedData
    write_u32(&mut b, 0);     // AddressOfEntryPoint
    write_u32(&mut b, 0);     // BaseOfCode
    write_u32(&mut b, 0);     // BaseOfData
    write_u32(&mut b, 0x400000); // ImageBase
    write_u32(&mut b, 0x1000);   // SectionAlignment
    write_u32(&mut b, 0x200);    // FileAlignment
    write_u16(&mut b, 0);     // MajorOperatingSystemVersion
    write_u16(&mut b, 0);
    write_u16(&mut b, 0);     // MajorImageVersion
    write_u16(&mut b, 0);
    write_u16(&mut b, 4);     // MajorSubsystemVersion
    write_u16(&mut b, 0);
    write_u32(&mut b, 0);     // Win32VersionValue
    write_u32(&mut b, 0x2000); // SizeOfImage
    write_u32(&mut b, 0x200);  // SizeOfHeaders
    write_u32(&mut b, 0);     // CheckSum
    write_u16(&mut b, 3);     // Subsystem
    write_u16(&mut b, 0);     // DllCharacteristics
    write_u32(&mut b, 0x100000); // SizeOfStackReserve
    write_u32(&mut b, 0x1000);
    write_u32(&mut b, 0x100000); // SizeOfHeapReserve
    write_u32(&mut b, 0x1000);
    write_u32(&mut b, 0);     // LoaderFlags
    write_u32(&mut b, 16);    // NumberOfRvaAndSizes
    // Data directories: index 2 = resource table at RVA 0x1000.
    for i in 0..16u32 {
      if i == 2 {
        write_u32(&mut b, 0x1000); // virtual address
        write_u32(&mut b, 0x200);  // size
      } else {
        write_u32(&mut b, 0);
        write_u32(&mut b, 0);
      }
    }
    assert_eq!(b.len() - opts_start, 0xE0);

    // Section table (40 bytes) at 0x178, right after the headers; the resource
    // data itself begins at file offset 0x1A0.
    assert_eq!(b.len(), 0x178);
    b.extend_from_slice(b".rsrc\0\0\0"); // 8-byte section name
    write_u32(&mut b, 0x200); // VirtualSize
    write_u32(&mut b, 0x1000); // VirtualAddress
    write_u32(&mut b, 0x200);  // SizeOfRawData
    write_u32(&mut b, 0x1A0);  // PointerToRawData
    b.extend_from_slice(&[0; 16]); // relocations, linenums, characteristics
    assert_eq!(b.len(), 0x1A0);

    // Resource tree, rooted at RVA 0x1000 (= file 0x1A0). Sub-offsets are
    // relative to the root, so each directory is placed at the offset its
    // parent points at rather than packed contiguously.
    let mut res = Vec::new();
    // Root directory (RT_VERSION entry)
    dir_header(&mut res, 1);
    id_entry(&mut res, 16, 0x8000_0020);
    res.resize(0x20, 0);
    // Name level directory
    dir_header(&mut res, 1);
    id_entry(&mut res, 1, 0x8000_0040);
    res.resize(0x40, 0);
    // Language level directory
    dir_header(&mut res, 1);
    id_entry(&mut res, 0x409, 0x8000_0060);
    res.resize(0x60, 0);
    // Leaf directory: one data entry at offset 0x80
    dir_header(&mut res, 1);
    id_entry(&mut res, 0, 0x80);
    res.resize(0x80, 0);
    // IMAGE_RESOURCE_DATA_ENTRY: blob at RVA 0x1100
    write_u32(&mut res, 0x1100);
    write_u32(&mut res, blob.len() as u32);
    write_u32(&mut res, 0); // CodePage
    write_u32(&mut res, 0); // Reserved
    res.resize(0x100, 0);
    // The version payload
    res.extend_from_slice(blob);
    b.extend(res);

    b
  }

  fn dir_header(out: &mut Vec<u8>, id_entries: u16) {
    out.extend_from_slice(&[0; 8]); // Characteristics + TimeDateStamp
    write_u16(out, 0);              // MajorVersion
    write_u16(out, 0);              // MinorVersion
    write_u16(out, 0);              // NumberOfNamedEntries
    write_u16(out, id_entries);     // NumberOfIdEntries
  }
  fn id_entry(out: &mut Vec<u8>, id: u32, offset: u32) {
    write_u32(out, id);
    write_u32(out, offset);
  }
  fn write_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
  }
  fn write_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
  }
  fn write_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
  }

  /// A real-looking VS_VERSION_INFO payload carrying `1.0.0.0` in its
  /// VS_FIXEDFILEINFO block.
  fn version1_0_0_0_blob() -> Vec<u8> {
    let mut v = Vec::new();
    write_u16(&mut v, 0x54); // wLength
    write_u16(&mut v, 0x36); // wValueLength
    write_u16(&mut v, 0);    // wType
    v.extend_from_slice(b"VS_VERSION_INFO\0");
    v.resize((v.len() + 3) & !3, 0);
    // VS_FIXEDFILEINFO
    write_u32(&mut v, 0xFEEF_04BD); // dwSignature
    write_u32(&mut v, 0x0001_0000); // dwStrucVersion
    write_u32(&mut v, 0x0001_0000); // dwFileVersionMS -> 1.0
    write_u32(&mut v, 0x0000_0000); // dwFileVersionLS -> 0.0
    write_u32(&mut v, 0x0001_0000);
    write_u32(&mut v, 0x0000_0000);
    write_u32(&mut v, 0x3F); // dwFileFlagsMask
    write_u32(&mut v, 0);    // dwFileFlags
    write_u32(&mut v, 0x0004_0004); // dwFileOS (NT32/64)
    write_u32(&mut v, 0x0000_0001); // dwFileType (APP)
    write_u32(&mut v, 0);    // dwFileSubtype
    write_u32(&mut v, 0);
    write_u32(&mut v, 0);
    v
  }

  #[test]
  fn pe_version_reads_fixed_file_info_from_a_pe() {
    // Can't read a real file in a unit test, so exercise the pure pipeline on a
    // synthetic PE in a temp file.
    let blob = version1_0_0_0_blob();
    let pe = min_pe(&blob);
    let dir = std::env::temp_dir().join(format!("pv_test_{}.exe", std::process::id()));
    std::fs::write(&dir, &pe).unwrap();
    assert_eq!(pe_version(dir.to_str().unwrap()).as_deref(), Some("1.0.0.0"));
    let _ = std::fs::remove_file(&dir);
  }

  #[test]
  fn pe_version_is_none_for_non_pe() {
    let dir = std::env::temp_dir().join(format!("pv_nope_{}.bin", std::process::id()));
    std::fs::write(&dir, b"this is really not a portable executable").unwrap();
    assert_eq!(pe_version(dir.to_str().unwrap()), None);
    let _ = std::fs::remove_file(&dir);
  }

  #[test]
  fn fixed_file_version_formats_all_four_fields() {
    let ms = 0x000A_0003u32; // 10.3
    let ls = 0x0002_0001u32; // 2.1
    let mut blob = Vec::new();
    blob.extend_from_slice(&ms.to_le_bytes());
    blob.extend_from_slice(&ls.to_le_bytes());
    // prefix the signature a little into the buffer like a real VS_VERSION_INFO
    let mut full = vec![0u8; 8];
    full.extend_from_slice(&0xFEEF_04BDu32.to_le_bytes());
    full.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    full.extend_from_slice(&blob);
    assert_eq!(fixed_file_version(&full).as_deref(), Some("10.3.2.1"));
  }


}
