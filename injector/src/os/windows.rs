use std::ffi::CString;

// ── Simple injection via LoadLibraryA ────────────────────────────────────

/// Inject a DLL into a running Windows process using the classic
/// VirtualAllocEx + WriteProcessMemory + CreateRemoteThread approach.
pub fn inject_dll(process_id: u32, dll_path: &str) -> Result<(), Box<dyn std::error::Error>> {
    use windows::Win32::{
        Foundation::CloseHandle,
        System::{
            Diagnostics::Debug::WriteProcessMemory,
            LibraryLoader::{GetModuleHandleA, GetProcAddress},
            Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAllocEx},
            Threading::{CreateRemoteThread, LPTHREAD_START_ROUTINE, OpenProcess, PROCESS_ALL_ACCESS},
        },
    };
    use windows::core::s;

    unsafe {
        // Step 1: Open the target process
        let process_handle = match OpenProcess(PROCESS_ALL_ACCESS, false, process_id) {
            Ok(v) => v,
            Err(_) => return Err(obfstr::obfstring!("Failed to open target process.").into()),
        };

        // Step 2: Allocate memory in the target process
        let alloc_size = dll_path.len() + 1;
        let remote_mem = VirtualAllocEx(process_handle, None, alloc_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);

        if remote_mem.is_null() {
            CloseHandle(process_handle)?;
            return Err(obfstr::obfstring!("Failed to allocate memory in target process.").into());
        }

        // Step 3: Write DLL path into the allocated memory
        let dll_path_cstr = CString::new(dll_path).map_err(|_| obfstr::obfstring!("Invalid DLL path."))?;
        if WriteProcessMemory(process_handle, remote_mem, dll_path_cstr.as_ptr() as *const _, alloc_size, None).is_err() {
            CloseHandle(process_handle)?;
            return Err(obfstr::obfstring!("Failed to write DLL path into target process memory.").into());
        }

        // Step 4: Get the address of LoadLibraryA
        let kernel32 = match GetModuleHandleA(s!("kernel32.dll")) {
            Ok(v) => v,
            Err(_) => {
                CloseHandle(process_handle)?;
                return Err(obfstr::obfstring!("Failed to get handle of kernel32.dll.").into());
            }
        };

        let load_library = match GetProcAddress(kernel32, s!("LoadLibraryA")) {
            Some(v) => v,
            None => {
                CloseHandle(process_handle)?;
                return Err(obfstr::obfstring!("Failed to get address of LoadLibraryA.").into());
            }
        };

        // Step 5: Create a remote thread to execute LoadLibraryA
        let thread_handle = match CreateRemoteThread(
            process_handle,
            None,
            0,
            std::mem::transmute::<_, LPTHREAD_START_ROUTINE>(load_library),
            Some(remote_mem),
            0,
            None,
        ) {
            Ok(v) => v,
            Err(_) => {
                CloseHandle(process_handle)?;
                return Err(obfstr::obfstring!("Failed to create remote thread.").into());
            }
        };

        // Step 6: Cleanup
        CloseHandle(thread_handle)?;
        CloseHandle(process_handle)?;

        Ok(())
    }
}

// ── Manual mapping via PE parsing ────────────────────────────────────────

/// A PE image mapped into a target, before its entry point has run.
///
/// [`manual_map`] only needs the image resident and its `DllMain` called, but
/// the overlay path also has to find the image's exports afterwards, so the
/// base and the parse results it would otherwise have to redo are handed back.
pub(super) struct MappedImage {
    /// Remote address the image was mapped at.
    pub base: usize,
    /// One past the image's last byte (`base + SizeOfImage`).
    pub end: usize,
    /// The image's entry-point RVA, for a `DllMain` call.
    pub entry_rva: u32,
    /// Whether the image is PE32+ (64-bit).
    pub is_pe32plus: bool,
    /// File offset of the PE signature in the source bytes.
    pub pe_offset: usize,
}

/// Map a PE image into the target: headers, sections, relocations, imports.
///
/// Everything [`manual_map`] does short of running the entry point, split out
/// because the overlay cannot use `DllMain` -- [`manual_map_overlay`] calls an
/// exported entry instead -- yet needs the exact same mapping.
///
/// [`manual_map_overlay`]: super::windows_overlay::manual_map_overlay
pub(super) fn map_image(
    process_handle: windows::Win32::Foundation::HANDLE,
    library_bytes: &[u8],
) -> Result<MappedImage, Box<dyn std::error::Error>> {
    use windows::Win32::System::{
        Diagnostics::Debug::WriteProcessMemory,
        Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAllocEx},
    };

    // ── Parse PE ──
    let dos_magic = u16::from_ne_bytes(library_bytes[0..2].try_into().unwrap());
    if dos_magic != 0x5A4D {
        return Err(obfstr::obfstring!("Invalid DOS header (not MZ)").into());
    }

    let pe_offset = u32::from_ne_bytes(library_bytes[0x3C..0x40].try_into().unwrap()) as usize;

    // PE signature
    let pe_sig = u32::from_ne_bytes(library_bytes[pe_offset..pe_offset + 4].try_into().unwrap());
    if pe_sig != 0x00004550 { // "PE\0\0"
        return Err(obfstr::obfstring!("Invalid PE signature").into());
    }

    let coff_offset = pe_offset + 4;
    let optional_offset = coff_offset + 20;

    let num_sections = u16::from_ne_bytes(library_bytes[coff_offset + 2..coff_offset + 4].try_into().unwrap()) as usize;
    // `SizeOfOptionalHeader` lives in the COFF header at `coff_offset + 16`;
    // reading it from `optional_offset` instead picks up `AddressOfEntryPoint`
    // and walks the section table into whatever follows the headers.
    let opt_header_size = u16::from_ne_bytes(library_bytes[coff_offset + 16..coff_offset + 18].try_into().unwrap()) as usize;

    let is_pe32plus = u16::from_ne_bytes(library_bytes[optional_offset..optional_offset + 2].try_into().unwrap()) == 0x20B;

    let (image_base, section_offset, size_of_image, entry_rva) = if is_pe32plus {
        let base = u64::from_ne_bytes(library_bytes[optional_offset + 24..optional_offset + 32].try_into().unwrap());
        let soi = u32::from_ne_bytes(library_bytes[optional_offset + 56..optional_offset + 60].try_into().unwrap());
        let entry = u32::from_ne_bytes(library_bytes[optional_offset + 16..optional_offset + 20].try_into().unwrap());
        (base, optional_offset + opt_header_size, soi as usize, entry)
    } else {
        let base = u32::from_ne_bytes(library_bytes[optional_offset + 28..optional_offset + 32].try_into().unwrap()) as u64;
        let soi = u32::from_ne_bytes(library_bytes[optional_offset + 52..optional_offset + 56].try_into().unwrap());
        let entry = u32::from_ne_bytes(library_bytes[optional_offset + 16..optional_offset + 20].try_into().unwrap());
        (base, optional_offset + opt_header_size, soi as usize, entry)
    };

    // ── Allocate memory in target ──
    let remote_base = unsafe {
        VirtualAllocEx(
            process_handle,
            None,
            size_of_image,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_READWRITE,
        )
    };
    if remote_base.is_null() {
        return Err(obfstr::obfstring!("Failed to allocate memory in target").into());
    }

    let relocation_delta = remote_base as u64 - image_base;

    // ── Write headers ──
    let header_size = optional_offset + opt_header_size + num_sections * 40;
    let headers = &library_bytes[..header_size.min(library_bytes.len())];
    unsafe {
        WriteProcessMemory(process_handle, remote_base, headers.as_ptr() as *const _, headers.len(), None)
    }.map_err(|_| obfstr::obfstring!("Failed to write PE headers"))?;

    // ── Write sections ──
    // Collected so the protection pass below can honour each section's own
    // execute/write flags instead of leaving the whole image writable (which
    // would also mean non-executable).
    let mut sections: Vec<(usize, usize, u32)> = Vec::with_capacity(num_sections);
    for i in 0..num_sections {
        let section_start = section_offset + i * 40;
        if section_start + 40 > library_bytes.len() {
            break;
        }

        let virtual_size = u32::from_ne_bytes(library_bytes[section_start + 8..section_start + 12].try_into().unwrap()) as usize;
        let raw_data_size = u32::from_ne_bytes(library_bytes[section_start + 16..section_start + 20].try_into().unwrap()) as usize;
        let raw_data_offset = u32::from_ne_bytes(library_bytes[section_start + 20..section_start + 24].try_into().unwrap()) as usize;
        let virtual_addr = u32::from_ne_bytes(library_bytes[section_start + 12..section_start + 16].try_into().unwrap()) as usize;
        let characteristics = u32::from_ne_bytes(library_bytes[section_start + 36..section_start + 40].try_into().unwrap());

        sections.push((virtual_addr, virtual_size, characteristics));

        let copy_size = raw_data_size.min(virtual_size);
        if copy_size == 0 || raw_data_offset + copy_size > library_bytes.len() {
            continue;
        }

        let section_data = &library_bytes[raw_data_offset..raw_data_offset + copy_size];
        let remote_addr = (remote_base as usize) + virtual_addr;

        unsafe {
            WriteProcessMemory(
                process_handle,
                remote_addr as *mut _,
                section_data.as_ptr() as *const _,
                copy_size,
                None,
            )
        }.map_err(|_| format!("Failed to write section {i}: va={virtual_addr:#x} copy={copy_size:#x} raw_off={raw_data_offset:#x} raw_size={raw_data_size:#x} vsize={virtual_size:#x} size_of_image={size_of_image:#x} base={:#x} last_error={}", remote_base as usize, std::io::Error::last_os_error()))?;
    }

    // ── Process relocations ──
    process_pe_relocations(
        process_handle,
        library_bytes,
        pe_offset,
        is_pe32plus,
        image_base,
        remote_base as u64,
        relocation_delta,
    )?;

    // ── Resolve imports (IAT) ──
    resolve_imports(
        process_handle,
        library_bytes,
        pe_offset,
        is_pe32plus,
        remote_base as usize,
    )?;

    // ── TLS directory ──
    // Publish the index before the protection pass so the slot (in `.data`) is
    // still writable.  The callbacks are collected here but run below, once the
    // image's code is executable.
    let tls_callbacks = publish_tls_index(
        process_handle,
        library_bytes,
        pe_offset,
        is_pe32plus,
        image_base,
        remote_base as u64,
    )?;

    // ── Apply section protections ──
    // The image was written through `PAGE_READWRITE`, so code is not yet
    // executable.  Apply each section's real characteristics now that the
    // loader-time writes (relocations, imports) are done, so the entry point
    // runs under DEP / NX.
    protect_image_sections(process_handle, remote_base as usize, header_size, size_of_image, &sections)?;

    // ── TLS callbacks ──
    // Only runnable now that `.text` is executable.
    invoke_tls_callbacks(process_handle, remote_base as u64, &tls_callbacks, is_pe32plus);

    Ok(MappedImage {
        base: remote_base as usize,
        end: remote_base as usize + size_of_image,
        entry_rva,
        is_pe32plus,
        pe_offset,
    })
}

/// Apply each PE section's memory protection to an image mapped `PAGE_READWRITE`.
///
/// The image is allocated writable so the loader can write headers, sections,
/// relocations and the IAT.  Without this pass the entry point would sit in
/// non-executable memory and fault under DEP / NX.
///
/// `sections` holds `(virtual_address, virtual_size, characteristics)` for each
/// section, as parsed during mapping.
fn protect_image_sections(
    process_handle: windows::Win32::Foundation::HANDLE,
    remote_base: usize,
    header_size: usize,
    size_of_image: usize,
    sections: &[(usize, usize, u32)],
) -> Result<(), Box<dyn std::error::Error>> {
    use windows::Win32::System::Memory::{
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READONLY, PAGE_READWRITE, PAGE_PROTECTION_FLAGS,
        VirtualProtectEx,
    };

    // Section characteristics: IMAGE_SCN_MEM_EXECUTE / IMAGE_SCN_MEM_WRITE.
    const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    const IMAGE_SCN_MEM_WRITE: u32 = 0x8000_0000;

    // Headers are metadata only: read-only once written.
    let header_len = header_size.min(size_of_image);
    if header_len > 0 {
        let mut old = PAGE_PROTECTION_FLAGS(0);
        unsafe { VirtualProtectEx(process_handle, remote_base as *const _, header_len, PAGE_READONLY, &mut old) }
            .map_err(|_| obfstr::obfstring!("Failed to protect PE headers"))?;
    }

    for &(virtual_addr, virtual_size, characteristics) in sections {
        if virtual_size == 0 || virtual_addr >= size_of_image {
            continue;
        }
        // Clamp the range to the allocation: the last section's virtual size
        // can round past SizeOfImage, and VirtualProtectEx rejects an overrun.
        let size = virtual_size.min(size_of_image - virtual_addr);

        let exec = characteristics & IMAGE_SCN_MEM_EXECUTE != 0;
        let write = characteristics & IMAGE_SCN_MEM_WRITE != 0;
        let protect = match (exec, write) {
            (true, true) => PAGE_EXECUTE_READWRITE,
            (true, false) => PAGE_EXECUTE_READ,
            (false, true) => PAGE_READWRITE,
            (false, false) => PAGE_READONLY,
        };

        let mut old = PAGE_PROTECTION_FLAGS(0);
        unsafe {
            VirtualProtectEx(process_handle, (remote_base + virtual_addr) as *const _, size, protect, &mut old)
        }
        .map_err(|_| obfstr::obfstring!("Failed to protect PE section"))?;
    }

    Ok(())
}

/// Manually map a DLL into a running Windows process.
///
/// Parses PE headers, maps sections, processes relocations,
/// resolves imports, and calls DllMain.
pub fn manual_map(process_id: u32, library_bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    use windows::Win32::{
        Foundation::CloseHandle,
        System::{
            Diagnostics::Debug::WriteProcessMemory,
            Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAllocEx},
            Threading::{CreateRemoteThread, LPTHREAD_START_ROUTINE, OpenProcess, PROCESS_ALL_ACCESS},
        },
    };

    // ── Open target process ──
    let process_handle = unsafe {
        OpenProcess(PROCESS_ALL_ACCESS, false, process_id)
    }.map_err(|_| obfstr::obfstring!("Failed to open target process"))?;

    // ── Map the image ──
    let mapped = map_image(process_handle, library_bytes)?;
    let remote_base = mapped.base as *mut std::ffi::c_void;
    let entry_rva = mapped.entry_rva;
    let is_pe32plus = mapped.is_pe32plus;

    // ── Create remote thread at entry point ──
    let entry_addr = (remote_base as u64) + entry_rva as u64;

    // Write a shellcode: push 0 (DLL_PROCESS_ATTACH), call entry_point, ret
    // For DllMain: call DllMain(hModule, DLL_PROCESS_ATTACH, lpReserved)
    let shellcode: Vec<u8> = if is_pe32plus {
        vec![
            0x48, 0x83, 0xEC, 0x28,             // sub rsp, 0x28 (shadow space)
            0x48, 0xB9,                          // mov rcx, <remote_base> (hModule)
        ].into_iter()
        .chain((remote_base as u64).to_ne_bytes().to_vec())
        .chain(vec![
            0xBA, 0x01, 0x00, 0x00, 0x00,       // mov edx, 1 (DLL_PROCESS_ATTACH)
            0x49, 0xB8, 0x00, 0x00, 0x00, 0x00,  // mov r8, 0 (lpReserved)
                            0x00, 0x00, 0x00, 0x00,
            0x48, 0xB8,                          // mov rax, <entry_addr>
        ].into_iter())
        .chain(entry_addr.to_ne_bytes().to_vec())
        .chain(vec![
            0xFF, 0xD0,                          // call rax
            0x48, 0x83, 0xC4, 0x28,             // add rsp, 0x28
            0xC3,                                // ret
        ])
        .collect()
    } else {
        // 32-bit: push args and call
        vec![
            0x68, 0x00, 0x00, 0x00, 0x00,       // push 0 (lpReserved)
            0x68, 0x01, 0x00, 0x00, 0x00,       // push 1 (DLL_PROCESS_ATTACH)
            0x68,                                // push <remote_base> (hModule)
        ].into_iter()
        .chain((remote_base as u32).to_ne_bytes().to_vec())
        .chain(vec![
            0xB8,                                // mov eax, <entry_addr>
        ].into_iter())
        .chain(entry_addr.to_ne_bytes()[..4].to_vec())
        .chain(vec![
            0xFF, 0xD0,                          // call eax
            0x83, 0xC4, 0x0C,                   // add esp, 0x0C
            0xC3,                                // ret
        ])
        .collect()
    };

    let sc_size = shellcode.len();
    let sc_mem = unsafe {
        // Executable: `CreateRemoteThread` runs the shellcode directly.
        VirtualAllocEx(process_handle, None, sc_size, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE)
    };
    if sc_mem.is_null() {
        unsafe { CloseHandle(process_handle); }
        return Err(obfstr::obfstring!("Failed to allocate shellcode memory").into());
    }

    unsafe {
        WriteProcessMemory(process_handle, sc_mem, shellcode.as_ptr() as *const _, sc_size, None)
    }.map_err(|_| obfstr::obfstring!("Failed to write shellcode"))?;

    let thread_handle = unsafe {
        CreateRemoteThread(
            process_handle,
            None,
            0,
            std::mem::transmute::<_, LPTHREAD_START_ROUTINE>(sc_mem),
            None,
            0,
            None,
        )
    }.map_err(|_| obfstr::obfstring!("Failed to create remote thread"))?;

    unsafe { CloseHandle(thread_handle); }
    unsafe { CloseHandle(process_handle); }

    Ok(())
}

// ── PE relocation processing ─────────────────────────────────────────────

fn process_pe_relocations(
    process_handle: windows::Win32::Foundation::HANDLE,
    library_bytes: &[u8],
    pe_offset: usize,
    is_pe32plus: bool,
    _original_base: u64,
    remote_base: u64,
    delta: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    use windows::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    if delta == 0 {
        return Ok(()); // No relocations needed
    }

    let optional_offset = pe_offset + 24;

    // Get relocation directory RVA and size.  `DataDirectory[5]` (Base
    // Relocation) sits at `optional + 112 + 5*8` on PE32+ and `+96 + 40` on
    // PE32.
    let reloc_rva = if is_pe32plus {
        u32::from_ne_bytes(library_bytes[optional_offset + 152..optional_offset + 156].try_into().unwrap())
    } else {
        u32::from_ne_bytes(library_bytes[optional_offset + 136..optional_offset + 140].try_into().unwrap())
    };
    let reloc_size = if is_pe32plus {
        u32::from_ne_bytes(library_bytes[optional_offset + 156..optional_offset + 160].try_into().unwrap())
    } else {
        u32::from_ne_bytes(library_bytes[optional_offset + 140..optional_offset + 144].try_into().unwrap())
    };

    if reloc_rva == 0 || reloc_size == 0 {
        return Ok(());
    }

    // Find the section containing the relocation data
    let reloc_file_offset = rva_to_file_offset(library_bytes, pe_offset, reloc_rva)?;
    if reloc_file_offset + reloc_size as usize > library_bytes.len() {
        return Ok(()); // Can't process, but don't fail
    }

    let mut offset = reloc_file_offset;
    let reloc_end = reloc_file_offset + reloc_size as usize;

    while offset + 8 <= reloc_end {
        let block_rva = u32::from_ne_bytes(library_bytes[offset..offset + 4].try_into().unwrap());
        let block_size = u32::from_ne_bytes(library_bytes[offset + 4..offset + 8].try_into().unwrap()) as usize;

        if block_size < 8 || offset + block_size > reloc_end {
            break;
        }

        let num_entries = (block_size - 8) / 2;
        for i in 0..num_entries {
            let entry_offset = offset + 8 + i * 2;
            if entry_offset + 2 > reloc_end {
                break;
            }

            let entry = u16::from_ne_bytes(library_bytes[entry_offset..entry_offset + 2].try_into().unwrap());
            let reloc_type = entry >> 12;
            let reloc_offset = (entry & 0x0FFF) as u64;

            let patch_rva = block_rva as u64 + reloc_offset;

            const IMAGE_REL_BASED_HIGHLOW: u16 = 3;
            const IMAGE_REL_BASED_DIR64: u16 = 10;

            match reloc_type {
                IMAGE_REL_BASED_DIR64 if is_pe32plus => {
                    // Patch the 64-bit value in place, reading the current value
                    // back from the target.  Reading from the mapping rather than
                    // the file makes this work for zero-filled sections too,
                    // which have no file bytes at all.
                    let remote_addr = remote_base as usize + patch_rva as usize;
                    let mut buf = [0u8; 8];
                    if read_remote_exact(process_handle, remote_addr, &mut buf).is_ok() {
                        let patched = u64::from_ne_bytes(buf).wrapping_add(delta);
                        unsafe {
                            WriteProcessMemory(
                                process_handle,
                                remote_addr as *mut _,
                                &patched as *const u64 as *const _,
                                std::mem::size_of::<u64>(),
                                None,
                            )
                        }.map_err(|_| obfstr::obfstring!("Failed to write relocation (DIR64)"))?;
                    }
                }
                IMAGE_REL_BASED_HIGHLOW => {
                    // As above, for the 32-bit value.
                    let remote_addr = remote_base as usize + patch_rva as usize;
                    let mut buf = [0u8; 4];
                    if read_remote_exact(process_handle, remote_addr, &mut buf).is_ok() {
                        let patched = u32::from_ne_bytes(buf).wrapping_add(delta as u32);
                        unsafe {
                            WriteProcessMemory(
                                process_handle,
                                remote_addr as *mut _,
                                &patched as *const u32 as *const _,
                                std::mem::size_of::<u32>(),
                                None,
                            )
                        }.map_err(|_| obfstr::obfstring!("Failed to write relocation (HIGHLOW)"))?;
                    }
                }
                0 => {} // IMAGE_REL_BASED_ABSOLUTE (padding)
                _ => {}
            }
        }

        offset += block_size;
    }

    Ok(())
}

// ── PE import resolution ─────────────────────────────────────────────────

fn resolve_imports(
    process_handle: windows::Win32::Foundation::HANDLE,
    library_bytes: &[u8],
    pe_offset: usize,
    is_pe32plus: bool,
    remote_base: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let optional_offset = pe_offset + 24;

    // Get import directory RVA and size.  `DataDirectory[1]` (Import) sits at
    // `optional + 112 + 8` on PE32+; the old `+128` read index 2 (Resource).
    let (import_rva, import_size) = if is_pe32plus {
        (
            u32::from_ne_bytes(library_bytes[optional_offset + 120..optional_offset + 124].try_into().unwrap()),
            u32::from_ne_bytes(library_bytes[optional_offset + 124..optional_offset + 128].try_into().unwrap()),
        )
    } else {
        (
            u32::from_ne_bytes(library_bytes[optional_offset + 104..optional_offset + 108].try_into().unwrap()),
            u32::from_ne_bytes(library_bytes[optional_offset + 108..optional_offset + 112].try_into().unwrap()),
        )
    };

    if import_rva == 0 || import_size == 0 {
        return Ok(()); // No imports
    }

    let import_file_offset = rva_to_file_offset(library_bytes, pe_offset, import_rva)?;
    if import_file_offset + import_size as usize > library_bytes.len() {
        return Ok(());
    }

    // Each import descriptor is 20 bytes:
    //   OriginalFirstThunk (4), TimeDateStamp (4), ForwarderChain (4), Name (4), FirstThunk (4)
    let mut desc_offset = import_file_offset;
    let mut resolved_count: usize = 0;

    loop {
        if desc_offset + 20 > library_bytes.len() {
            break;
        }

        let oft_rva = u32::from_ne_bytes(library_bytes[desc_offset..desc_offset + 4].try_into().unwrap());
        let name_rva = u32::from_ne_bytes(library_bytes[desc_offset + 12..desc_offset + 16].try_into().unwrap());
        let iat_rva = u32::from_ne_bytes(library_bytes[desc_offset + 16..desc_offset + 20].try_into().unwrap());

        // Null descriptor = end of import table
        if name_rva == 0 && iat_rva == 0 {
            break;
        }

        // Get the DLL name
        let name_file = rva_to_file_offset(library_bytes, pe_offset, name_rva)?;
        let dll_name = read_cstring(library_bytes, name_file)?;

        // Load the DLL in the remote process via CreateRemoteThread + LoadLibraryA
        let remote_dll_base = remote_load_library(process_handle, &dll_name, is_pe32plus)?;
        if remote_dll_base == 0 {
            desc_offset += 20;
            continue;
        }

        // Walk the IAT / OriginalFirstThunk (bound imports use OriginalFirstThunk)
        let thunk_rva = if oft_rva != 0 { oft_rva } else { iat_rva };
        let thunk_file = rva_to_file_offset(library_bytes, pe_offset, thunk_rva)?;

        let mut iat_slot_rva = iat_rva;
        let mut thunk_offset = thunk_file;

        let pointer_size: usize = if is_pe32plus { 8 } else { 4 };

        loop {
            if thunk_offset + pointer_size > library_bytes.len() {
                break;
            }

            let thunk_value: u64 = if is_pe32plus {
                u64::from_ne_bytes(library_bytes[thunk_offset..thunk_offset + 8].try_into().unwrap())
            } else {
                u32::from_ne_bytes(library_bytes[thunk_offset..thunk_offset + 4].try_into().unwrap()) as u64
            };

            // Null terminator
            if thunk_value == 0 {
                break;
            }

            // Check if this is an ordinal import (high bit set)
            let is_ordinal = if is_pe32plus {
                thunk_value & 0x8000_0000_0000_0000 != 0
            } else {
                thunk_value & 0x8000_0000 != 0
            };

            if is_ordinal {
                let ordinal = thunk_value & 0xFFFF;
                let remote_func = remote_get_proc_by_ordinal(process_handle, remote_dll_base, ordinal as u16)?;
                if remote_func != 0 {
                    let remote_addr = remote_base + iat_slot_rva as usize;
                    unsafe {
                        windows::Win32::System::Diagnostics::Debug::WriteProcessMemory(
                            process_handle,
                            remote_addr as *mut _,
                            &remote_func as *const usize as *const _,
                            pointer_size,
                            None,
                        )
                    }.map_err(|_| format!("Failed to write IAT slot (ordinal {})", ordinal))?;
                    resolved_count += 1;
                }
            } else {
                // Import by name: thunk_value is an RVA to an IMAGE_IMPORT_BY_NAME struct
                let hint_name_rva = thunk_value as u32;
                let hint_name_file = rva_to_file_offset(library_bytes, pe_offset, hint_name_rva)?;
                if hint_name_file + 2 < library_bytes.len() {
                    let func_name = read_cstring(library_bytes, hint_name_file + 2)?;

                    let remote_func = remote_get_proc_by_name(process_handle, remote_dll_base, &func_name)?;
                    if remote_func != 0 {
                        let remote_addr = remote_base + iat_slot_rva as usize;
                        unsafe {
                            windows::Win32::System::Diagnostics::Debug::WriteProcessMemory(
                                process_handle,
                                remote_addr as *mut _,
                                &remote_func as *const usize as *const _,
                                pointer_size,
                                None,
                            )
                        }.map_err(|_| format!("Failed to write IAT slot ({}!{})", dll_name, func_name))?;
                        resolved_count += 1;
                    }
                }
            }

            thunk_offset += pointer_size;
            iat_slot_rva += pointer_size as u32;
        }

        desc_offset += 20;
    }

    let _ = resolved_count;
    Ok(())
}

/// Read a null-terminated C string from a byte slice starting at `offset`.
pub(super) fn read_cstring(data: &[u8], offset: usize) -> Result<String, Box<dyn std::error::Error>> {
    if offset >= data.len() {
        return Err(obfstr::obfstring!("Offset out of bounds").into());
    }
    let end = data[offset..].iter().position(|&b| b == 0).unwrap_or(data.len() - offset);
    Ok(String::from_utf8_lossy(&data[offset..offset + end]).to_string())
}

/// Load a DLL in the remote process by calling LoadLibraryA via CreateRemoteThread.
///
/// The returned module base is fetched from a small remote result buffer, not
/// from `GetExitCodeThread`: that API reports a 32-bit `DWORD`, which silently
/// truncates an x64 `HMODULE` sitting above 4 GiB.
fn remote_load_library(
    process_handle: windows::Win32::Foundation::HANDLE,
    dll_name: &str,
    is_pe32plus: bool,
) -> Result<usize, Box<dyn std::error::Error>> {
    use windows::Win32::{
        System::{
            Diagnostics::Debug::WriteProcessMemory,
            LibraryLoader::{GetModuleHandleA, GetProcAddress},
            Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAllocEx, VirtualFreeEx},
        },
    };
    use windows::core::s;
    use std::ffi::CString;

    unsafe {
        let kernel32 = GetModuleHandleA(s!("kernel32.dll"))
            .map_err(|_| obfstr::obfstring!("Failed to get kernel32"))?;
        let load_library_a = GetProcAddress(kernel32, s!("LoadLibraryA"))
            .ok_or_else(|| -> Box<dyn std::error::Error> { obfstr::obfstring!("Failed to get LoadLibraryA").into() })?;

        // Write the DLL name string into the target, then let `remote_call` run
        // LoadLibraryA(name) and hand back the pointer-sized HMODULE.
        let c_name = CString::new(dll_name)?;
        let name_size = c_name.as_bytes_with_nul().len();
        let remote_mem = VirtualAllocEx(process_handle, None, name_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if remote_mem.is_null() {
            return Err(obfstr::obfstring!("VirtualAllocEx failed for import DLL name").into());
        }
        let name_addr = remote_mem as u64;

        if let Err(e) = WriteProcessMemory(process_handle, remote_mem, c_name.as_ptr() as *const _, name_size, None) {
            VirtualFreeEx(process_handle, remote_mem, 0, MEM_RELEASE).ok();
            return Err(format!("WriteProcessMemory for DLL name failed: {e}").into());
        }

        let result = remote_call(process_handle, load_library_a as u64, &[name_addr], is_pe32plus);
        VirtualFreeEx(process_handle, remote_mem, 0, MEM_RELEASE).ok();
        result.map(|base| base as usize)
    }
}

/// Call a function in the remote process and return its pointer-sized result.
///
/// Builds a tiny stub that loads up to four pointer-sized arguments into the
/// target's calling convention, calls `func`, and stores the return value in a
/// remote buffer the injector reads back.  Reading a buffer rather than
/// `GetExitCodeThread` is deliberate: the latter is a 32-bit `DWORD` and would
/// truncate any x64 result above 4 GiB.  Every current caller uses a `WINAPI`
/// (stdcall) callee, so the stub does not restore the stack.
fn remote_call(
    process_handle: windows::Win32::Foundation::HANDLE,
    func: u64,
    args: &[u64],
    is_pe32plus: bool,
) -> Result<u64, Box<dyn std::error::Error>> {
    use windows::Win32::{
        Foundation::CloseHandle,
        System::{
            Diagnostics::Debug::{ReadProcessMemory, WriteProcessMemory},
            Memory::{
                MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_READWRITE, VirtualAllocEx,
                VirtualFreeEx,
            },
            Threading::{CreateRemoteThread, LPTHREAD_START_ROUTINE, WaitForSingleObject},
        },
    };

    unsafe {
        let result_ptr = VirtualAllocEx(process_handle, None, 8, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if result_ptr.is_null() {
            return Err(obfstr::obfstring!("VirtualAllocEx failed for call result").into());
        }
        let result_addr = result_ptr as u64;

        let code: Vec<u8> = if is_pe32plus {
            let mut c = vec![0x48, 0x83, 0xEC, 0x28]; // sub rsp, 0x28 (shadow space)
            for (i, arg) in args.iter().take(4).enumerate() {
                // mov rcx/rdx/r8/r9, <arg>
                let prefix: [u8; 2] = match i {
                    0 => [0x48, 0xB9],
                    1 => [0x48, 0xBA],
                    2 => [0x49, 0xB8],
                    _ => [0x49, 0xB9],
                };
                c.extend_from_slice(&prefix);
                c.extend_from_slice(&arg.to_ne_bytes());
            }
            c.extend_from_slice(&[0x48, 0xB8]); // mov rax, <func>
            c.extend_from_slice(&func.to_ne_bytes());
            c.extend_from_slice(&[0xFF, 0xD0]); // call rax
            c.extend_from_slice(&[0x48, 0xA3]); // mov [<result>], rax
            c.extend_from_slice(&result_addr.to_ne_bytes());
            c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x28, 0xC3]); // add rsp, 0x28; ret
            c
        } else {
            let mut c = Vec::new();
            for arg in args.iter().take(4).rev() {
                c.push(0x68); // push imm32
                c.extend_from_slice(&(*arg as u32).to_ne_bytes());
            }
            c.push(0xB8); // mov eax, <func>
            c.extend_from_slice(&(func as u32).to_ne_bytes());
            c.extend_from_slice(&[0xFF, 0xD0]); // call eax
            c.push(0xA3); // mov [<result>], eax
            c.extend_from_slice(&(result_addr as u32).to_ne_bytes());
            c.push(0xC3); // ret
            c
        };

        let code_mem = VirtualAllocEx(process_handle, None, code.len(), MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
        if code_mem.is_null() {
            VirtualFreeEx(process_handle, result_ptr, 0, MEM_RELEASE).ok();
            return Err(obfstr::obfstring!("VirtualAllocEx failed for call stub").into());
        }
        if let Err(e) = WriteProcessMemory(process_handle, code_mem, code.as_ptr() as *const _, code.len(), None) {
            VirtualFreeEx(process_handle, code_mem, 0, MEM_RELEASE).ok();
            VirtualFreeEx(process_handle, result_ptr, 0, MEM_RELEASE).ok();
            return Err(format!("WriteProcessMemory for call stub failed: {e}").into());
        }

        let thread_handle = CreateRemoteThread(
            process_handle,
            None,
            0,
            std::mem::transmute::<_, LPTHREAD_START_ROUTINE>(code_mem),
            None,
            0,
            None,
        ).map_err(|_| obfstr::obfstring!("CreateRemoteThread for call failed"))?;

        WaitForSingleObject(thread_handle, 5000);
        CloseHandle(thread_handle).ok();

        let mut raw = [0u8; 8];
        let got = ReadProcessMemory(process_handle, result_ptr, raw.as_mut_ptr() as *mut _, raw.len(), None).is_ok();

        VirtualFreeEx(process_handle, code_mem, 0, MEM_RELEASE).ok();
        VirtualFreeEx(process_handle, result_ptr, 0, MEM_RELEASE).ok();

        if !got {
            return Err(obfstr::obfstring!("ReadProcessMemory for call result failed").into());
        }
        Ok(if is_pe32plus {
            u64::from_ne_bytes(raw)
        } else {
            u32::from_ne_bytes(raw[..4].try_into().unwrap()) as u64
        })
    }
}

/// Resolve an export of `kernel32.dll` by name.
///
/// kernel32 is mapped at the same base in every process for the life of a boot,
/// so an address resolved here is valid in the target too.
fn kernel32_export(name: &str) -> Result<u64, Box<dyn std::error::Error>> {
    use windows::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows::core::{s, PCSTR};

    unsafe {
        let kernel32 = GetModuleHandleA(s!("kernel32.dll"))
            .map_err(|_| obfstr::obfstring!("Failed to get kernel32"))?;
        let name = CString::new(name)?;
        GetProcAddress(kernel32, PCSTR::from_raw(name.as_ptr() as *const u8))
            .map(|f| f as u64)
            .ok_or_else(|| -> Box<dyn std::error::Error> { obfstr::obfstring!("Failed to get kernel32 export").into() })
    }
}

/// Publish the image's TLS index so `thread_local!` works in the target, and
/// hand back the image's TLS callbacks for the caller to run later.
///
/// A hand-mapped image is not registered with the loader, so `_tls_index` -- the
/// `DWORD` the directory's `AddressOfIndex` points at -- stays zero.  Zero is a
/// real index (the CRT usually owns it), so a thread-local in the image would
/// read and write another module's slot.  Allocate a fresh index in the target
/// and write it to the slot.  The template data (`StartAddressOfRawData`) is not
/// copied: Rust's `thread_local!` initialises lazily, and the loader hands each
/// new thread a zeroed slot, which is what a raw template of zeros yields.
///
/// The callbacks are *not* run here.  This runs before
/// [`protect_image_sections`], when the image is still `PAGE_READWRITE` and
/// therefore not executable; a callback is image code, so calling it now would
/// fault on execute.  The caller runs the returned addresses once protections
/// are applied.
fn publish_tls_index(
    process_handle: windows::Win32::Foundation::HANDLE,
    library_bytes: &[u8],
    pe_offset: usize,
    is_pe32plus: bool,
    image_base: u64,
    remote_base: u64,
) -> Result<Vec<u64>, Box<dyn std::error::Error>> {
    let optional_offset = pe_offset + 24;

    // `DataDirectory[9]` (TLS) is `optional + 112 + 9*8` on PE32+ and
    // `optional + 96 + 9*8` on PE32.
    let tls_rva = if is_pe32plus {
        u32::from_ne_bytes(library_bytes[optional_offset + 184..optional_offset + 188].try_into().unwrap())
    } else {
        u32::from_ne_bytes(library_bytes[optional_offset + 168..optional_offset + 172].try_into().unwrap())
    };
    if tls_rva == 0 {
        return Ok(Vec::new()); // No TLS directory.
    }

    let tls_file = rva_to_file_offset(library_bytes, pe_offset, tls_rva)?;

    // `IMAGE_TLS_DIRECTORY`: raw data, index slot, callbacks.  Only the index
    // address and the callback array matter to a hand mapper.
    let (index_va, callbacks_va) = if is_pe32plus {
        (
            u64::from_ne_bytes(library_bytes[tls_file + 16..tls_file + 24].try_into().unwrap()),
            u64::from_ne_bytes(library_bytes[tls_file + 24..tls_file + 32].try_into().unwrap()),
        )
    } else {
        (
            u32::from_ne_bytes(library_bytes[tls_file + 8..tls_file + 12].try_into().unwrap()) as u64,
            u32::from_ne_bytes(library_bytes[tls_file + 12..tls_file + 16].try_into().unwrap()) as u64,
        )
    };
    if index_va == 0 {
        return Ok(Vec::new());
    }

    // Reserve an index in the target and publish it where thread-local access
    // expects it.
    let tls_alloc = kernel32_export("TlsAlloc")?;
    let index = remote_call(process_handle, tls_alloc, &[], is_pe32plus)?;
    if index == u64::from(u32::MAX) {
        return Err(obfstr::obfstring!("TlsAlloc failed in target").into());
    }

    let index_slot_rva = index_va - image_base;
    let index_bytes = (index as u32).to_ne_bytes();
    unsafe {
        windows::Win32::System::Diagnostics::Debug::WriteProcessMemory(
            process_handle,
            (remote_base + index_slot_rva) as *mut _,
            index_bytes.as_ptr() as *const _,
            4,
            None,
        )
    }
    .map_err(|_| -> Box<dyn std::error::Error> { obfstr::obfstring!("Failed to publish TLS index").into() })?;

    // Translate the file's preferred-base callback addresses to the mapping.
    let mut callbacks = Vec::new();
    if callbacks_va != 0 {
        let cb_rva = callbacks_va - image_base;
        if let Ok(cb_file) = rva_to_file_offset(library_bytes, pe_offset, cb_rva as u32) {
            let step = if is_pe32plus { 8 } else { 4 };
            let mut off = cb_file;
            loop {
                if off + step > library_bytes.len() {
                    break;
                }
                let cb_va = if is_pe32plus {
                    u64::from_ne_bytes(library_bytes[off..off + 8].try_into().unwrap())
                } else {
                    u32::from_ne_bytes(library_bytes[off..off + 4].try_into().unwrap()) as u64
                };
                if cb_va == 0 {
                    break;
                }
                callbacks.push(remote_base + (cb_va - image_base));
                off += step;
            }
        }
    }

    Ok(callbacks)
}

/// Run the image's TLS callbacks with `DLL_PROCESS_ATTACH`, as the loader would.
///
/// Best effort: a callback that will not run must not fail the whole mapping,
/// because the overlay's drawing path avoids `thread_local!` and only needs the
/// index.  Call this only after [`protect_image_sections`], so the callbacks'
/// code is executable.
fn invoke_tls_callbacks(
    process_handle: windows::Win32::Foundation::HANDLE,
    remote_base: u64,
    callbacks: &[u64],
    is_pe32plus: bool,
) {
    // `DLL_PROCESS_ATTACH` is 1; the reserved argument is documented as null.
    const DLL_PROCESS_ATTACH: u64 = 1;
    for &callback in callbacks {
        let _ = remote_call(process_handle, callback, &[remote_base, DLL_PROCESS_ATTACH, 0], is_pe32plus);
    }
}

/// Read a NUL-terminated string from the target, at most `max` bytes.
///
/// Tries one block read first; falls back to reading byte by byte when the
/// string abuts the end of a mapped page, which is the only case a block read
/// fails on text that is actually there.
pub(super) fn remote_read_cstring(
    process_handle: windows::Win32::Foundation::HANDLE,
    addr: usize,
    max: usize,
) -> Result<String, Box<dyn std::error::Error>> {
    use windows::Win32::System::Diagnostics::Debug::ReadProcessMemory;

    let mut buf = vec![0u8; max];
    // SAFETY: `process_handle` is the open target and `buf` is a live, sized
    // slice; a read that spans an unmapped page fails and is retried below.
    if unsafe {
        ReadProcessMemory(process_handle, addr as *const _, buf.as_mut_ptr() as *mut _, buf.len(), None)
    }.is_ok() {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        return Ok(String::from_utf8_lossy(&buf[..end]).to_string());
    }

    let mut bytes = Vec::new();
    for offset in 0..max {
        let mut byte = [0u8; 1];
        // SAFETY: as above, one byte at a time.
        let read = unsafe {
            ReadProcessMemory(process_handle, (addr + offset) as *const _, byte.as_mut_ptr() as *mut _, 1, None)
        };
        if read.is_err() || byte[0] == 0 {
            break;
        }
        bytes.push(byte[0]);
    }
    Ok(String::from_utf8_lossy(&bytes).to_string())
}

/// Get a function address in the remote process by calling GetProcAddress via CreateRemoteThread.
pub(super) fn remote_get_proc_by_name(
    process_handle: windows::Win32::Foundation::HANDLE,
    remote_module_base: usize,
    func_name: &str,
) -> Result<usize, Box<dyn std::error::Error>> {
    remote_get_proc_by_name_depth(process_handle, remote_module_base, func_name, 0)
}

/// [`remote_get_proc_by_name`] with a forwarder-chain depth, so a malformed
/// export table cannot recurse forever.
fn remote_get_proc_by_name_depth(
    process_handle: windows::Win32::Foundation::HANDLE,
    remote_module_base: usize,
    func_name: &str,
    depth: u32,
) -> Result<usize, Box<dyn std::error::Error>> {
    use windows::Win32::System::Diagnostics::Debug::ReadProcessMemory;

    unsafe {
        // Resolve by parsing the remote module's own PE export table rather than
        // calling `GetProcAddress` in the target: the target's loader knows
        // nothing about a manually mapped image, so the module base is the only
        // reliable handle we have on the loaded DLL.
        let mut remote_buf = vec![0u8; 4096];
        ReadProcessMemory(
            process_handle,
            remote_module_base as *const _,
            remote_buf.as_mut_ptr() as *mut _,
            remote_buf.len(),
            None,
        ).map_err(|_| obfstr::obfstring!("ReadProcessMemory for remote module header failed"))?;

        // Parse the remote module's PE to find exports
        let dos_magic = u16::from_ne_bytes([remote_buf[0], remote_buf[1]]);
        if dos_magic != 0x5A4D {
            return Ok(0);
        }
        let pe_off = u32::from_ne_bytes(remote_buf[0x3C..0x40].try_into().unwrap()) as usize;
        if pe_off + 260 > remote_buf.len() {
            // Need to read more
            remote_buf.resize(pe_off + 260, 0);
            ReadProcessMemory(
                process_handle,
                (remote_module_base + pe_off) as *const _,
                remote_buf.as_mut_ptr().add(pe_off) as *mut _,
                260,
                None,
            ).map_err(|_| obfstr::obfstring!("ReadProcessMemory for remote PE failed"))?;
        }
        let pe_sig = u32::from_ne_bytes(remote_buf[pe_off..pe_off + 4].try_into().unwrap());
        if pe_sig != 0x00004550 {
            return Ok(0);
        }

        let coff_off = pe_off + 4;
        let opt_off = coff_off + 20;
        let is_remote_64 = u16::from_ne_bytes(remote_buf[opt_off..opt_off + 2].try_into().unwrap()) == 0x20B;

        let export_dir_rva = if is_remote_64 {
            u32::from_ne_bytes(remote_buf[opt_off + 112..opt_off + 116].try_into().unwrap())
        } else {
            u32::from_ne_bytes(remote_buf[opt_off + 96..opt_off + 100].try_into().unwrap())
        };
        let export_dir_size = if is_remote_64 {
            u32::from_ne_bytes(remote_buf[opt_off + 116..opt_off + 120].try_into().unwrap())
        } else {
            u32::from_ne_bytes(remote_buf[opt_off + 100..opt_off + 104].try_into().unwrap())
        };

        if export_dir_rva == 0 || export_dir_size == 0 {
            return Ok(0);
        }

        // Read the export directory from the target
        let mut export_buf = vec![0u8; export_dir_size.max(4096) as usize];
        ReadProcessMemory(
            process_handle,
            (remote_module_base + export_dir_rva as usize) as *const _,
            export_buf.as_mut_ptr() as *mut _,
            export_buf.len(),
            None,
        ).map_err(|_| obfstr::obfstring!("ReadProcessMemory for export dir failed"))?;

        // IMAGE_EXPORT_DIRECTORY: NumberOfNames(4), NumberOfFunctions(4), AddressOfFunctions(4),
        // AddressOfNames(4), AddressOfNameOrdinals(4)
        let num_names = u32::from_ne_bytes(export_buf[24..28].try_into().unwrap()) as usize;
        let addr_of_names = u32::from_ne_bytes(export_buf[32..36].try_into().unwrap()) as usize;
        let addr_of_functions = u32::from_ne_bytes(export_buf[28..32].try_into().unwrap()) as usize;
        let addr_of_ordinals = u32::from_ne_bytes(export_buf[36..40].try_into().unwrap()) as usize;

        if num_names == 0 {
            return Ok(0);
        }

        // Read the name pointers, name ordinals and function RVAs one entry at
        // a time.  Reading the whole span in one call is not safe: the three
        // arrays need not be adjacent, and the span between the lowest and
        // highest RVA routinely crosses an unmapped page boundary, which fails
        // the entire lookup.
        for i in 0..num_names {
            let mut nptr = [0u8; 4];
            if read_remote_exact(process_handle, remote_module_base + addr_of_names + i * 4, &mut nptr).is_err() {
                continue;
            }
            let name_ptr_rva = u32::from_ne_bytes(nptr) as usize;
            if name_ptr_rva == 0 {
                continue;
            }

            let mut name_buf = [0u8; 256];
            // A name whose 256-byte window runs off a mapping leaves the tail
            // zeroed; a truncated name simply will not equal `func_name`.
            let _ = read_remote_exact(process_handle, remote_module_base + name_ptr_rva, &mut name_buf);
            let remote_name = read_cstring(&name_buf, 0).unwrap_or_default();
            if remote_name != func_name {
                continue;
            }

            let mut ord = [0u8; 2];
            if read_remote_exact(process_handle, remote_module_base + addr_of_ordinals + i * 2, &mut ord).is_err() {
                return Ok(0);
            }
            let ordinal_idx = u16::from_ne_bytes(ord) as usize;

            let mut frva = [0u8; 4];
            if read_remote_exact(process_handle, remote_module_base + addr_of_functions + ordinal_idx * 4, &mut frva).is_err() {
                return Ok(0);
            }
            let func_rva = u32::from_ne_bytes(frva) as usize;

            // A function RVA that lands inside the export directory is not
            // code: it is a forwarder string, `DLL.Func`, that the loader
            // would follow when resolving an import.  Parsing the export
            // table directly does not, so follow it here.  Without this,
            // importing a forwarded function -- most of `kernel32` and a
            // large part of `user32` on modern Windows -- would bind the
            // import to a string instead of to code.
            if (func_rva as u32) >= export_dir_rva && (func_rva as u32) < export_dir_rva + export_dir_size {
                if depth >= 8 {
                    return Err(obfstr::obfstring!("export forwarder chain too deep").into());
                }
                let forwarder = remote_read_cstring(process_handle, remote_module_base + func_rva, 256)?;
                let (dll, function) = forwarder
                    .split_once('.')
                    .ok_or_else(|| -> Box<dyn std::error::Error> { obfstr::obfstring!("malformed export forwarder").into() })?;
                let dll_name = format!("{dll}.dll");
                let forward_module = remote_load_library(process_handle, &dll_name, is_remote_64)?;
                if forward_module == 0 {
                    return Err(format!("failed to load forwarder target {dll_name}").into());
                }
                return remote_get_proc_by_name_depth(process_handle, forward_module, function, depth + 1);
            }
            return Ok(remote_module_base + func_rva);
        }

        Ok(0)
    }
}

/// Read exactly `buf.len()` bytes from the target at `addr`.
///
/// Unlike [`remote_read_cstring`] this does not fall back to byte-wise reads:
/// it is for fixed-size table entries, where a partial read is not useful.
fn read_remote_exact(
    process_handle: windows::Win32::Foundation::HANDLE,
    addr: usize,
    buf: &mut [u8],
) -> Result<(), Box<dyn std::error::Error>> {
    use windows::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    // SAFETY: `buf` is a live, sized slice; the read either fills it or fails.
    unsafe { ReadProcessMemory(process_handle, addr as *const _, buf.as_mut_ptr() as *mut _, buf.len(), None) }
        .map_err(|_| obfstr::obfstring!("ReadProcessMemory failed").into())
}

/// Get a function address in the remote process by ordinal.
fn remote_get_proc_by_ordinal(
    process_handle: windows::Win32::Foundation::HANDLE,
    remote_module_base: usize,
    ordinal: u16,
) -> Result<usize, Box<dyn std::error::Error>> {
    use windows::Win32::System::Diagnostics::Debug::ReadProcessMemory;

    unsafe {
        let mut remote_buf = vec![0u8; 260];
        ReadProcessMemory(
            process_handle,
            remote_module_base as *const _,
            remote_buf.as_mut_ptr() as *mut _,
            remote_buf.len(),
            None,
        ).map_err(|_| obfstr::obfstring!("ReadProcessMemory failed"))?;

        let pe_off = u32::from_ne_bytes(remote_buf[0x3C..0x40].try_into().unwrap()) as usize;
        if pe_off + 260 > remote_buf.len() {
            remote_buf.resize(pe_off + 260, 0);
            ReadProcessMemory(
                process_handle,
                (remote_module_base + pe_off) as *const _,
                remote_buf.as_mut_ptr().add(pe_off) as *mut _,
                260,
                None,
            ).map_err(|_| obfstr::obfstring!("ReadProcessMemory failed in remote_get_proc_by_ordinal"))?;
        }

        let coff_off = pe_off + 4;
        let opt_off = coff_off + 20;
        let is_remote_64 = u16::from_ne_bytes(remote_buf[opt_off..opt_off + 2].try_into().unwrap()) == 0x20B;

        let export_dir_rva = if is_remote_64 {
            u32::from_ne_bytes(remote_buf[opt_off + 112..opt_off + 116].try_into().unwrap())
        } else {
            u32::from_ne_bytes(remote_buf[opt_off + 96..opt_off + 100].try_into().unwrap())
        };

        if export_dir_rva == 0 {
            return Ok(0);
        }

        let mut export_buf = vec![0u8; 4096];
        ReadProcessMemory(
            process_handle,
            (remote_module_base + export_dir_rva as usize) as *const _,
            export_buf.as_mut_ptr() as *mut _,
            export_buf.len(),
            None,
        ).map_err(|_| obfstr::obfstring!("ReadProcessMemory failed in remote_get_proc_by_ordinal"))?;

        let base_ordinal = u32::from_ne_bytes(export_buf[16..20].try_into().unwrap()) as u16;
        let num_functions = u32::from_ne_bytes(export_buf[20..24].try_into().unwrap()) as usize;
        let addr_of_functions = u32::from_ne_bytes(export_buf[28..32].try_into().unwrap()) as usize;

        if ordinal < base_ordinal || (ordinal - base_ordinal) as usize >= num_functions {
            return Ok(0);
        }

        let func_idx = (ordinal - base_ordinal) as usize;
        let mut func_rva_buf = [0u8; 4];
        ReadProcessMemory(
            process_handle,
            (remote_module_base + addr_of_functions + func_idx * 4) as *const _,
            func_rva_buf.as_mut_ptr() as *mut _,
            4,
            None,
        ).map_err(|_| obfstr::obfstring!("ReadProcessMemory failed in remote_get_proc_by_ordinal"))?;

        let func_rva = u32::from_ne_bytes(func_rva_buf) as usize;
        if func_rva == 0 {
            return Ok(0);
        }

        Ok(remote_module_base + func_rva)
    }
}

/// Convert an RVA to a file offset by scanning PE section headers.
pub(super) fn rva_to_file_offset(library_bytes: &[u8], pe_offset: usize, rva: u32) -> Result<usize, Box<dyn std::error::Error>> {
    let coff_offset = pe_offset + 4;
    let optional_offset = coff_offset + 20;
    let num_sections = u16::from_ne_bytes(library_bytes[coff_offset + 2..coff_offset + 4].try_into().unwrap()) as usize;
    // `SizeOfOptionalHeader` lives in the COFF header at `coff_offset + 16`;
    // reading it from `optional_offset` instead picks up `AddressOfEntryPoint`
    // and walks the section table into whatever follows the headers.
    let opt_header_size = u16::from_ne_bytes(library_bytes[coff_offset + 16..coff_offset + 18].try_into().unwrap()) as usize;
    let section_offset = optional_offset + opt_header_size;

    for i in 0..num_sections {
        let s = section_offset + i * 40;
        if s + 40 > library_bytes.len() {
            break;
        }
        let virtual_addr = u32::from_ne_bytes(library_bytes[s + 12..s + 16].try_into().unwrap());
        let virtual_size = u32::from_ne_bytes(library_bytes[s + 8..s + 12].try_into().unwrap());
        let raw_data_offset = u32::from_ne_bytes(library_bytes[s + 20..s + 24].try_into().unwrap());
        let raw_data_size = u32::from_ne_bytes(library_bytes[s + 16..s + 20].try_into().unwrap());

        if rva >= virtual_addr && rva < virtual_addr + virtual_size {
            let offset_in_section = rva - virtual_addr;
            if offset_in_section < raw_data_size {
                return Ok((raw_data_offset + offset_in_section) as usize);
            }
        }
    }

    Err(obfstr::obfstring!("RVA not found in any section").into())
}

// ── File hiding (Windows-only) ──────────────────────────────────────────

pub fn hide_file(path: &str) -> Result<bool, Box<dyn std::error::Error>> {
    use windows::{Win32::Storage::FileSystem::{FILE_ATTRIBUTE_HIDDEN, FILE_ATTRIBUTE_READONLY, FILE_ATTRIBUTE_SYSTEM, SetFileAttributesW}, core::PCWSTR};

    let wide_path = widestring::U16CString::from_os_str(path)?;
    let attributes = FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_READONLY | FILE_ATTRIBUTE_SYSTEM;

    unsafe {
        if SetFileAttributesW(PCWSTR::from_raw(wide_path.as_ptr()), attributes).is_err() {
            Err(format!("{}", obfstr::obfstr!("Failed to set file attributes")).into())
        } else {
            Ok(true)
        }
    }
}

pub fn remove_hidden_file(path: &str) -> Result<bool, Box<dyn std::error::Error>> {
    use windows::{Win32::{Foundation::GetLastError, Storage::FileSystem::{FILE_ATTRIBUTE_NORMAL, SetFileAttributesW}}, core::PCWSTR};
    let wide_path = widestring::U16CString::from_os_str(path)?;

    unsafe {
        if SetFileAttributesW(PCWSTR::from_raw(wide_path.as_ptr()), FILE_ATTRIBUTE_NORMAL).is_err() {
            eprintln!("{}{:?}", obfstr::obfstr!("Failed to reset attributes, error: "), GetLastError());
            return Err("".into());
        }
    }

    if let Err(e) = std::fs::remove_file(path) {
        eprintln!("{}{}", obfstr::obfstr!("Failed to remove file: "), e);
    }

    Ok(true)
}
