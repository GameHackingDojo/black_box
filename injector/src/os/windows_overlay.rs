//! Windows overlay deployment: manual-map the image, take over its present
//! imports, and hand it the shared region.
//!
//! The shape is the Linux one, expressed in Windows terms:
//!
//! * **The redirect.**  Linux rewrites the target's GOT slots for
//!   `glXSwapBuffers`/`eglSwapBuffers`.  Windows has the same idea by another
//!   name: a target that presents through WGL imports `SwapBuffers` from
//!   `gdi32.dll` or `wglSwapBuffers` from `opengl32.dll`, and the loader fills
//!   the corresponding IAT slot with the real address.  Pointing that slot at
//!   the overlay's same-named export takes the call.  A Vulkan target imports
//!   its entry points from `vulkan-1.dll`; present is `vkQueuePresentKHR`, and
//!   `vkAcquireNextImageKHR`, `vkCreateSwapchainKHR` and the two proc-addr
//!   entry points are redirected alongside it because that is where the overlay
//!   captures the `VkDevice` and swapchain it draws with.  Which set applies is
//!   decided by what the image exports -- see [`PRESENT_HOOKS`].
//!
//!   The slot is found by *import name*, not by comparing the resolved address.
//!   That is not a stylistic choice: on modern Windows `gdi32.dll` is largely a
//!   forwarding layer, so the address in the IAT is `gdi32full!SwapBuffers` and
//!   never matches what `gdi32`'s own export table names.  Matching the import
//!   entry sidesteps forwarders, API sets and hotpatch thunks entirely.
//!
//! * **How the entry point runs.**  Linux hijacks a thread and plants a call.
//!   Windows has `CreateRemoteThread`, so the exported entry runs on a thread of
//!   its own.  That is fine for both backends: the OpenGL context is bound
//!   lazily from inside the target's own present hook, where the context is
//!   current, and the Vulkan backend likewise binds on the first present, when
//!   the target's device is live.
//!
//! * **What cannot be reached.**  A target that resolved its present call itself,
//!   through `GetProcAddress`/`wglGetProcAddress`/`vkGetDeviceProcAddr`, has no
//!   import entry to rewrite, so there is nothing to redirect and the injection
//!   fails cleanly.  That is the documented limit of this path, exactly as the
//!   proc-addr limit is on Linux.  Delay-loaded imports are likewise not
//!   covered yet.
//!
//! The image is left mapped on teardown, for the reason the Linux path leaves
//! it: the present hook may still be on a running thread's stack, and a few
//! hundred kilobytes is a better trade than unmapping code that is still
//! executing.

use std::ffi::c_void;
use std::time::{Duration, Instant};

use windows::Win32::Foundation::{CloseHandle, HANDLE};

/// The overlay's manual-map entry point, called to start it.
const OVERLAY_ENTRY_SYMBOL: &[u8] = b"muramasa_overlay_entry";
/// The overlay's exported teardown, called *after* the present imports are
/// restored (the Linux ordering, for the same reason: with nothing redirecting
/// to the hook, the frame in progress is the last one).
const OVERLAY_STOP_SYMBOL: &[u8] = b"muramasa_overlay_stop";
/// The overlay's count of frames it is executing, read as data while the target
/// runs so teardown can wait for a frame to end before calling in.
const OVERLAY_INFLIGHT_SYMBOL: &[u8] = b"MURAMASA_OVERLAY_INFLIGHT";

/// The present imports to look for, as `(module, import name, overlay export)`.
///
/// A WGL target usually presents with GDI's `SwapBuffers` but some call
/// opengl32's `wglSwapBuffers`; the overlay exports both under those exact
/// names, so the redirect is name-for-name.  A Vulkan target imports its entry
/// points from the loader `vulkan-1.dll`: present is `vkQueuePresentKHR`, and
/// the acquire/create/proc-addr entry points are redirected as well because
/// that is where the overlay captures the `VkDevice` and swapchain it draws
/// with.  The module is lower-cased because PE import directory names keep
/// their on-disk casing and comparisons here do not distinguish it.
///
/// Only the entries the built overlay image actually exports are used; see
/// [`map_and_hook`].  The OpenGL, Vulkan and Direct3D images export disjoint
/// sets of names, so an image contributes exactly its own backend's hooks.
const PRESENT_HOOKS: &[(&str, &str, &str)] = &[
  ("gdi32.dll", "SwapBuffers", "SwapBuffers"),
  ("opengl32.dll", "wglSwapBuffers", "wglSwapBuffers"),
  ("vulkan-1.dll", "vkQueuePresentKHR", "vkQueuePresentKHR"),
  ("vulkan-1.dll", "vkAcquireNextImageKHR", "vkAcquireNextImageKHR"),
  ("vulkan-1.dll", "vkCreateSwapchainKHR", "vkCreateSwapchainKHR"),
  ("vulkan-1.dll", "vkGetInstanceProcAddr", "vkGetInstanceProcAddr"),
  ("vulkan-1.dll", "vkGetDeviceProcAddr", "vkGetDeviceProcAddr"),
  ("d3d11.dll", "D3D11CreateDeviceAndSwapChain", "D3D11CreateDeviceAndSwapChain"),
  ("d3d11.dll", "D3D11CreateDevice", "D3D11CreateDevice"),
  // D3D10 (device + swap chain are created together or separately).
  ("d3d10.dll", "D3D10CreateDeviceAndSwapChain", "D3D10CreateDeviceAndSwapChain"),
  ("d3d10.dll", "D3D10CreateDevice", "D3D10CreateDevice"),
  // D3D12 captures the device so its command queue can be intercepted.
  ("d3d12.dll", "D3D12CreateDevice", "D3D12CreateDevice"),
  // D3D9 and D3D8 are captured at the factory, which then hands out devices.
  ("d3d9.dll", "Direct3DCreate9", "Direct3DCreate9"),
  ("d3d9.dll", "Direct3DCreate9Ex", "Direct3DCreate9Ex"),
  ("d3d8.dll", "Direct3DCreate8", "Direct3DCreate8"),
  ("dxgi.dll", "CreateDXGIFactory", "CreateDXGIFactory"),
  ("dxgi.dll", "CreateDXGIFactory1", "CreateDXGIFactory1"),
  ("dxgi.dll", "CreateDXGIFactory2", "CreateDXGIFactory2"),
];

/// How long a call into the target gets to return.
///
/// Generous -- a first frame initialises ImGui and uploads the font atlas -- but
/// finite, because the alternative to a timeout is a hang that reports nothing.
const CALL_DEADLINE_MS: u32 = 30_000;

/// How long to wait for a frame already in progress to finish before teardown.
const IN_OVERLAY_DEADLINE: Duration = Duration::from_secs(2);

/// One redirected IAT slot, with what the loader had put in it.
///
/// The original is kept because writing a new value into a slot is trivial and
/// putting the old one back is impossible unless it was read first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchedImport {
  /// The IAT entry inside the target, which now points at the overlay.
  pub slot: u64,
  /// The loader's binding for it: the resolved present function.
  pub original: u64,
  /// Pointer width of the slot (4 on a 32-bit module, 8 otherwise).
  size: usize,
}

/// Everything [`manual_map_overlay`] changed in the target, and everything
/// [`stop_overlay`] needs to undo it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayInjection {
  /// Where the image was mapped.
  pub base_addr: u64,
  /// One past the last byte of the mapping.
  pub end_addr: u64,
  /// Address of the overlay's exported teardown.
  pub stop: u64,
  /// Address of the overlay's in-flight frame count.
  pub inflight: u64,
  /// The present IAT slots to put back.
  pub patched: Vec<PatchedImport>,
}

impl OverlayInjection {
  /// Whether an address is inside the overlay's own mapping.
  pub fn contains(&self, addr: u64) -> bool {
    addr >= self.base_addr && addr < self.end_addr
  }
}

/// Map the overlay, take over its present imports, and hand it its region.
///
/// `shm_base` is the `SharedMem` allocation in the target -- the same address the
/// probe reads and writes -- and the overlay is given `shm_base + REGION_OFFSET`,
/// its own few kilobytes inside it.
///
/// The order is the Linux one: present is redirected *first*, while the
/// overlay's frame function still does nothing because nothing has started it
/// yet; then the entry point runs.
pub fn manual_map_overlay(process_id: u32, library_bytes: &[u8], shm_base: u64) -> Result<OverlayInjection, Box<dyn std::error::Error>> {
  let handle = open_process(process_id)?;
  let result = map_and_hook(handle, process_id, library_bytes, shm_base);
  // SAFETY: `handle` came from `OpenProcess` above and is not used afterwards.
  let _ = unsafe { CloseHandle(handle) };
  result
}

/// The [`manual_map_overlay`] body, which needs the process open.
fn map_and_hook(handle: HANDLE, process_id: u32, library_bytes: &[u8], shm_base: u64) -> Result<OverlayInjection, Box<dyn std::error::Error>> {
  let mapped = super::windows::map_image(handle, library_bytes)?;
  let base = mapped.base as u64;

  let entry = base + export_rva(library_bytes, &mapped, OVERLAY_ENTRY_SYMBOL)?;
  let stop = base + export_rva(library_bytes, &mapped, OVERLAY_STOP_SYMBOL)?;
  let inflight = base + export_rva(library_bytes, &mapped, OVERLAY_INFLIGHT_SYMBOL)?;

  // Pair each present import with the overlay export that replaces it.  An
  // image only carries one backend, so it exports only that backend's hooks;
  // the others are absent and are skipped.  Requiring all of them would make
  // every image fail for the hooks it deliberately does not have.
  let mut imports = Vec::with_capacity(PRESENT_HOOKS.len());
  for (dll, func, export_name) in PRESENT_HOOKS {
    let Ok(rva) = export_rva(library_bytes, &mapped, export_name.as_bytes()) else {
      continue;
    };
    imports.push(PresentImport { dll, func, replacement: (base + rva) as usize });
  }
  if imports.is_empty() {
    return Err(obfstr::obfstring!("overlay image exports no present hook this injector knows").into());
  }

  // Scan every module of the target for an import of a present function.  A
  // module either imports one or does not; nothing about the target's own
  // loaded set has to be guessed.
  let modules = remote_modules(process_id);
  let mut patched = Vec::new();
  for (_, module_base) in &modules {
    let mut hits = hook_module_imports(handle, *module_base, mapped.is_pe32plus, &imports);
    patched.append(&mut hits);
  }
  if patched.is_empty() {
    return Err(obfstr::obfstring!("no target import of a present function was found (the target may resolve its present call dynamically)").into());
  }

  let region = shm_base + overlay::REGION_OFFSET as u64;
  let rc = call_remote(handle, entry, region)?;
  if rc != 0 {
    // Nothing started, so undo the redirect and report.  Best effort: the
    // caller is already committed to failing either way.
    let _ = restore_imports(handle, &patched);
    return Err(format!("muramasa_overlay_entry refused to start (rc={})", rc as i32).into());
  }

  Ok(OverlayInjection { base_addr: base, end_addr: mapped.end as u64, stop, inflight, patched })
}

/// Take the overlay back out of a running target.
///
/// Symmetric with [`manual_map_overlay`]: the present slots go back *first*, and
/// only then is the overlay told to stop.  Restoring first means the frame in
/// progress is the last one, so the wait below terminates on its own.
pub fn stop_overlay(process_id: u32, injection: &OverlayInjection) -> Result<(), Box<dyn std::error::Error>> {
  let handle = open_process(process_id)?;
  let result = (|| {
    if injection.patched.is_empty() {
      return Err(obfstr::obfstring!("target is gone").into());
    }

    restore_imports(handle, &injection.patched)?;

    // Wait for a frame already in progress to end before calling in.  Once the
    // slots are restored no new frame can start, so the count only drains; the
    // deadline is there to say so rather than to rescue a situation that cannot
    // arise.
    let deadline = Instant::now() + IN_OVERLAY_DEADLINE;
    loop {
      let inflight = read_inflight(handle, injection.inflight)?;
      if inflight == 0 {
        break;
      }
      if Instant::now() >= deadline {
        return Err(format!("{inflight} overlay frame(s) still running {IN_OVERLAY_DEADLINE:?} after the redirect was removed").into());
      }
      std::thread::sleep(Duration::from_millis(1));
    }

    let rc = call_remote(handle, injection.stop, 0)?;
    eprintln!("[inject] overlay stop returned {}", rc as i32);
    Ok(())
  })();
  // SAFETY: `handle` came from `OpenProcess` above and is not used afterwards.
  let _ = unsafe { CloseHandle(handle) };
  result
}

/// A present import in the target and the overlay export that replaces it.
struct PresentImport {
  /// The exporting module, lower-cased (`gdi32.dll` / `opengl32.dll`).
  dll: &'static str,
  /// The imported function name.
  func: &'static str,
  /// The overlay export with the matching name, as a remote address.
  replacement: usize,
}

/// Resolve an export's RVA out of the overlay's own bytes.
fn export_rva(library_bytes: &[u8], mapped: &super::windows::MappedImage, name: &[u8]) -> Result<u64, Box<dyn std::error::Error>> {
  pe_export_rva(library_bytes, mapped.pe_offset, mapped.is_pe32plus, name)
    .map(u64::from)
    .ok_or_else(|| format!("overlay does not export {}", String::from_utf8_lossy(name)).into())
}

/// The RVA of a named export in a PE image, parsed from the image bytes.
///
/// The overlay's exports are looked up here rather than in remote memory: the
/// injector has the whole image, so it can read its export directory directly
/// and only the resulting address is remote.
fn pe_export_rva(library_bytes: &[u8], pe_offset: usize, is_pe32plus: bool, name: &[u8]) -> Option<u32> {
  let optional = pe_offset + 24;
  let export_dir_rva = if is_pe32plus {
    u32::from_ne_bytes(library_bytes.get(optional + 112..optional + 116)?.try_into().ok()?)
  } else {
    u32::from_ne_bytes(library_bytes.get(optional + 96..optional + 100)?.try_into().ok()?)
  };
  if export_dir_rva == 0 {
    return None;
  }

  let dir = super::windows::rva_to_file_offset(library_bytes, pe_offset, export_dir_rva).ok()?;
  let num_names = u32::from_ne_bytes(library_bytes.get(dir + 24..dir + 28)?.try_into().ok()?) as usize;
  let addr_of_functions = u32::from_ne_bytes(library_bytes.get(dir + 28..dir + 32)?.try_into().ok()?);
  let addr_of_names = u32::from_ne_bytes(library_bytes.get(dir + 32..dir + 36)?.try_into().ok()?);
  let addr_of_name_ordinals = u32::from_ne_bytes(library_bytes.get(dir + 36..dir + 40)?.try_into().ok()?);

  let names = super::windows::rva_to_file_offset(library_bytes, pe_offset, addr_of_names).ok()?;
  let ordinals = super::windows::rva_to_file_offset(library_bytes, pe_offset, addr_of_name_ordinals).ok()?;
  let functions = super::windows::rva_to_file_offset(library_bytes, pe_offset, addr_of_functions).ok()?;

  for i in 0..num_names {
    let name_rva = u32::from_ne_bytes(library_bytes.get(names + i * 4..names + i * 4 + 4)?.try_into().ok()?);
    let name_file = super::windows::rva_to_file_offset(library_bytes, pe_offset, name_rva).ok()?;
    let candidate = super::windows::read_cstring(library_bytes, name_file).ok()?;
    if candidate.as_bytes() == name {
      let ordinal = u16::from_ne_bytes(library_bytes.get(ordinals + i * 2..ordinals + i * 2 + 2)?.try_into().ok()?) as usize;
      return Some(u32::from_ne_bytes(library_bytes.get(functions + ordinal * 4..functions + ordinal * 4 + 4)?.try_into().ok()?));
    }
  }
  None
}

/// Whether a remote module is PE32+ (64-bit), from its own headers.
fn module_is_64(handle: HANDLE, base: usize) -> Option<bool> {
  let mut header = [0u8; 0x40];
  read_remote(handle, base, &mut header).ok()?;
  if u16::from_ne_bytes(header[0..2].try_into().ok()?) != 0x5A4D {
    return None;
  }
  let pe = u32::from_ne_bytes(header[0x3C..0x40].try_into().ok()?) as usize;
  let mut opt = [0u8; 2];
  read_remote(handle, base + pe + 24, &mut opt).ok()?;
  Some(u16::from_ne_bytes(opt) == 0x20B)
}

/// Redirect every import in one remote module that names a present function.
///
/// Walks the module's import descriptors.  For each descriptor whose DLL is one
/// of the present modules, walks that module's import-by-name table and, for
/// every matching name, points the corresponding IAT slot at the overlay export
/// and records what was there.
fn hook_module_imports(handle: HANDLE, base: usize, want_64: bool, imports: &[PresentImport]) -> Vec<PatchedImport> {
  let mut out = Vec::new();
  if module_is_64(handle, base) != Some(want_64) {
    return out;
  }

  let mut header = [0u8; 0x1000];
  if read_remote(handle, base, &mut header).is_err() {
    return out;
  }
  let pe = u32::from_ne_bytes(header[0x3C..0x40].try_into().unwrap()) as usize;
  if pe + 0x18 > header.len() || u32::from_ne_bytes(header[pe..pe + 4].try_into().unwrap()) != 0x00004550 {
    return out;
  }
  let optional = pe + 24;
  // Enough for the PE32+ import-directory entry (`+120..+128`); PE32's sits
  // lower, so one bound covers both.
  if optional + 128 > header.len() {
    return out;
  }
  let is_64 = u16::from_ne_bytes(header[optional..optional + 2].try_into().unwrap()) == 0x20B;
  let (import_rva, import_size) = if is_64 {
    (
      u32::from_ne_bytes(header[optional + 120..optional + 124].try_into().unwrap()),
      u32::from_ne_bytes(header[optional + 124..optional + 128].try_into().unwrap()),
    )
  } else {
    (
      u32::from_ne_bytes(header[optional + 104..optional + 108].try_into().unwrap()),
      u32::from_ne_bytes(header[optional + 108..optional + 112].try_into().unwrap()),
    )
  };
  if import_rva == 0 || import_size == 0 {
    return out;
  }

  let ptr = if is_64 { 8usize } else { 4usize };
  // Read the descriptor array in one go, plus one slack descriptor so a table
  // whose size is not a multiple of 20 still reads.
  let descriptors = import_size as usize / 20 + 1;
  let mut desc = vec![0u8; descriptors * 20];
  let read_len = (import_size as usize).min(desc.len());
  if read_remote(handle, base + import_rva as usize, &mut desc[..read_len]).is_err() {
    return out;
  }

  for i in 0..read_len / 20 {
    let d = &desc[i * 20..i * 20 + 20];
    let original_first_thunk = u32::from_ne_bytes(d[0..4].try_into().unwrap());
    let name_rva = u32::from_ne_bytes(d[12..16].try_into().unwrap());
    let iat_rva = u32::from_ne_bytes(d[16..20].try_into().unwrap());
    if name_rva == 0 && iat_rva == 0 {
      break;
    }
    if name_rva == 0 || iat_rva == 0 {
      continue;
    }

    let dll = super::windows::remote_read_cstring(handle, base + name_rva as usize, 64)
      .unwrap_or_default()
      .to_ascii_lowercase();
    let matching: Vec<&PresentImport> = imports.iter().filter(|p| p.dll == dll).collect();
    if matching.is_empty() {
      continue;
    }

    // The name table is `OriginalFirstThunk`; older/bound images may omit it, in
    // which case `FirstThunk` held the names until the loader overwrote it -- in
    // that case there is nothing left to match on, so those images are skipped.
    if original_first_thunk == 0 {
      continue;
    }
    let names_base = base + original_first_thunk as usize;

    for index in 0..0x10000usize {
      let name_entry_addr = names_base + index * ptr;
      let mut entry_buf = [0u8; 8];
      if read_remote(handle, name_entry_addr, &mut entry_buf[..ptr]).is_err() {
        break;
      }
      let entry = if ptr == 8 {
        u64::from_ne_bytes(entry_buf)
      } else {
        u32::from_ne_bytes(entry_buf[..4].try_into().unwrap()) as u64
      };
      if entry == 0 {
        break;
      }
      // Ordinal imports have the high bit set and no name to match.
      let is_ordinal = if ptr == 8 { entry & 0x8000_0000_0000_0000 != 0 } else { entry & 0x8000_0000 != 0 };
      if is_ordinal {
        continue;
      }
      let hint_name_rva = entry as u32;
      // The entry points at an `IMAGE_IMPORT_BY_NAME`: a 2-byte hint, then the
      // name.  Read from just past the hint.
      let func = super::windows::remote_read_cstring(handle, base + hint_name_rva as usize + 2, 64)
        .unwrap_or_default();
      let Some(present) = matching.iter().find(|p| p.func == func) else {
        continue;
      };

      let slot = base + iat_rva as usize + index * ptr;
      let mut current = [0u8; 8];
      if read_remote(handle, slot, &mut current[..ptr]).is_err() {
        continue;
      }
      let original = if ptr == 8 {
        u64::from_ne_bytes(current)
      } else {
        u32::from_ne_bytes(current[..4].try_into().unwrap()) as u64
      };
      if write_remote_ptr(handle, slot, present.replacement as u64, ptr).is_ok() {
        out.push(PatchedImport { slot: slot as u64, original, size: ptr });
      }
    }
  }
  out
}

/// Put every redirected import back where it was.
fn restore_imports(handle: HANDLE, patched: &[PatchedImport]) -> Result<(), Box<dyn std::error::Error>> {
  for p in patched {
    write_remote_ptr(handle, p.slot as usize, p.original, p.size)?;
  }
  Ok(())
}

/// The overlay's in-flight frame count, read from the target.
///
/// A failed read is an error, never a zero: reading "idle" from a count nobody
/// could read would skip the wait and call into a frame that is still running.
fn read_inflight(handle: HANDLE, addr: u64) -> Result<u32, Box<dyn std::error::Error>> {
  let mut buf = [0u8; 4];
  read_remote(handle, addr as usize, &mut buf)?;
  Ok(u32::from_ne_bytes(buf))
}

/// Run a bare function in the target on a thread of its own, and return its
/// result.
///
/// `arg` is the single pointer-sized argument the ABI passes in the first slot,
/// which is all any function called this way takes.
fn call_remote(handle: HANDLE, routine: u64, arg: u64) -> Result<u32, Box<dyn std::error::Error>> {
  use windows::Win32::System::Threading::{CreateRemoteThread, GetExitCodeThread, LPTHREAD_START_ROUTINE, WaitForSingleObject};

  // SAFETY: `routine` is an address inside the image this call mapped, and the
  // thread start ABI (`extern "system"`, one pointer argument) is the signature
  // the entry point and teardown are exported with on 64-bit Windows.
  let start: LPTHREAD_START_ROUTINE = unsafe { std::mem::transmute(routine) };
  let thread = unsafe { CreateRemoteThread(handle, None, 0, start, Some(arg as *const c_void), 0, None) }
    .map_err(|_| obfstr::obfstring!("CreateRemoteThread failed"))?;

  unsafe { WaitForSingleObject(thread, CALL_DEADLINE_MS) };

  let mut code = 0u32;
  let read = unsafe { GetExitCodeThread(thread, &mut code) };
  // SAFETY: `thread` came from `CreateRemoteThread` and is not used afterwards.
  let _ = unsafe { CloseHandle(thread) };
  read.map_err(|_| obfstr::obfstring!("GetExitCodeThread failed"))?;
  Ok(code)
}

/// Open the target with the rights this module needs.
fn open_process(process_id: u32) -> Result<HANDLE, Box<dyn std::error::Error>> {
  use windows::Win32::System::Threading::{OpenProcess, PROCESS_ALL_ACCESS};
  // SAFETY: `OpenProcess` has no preconditions beyond a valid pid.
  unsafe { OpenProcess(PROCESS_ALL_ACCESS, false, process_id) }
    .map_err(|_| obfstr::obfstring!("Failed to open target process").into())
}

/// Read `len` bytes from the target, failing if any of them is unreadable.
fn read_remote(handle: HANDLE, addr: usize, buf: &mut [u8]) -> Result<(), Box<dyn std::error::Error>> {
  use windows::Win32::System::Diagnostics::Debug::ReadProcessMemory;
  unsafe { ReadProcessMemory(handle, addr as *const c_void, buf.as_mut_ptr() as *mut c_void, buf.len(), None) }
    .map_err(|_| obfstr::obfstring!("ReadProcessMemory failed").into())
}

/// Write a pointer-sized value into a remote slot, temporarily making the page
/// writable.
///
/// Most IATs are already writable, but that is not a guarantee, and
/// `WriteProcessMemory` does not bypass page protection.
fn write_remote_ptr(handle: HANDLE, slot: usize, value: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
  use windows::Win32::System::{
    Diagnostics::Debug::WriteProcessMemory,
    Memory::{PAGE_PROTECTION_FLAGS, PAGE_READWRITE, VirtualProtectEx},
  };

  let mut old = PAGE_PROTECTION_FLAGS(0);
  unsafe { VirtualProtectEx(handle, slot as *const c_void, size, PAGE_READWRITE, &mut old) }
    .map_err(|_| obfstr::obfstring!("VirtualProtectEx failed"))?;

  let bytes = value.to_ne_bytes();
  let written = unsafe { WriteProcessMemory(handle, slot as *const c_void, bytes.as_ptr() as *const c_void, size, None) };
  // Restore the original protection whatever the write did.
  unsafe { VirtualProtectEx(handle, slot as *const c_void, size, old, std::ptr::null_mut()) }.ok();
  written.map_err(|_| obfstr::obfstring!("WriteProcessMemory failed").into())
}

/// The target's loaded modules by base name, lower-cased, with their base
/// addresses, or empty when the snapshot cannot be taken.
fn remote_modules(process_id: u32) -> Vec<(String, usize)> {
  let mut out = Vec::new();
  // SAFETY: `process_id` may name a process we cannot open, in which case the
  // snapshot call fails and we return empty without dereferencing anything.
  let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, process_id) };
  if snapshot == INVALID_HANDLE_VALUE {
    return out;
  }

  // SAFETY: all-zero is a valid starting state for the entry; the API only
  // requires `dw_size` set before the first call.
  let mut entry: ModuleEntry32W = unsafe { std::mem::zeroed() };
  entry.dw_size = std::mem::size_of::<ModuleEntry32W>() as u32;
  // SAFETY: `snapshot` is a live handle and `entry` a live, sized struct.
  if unsafe { Module32FirstW(snapshot, &mut entry) } != 0 {
    loop {
      let len = entry.sz_module.iter().position(|&c| c == 0).unwrap_or(entry.sz_module.len());
      let name = String::from_utf16_lossy(&entry.sz_module[..len]).to_ascii_lowercase();
      out.push((name, entry.mod_base_addr as usize));
      // SAFETY: as above; reuses the same entry struct.
      if unsafe { Module32NextW(snapshot, &mut entry) } == 0 {
        break;
      }
    }
  }
  // SAFETY: `snapshot` came from `CreateToolhelp32Snapshot` and is not reused.
  let _ = unsafe { CloseHandle(snapshot) };
  out
}

// ── Raw Toolhelp declarations ────────────────────────────────────────────
//
// Declared here rather than pulled from the `windows` crate so the ToolHelp
// feature does not have to be enabled for the whole workspace.

use windows::Win32::Foundation::INVALID_HANDLE_VALUE;

const TH32CS_SNAPMODULE: u32 = 0x0000_0008;
const TH32CS_SNAPMODULE32: u32 = 0x0000_0010;
const MAX_PATH: usize = 260;
const MAX_MODULE_NAME32: usize = 255;

/// `MODULEENTRY32W`, the shape `Module32FirstW`/`Module32NextW` fill in.
#[repr(C)]
struct ModuleEntry32W {
  dw_size: u32,
  th32_module_id: u32,
  th32_process_id: u32,
  glblcnt_usage: u32,
  proccnt_usage: u32,
  mod_base_addr: *mut u8,
  mod_base_size: u32,
  h_module: *mut c_void,
  sz_module: [u16; MAX_MODULE_NAME32 + 1],
  sz_exe_path: [u16; MAX_PATH],
}

#[link(name = "kernel32")]
unsafe extern "system" {
  fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> HANDLE;
  fn Module32FirstW(snapshot: HANDLE, entry: *mut ModuleEntry32W) -> i32;
  fn Module32NextW(snapshot: HANDLE, entry: *mut ModuleEntry32W) -> i32;
}