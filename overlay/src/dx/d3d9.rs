//! D3D9 backend: hooks the factory's `CreateDevice` so the returned device's
//! `Present` can be hooked, then draws with the fixed-function pipeline (no
//! shaders).  Vertices are pre-transformed (`D3DFVF_XYZRHW`), so screen pixel
//! coordinates pass straight through; texture stage 0 modulates the font atlas
//! by the per-vertex diffuse colour.
//!
//! Timing matches the DXGI path: the overlay is drawn *before* the real
//! `Present` (wrapped in its own `BeginScene`/`EndScene`) so the frame the target
//! is about to flip already carries the UI.

#![allow(unsafe_op_in_unsafe_fn)]  // FFI-heavy backend; every call is already inside an `unsafe fn`.
use std::ffi::c_void;
use std::mem::{offset_of, size_of, transmute, ManuallyDrop};
use std::ptr::{null, null_mut};
use std::sync::Mutex;

use imgui::{DrawCmd, DrawData, TextureId};
use windows::core::{w, HRESULT, Interface};
use windows::Win32::Foundation::{GetLastError, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Direct3D9::*;
use windows::Win32::UI::WindowsAndMessaging::*;

use super::{trace, FrameCtx};
use crate::diag::note;

const VERTEX_STRIDE: u32 = 28;
const INITIAL_VB_BYTES: u32 = 256 * 1024;
const INITIAL_IB_BYTES: u32 = 64 * 1024;
const FVF: u32 = D3DFVF_XYZRHW | D3DFVF_DIFFUSE | D3DFVF_TEX1;
const BIND_ATTEMPTS: u32 = 3;
const BOUND: u32 = 1 << 3;

/// `IDirect3D9::CreateDevice` vtable slot (after the `IUnknown` trio).
const SLOT_CREATE_DEVICE: usize = offset_of!(IDirect3D9_Vtbl, CreateDevice) / size_of::<usize>();
/// `IDirect3D9Ex::CreateDeviceEx`.  An Ex factory inherits `IDirect3D9` whole,
/// so its own methods start where the base vtable ends: a `Direct3DCreate9Ex`
/// target never calls the `CreateDevice` at [`SLOT_CREATE_DEVICE`], and only
/// patching that one would leave the device unhooked.
const SLOT_CREATE_DEVICE_EX: usize = offset_of!(IDirect3D9Ex_Vtbl, CreateDeviceEx) / size_of::<usize>();
/// `IDirect3DDevice9::Present` / `Reset` vtable slots.
const SLOT_PRESENT: usize = offset_of!(IDirect3DDevice9_Vtbl, Present) / size_of::<usize>();
const SLOT_RESET: usize = offset_of!(IDirect3DDevice9_Vtbl, Reset) / size_of::<usize>();
/// `IDirect3DDevice9Ex::PresentEx` / `ResetEx`.  Only meaningful on a device
/// that really answers `IDirect3DDevice9Ex`; [`patch_device`] QIs for that
/// rather than trusting whoever handed it the pointer.
const SLOT_PRESENT_EX: usize = offset_of!(IDirect3DDevice9Ex_Vtbl, PresentEx) / size_of::<usize>();
const SLOT_RESET_EX: usize = offset_of!(IDirect3DDevice9Ex_Vtbl, ResetEx) / size_of::<usize>();

// Factory (IDirect3D9) vtable -> original CreateDevice / CreateDeviceEx.
static ORIG_CREATE: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static ORIG_CREATE_EX: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
// Deduped per half rather than per vtable: on Wine one vtable serves both the
// plain and the Ex factory (and both device classes), so a plain object seen
// first must not be able to consume the entry and leave the `Ex` half of a
// later object unpatched.
static PATCHED_FACTORY: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static PATCHED_FACTORY_EX: Mutex<Vec<usize>> = Mutex::new(Vec::new());
// Device vtable -> original Present / Reset, and the Ex equivalents.
static ORIG_PRESENT: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static ORIG_RESET: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static ORIG_PRESENT_EX: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static ORIG_RESET_EX: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static PATCHED_DEVICE: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static PATCHED_DEVICE_EX: Mutex<Vec<usize>> = Mutex::new(Vec::new());

static RENDER9: Mutex<Option<State9>> = Mutex::new(None);

struct State9 {
  frame: FrameCtx,
  renderer: Option<Renderer>,
  device: usize,
  bind_failures: u32,
}

impl Default for State9 {
  fn default() -> Self {
    Self { frame: FrameCtx::new(), renderer: None, device: 0, bind_failures: 0 }
  }
}

// The render thread owns this; the `Mutex` is only to keep the frame state
// reachable from the hooked `Present`, which is called on that same thread.
unsafe impl Send for State9 {}

// ---------------------------------------------------------------- forwarders

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Direct3DCreate9(sdkversion: u32) -> *mut c_void {
  let Some(addr) = crate::win32::module(c"d3d9.dll").and_then(|h| crate::win32::proc(h, c"Direct3DCreate9")) else {
    return null_mut();
  };
  let real: unsafe extern "system" fn(u32) -> *mut c_void = transmute(addr);
  let factory = real(sdkversion);
  if !factory.is_null() {
    patch_factory(factory);
  }
  factory
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Direct3DCreate9Ex(sdkversion: u32, ppd3d: *mut *mut c_void) -> HRESULT {
  let Some(addr) = crate::win32::module(c"d3d9.dll").and_then(|h| crate::win32::proc(h, c"Direct3DCreate9Ex")) else {
    return HRESULT(0x80004005u32 as i32);
  };
  let real: unsafe extern "system" fn(u32, *mut *mut c_void) -> HRESULT = transmute(addr);
  let hr = real(sdkversion, ppd3d);
  if hr.is_ok() && !ppd3d.is_null() && !(*ppd3d).is_null() {
    patch_factory(*ppd3d);
  }
  hr
}

// ------------------------------------------------------------- hook plumbing

/// Record `vtab` in `set` and say whether this call was the one that did.
///
/// The two halves of a vtable are claimed separately: Wine serves a single
/// vtable for the plain and the `Ex` variant of a factory and of a device
/// class, so whichever half gets there first would otherwise consume the entry
/// and leave the other half's slots unpatched.
fn claim(set: &Mutex<Vec<usize>>, vtab: usize) -> bool {
  let mut g = set.lock().unwrap_or_else(|e| e.into_inner());
  if g.contains(&vtab) {
    return false;
  }
  g.push(vtab);
  true
}

unsafe fn patch_factory(factory: *mut c_void) {
  if factory.is_null() {
    return;
  }
  let vtab = *(factory as *const usize);
  if vtab == 0 || !super::is_readable(vtab) {
    return;
  }
  let orig = *(vtab as *const usize).add(SLOT_CREATE_DEVICE);
  if super::is_executable(orig) && claim(&PATCHED_FACTORY, vtab) {
    ORIG_CREATE.lock().unwrap_or_else(|e| e.into_inner()).push((vtab, orig));
    let _ = super::write_slot(vtab, SLOT_CREATE_DEVICE, proxy_create_device as *const () as usize);
  }
  // An Ex factory has a second device entry point, and whether this object is
  // one is not something the caller knows -- `Direct3DCreate9` and
  // `Direct3DCreate9Ex` both funnel through here -- so ask the object.  QI fails
  // on a plain factory, which is what keeps the out-of-range write away from a
  // vtable that has no slot there.
  let obj = ManuallyDrop::new(IDirect3D9::from_raw(factory as *mut _));
  if obj.cast::<IDirect3D9Ex>().is_err() {
    return;
  }
  let orig_ex = *(vtab as *const usize).add(SLOT_CREATE_DEVICE_EX);
  if super::is_executable(orig_ex) && claim(&PATCHED_FACTORY_EX, vtab) {
    ORIG_CREATE_EX.lock().unwrap_or_else(|e| e.into_inner()).push((vtab, orig_ex));
    let _ = super::write_slot(vtab, SLOT_CREATE_DEVICE_EX, proxy_create_device_ex as *const () as usize);
  }
}

unsafe fn patch_device(device: *mut c_void) {
  if device.is_null() {
    return;
  }
  let vtab = *(device as *const usize);
  if vtab == 0 || !super::is_readable(vtab) {
    return;
  }
  if claim(&PATCHED_DEVICE, vtab) {
    let present = *(vtab as *const usize).add(SLOT_PRESENT);
    if super::is_executable(present) {
      ORIG_PRESENT.lock().unwrap_or_else(|e| e.into_inner()).push((vtab, present));
      let _ = super::write_slot(vtab, SLOT_PRESENT, hook_present as *const () as usize);
      let reset = *(vtab as *const usize).add(SLOT_RESET);
      if super::is_executable(reset) {
        ORIG_RESET.lock().unwrap_or_else(|e| e.into_inner()).push((vtab, reset));
        let _ = super::write_slot(vtab, SLOT_RESET, hook_reset as *const () as usize);
      }
    }
  }
  // An Ex device presents through `PresentEx`, so hooking `Present` alone would
  // let a Direct3D9Ex target drive the swapchain right past the overlay.  The QI
  // is what says this really is one: it is the only thing keeping the write at
  // `SLOT_PRESENT_EX` -- past the end of a plain `IDirect3DDevice9` vtable on
  // Windows -- away from devices that have no such method.
  let obj = ManuallyDrop::new(IDirect3DDevice9::from_raw(device as *mut _));
  if obj.cast::<IDirect3DDevice9Ex>().is_err() {
    return;
  }
  if !claim(&PATCHED_DEVICE_EX, vtab) {
    return;
  }
  let present_ex = *(vtab as *const usize).add(SLOT_PRESENT_EX);
  if super::is_executable(present_ex) {
    ORIG_PRESENT_EX.lock().unwrap_or_else(|e| e.into_inner()).push((vtab, present_ex));
    let _ = super::write_slot(vtab, SLOT_PRESENT_EX, hook_present_ex as *const () as usize);
    let reset_ex = *(vtab as *const usize).add(SLOT_RESET_EX);
    if super::is_executable(reset_ex) {
      ORIG_RESET_EX.lock().unwrap_or_else(|e| e.into_inner()).push((vtab, reset_ex));
      let _ = super::write_slot(vtab, SLOT_RESET_EX, hook_reset_ex as *const () as usize);
    }
  }
}

/// Look up the original pointer saved for `vtab`, or 0 if none was saved.
fn original(table: &Mutex<Vec<(usize, usize)>>, vtab: usize) -> usize {
  table.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(v, _)| *v == vtab).map(|&(_, f)| f).unwrap_or(0)
}

/// Draw the overlay ahead of the target's own present, once per present call.
///
/// Split out because `Present` and `PresentEx` are the same five lines with a
/// different arity on the way back.
fn before_present(this: *mut c_void) {
  let _inflight = crate::Inflight::enter();
  if super::selftest_active() {
    super::selftest_hit();
  } else {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| frame(this)));
  }
}

type CreateDeviceFn = unsafe extern "system" fn(*mut c_void, u32, i32, HWND, u32, *mut c_void, *mut *mut c_void) -> HRESULT;
type CreateDeviceExFn =
  unsafe extern "system" fn(*mut c_void, u32, i32, HWND, u32, *mut c_void, *mut c_void, *mut *mut c_void) -> HRESULT;
type PresentFn = unsafe extern "system" fn(*mut c_void, *const RECT, *const RECT, HWND, *const c_void) -> HRESULT;
type PresentExFn = unsafe extern "system" fn(*mut c_void, *const RECT, *const RECT, HWND, *const c_void, u32) -> HRESULT;
type ResetFn = unsafe extern "system" fn(*mut c_void, *mut c_void) -> HRESULT;
type ResetExFn = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void) -> HRESULT;

unsafe extern "system" fn proxy_create_device(
  this: *mut c_void,
  adapter: u32,
  devicetype: i32,
  hwnd: HWND,
  behavior: u32,
  params: *mut c_void,
  ppdevice: *mut *mut c_void,
) -> HRESULT {
  let orig = original(&ORIG_CREATE, *(this as *const usize));
  if orig == 0 {
    return HRESULT(0x80004005u32 as i32);
  }
  let real: CreateDeviceFn = transmute(orig);
  let hr = real(this, adapter, devicetype, hwnd, behavior, params, ppdevice);
  if hr.is_ok() && !ppdevice.is_null() && !(*ppdevice).is_null() {
    patch_device(*ppdevice);
  }
  hr
}

unsafe extern "system" fn proxy_create_device_ex(
  this: *mut c_void,
  adapter: u32,
  devicetype: i32,
  hwnd: HWND,
  behavior: u32,
  params: *mut c_void,
  mode: *mut c_void,
  ppdevice: *mut *mut c_void,
) -> HRESULT {
  let orig = original(&ORIG_CREATE_EX, *(this as *const usize));
  if orig == 0 {
    return HRESULT(0x80004005u32 as i32);
  }
  let real: CreateDeviceExFn = transmute(orig);
  let hr = real(this, adapter, devicetype, hwnd, behavior, params, mode, ppdevice);
  if hr.is_ok() && !ppdevice.is_null() && !(*ppdevice).is_null() {
    patch_device(*ppdevice);
  }
  hr
}

unsafe extern "system" fn hook_present(this: *mut c_void, src: *const RECT, dst: *const RECT, hwnd: HWND, dirty: *const c_void) -> HRESULT {
  before_present(this);
  let orig = original(&ORIG_PRESENT, *(this as *const usize));
  match orig {
    0 => HRESULT(0x80004005u32 as i32),
    addr => transmute::<usize, PresentFn>(addr)(this, src, dst, hwnd, dirty),
  }
}

unsafe extern "system" fn hook_present_ex(
  this: *mut c_void,
  src: *const RECT,
  dst: *const RECT,
  hwnd: HWND,
  dirty: *const c_void,
  flags: u32,
) -> HRESULT {
  before_present(this);
  let orig = original(&ORIG_PRESENT_EX, *(this as *const usize));
  match orig {
    0 => HRESULT(0x80004005u32 as i32),
    addr => transmute::<usize, PresentExFn>(addr)(this, src, dst, hwnd, dirty, flags),
  }
}

/// Drop the renderer before a reset recycles every `D3DPOOL_DEFAULT` resource,
/// so nothing is used after invalidation.
fn drop_renderer(this: *mut c_void) {
  with_render9(|st| {
    if st.device == this as usize {
      st.renderer = None;
      st.device = 0;
      st.bind_failures = 0;
    }
  });
}

unsafe extern "system" fn hook_reset(this: *mut c_void, params: *mut c_void) -> HRESULT {
  drop_renderer(this);
  let orig = original(&ORIG_RESET, *(this as *const usize));
  match orig {
    0 => HRESULT(0x80004005u32 as i32),
    addr => transmute::<usize, ResetFn>(addr)(this, params),
  }
}

unsafe extern "system" fn hook_reset_ex(this: *mut c_void, params: *mut c_void, mode: *mut c_void) -> HRESULT {
  drop_renderer(this);
  let orig = original(&ORIG_RESET_EX, *(this as *const usize));
  match orig {
    0 => HRESULT(0x80004005u32 as i32),
    addr => transmute::<usize, ResetExFn>(addr)(this, params, mode),
  }
}

fn with_render9<T>(f: impl FnOnce(&mut State9) -> T) -> T {
  let mut guard = RENDER9.lock().unwrap_or_else(|e| e.into_inner());
  f(guard.get_or_insert_with(State9::default))
}

// --------------------------------------------------------------- frame driver

fn frame(device: *mut c_void) {
  if !crate::ENABLED.load(std::sync::atomic::Ordering::Acquire) {
    return;
  }
  crate::model::refresh();
  with_render9(|st| {
    if !crate::ENABLED.load(std::sync::atomic::Ordering::Acquire) {
      return;
    }
    if st.renderer.is_none() || st.device != device as usize {
      if st.bind_failures >= BIND_ATTEMPTS {
        return;
      }
      let sized = unsafe {
        let dev = ManuallyDrop::new(IDirect3DDevice9::from_raw(device as *mut _));
        target_size(&dev)
      };
      let Some((hwnd, extent)) = sized else {
        st.bind_failures += 1;
        return;
      };
      let ctx = st.frame.context();
      match unsafe { Renderer::bind(device, hwnd, extent, ctx) } {
        Ok(r) => {
          st.renderer = Some(r);
          st.device = device as usize;
          st.bind_failures = 0;
        }
        Err(e) => {
          st.bind_failures += 1;
          if st.bind_failures == 1 {
            note("overlay/dx: d3d9 bind failed: ");
            note(e);
            note("\n");
          }
          return;
        }
      }
    }
    let State9 { frame, renderer, .. } = st;
    let Some(rend) = renderer.as_mut() else { return };
    let hwnd = rend.hwnd();
    let extent = rend.extent();
    let _ = frame.run(hwnd, extent, |ctx| unsafe { rend.draw(ctx.render()) });
  });
}

unsafe fn target_size(device: &IDirect3DDevice9) -> Option<(HWND, [u32; 2])> {
  let mut cp = D3DDEVICE_CREATION_PARAMETERS::default();
  device.GetCreationParameters(&mut cp).ok()?;
  let sc = device.GetSwapChain(0).ok()?;
  let bb = sc.GetBackBuffer(0, D3DBACKBUFFER_TYPE_MONO).ok()?;
  let mut desc = D3DSURFACE_DESC::default();
  bb.GetDesc(&mut desc).ok()?;
  if desc.Width == 0 || desc.Height == 0 {
    return None;
  }
  Some((cp.hFocusWindow, [desc.Width, desc.Height]))
}

// ------------------------------------------------------------------- probe

/// Patch the device classes the target is about to use, and prove a hook fires.
///
/// Two passes, because `IDirect3DDevice9` and `IDirect3DDevice9Ex` are separate
/// classes with separate vtables.  The forwarders only run on a static import, a
/// target is free to reach these through `GetProcAddress`, and the class-level
/// patch below is what covers that case either way.
///
/// Returns whether the overlay got a present to call back into.
pub(crate) fn probe() -> bool {
  unsafe {
    let Some(hwnd) = create_probe_window() else { return false };
    // Both passes run even when the first one already hit: they patch two
    // halves of what may be the same vtable (see `claim`), and on Windows the
    // two device classes are distinct enough that neither covers the other.
    let plain = probe_plain(hwnd);
    let ex = probe_ex(hwnd);
    destroy_probe_window(hwnd);
    if !(plain || ex) {
      note("overlay/dx: d3d9 probe: no present reached the overlay\n");
    }
    plain || ex
  }
}

/// The `Direct3DCreate9` / `Present` pass.
fn probe_plain(hwnd: HWND) -> bool {
  unsafe {
    let Some(addr) = crate::win32::module(c"d3d9.dll").and_then(|h| crate::win32::proc(h, c"Direct3DCreate9")) else {
      return false;
    };
    let real: unsafe extern "system" fn(u32) -> *mut c_void = transmute(addr);
    let raw = real(D3D_SDK_VERSION);
    if raw.is_null() {
      return false;
    }
    let d3d = ManuallyDrop::new(IDirect3D9::from_raw(raw as *mut _));
    let mut dev: Option<IDirect3DDevice9> = None;
    for behavior in [D3DCREATE_SOFTWARE_VERTEXPROCESSING, D3DCREATE_HARDWARE_VERTEXPROCESSING] {
      let mut params = present_params(hwnd);
      if d3d.CreateDevice(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hwnd, behavior as u32, &mut params, &mut dev).is_ok() && dev.is_some() {
        break;
      }
    }
    let Some(device) = dev else { return false };
    patch_device(device.as_raw() as *mut c_void);
    super::selftest_arm();
    let _ = device.Present(null(), null(), HWND::default(), null());
    let hits = super::selftest_disarm();
    drop(device);
    hits > 0
  }
}

/// The `Direct3DCreate9Ex` / `PresentEx` pass.
///
/// `PresentEx` sits at a different slot from `Present`, so the plain pass leaves
/// a Direct3D9Ex target driving the swapchain straight past the overlay — and a
/// target that created its device before the injection never reaches the
/// forwarder's factory patch either.  Patching the `IDirect3DDevice9Ex` class
/// here is what covers both.
fn probe_ex(hwnd: HWND) -> bool {
  unsafe {
    let Some(addr) = crate::win32::module(c"d3d9.dll").and_then(|h| crate::win32::proc(h, c"Direct3DCreate9Ex")) else {
      return false;
    };
    let real: unsafe extern "system" fn(u32, *mut *mut c_void) -> HRESULT = transmute(addr);
    let mut raw: *mut c_void = null_mut();
    if real(D3D_SDK_VERSION, &mut raw).is_err() || raw.is_null() {
      return false;
    }
    let d3d = ManuallyDrop::new(IDirect3D9::from_raw(raw as *mut _));
    let Ok(ex) = d3d.cast::<IDirect3D9Ex>() else { return false };
    let mut dev: Option<IDirect3DDevice9Ex> = None;
    for behavior in [D3DCREATE_SOFTWARE_VERTEXPROCESSING, D3DCREATE_HARDWARE_VERTEXPROCESSING] {
      let mut params = present_params(hwnd);
      // A windowed creation takes no fullscreen display mode.
      if ex.CreateDeviceEx(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hwnd, behavior as u32, &mut params, null_mut(), &mut dev).is_ok()
        && dev.is_some()
      {
        break;
      }
    }
    let Some(device) = dev else { return false };
    patch_device(device.as_raw() as *mut c_void);
    super::selftest_arm();
    let _ = device.PresentEx(null(), null(), HWND::default(), null(), 0);
    let hits = super::selftest_disarm();
    drop(device);
    drop(ex);
    hits > 0
  }
}

pub(crate) fn shutdown() {
  for (slot, table) in [
    (SLOT_CREATE_DEVICE, &ORIG_CREATE),
    (SLOT_CREATE_DEVICE_EX, &ORIG_CREATE_EX),
    (SLOT_PRESENT, &ORIG_PRESENT),
    (SLOT_PRESENT_EX, &ORIG_PRESENT_EX),
    (SLOT_RESET, &ORIG_RESET),
    (SLOT_RESET_EX, &ORIG_RESET_EX),
  ] {
    for (vtab, orig) in std::mem::take(&mut *table.lock().unwrap_or_else(|e| e.into_inner())) {
      let _ = super::write_slot(vtab, slot, orig);
    }
  }
  PATCHED_FACTORY.lock().unwrap_or_else(|e| e.into_inner()).clear();
  PATCHED_FACTORY_EX.lock().unwrap_or_else(|e| e.into_inner()).clear();
  PATCHED_DEVICE.lock().unwrap_or_else(|e| e.into_inner()).clear();
  PATCHED_DEVICE_EX.lock().unwrap_or_else(|e| e.into_inner()).clear();
  *RENDER9.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

unsafe fn present_params(hwnd: HWND) -> D3DPRESENT_PARAMETERS {
  D3DPRESENT_PARAMETERS {
    BackBufferWidth: 64,
    BackBufferHeight: 64,
    BackBufferFormat: D3DFMT_X8R8G8B8,
    BackBufferCount: 1,
    MultiSampleType: D3DMULTISAMPLE_NONE,
    MultiSampleQuality: 0,
    SwapEffect: D3DSWAPEFFECT_DISCARD,
    hDeviceWindow: hwnd,
    Windowed: windows::core::BOOL(1),
    EnableAutoDepthStencil: windows::core::BOOL(0),
    AutoDepthStencilFormat: D3DFMT_UNKNOWN,
    Flags: 0,
    FullScreen_RefreshRateInHz: 0,
    PresentationInterval: 0,
  }
}

unsafe fn create_probe_window() -> Option<HWND> {
  let hinstance = HINSTANCE(crate::win32::exe_instance());
  let class = w!("MuramasaD3D9Probe");
  let wc = WNDCLASSEXW {
    cbSize: size_of::<WNDCLASSEXW>() as u32,
    lpfnWndProc: Some(probe_wnd_proc),
    hInstance: hinstance,
    lpszClassName: class,
    ..Default::default()
  };
  if RegisterClassExW(&wc) == 0 {
    let _ = GetLastError();
  }
  CreateWindowExW(WINDOW_EX_STYLE(0), class, w!("Muramasa d3d9 probe"), WS_OVERLAPPED, 0, 0, 64, 64, None, None, Some(hinstance), None).ok()
}

unsafe fn destroy_probe_window(hwnd: HWND) {
  let _ = DestroyWindow(hwnd);
}

unsafe extern "system" fn probe_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
  DefWindowProcW(hwnd, msg, wparam, lparam)
}

// ----------------------------------------------------------------- renderer

#[repr(C)]
#[derive(Clone, Copy)]
struct Vert {
  x: f32,
  y: f32,
  z: f32,
  rhw: f32,
  color: u32,
  u: f32,
  v: f32,
}

pub(crate) struct Renderer {
  device: ManuallyDrop<IDirect3DDevice9>,
  hwnd: HWND,
  extent: [u32; 2],
  font_tex_id: TextureId,
  font: IDirect3DTexture9,
  vb: IDirect3DVertexBuffer9,
  ib: IDirect3DIndexBuffer9,
  vb_bytes: u32,
  ib_bytes: u32,
}

impl Renderer {
  unsafe fn bind(device_raw: *mut c_void, hwnd: HWND, extent: [u32; 2], ctx: &mut imgui::Context) -> Result<Self, &'static str> {
    let device = ManuallyDrop::new(IDirect3DDevice9::from_raw(device_raw as *mut _));
    // Copy the atlas out of the ImGui borrow before touching `ctx.fonts()`
    // again to publish the texture id.
    let (width, height, pixels) = {
      let tex = ctx.fonts().build_rgba32_texture();
      (tex.width, tex.height, tex.data.to_vec())
    };
    let mut font = None;
    // `D3DPOOL_MANAGED` does not exist on a `IDirect3DDevice9Ex` device --
    // `CreateTexture` just returns `D3DERR_INVALIDCALL` there -- so the atlas
    // goes in the default pool as a dynamic texture, which both accept.  It is
    // written once and then only sampled, and `hook_reset` drops the whole
    // renderer before a reset recycles the pool anyway.
    device
      .CreateTexture(
        width,
        height,
        1,
        D3DUSAGE_DYNAMIC as u32,
        D3DFMT_A8R8G8B8,
        D3DPOOL_DEFAULT,
        &mut font,
        null_mut(),
      )
      .map_err(|_| "CreateTexture failed")?;
    let font = font.ok_or("null font texture")?;
    {
      let mut locked = D3DLOCKED_RECT::default();
      font
        .LockRect(0, &mut locked, null(), D3DLOCK_DISCARD as u32)
        .map_err(|_| "font LockRect failed")?;
      let pitch = locked.Pitch as usize;
      let dst = locked.pBits as *mut u8;
      let src = pixels.as_ptr();
      for y in 0..(height as usize) {
        let d = dst.add(y * pitch);
        std::ptr::copy_nonoverlapping(src.add(y * (width as usize) * 4), d, (width as usize) * 4);
      }
      let _ = font.UnlockRect(0);
    }
    let font_tex_id = TextureId::new(font.as_raw() as usize);
    ctx.fonts().tex_id = font_tex_id;
    let device_ref: &IDirect3DDevice9 = &device;
    let vb = create_vb(device_ref, INITIAL_VB_BYTES)?;
    let ib = create_ib(device_ref, INITIAL_IB_BYTES)?;
    trace::once(BOUND, "overlay/dx: bound (d3d9)\n");
    Ok(Self {
      device,
      hwnd,
      extent,
      font_tex_id,
      font,
      vb,
      ib,
      vb_bytes: INITIAL_VB_BYTES,
      ib_bytes: INITIAL_IB_BYTES,
    })
  }

  pub(crate) fn hwnd(&self) -> HWND {
    self.hwnd
  }

  pub(crate) fn extent(&self) -> [f32; 2] {
    [self.extent[0] as f32, self.extent[1] as f32]
  }

  pub(crate) unsafe fn draw(&mut self, data: &DrawData) -> bool {
    if data.display_size[0] <= 0.0 || data.display_size[1] <= 0.0 {
      return false;
    }
    let saved = self.save_state();
    self.set_pipeline();
    if !self.upload_all(data) {
      self.restore_state(&saved);
      return false;
    }
    let scale_x = self.extent[0] as f32 / data.display_size[0];
    let scale_y = self.extent[1] as f32 / data.display_size[1];
    let dp = data.display_pos;
    let _ = self.device.SetStreamSource(0, &self.vb, 0, VERTEX_STRIDE);
    let _ = self.device.SetIndices(&self.ib);
    let mut vb_base: usize = 0;
    let mut ib_base: usize = 0;
    for list in data.draw_lists() {
      let vcount = list.vtx_buffer().len() as u32;
      for cmd in list.commands() {
        match cmd {
          DrawCmd::Elements { count, cmd_params } => {
            if cmd_params.texture_id != self.font_tex_id {
              continue;
            }
            let clip = cmd_params.clip_rect;
            let x0 = ((clip[0] - dp[0]) * scale_x).floor().max(0.0) as i64;
            let y0 = ((clip[1] - dp[1]) * scale_y).floor().max(0.0) as i64;
            let x1 = ((clip[2] - dp[0]) * scale_x).floor().min(self.extent[0] as f32) as i64;
            let y1 = ((clip[3] - dp[1]) * scale_y).floor().min(self.extent[1] as f32) as i64;
            if x1 <= x0 || y1 <= y0 {
              continue;
            }
            let r = RECT { left: x0 as i32, top: y0 as i32, right: x1 as i32, bottom: y1 as i32 };
            let _ = self.device.SetScissorRect(&r);
            let start = (ib_base + cmd_params.idx_offset) as u32;
            let _ = self.device.DrawIndexedPrimitive(D3DPT_TRIANGLELIST, vb_base as i32, 0, vcount, start, count as u32 / 3);
          }
          DrawCmd::ResetRenderState => self.set_pipeline(),
          DrawCmd::RawCallback { callback, raw_cmd } => unsafe {
            (callback)(null(), raw_cmd);
          },
        }
      }
      vb_base += list.vtx_buffer().len();
      ib_base += list.idx_buffer().len();
    }
    let _ = self.device.SetScissorRect(&saved.scissor);
    self.restore_state(&saved);
    true
  }

  unsafe fn set_pipeline(&mut self) {
    let _ = self.device.SetVertexShader(None::<&IDirect3DVertexShader9>);
    let _ = self.device.SetPixelShader(None::<&IDirect3DPixelShader9>);
    let _ = self.device.SetFVF(FVF);
    let vp = D3DVIEWPORT9 { X: 0, Y: 0, Width: self.extent[0], Height: self.extent[1], MinZ: 0.0, MaxZ: 1.0 };
    let _ = self.device.SetViewport(&vp);
    let _ = self.device.SetRenderState(D3DRS_ZENABLE, D3DZB_FALSE.0 as u32);
    let _ = self.device.SetRenderState(D3DRS_LIGHTING, 0);
    let _ = self.device.SetRenderState(D3DRS_CULLMODE, D3DCULL_NONE.0 as u32);
    let _ = self.device.SetRenderState(D3DRS_FOGENABLE, 0);
    let _ = self.device.SetRenderState(D3DRS_STENCILENABLE, 0);
    let _ = self.device.SetRenderState(D3DRS_ALPHATESTENABLE, 0);
    let _ = self.device.SetRenderState(D3DRS_ALPHABLENDENABLE, 1);
    let _ = self.device.SetRenderState(D3DRS_SRCBLEND, D3DBLEND_SRCALPHA.0 as u32);
    let _ = self.device.SetRenderState(D3DRS_DESTBLEND, D3DBLEND_INVSRCALPHA.0 as u32);
    let _ = self.device.SetRenderState(D3DRS_BLENDOP, D3DBLENDOP_ADD.0 as u32);
    let _ = self.device.SetRenderState(D3DRS_SCISSORTESTENABLE, 1);
    let _ = self.device.SetRenderState(D3DRS_COLORWRITEENABLE, 0xf);
    let _ = self.device.SetTextureStageState(0, D3DTSS_COLOROP, D3DTOP_MODULATE.0 as u32);
    let _ = self.device.SetTextureStageState(0, D3DTSS_COLORARG1, D3DTA_TEXTURE);
    let _ = self.device.SetTextureStageState(0, D3DTSS_COLORARG2, D3DTA_DIFFUSE);
    let _ = self.device.SetTextureStageState(0, D3DTSS_ALPHAOP, D3DTOP_MODULATE.0 as u32);
    let _ = self.device.SetTextureStageState(0, D3DTSS_ALPHAARG1, D3DTA_TEXTURE);
    let _ = self.device.SetTextureStageState(0, D3DTSS_ALPHAARG2, D3DTA_DIFFUSE);
    let _ = self.device.SetSamplerState(0, D3DSAMP_ADDRESSU, D3DTADDRESS_CLAMP.0 as u32);
    let _ = self.device.SetSamplerState(0, D3DSAMP_ADDRESSV, D3DTADDRESS_CLAMP.0 as u32);
    let _ = self.device.SetSamplerState(0, D3DSAMP_ADDRESSW, D3DTADDRESS_CLAMP.0 as u32);
    let _ = self.device.SetSamplerState(0, D3DSAMP_MAGFILTER, D3DTEXF_LINEAR.0 as u32);
    let _ = self.device.SetSamplerState(0, D3DSAMP_MINFILTER, D3DTEXF_LINEAR.0 as u32);
    let _ = self.device.SetSamplerState(0, D3DSAMP_MIPFILTER, D3DTEXF_LINEAR.0 as u32);
    let base: Result<IDirect3DBaseTexture9, _> = self.font.cast();
    if let Ok(base) = base {
      let _ = self.device.SetTexture(0, &base);
    }
  }

  unsafe fn upload_all(&mut self, data: &DrawData) -> bool {
    let total_v = data.total_vtx_count as usize;
    let total_i = data.total_idx_count as usize;
    if total_v == 0 || total_i == 0 {
      return true;
    }
    let need_vb = (total_v * VERTEX_STRIDE as usize) as u32;
    let need_ib = (total_i * 2) as u32;
    if need_vb > self.vb_bytes && !self.grow_vb(need_vb) {
      return false;
    }
    if need_ib > self.ib_bytes && !self.grow_ib(need_ib) {
      return false;
    }
    let mut ptr: *mut c_void = null_mut();
    if self.vb.Lock(0, 0, &mut ptr, D3DLOCK_DISCARD as u32).is_err() {
      return false;
    }
    let dst = ptr as *mut Vert;
    let mut vpos: usize = 0;
    for list in data.draw_lists() {
      for v in list.vtx_buffer() {
        if vpos >= total_v {
          break;
        }
        let c = v.col;
        let color = (c[3] as u32) << 24 | (c[0] as u32) << 16 | (c[1] as u32) << 8 | c[2] as u32;
        let d = dst.add(vpos);
        (*d).x = v.pos[0];
        (*d).y = v.pos[1];
        (*d).z = 0.0;
        (*d).rhw = 1.0;
        (*d).color = color;
        (*d).u = v.uv[0];
        (*d).v = v.uv[1];
        vpos += 1;
      }
    }
    let _ = self.vb.Unlock();
    let mut iptr: *mut c_void = null_mut();
    if self.ib.Lock(0, 0, &mut iptr, D3DLOCK_DISCARD as u32).is_err() {
      return false;
    }
    let idst = iptr as *mut u16;
    let mut ipos: usize = 0;
    for list in data.draw_lists() {
      let idxs = list.idx_buffer();
      let c = idxs.len();
      std::ptr::copy_nonoverlapping(idxs.as_ptr(), idst.add(ipos), c);
      ipos += c;
    }
    let _ = self.ib.Unlock();
    vpos == total_v && ipos == total_i
  }

  unsafe fn grow_vb(&mut self, need: u32) -> bool {
    let mut bytes = self.vb_bytes.saturating_mul(2).max(need);
    if bytes == 0 {
      bytes = need;
    }
    match create_vb(&self.device, bytes) {
      Ok(vb) => {
        self.vb = vb;
        self.vb_bytes = bytes;
        true
      }
      Err(_) => false,
    }
  }

  unsafe fn grow_ib(&mut self, need: u32) -> bool {
    let mut bytes = self.ib_bytes.saturating_mul(2).max(need);
    if bytes == 0 {
      bytes = need;
    }
    match create_ib(&self.device, bytes) {
      Ok(ib) => {
        self.ib = ib;
        self.ib_bytes = bytes;
        true
      }
      Err(_) => false,
    }
  }

  unsafe fn save_state(&self) -> Saved {
    let mut saved = Saved::default();
    let _ = self.device.GetFVF(&mut saved.fvf);
    let _ = self.device.GetViewport(&mut saved.viewport);
    let _ = self.device.GetScissorRect(&mut saved.scissor);
    let _ = self.device.GetStreamSource(0, &mut saved.stream, &mut saved.stream_offset, &mut saved.stream_stride);
    saved.indices = self.device.GetIndices().ok();
    saved.texture0 = self.device.GetTexture(0).ok();
    saved.vertex_shader = self.device.GetVertexShader().ok();
    saved.pixel_shader = self.device.GetPixelShader().ok();
    for (i, state) in RENDER_STATES.iter().enumerate() {
      let mut v: u32 = 0;
      let _ = self.device.GetRenderState(*state, &mut v);
      saved.render_states[i] = v;
    }
    for (i, state) in TEX_STATES.iter().enumerate() {
      let mut v: u32 = 0;
      let _ = self.device.GetTextureStageState(0, *state, &mut v);
      saved.tex_states[i] = v;
    }
    for (i, state) in SAMP_STATES.iter().enumerate() {
      let mut v: u32 = 0;
      let _ = self.device.GetSamplerState(0, *state, &mut v);
      saved.samp_states[i] = v;
    }
    saved
  }

  unsafe fn restore_state(&self, saved: &Saved) {
    let _ = self.device.SetFVF(saved.fvf);
    let _ = self.device.SetViewport(&saved.viewport);
    let _ = self.device.SetScissorRect(&saved.scissor);
    let _ = self.device.SetStreamSource(0, saved.stream.as_ref(), saved.stream_offset, saved.stream_stride);
    let _ = self.device.SetIndices(saved.indices.as_ref());
    let _ = self.device.SetTexture(0, saved.texture0.as_ref());
    let _ = self.device.SetVertexShader(saved.vertex_shader.as_ref());
    let _ = self.device.SetPixelShader(saved.pixel_shader.as_ref());
    for (i, state) in RENDER_STATES.iter().enumerate() {
      let _ = self.device.SetRenderState(*state, saved.render_states[i]);
    }
    for (i, state) in TEX_STATES.iter().enumerate() {
      let _ = self.device.SetTextureStageState(0, *state, saved.tex_states[i]);
    }
    for (i, state) in SAMP_STATES.iter().enumerate() {
      let _ = self.device.SetSamplerState(0, *state, saved.samp_states[i]);
    }
  }
}

const RENDER_STATES: [D3DRENDERSTATETYPE; 12] = [
  D3DRS_ZENABLE,
  D3DRS_LIGHTING,
  D3DRS_CULLMODE,
  D3DRS_FOGENABLE,
  D3DRS_STENCILENABLE,
  D3DRS_ALPHATESTENABLE,
  D3DRS_ALPHABLENDENABLE,
  D3DRS_SRCBLEND,
  D3DRS_DESTBLEND,
  D3DRS_BLENDOP,
  D3DRS_SCISSORTESTENABLE,
  D3DRS_COLORWRITEENABLE,
];

const TEX_STATES: [D3DTEXTURESTAGESTATETYPE; 6] = [
  D3DTSS_COLOROP,
  D3DTSS_COLORARG1,
  D3DTSS_COLORARG2,
  D3DTSS_ALPHAOP,
  D3DTSS_ALPHAARG1,
  D3DTSS_ALPHAARG2,
];

const SAMP_STATES: [D3DSAMPLERSTATETYPE; 6] = [
  D3DSAMP_ADDRESSU,
  D3DSAMP_ADDRESSV,
  D3DSAMP_ADDRESSW,
  D3DSAMP_MAGFILTER,
  D3DSAMP_MINFILTER,
  D3DSAMP_MIPFILTER,
];

struct Saved {
  fvf: u32,
  viewport: D3DVIEWPORT9,
  scissor: RECT,
  stream: Option<IDirect3DVertexBuffer9>,
  stream_offset: u32,
  stream_stride: u32,
  indices: Option<IDirect3DIndexBuffer9>,
  texture0: Option<IDirect3DBaseTexture9>,
  vertex_shader: Option<IDirect3DVertexShader9>,
  pixel_shader: Option<IDirect3DPixelShader9>,
  render_states: [u32; 12],
  tex_states: [u32; 6],
  samp_states: [u32; 6],
}

impl Default for Saved {
  fn default() -> Self {
    Self {
      fvf: 0,
      viewport: D3DVIEWPORT9::default(),
      scissor: RECT::default(),
      stream: None,
      stream_offset: 0,
      stream_stride: 0,
      indices: None,
      texture0: None,
      vertex_shader: None,
      pixel_shader: None,
      render_states: [0; 12],
      tex_states: [0; 6],
      samp_states: [0; 6],
    }
  }
}

unsafe fn create_vb(device: &IDirect3DDevice9, bytes: u32) -> Result<IDirect3DVertexBuffer9, &'static str> {
  let mut vb: Option<IDirect3DVertexBuffer9> = None;
  device
    .CreateVertexBuffer(bytes, (D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY) as u32, FVF, D3DPOOL_DEFAULT, &mut vb, null_mut())
    .map_err(|_| "CreateVertexBuffer failed")?;
  vb.ok_or("null vertex buffer")
}

unsafe fn create_ib(device: &IDirect3DDevice9, bytes: u32) -> Result<IDirect3DIndexBuffer9, &'static str> {
  let mut ib: Option<IDirect3DIndexBuffer9> = None;
  device
    .CreateIndexBuffer(bytes, (D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY) as u32, D3DFMT_INDEX16, D3DPOOL_DEFAULT, &mut ib, null_mut())
    .map_err(|_| "CreateIndexBuffer failed")?;
  ib.ok_or("null index buffer")
}