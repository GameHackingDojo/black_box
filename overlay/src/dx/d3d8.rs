//! D3D8 backend: a hand-rolled mirror of the D3D9 path (there is no `d3d8` in
//! the `windows` crate).  It hooks the factory's `CreateDevice` so the returned
//! device's `Present` can be hooked, then draws with the fixed-function
//! pipeline using pre-transformed vertices (`D3DFVF_XYZRHW`).
//!
//! Differences from D3D9 worth noting:
//!   * Fixed-function mode is selected with `SetVertexShader(FVF)`; D3D8 has no
//!     `SetFVF`.
//!   * `DrawIndexedPrimitive` has no base-vertex argument, so each draw list's
//!     vertex offset is applied through `SetIndices(_, BaseVertexIndex)`.
//!   * There is no scissor rect; clipping is done by shrinking the viewport per
//!     command.

#![allow(unsafe_op_in_unsafe_fn)]  // FFI-heavy backend; every call is already inside an `unsafe fn`.
use std::ffi::c_void;
use std::mem::{size_of, transmute, transmute_copy};
use std::ptr::{null, null_mut};
use std::sync::Mutex;

use imgui::{DrawCmd, DrawData, TextureId};
use windows::core::{w, HRESULT};
use windows::Win32::Foundation::{GetLastError, HINSTANCE, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::UI::WindowsAndMessaging::*;

use super::{trace, FrameCtx};
use crate::diag::note;

const VERTEX_STRIDE: u32 = 28;
const INITIAL_VB_BYTES: u32 = 256 * 1024;
const INITIAL_IB_BYTES: u32 = 64 * 1024;
const FVF: u32 = 0x144; // XYZRHW | DIFFUSE | TEX1
const BIND_ATTEMPTS: u32 = 3;
const BOUND: u32 = 1 << 4;

const D3D_SDK_VERSION: u32 = 220;
const D3DADAPTER_DEFAULT: u32 = 0;
const D3DDEVTYPE_HAL: i32 = 1;
const D3DCREATE_SOFTWARE_VERTEXPROCESSING: u32 = 0x20;
const D3DCREATE_HARDWARE_VERTEXPROCESSING: u32 = 0x40;
const D3DPOOL_DEFAULT: i32 = 0;
const D3DPOOL_MANAGED: i32 = 1;
const D3DUSAGE_DYNAMIC: u32 = 0x200;
const D3DUSAGE_WRITEONLY: u32 = 0x8;
const D3DLOCK_DISCARD: u32 = 0x2000;
const D3DFMT_UNKNOWN: u32 = 0;
const D3DFMT_A8R8G8B8: u32 = 21;
const D3DFMT_X8R8G8B8: u32 = 22;
const D3DFMT_INDEX16: u32 = 101;
const D3DSWAPEFFECT_DISCARD: i32 = 1;
const D3DMULTISAMPLE_NONE: i32 = 0;
const D3DBACKBUFFER_TYPE_MONO: i32 = 0;
const D3DPT_TRIANGLELIST: i32 = 4;

// IDirect3D8 / IDirect3DDevice8 vtable slots.
const SLOT_CREATE_DEVICE: usize = 15;
const SLOT_DEV_PRESENT: usize = 15;
const SLOT_DEV_RESET: usize = 14;
const SLOT_GET_CREATION_PARAMS: usize = 9;
const SLOT_GET_BACKBUFFER: usize = 16;
const SLOT_BEGIN_SCENE: usize = 34;
const SLOT_END_SCENE: usize = 35;
const SLOT_SET_VIEWPORT: usize = 40;
const SLOT_GET_VIEWPORT: usize = 41;
const SLOT_SET_RENDER_STATE: usize = 50;
const SLOT_GET_RENDER_STATE: usize = 51;
const SLOT_GET_TEXTURE: usize = 60;
const SLOT_SET_TEXTURE: usize = 61;
const SLOT_GET_TSS: usize = 62;
const SLOT_SET_TSS: usize = 63;
const SLOT_DRAW_INDEXED: usize = 71;
const SLOT_SET_VS: usize = 76;
const SLOT_GET_VS: usize = 77;
const SLOT_SET_STREAM: usize = 83;
const SLOT_GET_STREAM: usize = 84;
const SLOT_SET_INDICES: usize = 85;
const SLOT_GET_INDICES: usize = 86;
const SLOT_SET_PS: usize = 88;
const SLOT_GET_PS: usize = 89;
const SLOT_CREATE_TEXTURE: usize = 20;
const SLOT_CREATE_VB: usize = 23;
const SLOT_CREATE_IB: usize = 24;

// Resource vtable slots (all share the IUnknown trio at 0..=2).
const SLOT_RES_ADDREF: usize = 1;
const SLOT_RES_RELEASE: usize = 2;
const SLOT_SURFACE_GET_DESC: usize = 8;
const SLOT_VB_LOCK: usize = 11;
const SLOT_VB_UNLOCK: usize = 12;
const SLOT_TEX_LOCK: usize = 16;
const SLOT_TEX_UNLOCK: usize = 17;

// Render states.
const D3DRS_ZENABLE: i32 = 7;
const D3DRS_ALPHATESTENABLE: i32 = 15;
const D3DRS_SRCBLEND: i32 = 19;
const D3DRS_DESTBLEND: i32 = 20;
const D3DRS_CULLMODE: i32 = 22;
const D3DRS_ALPHABLENDENABLE: i32 = 27;
const D3DRS_FOGENABLE: i32 = 28;
const D3DRS_STENCILENABLE: i32 = 52;
const D3DRS_LIGHTING: i32 = 137;
const D3DRS_COLORWRITEENABLE: i32 = 168;
const D3DRS_BLENDOP: i32 = 171;

// Texture-stage states (D3D8 folds sampler states into these too).
const D3DTSS_COLOROP: i32 = 1;
const D3DTSS_COLORARG1: i32 = 2;
const D3DTSS_COLORARG2: i32 = 3;
const D3DTSS_ALPHAOP: i32 = 4;
const D3DTSS_ALPHAARG1: i32 = 5;
const D3DTSS_ALPHAARG2: i32 = 6;
const D3DTSS_ADDRESSU: i32 = 13;
const D3DTSS_ADDRESSV: i32 = 14;
const D3DTSS_MAGFILTER: i32 = 16;
const D3DTSS_MINFILTER: i32 = 17;
const D3DTSS_MIPFILTER: i32 = 18;
const D3DTSS_ADDRESSW: i32 = 25;

const D3DTOP_MODULATE: u32 = 4;
const D3DTA_TEXTURE: u32 = 2;
const D3DTA_DIFFUSE: u32 = 0;
const D3DBLEND_SRCALPHA: u32 = 5;
const D3DBLEND_INVSRCALPHA: u32 = 6;
const D3DBLENDOP_ADD: u32 = 1;
const D3DCULL_NONE: u32 = 1;
const D3DZB_FALSE: u32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Present {
  back_buffer_width: u32,
  back_buffer_height: u32,
  back_buffer_format: u32,
  back_buffer_count: u32,
  multisample_type: i32,
  swap_effect: i32,
  device_window: HWND,
  windowed: i32,
  enable_auto_depth_stencil: i32,
  auto_depth_stencil_format: u32,
  flags: u32,
  fullscreen_refresh_hz: u32,
  presentation_interval: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Viewport {
  x: u32,
  y: u32,
  width: u32,
  height: u32,
  min_z: f32,
  max_z: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CreationParams {
  adapter: u32,
  device_type: i32,
  focus_window: HWND,
  behavior_flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SurfaceDesc {
  format: u32,
  surface_type: i32,
  usage: u32,
  pool: i32,
  size: u32,
  multisample_type: i32,
  width: u32,
  height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LockedRect {
  pitch: i32,
  bits: *mut u8,
}

#[inline]
unsafe fn raw_fn<F: Copy>(this: *mut c_void, slot: usize) -> F {
  let vtable = *(this as *const usize);
  let addr = *(vtable as *const usize).add(slot);
  transmute_copy::<usize, F>(&addr)
}

type CreateDeviceFn = unsafe extern "system" fn(*mut c_void, u32, i32, HWND, u32, *mut Present, *mut *mut c_void) -> HRESULT;
type PresentFn = unsafe extern "system" fn(*mut c_void, *const RECT, *const RECT, HWND, *const c_void) -> HRESULT;
type ResetFn = unsafe extern "system" fn(*mut c_void, *mut Present) -> HRESULT;

static ORIG_CREATE: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static PATCHED_FACTORY: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static ORIG_PRESENT: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static ORIG_RESET: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static PATCHED_DEVICE: Mutex<Vec<usize>> = Mutex::new(Vec::new());

static RENDER8: Mutex<Option<State8>> = Mutex::new(None);

struct State8 {
  frame: FrameCtx,
  renderer: Option<Renderer>,
  device: usize,
  bind_failures: u32,
}

impl Default for State8 {
  fn default() -> Self {
    Self { frame: FrameCtx::new(), renderer: None, device: 0, bind_failures: 0 }
  }
}

// The render thread owns this; the `Mutex` is only to keep the frame state
// reachable from the hooked `Present`, which is called on that same thread.
unsafe impl Send for State8 {}

// ---------------------------------------------------------------- forwarders

#[unsafe(no_mangle)]
pub unsafe extern "system" fn Direct3DCreate8(sdkversion: u32) -> *mut c_void {
  let Some(addr) = crate::win32::module(c"d3d8.dll").and_then(|h| crate::win32::proc(h, c"Direct3DCreate8")) else {
    return null_mut();
  };
  let real: unsafe extern "system" fn(u32) -> *mut c_void = transmute(addr);
  let factory = real(sdkversion);
  if !factory.is_null() {
    patch_factory(factory);
  }
  factory
}

// ------------------------------------------------------------- hook plumbing

unsafe fn patch_factory(factory: *mut c_void) {
  if factory.is_null() {
    return;
  }
  let vtable = *(factory as *const usize);
  if vtable == 0 || !super::is_readable(vtable) {
    return;
  }
  {
    let mut g = PATCHED_FACTORY.lock().unwrap_or_else(|e| e.into_inner());
    if g.contains(&vtable) {
      return;
    }
    g.push(vtable);
  }
  let orig = *(vtable as *const usize).add(SLOT_CREATE_DEVICE);
  if !super::is_executable(orig) {
    return;
  }
  ORIG_CREATE.lock().unwrap_or_else(|e| e.into_inner()).push((vtable, orig));
  let _ = super::write_slot(vtable, SLOT_CREATE_DEVICE, proxy_create_device as *const () as usize);
}

unsafe fn patch_device(device: *mut c_void) {
  if device.is_null() {
    return;
  }
  let vtable = *(device as *const usize);
  if vtable == 0 || !super::is_readable(vtable) {
    return;
  }
  {
    let mut g = PATCHED_DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    if g.contains(&vtable) {
      return;
    }
    g.push(vtable);
  }
  let present = *(vtable as *const usize).add(SLOT_DEV_PRESENT);
  if !super::is_executable(present) {
    return;
  }
  ORIG_PRESENT.lock().unwrap_or_else(|e| e.into_inner()).push((vtable, present));
  let _ = super::write_slot(vtable, SLOT_DEV_PRESENT, hook_present as *const () as usize);
  let reset = *(vtable as *const usize).add(SLOT_DEV_RESET);
  if super::is_executable(reset) {
    ORIG_RESET.lock().unwrap_or_else(|e| e.into_inner()).push((vtable, reset));
    let _ = super::write_slot(vtable, SLOT_DEV_RESET, hook_reset as *const () as usize);
  }
}

unsafe extern "system" fn proxy_create_device(
  this: *mut c_void,
  adapter: u32,
  devicetype: i32,
  hwnd: HWND,
  behavior: u32,
  params: *mut Present,
  ppdevice: *mut *mut c_void,
) -> HRESULT {
  let vtable = *(this as *const usize);
  let orig = ORIG_CREATE.lock().unwrap_or_else(|e| e.into_inner())
    .iter().find(|(v, _)| *v == vtable).map(|&(_, f)| f).unwrap_or(0);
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

unsafe extern "system" fn hook_present(this: *mut c_void, src: *const RECT, dst: *const RECT, hwnd: HWND, dirty: *const c_void) -> HRESULT {
  let _inflight = crate::Inflight::enter();
  if super::selftest_active() {
    super::selftest_hit();
  } else {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| frame(this)));
  }
  let vtable = *(this as *const usize);
  let orig = ORIG_PRESENT.lock().unwrap_or_else(|e| e.into_inner())
    .iter().find(|(v, _)| *v == vtable).map(|&(_, f)| f).unwrap_or(0);
  match orig {
    0 => HRESULT(0x80004005u32 as i32),
    addr => transmute::<usize, PresentFn>(addr)(this, src, dst, hwnd, dirty),
  }
}

unsafe extern "system" fn hook_reset(this: *mut c_void, params: *mut Present) -> HRESULT {
  with_render8(|st| {
    if st.device == this as usize {
      st.renderer = None;
      st.device = 0;
      st.bind_failures = 0;
    }
  });
  let vtable = *(this as *const usize);
  let orig = ORIG_RESET.lock().unwrap_or_else(|e| e.into_inner())
    .iter().find(|(v, _)| *v == vtable).map(|&(_, f)| f).unwrap_or(0);
  match orig {
    0 => HRESULT(0x80004005u32 as i32),
    addr => transmute::<usize, ResetFn>(addr)(this, params),
  }
}

fn with_render8<T>(f: impl FnOnce(&mut State8) -> T) -> T {
  let mut guard = RENDER8.lock().unwrap_or_else(|e| e.into_inner());
  f(guard.get_or_insert_with(State8::default))
}

// --------------------------------------------------------------- frame driver

fn frame(device: *mut c_void) {
  if !crate::ENABLED.load(std::sync::atomic::Ordering::Acquire) {
    return;
  }
  crate::model::refresh();
  with_render8(|st| {
    if !crate::ENABLED.load(std::sync::atomic::Ordering::Acquire) {
      return;
    }
    if st.renderer.is_none() || st.device != device as usize {
      if st.bind_failures >= BIND_ATTEMPTS {
        return;
      }
      let sized = unsafe { target_size(device) };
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
            note("overlay/dx: d3d8 bind failed: ");
            note(e);
            note("\n");
          }
          return;
        }
      }
    }
    let State8 { frame, renderer, .. } = st;
    let Some(rend) = renderer.as_mut() else { return };
    let hwnd = rend.hwnd();
    let extent = rend.extent();
    let _ = frame.run(hwnd, extent, |ctx| unsafe { rend.draw(ctx.render()) });
  });
}

unsafe fn target_size(device: *mut c_void) -> Option<(HWND, [u32; 2])> {
  let get_params: unsafe extern "system" fn(*mut c_void, *mut CreationParams) -> HRESULT = raw_fn(device, SLOT_GET_CREATION_PARAMS);
  let mut cp = CreationParams::default();
  if get_params(device, &mut cp).is_err() {
    return None;
  }
  let get_backbuffer: unsafe extern "system" fn(*mut c_void, u32, i32, *mut *mut c_void) -> HRESULT = raw_fn(device, SLOT_GET_BACKBUFFER);
  let mut surface: *mut c_void = null_mut();
  if get_backbuffer(device, 0, D3DBACKBUFFER_TYPE_MONO, &mut surface).is_err() || surface.is_null() {
    return None;
  }
  let get_desc: unsafe extern "system" fn(*mut c_void, *mut SurfaceDesc) -> HRESULT = raw_fn(surface, SLOT_SURFACE_GET_DESC);
  let mut desc = SurfaceDesc::default();
  let ok = get_desc(surface, &mut desc).is_ok();
  release_raw(surface);
  if !ok || desc.width == 0 || desc.height == 0 {
    return None;
  }
  Some((cp.focus_window, [desc.width, desc.height]))
}

unsafe fn release_raw(obj: *mut c_void) {
  if obj.is_null() {
    return;
  }
  let release: unsafe extern "system" fn(*mut c_void) -> u32 = raw_fn(obj, SLOT_RES_RELEASE);
  release(obj);
}

// ------------------------------------------------------------------- probe

pub(crate) fn probe() -> bool {
  unsafe {
    let Some(addr) = crate::win32::module(c"d3d8.dll").and_then(|h| crate::win32::proc(h, c"Direct3DCreate8")) else {
      return false;
    };
    let real: unsafe extern "system" fn(u32) -> *mut c_void = transmute(addr);
    let factory = real(D3D_SDK_VERSION);
    if factory.is_null() {
      return false;
    }
    let Some(hwnd) = create_probe_window() else {
      release_raw(factory);
      return false;
    };
    let create_device: CreateDeviceFn = raw_fn(factory, SLOT_CREATE_DEVICE);
    let mut device: *mut c_void = null_mut();
    let mut ok = false;
    for behavior in [D3DCREATE_SOFTWARE_VERTEXPROCESSING, D3DCREATE_HARDWARE_VERTEXPROCESSING] {
      let mut params = present_params(hwnd);
      if create_device(factory, D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hwnd, behavior, &mut params, &mut device).is_ok() && !device.is_null() {
        ok = true;
        break;
      }
    }
    if ok {
      patch_device(device);
      super::selftest_arm();
      let present: PresentFn = raw_fn(device, SLOT_DEV_PRESENT);
      let _ = present(device, null(), null(), HWND::default(), null());
      let hits = super::selftest_disarm();
      ok = hits > 0;
      release_raw(device);
    }
    release_raw(factory);
    destroy_probe_window(hwnd);
    ok
  }
}

pub(crate) fn shutdown() {
  let factory = std::mem::take(&mut *ORIG_CREATE.lock().unwrap_or_else(|e| e.into_inner()));
  for (vtable, orig) in factory {
    let _ = super::write_slot(vtable, SLOT_CREATE_DEVICE, orig);
  }
  PATCHED_FACTORY.lock().unwrap_or_else(|e| e.into_inner()).clear();
  let present = std::mem::take(&mut *ORIG_PRESENT.lock().unwrap_or_else(|e| e.into_inner()));
  for (vtable, orig) in present {
    let _ = super::write_slot(vtable, SLOT_DEV_PRESENT, orig);
  }
  let reset = std::mem::take(&mut *ORIG_RESET.lock().unwrap_or_else(|e| e.into_inner()));
  for (vtable, orig) in reset {
    let _ = super::write_slot(vtable, SLOT_DEV_RESET, orig);
  }
  PATCHED_DEVICE.lock().unwrap_or_else(|e| e.into_inner()).clear();
  *RENDER8.lock().unwrap_or_else(|e| e.into_inner()) = None;
}

fn present_params(hwnd: HWND) -> Present {
  Present {
    back_buffer_width: 64,
    back_buffer_height: 64,
    back_buffer_format: D3DFMT_X8R8G8B8,
    back_buffer_count: 1,
    multisample_type: D3DMULTISAMPLE_NONE,
    swap_effect: D3DSWAPEFFECT_DISCARD,
    device_window: hwnd,
    windowed: 1,
    enable_auto_depth_stencil: 0,
    auto_depth_stencil_format: D3DFMT_UNKNOWN,
    flags: 0,
    fullscreen_refresh_hz: 0,
    presentation_interval: 0,
  }
}

unsafe fn create_probe_window() -> Option<HWND> {
  let hinstance = HINSTANCE(crate::win32::exe_instance());
  let class = w!("MuramasaD3D8Probe");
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
  CreateWindowExW(WINDOW_EX_STYLE(0), class, w!("Muramasa d3d8 probe"), WS_OVERLAPPED, 0, 0, 64, 64, None, None, Some(hinstance), None).ok()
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
  device: *mut c_void,
  hwnd: HWND,
  extent: [u32; 2],
  font_tex_id: TextureId,
  font: *mut c_void,
  vb: *mut c_void,
  ib: *mut c_void,
  vb_bytes: u32,
  ib_bytes: u32,
}

impl Renderer {
  unsafe fn bind(device_raw: *mut c_void, hwnd: HWND, extent: [u32; 2], ctx: &mut imgui::Context) -> Result<Self, &'static str> {
    let add_ref: unsafe extern "system" fn(*mut c_void) -> u32 = raw_fn(device_raw, SLOT_RES_ADDREF);
    add_ref(device_raw);

    // Copy the atlas out of the ImGui borrow before touching `ctx.fonts()` again.
    let (width, height, pixels) = {
      let atlas = ctx.fonts().build_rgba32_texture();
      (atlas.width, atlas.height, atlas.data.to_vec())
    };
    let create_texture: unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32, u32, i32, *mut *mut c_void) -> HRESULT = raw_fn(device_raw, SLOT_CREATE_TEXTURE);
    let mut font: *mut c_void = null_mut();
    if create_texture(device_raw, width, height, 1, 0, D3DFMT_A8R8G8B8, D3DPOOL_MANAGED, &mut font).is_err() || font.is_null() {
      release_raw(device_raw);
      return Err("CreateTexture failed");
    }
    let lock: unsafe extern "system" fn(*mut c_void, u32, *mut LockedRect, *const RECT, u32) -> HRESULT = raw_fn(font, SLOT_TEX_LOCK);
    let unlock: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = raw_fn(font, SLOT_TEX_UNLOCK);
    let mut locked = LockedRect { pitch: 0, bits: null_mut() };
    if lock(font, 0, &mut locked, null(), 0).is_err() {
      release_raw(font);
      release_raw(device_raw);
      return Err("font LockRect failed");
    }
    let pitch = locked.pitch as usize;
    for y in 0..(height as usize) {
      let dst = locked.bits.add(y * pitch);
      let src = pixels.as_ptr().add(y * (width as usize) * 4);
      std::ptr::copy_nonoverlapping(src, dst, (width as usize) * 4);
    }
    let _ = unlock(font, 0);
    let font_tex_id = TextureId::new(font as usize);
    ctx.fonts().tex_id = font_tex_id;

    let vb = match create_vb(device_raw, INITIAL_VB_BYTES) {
      Ok(vb) => vb,
      Err(e) => {
        release_raw(font);
        release_raw(device_raw);
        return Err(e);
      }
    };
    let ib = match create_ib(device_raw, INITIAL_IB_BYTES) {
      Ok(ib) => ib,
      Err(e) => {
        release_raw(vb);
        release_raw(font);
        release_raw(device_raw);
        return Err(e);
      }
    };
    trace::once(BOUND, "overlay/dx: bound (d3d8)\n");
    Ok(Self {
      device: device_raw,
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
    let begin: unsafe extern "system" fn(*mut c_void) -> HRESULT = raw_fn(self.device, SLOT_BEGIN_SCENE);
    let end: unsafe extern "system" fn(*mut c_void) -> HRESULT = raw_fn(self.device, SLOT_END_SCENE);
    if begin(self.device).is_err() {
      return false;
    }
    let saved = self.save_state();
    self.set_pipeline();
    if !self.upload_all(data) {
      self.restore_state(&saved);
      let _ = end(self.device);
      return false;
    }
    let scale_x = self.extent[0] as f32 / data.display_size[0];
    let scale_y = self.extent[1] as f32 / data.display_size[1];
    let dp = data.display_pos;
    let set_stream: unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_STREAM);
    let set_indices: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_INDICES);
    let draw_indexed: unsafe extern "system" fn(*mut c_void, i32, u32, u32, u32, u32) -> HRESULT = raw_fn(self.device, SLOT_DRAW_INDEXED);
    let set_viewport: unsafe extern "system" fn(*mut c_void, *const Viewport) -> HRESULT = raw_fn(self.device, SLOT_SET_VIEWPORT);
    let _ = set_stream(self.device, 0, self.vb, VERTEX_STRIDE);
    let mut vb_base: usize = 0;
    let mut ib_base: usize = 0;
    for list in data.draw_lists() {
      let vcount = list.vtx_buffer().len() as u32;
      let _ = set_indices(self.device, self.ib, vb_base as u32);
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
            let w = (x1 - x0).max(0) as u32;
            let h = (y1 - y0).max(0) as u32;
            if w == 0 || h == 0 {
              continue;
            }
            // D3D8 has no scissor rect; clip by shrinking the viewport.
            let vp = Viewport { x: x0 as u32, y: y0 as u32, width: w, height: h, min_z: 0.0, max_z: 1.0 };
            let _ = set_viewport(self.device, &vp);
            let start = (ib_base + cmd_params.idx_offset) as u32;
            let _ = draw_indexed(self.device, D3DPT_TRIANGLELIST, 0, vcount, start, count as u32 / 3);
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
    let _ = set_viewport(self.device, &saved.viewport);
    self.restore_state(&saved);
    let _ = end(self.device);
    true
  }

  unsafe fn set_pipeline(&mut self) {
    let set_vs: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_VS);
    let set_ps: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_PS);
    let set_viewport: unsafe extern "system" fn(*mut c_void, *const Viewport) -> HRESULT = raw_fn(self.device, SLOT_SET_VIEWPORT);
    let set_rs: unsafe extern "system" fn(*mut c_void, i32, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_RENDER_STATE);
    let set_tss: unsafe extern "system" fn(*mut c_void, u32, i32, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_TSS);
    let set_texture: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> HRESULT = raw_fn(self.device, SLOT_SET_TEXTURE);
    let _ = set_vs(self.device, FVF); // fixed-function selection
    let _ = set_ps(self.device, 0);
    let vp = Viewport { x: 0, y: 0, width: self.extent[0], height: self.extent[1], min_z: 0.0, max_z: 1.0 };
    let _ = set_viewport(self.device, &vp);
    let _ = set_rs(self.device, D3DRS_ZENABLE, D3DZB_FALSE);
    let _ = set_rs(self.device, D3DRS_LIGHTING, 0);
    let _ = set_rs(self.device, D3DRS_CULLMODE, D3DCULL_NONE);
    let _ = set_rs(self.device, D3DRS_FOGENABLE, 0);
    let _ = set_rs(self.device, D3DRS_STENCILENABLE, 0);
    let _ = set_rs(self.device, D3DRS_ALPHATESTENABLE, 0);
    let _ = set_rs(self.device, D3DRS_ALPHABLENDENABLE, 1);
    let _ = set_rs(self.device, D3DRS_SRCBLEND, D3DBLEND_SRCALPHA);
    let _ = set_rs(self.device, D3DRS_DESTBLEND, D3DBLEND_INVSRCALPHA);
    let _ = set_rs(self.device, D3DRS_BLENDOP, D3DBLENDOP_ADD);
    let _ = set_rs(self.device, D3DRS_COLORWRITEENABLE, 0xf);
    let _ = set_tss(self.device, 0, D3DTSS_COLOROP, D3DTOP_MODULATE);
    let _ = set_tss(self.device, 0, D3DTSS_COLORARG1, D3DTA_TEXTURE);
    let _ = set_tss(self.device, 0, D3DTSS_COLORARG2, D3DTA_DIFFUSE);
    let _ = set_tss(self.device, 0, D3DTSS_ALPHAOP, D3DTOP_MODULATE);
    let _ = set_tss(self.device, 0, D3DTSS_ALPHAARG1, D3DTA_TEXTURE);
    let _ = set_tss(self.device, 0, D3DTSS_ALPHAARG2, D3DTA_DIFFUSE);
    let _ = set_tss(self.device, 0, D3DTSS_ADDRESSU, 3); // D3DTADDRESS_CLAMP
    let _ = set_tss(self.device, 0, D3DTSS_ADDRESSV, 3);
    let _ = set_tss(self.device, 0, D3DTSS_ADDRESSW, 3);
    let _ = set_tss(self.device, 0, D3DTSS_MAGFILTER, 2); // D3DTEXF_LINEAR
    let _ = set_tss(self.device, 0, D3DTSS_MINFILTER, 2);
    let _ = set_tss(self.device, 0, D3DTSS_MIPFILTER, 2);
    let _ = set_texture(self.device, 0, self.font);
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
    let lock: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut u8, u32) -> HRESULT = raw_fn(self.vb, SLOT_VB_LOCK);
    let unlock: unsafe extern "system" fn(*mut c_void) -> HRESULT = raw_fn(self.vb, SLOT_VB_UNLOCK);
    let mut ptr: *mut u8 = null_mut();
    if lock(self.vb, 0, 0, &mut ptr, D3DLOCK_DISCARD).is_err() {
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
    let _ = unlock(self.vb);
    let ilock: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut u8, u32) -> HRESULT = raw_fn(self.ib, SLOT_VB_LOCK);
    let iunlock: unsafe extern "system" fn(*mut c_void) -> HRESULT = raw_fn(self.ib, SLOT_VB_UNLOCK);
    let mut iptr: *mut u8 = null_mut();
    if ilock(self.ib, 0, 0, &mut iptr, D3DLOCK_DISCARD).is_err() {
      return false;
    }
    let idst = iptr as *mut u16;
    let mut ipos: usize = 0;
    for list in data.draw_lists() {
      let idxs = list.idx_buffer();
      std::ptr::copy_nonoverlapping(idxs.as_ptr(), idst.add(ipos), idxs.len());
      ipos += idxs.len();
    }
    let _ = iunlock(self.ib);
    vpos == total_v && ipos == total_i
  }

  unsafe fn grow_vb(&mut self, need: u32) -> bool {
    let bytes = self.vb_bytes.saturating_mul(2).max(need);
    match create_vb(self.device, bytes) {
      Ok(vb) => {
        release_raw(self.vb);
        self.vb = vb;
        self.vb_bytes = bytes;
        true
      }
      Err(_) => false,
    }
  }

  unsafe fn grow_ib(&mut self, need: u32) -> bool {
    let bytes = self.ib_bytes.saturating_mul(2).max(need);
    match create_ib(self.device, bytes) {
      Ok(ib) => {
        release_raw(self.ib);
        self.ib = ib;
        self.ib_bytes = bytes;
        true
      }
      Err(_) => false,
    }
  }

  unsafe fn save_state(&self) -> Saved {
    let mut saved = Saved::default();
    let get_vs: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT = raw_fn(self.device, SLOT_GET_VS);
    let get_ps: unsafe extern "system" fn(*mut c_void, *mut u32) -> HRESULT = raw_fn(self.device, SLOT_GET_PS);
    let get_viewport: unsafe extern "system" fn(*mut c_void, *mut Viewport) -> HRESULT = raw_fn(self.device, SLOT_GET_VIEWPORT);
    let get_stream: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void, *mut u32) -> HRESULT = raw_fn(self.device, SLOT_GET_STREAM);
    let get_indices: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut u32) -> HRESULT = raw_fn(self.device, SLOT_GET_INDICES);
    let get_texture: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> HRESULT = raw_fn(self.device, SLOT_GET_TEXTURE);
    let get_rs: unsafe extern "system" fn(*mut c_void, i32, *mut u32) -> HRESULT = raw_fn(self.device, SLOT_GET_RENDER_STATE);
    let get_tss: unsafe extern "system" fn(*mut c_void, u32, i32, *mut u32) -> HRESULT = raw_fn(self.device, SLOT_GET_TSS);
    let _ = get_vs(self.device, &mut saved.vertex_shader);
    let _ = get_ps(self.device, &mut saved.pixel_shader);
    let _ = get_viewport(self.device, &mut saved.viewport);
    let _ = get_stream(self.device, 0, &mut saved.stream, &mut saved.stream_stride);
    let _ = get_indices(self.device, &mut saved.indices, &mut saved.base_vertex);
    let _ = get_texture(self.device, 0, &mut saved.texture0);
    for (i, state) in RENDER_STATES.iter().enumerate() {
      let _ = get_rs(self.device, *state, &mut saved.render_states[i]);
    }
    for (i, state) in TEX_STATES.iter().enumerate() {
      let _ = get_tss(self.device, 0, *state, &mut saved.tex_states[i]);
    }
    saved
  }

  unsafe fn restore_state(&self, saved: &Saved) {
    let set_vs: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_VS);
    let set_ps: unsafe extern "system" fn(*mut c_void, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_PS);
    let set_viewport: unsafe extern "system" fn(*mut c_void, *const Viewport) -> HRESULT = raw_fn(self.device, SLOT_SET_VIEWPORT);
    let set_stream: unsafe extern "system" fn(*mut c_void, u32, *mut c_void, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_STREAM);
    let set_indices: unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_INDICES);
    let set_texture: unsafe extern "system" fn(*mut c_void, u32, *mut c_void) -> HRESULT = raw_fn(self.device, SLOT_SET_TEXTURE);
    let set_rs: unsafe extern "system" fn(*mut c_void, i32, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_RENDER_STATE);
    let set_tss: unsafe extern "system" fn(*mut c_void, u32, i32, u32) -> HRESULT = raw_fn(self.device, SLOT_SET_TSS);
    let _ = set_vs(self.device, saved.vertex_shader);
    let _ = set_ps(self.device, saved.pixel_shader);
    let _ = set_viewport(self.device, &saved.viewport);
    let _ = set_stream(self.device, 0, saved.stream, saved.stream_stride);
    let _ = set_indices(self.device, saved.indices, saved.base_vertex);
    let _ = set_texture(self.device, 0, saved.texture0);
    for (i, state) in RENDER_STATES.iter().enumerate() {
      let _ = set_rs(self.device, *state, saved.render_states[i]);
    }
    for (i, state) in TEX_STATES.iter().enumerate() {
      let _ = set_tss(self.device, 0, *state, saved.tex_states[i]);
    }
  }
}

impl Drop for Renderer {
  fn drop(&mut self) {
    unsafe {
      release_raw(self.font);
      release_raw(self.vb);
      release_raw(self.ib);
      release_raw(self.device);
    }
  }
}

const RENDER_STATES: [i32; 11] = [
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
  D3DRS_COLORWRITEENABLE,
];

const TEX_STATES: [i32; 12] = [
  D3DTSS_COLOROP,
  D3DTSS_COLORARG1,
  D3DTSS_COLORARG2,
  D3DTSS_ALPHAOP,
  D3DTSS_ALPHAARG1,
  D3DTSS_ALPHAARG2,
  D3DTSS_ADDRESSU,
  D3DTSS_ADDRESSV,
  D3DTSS_ADDRESSW,
  D3DTSS_MAGFILTER,
  D3DTSS_MINFILTER,
  D3DTSS_MIPFILTER,
];

struct Saved {
  vertex_shader: u32,
  pixel_shader: u32,
  viewport: Viewport,
  stream: *mut c_void,
  stream_stride: u32,
  indices: *mut c_void,
  base_vertex: u32,
  texture0: *mut c_void,
  render_states: [u32; 11],
  tex_states: [u32; 12],
}

impl Default for Saved {
  fn default() -> Self {
    Self {
      vertex_shader: 0,
      pixel_shader: 0,
      viewport: Viewport::default(),
      stream: null_mut(),
      stream_stride: 0,
      indices: null_mut(),
      base_vertex: 0,
      texture0: null_mut(),
      render_states: [0; 11],
      tex_states: [0; 12],
    }
  }
}

unsafe fn create_vb(device: *mut c_void, bytes: u32) -> Result<*mut c_void, &'static str> {
  let create: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, *mut *mut c_void) -> HRESULT = raw_fn(device, SLOT_CREATE_VB);
  let mut vb: *mut c_void = null_mut();
  let usage = D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY;
  if create(device, bytes, usage, FVF, D3DPOOL_DEFAULT, &mut vb).is_err() || vb.is_null() {
    return Err("CreateVertexBuffer failed");
  }
  Ok(vb)
}

unsafe fn create_ib(device: *mut c_void, bytes: u32) -> Result<*mut c_void, &'static str> {
  let create: unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, *mut *mut c_void) -> HRESULT = raw_fn(device, SLOT_CREATE_IB);
  let mut ib: *mut c_void = null_mut();
  let usage = D3DUSAGE_DYNAMIC | D3DUSAGE_WRITEONLY;
  if create(device, bytes, usage, D3DFMT_INDEX16, D3DPOOL_DEFAULT, &mut ib).is_err() || ib.is_null() {
    return Err("CreateIndexBuffer failed");
  }
  Ok(ib)
}