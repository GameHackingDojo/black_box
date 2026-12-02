//! The Direct3D backends.
//!
//! Three generations of hooking strategy meet here:
//!
//! * **DXGI swapchains (D3D10/11/12).**  COM `Present` is not an imported
//!   function — it's a vtable slot.  To hook it, the injector redirects the
//!   module's *creation* calls (`D3D10CreateDevice*`, `D3D11CreateDevice*`,
//!   `D3D12CreateDevice`, `CreateDXGIFactory*`) to the overlay's exports;
//!   those forwarders patch the returned swapchain's class vtable in-place.
//!   The patch is keyed by the shared vtable array (one per class), so every
//!   swapchain of that class is captured, including those created before
//!   injection.  Which device API a swapchain belongs to is decided at bind
//!   time by asking `GetDevice`; each gets its own renderer.
//!
//! * **Pre-DXGI devices (D3D9/D3D8).**  No swapchain objects; the target draws
//!   straight into the back buffer and presents on `IDirect3DDevice9/8`.
//!   The `Direct3DCreate9(Ex)`/`Direct3DCreate8` forwarders patch the factory
//!   object's `CreateDevice` slot (class-shared, like the swapchain patch),
//!   and the proxy intercepts the returned device to patch its `Present` slot.

#![allow(unsafe_op_in_unsafe_fn)]  // FFI-heavy backend; every call is already inside an `unsafe fn`.
mod render;
mod render10;
mod render12;
mod d3d9;
mod d3d8;
mod trace {
  use std::sync::atomic::{AtomicU32, Ordering};
  static SAID: AtomicU32 = AtomicU32::new(0);
  #[inline]
  pub(crate) fn once(bit: u32, msg: &str) {
    if (SAID.fetch_or(bit, Ordering::AcqRel) & bit) == 0 {
      crate::diag::note(msg);
    }
  }
}

use std::ffi::c_void;
use std::mem::{offset_of, size_of, transmute, ManuallyDrop, MaybeUninit};
use std::ptr::{null, null_mut, NonNull};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use windows::core::{w, Interface, HRESULT, GUID};
use windows::Win32::Foundation::{
  GetLastError, HINSTANCE, HWND, LPARAM, LRESULT, WPARAM, HMODULE,
};
use windows::Win32::Graphics::Direct3D::{D3D_DRIVER_TYPE, D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP, D3D_FEATURE_LEVEL, D3D_FEATURE_LEVEL_11_0};
use windows::Win32::Graphics::Direct3D10::{
  D3D10_DRIVER_TYPE_HARDWARE, D3D10_DRIVER_TYPE_WARP, D3D10_SDK_VERSION,
};
use windows::Win32::Graphics::Direct3D11::{
  D3D11_CREATE_DEVICE_FLAG, D3D11_SDK_VERSION, ID3D11Device, ID3D11DeviceContext,
};
use windows::Win32::Graphics::Direct3D12::{
  ID3D12CommandQueue, ID3D12Device, D3D12_COMMAND_LIST_TYPE_DIRECT,
  D3D12_COMMAND_QUEUE_DESC, D3D12_COMMAND_QUEUE_FLAG_NONE,
};
use windows::Win32::Graphics::Dxgi::Common::{
  DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_MODE_DESC, DXGI_RATIONAL, DXGI_SAMPLE_DESC,
  DXGI_MODE_SCANLINE_ORDER_UNSPECIFIED, DXGI_MODE_SCALING_UNSPECIFIED, DXGI_ALPHA_MODE_UNSPECIFIED,
};
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Memory::*;
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::diag::note;

/// A patched shared vtable entry.
#[derive(Clone, Copy, Debug)]
struct Patched {
  vtab: usize,
  present: usize,
  resize: usize,
  present1: usize,
}

static PATCHED: Mutex<Vec<Patched>> = Mutex::new(Vec::new());
static SELFTEST: AtomicBool = AtomicBool::new(false);
static SELFTEST_HITS: AtomicU32 = AtomicU32::new(0);

const SLOT_PRESENT: usize = offset_of!(IDXGISwapChain_Vtbl, Present) / size_of::<usize>();
const SLOT_RESIZE: usize = offset_of!(IDXGISwapChain_Vtbl, ResizeBuffers) / size_of::<usize>();
const SLOT_PRESENT1: usize = offset_of!(IDXGISwapChain1_Vtbl, Present1) / size_of::<usize>();

const BIND_ATTEMPTS: u32 = 3;

/// A bound DXGI-family renderer, dispatched on the swapchain's device type.
enum Renderer {
  D3d11(render::Renderer),
  D3d10(render10::Renderer),
  D3d12(render12::Renderer),
}

impl Renderer {
  fn hwnd(&self) -> HWND {
    match self {
      Renderer::D3d11(r) => r.hwnd(),
      Renderer::D3d10(r) => r.hwnd(),
      Renderer::D3d12(r) => r.hwnd(),
    }
  }

  fn extent(&self) -> [f32; 2] {
    match self {
      Renderer::D3d11(r) => r.extent(),
      Renderer::D3d10(r) => r.extent(),
      Renderer::D3d12(r) => r.extent(),
    }
  }

  unsafe fn draw(&mut self, swapchain: *mut c_void, data: &imgui::DrawData) -> bool {
    match self {
      Renderer::D3d11(r) => r.draw(data),
      Renderer::D3d10(r) => r.draw(data),
      Renderer::D3d12(r) => r.draw(swapchain, data),
    }
  }
}

#[derive(Default)]
struct RenderState {
  context: Option<imgui::Context>,
  last_frame: Option<Instant>,
  renderer: Option<Renderer>,
  bound: usize,
  bind_failures: u32,
}

static RENDER: Mutex<Option<RenderState>> = Mutex::new(None);

#[inline]
fn with_render<T>(f: impl FnOnce(&mut RenderState) -> T) -> T {
  let mut guard = RENDER.lock().unwrap_or_else(|e| e.into_inner());
  f(guard.get_or_insert_with(RenderState::default))
}

#[inline]
fn delta_time(last: &mut Option<Instant>) -> f32 {
  let now = Instant::now();
  let dt = match last.replace(now) {
    Some(prev) => (now - prev).as_secs_f32(),
    None => 1.0 / 60.0,
  };
  if dt.is_finite() && dt > 0.0 { dt.clamp(0.001, 0.1) } else { 1.0 / 60.0 }
}

/// Shared ImGui frame driver for the pre-DXGI (D3D9/D3D8) backends.
///
/// Those backends own their renderer and hook their own `Present`, so they
/// cannot use the DXGI `frame()` path (which is keyed on a swapchain).  A
/// `FrameCtx` owns the ImGui context and the frame clock; each [`run`] feeds a
/// frame and hands the context to the caller's draw closure.
pub(crate) struct FrameCtx {
  context: Option<imgui::Context>,
  last_frame: Option<Instant>,
}

impl FrameCtx {
  pub(crate) fn new() -> Self {
    Self { context: None, last_frame: None }
  }

  /// The owned ImGui context, created on first use.
  pub(crate) fn context(&mut self) -> &mut imgui::Context {
    if self.context.is_none() {
      let mut ctx = imgui::Context::create();
      ctx.set_ini_filename(None);
      ctx.set_log_filename(None);
      self.context = Some(ctx);
    }
    self.context.as_mut().unwrap()
  }

  pub(crate) fn run(&mut self, hwnd: HWND, extent: [f32; 2], mut draw: impl FnMut(&mut imgui::Context) -> bool) -> bool {
    let dt = delta_time(&mut self.last_frame);
    let ctx = self.context();
    {
      let io = ctx.io_mut();
      io.display_size = extent;
      io.delta_time = dt;
      let sample = crate::win32::pointer(hwnd.0);
      io.mouse_pos = sample.pos;
      io.mouse_down = sample.down;
      io.mouse_wheel = 0.0;
    }
    if !crate::model::shown() {
      // Hidden: the target's image is left exactly as its own present left it.
      // No ImGui frame is built, so nothing is laid out and nothing is drawn.
      return false;
    }
    let ui = ctx.new_frame();
    crate::model::build(ui);
    let drawn = draw(ctx);
    if drawn {
      if let Some(state) = crate::model::region() {
        state.frames.fetch_add(1, Ordering::Release);
      }
    }
    drawn
  }
}

// Self-test plumbing shared with the pre-DXGI probes: while armed, Present
// hooks count hits instead of rendering, so a freshly patched probe object can
// be verified without a live target.
pub(crate) fn selftest_arm() {
  SELFTEST_HITS.store(0, Ordering::Release);
  SELFTEST.store(true, Ordering::Release);
}

pub(crate) fn selftest_disarm() -> u32 {
  SELFTEST.store(false, Ordering::Release);
  SELFTEST_HITS.swap(0, Ordering::AcqRel)
}

pub(crate) fn selftest_hit() {
  SELFTEST_HITS.fetch_add(1, Ordering::AcqRel);
}

pub(crate) fn selftest_active() -> bool {
  SELFTEST.load(Ordering::Acquire)
}

unsafe extern "system" fn probe_wnd_proc(hwnd: HWND, msg: u32, wparam: WPARAM, lparam: LPARAM) -> LRESULT {
  DefWindowProcW(hwnd, msg, wparam, lparam)
}

fn query_mbi(addr: usize) -> Option<MEMORY_BASIC_INFORMATION> {
  let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { MaybeUninit::zeroed().assume_init() };
  let n = unsafe { VirtualQuery(Some(addr as *const c_void), &mut mbi, size_of::<MEMORY_BASIC_INFORMATION>()) };
  (n != 0).then_some(mbi)
}

pub(crate) fn is_readable(addr: usize) -> bool {
  query_mbi(addr).map(|m| m.State == MEM_COMMIT).unwrap_or(false)
}

pub(crate) fn is_executable(addr: usize) -> bool {
  query_mbi(addr).map(|m| m.State == MEM_COMMIT && (m.Protect.0 & 0xF0) != 0).unwrap_or(false)
}

pub(crate) fn write_slot(vtab: usize, slot: usize, value: usize) -> Result<(), &'static str> {
  let addr = (vtab + slot * size_of::<usize>()) as *mut usize;
  let mut old = PAGE_PROTECTION_FLAGS(0);
  unsafe {
    VirtualProtect(addr as *const c_void, size_of::<usize>(), PAGE_READWRITE, &mut old).map_err(|_| "VirtualProtect")?;
    addr.write(value);
    let _ = VirtualProtect(addr as *const c_void, size_of::<usize>(), old, &mut old);
  }
  Ok(())
}

fn class_exposes_swapchain1(this: *mut c_void) -> bool {
  let Some(ptr) = NonNull::new(this) else { return false };
  let sc = ManuallyDrop::new(unsafe { IDXGISwapChain::from_raw(ptr.as_ptr()) });
  sc.cast::<IDXGISwapChain1>().is_ok()
}

unsafe fn patch_swapchain(this: *mut c_void) -> Result<(), &'static str> {
  if this.is_null() { return Err("null swapchain"); }
  let vtab = *(this as *const usize);
  if vtab == 0 { return Err("null vtable"); }
  if !is_readable(vtab) { return Err("vtable unreadable"); }
  let orig_present = *(vtab as *const usize).add(SLOT_PRESENT);
  let orig_resize = *(vtab as *const usize).add(SLOT_RESIZE);
  if !is_executable(orig_present) || !is_executable(orig_resize) { return Err("original not executable"); }
  let mut orig1: usize = 0;
  if class_exposes_swapchain1(this) {
    let v = *(vtab as *const usize).add(SLOT_PRESENT1);
    if !is_executable(v) { return Err("present1 not executable"); }
    orig1 = v;
  }
  let mut guard = PATCHED.lock().unwrap_or_else(|e| e.into_inner());
  if let Some(p) = guard.iter_mut().find(|p| p.vtab == vtab) {
    write_slot(vtab, SLOT_PRESENT, hook_present as *const () as usize)?;
    write_slot(vtab, SLOT_RESIZE, hook_resize as *const () as usize)?;
    if orig1 != 0 {
      if p.present1 == 0 { p.present1 = orig1; }
      write_slot(vtab, SLOT_PRESENT1, hook_present1 as *const () as usize)?;
    }
    return Ok(());
  }
  guard.push(Patched { vtab, present: orig_present, resize: orig_resize, present1: orig1 });
  write_slot(vtab, SLOT_PRESENT, hook_present as *const () as usize)?;
  write_slot(vtab, SLOT_RESIZE, hook_resize as *const () as usize)?;
  if orig1 != 0 { write_slot(vtab, SLOT_PRESENT1, hook_present1 as *const () as usize)?; }
  Ok(())
}

fn lookup(this: *mut c_void, slot_kind: usize) -> Option<usize> {
  if this.is_null() { return None; }
  let vtab = unsafe { *(this as *const usize) };
  let guard = PATCHED.lock().unwrap_or_else(|e| e.into_inner());
  guard.iter().find(|p| p.vtab == vtab).and_then(|p| match slot_kind {
    0 => (p.present != 0).then_some(p.present),
    1 => (p.resize != 0).then_some(p.resize),
    2 => (p.present1 != 0).then_some(p.present1),
    _ => None,
  })
}

fn restore_all() {
  let guard = PATCHED.lock().unwrap_or_else(|e| e.into_inner());
  for p in guard.iter().copied() {
    let _ = write_slot(p.vtab, SLOT_PRESENT, p.present);
    let _ = write_slot(p.vtab, SLOT_RESIZE, p.resize);
    if p.present1 != 0 { let _ = write_slot(p.vtab, SLOT_PRESENT1, p.present1); }
  }
}

type PresentFn = unsafe extern "system" fn(*mut c_void, u32, DXGI_PRESENT) -> HRESULT;
type ResizeFn = unsafe extern "system" fn(*mut c_void, u32, u32, u32, DXGI_FORMAT, u32) -> HRESULT;
type Present1Fn = unsafe extern "system" fn(*mut c_void, u32, DXGI_PRESENT, *const c_void) -> HRESULT;

unsafe extern "system" fn hook_present(this: *mut c_void, sync: u32, flags: DXGI_PRESENT) -> HRESULT {
  let _inflight = crate::Inflight::enter();
  if SELFTEST.load(Ordering::Acquire) {
    SELFTEST_HITS.fetch_add(1, Ordering::AcqRel);
  } else {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| frame(this)));
  }
  match lookup(this, 0) {
    Some(addr) => {
      let f: PresentFn = transmute(addr);
      f(this, sync, flags)
    }
    None => {
      note("overlay/dx: missing present original\n");
      HRESULT(0x80004005u32 as i32)
    }
  }
}

unsafe extern "system" fn hook_resize(this: *mut c_void, count: u32, w: u32, h: u32, fmt: DXGI_FORMAT, flags: u32) -> HRESULT {
  let _inflight = crate::Inflight::enter();
  with_render(|r| {
    r.renderer = None;
    r.bound = 0;
    r.bind_failures = 0;
  });
  match lookup(this, 1) {
    Some(addr) => {
      let f: ResizeFn = transmute(addr);
      f(this, count, w, h, fmt, flags)
    }
    None => HRESULT(0x80004005u32 as i32),
  }
}

unsafe extern "system" fn hook_present1(this: *mut c_void, sync: u32, flags: DXGI_PRESENT, params: *const c_void) -> HRESULT {
  let _inflight = crate::Inflight::enter();
  if SELFTEST.load(Ordering::Acquire) {
    SELFTEST_HITS.fetch_add(1, Ordering::AcqRel);
  } else {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| frame(this)));
  }
  match lookup(this, 2) {
    Some(addr) => {
      let f: Present1Fn = transmute(addr);
      f(this, sync, flags, params)
    }
    None => {
      match lookup(this, 0) {
        Some(addr) => {
          let f: PresentFn = transmute(addr);
          f(this, sync, flags)
        }
        None => HRESULT(0x80004005u32 as i32),
      }
    }
  }
}

fn frame(swapchain: *mut c_void) {
  if !crate::ENABLED.load(Ordering::Acquire) { return; }
  // The target called the hooked present.  `frames` is bumped only once a draw
  // completed, so this is the field that tells a host the redirect is live when
  // the draw has not been reached yet.
  if let Some(state) = crate::model::region() {
    state.entered.fetch_add(1, Ordering::Release);
  }
  crate::model::refresh();
  with_render(|r| {
    if !crate::ENABLED.load(Ordering::Acquire) { return; }
    if r.bind_failures >= BIND_ATTEMPTS { return; }
    if r.renderer.is_none() || r.bound != swapchain as usize {
      if r.context.is_none() {
        let mut ctx = imgui::Context::create();
        ctx.set_ini_filename(None);
        ctx.set_log_filename(None);
        r.context = Some(ctx);
      }
      let Some(ctx) = r.context.as_mut() else { return };
      match unsafe { bind_renderer(swapchain, ctx) } {
        Ok(renderer) => {
          r.renderer = Some(renderer);
          r.bound = swapchain as usize;
          r.bind_failures = 0;
        }
        Err(e) => {
          r.bind_failures += 1;
          if r.bind_failures == 1 {
            note("overlay/dx: bind failed: ");
            note(e);
            note("\n");
          }
          if r.bind_failures >= BIND_ATTEMPTS {
            note("overlay/dx: giving up bind attempts\n");
          }
          return;
        }
      }
    }
    let RenderState { context, last_frame, renderer, .. } = r;
    let Some(ctx) = context.as_mut() else { return };
    let Some(rend) = renderer.as_mut() else { return };
    {
      let io = ctx.io_mut();
      io.display_size = rend.extent();
      io.delta_time = delta_time(last_frame);
      let sample = crate::win32::pointer(rend.hwnd().0);
      io.mouse_pos = sample.pos;
      io.mouse_down = sample.down;
      io.mouse_wheel = 0.0;
    }
    if !crate::model::shown() {
      // Hidden: the target's image is left exactly as its own present left it.
      // No ImGui frame is built, so nothing is laid out and nothing is drawn.
      return;
    }
    let ui = ctx.new_frame();
    crate::model::build(ui);
    let drawn = unsafe { rend.draw(swapchain, ctx.render()) };
    if drawn {
      if let Some(state) = crate::model::region() {
        state.frames.fetch_add(1, Ordering::Release);
      }
    }
  });
}

/// Bind the renderer that matches `swapchain`'s device family.  A swapchain
/// reports its owner through `GetDevice`, and that call fails fast when the
/// requested family is wrong, so dispatch is a cheap probe of the three DXGI
/// device interfaces in order.
unsafe fn bind_renderer(swapchain: *mut c_void, ctx: &mut imgui::Context) -> Result<Renderer, &'static str> {
  let Some(ptr) = NonNull::new(swapchain) else { return Err("null swapchain"); };
  let sc = ManuallyDrop::new(IDXGISwapChain::from_raw(ptr.as_ptr()));
  if sc.GetDevice::<ID3D11Device>().is_ok() {
    return render::Renderer::bind(swapchain, ctx).map(Renderer::D3d11);
  }
  if sc.GetDevice::<ID3D12Device>().is_ok() {
    return render12::Renderer::bind(swapchain, ctx).map(Renderer::D3d12);
  }
  render10::Renderer::bind(swapchain, ctx).map(Renderer::D3d10)
}

fn create_device_raw() -> Result<(ID3D11Device, ID3D11DeviceContext), &'static str> {
  let modh = crate::win32::module(c"d3d11.dll").ok_or("d3d11 not loaded")?;
  let addr = crate::win32::proc(modh, c"D3D11CreateDevice").ok_or("no D3D11CreateDevice")?;
  let real: unsafe extern "system" fn(*mut c_void, D3D_DRIVER_TYPE, HMODULE, u32, *const i32, u32, u32, *mut *mut c_void, *mut i32, *mut *mut c_void) -> HRESULT = unsafe { transmute(addr) };
  let mut dev: *mut c_void = null_mut();
  let mut ctx: *mut c_void = null_mut();
  for driver in [D3D_DRIVER_TYPE_HARDWARE, D3D_DRIVER_TYPE_WARP] {
    let hr = unsafe { real(null_mut(), driver, HMODULE::default(), 0, null(), 0, D3D11_SDK_VERSION, &mut dev, null_mut(), &mut ctx) };
    if hr.is_ok() && !dev.is_null() && !ctx.is_null() {
      unsafe {
        let device = ID3D11Device::from_raw(dev as *mut _);
        let context = ID3D11DeviceContext::from_raw(ctx as *mut _);
        return Ok((device, context));
      }
    }
  }
  Err("D3D11CreateDevice failed")
}

fn create_factory1_raw() -> Result<*mut c_void, &'static str> {
  let modh = crate::win32::module(c"dxgi.dll").ok_or("dxgi not loaded")?;
  let addr = crate::win32::proc(modh, c"CreateDXGIFactory1").ok_or("no CreateDXGIFactory1")?;
  let real: unsafe extern "system" fn(*const GUID, *mut *mut c_void) -> HRESULT = unsafe { transmute(addr) };
  let mut raw: *mut c_void = null_mut();
  let hr = unsafe { real(&IDXGIFactory1::IID, &mut raw) };
  if hr.is_ok() && !raw.is_null() { Ok(raw) } else { Err("CreateDXGIFactory1 failed") }
}

/// Release a COM object whose interface type we don't want to name (vtable
/// slot 2).  Used to let probe-created devices go while keeping their swapchains.
unsafe fn release_raw(ptr: *mut c_void) {
  if !ptr.is_null() {
    let vtab = *(ptr as *const usize);
    let release: unsafe extern "system" fn(*mut c_void) -> u32 = transmute(*(vtab as *const usize).add(2));
    let _ = release(ptr);
  }
}

/// Create a D3D10 WARP device and a windowed swapchain so its swapchain class
/// can be patched.  Returns a swapchain pointer that owns one reference; the
/// caller takes it from here (`IDXGISwapChain::from_raw`'.
unsafe fn probe_d3d10(hwnd: HWND) -> Result<*mut c_void, &'static str> {
  let modh = crate::win32::module(c"d3d10.dll").or_else(|| crate::win32::module(c"d3d10core.dll")).ok_or("d3d10 not loaded")?;
  let addr = crate::win32::proc(modh, c"D3D10CreateDeviceAndSwapChain").ok_or("no D3D10CreateDeviceAndSwapChain")?;
  let real: unsafe extern "system" fn(*mut c_void, i32, HMODULE, u32, u32, *const DXGI_SWAP_CHAIN_DESC, *mut *mut c_void, *mut *mut c_void) -> HRESULT = unsafe { transmute(addr) };
  let desc = DXGI_SWAP_CHAIN_DESC {
    BufferDesc: DXGI_MODE_DESC { Width: 64, Height: 64, RefreshRate: DXGI_RATIONAL { Numerator: 60, Denominator: 1 }, Format: DXGI_FORMAT_R8G8B8A8_UNORM, ScanlineOrdering: DXGI_MODE_SCANLINE_ORDER_UNSPECIFIED, Scaling: DXGI_MODE_SCALING_UNSPECIFIED },
    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
    BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
    BufferCount: 1,
    OutputWindow: hwnd,
    Windowed: windows::core::BOOL(1),
    SwapEffect: DXGI_SWAP_EFFECT_DISCARD,
    Flags: 0,
  };
  for driver in [D3D10_DRIVER_TYPE_HARDWARE, D3D10_DRIVER_TYPE_WARP] {
    let mut sc: *mut c_void = null_mut();
    let mut dev: *mut c_void = null_mut();
    let hr = real(null_mut(), driver.0, HMODULE::default(), 0, D3D10_SDK_VERSION, &desc, &mut sc, &mut dev);
    if hr.is_ok() && !sc.is_null() {
      release_raw(dev);
      return Ok(sc);
    }
    release_raw(dev);
  }
  Err("D3D10CreateDeviceAndSwapChain failed")
}

/// Create a D3D12 hardware device, a DIRECT command queue and a windowed
/// FLIP swapchain so its swapchain class can be patched.  Returns a swapchain
/// pointer that owns one reference, like `probe_d3d10`.
unsafe fn probe_d3d12(hwnd: HWND) -> Result<*mut c_void, &'static str> {
  let modh = crate::win32::module(c"d3d12.dll").ok_or("d3d12 not loaded")?;
  let addr = crate::win32::proc(modh, c"D3D12CreateDevice").ok_or("no D3D12CreateDevice")?;
  let real: unsafe extern "system" fn(*mut c_void, D3D_FEATURE_LEVEL, *const GUID, *mut *mut c_void) -> HRESULT = transmute(addr);
  let mut dev: *mut c_void = null_mut();
  let hr = real(null_mut(), D3D_FEATURE_LEVEL_11_0, &ID3D12Device::IID, &mut dev);
  if hr.is_err() || dev.is_null() { return Err("D3D12CreateDevice failed"); }
  let device = ManuallyDrop::new(ID3D12Device::from_raw(dev as *mut _));
  let qd = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, Priority: 0, Flags: D3D12_COMMAND_QUEUE_FLAG_NONE, NodeMask: 0 };
  let queue: ID3D12CommandQueue = device.CreateCommandQueue(&qd).map_err(|_| "CreateCommandQueue failed")?;
  let factory_raw = create_factory1_raw().map_err(|_| "no factory for d3d12")?;
  let factory1 = ManuallyDrop::new(IDXGIFactory1::from_raw(factory_raw as *mut _));
  let f2: IDXGIFactory2 = factory1.cast().map_err(|_| "no factory2 for d3d12")?;
  let desc1d = DXGI_SWAP_CHAIN_DESC1 { Width: 64, Height: 64, Format: DXGI_FORMAT_R8G8B8A8_UNORM, Stereo: windows::core::BOOL(0), SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT, BufferCount: 2, Scaling: DXGI_SCALING_STRETCH, SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD, AlphaMode: DXGI_ALPHA_MODE_UNSPECIFIED, Flags: 0 };
  let s1: IDXGISwapChain1 = f2.CreateSwapChainForHwnd::<_, _>(&queue, hwnd, &desc1d, None, None::<&IDXGIOutput>).map_err(|_| "CreateSwapChainForHwnd failed")?;
  let raw = s1.as_raw() as *mut c_void;
  let _ = ManuallyDrop::new(s1);
  Ok(raw)
}

unsafe fn probe() -> Result<(), &'static str> {
  let hinstance = HINSTANCE(crate::win32::exe_instance());
  let class = w!("MuramasaD3DProbe");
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
  let hwnd = CreateWindowExW(WINDOW_EX_STYLE(0), class, w!("Muramasa probe"), WS_OVERLAPPED, 0, 0, 64, 64, None, None, Some(hinstance), None).map_err(|_| "CreateWindowExW failed")?;
  let mut patched_count: u32 = 0;
  let mut test_sc: Option<IDXGISwapChain> = None;
  // D3D11 family.  A failure here (no d3d11.dll in the target, WARP no-show)
  // just skips to the D3D10/D3D12 attempts.
  if let Ok((device, _ctx)) = create_device_raw() {
    if let Ok(factory_raw) = create_factory1_raw() {
      let factory1 = ManuallyDrop::new(IDXGIFactory1::from_raw(factory_raw as *mut _));
      let factory = factory1.cast::<IDXGIFactory>();
      if let Ok(factory) = factory {
        let desc = DXGI_SWAP_CHAIN_DESC {
          BufferDesc: DXGI_MODE_DESC { Width: 64, Height: 64, RefreshRate: DXGI_RATIONAL { Numerator: 60, Denominator: 1 }, Format: DXGI_FORMAT_R8G8B8A8_UNORM, ScanlineOrdering: DXGI_MODE_SCANLINE_ORDER_UNSPECIFIED, Scaling: DXGI_MODE_SCALING_UNSPECIFIED },
          SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
          BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
          BufferCount: 1,
          OutputWindow: hwnd,
          Windowed: windows::core::BOOL(1),
          SwapEffect: DXGI_SWAP_EFFECT_DISCARD,
          Flags: 0,
        };
        let mut sc: Option<IDXGISwapChain> = None;
        let hr = factory.CreateSwapChain(&device, &desc, &mut sc);
        if hr.is_ok() {
          if let Some(s) = sc.take() {
            if patch_swapchain(s.as_raw() as *mut _).is_ok() {
              patched_count += 1;
              test_sc = Some(s);
            } else {
              drop(s);
            }
          }
        }
        if let Ok(f2) = factory.cast::<IDXGIFactory2>() {
          let desc1d = DXGI_SWAP_CHAIN_DESC1 { Width: 64, Height: 64, Format: DXGI_FORMAT_R8G8B8A8_UNORM, Stereo: windows::core::BOOL(0), SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT, BufferCount: 2, Scaling: DXGI_SCALING_STRETCH, SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD, AlphaMode: DXGI_ALPHA_MODE_UNSPECIFIED, Flags: 0 };
          let _ = f2.CreateSwapChainForHwnd(&device, hwnd, &desc1d, None, None::<&IDXGIOutput>).map(|s1| { let _ = patch_swapchain(s1.as_raw() as *mut _).map(|_| patched_count += 1); drop(s1); });
          let desc1s = DXGI_SWAP_CHAIN_DESC1 { Width: 64, Height: 64, Format: DXGI_FORMAT_R8G8B8A8_UNORM, Stereo: windows::core::BOOL(0), SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT, BufferCount: 2, Scaling: DXGI_SCALING_STRETCH, SwapEffect: DXGI_SWAP_EFFECT_FLIP_SEQUENTIAL, AlphaMode: DXGI_ALPHA_MODE_UNSPECIFIED, Flags: 0 };
          let _ = f2.CreateSwapChainForHwnd(&device, hwnd, &desc1s, None, None::<&IDXGIOutput>).map(|s1| { let _ = patch_swapchain(s1.as_raw() as *mut _).map(|_| patched_count += 1); drop(s1); });
        }
      }
    }
  }
  // D3D10 family (same DXGI swapchain class machinery).
  if let Ok(sc) = probe_d3d10(hwnd) {
    let s = IDXGISwapChain::from_raw(sc as *mut _);
    if patch_swapchain(sc).is_ok() {
      patched_count += 1;
      test_sc = Some(s);
    } else {
      drop(s);
    }
  }
  // D3D12 family.  The renderer needs the app's command queue, which the
  // `D3D12CreateDevice` forwarder captures per-device (slot 8 patch); the
  // probe's own device is created raw, so no capture is needed here.
  if let Ok(sc) = probe_d3d12(hwnd) {
    let s = IDXGISwapChain::from_raw(sc as *mut _);
    if patch_swapchain(sc).is_ok() {
      patched_count += 1;
      test_sc = Some(s);
    } else {
      drop(s);
    }
  }
  if patched_count == 0 {
    let _ = DestroyWindow(hwnd);
    let _ = UnregisterClassW(class, Some(hinstance));
    return Err("probe: no swapchain patched");
  }
  SELFTEST.store(true, Ordering::Release);
  let _ = test_sc.as_ref().map(|s| s.Present(0, DXGI_PRESENT(0)));
  let hits = SELFTEST_HITS.swap(0, Ordering::AcqRel);
  SELFTEST.store(false, Ordering::Release);
  let _ = DestroyWindow(hwnd);
  let _ = UnregisterClassW(class, Some(hinstance));
  if hits == 0 { Err("self-test: hook did not fire") } else { Ok(()) }
}

pub(crate) fn install() -> bool {
  let swap_ok = match unsafe { probe() } {
    Ok(_) => { note("overlay/dx: probe patched\n"); true }
    Err(e) => {
      note("overlay/dx: probe failed: ");
      note(e);
      note("\n");
      restore_all();
      false
    }
  };
  // Pre-DXGI families get their own probes: each patches its factory-created
  // device classes and rolls itself back on failure.
  let d9 = d3d9::probe();
  let d8 = d3d8::probe();
  let any = swap_ok || d9 || d8;
  if !any {
    crate::ENABLED.store(false, Ordering::Release);
  }
  any
}

pub(crate) fn shutdown() {
  restore_all();
  d3d9::shutdown();
  d3d8::shutdown();
  render12::shutdown();
  let mut guard = RENDER.lock().unwrap_or_else(|e| e.into_inner());
  if let Some(r) = guard.take() { drop(r); }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D11CreateDeviceAndSwapChain(
  padapter: *mut c_void,
  drivertype: D3D_DRIVER_TYPE,
  software: HMODULE,
  flags: D3D11_CREATE_DEVICE_FLAG,
  pfeaturelevels: *const D3D_FEATURE_LEVEL,
  featurelevels: u32,
  sdkversion: u32,
  pswapchaindesc: *const DXGI_SWAP_CHAIN_DESC,
  ppswapchain: *mut *mut c_void,
  ppdevice: *mut *mut c_void,
  pfeaturelevel: *mut D3D_FEATURE_LEVEL,
  ppimmediatecontext: *mut *mut c_void,
) -> HRESULT {
  let modh = crate::win32::module(c"d3d11.dll");
  let addr = modh.and_then(|h| crate::win32::proc(h, c"D3D11CreateDeviceAndSwapChain"));
  let Some(addr) = addr else { return HRESULT(0x80004005u32 as i32); };
  let real: unsafe extern "system" fn(
    *mut c_void,
    D3D_DRIVER_TYPE,
    HMODULE,
    D3D11_CREATE_DEVICE_FLAG,
    *const D3D_FEATURE_LEVEL,
    u32,
    u32,
    *const DXGI_SWAP_CHAIN_DESC,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut D3D_FEATURE_LEVEL,
    *mut *mut c_void,
  ) -> HRESULT = transmute(addr);
  let hr = real(
    padapter,
    drivertype,
    software,
    flags,
    pfeaturelevels,
    featurelevels,
    sdkversion,
    pswapchaindesc,
    ppswapchain,
    ppdevice,
    pfeaturelevel,
    ppimmediatecontext,
  );
  if hr.is_ok() && !ppswapchain.is_null() && !(*ppswapchain).is_null() {
    let _ = patch_swapchain(*ppswapchain);
  }
  hr
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D11CreateDevice(
  padapter: *mut c_void,
  drivertype: D3D_DRIVER_TYPE,
  software: HMODULE,
  flags: D3D11_CREATE_DEVICE_FLAG,
  pfeaturelevels: *const D3D_FEATURE_LEVEL,
  featurelevels: u32,
  sdkversion: u32,
  ppdevice: *mut *mut c_void,
  pfeaturelevel: *mut D3D_FEATURE_LEVEL,
  ppimmediatecontext: *mut *mut c_void,
) -> HRESULT {
  let modh = crate::win32::module(c"d3d11.dll");
  let addr = modh.and_then(|h| crate::win32::proc(h, c"D3D11CreateDevice"));
  let Some(addr) = addr else { return HRESULT(0x80004005u32 as i32); };
  let real: unsafe extern "system" fn(
    *mut c_void,
    D3D_DRIVER_TYPE,
    HMODULE,
    D3D11_CREATE_DEVICE_FLAG,
    *const D3D_FEATURE_LEVEL,
    u32,
    u32,
    *mut *mut c_void,
    *mut D3D_FEATURE_LEVEL,
    *mut *mut c_void,
  ) -> HRESULT = transmute(addr);
  real(
    padapter,
    drivertype,
    software,
    flags,
    pfeaturelevels,
    featurelevels,
    sdkversion,
    ppdevice,
    pfeaturelevel,
    ppimmediatecontext,
  )
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn CreateDXGIFactory(riid: *const GUID, ppfactory: *mut *mut c_void) -> HRESULT {
  let modh = crate::win32::module(c"dxgi.dll");
  let addr = modh.and_then(|h| crate::win32::proc(h, c"CreateDXGIFactory"));
  let Some(addr) = addr else { return HRESULT(0x80004005u32 as i32); };
  let real: unsafe extern "system" fn(*const GUID, *mut *mut c_void) -> HRESULT = transmute(addr);
  real(riid, ppfactory)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn CreateDXGIFactory1(riid: *const GUID, ppfactory: *mut *mut c_void) -> HRESULT {
  let modh = crate::win32::module(c"dxgi.dll");
  let addr = modh.and_then(|h| crate::win32::proc(h, c"CreateDXGIFactory1"));
  let Some(addr) = addr else { return HRESULT(0x80004005u32 as i32); };
  let real: unsafe extern "system" fn(*const GUID, *mut *mut c_void) -> HRESULT = transmute(addr);
  real(riid, ppfactory)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn CreateDXGIFactory2(flags: u32, riid: *const GUID, ppfactory: *mut *mut c_void) -> HRESULT {
  let modh = crate::win32::module(c"dxgi.dll");
  let addr = modh.and_then(|h| crate::win32::proc(h, c"CreateDXGIFactory2"));
  let Some(addr) = addr else { return HRESULT(0x80004005u32 as i32); };
  let real: unsafe extern "system" fn(u32, *const GUID, *mut *mut c_void) -> HRESULT = transmute(addr);
  real(flags, riid, ppfactory)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D10CreateDeviceAndSwapChain(
  padapter: *mut c_void,
  drivertype: u32,
  software: HMODULE,
  flags: u32,
  sdkversion: u32,
  pswapchaindesc: *const DXGI_SWAP_CHAIN_DESC,
  ppswapchain: *mut *mut c_void,
  ppdevice: *mut *mut c_void,
) -> HRESULT {
  let modh = crate::win32::module(c"d3d10.dll").or_else(|| crate::win32::module(c"d3d10core.dll"));
  let addr = modh.and_then(|h| crate::win32::proc(h, c"D3D10CreateDeviceAndSwapChain"));
  let Some(addr) = addr else { return HRESULT(0x80004005u32 as i32); };
  let real: unsafe extern "system" fn(
    *mut c_void,
    u32,
    HMODULE,
    u32,
    u32,
    *const DXGI_SWAP_CHAIN_DESC,
    *mut *mut c_void,
    *mut *mut c_void,
  ) -> HRESULT = transmute(addr);
  let hr = real(padapter, drivertype, software, flags, sdkversion, pswapchaindesc, ppswapchain, ppdevice);
  if hr.is_ok() && !ppswapchain.is_null() && !(*ppswapchain).is_null() {
    let _ = patch_swapchain(*ppswapchain);
  }
  hr
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D10CreateDevice(
  padapter: *mut c_void,
  drivertype: u32,
  software: HMODULE,
  flags: u32,
  sdkversion: u32,
  ppdevice: *mut *mut c_void,
) -> HRESULT {
  let modh = crate::win32::module(c"d3d10.dll").or_else(|| crate::win32::module(c"d3d10core.dll"));
  let addr = modh.and_then(|h| crate::win32::proc(h, c"D3D10CreateDevice"));
  let Some(addr) = addr else { return HRESULT(0x80004005u32 as i32); };
  let real: unsafe extern "system" fn(*mut c_void, u32, HMODULE, u32, u32, *mut *mut c_void) -> HRESULT = transmute(addr);
  real(padapter, drivertype, software, flags, sdkversion, ppdevice)
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D12CreateDevice(
  padapter: *mut c_void,
  minfeaturelevel: D3D_FEATURE_LEVEL,
  riid: *const GUID,
  ppdevice: *mut *mut c_void,
) -> HRESULT {
  let modh = crate::win32::module(c"d3d12.dll");
  let addr = modh.and_then(|h| crate::win32::proc(h, c"D3D12CreateDevice"));
  let Some(addr) = addr else { return HRESULT(0x80004005u32 as i32); };
  let real: unsafe extern "system" fn(*mut c_void, D3D_FEATURE_LEVEL, *const GUID, *mut *mut c_void) -> HRESULT = transmute(addr);
  let hr = real(padapter, minfeaturelevel, riid, ppdevice);
  if hr.is_ok() && !ppdevice.is_null() && !(*ppdevice).is_null() {
    // Capture the app's DIRECT queue: intercept `CreateCommandQueue` on this
    // device's class vtable so the renderer orders GPU work after the target's.
    render12::patch_device(*ppdevice);
  }
  hr
}

unsafe impl Send for RenderState {}
