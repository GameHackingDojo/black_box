//! Win32 window and pointer queries shared by the Windows backends.
//!
//! Split out of `backend/win32.rs` when the D3D path needed the same answers —
//! where the pointer is and how big the window is — without pulling the OpenGL
//! backend (and `glow`) into a D3D build.  What stays in the backend module is
//! what only WGL needs: the present exports and their caches.

use std::ffi::{c_void, CStr};

/// A Win32 window handle.
pub(crate) type Hwnd = *mut c_void;

/// `RECT` as returned by `GetClientRect`.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)]  // read only by `client_size`, which the D3D-only build omits
pub(crate) struct Rect {
  pub left: i32,
  pub top: i32,
  pub right: i32,
  pub bottom: i32,
}

/// `POINT` as returned by `GetCursorPos` and consumed by `ScreenToClient`.
#[repr(C)]
#[derive(Default)]
struct Point {
  x: i32,
  y: i32,
}

// Virtual-key codes for mouse buttons ImGui uses (indices 0-2).
const VK_LBUTTON: i32 = 0x01;
const VK_RBUTTON: i32 = 0x02;
const VK_MBUTTON: i32 = 0x04;

#[link(name = "kernel32")]
unsafe extern "system" {
  /// `HMODULE GetModuleHandleA(LPCSTR)`.
  fn GetModuleHandleA(name: *const u8) -> *mut c_void;
  /// `FARPROC GetProcAddress(HMODULE, LPCSTR)`.
  fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
}

#[link(name = "user32")]
unsafe extern "system" {
  /// `BOOL GetClientRect(HWND, LPRECT)`.
  #[allow(dead_code)]  // imported only for the OpenGL backend
  fn GetClientRect(hwnd: Hwnd, rect: *mut Rect) -> i32;
  /// `BOOL GetCursorPos(LPPOINT)`.
  fn GetCursorPos(point: *mut Point) -> i32;
  /// `BOOL ScreenToClient(HWND, LPPOINT)`.
  fn ScreenToClient(hwnd: Hwnd, point: *mut Point) -> i32;
  /// `SHORT GetAsyncKeyState(int)`.
  fn GetAsyncKeyState(key: i32) -> i16;
}

/// What the pointer sample covers: position + buttons (no wheel).
pub(crate) struct Sample {
  pub pos: [f32; 2],
  pub down: [bool; 5],
}

impl Sample {
  /// Unavailable position marker.
  pub(crate) fn unknown() -> Self {
    Self {
      pos: [f32::MAX, f32::MAX],
      down: [false, false, false, false, false],
    }
  }
}

/// The pointer state, in the window's client coordinates.
pub(crate) fn pointer(hwnd: Hwnd) -> Sample {
  let mut point = Point::default();
  // SAFETY: point is live, hwnd is live.
  if unsafe { GetCursorPos(&mut point) } == 0 {
    return Sample::unknown();
  }
  // SAFETY: ScreenToClient rewrites in place.
  if unsafe { ScreenToClient(hwnd, &mut point) } == 0 {
    return Sample::unknown();
  }
  Sample {
    pos: [point.x as f32, point.y as f32],
    down: [pressed(VK_LBUTTON), pressed(VK_RBUTTON), pressed(VK_MBUTTON), false, false],
  }
}

/// The window's client size.
#[allow(dead_code)]  // used by the OpenGL backend; not by D3D
pub(crate) fn client_size(hwnd: Hwnd) -> Option<[f32; 2]> {
  let mut rect = Rect::default();
  // SAFETY: rect is live, hwnd is live.
  if unsafe { GetClientRect(hwnd, &mut rect) } == 0 {
    return None;
  }
  let width = rect.right - rect.left;
  let height = rect.bottom - rect.top;
  if width <= 0 || height <= 0 {
    None
  } else {
    Some([width as f32, height as f32])
  }
}

/// Whether a virtual key is down, per `GetAsyncKeyState`'s high bit.
fn pressed(key: i32) -> bool {
  // SAFETY: GetAsyncKeyState takes a plain integer.
  unsafe { ((GetAsyncKeyState(key) as u16) & 0x8000) != 0 }
}

/// `GetModuleHandleA` for the given module name, or the exe if name is null.
/// This is a thin wrapper around kernel32; for null, call with null pointer.
fn module_null(name: *const u8) -> Option<*mut c_void> {
  unsafe {
    let handle = GetModuleHandleA(name);
    if handle.is_null() {
      None
    } else {
      Some(handle)
    }
  }
}

/// Return the executable's module handle.
///
/// Only the D3D backend needs the module that owns the process, so it is gated
/// to stay out of an OpenGL-only build (which compiles this module too).
#[cfg(feature = "d3d")]
pub(crate) fn exe_instance() -> *mut c_void {
  unsafe { GetModuleHandleA(std::ptr::null()) }
}

/// Return module handle for the given DLL name (e.g. "d3d11.dll").
pub(crate) fn module(name: &CStr) -> Option<*mut c_void> {
  module_null(name.as_ptr().cast())
}

/// Resolve a function from a module handle by name.
pub(crate) fn proc(module: *mut c_void, name: &CStr) -> Option<*const c_void> {
  if module.is_null() {
    return None;
  }
  unsafe {
    let p = GetProcAddress(module, name.as_ptr().cast());
    if p.is_null() { None } else { Some(p) }
  }
}

/// Resolve a function from module name and function name.
#[allow(dead_code)]  // used by the OpenGL backend; D3D resolves through `module`/`proc`
pub(crate) fn resolve(module_name: &CStr, name: &CStr) -> Option<*const c_void> {
  let h = module(module_name)?;
  proc(h, name)
}
