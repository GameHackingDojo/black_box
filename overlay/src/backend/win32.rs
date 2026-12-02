//! The Windows/WGL present path: the present hooks, window sizing, and pointer
//! input for a native Windows OpenGL target.

use std::ffi::c_void;

use super::{Pointer, Target};
use crate::win32::{client_size, pointer};

type Hdc = *mut c_void;
type Hwnd = *mut c_void;
type Present = unsafe extern "system" fn(Hdc) -> i32;

#[derive(Default)]
pub struct Platform {
  real_wgl: usize,
  real_gdi: usize,
}

impl Platform {
  /// Always answers `true`: the Windows present redirect is the injector's, so
  /// the hook exists whether or not anything here resolves.
  pub fn install(&mut self) -> bool {
    true
  }
  pub fn remove(&mut self) {}

  pub fn target(&mut self, _display: *mut c_void, drawable: u64) -> Option<Target> {
    let hdc = drawable as Hdc;
    if hdc.is_null() { return None; }
    let hwnd = unsafe { WindowFromDC(hdc) };
    if hwnd.is_null() { return None; }
    match client_size(hwnd) {
      Some(size) => {
        let sample = pointer(hwnd);
        let pointer = Pointer { pos: sample.pos, down: sample.down, wheel: 0.0 };
        Some(Target { size, scale: 1.0, pointer, window: None })
      }
      None => None,
    }
  }

  pub fn real_wgl(&mut self) -> Option<Present> {
    if self.real_wgl == 0 {
      self.real_wgl = crate::win32::resolve(c"opengl32.dll", c"wglSwapBuffers").map_or(0, |p| p as usize);
    }
    match self.real_wgl {
      0 => None,
      addr => Some(unsafe { std::mem::transmute::<usize, Present>(addr) }),
    }
  }

  pub fn real_gdi(&mut self) -> Option<Present> {
    if self.real_gdi == 0 {
      self.real_gdi = crate::win32::resolve(c"gdi32.dll", c"SwapBuffers").map_or(0, |p| p as usize);
    }
    match self.real_gdi {
      0 => None,
      addr => Some(unsafe { std::mem::transmute::<usize, Present>(addr) }),
    }
  }
}

#[link(name = "user32")]
unsafe extern "system" {
  fn WindowFromDC(hdc: Hdc) -> Hwnd;
}

pub fn gl_proc(name: &std::ffi::CStr) -> *const c_void {
  unsafe {
    let opengl = crate::win32::module(c"opengl32.dll");
    let Some(opengl) = opengl else { return std::ptr::null(); };
    let get = crate::win32::proc(opengl, c"wglGetProcAddress");
    if let Some(get) = get {
      let get: unsafe extern "system" fn(*const u8) -> *const c_void = std::mem::transmute(get);
      let p = get(name.as_ptr().cast());
      if !p.is_null() {
        return p;
      }
    }
    crate::win32::proc(opengl, name).unwrap_or(std::ptr::null())
  }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn SwapBuffers(hdc: Hdc) -> i32 {
  let _inflight = crate::Inflight::enter();
  let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    super::frame(std::ptr::null_mut(), hdc as u64)
  }));
  let Some(real) = super::with_render(|r| r.platform.real_gdi()) else { return 0 };
  if real as *const () == SwapBuffers as *const () { return 0; }
  unsafe { real(hdc) }
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn wglSwapBuffers(hdc: Hdc) -> i32 {
  let _inflight = crate::Inflight::enter();
  let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
    super::frame(std::ptr::null_mut(), hdc as u64)
  }));
  let Some(real) = super::with_render(|r| r.platform.real_wgl()) else { return 0 };
  if real as *const () == wglSwapBuffers as *const () { return 0; }
  unsafe { real(hdc) }
}
