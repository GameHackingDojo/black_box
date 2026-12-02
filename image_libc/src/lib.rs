// image_libc — the libc primitives an injected image must provide for itself.
//
// Every image the manual mapper installs (the `probe`, the `overlay`) emits PLT
// calls to the usual block/string/math routines, and the mapper resolves them
// against the *target's* libraries.  For an ordinary symbol that is exact: the
// injector parses the target library and binds `base + st_value`.  For an
// `STT_GNU_IFUNC` symbol it is not.  An ifunc's `st_value` is not the function,
// it is the *resolver* that picks one, and a manual mapper has no IRELATIVE pass
// or resolver call to run against the target's copy.  So the injector falls back
// to the address `dlsym` produced in its OWN process, subtracts its own library
// base, and adds the target's.  Same-architecture injection (both sides x86-64,
// normally the same glibc build) makes that offset valid.  Cross-architecture
// injection (64-bit injector, 32-bit Wine/Proton target) does not: the i386 libc
// has an entirely different layout, and the rebased address lands in unrelated
// code.  In the field that showed up as `memset` becoming `libc+0x1b2380`
// (`__res_context_query+0x6a0`): the image's first call jumped into glibc's DNS
// code and SEGV'd, and `memcpy` on i386 landed on a blocking libc routine, so an
// otherwise healthy target froze the first time it presented a frame.  The other
// face of it is quieter and looks like an application bug: the overlay's
// `strncpy`/`strncmp` are ifuncs too, and cross-architecture they bound to
// mid-instruction addresses in the target's libc, so the target died at
// `ImStrncpy` -- i.e. the moment a value cell in the overlay entered edit.
//
// i386 glibc exports no generic fallback for these (`memmove`/`memcmp`/`memchr`
// have none), so the image defines the primitive itself.  `resolve_slot` then
// sees the symbol as defined in the image and binds it to `base + st_value`
// before `resolve_dyn_symbol` is ever consulted.  Volatile byte accesses keep
// LLVM from re-recognising the loops as the very `memcpy`/`memset` they
// implement and re-emitting the PLT call they are meant to satisfy.
//
// The set is the union of the images' undefined symbols that are ifuncs in the
// target i386 libc/libm; a superset is harmless, so it lives in one owner.

use core::ffi::{c_char, c_int, c_void};

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memset(dst: *mut c_void, c: c_int, n: usize) -> *mut c_void {
  let p = dst as *mut u8;
  for i in 0..n {
    core::ptr::write_volatile(p.add(i), c as u8);
  }
  dst
}

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
  let d = dst as *mut u8;
  let s = src as *const u8;
  for i in 0..n {
    core::ptr::write_volatile(d.add(i), core::ptr::read_volatile(s.add(i)));
  }
  dst
}

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
  let d = dst as usize;
  let s = src as usize;
  // No overlap (or dst entirely below src): plain forward copy is safe.
  if d <= s || s.wrapping_add(n) <= d {
    unsafe { memcpy(dst, src, n) }
  } else {
    // Overlapping with dst above src: copy backwards.
    for i in (0..n).rev() {
      core::ptr::write_volatile((dst as *mut u8).add(i), core::ptr::read_volatile((src as *const u8).add(i)));
    }
    dst
  }
}

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int {
  for i in 0..n {
    let x = core::ptr::read_volatile((a as *const u8).add(i));
    let y = core::ptr::read_volatile((b as *const u8).add(i));
    if x != y {
      return (x as c_int) - (y as c_int);
    }
  }
  0
}

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bcmp(a: *const c_void, b: *const c_void, n: usize) -> c_int {
  // SAFETY: the caller guarantees both ranges are `n` readable bytes.
  unsafe { memcmp(a, b, n) }
}

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn memchr(s: *const c_void, c: c_int, n: usize) -> *const c_void {
  let p = s as *const u8;
  for i in 0..n {
    if core::ptr::read_volatile(p.add(i)) == c as u8 {
      return p.add(i) as *const c_void;
    }
  }
  core::ptr::null()
}

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strlen(s: *const c_char) -> usize {
  let mut n = 0usize;
  while core::ptr::read_volatile(s.add(n)) != 0 {
    n += 1;
  }
  n
}

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strcmp(a: *const c_char, b: *const c_char) -> c_int {
  let mut i = 0usize;
  loop {
    let x = core::ptr::read_volatile((a as *const u8).add(i));
    let y = core::ptr::read_volatile((b as *const u8).add(i));
    if x != y || x == 0 {
      return (x as c_int) - (y as c_int);
    }
    i += 1;
  }
}

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strncmp(a: *const c_char, b: *const c_char, n: usize) -> c_int {
  for i in 0..n {
    let x = core::ptr::read_volatile((a as *const u8).add(i));
    let y = core::ptr::read_volatile((b as *const u8).add(i));
    if x != y || x == 0 {
      return (x as c_int) - (y as c_int);
    }
  }
  0
}

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn strncpy(dst: *mut c_char, src: *const c_char, n: usize) -> *mut c_char {
  // Stop after copying the terminator, then zero-fill the remainder: that is
  // what makes this `strncpy` and not `memcpy`, and it is the reason the image
  // cannot borrow libc's -- the two must not be conflated by the optimiser.
  let mut i = 0usize;
  let mut hit_nul = false;
  while i < n {
    let b = core::ptr::read_volatile((src as *const u8).add(i));
    core::ptr::write_volatile((dst as *mut u8).add(i), b);
    i += 1;
    if b == 0 {
      hit_nul = true;
      break;
    }
  }
  if hit_nul {
    while i < n {
      core::ptr::write_volatile((dst as *mut u8).add(i), 0);
      i += 1;
    }
  }
  dst
}

#[inline(never)]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sincosf(x: f32, sin_out: *mut f32, cos_out: *mut f32) {
  // Range-reduce to [-pi/4, pi/4] on the nearest multiple of pi/2 and rebuild
  // the pair from the quadrant, so the polynomials stay short.  Deliberately
  // plain arithmetic: any `f32` method here (`sin`, `round`, `trunc`) lowers to
  // a libm call, and an image that never otherwise touches libm must not gain
  // that dependency (libm may not be mapped in the target at all).
  const FRAC_2_PI: f32 = 0.63661977236758134308;
  const FRAC_PI_2: f32 = 1.57079632679489661923;

  let scaled = x * FRAC_2_PI;
  // Round half away from zero by truncating a biased value; the float-to-int
  // cast saturates, which is harmless for the small angles this sees.
  let biased = if scaled >= 0.0 { scaled + 0.5 } else { scaled - 0.5 };
  let k = biased as i32;
  let r = x - (k as f32) * FRAC_PI_2;

  let r2 = r * r;
  let sin_r = r * (1.0 + r2 * (-0.16666667 + r2 * (0.008333_026 + r2 * -0.000198_074_19)));
  let cos_r = 1.0 + r2 * (-0.5 + r2 * (0.041666_458 + r2 * -0.001388_608_4));

  let (s, c) = match k.rem_euclid(4) {
    0 => (sin_r, cos_r),
    1 => (cos_r, -sin_r),
    2 => (-sin_r, -cos_r),
    _ => (-cos_r, sin_r),
  };
  unsafe {
    *sin_out = s;
    *cos_out = c;
  }
}
