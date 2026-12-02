//! Injected library constructor.
//!
//! Kept separate from `lib.rs` because it is the one part of the overlay that
//! runs *instead of* the caller: it fires when the dynamic loader maps this
//! library, at a point where the host may not even exist yet.
//!
//! # Why a thread, and why this is so defensive
//!
//! `probe` establishes the pattern and the reasons are worth restating, because
//! the overlay inherits every one of them:
//!
//! * **A thread, not the constructor body.**  Library constructors run under
//!   the loader's lock on whatever thread triggered the load.  Work done there
//!   can deadlock against another library's constructor, and cannot use TLS
//!   (`__tls_get_addr` needs a loader that has finished setting up).  The
//!   constructor therefore does nothing but spawn one thread and return.
//!
//! * **No region means no work.**  Under manual mapping the library's own
//!   constructors never run; the injector calls an exported entry point
//!   directly and fills in the region pointer itself.  So the region is
//!   resolved here from whatever the injector published, and its absence is a
//!   normal outcome, not an error to shout about inside someone else's process.
//!
//! * **Never unwind.**  A panic crossing the loader's frames aborts the target.
//!   Every fallible step below therefore returns a value rather than
//!   propagating an error, and the one `unsafe` block that can fail is
//!   surrounded by nothing that panics.

use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

use shm_abi::OverlayState;

/// The overlay's entry table, published by the injector before it jumps to
/// [`muramasa_overlay_entry`] (manual mapping), or resolved by the loader
/// mapping the library normally.
///
/// Null until resolved.  Only ever written once, before the thread that reads
/// it starts.
static REGION: AtomicPtr<OverlayState> = AtomicPtr::new(std::ptr::null_mut());

/// Whether the overlay has already come up.
///
/// Manual mapping and ordinary `dlopen` can both reach the entry point -- a
/// probe that was mapped by hand and a library that was also opened normally
/// would both run it -- and creating two ImGui contexts is a crash, not a
/// duplicate.
static STARTED: AtomicBool = AtomicBool::new(false);

/// The injected library's entry point.
///
/// Exported for the injector to call directly when the library is mapped by
/// hand and no constructor will run.  `region` is the address the injector
/// already mapped the shared-memory state at; pass null when the library was
/// loaded normally and should resolve its own.
///
/// # Safety
///
/// `state` must be null, or a pointer to the `overlay` field of a live
/// `shm_abi::SharedMem` that outlives this library -- that is,
/// `base + crate::REGION_OFFSET`.  Passing anything else corrupts the overlay's
/// own state, which is a bug in the injector rather than something recoverable
/// here.
///
/// Returns 0 when a live overlay exists and -1 when it does not, so the caller
/// can tell "no renderer compiled in" from "no region at all" and report it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn muramasa_overlay_entry(state: *mut OverlayState) -> i32 {
  if !state.is_null() {
    REGION.store(state, Ordering::Release);
  }
  match start() {
    true => 0,
    false => -1,
  }
}

/// Bring the overlay up, if it is not already.
///
/// Returns whether a live overlay exists afterwards, which is false when the
/// region never resolved or when no render backend was compiled in.  Both are
/// normal: the caller reports the difference to the user rather than treating
/// it as a failure of the injection.
pub fn start() -> bool {
  // `swap` rather than `load` + `store`: two callers racing here must not both
  // decide they are first.
  //
  // The second caller gets the *honest* answer rather than an unconditional
  // `true`.  Two callers is not hypothetical: the macOS injector brings the
  // library up with `dlopen`, whose constructor arms this latch on a thread of
  // its own, and then calls the entry point to hand over the region.  If that
  // call lands while the constructor's thread is still between here and its own
  // verdict, an unconditional `true` would tell the injector a live overlay
  // exists at a moment when none does -- and it would stop waiting.  Answering
  // with [`crate::CONTEXT_LIVE`] says exactly what is known: an overlay exists
  // once one has been built, and not before.
  if STARTED.swap(true, Ordering::AcqRel) {
    return crate::CONTEXT_LIVE.load(Ordering::Acquire);
  }

  let raw = REGION.load(Ordering::Acquire);
  if raw.is_null() {
    // Nothing to publish into and nothing to read from.  Reset the latch so a
    // later attach that does resolve the region is not silently skipped.
    STARTED.store(false, Ordering::Release);
    return false;
  }

  // SAFETY: `REGION` only ever holds the pointer the injector handed us, and
  // the injector unmaps the region only after this library is unloaded.
  let state = unsafe { &*raw };
  let live = crate::overlay_start(state);
  if !live {
    STARTED.store(false, Ordering::Release);
  }
  live
}

/// Tear the overlay down and forget the region.
///
/// Forgets the region even when the overlay never came up: a failed start still
/// left a pointer behind, and a later attach must not inherit a mapping the
/// injector is about to unmap.
pub fn stop() {
  if STARTED.swap(false, Ordering::AcqRel) {
    crate::overlay_stop();
  }
  REGION.store(std::ptr::null_mut(), Ordering::Release);
}

/// Ordinary `dlopen` path: spawn a thread and let it do the work.
///
/// Everything interesting happens off the loader's lock, for the reasons in the
/// module docs.  A failure to spawn the thread is swallowed: the overlay simply
/// never comes up, which the host reports from `visible` staying clear.
///
/// Unix-only.  On Windows the overlay is only ever brought up through the
/// exported entry point (see `injector::os::windows`), so there is no
/// `LoadLibrary`-style path that needs a constructor to notice it.
#[cfg(all(not(test), unix))]
#[ctor::ctor]
fn muramasa_overlay_ctor() {
  // Linked into a host-side binary (tests, tools), the constructor must not
  // fire -- exactly the gate `probe` uses, and for the same reason.
  #[cfg(target_os = "linux")]
  // Skip by default to avoid crashing host binaries that link this crate.
  // Set OVERLAY_CTOR_ENABLE=1 to allow ctor in dlopen/LD_PRELOAD contexts.
  if std::env::var("OVERLAY_CTOR_ENABLE").map(|v| v != "1").unwrap_or(true) {
    return;
  }
  unsafe {
    libc::pthread_create(
      std::ptr::null_mut(),
      std::ptr::null_mut(),
      bootstrap,
      std::ptr::null_mut(),
    );
  }
}

/// Thread body for the `dlopen` path.
///
/// Takes the argument `pthread_create` passes and returns null, which is how it
/// says "no exit value".  The real work lives in [`start`] so the same code path
/// serves both the loader and the manual-mapping entry point.
#[cfg(all(not(test), unix))]
extern "C" fn bootstrap(_arg: *mut libc::c_void) -> *mut libc::c_void {
  start();
  std::ptr::null_mut()
}

#[cfg(test)]
mod tests {
  use super::*;

  /// With no region there is nothing to publish into, so `start` must refuse --
  /// and must leave the latch clear, or a later attach that *does* resolve the
  /// region would be silently skipped for the rest of the process's life.
  #[test]
  fn start_refuses_without_a_region_and_clears_the_latch() {
    assert!(!STARTED.load(Ordering::Acquire), "test began with a stale latch");
    assert!(!start(), "start must refuse to come up without a region");
    assert!(!STARTED.load(Ordering::Acquire), "a failed start left the latch set");
  }

  /// A passed region is accepted -- which is the whole difference between "no
  /// region" and "no renderer" -- and `visible` stays clear because this build
  /// has no backend, so the host is never told a window exists that does not.
  ///
  /// Backend-less builds only: with a backend compiled in, `start` legitimately
  /// comes up, and the Vulkan one reports `visible` from the moment it starts a
  /// render context.  Asserting "refused" there would be asking a real device
  /// not to exist.
  ///
  /// The fixture is inside the test for the same reason: an all-zero entry table
  /// is only valid to hand over when nothing will read it, which is exactly the
  /// case this test is about.
  #[test]
  #[cfg(not(any(feature = "opengl", feature = "vulkan", feature = "vulkan-native", feature = "d3d", feature = "metal")))]
  fn an_explicitly_passed_region_is_what_unlocks_start() {
    // SAFETY: `OverlayState` is a `repr(C)` record of integers, atomics and
    // byte arrays, all of which have a valid all-zero bit pattern.
    let mut region = Box::new(unsafe { std::mem::zeroed::<OverlayState>() });
    let rc = unsafe { muramasa_overlay_entry(&mut *region as *mut OverlayState) };
    assert_eq!(rc, -1, "no backend is compiled in, so start must report failure");
    assert!(REGION.load(Ordering::Acquire) != std::ptr::null_mut(), "the region was not adopted");
    assert!(!region.visible.load(Ordering::Acquire), "reported visible with no renderer");
    stop();
  }
}
