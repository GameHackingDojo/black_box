//! macOS overlay injection through `dlopen`, not a manual map.
//!
//! On Linux and Windows the overlay is manual-mapped: the injector parses the
//! image, lays out its segments and runs its entry point itself.  macOS is the
//! one platform where that is the wrong tool.  The system loader is always
//! present and always correct, and a manually mapped image on macOS would have
//! to reproduce dyld's rebase/bind/ObjC-runtime work; getting any of it wrong
//! gives a library that loads and then crashes on its first message send.
//!
//! So this path writes the image to a temporary `.dylib`, asks the target's own
//! dyld to bring it up with `dlopen`, then reaches back into the target for the
//! overlay's exported entry point and hands it the shared-memory region.  The
//! entry point is what actually arms the renderer; the constructor that
//! `dlopen` runs only spawns a thread that finds no region and stands down, so
//! the two cannot collide -- see `overlay::ctor::start`.
//!
//! # Prerequisites
//!
//! Two macOS policies stand between this and a working injection.  Taking the
//! target's task port (`task_for_pid`) needs root or a target that is neither
//! hardened nor SIP-protected, and a hardened target's *library validation*
//! rejects a `dlopen`ed image it did not sign.  The first is reported by
//! [`RemoteTask::attach`](crate::os::macos::RemoteTask::attach) when it fails;
//! the second is worked around by signing the temporary dylib ad-hoc (see
//! [`adhoc_sign`]) and, for a hardened target, by giving the injector the
//! `com.apple.security.cs.disable-library-validation` entitlement.

use std::io::Write;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::os::macos::{dyld_all_image_infos, RemoteTask};

/// Everything a macOS injection needs to undo itself.
///
/// Unlike Linux and Windows there is no present slot to put back: the overlay
/// installs an ObjC method swizzle inside the target and takes it out again
/// through its own teardown.  What the host holds is where the overlay lives
/// and the addresses teardown needs -- the exported stop routine and the
/// in-flight counter that gates it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverlayInjection {
  /// Where dyld mapped the overlay image.
  pub base_addr: u64,
  /// One past the last byte of the image.
  pub end_addr: u64,
  /// Address of the overlay's exported teardown.
  pub stop: u64,
  /// Address of the overlay's in-flight frame count.
  pub inflight: u64,
}

impl OverlayInjection {
  /// Whether an address is inside the overlay's own mapping.
  pub fn contains(&self, addr: u64) -> bool {
    addr >= self.base_addr && addr < self.end_addr
  }
}

/// The stem the temporary dylib carries, for the image lookup after `dlopen`.
const IMAGE_HINT: &str = "muramasa_overlay";

/// How long the overlay's entry point may refuse before the injection is
/// declared failed.  The constructor's thread and our entry call race, and the
/// loser simply retries; a renderer that never comes up looks the same as one
/// that is not there.
const START_TIMEOUT: Duration = Duration::from_secs(5);

/// Bring the overlay up inside `pid` and hand it the target's frame loop.
///
/// `shm_base` is the `SharedMem` allocation in the target -- the same address
/// the probe reads -- and the overlay is handed `shm_base + REGION_OFFSET`, so
/// it can only name its own half of the region.
pub fn load_overlay(
  pid: i32,
  library_bytes: &[u8],
  shm_base: u64,
) -> Result<OverlayInjection, Box<dyn std::error::Error>> {
  let path = write_temp_dylib(library_bytes)?;
  // Give the image a signature before the loader sees it.  See [`adhoc_sign`].
  adhoc_sign(&path);

  let remote = match RemoteTask::attach(pid) {
    Ok(remote) => remote,
    Err(e) => {
      let _ = std::fs::remove_file(&path);
      return Err(e);
    }
  };

  // `dlopen` opens the vnode and maps it; unlinking the path afterwards does not
  // unmap it, so the overlay stays live while `/tmp` stays clean.  Do it whether
  // the load succeeds or fails -- the file is useless to us either way.
  let handle = remote.dlopen(&path.to_string_lossy());
  let _ = std::fs::remove_file(&path);
  let handle = handle?;
  if handle == 0 {
    return Err(format!("dlopen(\"{}\") returned NULL", path.display()).into());
  }

  // Resolve the overlay's exports through the handle `dlopen` just returned,
  // rather than parsing the image's symbol table by hand: the loader already
  // did that work and will keep doing it correctly across Mach-O changes.
  let entry = remote.dlsym(handle, "muramasa_overlay_entry")?;
  if entry == 0 {
    return Err("overlay image has no `muramasa_overlay_entry`".into());
  }
  let stop = remote.dlsym(handle, "muramasa_overlay_stop").unwrap_or(0);
  let inflight = remote.dlsym(handle, "MURAMASA_OVERLAY_INFLIGHT").unwrap_or(0);

  // Hand over the region.  The constructor thread and this call both reach
  // `overlay::ctor::start`; whichever loses reports "not live yet" instead of
  // racing, so this retries until one of them succeeds or the deadline passes.
  let region = shm_base.wrapping_add(overlay::REGION_OFFSET as u64);
  let deadline = Instant::now() + START_TIMEOUT;
  loop {
    let rc = remote.call(entry, &[region])? as i32;
    if rc == 0 {
      break;
    }
    if Instant::now() >= deadline {
      return Err("overlay entry point never came up (no live renderer)".into());
    }
    std::thread::sleep(Duration::from_millis(20));
  }

  let (base_addr, end_addr) =
    dyld_all_image_infos::find_image(pid, IMAGE_HINT).unwrap_or((0, 0));
  Ok(OverlayInjection { base_addr, end_addr, stop, inflight })
}

/// Ad-hoc sign a freshly written dylib, if `codesign` is available.
///
/// A target running with the hardened runtime enforces *library validation* and
/// refuses to `dlopen` an image that is unsigned or signed with a different
/// Team ID.  An ad-hoc signature (`codesign -s -`) is enough when the target is
/// not hardened, and when it is, the way in is for the *injector* itself to
/// carry `com.apple.security.cs.disable-library-validation` so the process is
/// allowed to load images it did not sign.  Either way the signature costs
/// nothing and removes one class of failure, so it is attempted and its failure
/// is ignored: an unsigned image still loads into a target that is not
/// hardened, which is the common case for a debugger's target.
fn adhoc_sign(path: &std::path::Path) {
  let _ = std::process::Command::new("codesign")
    .args(["--force", "--sign", "-", "--timestamp=none"])
    .arg(path)
    .status();
}

/// Take the overlay back out of a macOS target.
///
/// The image stays mapped -- there is no safe way to unmap a library the
/// target's threads may still be executing inside -- and the swizzle stays
/// installed by design (see the Metal backend): the overlay becomes inert
/// because its exported teardown clears the enabled latch the frame path checks
/// before drawing.  Every step is best-effort, because a detach that fails is
/// still a detach.
pub fn stop_overlay(
  pid: i32,
  injection: &OverlayInjection,
) -> Result<(), Box<dyn std::error::Error>> {
  if injection.stop == 0 {
    return Ok(());
  }
  let remote = RemoteTask::attach(pid)?;
  // The return value is deliberately ignored: the overlay's stop is idempotent
  // and reports nothing the host could act on.
  let _ = remote.call(injection.stop, &[]);
  Ok(())
}

/// Write the overlay image to a unique temp file and return its path.
fn write_temp_dylib(bytes: &[u8]) -> Result<PathBuf, Box<dyn std::error::Error>> {
  let mut path = std::env::temp_dir();
  path.push(format!("muramasa_overlay_{}_{}.dylib", std::process::id(), unique_suffix()));
  let mut file = std::fs::File::create(&path)?;
  file.write_all(bytes)?;
  file.flush()?;
  Ok(path)
}

/// A per-call suffix so two injections into two targets cannot collide.
fn unique_suffix() -> u128 {
  use std::time::{SystemTime, UNIX_EPOCH};
  SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
}
