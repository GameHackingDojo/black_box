//! In-target diagnostics shared by every backend.
//!
//! `note` and `note_hex` used to live in `vk`, because that was the only
//! backend that needed them; a second (D3D) and a third would too, so they
//! move here rather than growing an accidental dependency on the Vulkan module.
//! They are written to the target's inherited stderr -- a human watching the
//! launcher sees them -- *and* mirrored to a fixed file, because that stderr is
//! a pipe into whatever launched the target and nothing reads it back.
//!
//! Neither sink allocates or takes a lock, because the present path is where
//! these run.

use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

/// The file the notes are mirrored to, chosen so the host can always find it.
///
/// `-1` is "not opened yet", `-2` "could not open" (a target in a private mount
/// namespace has no such path); any other value is the descriptor.  The path can
/// be redirected with `MURAMASA_OVERLAY_LOG`, which is the escape hatch for a
/// sandboxed target whose `/tmp` the host cannot see.
static LOG_FILE: AtomicI32 = AtomicI32::new(-1);

/// The mirror descriptor, opening the file on first use.  Returns a negative
/// value when there is nowhere to write.
fn log_fd() -> i32 {
  let mut fd = LOG_FILE.load(Ordering::Acquire);
  if fd == -1 {
    let opened = unsafe {
      let override_path = libc::getenv(c"MURAMASA_OVERLAY_LOG".as_ptr());
      let path = if override_path.is_null() {
        c"/tmp/muramasa-overlay.log".as_ptr()
      } else {
        override_path
      };
      libc::open(
        path,
        libc::O_WRONLY | libc::O_CREAT | libc::O_APPEND,
        0o644,
      )
    };
    let desired = if opened < 0 { -2 } else { opened };
    match LOG_FILE.compare_exchange(-1, desired, Ordering::AcqRel, Ordering::Acquire) {
      Ok(_) => fd = desired,
      Err(current) => {
        if opened >= 0 {
          unsafe { libc::close(opened) };
        }
        fd = current;
      }
    }
  }
  fd
}

fn write_all(fd: i32, message: &str) {
  unsafe {
    let bytes = message.as_bytes();
    let mut n = 0usize;
    while n < bytes.len() {
      let res = libc::write(fd, bytes[n..].as_ptr() as *const c_void, bytes[n..].len().try_into().unwrap());
      if res <= 0 {
        break;
      }
      n += res as usize;
    }
  }
}

fn emit(message: &str) {
  write_all(2, message);
  let fd = log_fd();
  if fd >= 0 {
    write_all(fd, message);
  }
}

/// Monotonic milliseconds since an arbitrary fixed point.
///
/// The mirror log is append-only and shared by every launch, so a bare sequence
/// of notes cannot say whether a line belongs to this run or the last one, nor
/// whether two lines are adjacent in time.  A stamp on every line is what makes
/// a rare event -- an overlay frame that had to be skipped -- placeable against
/// the input that provoked it.
///
/// Unix-only: `clock_gettime` is the POSIX clock, and a backend that cannot
/// offer it (Windows) logs unstamped rather than failing to build.
#[cfg(unix)]
fn millis() -> u64 {
  // SAFETY: `clock_gettime` writes only the `timespec` it is handed.
  let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
  unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
  (ts.tv_sec as u64).wrapping_mul(1_000).wrapping_add((ts.tv_nsec as u64) / 1_000_000)
}

/// Emit a `[<ms>] ` prefix, so lines are ordered and datable.
#[cfg(unix)]
fn stamp() {
  let mut buf = [0u8; 24];
  let mut v = millis();
  let mut i = buf.len();
  if v == 0 {
    i -= 1;
    buf[i] = b'0';
  } else {
    while v != 0 && i > 0 {
      i -= 1;
      buf[i] = b'0' + (v % 10) as u8;
      v /= 10;
    }
  }
  emit("[");
  // SAFETY: `buf[i..]` was filled with ASCII digits above.
  emit(unsafe { std::str::from_utf8_unchecked(&buf[i..]) });
  emit("] ");
}

/// Windows has no `clock_gettime`; diagnostics go out unstamped there.
#[cfg(not(unix))]
fn stamp() {}

/// Write a fixed diagnostic to the target's stderr.
#[inline]
pub(crate) fn note(message: &str) {
  stamp();
  emit(message);
}

/// Claim the once-per-process slot keyed by `key`, or report it already claimed.
///
/// A hash into an atomic bitmask rather than a lock, for the same reason
/// [`note`] avoids one: this runs on the target's render thread, inside someone
/// else's driver call, and a diagnostic that can deadlock is worse than no
/// diagnostic.  A hash collision can only suppress a line, never invent one.
fn claim(key: &str) -> bool {
  static SEEN: [AtomicU64; 4] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
  // FNV-1a, so the same text always claims the same bit within a run.
  let mut hash = 0xcbf2_9ce4_8422_2325u64;
  for byte in key.as_bytes() {
    hash ^= *byte as u64;
    hash = hash.wrapping_mul(0x100_0000_01b3);
  }
  let bit = 1u64 << (hash % 64);
  let word = (hash / 64) as usize % SEEN.len();
  SEEN[word].fetch_or(bit, Ordering::AcqRel) & bit == 0
}

/// Write `label` followed by `value` in hexadecimal and a newline.
#[inline]
pub(crate) fn note_hex(label: &str, value: u64) {
  stamp();
  emit_hex(label, value);
}

/// The shared body of [`note_hex`].
#[inline]
fn emit_hex(label: &str, value: u64) {
  let mut buf = [0u8; 32];
  let mut v = value;
  let mut i = buf.len();
  if v == 0 {
    i -= 1;
    buf[i] = b'0';
  } else {
    while v != 0 && i > 0 {
      let digit = (v & 0xF) as u8;
      i -= 1;
      buf[i] = if digit < 10 { b'0' + digit } else { b'a' + (digit - 10) };
      v >>= 4;
    }
  }
  let s = unsafe { std::str::from_utf8_unchecked(&buf[i..]) };
  emit(label);
  emit("=0x");
  emit(s);
  emit("\n");
}

/// Write `reason` to the target's stderr, once per process.
///
/// For the frame path, which runs sixty times a second: most of its early
/// exits -- no device, no encoder, a target that presents nothing drawable --
/// are permanent, so printing them every frame would bury everything else in
/// the log and cost the frame time the overlay exists to stay out of.
pub(crate) fn once(reason: &str) {
  if claim(reason) {
    stamp();
    emit(reason);
    emit("\n");
  }
}
