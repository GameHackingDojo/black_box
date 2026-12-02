use std::path::Path;
use std::process::Command;

/// Copy `src` → `dest`.  Panics with a clear message on failure.
fn copy_or_panic(src: &Path, dest: &Path) {
  std::fs::copy(src, dest).unwrap_or_else(|e| {
    panic!(
      "Failed to copy {}: {} (build the probe crate first: `cargo build -p probe --release`)",
      src.display(),
      e
    )
  });
}

/// Try to copy `src` → `dest`; returns false if `src` doesn't exist.
/// Overwrites an existing `dest` so a freshly rebuilt probe is re-embedded.
fn copy_if_exists(src: &Path, dest: &Path) -> bool {
  if !src.exists() {
    return false;
  }
  std::fs::copy(src, dest).unwrap_or_else(|e| panic!("Failed to copy {}: {}", src.display(), e));
  true
}

/// Coarse human age for a span of seconds ("4m", "3h", "2d").  The number a
/// reader actually wants is how far behind the artifact is, not its timestamp,
/// so this formats the gap rather than the date.
fn age(secs: u64) -> String {
  for (n, unit) in [(86_400, "d"), (3600, "h"), (60, "m")] {
    if secs >= n {
      return format!("{}{}", secs / n, unit);
    }
  }
  format!("{secs}s")
}

/// `p`'s mtime in whole seconds since the Unix epoch, or `None` if unreadable.
/// Only used to make a staleness warning actionable, so it deliberately avoids
/// pulling in a date/time crate to format two numbers.
fn mtime_secs(p: &Path) -> Option<u64> {
  std::fs::metadata(p).ok()?.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok().map(|d| d.as_secs())
}

/// Build the probe crate (host target) through a nested `cargo` invocation
/// directed at a DEDICATED target dir (`target/probe-build`).
///
/// The dedicated target dir guarantees the nested cargo uses a *different*
/// lock file from the enclosing build, so there is no shared-lock deadlock
/// regardless of which workspace root this build script runs under (Muramasa
/// or the black_box workspace itself).  That makes plain `cargo b -r` in
/// Muramasa enough to rebuild and re-embed the probe — no manual
/// `cargo build -p probe` step required.
fn build_probe(workspace_root: &std::path::Path, artifact_lib: &str) -> std::path::PathBuf {
  let probe_target = workspace_root.join("target/probe-build");
  let output = Command::new("cargo").args(["build", "--release", "--lib", "-p", "probe", "--target-dir", probe_target.to_str().unwrap()]).current_dir(workspace_root).output().expect("failed to spawn cargo for probe");
  if !output.status.success() {
    eprintln!("{}", String::from_utf8_lossy(&output.stdout));
    eprintln!("{}", String::from_utf8_lossy(&output.stderr));
    panic!("probe build failed ({})", output.status);
  }
  probe_target.join("release").join(artifact_lib)
}

fn main() {
  let out_dir = std::env::var("OUT_DIR").unwrap();
  let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
  let workspace_root = std::path::Path::new(&manifest_dir).parent().unwrap();
  let probe_dir = workspace_root.join("probe");

  // Rebuild + re-embed whenever anything that feeds the probe changes.
  //
  // `shm_abi` belongs in this list, not just the probe's own files: the probe
  // links it and the two must agree byte-for-byte on the SharedMem layout, so
  // an edit there invalidates the embedded probe exactly as much as an edit to
  // `probe/src/lib.rs`.  It used to be missing, which meant an ABI-only change
  // shipped the OLD probe against the NEW layout — and the version handshake
  // was the only thing standing between that and a misread struct.
  let probe_src = probe_dir.join("src/lib.rs");
  println!("cargo:rerun-if-changed={}", probe_src.display());
  println!("cargo:rerun-if-changed={}", probe_dir.join("Cargo.toml").display());
  println!("cargo:rerun-if-changed={}", workspace_root.join("shm_abi/src/lib.rs").display());
  println!("cargo:rerun-if-changed={}", workspace_root.join("image_libc/src/lib.rs").display());
  println!("cargo:rerun-if-changed={}", workspace_root.join("image_libc/Cargo.toml").display());

  // ── Build x86_64 probe ──
  #[cfg(target_os = "linux")]
  {
    let dest = std::path::Path::new(&out_dir).join("libprobe.so");
    let built = build_probe(&workspace_root, "libprobe.so");

    // Fallback for odd cases (e.g. unpackaged toolchains, offline builds):
    // use the prebuilt blob from this workspace's release dir.
    let fallback = workspace_root.join("target/release/libprobe.so");
    if built.exists() {
      copy_or_panic(&built, &dest);
    } else if copy_if_exists(&fallback, &dest) {
      println!("cargo:warning=probe artifact missing after nested build; used prebuilt blob target/release/libprobe.so");
    } else {
      panic!("probe build produced no artifact and no prebuilt blob found — hint: `cargo build --release -p probe` in black_box");
    }

    // i686 probe (libprobe32.so) for 32-bit target support.
    //
    // The build is attempted on EVERY run and is never skipped just because an
    // artifact happens to exist.  That ordering is the entire fix: this block
    // used to copy first and build only as a fallback, so once libprobe.so had
    // been produced for the i686 triple the script embedded that same file
    // forever.  Probe changes reached the 64-bit target while the 32-bit target
    // silently kept running whatever was built last — surfacing as a 32-bit-only
    // failure that looks like a kernel problem.  This mirrors how the x86_64
    // probe above has always worked, and cargo is incremental, so an
    // already-current tree costs a fraction of a second.
    //
    // The dedicated target dir is not optional.  Without it this nested cargo
    // targets `<workspace>/target`, which is exactly the dir the *enclosing*
    // build holds a lock on for as long as this build script runs — so any
    // `cargo build` inside the black_box workspace deadlocked here forever
    // (nested cargo blocked in `locks_lock_inode_wait` on the parent, parent
    // blocked on the script).  The 64-bit block above gets this right; this one
    // did not, and it also made black_box builds collide with a concurrent
    // build of any other crate that embeds this one.
    let probe_target32 = workspace_root.join("target/probe-build32");
    let src32 = probe_target32.join("i686-unknown-linux-gnu/release/libprobe.so");
    let dest32 = std::path::Path::new(&out_dir).join("libprobe32.so");
    let built32 = Command::new("cargo")
      .args([
        "build",
        "--release",
        "--lib",
        "-p",
        "probe",
        "--target",
        "i686-unknown-linux-gnu",
        "--target-dir",
        probe_target32.to_str().unwrap(),
      ])
      .current_dir(&workspace_root)
      .status()
      .map(|s| s.success())
      .unwrap_or(false);
    // Where an older layout (before the dedicated dir) would have left it.
    let legacy32 = workspace_root.join("target/i686-unknown-linux-gnu/release/libprobe.so");
    if built32 && src32.exists() {
      copy_or_panic(&src32, &dest32);
    } else if copy_if_exists(&src32, &dest32) {
      // Rebuild failed but an older artifact is on disk.  Embed it so 32-bit
      // support is not lost outright, but never quietly: name both timestamps
      // so a stale 32-bit probe is identifiable from the build log alone.
      let behind = match (mtime_secs(&src32), mtime_secs(&probe_src)) {
        (Some(art), Some(src)) if art < src => format!("built {} before the probe source was last modified", age(src - art)),
        _ => "of unknown age".to_string(),
      };
      println!(
        "cargo:warning=i686 probe rebuild FAILED — embedding STALE {}, {behind}. 32-bit target support may not match this build.",
        src32.display()
      );
    } else if copy_if_exists(&legacy32, &dest32) {
      // Nothing in the dedicated dir yet — a tree that predates it still has the
      // artifact in the old location.
      let behind = match (mtime_secs(&legacy32), mtime_secs(&probe_src)) {
        (Some(art), Some(src)) if art < src => format!("built {} before the probe source was last modified", age(src - art)),
        _ => "of unknown age".to_string(),
      };
      println!(
        "cargo:warning=i686 probe rebuild FAILED — embedding STALE {} from the pre-dedicated-dir layout, {behind}. Run `cargo build --release -p probe --target i686-unknown-linux-gnu` in black_box to refresh it.",
        legacy32.display()
      );
    } else {
      println!("cargo:warning=i686 probe build failed and no artifact found — 32-bit target support unavailable");
      // `dbg/src/internal.rs` embeds this path with `include_bytes!`, which is a
      // compile-time error when the file is absent. Write an empty image so the
      // build still succeeds: injecting a 32-bit target then fails at runtime
      // with "no i686 probe library was provided" instead of breaking the build.
      std::fs::write(&dest32, b"").unwrap_or_else(|e| panic!("Failed to write {}: {}", dest32.display(), e));
    }
  }

  #[cfg(target_os = "windows")]
  {
    let release = workspace_root.join("target/release");
    let src = release.join("probe.dll");
    let dest = std::path::Path::new(&out_dir).join("probe.dll");
    copy_or_panic(&src, &dest);
  }

  #[cfg(target_os = "macos")]
  {
    let release = workspace_root.join("target/release");
    let src = release.join("libprobe.dylib");
    let dest = std::path::Path::new(&out_dir).join("libprobe.dylib");
    copy_or_panic(&src, &dest);
  }
}
