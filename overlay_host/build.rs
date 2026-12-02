//! Build and embed one overlay image per render backend.
//!
//! The overlay's backend is a compile-time feature, so "pick the backend that
//! fits the target" is a question of which *image* to map, not a runtime switch
//! inside one image.  This script builds each variant into a dedicated target
//! dir and copies it to `OUT_DIR`, where the crate `include_bytes!`s it.
//!
//! The dedicated target dirs are not optional.  Without them the nested cargo
//! targets the workspace `target/`, which is exactly the dir the enclosing
//! build holds a lock on for as long as this script runs, and the two deadlock.
//! `dbg/build.rs` does the same thing for the probe, for the same reason.
//!
//! The image is built for the *target* the host crate is being compiled for,
//! not the machine this script runs on.  When the two differ -- cross-compiling
//! Muramasa for Windows from Linux, say -- the nested build has to be told
//! `--target` or it would hand back a `.so` for a `.dll` slot.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Build `overlay` with a single render feature and copy the resulting cdylib
/// to `OUT_DIR/<out_name>`.
///
/// `cross` is the target triple to pass `--target`, or `None` for a native
/// build (which keeps the plain `target/<profile>` layout).
fn build_variant(root: &Path, out_dir: &Path, cross: Option<&str>, feature: &str, artifact: &str, out_name: &str) {
  let target_dir = root.join(format!("target/overlay-build-{feature}"));
  let mut cmd = Command::new("cargo");
  cmd.args(["build", "--release", "-p", "overlay", "--features", feature, "--target-dir", target_dir.to_str().unwrap()]);
  if let Some(triple) = cross {
    cmd.args(["--target", triple]);
  }
  let output = cmd.current_dir(root).output().unwrap_or_else(|e| panic!("failed to spawn cargo for overlay ({feature}): {e}"));
  if !output.status.success() {
    eprintln!("{}", String::from_utf8_lossy(&output.stdout));
    eprintln!("{}", String::from_utf8_lossy(&output.stderr));
    panic!("overlay ({feature}) build failed ({})", output.status);
  }
  let built = match cross {
    Some(triple) => target_dir.join(triple).join("release").join(artifact),
    None => target_dir.join("release").join(artifact),
  };
  let dest = out_dir.join(out_name);
  std::fs::copy(&built, &dest).unwrap_or_else(|e| panic!("copy {} -> {}: {e}", built.display(), dest.display()));
}

/// Build one overlay image for `cross`, but never fail the enclosing build.
///
/// The i386 image is an addition, not a requirement: a host that has never
/// installed the `i686-unknown-linux-gnu` Rust target (and a 32-bit libc to link
/// against) cannot produce it, and refusing to build the whole of Muramasa over
/// a target the user may never attach to would be a worse outcome than the
/// feature being quietly absent.  So a failure keeps the image already embedded
/// from an earlier build, and otherwise writes an empty placeholder so
/// `include_bytes!` still finds a file.  The injector turns an empty image into
/// a clear "target is 32-bit but no i386 overlay image was provided" error at
/// the moment it would actually be needed.
fn build_variant_tolerant(root: &Path, out_dir: &Path, cross: &str, feature: &str, artifact: &str, out_name: &str) -> bool {
  let target_dir = root.join(format!("target/overlay-build-{feature}"));
  let built = target_dir.join(cross).join("release").join(artifact);
  let dest = out_dir.join(out_name);
  let ok = Command::new("cargo")
    .args(["build", "--release", "-p", "overlay", "--features", feature, "--target-dir", target_dir.to_str().unwrap(), "--target", cross])
    .current_dir(root)
    .status()
    .map(|s| s.success())
    .unwrap_or(false)
    && built.exists();
  if ok {
    std::fs::copy(&built, &dest).unwrap_or_else(|e| panic!("copy {} -> {}: {e}", built.display(), dest.display()));
    return true;
  }
  if dest.exists() {
    println!("cargo:warning={cross} overlay ({feature}) build failed; keeping the previously embedded image");
    return true;
  }
  println!("cargo:warning={cross} overlay ({feature}) build failed (is the Rust `{cross}` target installed?); writing an empty placeholder -- 32-bit targets will report no available image");
  std::fs::write(&dest, b"").unwrap_or_else(|e| panic!("write {}: {e}", dest.display()));
  false
}

fn main() {
  let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
  let manifest_dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
  let root = Path::new(&manifest_dir).parent().unwrap();

  let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
  let target = std::env::var("TARGET").unwrap_or_default();
  let host = std::env::var("HOST").unwrap_or_default();
  let cross = (target != host).then_some(target.as_str());

  // Rebuild + re-embed whenever anything the overlay's bytes depend on changes.
  // `shm_abi` belongs here because the injected half links it and the two must
  // agree byte-for-byte on the `OverlayState` layout; `image_libc` because it
  // supplies the block/string/math primitives the image links in.
  for rel in ["overlay/src", "overlay/Cargo.toml", "shm_abi/src", "shm_abi/Cargo.toml", "image_libc/src", "image_libc/Cargo.toml"] {
    println!("cargo:rerun-if-changed={}", root.join(rel).display());
  }

  match target_os.as_str() {
    "linux" => {
      build_variant(root, &out_dir, cross, "vulkan", "liboverlay.so", "liboverlay_vk.so");
      build_variant(root, &out_dir, cross, "vulkan-native", "liboverlay.so", "liboverlay_vknative.so");
      build_variant(root, &out_dir, cross, "opengl", "liboverlay.so", "liboverlay_gl.so");

      // A 32-bit target -- an x86 Wine/Proton target under a 64-bit host -- needs
      // an i386 image, because an x86-64 `.so` cannot be mapped into it.  Build
      // the same three variants for i686 and embed them under `<name>32.so`; the
      // injector picks by the target's bitness.  When this crate is itself being
      // built for i686 the images above already are 32-bit, so they are mirrored
      // into the 32-bit slots rather than rebuilt.
      if target == "i686-unknown-linux-gnu" {
        for name in ["liboverlay_vk.so", "liboverlay_vknative.so", "liboverlay_gl.so"] {
          let mirror = name.replace(".so", "32.so");
          std::fs::copy(out_dir.join(name), out_dir.join(&mirror)).unwrap_or_else(|e| panic!("mirror {name} -> {mirror}: {e}"));
        }
      } else {
        let i686 = "i686-unknown-linux-gnu";
        build_variant_tolerant(root, &out_dir, i686, "vulkan", "liboverlay.so", "liboverlay_vk32.so");
        build_variant_tolerant(root, &out_dir, i686, "vulkan-native", "liboverlay.so", "liboverlay_vknative32.so");
        build_variant_tolerant(root, &out_dir, i686, "opengl", "liboverlay.so", "liboverlay_gl32.so");
      }
    }
    "windows" => {
      build_variant(root, &out_dir, cross, "vulkan-native", "overlay.dll", "liboverlay_vknative.dll");
      build_variant(root, &out_dir, cross, "opengl", "overlay.dll", "liboverlay_gl.dll");
      build_variant(root, &out_dir, cross, "d3d", "overlay.dll", "liboverlay_d3d.dll");
    }
    "macos" => {
      // On macOS the overlay is built as a .dylib and comes in through dlopen
      // after the injector swizzles (the injector also carries the dlopen path).
      // Two backends live here: Metal (CAMetalLayer targets) and OpenGL
      // (NSOpenGLContext targets), each with its own swizzle.
      let skip = std::env::var("MURAMASA_SKIP_OVERLAY_IMAGES").is_ok();
      if skip {
        println!("cargo:warning=MURAMASA_SKIP_OVERLAY_IMAGES set; writing empty macOS overlay placeholder");
        for name in ["overlay_metal.dylib", "overlay_gl.dylib"] {
          std::fs::write(out_dir.join(name), b"").unwrap();
        }
        return;
      }
      build_variant(root, &out_dir, cross, "metal", "liboverlay.dylib", "overlay_metal.dylib");
      build_variant(root, &out_dir, cross, "opengl", "liboverlay.dylib", "overlay_gl.dylib");
    }
    _ => {}
  }
}