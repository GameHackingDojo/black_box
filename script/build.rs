//! Builds the built-in plugins into components and puts them where the crate can
//! embed them with `include_bytes!`.
//!
//! # Why this exists rather than a build script in each plugin
//!
//! Two halves of one job, and only one of them can live in the plugin:
//!
//!   * Compiling a plugin crate to `wasm32-unknown-unknown` is that plugin's own
//!     `cargo build`, so it stays there.
//!   * Turning that core module into a *component* needs the WIT interface it
//!     implements, encoded into a `component-type` custom section, and then the
//!     component encoder. The WIT is the host's, not the plugin's -- the host is
//!     what the plugin has to be loadable by -- so this half belongs on the host
//!     side, and a plugin must not be able to change the interface it claims.
//!
//! # The nested cargo, and why it gets its own target directory
//!
//! Building the plugin requires invoking `cargo` from inside a build script.
//! Cargo takes a lock on its target directory for the duration of a build, and a
//! nested invocation sharing the enclosing target directory deadlocks against
//! itself. `target/probe-build` is the same arrangement `dbg/build.rs` already
//! uses for the probe, and the reason it works is the separate lock file rather
//! than any ordering of the two builds.
//!
//! # No tool on PATH
//!
//! Every step here is a library call. A build that needed `wit-bindgen` or
//! `wasm-tools` installed would work on the machine that wrote it and fail on
//! every other one, and "it built on mine" is exactly the kind of claim that
//! costs a day to disprove.

use std::path::{Path, PathBuf};
use std::process::Command;

/// A built-in plugin: the crate that makes it, the name its component is filed
/// under, and the WIT world it implements.
struct Builtin {
  /// Crate name, as passed to `cargo build -p`.
  crate_name: &'static str,
  /// Directory holding the crate, relative to the workspace root.
  dir: &'static str,
  /// The world the component is built from. A plugin that named a world its
  /// host does not know about would fail here, at build time, rather than at
  /// load time in front of a user.
  world: &'static str,
  /// Component file name, without extension, inside `OUT_DIR`.
  out: &'static str,
}

/// Every built-in plugin.
///
/// A plugin added to this list is built and embedded. Nothing else has to change:
/// the loader finds components by scanning the plugins directory, and a shipped
/// one is deployed there on launch, so a new entry here becomes available to the
/// UI on the next start with no other wiring.
///
/// The crate and the world are not the same name, and the reason is worth keeping
/// in mind before "tidying" it. `crate_name` and `dir` name the *source* -- which
/// is currently a port of one particular script-authoring tool's templates, and
/// saying so in the directory is honest about where the payload came from. `out`
/// names what the *user* sees in their plugins folder, and that has to describe
/// what the thing does rather than where it came from: a user deciding whether to
/// delete `script-templates.wasm` is reading a capability, not a provenance.
/// A file named after its origin would be a file a user is unsure they may
/// remove.
const BUILTINS: &[Builtin] = &[Builtin {
  crate_name: "asm-script-templates",
  dir: "script/plugins/asm-script-templates",
  world: "script-templates",
  out: "script-templates",
}];

fn main() {
  let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
  let script_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
  // `script/` is a member of the black_box workspace, so the root is one level up.
  let root = script_dir.parent().expect("script has a parent directory").to_path_buf();
  let wit_dir = root.join("wit");

  // Rebuild when anything that can change a component's bytes changes.
  //
  // `rerun-if-changed` on the WIT is the one that is easiest to forget and most
  // expensive to forget: a WIT edit that did not re-run this script would leave
  // the old component embedded next to the new interface, and the mismatch would
  // surface as a plugin that fails to load in a version nobody changed.
  for wit in ["plugin.wit", "black-box.wit"] {
    let p = wit_dir.join(wit);
    if p.exists() {
      println!("cargo:rerun-if-changed={}", p.display());
    }
  }
  println!("cargo:rerun-if-changed={}", script_dir.join("build.rs").display());
  println!("cargo:rerun-if-env-changed=MURAMASA_SKIP_PLUGIN_BUILD");

  for b in BUILTINS {
    let dir = root.join(b.dir);
    // The extractor is listed alongside the data it produced. It does not feed
    // the build, so editing it should not invalidate anything on its own -- but
    // the bodies it writes are the plugin's payload, and a stale component after
    // a re-extract is the exact failure this repository already paid for once
    // with a stale probe.
    watch_plugin(&dir);
    if std::env::var_os("MURAMASA_SKIP_PLUGIN_BUILD").is_some() {
      continue;
    }
    let bytes = build_component(&dir, b, &root, &wit_dir);
    let dest = out_dir.join(format!("{}.wasm", b.out));
    std::fs::write(&dest, &bytes).unwrap_or_else(|e| panic!("could not write {}: {e}", dest.display()));
    println!("cargo:rustc-env=PLUGIN_{}={}", b.out.to_uppercase().replace('-', "_"), dest.display());
  }
}

/// Emit a `rerun-if-changed` for every file that goes into a plugin's component.
fn watch_plugin(dir: &Path) {
  println!("cargo:rerun-if-changed={}", dir.join("Cargo.toml").display());
  println!("cargo:rerun-if-changed={}", dir.join("extract_templates.py").display());
  // Recursive, because the payload is a directory of body files and a change to
  // a body is the single most likely edit anyone makes to a plugin.
  walk(dir.join("src"), &mut |p| println!("cargo:rerun-if-changed={}", p.display()));
}

fn walk(dir: PathBuf, out: &mut impl FnMut(&Path)) {
  let Ok(rd) = std::fs::read_dir(&dir) else { return };
  for e in rd.flatten() {
    let p = e.path();
    if p.is_dir() {
      walk(p, out);
    } else {
      out(&p);
    }
  }
}

/// Build one plugin and return its component bytes.
fn build_component(dir: &Path, b: &Builtin, root: &Path, wit_dir: &Path) -> Vec<u8> {
  // A dedicated target directory, so the nested cargo does not contend for the
  // lock the enclosing build is holding. See the note at the top of this file.
  let target = root.join("target/plugin-build");
  // `--manifest-path` rather than `-p` from the enclosing workspace root. The
  // plugin is its own workspace, so that root has no member by the crate's name
  // to select -- and pointing at the manifest works for a member, a nested
  // workspace and a path dependency alike, so nothing here has to know where a
  // plugin happens to live.
  let manifest = dir.join("Cargo.toml");
  let status = Command::new(cargo_exe()).args(["build", "--release", "--target", "wasm32-unknown-unknown", "--manifest-path"]).arg(&manifest).arg("--target-dir").arg(&target).status().unwrap_or_else(|e| panic!("could not run cargo to build plugin `{}`: {e}", b.crate_name));
  assert!(status.success(), "plugin `{}` failed to build ({status})", b.crate_name);

  let core_path = target.join("wasm32-unknown-unknown/release").join(format!("{}.wasm", b.crate_name.replace('-', "_")));
  let mut core = std::fs::read(&core_path).unwrap_or_else(|e| panic!("plugin `{}` produced no core module at {}: {e}", b.crate_name, core_path.display()));

  // Attach the interface, then encode. Both steps are library calls, so a build
  // needs nothing on PATH.
  let mut resolve = wit_bindgen_core::wit_parser::Resolve::default();
  let wit_path = wit_dir.join("plugin.wit");
  let pkg = resolve.push_file(wit_path.as_path()).unwrap_or_else(|e| panic!("{} did not parse: {e}", wit_path.display()));
  let world = resolve.select_world(&[pkg], Some(b.world)).unwrap_or_else(|e| panic!("{} declares no world `{}`: {e}", wit_path.display(), b.world));
  wit_component::embed_component_metadata(&mut core, &resolve, world, wit_component::StringEncoding::UTF8).unwrap_or_else(|e| panic!("could not attach the plugin interface: {e}"));

  // `validate` is on because this is the one place where a mistake is invisible
  // until load time, and load time is in front of a user with a plugins folder.
  // The encoder is the only componentizer in the pipeline, so its validation is
  // the only check the component ever gets.
  let mut enc = wit_component::ComponentEncoder::default();
  enc.module(&core).unwrap_or_else(|e| panic!("plugin `{}` is not componentizable: {e}", b.crate_name));
  enc.validate(true).encode().unwrap_or_else(|e| panic!("plugin `{}` did not encode: {e}", b.crate_name))
}

/// The `cargo` running this build script, which is not necessarily the `cargo` on
/// `PATH` -- a toolchain can be pinned by a `rust-toolchain.toml`, and running
/// the default toolchain's `cargo` to build a `wasm32` target is how a build
/// starts compiling with a different compiler than the one testing it.
fn cargo_exe() -> PathBuf {
  // `CARGO` is set by cargo for build scripts and points at the running binary.
  if let Some(c) = std::env::var_os("CARGO") {
    return PathBuf::from(c);
  }
  PathBuf::from("cargo")
}
