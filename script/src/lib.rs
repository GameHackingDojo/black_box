//! Scripting engine for **black_box** — automate memory inspection and
//! manipulation in running processes.
//!
//! # Overview
//!
//! The `script` crate exposes three scripting layers, each targeting a
//! different use case.  All three share the same [`HostApi`] trait which
//! mediates access to the underlying `mm`/`ms`/`pm`/`dbg` crates.
//!
//! | Layer | Engine | Use case |
//! |-------|--------|----------|
//! | **CE** | [`ce`] | CE Auto Assembler language (alloc, aobScan, label, createThread) |
//! | **BBS** | [`bbs`] | Black Box Script — line‑oriented command language (scan, freeze, hooks, debugger) |
//! | **Rhai** | [`rhai`] | Full‑featured automation (loops, conditionals, custom functions) |
//! | **Wasm** | [`wasm`] | Sandboxed plugins compiled from any WASM‑compatible language |
//!
//! # Quick start
//!
//! ```ignore
//! use black_box::script::{ScriptContext, parse_bbs_script, BbsEngine, load_plugin};
//! use std::sync::Arc;
//!
//! // Rhai – attach and scan
//! let ctx = ScriptContext::new(1234);
//! let results = ctx.run("let addrs = scan_u32(42); addrs")?;
//!
//! // BBS – parse and execute
//! let script = parse_bbs_script(r#"
//!   process "target.exe"
//!   scan_u32 score 100
//!   write score 9999
//! "#)?;
//!
//! // Wasm plugin
//! let plugin = load_plugin(host, "/path/to/plugin.wasm")?;
//! plugin.call_update(host)?;
//! ```
//!
//! [`HostApi`]: api::HostApi

pub mod address;
pub mod api;
pub mod bbs;
pub mod ce;
pub mod ct2ron;
pub mod find;
pub mod machine;
pub mod native_syms;
pub mod plugin;
pub mod rhai;
pub mod wasm;

pub use api::*;
pub use bbs::*;
pub use ce::*;
pub use ct2ron::*;
pub use machine::*;
pub use native_syms::*;
pub use rhai::*;
pub use wasm::*;
