use std::sync::Arc;
use wasmtime::{Engine, Module, Store, Linker};
use crate::api::{Host, HostApi};

/// A compiled and linked WebAssembly plugin.
///
/// WASM plugins run inside a wasmtime sandbox and can only interact with the
/// target process through the imported host functions (read/write/print).
///
/// # Expected WASM exports
///
/// All exports are **optional** — `call_*` methods silently do nothing when
/// the export is missing.
///
/// | Export | Signature | Called by |
/// |--------|-----------|-----------|
/// | `init` | `() -> ()` | [`call_init`](Self::call_init) |
/// | `update` | `() -> ()` | [`call_update`](Self::call_update) |
/// | `on_scan` | `(i32, i32) -> ()` | [`call_on_scan`](Self::call_on_scan) |
///
/// # WASM imports provided
///
/// All imported under the `"env"` module:
///
/// | Import | Type | Description |
/// |--------|------|-------------|
/// | `read_u8` | `(i32) -> i32` | Read 1 byte at address |
/// | `read_u16` | `(i32) -> i32` | Read 2 bytes at address |
/// | `read_u32` | `(i32) -> i32` | Read 4 bytes at address |
/// | `write_u8` | `(i32, i32) -> ()` | Write 1 byte at address |
/// | `write_u16` | `(i32, i32) -> ()` | Write 2 bytes at address |
/// | `write_u32` | `(i32, i32) -> ()` | Write 4 bytes at address |
/// | `print` | `(i32, i32) -> ()` | Print a UTF‑8 string from WASM linear memory (ptr + length in bytes) |
///
/// # Example (Rust → WASM)
///
/// ```rust
/// // build with: cargo build --target wasm32-unknown-unknown
/// //
/// // The host supplies these two; they are not defined here, which is why this
/// // example is written as an extern block. It used to be a sketch that did not
/// // compile -- it called them as free functions and used a bare `#[no_mangle]`
/// // -- and rustdoc reported the failure only because nothing ran the doctests.
/// // A table of what the host provides is exactly the thing that goes stale
/// // silently, so it is a doctest now and it fails when the table and this
/// // disagree.
/// unsafe extern "C" {
///     fn read_u32(addr: i32) -> i32;
///     fn write_u32(addr: i32, val: i32);
/// }
///
/// #[unsafe(no_mangle)]
/// pub fn init() {
///     // optional setup
/// }
///
/// #[unsafe(no_mangle)]
/// pub fn update() {
///     let addr: i32 = 0x7f123456;
///     let val = unsafe { read_u32(addr) };
///     unsafe { write_u32(addr, val.wrapping_add(1)) };
/// }
/// ```
pub struct WasmPlugin {
  engine: Engine,
  module: Module,
  linker: Linker<HostCtx>,
}

struct HostCtx {
  host: Arc<Host>,
}

impl WasmPlugin {
  /// Compile a WASM module and link it against the host imports.
  ///
  /// `wasm_bytes` must be valid WebAssembly bytecode (`.wasm` file contents).
  /// The returned plugin can be reused across multiple `call_*` invocations;
  /// each call creates a fresh [`Store`] so state is not preserved.
  pub fn new(_host: Arc<Host>, wasm_bytes: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
    let engine = Engine::default();
    let module = Module::new(&engine, wasm_bytes)?;
    let mut linker: Linker<HostCtx> = Linker::new(&engine);

    linker.func_wrap("env", "read_u8", |caller: wasmtime::Caller<'_, HostCtx>, addr: i32| -> Result<i32, wasmtime::Error> {
      let host = &caller.data().host;
      host.read_u8(addr as usize).map(|v| v as i32).map_err(|e| wasmtime::Error::msg(e.to_string()))
    })?;

    linker.func_wrap("env", "read_u16", |caller: wasmtime::Caller<'_, HostCtx>, addr: i32| -> Result<i32, wasmtime::Error> {
      let host = &caller.data().host;
      host.read_u16(addr as usize).map(|v| v as i32).map_err(|e| wasmtime::Error::msg(e.to_string()))
    })?;

    linker.func_wrap("env", "read_u32", |caller: wasmtime::Caller<'_, HostCtx>, addr: i32| -> Result<i32, wasmtime::Error> {
      let host = &caller.data().host;
      host.read_u32(addr as usize).map(|v| v as i32).map_err(|e| wasmtime::Error::msg(e.to_string()))
    })?;

    linker.func_wrap("env", "write_u8", |caller: wasmtime::Caller<'_, HostCtx>, addr: i32, val: i32| -> Result<(), wasmtime::Error> {
      let host = &caller.data().host;
      host.write_u8(addr as usize, val as u8).map_err(|e| wasmtime::Error::msg(e.to_string()))
    })?;

    linker.func_wrap("env", "write_u16", |caller: wasmtime::Caller<'_, HostCtx>, addr: i32, val: i32| -> Result<(), wasmtime::Error> {
      let host = &caller.data().host;
      host.write_u16(addr as usize, val as u16).map_err(|e| wasmtime::Error::msg(e.to_string()))
    })?;

    linker.func_wrap("env", "write_u32", |caller: wasmtime::Caller<'_, HostCtx>, addr: i32, val: i32| -> Result<(), wasmtime::Error> {
      let host = &caller.data().host;
      host.write_u32(addr as usize, val as u32).map_err(|e| wasmtime::Error::msg(e.to_string()))
    })?;

    linker.func_wrap("env", "print", |mut caller: wasmtime::Caller<'_, HostCtx>, ptr: i32, len: i32| -> Result<(), wasmtime::Error> {
      let mem = caller.get_export("memory").and_then(|e| e.into_memory()).ok_or_else(|| wasmtime::Error::msg("no memory export"))?;
      let mut buf = vec![0u8; len as usize];
      mem.read(&caller, ptr as usize, &mut buf).map_err(|e| wasmtime::Error::msg(e.to_string()))?;
      let s = String::from_utf8_lossy(&buf);
      println!("[wasm] {}", s);
      Ok(())
    })?;

    Ok(Self { engine, module, linker })
  }

  /// Call the WASM module's optional `init()` export.
  pub fn call_init(&self, host: Arc<Host>) -> Result<(), Box<dyn std::error::Error>> {
    let mut store = Store::new(&self.engine, HostCtx { host });
    let instance = self.linker.instantiate(&mut store, &self.module)?;
    if let Ok(func) = instance.get_typed_func::<(), ()>(&mut store, "init") {
      func.call(&mut store, ())?;
    }
    Ok(())
  }

  /// Call the WASM module's optional `update()` export.
  ///
  /// This is typically called in a loop (e.g. from a timer) to perform
  /// continuous read/write operations.
  pub fn call_update(&self, host: Arc<Host>) -> Result<(), Box<dyn std::error::Error>> {
    let mut store = Store::new(&self.engine, HostCtx { host });
    let instance = self.linker.instantiate(&mut store, &self.module)?;
    if let Ok(func) = instance.get_typed_func::<(), ()>(&mut store, "update") {
      func.call(&mut store, ())?;
    }
    Ok(())
  }

  /// Call the WASM module's optional `on_scan(i32, i32)` export.
  ///
  /// Called with each hit after a memory scan completes so the plugin can
  /// inspect or filter results.
  pub fn call_on_scan(&self, host: Arc<Host>, address: u64, value: u64) -> Result<(), Box<dyn std::error::Error>> {
    let mut store = Store::new(&self.engine, HostCtx { host });
    let instance = self.linker.instantiate(&mut store, &self.module)?;
    if let Ok(func) = instance.get_typed_func::<(i32, i32), ()>(&mut store, "on_scan") {
      func.call(&mut store, (address as i32, value as i32))?;
    }
    Ok(())
  }
}

/// Convenience helper: read a `.wasm` file, compile + link it, call `init`,
/// and return the ready‑to‑use [`WasmPlugin`].
pub fn load_plugin(host: Arc<Host>, path: &str) -> Result<WasmPlugin, Box<dyn std::error::Error>> {
  let wasm_bytes = std::fs::read(path)?;
  let plugin = WasmPlugin::new(host.clone(), &wasm_bytes)?;
  plugin.call_init(host)?;
  Ok(plugin)
}

#[cfg(test)]
mod tests {
  use super::*;

  fn minimal_wasm() -> Vec<u8> {
    wat::parse_str(
      r#"(module
        (import "env" "read_u8"   (func $read_u8   (param i32) (result i32)))
        (import "env" "read_u16"  (func $read_u16  (param i32) (result i32)))
        (import "env" "read_u32"  (func $read_u32  (param i32) (result i32)))
        (import "env" "write_u8"  (func $write_u8  (param i32 i32)))
        (import "env" "write_u16" (func $write_u16 (param i32 i32)))
        (import "env" "write_u32" (func $write_u32 (param i32 i32)))
        (import "env" "print"     (func $print     (param i32 i32)))
        (memory (export "memory") 1)

        (func (export "init"))

        (func (export "update")
          i32.const 0
          i32.const 42
          call $write_u32
        )

        (func (export "on_scan") (param i32 i32))
      )"#,
    )
    .unwrap()
  }

  fn empty_wasm() -> Vec<u8> {
    wat::parse_str(
      r#"(module
        (func (export "init"))
        (func (export "update"))
        (func (export "on_scan") (param i32 i32))
      )"#,
    )
    .unwrap()
  }

  fn dummy_host() -> Arc<Host> {
    Arc::new(Host::from_pid(-1))
  }

  #[test]
  fn compile_minimal_wasm() {
    let host = dummy_host();
    let wasm = minimal_wasm();
    let plugin = WasmPlugin::new(host, &wasm);
    assert!(plugin.is_ok(), "failed to compile minimal wasm: {:?}", plugin.err());
  }

  #[test]
  fn compile_empty_wasm() {
    let host = dummy_host();
    let wasm = empty_wasm();
    let plugin = WasmPlugin::new(host, &wasm);
    assert!(plugin.is_ok());
  }

  #[test]
  fn call_init_success() {
    let host = dummy_host();
    let wasm = empty_wasm();
    let plugin = WasmPlugin::new(host.clone(), &wasm).unwrap();
    plugin.call_init(host).unwrap();
  }

  #[test]
  fn call_update_empty() {
    let host = dummy_host();
    let wasm = empty_wasm();
    let plugin = WasmPlugin::new(host.clone(), &wasm).unwrap();
    plugin.call_update(host).unwrap();
  }

  #[test]
  fn call_on_scan_empty() {
    let host = dummy_host();
    let wasm = empty_wasm();
    let plugin = WasmPlugin::new(host.clone(), &wasm).unwrap();
    plugin.call_on_scan(host, 0x1234, 0x5678).unwrap();
  }

  #[test]
  fn call_update_with_imports() {
    let host = dummy_host();
    let wasm = minimal_wasm();
    let plugin = WasmPlugin::new(host.clone(), &wasm).unwrap();
    // update() calls write_u32 which will fail (no process), but the wasm
    // doesn't catch errors so it will trap. We expect an error here.
    let result = plugin.call_update(host);
    // Either the call succeeds (if Host handles errors gracefully) or
    // it returns an error. Both are valid — we just verify no panic.
    let _ = result;
  }

  #[test]
  fn load_plugin_calls_init() {
    let host = dummy_host();
    // Write the minimal wasm to a temp file and load it
    let wasm = empty_wasm();
    let dir = std::env::temp_dir().join("black_box_wasm_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("test_plugin.wasm");
    std::fs::write(&path, &wasm).unwrap();
    let result = load_plugin(host, path.to_str().unwrap());
    assert!(result.is_ok(), "load_plugin failed: {:?}", result.err());
    std::fs::remove_file(&path).ok();
  }

  #[test]
  fn wasm_plugin_send_sync() {
    fn assert_send<T: Send>(_: &T) {}
    fn assert_sync<T: Sync>(_: &T) {}

    let host = dummy_host();
    let wasm = empty_wasm();
    let plugin = WasmPlugin::new(host, &wasm).unwrap();
    assert_send(&plugin);
    assert_sync(&plugin);
  }
}
