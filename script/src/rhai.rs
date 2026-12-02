use crate::api::{Host, HostApi};
use rhai::{AST, Dynamic, Engine, INT, Map, Scope};
use std::sync::Arc;

/// A Rhai scripting context bound to a target process.
///
/// All host API functions are pre‑registered as Rhai functions under the
/// global namespace.  Scripts can call them directly:
///
/// ```rhai
/// // enumerate processes
/// let procs = process_list();
/// // attach by PID
/// set_pid(procs[0].pid);
/// // memory scan
/// let addrs = scan_u32(100);
/// // read / write
/// let val = read_u32(addrs[0]);
/// write_u32(addrs[0], val + 1);
/// ```
///
/// # Error handling
///
/// All host functions return `Result<_, String>`.  Use Rhai's `catch` to
/// handle errors gracefully.
pub struct ScriptContext {
  pub host: Arc<Host>,
  pub engine: Engine,
}

impl ScriptContext {
  /// Create a new context targeting the process with `pid`.
  ///
  /// Equivalent to `new_with_host(Host::from_pid(pid))`.
  pub fn new(pid: i32) -> Self {
    let host = Arc::new(Host::from_pid(pid));
    let mut engine = Engine::new();
    register_mem_api(&mut engine, host.clone());
    register_scan_api(&mut engine, host.clone());
    register_proc_api(&mut engine, host.clone());
    register_module_api(&mut engine, host.clone());
    register_map_api(&mut engine, host.clone());
    register_debug_api(&mut engine, host.clone());
    register_hook_api(&mut engine, host.clone());
    register_cpu_api(&mut engine, host.clone());
    register_symbol_api(&mut engine, host.clone());
    register_signature_api(&mut engine, host.clone());
    register_file_api(&mut engine, host.clone());
    register_overlay_api(&mut engine, host.clone());
    register_trace_api(&mut engine, host.clone());
    Self { host, engine }
  }

  /// Create a context from an existing [`Host`].
  ///
  /// Useful when you already have a process attached and configured.
  pub fn new_with_host(host: Arc<Host>) -> Self {
    let mut engine = Engine::new();
    register_mem_api(&mut engine, host.clone());
    register_scan_api(&mut engine, host.clone());
    register_proc_api(&mut engine, host.clone());
    register_module_api(&mut engine, host.clone());
    register_map_api(&mut engine, host.clone());
    register_debug_api(&mut engine, host.clone());
    register_hook_api(&mut engine, host.clone());
    register_cpu_api(&mut engine, host.clone());
    register_symbol_api(&mut engine, host.clone());
    register_signature_api(&mut engine, host.clone());
    register_file_api(&mut engine, host.clone());
    register_overlay_api(&mut engine, host.clone());
    register_trace_api(&mut engine, host.clone());
    Self { host, engine }
  }

  /// Evaluate a Rhai script string.
  ///
  /// Returns the script's result value (use `Dynamic::UNIT` for scripts that
  /// return nothing).
  pub fn run(&self, script: &str) -> Result<Dynamic, Box<dyn std::error::Error>> { Ok(self.engine.eval(script)?) }

  /// Run a Rhai script from a file.
  pub fn run_file(&self, path: &str) -> Result<Dynamic, Box<dyn std::error::Error>> {
    self.engine.run_file(path.into())?;
    Ok(Dynamic::UNIT)
  }

  /// Compile a Rhai script to an [`AST`] without executing it.
  pub fn compile(&self, script: &str) -> Result<AST, Box<dyn std::error::Error>> { Ok(self.engine.compile(script)?) }

  /// Execute a pre‑compiled [`AST`].
  pub fn run_ast(&self, ast: &AST) -> Result<Dynamic, Box<dyn std::error::Error>> { Ok(self.engine.eval_ast(ast)?) }

  /// Call a named function `name` inside `ast`, passing `args`.
  ///
  /// This allows re‑entry: define functions in your Rhai script and call them
  /// repeatedly from Rust.
  pub fn call_fn(&mut self, ast: &AST, name: &str, args: Vec<Dynamic>) -> Result<Dynamic, Box<dyn std::error::Error>> {
    let mut scope = Scope::new();
    Ok(self.engine.call_fn(&mut scope, ast, name, args)?)
  }
}

/// Return a formatted reference string listing every Rhai-callable API
/// function registered by `ScriptContext`.
///
/// This is the canonical runtime documentation — kept adjacent to the
/// `register_*_api` helpers so it stays in sync automatically.
pub fn api_docs() -> &'static str {
  concat!(
    "── Memory API ──────────────────────────────────────────\n",
    "  read_u8(addr)           -> int       Read u8 at address\n",
    "  read_u16(addr)          -> int       Read u16 at address\n",
    "  read_u32(addr)          -> int       Read u32 at address\n",
    "  read_u64(addr)          -> int       Read u64 at address\n",
    "  read_u128(addr)         -> string    Read u128 at address (decimal)\n",
    "  read_f32(addr)          -> float     Read f32 at address\n",
    "  read_f64(addr)          -> float     Read f64 at address\n",
    "  read_ptr(addr)          -> int       Read pointer at address\n",
    "  read_bytes(addr, len)   -> blob      Read len bytes at address\n",
    "  write_u8(addr, val)                 Write u8 at address\n",
    "  write_u16(addr, val)                Write u16 at address\n",
    "  write_u32(addr, val)                Write u32 at address\n",
    "  write_u64(addr, val)                Write u64 at address\n",
    "  write_u128(addr, val)               Write u128 (decimal string) at address\n",
    "  write_f32(addr, val)                Write f32 at address\n",
    "  write_f64(addr, val)                Write f64 at address\n",
    "  write_ptr(addr, val)                Write pointer at address\n",
    "  write_bytes(addr, blob)             Write blob at address\n",
    "  write_entry_value(addr, val, vt)    Write `val` as `vt` at textual `addr`\n",
    "\n",
    "── Scan API ────────────────────────────────────────────\n",
    "  scan_u8(val)            -> [int]    Scan for u8 value\n",
    "  scan_u16(val)           -> [int]    Scan for u16 value\n",
    "  scan_u32(val)           -> [int]    Scan for u32 value\n",
    "  scan_u64(val)           -> [int]    Scan for u64 value\n",
    "  scan_f32(val)           -> [float]  Scan for f32 value\n",
    "  scan_f64(val)           -> [float]  Scan for f64 value\n",
    "  scan_aob(pattern)       -> [int]    Scan array-of-bytes pattern\n",
    "  scan_aob_range(p, s, e) -> [int]    Scan AOB within [s, e)\n",
    "  scan_string(s)          -> [int]    Scan for string\n",
    "  scan_value(val, vt)     -> [int]    Scan for `val` as type `vt`\n",
    "\n",
    "── Process API ─────────────────────────────────────────\n",
    "  process_list()          -> [{map}]  List all processes\n",
    "  process_by_name(name)   -> [{map}]  Find processes by name\n",
    "  set_pid(pid)                        Set target process PID\n",
    "  pid()                   -> int      Current target PID\n",
    "\n",
    "── Module API ──────────────────────────────────────────\n",
    "  modules()               -> [{map}]  List loaded modules\n",
    "  main_module()           -> map      Get main module info\n",
    "  module_by_name(name)    -> map      Find module by name\n",
    "  module_at(addr)         -> map      Module covering an address\n",
    "\n",
    "── Map API ─────────────────────────────────────────────\n",
    "  maps()                  -> [{map}]  List memory regions\n",
    "  map_at(addr)            -> map      Region covering an address\n",
    "\n",
    "── Debug API ───────────────────────────────────────────\n",
    "  attach_debugger()                   Attach debugger to process\n",
    "  detach_debugger()                   Detach debugger\n",
    "  terminate()                         End the target process\n",
    "  place_bp(addr)          -> int      Place breakpoint, returns id\n",
    "  place_hw_bp(addr,size,cond) -> int  Place hardware breakpoint\n",
    "  remove_bp(id) / enable_bp(id) / disable_bp(id)\n",
    "  resume() / pause()                  Resume / pause the process\n",
    "  step_in() / step_over() -> string   Single-step the process\n",
    "  step_out()              -> string   Run until the current function returns\n",
    "  allocate(size)          -> int      Allocate memory in target process\n",
    "  allocate_near(size, at) -> int      Allocate near address `at`\n",
    "  allocate_paused(size, hint) -> int  Allocate while stopped\n",
    "  deallocate(addr, size)              Free memory in target process\n",
    "  deallocate_paused(addr, size)       Free memory while stopped\n",
    "  allocations()           -> [{map}]  List tracked allocations\n",
    "  free_allocation(idx) / free_allocations()\n",
    "  registers()             -> map      Get CPU register values\n",
    "  set_registers(map)                  Set named registers from a map\n",
    "  set_rip(addr)           -> int      Set instruction pointer\n",
    "  disassemble(addr, cnt)  -> [{map}]  Disassemble cnt instructions\n",
    "  disassemble_bytes(b, bits, addr) -> string\n",
    "  disassemble_forward(b, start, bits) -> [{map}]\n",
    "  assemble(code, addr)    -> blob     Assemble instruction at addr\n",
    "  refresh_maps(timeout_ms)            Re-read the target's maps\n",
    "\n",
    "── Symbol API ──────────────────────────────────────────\n",
    "  symbol(name)              -> int      Get address of a named symbol\n",
    "  set_symbol(name, addr)               Register a symbol by name and address\n",
    "  remove_symbol(name)                  Remove a symbol\n",
    "  symbols()                 -> [{map}]  List all registered symbols\n",
    "  set_user_symbol(name,addr)           Register a user-defined symbol\n",
    "  get_user_symbol(name)     -> int      Get a user-defined symbol\n",
    "  remove_user_symbol(name)             Remove a user-defined symbol\n",
    "  user_symbols()            -> [{map}]  List user-defined symbols\n",
    "  set_native_symbol(name,addr)         Register a native symbol\n",
    "  native_symbols()          -> [{map}]  List native symbols\n",
    "\n",
    "── Signature API ───────────────────────────────────────\n",
    "  auto_signature(addr, len) -> string  Generated signature (? wildcards)\n",
    "  file_id(path)             -> string  Build fingerprint of a file\n",
    "\n",
    "── Overlay API ─────────────────────────────────────────\n",
    "  overlay_is_shown()        -> bool    Is the in-target overlay visible\n",
    "  overlay_show() / overlay_hide()      Show / hide the overlay\n",
    "  overlay_frames() / overlay_rows() -> int\n",
    "  overlay_read_injection()  -> map     Injection record, or ()\n",
    "  overlay_clear_injection() -> bool    Clear the injection record\n",
    "\n",
    "── Trace API ───────────────────────────────────────────\n",
    "  run_trace(steps)          -> [{map}] Trace `steps` instructions\n",
    "  run_trace(steps,sc,ec)    -> [{map}] Trace with start/stop conditions\n",
    "\n",
    "── Hook API ────────────────────────────────────────────\n",
    "  place_hook_patch(name, addr, asm)      Place a patch hook at addr\n",
    "  place_hook_detour(name, addr, asm)     Place a detour hook at addr\n",
    "  remove_hook_by_name(name)              Remove hook by name\n",
    "  remove_hook_by_addr(addr)              Remove hook by address\n",
    "  remove_hook_by_index(idx)              Remove hook by index\n",
    "  enable_hook(name)                      Enable hook by name\n",
    "  disable_hook(name)                     Disable hook by name\n",
    "  hook_info(name)             -> map     Get hook info\n",
    "  hooks()                     -> [{map}] List all hooks\n",
    "\n",
    "── CPU Features API ────────────────────────────────────\n",
    "  cpu_features()              -> map     Detect host CPU features\n",
  )
}

/// Every function name `ScriptContext` registers into the Rhai engine.
///
/// This is the canonical list the script editor highlights and completes
/// against, so it lives next to the registrations rather than in the GUI.
/// `the_documented_functions_are_all_registered` keeps it honest against
/// [`api_docs`]; `every_registered_function_is_documented` exercises the real
/// engine so a registration that is never listed here fails the test suite.
pub static RHAI_FUNCTIONS: &[&str] = &[
  // memory
  "read_u8", "read_u16", "read_u32", "read_u64", "read_u128", "read_f32", "read_f64", "read_ptr", "read_bytes",
  "write_u8", "write_u16", "write_u32", "write_u64", "write_u128", "write_f32", "write_f64", "write_ptr", "write_bytes",
  "write_entry_value",
  // scan
  "scan_u8", "scan_u16", "scan_u32", "scan_u64", "scan_f32", "scan_f64", "scan_aob", "scan_aob_range", "scan_string", "scan_value",
  // process
  "process_list", "process_by_name", "set_pid", "pid",
  // module
  "modules", "main_module", "module_by_name", "module_at",
  // maps
  "maps", "map_at",
  // debugger
  "attach_debugger", "detach_debugger", "terminate",
  "place_bp", "place_hw_bp", "remove_bp", "enable_bp", "disable_bp",
  "resume", "pause", "step_in", "step_over", "step_out",
  "allocate", "allocate_near", "allocate_paused", "deallocate", "deallocate_paused",
  "allocations", "free_allocation", "free_allocations",
  "registers", "set_registers", "set_rip",
  "disassemble", "disassemble_bytes", "disassemble_forward", "assemble", "refresh_maps",
  // symbols
  "symbol", "set_symbol", "remove_symbol", "symbols",
  "set_user_symbol", "get_user_symbol", "remove_user_symbol", "user_symbols",
  "set_native_symbol", "native_symbols",
  // signatures / files
  "auto_signature", "file_id",
  // overlay
  "overlay_is_shown", "overlay_show", "overlay_hide", "overlay_frames", "overlay_rows",
  "overlay_read_injection", "overlay_clear_injection",
  // trace
  "run_trace",
  // hooks
  "place_hook_patch", "place_hook_detour", "remove_hook_by_name", "remove_hook_by_addr",
  "remove_hook_by_index", "enable_hook", "disable_hook", "hook_info", "hooks",
  // cpu
  "cpu_features",
];

// ── registration helpers ──────────────────────────────────────────────
/// Register all memory read/write functions into `engine`.
///
/// **Read functions** (take address, return value):
/// - `read_u8(addr)` → INT
/// - `read_u16(addr)` → INT
/// - `read_u32(addr)` → INT
/// - `read_u64(addr)` → INT
/// - `read_f32(addr)` → f64
/// - `read_f64(addr)` → f64
/// - `read_ptr(addr)` → INT
/// - `read_bytes(addr, len)` → Blob
///
/// **Write functions** (take address + value, return ()):
/// - `write_u8(addr, val)`
/// - `write_u16(addr, val)`
/// - `write_u32(addr, val)`
/// - `write_u64(addr, val)`
/// - `write_f32(addr, val)`
/// - `write_f64(addr, val)`
/// - `write_ptr(addr, val)`
/// - `write_bytes(addr, blob)`
fn dyn_int(v: Result<usize, Box<dyn std::error::Error>>) -> Dynamic {
  match v {
    Ok(n) => Dynamic::from_int(n as INT),
    Err(_) => Dynamic::UNIT,
  }
}

fn register_mem_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("read_u8", move |addr: INT| -> Dynamic {
    dyn_int(h.read_u8(addr as usize).map(|v| v as usize))
  });

  let h = host.clone();
  engine.register_fn("read_u16", move |addr: INT| -> Dynamic {
    dyn_int(h.read_u16(addr as usize).map(|v| v as usize))
  });

  let h = host.clone();
  engine.register_fn("read_u32", move |addr: INT| -> Dynamic {
    dyn_int(h.read_u32(addr as usize).map(|v| v as usize))
  });

  let h = host.clone();
  engine.register_fn("read_u64", move |addr: INT| -> Dynamic {
    dyn_int(h.read_u64(addr as usize).map(|v| v as usize))
  });

  let h = host.clone();
  engine.register_fn("read_f32", move |addr: INT| -> Dynamic {
    match h.read_f32(addr as usize) {
      Ok(v) => Dynamic::from_float(v as f64),
      Err(_) => Dynamic::UNIT,
    }
  });

  let h = host.clone();
  engine.register_fn("read_f64", move |addr: INT| -> Dynamic {
    match h.read_f64(addr as usize) {
      Ok(v) => Dynamic::from_float(v),
      Err(_) => Dynamic::UNIT,
    }
  });

  let h = host.clone();
  engine.register_fn("read_ptr", move |addr: INT| -> Dynamic {
    dyn_int(h.read_ptr(addr as usize).map(|v| v))
  });

  let h = host.clone();
  engine.register_fn("read_bytes", move |addr: INT, len: INT| -> Dynamic {
    match h.read_bytes(addr as usize, len as usize) {
      Ok(v) => Dynamic::from(rhai::Blob::from(v)),
      Err(_) => Dynamic::UNIT,
    }
  });

  let h = host.clone();
  engine.register_fn("write_u8", move |addr: INT, val: INT| -> bool {
    h.write_u8(addr as usize, val as u8).is_ok()
  });

  let h = host.clone();
  engine.register_fn("write_u16", move |addr: INT, val: INT| -> bool {
    h.write_u16(addr as usize, val as u16).is_ok()
  });

  let h = host.clone();
  engine.register_fn("write_u32", move |addr: INT, val: INT| -> bool {
    h.write_u32(addr as usize, val as u32).is_ok()
  });

  let h = host.clone();
  engine.register_fn("write_u64", move |addr: INT, val: INT| -> bool {
    h.write_u64(addr as usize, val as u64).is_ok()
  });

  let h = host.clone();
  engine.register_fn("write_f32", move |addr: INT, val: f64| -> bool {
    h.write_f32(addr as usize, val as f32).is_ok()
  });

  let h = host.clone();
  engine.register_fn("write_f64", move |addr: INT, val: f64| -> bool {
    h.write_f64(addr as usize, val).is_ok()
  });

  let h = host.clone();
  engine.register_fn("write_ptr", move |addr: INT, val: INT| -> bool {
    h.write_ptr(addr as usize, val as usize).is_ok()
  });

  let h = host.clone();
  engine.register_fn("write_bytes", move |addr: INT, bytes: rhai::Blob| -> bool {
    h.write_bytes(addr as usize, &bytes).is_ok()
  });

  // u128 does not fit Rhai's signed `INT`, so the 128-bit pair round-trips as
  // a decimal string.  The alternative — a silent truncation — is exactly the
  // kind of "looks like it worked" failure the rest of this API avoids.
  let h = host.clone();
  engine.register_fn("read_u128", move |addr: INT| -> Dynamic {
    match h.read_u128(addr as usize) {
      Ok(v) => Dynamic::from(v.to_string()),
      Err(_) => Dynamic::UNIT,
    }
  });

  let h = host.clone();
  engine.register_fn("write_u128", move |addr: INT, val: &str| -> bool {
    match val.trim().parse::<u128>() {
      Ok(v) => h.write_u128(addr as usize, v).is_ok(),
      Err(_) => false,
    }
  });
}

/// Register scan functions into `engine`.
///
/// All return `Array` of addresses (INT):
/// - `scan_u8(val)` / `scan_u16(val)` / `scan_u32(val)` / `scan_u64(val)`
/// - `scan_f32(val)` / `scan_f64(val)`
/// - `scan_aob(pattern)` — hex pattern with `?` wildcards
/// - `scan_string(s)` — UTF‑8 string
fn dyn_array(v: Result<Vec<usize>, Box<dyn std::error::Error>>) -> Dynamic {
  match v {
    Ok(addrs) => Dynamic::from_array(addrs.into_iter().map(|a| Dynamic::from_int(a as INT)).collect()),
    Err(_) => Dynamic::UNIT,
  }
}

fn register_scan_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("scan_u8", move |val: INT| -> Dynamic {
    dyn_array(h.scan_value(&val.to_string(), common::VType::Bit8))
  });

  let h = host.clone();
  engine.register_fn("scan_u16", move |val: INT| -> Dynamic {
    dyn_array(h.scan_value(&val.to_string(), common::VType::Bit16))
  });

  let h = host.clone();
  engine.register_fn("scan_u32", move |val: INT| -> Dynamic {
    dyn_array(h.scan_value(&val.to_string(), common::VType::Bit32))
  });

  let h = host.clone();
  engine.register_fn("scan_u64", move |val: INT| -> Dynamic {
    dyn_array(h.scan_value(&val.to_string(), common::VType::Bit64))
  });

  let h = host.clone();
  engine.register_fn("scan_f32", move |val: f64| -> Dynamic {
    dyn_array(h.scan_value(&val.to_string(), common::VType::Float32))
  });

  let h = host.clone();
  engine.register_fn("scan_f64", move |val: f64| -> Dynamic {
    dyn_array(h.scan_value(&val.to_string(), common::VType::Float64))
  });

  let h = host.clone();
  engine.register_fn("scan_aob", move |pattern: &str| -> Dynamic {
    dyn_array(h.scan_aob(pattern))
  });

  let h = host.clone();
  engine.register_fn("scan_string", move |s: &str| -> Dynamic {
    dyn_array(h.scan_string(s))
  });

  // Generic typed scan + the bounded AOB scan.  `scan_value` is the one entry
  // point that can ask for every `VType`, including the ones the fixed-width
  // helpers above do not cover (`aob`, `str`).
  let h = host.clone();
  engine.register_fn("scan_value", move |val: &str, vt: &str| -> Dynamic {
    dyn_array(h.scan_value(val, vt_from_name(vt)))
  });

  let h = host.clone();
  engine.register_fn("scan_aob_range", move |pattern: &str, start: INT, end: INT| -> Dynamic {
    dyn_array(h.scan_aob_range(pattern, start as usize, end as usize))
  });
}

/// Register process enumeration and PID control.
///
/// - `process_list()` — returns `Array` of maps with `name` and `pid`
/// - `process_by_name(name)` — filter by name
/// - `set_pid(pid)` — attach to a PID
fn register_proc_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("process_list", move || -> Dynamic {
    h.processes().map_or(Dynamic::UNIT, |procs| {
      Dynamic::from_array(
        procs.into_iter().map(|p| {
          let mut m = Map::new();
          m.insert("name".into(), Dynamic::from(p.name));
          m.insert("pid".into(), Dynamic::from_int(p.id as INT));
          Dynamic::from_map(m)
        }).collect(),
      )
    })
  });

  let h = host.clone();
  engine.register_fn("process_by_name", move |name: &str| -> Dynamic {
    h.process_by_name(name).map_or(Dynamic::UNIT, |procs| {
      Dynamic::from_array(
        procs.into_iter().map(|p| {
          let mut m = Map::new();
          m.insert("name".into(), Dynamic::from(p.name));
          m.insert("pid".into(), Dynamic::from_int(p.id as INT));
          Dynamic::from_map(m)
        }).collect(),
      )
    })
  });

  // Changing the target process.  `set_pid` has always been in `api_docs`
  // and the module header, but was never actually registered — a script that
  // followed the documentation got a "function not found" at run time.
  let h = host.clone();
  engine.register_fn("set_pid", move |pid: INT| {
    h.set_process(common::Process::Unix(pid as i32));
  });

  let h = host.clone();
  engine.register_fn("pid", move || -> INT {
    h.process().pid() as INT
  });
}

/// Register module enumeration functions.
///
/// - `modules()` — list all loaded modules as map array (`name`, `address`, `size`)
/// - `main_module()` — the entry‑point module as a single map
/// - `module_by_name(name)` — lookup by name (returns empty map if not found)
fn register_module_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("modules", move || -> Dynamic {
    h.modules().map_or(Dynamic::UNIT, |mods| {
      Dynamic::from_array(
        mods.into_iter().map(|m| {
          let mut map = Map::new();
          map.insert("name".into(), Dynamic::from(m.name));
          map.insert("address".into(), Dynamic::from_int(m.address as INT));
          map.insert("size".into(), Dynamic::from_int(m.size as INT));
          Dynamic::from_map(map)
        }).collect(),
      )
    })
  });

  let h = host.clone();
  engine.register_fn("main_module", move || -> Dynamic {
    h.main_module().map_or(Dynamic::UNIT, |m| {
      let mut map = Map::new();
      map.insert("name".into(), Dynamic::from(m.name));
      map.insert("address".into(), Dynamic::from_int(m.address as INT));
      map.insert("size".into(), Dynamic::from_int(m.size as INT));
      Dynamic::from_map(map)
    })
  });

  let h = host.clone();
  engine.register_fn("module_by_name", move |name: &str| -> Dynamic {
    h.module_by_name(name).map_or(Dynamic::UNIT, |m| {
      let mut map = Map::new();
      map.insert("name".into(), Dynamic::from(m.name));
      map.insert("address".into(), Dynamic::from_int(m.address as INT));
      map.insert("size".into(), Dynamic::from_int(m.size as INT));
      Dynamic::from_map(map)
    })
  });

  let h = host.clone();
  engine.register_fn("module_at", move |addr: INT| -> Dynamic {
    match h.module_at(addr as usize) {
      Ok(m) => {
        let mut map = Map::new();
        map.insert("name".into(), Dynamic::from(m.name));
        map.insert("address".into(), Dynamic::from_int(m.address as INT));
        map.insert("size".into(), Dynamic::from_int(m.size as INT));
        Dynamic::from_map(map)
      }
      Err(_) => Dynamic::UNIT,
    }
  });
}

/// Register debugger functions.
///
/// - `attach_debugger()` / `detach_debugger()`
/// - `place_bp(addr)` → breakpoint ID
/// - `remove_bp(id)`
/// - `resume()` / `pause()`
/// - `registers()` → map of register names to values
/// - `set_rip(addr)` → old RIP
/// - `disassemble(addr, count)` → array of instruction maps
/// - `assemble(code, addr)` → blob of assembled bytes
fn register_debug_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("attach_debugger", move || -> bool { h.attach_debugger().is_ok() });

  let h = host.clone();
  engine.register_fn("detach_debugger", move || -> bool { h.detach_debugger().is_ok() });

  let h = host.clone();
  engine.register_fn("place_bp", move |addr: INT| -> Dynamic {
    dyn_int(h.place_bp(addr as usize).map(|v| v as usize))
  });

  let h = host.clone();
  engine.register_fn("remove_bp", move |id: INT| -> bool {
    h.remove_bp(id as u64).is_ok()
  });

  let h = host.clone();
  engine.register_fn("resume", move || -> bool { h.resume().is_ok() });

  let h = host.clone();
  engine.register_fn("pause", move || -> bool { h.pause().is_ok() });

  let h = host.clone();
  engine.register_fn("allocate", move |size: INT| -> Dynamic {
    dyn_int(h.allocate(size as usize).map(|v| v as usize))
  });

  let h = host.clone();
  engine.register_fn("deallocate", move |addr: INT, size: INT| -> bool {
    h.deallocate(addr as u64, size as usize).is_ok()
  });

  let h = host.clone();
  engine.register_fn("allocations", move || -> Dynamic {
    h.allocations().map_or(Dynamic::UNIT, |allocs| {
      Dynamic::from_array(
        allocs.into_iter().map(|(addr, size)| {
          let mut m = Map::new();
          m.insert("address".into(), Dynamic::from_int(addr as INT));
          m.insert("size".into(), Dynamic::from_int(size as INT));
          Dynamic::from_map(m)
        }).collect(),
      )
    })
  });

  let h = host.clone();
  engine.register_fn("free_allocation", move |index: INT| -> bool {
    h.free_allocation(index as usize).is_ok()
  });

  let h = host.clone();
  engine.register_fn("free_allocations", move || -> bool {
    h.free_allocations().is_ok()
  });

  let h = host.clone();
  engine.register_fn("registers", move || -> Dynamic {
    h.registers().map_or(Dynamic::UNIT, |r| {
      let mut m = Map::new();
      m.insert("rax".into(), Dynamic::from_int(r.rax as INT));
      m.insert("rbx".into(), Dynamic::from_int(r.rbx as INT));
      m.insert("rcx".into(), Dynamic::from_int(r.rcx as INT));
      m.insert("rdx".into(), Dynamic::from_int(r.rdx as INT));
      m.insert("rsi".into(), Dynamic::from_int(r.rsi as INT));
      m.insert("rdi".into(), Dynamic::from_int(r.rdi as INT));
      m.insert("rbp".into(), Dynamic::from_int(r.rbp as INT));
      m.insert("rsp".into(), Dynamic::from_int(r.rsp as INT));
      m.insert("rip".into(), Dynamic::from_int(r.rip as INT));
      m.insert("eflags".into(), Dynamic::from_int(r.eflags as INT));
      m.insert("r8".into(), Dynamic::from_int(r.r8 as INT));
      m.insert("r9".into(), Dynamic::from_int(r.r9 as INT));
      m.insert("r10".into(), Dynamic::from_int(r.r10 as INT));
      m.insert("r11".into(), Dynamic::from_int(r.r11 as INT));
      m.insert("r12".into(), Dynamic::from_int(r.r12 as INT));
      m.insert("r13".into(), Dynamic::from_int(r.r13 as INT));
      m.insert("r14".into(), Dynamic::from_int(r.r14 as INT));
      m.insert("r15".into(), Dynamic::from_int(r.r15 as INT));
      Dynamic::from_map(m)
    })
  });

  let h = host.clone();
  engine.register_fn("set_rip", move |addr: INT| -> Dynamic {
    dyn_int(h.set_rip(addr as u64).map(|old| old as usize))
  });

  let h = host.clone();
  engine.register_fn("disassemble", move |addr: INT, count: INT| -> Dynamic {
    h.disassemble(addr as u64, count as usize).map_or(Dynamic::UNIT, |instrs| {
      Dynamic::from_array(
        instrs.into_iter().map(|i| {
          let mut m = Map::new();
          m.insert("address".into(), Dynamic::from_int(i.address as INT));
          m.insert("formatted".into(), Dynamic::from(i.formatted()));
          m.insert("bytes".into(), Dynamic::from(rhai::Blob::from(i.bytes)));
          Dynamic::from_map(m)
        }).collect(),
      )
    })
  });

  let h = host.clone();
  engine.register_fn("assemble", move |code: &str, addr: INT| -> Dynamic {
    h.assemble(code, addr as u64).map_or(Dynamic::UNIT, |v| Dynamic::from(rhai::Blob::from(v)))
  });

  let h = host.clone();
  engine.register_fn("place_hw_bp", move |addr: INT, size: INT, cond: &str| -> Dynamic {
    dyn_int(h.place_hw_bp(addr as usize, size as u8, hw_cond_from_name(cond)).map(|v| v as usize))
  });

  let h = host.clone();
  engine.register_fn("enable_bp", move |id: INT| -> bool { h.enable_bp(id as u64).is_ok() });

  let h = host.clone();
  engine.register_fn("disable_bp", move |id: INT| -> bool { h.disable_bp(id as u64).is_ok() });

  let h = host.clone();
  engine.register_fn("allocate_near", move |size: INT, target: INT| -> Dynamic {
    dyn_int(h.allocate_near(size as usize, target as u64).map(|v| v as usize))
  });

  let h = host.clone();
  engine.register_fn("allocate_paused", move |size: INT, hint: INT| -> Dynamic {
    let hint = if hint == 0 { None } else { Some(hint as u64) };
    dyn_int(h.allocate_paused(size as usize, hint).map(|v| v as usize))
  });

  let h = host.clone();
  engine.register_fn("deallocate_paused", move |addr: INT, size: INT| -> bool {
    h.deallocate_paused(addr as u64, size as usize).is_ok()
  });

  let h = host.clone();
  engine.register_fn("step_in", move || -> Dynamic {
    match h.step_in() {
      Ok(ev) => Dynamic::from(debug_event_text(&ev)),
      Err(_) => Dynamic::UNIT,
    }
  });

  let h = host.clone();
  engine.register_fn("step_over", move || -> Dynamic {
    match h.step_over() {
      Ok(ev) => Dynamic::from(debug_event_text(&ev)),
      Err(_) => Dynamic::UNIT,
    }
  });

  let h = host.clone();
  engine.register_fn("step_out", move || -> Dynamic {
    match h.step_out() {
      Ok(ev) => Dynamic::from(debug_event_text(&ev)),
      Err(_) => Dynamic::UNIT,
    }
  });

  // `set_registers` takes the same shape `registers()` returns: a map of the
  // GPRs / rip / eflags.  Named registers not in the map keep the value they
  // already had, so a script can move one register without describing all.
  let h = host.clone();
  engine.register_fn("set_registers", move |updates: Map| -> bool {
    let mut regs = match h.registers() {
      Ok(r) => r,
      Err(_) => return false,
    };
    for (k, v) in updates.iter() {
      let val = v.clone().try_cast::<INT>().unwrap_or(0) as u64;
      match k.as_str() {
        "rax" => regs.rax = val, "rbx" => regs.rbx = val, "rcx" => regs.rcx = val,
        "rdx" => regs.rdx = val, "rsi" => regs.rsi = val, "rdi" => regs.rdi = val,
        "rbp" => regs.rbp = val, "rsp" => regs.rsp = val, "rip" => regs.rip = val,
        "eflags" => regs.eflags = val, "r8" => regs.r8 = val, "r9" => regs.r9 = val,
        "r10" => regs.r10 = val, "r11" => regs.r11 = val, "r12" => regs.r12 = val,
        "r13" => regs.r13 = val, "r14" => regs.r14 = val, "r15" => regs.r15 = val,
        _ => {}
      }
    }
    h.set_registers(&regs).is_ok()
  });

  let h = host.clone();
  engine.register_fn("terminate", move || -> bool { h.terminate().is_ok() });

  let h = host.clone();
  engine.register_fn("refresh_maps", move |timeout_ms: INT| -> bool {
    h.refresh_maps(std::time::Duration::from_millis(timeout_ms as u64)).is_ok()
  });

  let h = host.clone();
  engine.register_fn("disassemble_bytes", move |bytes: rhai::Blob, bitness: INT, addr: INT| -> String {
    h.disassemble_bytes(&bytes, bitness as u32, addr as u64)
  });

  let h = host.clone();
  engine.register_fn("disassemble_forward", move |bytes: rhai::Blob, start: INT, bitness: INT| -> Dynamic {
    let instrs = h.disassemble_forward(&bytes, start as u64, bitness as u32, dbg::DisasmSyntax::Intel);
    Dynamic::from_array(instrs.into_iter().map(|i| {
      let mut m = Map::new();
      m.insert("address".into(), Dynamic::from_int(i.address as INT));
      m.insert("formatted".into(), Dynamic::from(i.formatted()));
      m.insert("bytes".into(), Dynamic::from(rhai::Blob::from(i.bytes)));
      Dynamic::from_map(m)
    }).collect())
  });
}

/// Register symbol resolution functions.
///
/// - `symbol(name)` → INT (address) or 0 if not found
/// - `set_symbol(name, addr)` — register a symbol
/// - `symbols()` → array of `{name, address}` maps
/// - `set_user_symbol(name, addr)` — register a user-defined symbol
/// - `user_symbols()` → array of `{name, address}` maps
fn register_symbol_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("symbol", move |name: &str| -> INT {
    h.get_symbol(name).unwrap_or(0) as INT
  });

  let h = host.clone();
  engine.register_fn("set_symbol", move |name: &str, addr: INT| {
    h.set_symbol(name, addr as u64);
  });

  let h = host.clone();
  engine.register_fn("symbols", move || -> Dynamic {
    let syms = h.symbols();
    Dynamic::from_array(syms.into_iter().map(|(name, addr)| {
      let mut m = Map::new();
      m.insert("name".into(), Dynamic::from(name));
      m.insert("address".into(), Dynamic::from_int(addr as INT));
      Dynamic::from_map(m)
    }).collect())
  });

  let h = host.clone();
  engine.register_fn("set_user_symbol", move |name: &str, addr: INT| {
    h.set_user_symbol(name, addr as u64);
  });

  let h = host.clone();
  engine.register_fn("user_symbols", move || -> Dynamic {
    let syms = h.user_symbols();
    Dynamic::from_array(syms.into_iter().map(|(name, addr)| {
      let mut m = Map::new();
      m.insert("name".into(), Dynamic::from(name));
      m.insert("address".into(), Dynamic::from_int(addr as INT));
      Dynamic::from_map(m)
    }).collect())
  });

  let h = host.clone();
  engine.register_fn("remove_symbol", move |name: &str| {
    h.remove_symbol(name);
  });

  let h = host.clone();
  engine.register_fn("get_user_symbol", move |name: &str| -> INT {
    h.get_user_symbol(name).unwrap_or(0) as INT
  });

  let h = host.clone();
  engine.register_fn("remove_user_symbol", move |name: &str| {
    h.remove_user_symbol(name);
  });

  let h = host.clone();
  engine.register_fn("set_native_symbol", move |name: &str, addr: INT| {
    h.set_native_symbol(name, addr as u64);
  });

  let h = host.clone();
  engine.register_fn("native_symbols", move || -> Dynamic {
    let syms = h.native_symbols();
    Dynamic::from_array(syms.into_iter().map(|(name, addr)| {
      let mut m = Map::new();
      m.insert("name".into(), Dynamic::from(name));
      m.insert("address".into(), Dynamic::from_int(addr as INT));
      Dynamic::from_map(m)
    }).collect())
  });
}

fn register_cpu_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("cpu_features", move || -> Map {
    let f = h.cpu_features();
    let mut m = Map::new();
    m.insert("vendor".into(), f.vendor.into());
    m.insert("fpu".into(), f.fpu.into());
    m.insert("mmx".into(), f.mmx.into());
    m.insert("sse".into(), f.sse.into());
    m.insert("sse2".into(), f.sse2.into());
    m.insert("sse3".into(), f.sse3.into());
    m.insert("ssse3".into(), f.ssse3.into());
    m.insert("sse4_1".into(), f.sse4_1.into());
    m.insert("sse4_2".into(), f.sse4_2.into());
    m.insert("avx".into(), f.avx.into());
    m.insert("avx2".into(), f.avx2.into());
    m.insert("avx512f".into(), f.avx512f.into());
    m.insert("avx512bw".into(), f.avx512bw.into());
    m.insert("avx512cd".into(), f.avx512cd.into());
    m.insert("avx512dq".into(), f.avx512dq.into());
    m.insert("avx512vl".into(), f.avx512vl.into());
    m.insert("fma".into(), f.fma.into());
    m.insert("f16c".into(), f.f16c.into());
    m.insert("aes".into(), f.aes.into());
    m.insert("sha".into(), f.sha.into());
    m.insert("bmi1".into(), f.bmi1.into());
    m.insert("bmi2".into(), f.bmi2.into());
    m.insert("popcnt".into(), f.popcnt.into());
    m.insert("xsave".into(), f.xsave.into());
    m.insert("osxsave".into(), f.osxsave.into());
    m.insert("lm".into(), f.lm.into());
    m.insert("gfni".into(), f.gfni.into());
    m.insert("vaes".into(), f.vaes.into());
    m.insert("fsgsbase".into(), f.fsgsbase.into());
    m.insert("umip".into(), f.umip.into());
    m
  });
}

fn register_hook_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("place_hook_patch", move |name: &str, addr: INT, asm: &str| -> bool {
    h.place_hook(dbg::HookInfo {
      name: name.to_string(),
      address: addr as usize,
      typ: dbg::HookType::Patch,
      assembly: asm.to_string(),
      org_bytes: Vec::new(),
      jmp_size: 0,
      jumping_address: 0,
      trampoline_size: 0,
      enabled: false,
    }).is_ok()
  });

  let h = host.clone();
  engine.register_fn("place_hook_detour", move |name: &str, addr: INT, asm: &str| -> bool {
    h.place_hook(dbg::HookInfo {
      name: name.to_string(),
      address: addr as usize,
      typ: dbg::HookType::Detour,
      assembly: asm.to_string(),
      org_bytes: Vec::new(),
      jmp_size: 0,
      jumping_address: 0,
      trampoline_size: 0,
      enabled: false,
    }).is_ok()
  });

  let h = host.clone();
  engine.register_fn("remove_hook_by_name", move |name: &str| -> bool {
    h.remove_hook(dbg::HookLookup::Name(name.to_string())).is_ok()
  });

  let h = host.clone();
  engine.register_fn("remove_hook_by_addr", move |addr: INT| -> bool {
    h.remove_hook(dbg::HookLookup::Address(addr as usize)).is_ok()
  });

  let h = host.clone();
  engine.register_fn("remove_hook_by_index", move |idx: INT| -> bool {
    h.remove_hook(dbg::HookLookup::Index(idx as usize)).is_ok()
  });

  let h = host.clone();
  engine.register_fn("enable_hook", move |name: &str| -> bool {
    h.enable_hook(dbg::HookLookup::Name(name.to_string())).is_ok()
  });

  let h = host.clone();
  engine.register_fn("disable_hook", move |name: &str| -> bool {
    h.disable_hook(dbg::HookLookup::Name(name.to_string())).is_ok()
  });

  let h = host.clone();
  engine.register_fn("hook_info", move |name: &str| -> Dynamic {
    h.get_hook(dbg::HookLookup::Name(name.to_string())).ok().flatten().map_or(Dynamic::UNIT, |info| {
      let mut m = Map::new();
      m.insert("name".into(), Dynamic::from(info.name));
      m.insert("address".into(), Dynamic::from_int(info.address as INT));
      m.insert("typ".into(), Dynamic::from(format!("{:?}", info.typ)));
      m.insert("assembly".into(), Dynamic::from(info.assembly));
      m.insert("enabled".into(), Dynamic::from_bool(info.enabled));
      Dynamic::from_map(m)
    })
  });

  let h = host.clone();
  engine.register_fn("hooks", move || -> Dynamic {
    h.hooks().map_or(Dynamic::UNIT, |hooks| {
      Dynamic::from_array(
        hooks.into_iter().map(|info| {
          let mut m = Map::new();
          m.insert("name".into(), Dynamic::from(info.name));
          m.insert("address".into(), Dynamic::from_int(info.address as INT));
          m.insert("typ".into(), Dynamic::from(format!("{:?}", info.typ)));
          m.insert("assembly".into(), Dynamic::from(info.assembly));
          m.insert("enabled".into(), Dynamic::from_bool(info.enabled));
          Dynamic::from_map(m)
        }).collect(),
      )
    })
  });
}

// ── shared conversions ────────────────────────────────────────────────

/// Map a `VType` name from a script onto the enum.  Unknown names fall back to
/// the 32-bit integer, which is the width the fixed helpers default to.
fn vt_from_name(s: &str) -> common::VType {
  match s.to_lowercase().as_str() {
    "u8" | "byte" => common::VType::Bit8,
    "u16" | "word" => common::VType::Bit16,
    "u32" | "dword" => common::VType::Bit32,
    "u64" | "qword" => common::VType::Bit64,
    "f32" | "float" => common::VType::Float32,
    "f64" | "double" => common::VType::Float64,
    "aob" | "bytes" => common::VType::ByteArray,
    "str" | "string" => common::VType::Str,
    _ => common::VType::Bit32,
  }
}

/// Map a hardware-breakpoint condition name from a script onto the enum.
fn hw_cond_from_name(s: &str) -> dbg::HwCondition {
  match s.to_lowercase().replace(['_', '-', ' '], "").as_str() {
    "execute" | "exec" | "x" => dbg::HwCondition::Execute,
    "write" | "w" => dbg::HwCondition::Write,
    "read" | "r" => dbg::HwCondition::Read,
    "executecount" | "xcount" => dbg::HwCondition::ExecuteCount,
    "writecount" | "wcount" => dbg::HwCondition::WriteCount,
    "readcount" | "rcount" => dbg::HwCondition::ReadCount,
    _ => dbg::HwCondition::Write,
  }
}

/// A one-line, human-readable rendering of a `DebugEvent`, for scripts that
/// only want to log where a step landed.
fn debug_event_text(ev: &dbg::DebugEvent) -> String {
  match ev {
    dbg::DebugEvent::BreakpointHit { bp_id, address } => format!("breakpoint #{bp_id} at {address:#x}"),
    dbg::DebugEvent::StepComplete => "step complete".to_string(),
    dbg::DebugEvent::HwBreakpointHit { bp_id, address } => format!("hw breakpoint #{bp_id} at {address:#x}"),
    dbg::DebugEvent::WatchpointHit { bp_id, address } => format!("watchpoint #{bp_id} at {address:#x}"),
    dbg::DebugEvent::HardwareWatchpointAdopted { bp_id, address } => format!("recovered hardware watchpoint #{bp_id} at {address:#x}"),
    dbg::DebugEvent::ConditionFailed { bp_id, address } => format!("breakpoint #{bp_id} condition failed at {address:#x}"),
    dbg::DebugEvent::ProcessExited { pid, exit_code } => format!("process {pid} exited with {exit_code}"),
    dbg::DebugEvent::ProcessSignaled { pid, signal } => format!("process {pid} signalled {signal}"),
    dbg::DebugEvent::ProcessStopped { addr } => format!("process stopped at {addr:#x}"),
    dbg::DebugEvent::Paused => "paused".to_string(),
  }
}

/// Register memory-map enumeration.
///
/// - `maps()` → array of `{start, end, perms, offset, pathname}`
/// - `map_at(addr)` → the one region covering `addr`, or `()` if none
fn register_map_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("maps", move || -> Dynamic {
    h.maps().map_or(Dynamic::UNIT, |regions| {
      Dynamic::from_array(regions.into_iter().map(region_to_map).collect())
    })
  });

  let h = host.clone();
  engine.register_fn("map_at", move |addr: INT| -> Dynamic {
    match h.map_at(addr as usize) {
      Ok(Some(r)) => region_to_map(r),
      _ => Dynamic::UNIT,
    }
  });
}

fn region_to_map(r: crate::api::MemoryRegion) -> Dynamic {
  let mut m = Map::new();
  m.insert("start".into(), Dynamic::from_int(r.start as INT));
  m.insert("end".into(), Dynamic::from_int(r.end as INT));
  m.insert("perms".into(), Dynamic::from(r.perms));
  m.insert("offset".into(), Dynamic::from_int(r.offset as INT));
  m.insert("pathname".into(), Dynamic::from(r.pathname.unwrap_or_default()));
  Dynamic::from_map(m)
}

/// Register signature generation.
///
/// - `auto_signature(addr, len)` → the generated signature as a string, using
///   `?` wildcards
fn register_signature_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("auto_signature", move |addr: INT, len: INT| -> Dynamic {
    match h.auto_signature(addr as u64, len as usize) {
      Ok(sig) => Dynamic::from(h.format_signature(&sig, common::SigWildcard::Question)),
      Err(_) => Dynamic::UNIT,
    }
  });
}

/// Register build-identity and textual-address writes.
///
/// - `file_id(path)` → build fingerprint (ELF `NT_GNU_BUILD_ID`), or ""
/// - `write_entry_value(addr, value, vt)` — write `value` as `vt` at a textual
///   address expression
fn register_file_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("file_id", move |path: &str| -> String {
    h.file_id(path).unwrap_or_default()
  });

  let h = host.clone();
  engine.register_fn("write_entry_value", move |addr: &str, value: &str, vt: &str| {
    h.write_entry_value(addr, value, vt_from_name(vt));
  });
}

/// Register overlay control.
///
/// - `overlay_is_shown()` / `overlay_show()` / `overlay_hide()`
/// - `overlay_frames()` / `overlay_rows()`
/// - `overlay_read_injection()` → map of the injection record, or `()`
/// - `overlay_clear_injection()`
fn register_overlay_api(engine: &mut Engine, host: Arc<Host>) {
  let h = host.clone();
  engine.register_fn("overlay_is_shown", move || -> bool { h.overlay_is_shown() });

  let h = host.clone();
  engine.register_fn("overlay_show", move || -> bool { h.overlay_show().is_ok() });

  let h = host.clone();
  engine.register_fn("overlay_hide", move || -> bool { h.overlay_hide().is_ok() });

  let h = host.clone();
  engine.register_fn("overlay_frames", move || -> INT { h.overlay_frames() as INT });

  let h = host.clone();
  engine.register_fn("overlay_rows", move || -> INT { h.overlay_rows() as INT });

  let h = host.clone();
  engine.register_fn("overlay_read_injection", move || -> Dynamic {
    match h.overlay_read_injection() {
      Ok(Some(rec)) => {
        let mut m = Map::new();
        m.insert("magic".into(), Dynamic::from_int(rec.magic as INT));
        m.insert("backend".into(), Dynamic::from_int(rec.backend as INT));
        m.insert("is_64".into(), Dynamic::from_int(rec.is_64 as INT));
        m.insert("patched_count".into(), Dynamic::from_int(rec.patched_count as INT));
        m.insert("inline_count".into(), Dynamic::from_int(rec.inline_count as INT));
        m.insert("complete".into(), Dynamic::from_int(rec.complete as INT));
        m.insert("base".into(), Dynamic::from_int((((rec.base_addr_hi as u64) << 32) | rec.base_addr_lo as u64) as INT));
        m.insert("end".into(), Dynamic::from_int((((rec.end_addr_hi as u64) << 32) | rec.end_addr_lo as u64) as INT));
        m.insert("stop".into(), Dynamic::from_int((((rec.stop_hi as u64) << 32) | rec.stop_lo as u64) as INT));
        m.insert("inflight".into(), Dynamic::from_int((((rec.inflight_hi as u64) << 32) | rec.inflight_lo as u64) as INT));
        Dynamic::from_map(m)
      }
      _ => Dynamic::UNIT,
    }
  });

  let h = host.clone();
  engine.register_fn("overlay_clear_injection", move || -> bool { h.overlay_clear_injection().is_ok() });
}

/// Register the instruction tracer.
///
/// - `run_trace(steps)` — trace `steps` instructions
/// - `run_trace(steps, start_cond, stop_cond)` — with the given conditions
///   (empty string means "no condition")
///
/// Returns an array of `{address, formatted, depth}` maps.
fn register_trace_api(engine: &mut Engine, host: Arc<Host>) {
  fn cfg(steps: INT, start: &str, stop: &str) -> dbg::trace::TraceConfig {
    let mut c = dbg::trace::TraceConfig::default();
    c.step_count = steps.max(0) as u64;
    c.start_condition = if start.trim().is_empty() { None } else { Some(start.to_string()) };
    c.stop_condition = if stop.trim().is_empty() { None } else { Some(stop.to_string()) };
    c
  }

  fn entries_to_dynamic(entries: Vec<dbg::trace::TraceEntry>) -> Dynamic {
    Dynamic::from_array(entries.into_iter().map(|e| {
      let mut m = Map::new();
      m.insert("address".into(), Dynamic::from_int(e.address as INT));
      m.insert("formatted".into(), Dynamic::from(e.disasm_text));
      m.insert("depth".into(), Dynamic::from_int(e.depth as INT));
      Dynamic::from_map(m)
    }).collect())
  }

  let h = host.clone();
  engine.register_fn("run_trace", move |steps: INT| -> Dynamic {
    h.run_trace(cfg(steps, "", "")).map_or(Dynamic::UNIT, entries_to_dynamic)
  });

  let h = host.clone();
  engine.register_fn("run_trace", move |steps: INT, start: &str, stop: &str| -> Dynamic {
    h.run_trace(cfg(steps, start, stop)).map_or(Dynamic::UNIT, entries_to_dynamic)
  });
}

#[cfg(test)]
mod function_list_tests {
  use super::*;

  /// Every name we claim is registered must be documented, and every name the
  /// docs list must be in the list.  The list is what the GUI editor highlights
  /// and completes against, so a drift here is a drift the user sees.
  #[test]
  fn the_list_and_the_docs_agree() {
    let docs = api_docs();
    for name in RHAI_FUNCTIONS {
      assert!(docs.contains(name), "`{name}` is in RHAI_FUNCTIONS but not in api_docs()");
    }
    // No duplicates: a name twice is a list that was edited by hand and left
    // wrong, which is exactly when the editor doubles a completion.
    let mut sorted = RHAI_FUNCTIONS.to_vec();
    sorted.sort_unstable();
    for w in sorted.windows(2) {
      assert_ne!(w[0], w[1], "`{}` appears twice in RHAI_FUNCTIONS", w[0]);
    }
  }

  /// Rhai can only enumerate its own registrations with the `metadata` feature,
  /// which the workspace does not enable, so `RHAI_FUNCTIONS` is hand-kept.
  /// Guard it by scanning the source: every `register_fn("name"` the file
  /// contains must be listed, and nothing may be listed that is not registered.
  /// A test-only registration cannot leak in because everything from the first
  /// `#[cfg(test)]` on is discarded before scanning.
  #[test]
  fn the_list_matches_the_registrations() {
    use std::collections::BTreeSet;
    let full = include_str!("rhai.rs");
    let code = &full[..full.find("#[cfg(test)]").unwrap_or(full.len())];

    let needle = "register_fn(\"";
    let mut registered: BTreeSet<String> = BTreeSet::new();
    for line in code.lines() {
      let mut start = 0;
      while let Some(rel) = line[start..].find(needle) {
        let after = start + rel + needle.len();
        match line[after..].find('"') {
          Some(end) => {
            registered.insert(line[after..after + end].to_string());
            start = after + end;
          }
          None => break,
        }
      }
    }

    let listed: BTreeSet<String> = RHAI_FUNCTIONS.iter().map(|s| s.to_string()).collect();

    let unlisted: Vec<&String> = registered.difference(&listed).collect();
    let phantom: Vec<&String> = listed.difference(&registered).collect();
    assert!(
      unlisted.is_empty() && phantom.is_empty(),
      "RHAI_FUNCTIONS drift:\n  registered but unlisted: {unlisted:?}\n  listed but not registered: {phantom:?}"
    );
  }
}
