use common::{Process, VType};
use dbg::{HookInfo, HookLookup};

/// A single mapped memory region in the target process.
///
/// Returned by [`HostApi::maps`] and [`HostApi::map_at`].
pub struct MemoryRegion {
  /// Start address (inclusive).
  pub start: usize,
  /// End address (exclusive).
  pub end: usize,
  /// Permission string, e.g. `"rw-p"`.
  pub perms: String,
  /// File offset for file‑backed mappings.
  pub offset: usize,
  /// Pathname of the mapped file, if any.
  pub pathname: Option<String>,
}

/// Unified trait that the BBS, Rhai and Wasm layers call to interact with a
/// target process.
///
/// Every method delegates to the underlying `mm`, `ms`, `pm` or `dbg` crate.
/// All fallible operations return a boxed error so each scripting layer can
/// convert it into its own error representation.
/// Key for one memoised AOB scan: which process, which pattern, which window.
/// The pid is in the key because the answer is a property of one process's
/// memory, so a re-attach to a different process must not read a stale hit.
type AobKey = (i32, String, usize, usize);

/// Process-wide memo for AOB scans.
///
/// A scan is a pure function of the pattern, the window and the bytes in the
/// target, so re-running one walks those bytes again for an answer already
/// known.  Enabling the same script twice, or a script that scans one pattern
/// from two places, paid that twice for one result.
///
/// Failures are memoised too, and that is the important half: "no matches" is
/// an answer, and it is the one most worth not recomputing, because a pattern
/// that does not match is exactly what somebody will retry.
static AOB_MEMO: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<AobKey, Vec<usize>>>> = std::sync::OnceLock::new();

fn aob_memo() -> &'static std::sync::Mutex<std::collections::HashMap<AobKey, Vec<usize>>> {
  AOB_MEMO.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

fn aob_memo_get(key: &AobKey) -> Option<Vec<usize>> {
  aob_memo().lock().ok().and_then(|m| m.get(key).cloned())
}

fn aob_memo_put(key: AobKey, addrs: &[usize]) {
  if let Ok(mut m) = aob_memo().lock() {
    m.insert(key, addrs.to_vec());
  }
}

pub trait HostApi {
  // ── process ──────────────────────────────────────────────────────────

  /// Return the currently attached [`Process`].
  fn process(&self) -> Process;
  /// Replace the currently attached process with `proc`.
  fn set_process(&self, proc: Process);

  // ── memory read ──────────────────────────────────────────────────────

  /// Read a `u8` from `address`.
  fn read_u8(&self, address: usize) -> Result<u8, Box<dyn std::error::Error>>;
  /// Read a `u16` from `address`.
  fn read_u16(&self, address: usize) -> Result<u16, Box<dyn std::error::Error>>;
  /// Read a `u32` from `address`.
  fn read_u32(&self, address: usize) -> Result<u32, Box<dyn std::error::Error>>;
  /// Read a `u64` from `address`.
  fn read_u64(&self, address: usize) -> Result<u64, Box<dyn std::error::Error>>;
  /// Read a `u128` from `address`.
  fn read_u128(&self, address: usize) -> Result<u128, Box<dyn std::error::Error>>;
  /// Read an `f32` from `address`.
  fn read_f32(&self, address: usize) -> Result<f32, Box<dyn std::error::Error>>;
  /// Read an `f64` from `address`.
  fn read_f64(&self, address: usize) -> Result<f64, Box<dyn std::error::Error>>;
  /// Read a pointer‑sized value from `address`.
  fn read_ptr(&self, address: usize) -> Result<usize, Box<dyn std::error::Error>>;
  /// Read `len` raw bytes starting at `address`.
  fn read_bytes(&self, address: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>>;

  // ── memory write ─────────────────────────────────────────────────────

  /// Write a `u8` at `address`.
  fn write_u8(&self, address: usize, value: u8) -> Result<(), Box<dyn std::error::Error>>;
  /// Write a `u16` at `address`.
  fn write_u16(&self, address: usize, value: u16) -> Result<(), Box<dyn std::error::Error>>;
  /// Write a `u32` at `address`.
  fn write_u32(&self, address: usize, value: u32) -> Result<(), Box<dyn std::error::Error>>;
  /// Write a `u64` at `address`.
  fn write_u64(&self, address: usize, value: u64) -> Result<(), Box<dyn std::error::Error>>;
  /// Write a `u128` at `address`.
  fn write_u128(&self, address: usize, value: u128) -> Result<(), Box<dyn std::error::Error>>;
  /// Write an `f32` at `address`.
  fn write_f32(&self, address: usize, value: f32) -> Result<(), Box<dyn std::error::Error>>;
  /// Write an `f64` at `address`.
  fn write_f64(&self, address: usize, value: f64) -> Result<(), Box<dyn std::error::Error>>;
  /// Write a pointer‑sized value at `address`.
  fn write_ptr(&self, address: usize, value: usize) -> Result<(), Box<dyn std::error::Error>>;
  /// Write a byte slice at `address`.
  fn write_bytes(&self, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>>;

  // ── scanning ─────────────────────────────────────────────────────────

  /// Scan for `value` interpreted as type `vt`.
  fn scan_value(&self, value: &str, vt: VType) -> Result<Vec<usize>, Box<dyn std::error::Error>>;
  /// Scan for an array‑of‑bytes pattern (hex with `?` wildcards).
  fn scan_aob(&self, pattern: &str) -> Result<Vec<usize>, Box<dyn std::error::Error>>;
  /// Scan for an array‑of‑bytes pattern within an address range.
  fn scan_aob_range(&self, pattern: &str, start: usize, end: usize) -> Result<Vec<usize>, Box<dyn std::error::Error>>;
  /// Scan for a UTF‑8 string literal.
  fn scan_string(&self, s: &str) -> Result<Vec<usize>, Box<dyn std::error::Error>>;

  // ── process enumeration ──────────────────────────────────────────────

  /// List all running processes.
  fn processes(&self) -> Result<Vec<pm::ProcInfo>, Box<dyn std::error::Error>>;
  /// Find processes whose name matches `name`.
  fn process_by_name(&self, name: &str) -> Result<Vec<pm::ProcInfo>, Box<dyn std::error::Error>>;

  // ── module enumeration ───────────────────────────────────────────────

  /// List loaded modules in the target process.
  fn modules(&self) -> Result<Vec<pm::ModuleInfo>, Box<dyn std::error::Error>>;
  /// Get the main (entry‑point) module.
  fn main_module(&self) -> Result<pm::ModuleInfo, Box<dyn std::error::Error>>;
  /// Find the module containing `address`.
  fn module_at(&self, address: usize) -> Result<pm::ModuleInfo, Box<dyn std::error::Error>>;
  /// Find a module by name (case‑insensitive).
  fn module_by_name(&self, name: &str) -> Option<pm::ModuleInfo>;

  // ── memory maps ──────────────────────────────────────────────────────

  /// List all mapped memory regions.
  fn maps(&self) -> Result<Vec<MemoryRegion>, Box<dyn std::error::Error>>;
  /// Find the memory region containing `address`.
  fn map_at(&self, address: usize) -> Result<Option<MemoryRegion>, Box<dyn std::error::Error>>;

  // ── debugger ─────────────────────────────────────────────────────────

  /// Attach the debugger to the target process.
  fn attach_debugger(&self) -> Result<(), Box<dyn std::error::Error>>;
  /// Detach the debugger.
  fn detach_debugger(&self) -> Result<(), Box<dyn std::error::Error>>;
  /// Place a software breakpoint at `address`. Returns the breakpoint ID.
  fn place_bp(&self, address: usize) -> Result<u64, Box<dyn std::error::Error>>;
  /// Place a hardware breakpoint.
  fn place_hw_bp(&self, address: usize, size: u8, condition: dbg::HwCondition) -> Result<u64, Box<dyn std::error::Error>>;
  /// Remove a breakpoint by its ID.
  fn remove_bp(&self, id: u64) -> Result<(), Box<dyn std::error::Error>>;
  /// Enable a breakpoint by its ID.
  fn enable_bp(&self, id: u64) -> Result<(), Box<dyn std::error::Error>>;
  /// Disable a breakpoint by its ID.
  fn disable_bp(&self, id: u64) -> Result<(), Box<dyn std::error::Error>>;
  /// Resume the target process.
  fn resume(&self) -> Result<(), Box<dyn std::error::Error>>;
  /// Pause (suspend) the target process.
  fn pause(&self) -> Result<(), Box<dyn std::error::Error>>;
  /// Allocate memory in the target process via ptrace syscall injection.
  fn allocate(&self, size: usize) -> Result<u64, Box<dyn std::error::Error>>;
  /// Allocate memory near a target address (±2 GB), so relative jumps/calls
  /// from that area can reach the allocation.
  fn allocate_near(&self, size: usize, target_addr: u64) -> Result<u64, Box<dyn std::error::Error>>;
  /// Deallocate memory previously allocated by [`allocate`].
  fn deallocate(&self, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>>;
  /// List all tracked allocations (address, size).
  fn allocations(&self) -> Result<Vec<(u64, usize)>, Box<dyn std::error::Error>>;
  /// Free the N‑th tracked allocation by its index.
  fn free_allocation(&self, index: usize) -> Result<(), Box<dyn std::error::Error>>;
  /// Free all tracked allocations.
  fn free_allocations(&self) -> Result<(), Box<dyn std::error::Error>>;
  /// Single‑step into the next instruction.
  fn step_in(&self) -> Result<dbg::DebugEvent, Box<dyn std::error::Error>>;
  /// Step over the current instruction.
  fn step_over(&self) -> Result<dbg::DebugEvent, Box<dyn std::error::Error>>;
  /// Run until the current function returns.
  fn step_out(&self) -> Result<dbg::DebugEvent, Box<dyn std::error::Error>>;
  /// Read CPU registers.
  fn registers(&self) -> Result<dbg::Registers, Box<dyn std::error::Error>>;
  /// Write CPU registers.
  fn set_registers(&self, regs: &dbg::Registers) -> Result<(), Box<dyn std::error::Error>>;
  /// Set the instruction pointer (RIP) and return the old value.
  fn set_rip(&self, address: u64) -> Result<u64, Box<dyn std::error::Error>>;
  /// Disassemble `count` instructions starting at `address`.
  fn disassemble(&self, address: u64, count: usize) -> Result<Vec<dbg::DisassembledInstr>, Box<dyn std::error::Error>>;

  /// Assemble `code` (e.g. `"mov rax, rbx"`) as if placed at `address`.
  fn assemble(&self, code: &str, address: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>>;

  // ── symbols ────────────────────────────────────────────────────────

  /// Resolve a symbol name to its address.
  fn get_symbol(&self, name: &str) -> Option<u64>;
  /// Register (or re‑register) a named symbol address.
  fn set_symbol(&self, name: &str, addr: u64);
  /// Remove a named symbol.
  fn remove_symbol(&self, name: &str);
  /// List all known symbol names and addresses.
  fn symbols(&self) -> Vec<(String, u64)>;

  // ── user symbols ───────────────────────────────────────────────────

  /// Register a user-defined symbol (script variable).
  fn set_user_symbol(&self, name: &str, addr: u64);
  /// Resolve a user-defined symbol name to its address.
  fn get_user_symbol(&self, name: &str) -> Option<u64>;
  /// Remove a user-defined symbol.
  fn remove_user_symbol(&self, name: &str);
  /// List all user-defined symbol names and addresses.
  fn user_symbols(&self) -> Vec<(String, u64)>;

  // ── native symbols ───────────────────────────────────────────────

  /// Register a native symbol from PE/ELF export tables.
  fn set_native_symbol(&self, name: &str, addr: u64);
  /// List all native symbol names and addresses.
  fn native_symbols(&self) -> Vec<(String, u64)>;

  // ── hooks ─────────────────────────────────────────────────────────

  /// Place a hook.
  fn place_hook(&self, info: HookInfo) -> Result<(), Box<dyn std::error::Error>>;
  /// Remove a hook by name, address, or index.
  fn remove_hook(&self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>>;
  /// Enable a (disabled) hook.
  fn enable_hook(&self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>>;
  /// Disable an (enabled) hook.
  fn disable_hook(&self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>>;
  /// Get info about a hook.
  fn get_hook(&self, lookup: HookLookup) -> Result<Option<HookInfo>, Box<dyn std::error::Error>>;
  /// List all active hooks.
  fn hooks(&self) -> Result<Vec<HookInfo>, Box<dyn std::error::Error>>;

  // ── map refresh ───────────────────────────────────────────────────────

  /// Re-read the target's memory map, waiting up to `timeout` for it to settle.
  ///
  /// Separate from [`HostApi::maps`] because a map read during an allocation or
  /// an unpack can be stale, and a stale map is how a hook ends up placed
  /// against a mapping that has since moved.
  fn refresh_maps(&self, timeout: std::time::Duration) -> Result<(), Box<dyn std::error::Error>>;

  // ── paused allocation ─────────────────────────────────────────────────

  /// Allocate without resuming, for a target that must stay stopped.
  fn allocate_paused(&self, size: usize, hint_addr: Option<u64>) -> Result<u64, Box<dyn std::error::Error>>;
  /// Release a [`HostApi::allocate_paused`] allocation.
  fn deallocate_paused(&self, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>>;

  // ── offline disassembly ───────────────────────────────────────────────
  //
  // These take bytes rather than an address.  That is what a caller needs once
  // it has read a function out of the target and wants to re-assemble
  // displaced instructions without going back to memory for each one, and it
  // is the only way to disassemble a candidate before committing to a patch.

  /// Disassemble a byte buffer as formatted text.
  fn disassemble_bytes(&self, bytes: &[u8], bitness: u32, address: u64) -> String;
  /// Disassemble forwards from `start_addr` to the end of `bytes`.
  fn disassemble_forward(&self, bytes: &[u8], start_addr: u64, bitness: u32, syntax: dbg::DisasmSyntax) -> Vec<dbg::DisassembledInstr>;
  /// Disassemble around `address`, decoding backwards from a known boundary.
  fn disassemble_around_anchored(
    &self,
    bytes: &[u8],
    read_start: u64,
    address: u64,
    bitness: u32,
    syntax: dbg::DisasmSyntax,
    instr_before: usize,
    instr_after: usize,
  ) -> Vec<dbg::DisassembledInstr>;
  /// Disassemble the instruction a trap landed in, and resolve the targets its
  /// operands reference.  Returns the instructions and the address they land
  /// on, when that could be determined.
  fn disassemble_reference_around_trap(
    &self,
    bytes: &[u8],
    buf_addr: u64,
    raw_rip: u64,
    bitness: u32,
    is_exec: bool,
    instr_before: usize,
    instr_after: usize,
  ) -> (Vec<dbg::DisassembledInstr>, Option<u64>);

  // ── signatures ────────────────────────────────────────────────────────

  /// A signature for `length` bytes at `address`, wildcarding whatever a
  /// relocation would move.  A `None` is a wildcarded byte.
  fn auto_signature(&self, address: u64, length: usize) -> Result<Vec<Option<u8>>, Box<dyn std::error::Error>>;
  /// Render a wildcarded byte pattern as AOB text, e.g. `"90 ?? 00"`.
  fn format_signature(&self, sig: &[Option<u8>], wildcard: common::SigWildcard) -> String;
  /// A signature covering exactly the bytes of `instrs`, nothing wildcarded.
  fn generate_signature(&self, instrs: &[dbg::DisassembledInstr]) -> Vec<Option<u8>>;

  // ── typed value writes ────────────────────────────────────────────────

  /// Write `value` at a textual `address` expression, converting it to `vt`.
  ///
  /// The convenience path for "poke a field of this type"; the fixed-width
  /// writes above remain available for anything that must be done exactly.
  fn write_entry_value(&self, address: &str, value: &str, vt: common::VType);

  // ── file identity ─────────────────────────────────────────────────────

  /// A build fingerprint for a file on disk: the ELF `NT_GNU_BUILD_ID` where
  /// the file carries one, as lowercase hex.
  ///
  /// The stand-in for a version string.  A PE `VS_VERSION_INFO` reader would
  /// be Windows-only and would return nothing on every ELF target, so rather
  /// than a version that is silently absent on the platform we actually run
  /// on, this reports the build the binary was made from — which is the part
  /// a caller matching against a stored value actually needs.
  fn file_id(&self, path: &str) -> Option<String>;

  // ── cpu features ─────────────────────────────────────────────────

  /// Detect the *host* CPU's supported instruction‑set extensions.
  fn cpu_features(&self) -> common::CpuFeatures;

  // ── process teardown ────────────────────────────────────────────────

  /// End the debuggee.
  ///
  /// The debugger relationship is torn down first, so this is safe whether or
  /// not a breakpoint session is active.  After this returns the target is
  /// gone and further memory/scan calls will fail.
  fn terminate(&self) -> Result<(), Box<dyn std::error::Error>>;

  // ── overlay ─────────────────────────────────────────────────────────

  /// Is the injected in‑target overlay currently visible?
  fn overlay_is_shown(&self) -> bool;
  /// Show the overlay.
  fn overlay_show(&self) -> Result<(), String>;
  /// Hide the overlay.
  fn overlay_hide(&self) -> Result<(), String>;
  /// Frames the overlay has drawn since it was injected.
  fn overlay_frames(&self) -> u32;
  /// Rows the overlay is currently drawing.
  fn overlay_rows(&self) -> u32;
  /// The injection record the host wrote when the overlay was injected, if any.
  fn overlay_read_injection(&self) -> Result<Option<dbg::overlay::OverlayInjectionRecord>, String>;
  /// Clear the injection record.
  fn overlay_clear_injection(&self) -> Result<(), String>;

  // ── trace ───────────────────────────────────────────────────────────

  /// Run an instruction trace to completion and return the recorded entries.
  ///
  /// The trace stops the target, single‑steps it under the configured
  /// conditions and leaves it stopped (or running, per
  /// [`TraceConfig::pause_after_finish`]).  Requires the debugger‑thread
  /// route (see [`Host::with_handle`]); the direct‑`Accessor` route has no
  /// event loop to drive the trace and returns an error.
  fn run_trace(&self, config: dbg::trace::TraceConfig) -> Result<Vec<dbg::trace::TraceEntry>, Box<dyn std::error::Error>>;
}

/// Concrete implementation of [`HostApi`] backed by `mm`, `ms`, `pm` and `dbg`.
///
/// Fields are `pub` so the inner types are accessible from the BBS / Rhai /
/// Wasm layers, but prefer using the trait methods for normal usage.
pub struct Host {
  pub proc: std::sync::Mutex<Process>,
  dbg: std::sync::Mutex<Option<dbg::Accessor>>,
  dbg_handle: Option<dbg::DbgHandle>,
  backend_kind: dbg::OperationMode,
  pub symbols: std::sync::Mutex<std::collections::HashMap<String, u64>>,
  pub user_symbols: std::sync::Mutex<std::collections::HashMap<String, u64>>,
  pub native_symbols: std::sync::Mutex<std::collections::HashMap<String, u64>>,
}

impl Host {
  pub fn new(proc: Process) -> Self {
    Self { proc: std::sync::Mutex::new(proc), dbg: std::sync::Mutex::new(None), dbg_handle: None, backend_kind: dbg::OperationMode::External, symbols: std::sync::Mutex::new(std::collections::HashMap::new()), user_symbols: std::sync::Mutex::new(std::collections::HashMap::new()), native_symbols: std::sync::Mutex::new(std::collections::HashMap::new()) }
  }

  pub fn from_pid(pid: i32) -> Self {
    Self::new(Process::Unix(pid))
  }

  /// Create a Host that routes all debugger operations through a
  /// [`dbg::DbgHandle`] (the debugger‑thread pattern).
  pub fn with_handle(proc: Process, handle: dbg::DbgHandle) -> Self {
    Self { proc: std::sync::Mutex::new(proc), dbg: std::sync::Mutex::new(None), dbg_handle: Some(handle), backend_kind: dbg::OperationMode::External, symbols: std::sync::Mutex::new(std::collections::HashMap::new()), user_symbols: std::sync::Mutex::new(std::collections::HashMap::new()), native_symbols: std::sync::Mutex::new(std::collections::HashMap::new()) }
  }

  /// Replace the internal debugger handle with an already-attached instance.
  ///
  /// This lets scripts run on the same thread that owns the ptrace
  /// relationship without re-attaching.
  pub fn set_dbg(&self, d: dbg::Accessor) {
    if let Some(ref handle) = self.dbg_handle {
      handle.set_dbg(d);
    } else {
      *self.dbg.lock().unwrap() = Some(d);
    }
  }

  /// Take the owned Accessor out of the Host, leaving `None` in its place.
  ///
  /// Used after script execution to retrieve the modified Accessor (with
  /// pool state changes) so the caller can sync it back to the global Accessor.
  pub fn take_dbg(&self) -> Option<dbg::Accessor> {
    if let Some(ref handle) = self.dbg_handle {
      handle.take_dbg()
    } else {
      self.dbg.lock().unwrap().take()
    }
  }

  pub fn set_backend_kind(&mut self, kind: dbg::OperationMode) { self.backend_kind = kind; }
  pub fn backend_kind(&self) -> dbg::OperationMode { self.backend_kind }

  fn with_dbg<F, T>(&self, f: F) -> Result<T, Box<dyn std::error::Error>>
  where F: FnOnce(&mut dbg::Accessor) -> Result<T, Box<dyn std::error::Error>>,
  {
    // If a DbgHandle is available, we can't pass &mut Accessor through it.
    // Callers that reach here must have a direct Accessor.
    let mut lock = self.dbg.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ref mut dbg) = *lock {
      f(dbg)
    } else {
      Err("Debugger not attached. Call attach_debugger() first.".into())
    }
  }

  fn with_handle_or_dbg<F, T>(
    &self,
    handle_fn: impl FnOnce(&dbg::DbgHandle) -> Result<T, Box<dyn std::error::Error>>,
    dbg_fn: F,
  ) -> Result<T, Box<dyn std::error::Error>>
  where F: FnOnce(&mut dbg::Accessor) -> Result<T, Box<dyn std::error::Error>>,
  {
    if self.dbg_handle.is_some() {
      eprintln!("[Host::with_handle_or_dbg] using DbgHandle path");
    } else {
      eprintln!("[Host::with_handle_or_dbg] using direct Accessor path");
    }
    if let Some(ref handle) = self.dbg_handle {
      handle_fn(handle)
    } else {
      self.with_dbg(dbg_fn)
    }
  }
}

impl HostApi for Host {
  fn process(&self) -> Process {
    *self.proc.lock().unwrap()
  }

  fn set_process(&self, proc: Process) {
    *self.proc.lock().unwrap() = proc;
  }

  fn read_u8(&self, address: usize) -> Result<u8, Box<dyn std::error::Error>> {
    mm::read_u8(&self.proc.lock().unwrap(), address)
  }

  fn read_u16(&self, address: usize) -> Result<u16, Box<dyn std::error::Error>> {
    mm::read_u16(&self.proc.lock().unwrap(), address)
  }

  fn read_u32(&self, address: usize) -> Result<u32, Box<dyn std::error::Error>> {
    mm::read_u32(&self.proc.lock().unwrap(), address)
  }

  fn read_u64(&self, address: usize) -> Result<u64, Box<dyn std::error::Error>> {
    mm::read_u64(&self.proc.lock().unwrap(), address)
  }

  fn read_u128(&self, address: usize) -> Result<u128, Box<dyn std::error::Error>> {
    mm::read_u128(&self.proc.lock().unwrap(), address)
  }

  fn read_f32(&self, address: usize) -> Result<f32, Box<dyn std::error::Error>> {
    mm::read_f32(&self.proc.lock().unwrap(), address)
  }

  fn read_f64(&self, address: usize) -> Result<f64, Box<dyn std::error::Error>> {
    mm::read_f64(&self.proc.lock().unwrap(), address)
  }

  fn read_ptr(&self, address: usize) -> Result<usize, Box<dyn std::error::Error>> {
    mm::read_p(&self.proc.lock().unwrap(), address)
  }

  fn read_bytes(&self, address: usize, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    mm::read(&self.proc.lock().unwrap(), address, len)
  }

  fn write_u8(&self, address: usize, value: u8) -> Result<(), Box<dyn std::error::Error>> {
    mm::write_u8(&self.proc.lock().unwrap(), address, value)
  }

  fn write_u16(&self, address: usize, value: u16) -> Result<(), Box<dyn std::error::Error>> {
    mm::write_u16(&self.proc.lock().unwrap(), address, value)
  }

  fn write_u32(&self, address: usize, value: u32) -> Result<(), Box<dyn std::error::Error>> {
    mm::write_u32(&self.proc.lock().unwrap(), address, value)
  }

  fn write_u64(&self, address: usize, value: u64) -> Result<(), Box<dyn std::error::Error>> {
    mm::write_u64(&self.proc.lock().unwrap(), address, value)
  }

  fn write_u128(&self, address: usize, value: u128) -> Result<(), Box<dyn std::error::Error>> {
    mm::write_u128(&self.proc.lock().unwrap(), address, value)
  }

  fn write_f32(&self, address: usize, value: f32) -> Result<(), Box<dyn std::error::Error>> {
    mm::write_f32(&self.proc.lock().unwrap(), address, value)
  }

  fn write_f64(&self, address: usize, value: f64) -> Result<(), Box<dyn std::error::Error>> {
    mm::write_f64(&self.proc.lock().unwrap(), address, value)
  }

  fn write_ptr(&self, address: usize, value: usize) -> Result<(), Box<dyn std::error::Error>> {
    mm::write_p(&self.proc.lock().unwrap(), address, value)
  }

  fn write_bytes(&self, address: usize, bytes: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(
      |h| h.write_memory(address, bytes.to_vec()),
      |d| d.write_bytes(address, bytes),
    )
  }

  fn scan_value(&self, value: &str, vt: VType) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    let proc = *self.proc.lock().unwrap();
    let (count_tx, _count_rx) = crossbeam::channel::unbounded();
    let (prog_tx, _prog_rx) = crossbeam::channel::unbounded();
    let path = std::env::temp_dir().join("muramasa").join("scan.bin");
    let scan = ms::Scan {
      name: "script_scan".into(),
      value: value.into(),
      value2: String::new(),
      vt,
      st: ms::ScanType::Equal,
      saddress: 0,
      eaddress: usize::MAX,
      protection: ms::Protection::empty(),
      prot_not: ms::Protection::empty(),
      ranges: Vec::new(),
      range_selection: ms::RangeSelection::default(),
      filter: ms::ValueFilter::ANY,
      path,
      count: count_tx,
      prog: prog_tx,
      hex: false,
      utf16: false,
      case_sen: false,
      compress: false,
      alignment: None,
      cmp_mode: ms::CompareMode::Default,
      endianness: common::Endian::machine(),
    };
    scan.scan(&proc)?;
    scan.addresses(&proc)
  }

  fn scan_aob(&self, pattern: &str) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    // The pid is read and its guard dropped within this statement: the scan
    // locks the same mutex, so holding it across the call would deadlock.
    let key = (self.proc.lock().unwrap().pid(), pattern.to_string(), 0usize, usize::MAX);
    if let Some(hit) = aob_memo_get(&key) {
      return Ok(hit);
    }
    let addrs = self.scan_value(pattern, VType::ByteArray)?;
    aob_memo_put(key, &addrs);
    Ok(addrs)
  }

  fn scan_aob_range(&self, pattern: &str, start: usize, end: usize) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    // Same guard discipline as `scan_aob`: read the pid, drop the lock, then scan.
    let key = (self.proc.lock().unwrap().pid(), pattern.to_string(), start, end);
    if let Some(hit) = aob_memo_get(&key) {
      return Ok(hit);
    }
    let proc = *self.proc.lock().unwrap();
    let (count_tx, _count_rx) = crossbeam::channel::unbounded();
    let (prog_tx, _prog_rx) = crossbeam::channel::unbounded();
    let path = std::env::temp_dir().join("muramasa").join("scan.bin");
    let scan = ms::Scan {
      name: "script_scan".into(),
      value: pattern.into(),
      value2: String::new(),
      vt: VType::ByteArray,
      st: ms::ScanType::Equal,
      saddress: start,
      eaddress: end,
      protection: ms::Protection::empty(),
      prot_not: ms::Protection::empty(),
      ranges: Vec::new(),
      range_selection: ms::RangeSelection::default(),
      filter: ms::ValueFilter::ANY,
      path,
      count: count_tx,
      prog: prog_tx,
      hex: false,
      utf16: false,
      case_sen: false,
      compress: false,
      alignment: None,
      cmp_mode: ms::CompareMode::Default,
      endianness: common::Endian::machine(),
    };
    scan.scan(&proc)?;
    let addrs = scan.addresses(&proc)?;
    aob_memo_put(key, &addrs);
    Ok(addrs)
  }

  fn scan_string(&self, s: &str) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    self.scan_value(s, VType::Str)
  }

  fn processes(&self) -> Result<Vec<pm::ProcInfo>, Box<dyn std::error::Error>> {
    pm::ProcInfo::procs()
  }

  fn process_by_name(&self, name: &str) -> Result<Vec<pm::ProcInfo>, Box<dyn std::error::Error>> {
    pm::ProcInfo::by_name(name)
  }

  fn modules(&self) -> Result<Vec<pm::ModuleInfo>, Box<dyn std::error::Error>> {
    pm::ModuleInfo::modules(*self.proc.lock().unwrap())
  }

  fn main_module(&self) -> Result<pm::ModuleInfo, Box<dyn std::error::Error>> {
    let proc = *self.proc.lock().unwrap();
    pm::ModuleInfo::main_module(proc)
  }

  fn module_at(&self, address: usize) -> Result<pm::ModuleInfo, Box<dyn std::error::Error>> {
    pm::ModuleInfo::module_at(*self.proc.lock().unwrap(), address)
  }

  fn module_by_name(&self, name: &str) -> Option<pm::ModuleInfo> {
    let modules = pm::ModuleInfo::modules(*self.proc.lock().unwrap()).ok()?;
    modules.into_iter().find(|m| m.name == name || m.name.to_lowercase() == name.to_lowercase())
  }

  fn maps(&self) -> Result<Vec<MemoryRegion>, Box<dyn std::error::Error>> {
    let raw = mm::maps(&self.proc.lock().unwrap(), mm::MapsGroup::Used)?;
    Ok(raw.into_iter().map(|m| MemoryRegion {
      start: m.address.0,
      end: m.address.1,
      perms: m.perms,
      offset: m.offset,
      pathname: m.pathname,
    }).collect())
  }

  fn map_at(&self, address: usize) -> Result<Option<MemoryRegion>, Box<dyn std::error::Error>> {
    let raw = mm::maps(&self.proc.lock().unwrap(), mm::MapsGroup::Used)?;
    Ok(raw.into_iter().find(|m| address >= m.address.0 && address < m.address.1).map(|m| MemoryRegion {
      start: m.address.0,
      end: m.address.1,
      perms: m.perms,
      offset: m.offset,
      pathname: m.pathname,
    }))
  }

  fn attach_debugger(&self) -> Result<(), Box<dyn std::error::Error>> {
    if self.dbg_handle.is_some() {
      return Ok(());
    }
    let mut dbg_lock = self.dbg.lock().unwrap();
    let mut d = dbg::Accessor::from(self.backend_kind);
    let proc = *self.proc.lock().unwrap();
    d.attach(proc.pid())?;
    *dbg_lock = Some(d);
    Ok(())
  }

  fn detach_debugger(&self) -> Result<(), Box<dyn std::error::Error>> {
    if self.dbg_handle.is_some() {
      return Ok(());
    }
    self.with_dbg(|d| d.detach())?;
    *self.dbg.lock().unwrap() = None;
    Ok(())
  }

  fn place_bp(&self, address: usize) -> Result<u64, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.place_bp(address), |d| d.place_bp(address))
  }

  fn place_hw_bp(&self, address: usize, size: u8, condition: dbg::HwCondition) -> Result<u64, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.place_hw_bp(address, size, condition), |d| d.place_hw_bp(address, size, condition))
  }

  fn remove_bp(&self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.remove_bp(id), |d| d.remove_bp(id))
  }

  fn enable_bp(&self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.enable_bp(id), |d| d.enable_bp(id))
  }

  fn disable_bp(&self, id: u64) -> Result<(), Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.disable_bp(id), |d| d.disable_bp(id))
  }

  fn resume(&self) -> Result<(), Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.resume(), |d| d.resume())
  }

  fn pause(&self) -> Result<(), Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.pause(), |d| d.pause())
  }

  fn allocate(&self, size: usize) -> Result<u64, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.allocate(size), |d| d.allocate(size))
  }

  fn allocate_near(&self, size: usize, target_addr: u64) -> Result<u64, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.allocate_near(size, target_addr), |d| d.allocate_near(size, target_addr))
  }

  fn deallocate(&self, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.deallocate(address, size), |d| d.deallocate(address, size))
  }

  fn allocations(&self) -> Result<Vec<(u64, usize)>, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.allocations(), |d| Ok(d.allocations().to_vec()))
  }

  fn free_allocation(&self, index: usize) -> Result<(), Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.free_allocation(index), |d| d.free_allocation(index))
  }

  fn free_allocations(&self) -> Result<(), Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.free_allocations(), |d| d.free_allocations())
  }

  fn step_in(&self) -> Result<dbg::DebugEvent, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.step_in(), |d| d.step_in())
  }

  fn step_over(&self) -> Result<dbg::DebugEvent, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.step_over(), |d| d.step_over())
  }

  fn step_out(&self) -> Result<dbg::DebugEvent, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.step_out(), |d| d.step_out())
  }

  fn registers(&self) -> Result<dbg::Registers, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.registers(), |d| d.registers())
  }

  fn set_registers(&self, regs: &dbg::Registers) -> Result<(), Box<dyn std::error::Error>> {
    let regs_clone = regs.clone();
    self.with_handle_or_dbg(|h| h.set_registers(&regs_clone), |d| d.set_registers(regs))
  }

  fn set_rip(&self, address: u64) -> Result<u64, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.set_rip(address), |d| d.set_rip(address))
  }

  fn disassemble(&self, address: u64, count: usize) -> Result<Vec<dbg::DisassembledInstr>, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.disassemble(address, count), |d| d.disassemble(address, count))
  }

  fn assemble(&self, code: &str, address: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.assemble(code, address), |d| d.assemble(code, address))
  }

  fn get_symbol(&self, name: &str) -> Option<u64> {
    let addr = self.symbols.lock().unwrap().get(name).copied();
    addr
  }

  fn set_symbol(&self, name: &str, addr: u64) {
    self.symbols.lock().unwrap().insert(name.to_string(), addr);
  }

  fn remove_symbol(&self, name: &str) {
    self.symbols.lock().unwrap().remove(name);
  }

  fn symbols(&self) -> Vec<(String, u64)> {
    let syms = self.symbols.lock().unwrap().iter().map(|(k, v)| (k.clone(), *v)).collect::<Vec<_>>();
    syms
  }

  fn set_user_symbol(&self, name: &str, addr: u64) {
    self.user_symbols.lock().unwrap().insert(name.to_string(), addr);
  }

  fn get_user_symbol(&self, name: &str) -> Option<u64> {
    self.user_symbols.lock().unwrap().get(name).copied()
  }

  fn remove_user_symbol(&self, name: &str) {
    self.user_symbols.lock().unwrap().remove(name);
  }

  fn user_symbols(&self) -> Vec<(String, u64)> {
    self.user_symbols.lock().unwrap().iter().map(|(k, v)| (k.clone(), *v)).collect()
  }

  fn set_native_symbol(&self, name: &str, addr: u64) {
    self.native_symbols.lock().unwrap().insert(name.to_string(), addr);
  }

  fn native_symbols(&self) -> Vec<(String, u64)> {
    self.native_symbols.lock().unwrap().iter().map(|(k, v)| (k.clone(), *v)).collect()
  }

  fn place_hook(&self, info: HookInfo) -> Result<(), Box<dyn std::error::Error>> {
    let info2 = info.clone();
    self.with_handle_or_dbg(|h| h.place_hook(info2), |d| d.place_hook(info))
  }

  fn remove_hook(&self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    let lookup2 = lookup.clone();
    self.with_handle_or_dbg(|h| h.remove_hook(lookup2), |d| d.remove_hook(lookup))
  }

  fn enable_hook(&self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    let lookup2 = lookup.clone();
    self.with_handle_or_dbg(|h| h.enable_hook(lookup2), |d| d.enable_hook(lookup))
  }

  fn disable_hook(&self, lookup: HookLookup) -> Result<(), Box<dyn std::error::Error>> {
    let lookup2 = lookup.clone();
    self.with_handle_or_dbg(|h| h.disable_hook(lookup2), |d| d.disable_hook(lookup))
  }

  fn get_hook(&self, lookup: HookLookup) -> Result<Option<HookInfo>, Box<dyn std::error::Error>> {
    let lookup2 = lookup.clone();
    self.with_handle_or_dbg(|h| h.get_hook(lookup2), |d| Ok(d.get_hook(&lookup)))
  }

  fn hooks(&self) -> Result<Vec<HookInfo>, Box<dyn std::error::Error>> {
    self.with_handle_or_dbg(|h| h.hooks(), |d| Ok(d.hooks().to_vec()))
  }

  fn refresh_maps(&self, timeout: std::time::Duration) -> Result<(), Box<dyn std::error::Error>> {
    mm::refresh_maps(&self.proc.lock().unwrap(), timeout)
  }

  fn allocate_paused(&self, size: usize, hint_addr: Option<u64>) -> Result<u64, Box<dyn std::error::Error>> {
    mm::allocate_paused(&self.proc.lock().unwrap(), size, hint_addr)
  }

  fn deallocate_paused(&self, address: u64, size: usize) -> Result<(), Box<dyn std::error::Error>> {
    mm::deallocate_paused(&self.proc.lock().unwrap(), address, size)
  }

  fn disassemble_bytes(&self, bytes: &[u8], bitness: u32, address: u64) -> String {
    dbg::disassemble_bytes(bytes, bitness, address)
  }

  fn disassemble_forward(&self, bytes: &[u8], start_addr: u64, bitness: u32, syntax: dbg::DisasmSyntax) -> Vec<dbg::DisassembledInstr> {
    dbg::disassemble_forward(bytes, start_addr, bitness, syntax)
  }

  fn disassemble_around_anchored(
    &self,
    bytes: &[u8],
    read_start: u64,
    address: u64,
    bitness: u32,
    syntax: dbg::DisasmSyntax,
    instr_before: usize,
    instr_after: usize,
  ) -> Vec<dbg::DisassembledInstr> {
    dbg::disassemble_around_anchored(bytes, read_start, address, bitness, syntax, instr_before, instr_after)
  }

  fn disassemble_reference_around_trap(
    &self,
    bytes: &[u8],
    buf_addr: u64,
    raw_rip: u64,
    bitness: u32,
    is_exec: bool,
    instr_before: usize,
    instr_after: usize,
  ) -> (Vec<dbg::DisassembledInstr>, Option<u64>) {
    dbg::disassemble_reference_around_trap(bytes, buf_addr, raw_rip, bitness, is_exec, instr_before, instr_after)
  }

  fn auto_signature(&self, address: u64, length: usize) -> Result<Vec<Option<u8>>, Box<dyn std::error::Error>> {
    let proc = *self.proc.lock().unwrap();
    dbg::auto_signature(&proc, address, length)
  }

  fn format_signature(&self, sig: &[Option<u8>], wildcard: common::SigWildcard) -> String {
    dbg::format_signature(sig, wildcard)
  }

  fn generate_signature(&self, instrs: &[dbg::DisassembledInstr]) -> Vec<Option<u8>> {
    dbg::generate_signature(instrs)
  }

  fn write_entry_value(&self, address: &str, value: &str, vt: common::VType) {
    mm::write_entry_value(Some(&self.proc.lock().unwrap()), address, value, vt);
  }

  fn file_id(&self, path: &str) -> Option<String> {
    crate::native_syms::file_id(path)
  }

  fn cpu_features(&self) -> common::CpuFeatures {
    common::detect_cpu_features()
  }

  fn terminate(&self) -> Result<(), Box<dyn std::error::Error>> {
    // `with_handle_or_dbg` cannot be used here: `terminate` takes `&mut self`
    // on the Accessor and consumes the session, so the handle path and the
    // direct path each own the call.
    if let Some(ref handle) = self.dbg_handle {
      handle.terminate()?;
      return Ok(());
    }
    let mut lock = self.dbg.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ref mut d) = *lock {
      d.terminate()?;
    }
    Ok(())
  }

  fn overlay_is_shown(&self) -> bool {
    dbg::overlay::is_shown()
  }

  fn overlay_show(&self) -> Result<(), String> {
    dbg::overlay::show()
  }

  fn overlay_hide(&self) -> Result<(), String> {
    dbg::overlay::hide()
  }

  fn overlay_frames(&self) -> u32 {
    dbg::overlay::frames()
  }

  fn overlay_rows(&self) -> u32 {
    dbg::overlay::rows()
  }

  fn overlay_read_injection(&self) -> Result<Option<dbg::overlay::OverlayInjectionRecord>, String> {
    dbg::overlay::read_injection_record()
  }

  fn overlay_clear_injection(&self) -> Result<(), String> {
    dbg::overlay::clear_injection_record()
  }

  fn run_trace(&self, config: dbg::trace::TraceConfig) -> Result<Vec<dbg::trace::TraceEntry>, Box<dyn std::error::Error>> {
    if let Some(ref handle) = self.dbg_handle {
      return handle.run_trace(config, None, None);
    }
    self.with_dbg(|d| d.run_trace_with_config(config, None, None))
  }
}


