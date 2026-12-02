//! CE compatibility layer: a single Lua script engine.
//!
//! Everything the CE API exposes (the global Lua state, the API surface,
//! timer/addresslist object model) lives in this crate and nowhere else. The
//! Muramasa application only ever holds a [`CeEngineHandle`] — `mlua::Lua`
//! never crosses a thread boundary.
//!
//! The engine is a **single shared interpreter** owned by one dedicated
//! thread. Every script run, timer tick and editor snippet executes on that
//! thread, serialised, with per-activation error containment and an
//! instruction-count hook that interrupts runaway loops.

pub mod address;
pub mod api;
pub mod engine;
pub mod objects;

pub use engine::{CeEngineHandle, Job, JobTag, RunRequest, TimerMsg, spawn_engine};

/// Every global function the engine registers into the shared Lua interpreter.
///
/// This is the canonical list the script editor highlights and completes
/// against.  It used to live in the GUI and had drifted: it advertised
/// `getRegisters`, `getRAX`, `autoAssemble`, `readIntegerLocal`,
/// `findMemoryRecord`, `openProcess` and more that were never registered, and
/// spelled real functions the wrong way (`aobScan` vs `AOBScan`,
/// `deallocateMemory` vs `deAlloc`).  Keeping the list here, beside the
/// registrations, means the editor can only ever show what a script can call.
///
/// `the_editor_list_matches_the_registrations` in `api.rs` fails if this list
/// and the `g.set` calls drift apart.
pub static LUA_FUNCTIONS: &[&str] = &[
  // memory — reads
  "readByte", "readShortInteger", "readSmallInteger", "readInteger", "readQword",
  "readPointer", "readFloat", "readDouble", "readString", "readBytes",
  // memory — writes
  "writeByte", "writeShortInteger", "writeSmallInteger", "writeInteger", "writeQword",
  "writePointer", "writeFloat", "writeDouble", "writeString", "writeBytes",
  // address resolution / process
  "getAddress", "getOpenedProcessID", "getModuleSize", "targetIs64Bit",
  "openProcess", "processIs64Bit",
  // scanning / assembly
  "AOBScan", "AOBScanUnique", "AOBScanModuleUnique", "allocateMemory", "deAlloc",
  // debugger control
  "pause", "resume", "terminate", "stepIn", "stepOver",
  // registers
  "getRegisters", "getRAX", "getRBX", "getRCX", "getRDX", "getRSI", "getRDI",
  "getRBP", "getRSP", "getRIP", "getR8", "getR9", "getR10", "getR11",
  "getR12", "getR13", "getR14", "getR15", "getEFLAGS", "setRegister", "setRIP",
  // breakpoints
  "setBreakpoint", "setHardwareBreakpoint", "removeBreakpoint",
  "enableBreakpoint", "disableBreakpoint",
  // modules / maps / disassembly
  "getModuleList", "getMemoryRegions", "refreshMaps", "disassemble", "assemble",
  // symbols
  "registerSymbol", "getSymbolAddress", "getSymbolList", "unregisterSymbol",
  "setUserSymbol", "getUserSymbol", "getUserSymbolList", "removeUserSymbol",
  "setNativeSymbol", "getNativeSymbolList",
  // allocations
  "getAllocations", "freeAllocation", "freeAllAllocations", "allocateNear",
  // hooks
  "placeHookPatch", "placeHookDetour", "getHookList", "removeHookByName",
  "removeHookByAddress", "removeHookByIndex", "enableHook", "disableHook",
  "enableHookByAddress", "disableHookByAddress",
  // signatures / file identity
  "autoSignature", "getFileId",
  // overlay
  "overlayIsShown", "overlayShow", "overlayHide", "overlayClearInjection",
  "overlayFrames", "overlayRows", "overlayReadInjection",
  // trace
  "runTrace",
  // io / host bitness
  "print", "sleep", "cheatEngineIs64Bit",
  // timer / address-list entry points (`objects` module)
  "createTimer", "getAddressList",
];

/// Methods exposed on the objects that `getAddressList()` and `createTimer()`
/// return.
///
/// They are fields of those tables, not globals, so they cannot be checked
/// against the interpreter's global table; the editor still highlights them
/// because `al.getMemoryRecord(i)` is how a script reaches a record.
pub static LUA_METHODS: &[&str] = &[
  "getCount", "getMemoryRecord", "getMemoryRecordByDescription", "getMemoryRecordByID",
  "getOffset", "getHotkey", "setActive", "setAddress", "setDescription", "setValue",
];

/// Snapshot of one scroll/address-list entry, handed to Lua through the
/// [`EntryBridge`]. The application computes these from its own entry store.
#[derive(Debug, Clone, Default)]
pub struct EntrySnapshot {
  pub id: u64,
  pub description: String,
  pub address: Option<String>,
  pub value: Option<String>,
  /// `common::VType` as `u32`.
  pub typ: u32,
  pub script: String,
  pub lang: u32,
  pub enabled: bool,
  pub selected: bool,
  pub offsets: Vec<u64>,
  /// Hotkey key-strings, e.g. `"Ctrl+F1"`.
  pub hotkeys: Vec<String>,
}

/// Application-side bridge the engine uses to interact with the scroll list.
///
/// Implemented by Muramasa over `SCROLL_ENTRIES` + the ACTION_CHANNEL/persist
/// funnel. Lua never mutates scroll state directly — every change funnels
/// through [`EntryBridge::action`] / [`EntryBridge::set_attr`] so persistence
/// and UI refresh stay on the main thread.
pub trait EntryBridge: Send + Sync {
  fn snapshot(&self) -> Vec<EntrySnapshot>;
  fn by_id(&self, id: u64) -> Option<EntrySnapshot>;
  fn by_description(&self, desc: &str) -> Option<u64>;
  /// Dispatch an action for an entry: `"toggle"`, `"flag"`, `"enable"`,
  /// `"disable"` (mirrors the ACTION_CHANNEL action strings).
  fn action(&self, id: u64, action: &str);
  /// Write an entry attribute: `"description"`, `"address"`, `"value"`,
  /// `"script"` (app applies + persists on the main thread).
  fn set_attr(&self, id: u64, key: &str, value: String);
  /// Push a line to the application-side Lua console (debug log window).
  fn output(&self, text: String);
}

/// Reply for a [`Job::Run`] — the display text + success flag.
#[derive(Debug, Clone)]
pub struct RunReply {
  pub text: String,
  pub ok: bool,
}

impl RunReply {
  pub fn ok(buffer: String) -> Self { Self { text: if buffer.is_empty() { "Script finished.".to_string() } else { buffer }, ok: true } }
  pub fn err(buffer: String, err: String) -> Self {
    let text = if buffer.is_empty() { format!("Error: {err}") } else { format!("{buffer}Error: {err}") };
    Self { text, ok: false }
  }
}
