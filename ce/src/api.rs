//! CE-faithful Lua API surface, registered into the single shared interpreter.
//!
//! Every function here runs on the engine thread. Side effects that must reach
//! the GUI (prints, timer scheduling, scroll-list mutations) go through
//! channels/bridges — never through synchronous UI calls.

use std::sync::Arc;

use mlua::{Lua, MultiValue, Value, Variadic};
use script::{Host, HostApi as _};

use crate::address;
use crate::engine::{lua_sleep, RunCtx};

pub(crate) fn err<S: Into<String>>(s: S) -> mlua::Error { mlua::Error::RuntimeError(s.into()) }

fn host_of(ctx: &RunCtx) -> Result<Arc<Host>, mlua::Error> { ctx.host().ok_or_else(|| err("no process attached")) }

/// Map a hardware-breakpoint condition name from a script onto the enum.
fn hw_cond_from_name(s: &str) -> dbg::HwCondition {
  match s.to_lowercase().replace(['_', '-', ' '], "").as_str() {
    "execute" | "exec" | "x" => dbg::HwCondition::Execute,
    "read" | "r" => dbg::HwCondition::Read,
    "executecount" | "xcount" => dbg::HwCondition::ExecuteCount,
    "writecount" | "wcount" => dbg::HwCondition::WriteCount,
    "readcount" | "rcount" => dbg::HwCondition::ReadCount,
    _ => dbg::HwCondition::Write,
  }
}

/// A short, stable event name for the steppers, so a script can branch on what
/// a step actually did (`"breakpoint"` vs `"step"` vs `"exited"`).
fn debug_event_name(ev: &dbg::DebugEvent) -> &'static str {
  match ev {
    dbg::DebugEvent::BreakpointHit { .. } => "breakpoint",
    dbg::DebugEvent::HwBreakpointHit { .. } => "hardware",
    dbg::DebugEvent::WatchpointHit { .. } => "watchpoint",
    dbg::DebugEvent::HardwareWatchpointAdopted { .. } => "watchpoint_recovered",
    dbg::DebugEvent::ConditionFailed { .. } => "condition_failed",
    dbg::DebugEvent::ProcessExited { .. } => "exited",
    dbg::DebugEvent::ProcessSignaled { .. } => "signaled",
    dbg::DebugEvent::ProcessStopped { .. } => "stopped",
    dbg::DebugEvent::StepComplete => "step",
    dbg::DebugEvent::Paused => "paused",
  }
}

/// Convert a Lua address argument (number or string) to a `u64`.
fn to_addr(lua: &Lua, ctx: &RunCtx, v: Value) -> Result<u64, mlua::Error> {
  match v {
    Value::Integer(i) => Ok(i as u64),
    Value::Number(f) if f >= 0.0 => Ok(f as u64),
    Value::String(s) => address::resolve(lua, ctx, &s.to_string_lossy()).map_err(|e| err(e)),
    _ => Err(err("invalid address argument")),
  }
}

pub(crate) fn to_u64_arg(v: &Value) -> Result<u64, mlua::Error> {
  match v {
    Value::Integer(i) if *i >= 0 => Ok(*i as u64),
    Value::Number(f) if *f >= 0.0 => Ok(*f as u64),
    Value::String(s) => s
      .to_string_lossy()
      .trim()
      .parse()
      .map_err(|_| err("invalid number")),
    _ => Err(err("invalid number argument")),
  }
}

pub(crate) fn to_i64_arg(v: &Value) -> Result<i64, mlua::Error> {
  match v {
    Value::Integer(i) => Ok(*i),
    Value::Number(f) => Ok(*f as i64),
    Value::String(s) => s
      .to_string_lossy()
      .trim()
      .parse()
      .map_err(|_| err("invalid number")),
    _ => Err(err("invalid number argument")),
  }
}

pub(crate) fn to_bool_arg(v: &Value) -> Result<bool, mlua::Error> {
  match v {
    Value::Boolean(b) => Ok(*b),
    _ => Err(err("expected boolean")),
  }
}

pub(crate) fn to_str_arg(v: &Value) -> Result<String, mlua::Error> {
  match v {
    Value::String(s) => Ok(s.to_string_lossy()),
    Value::Integer(i) => Ok(i.to_string()),
    Value::Number(f) => Ok(f.to_string()),
    _ => Err(err("expected string")),
  }
}

/// Lua table-key → owned `String` (for metatable `__index`/`__newindex`).
pub(crate) fn value_key(v: &Value) -> String {
  match v {
    Value::String(s) => s.to_string_lossy(),
    Value::Integer(i) => i.to_string(),
    Value::Number(f) => f.to_string(),
    _ => String::new(),
  }
}

/// Rough `LuaValueToDescription` equivalent for `print`.
fn display_value(lua: &Lua, v: &Value, depth: u32) -> String {
  match v {
    Value::Nil => "nil".into(),
    Value::Boolean(b) => b.to_string(),
    Value::Integer(i) => i.to_string(),
    Value::Number(f) => {
      if f.fract() == 0.0 && f.abs() < 9_007_199_254_740_992.0 {
        format!("{}", *f as i64)
      } else {
        format!("{f}")
      }
    }
    Value::String(s) => s.to_string_lossy(),
    Value::Function(_) => "function".into(),
    Value::Table(t) => {
      if depth >= 3 {
        return "table".to_string();
      }
      let mut parts = Vec::new();
      let len = t.raw_len();
      for i in 1..=len.min(20) {
        if let Ok(v) = t.raw_get::<Value>(i as i64) {
          parts.push(display_value(lua, &v, depth + 1));
        }
      }
      if parts.is_empty() { "table".to_string() } else { format!("{}", parts.join(", ")) }
    }
    other => format!("{other:?}"),
  }
}

/// CE value-type number ⇄ `common::VType` (`u32`).
///
/// CE numbering: 0=Byte 1=2Bytes 2=4Bytes 3=8Bytes 4=Single 5=Double
/// 6=String 7=Binary 8=All 9=Byte[] 10=AutoAssemble.
pub(crate) fn vtype_to_ce(vt: u32) -> i64 {
  match vt {
    0 | 1 | 2 | 3 => vt as i64,
    5 => 4,  // Float32 → Single
    6 => 5,  // Float64 → Double
    8 => 6,  // Str → String
    7 => 9,  // ByteArray → Byte[]
    9 => 10, // Script → AutoAssemble
    4 => 2,  // Bit128: no CE equivalent — surface as 4 Bytes
    _ => 0,
  }
}

#[allow(dead_code)] // used when Lua sets a memory record's value type
fn ce_to_vtype(n: i64) -> common::VType {
  use common::VType;
  match n {
    0 => VType::Bit8,
    1 => VType::Bit16,
    2 => VType::Bit32,
    3 => VType::Bit64,
    4 => VType::Float32,
    5 => VType::Float64,
    6 => VType::Str,
    9 => VType::ByteArray,
    10 => VType::Script,
    8 => VType::Bit32,
    _ => VType::None,
  }
}

// ──────────────────────────────────────────────────────────────────────────

/// Register every CE Lua global into `lua`.
pub fn install(lua: &Lua, ctx: &Arc<RunCtx>) -> Result<(), mlua::Error> {
  let g = lua.globals();

  lua.load("_ce_timers = {}; math.round = function(x) return x % 1 >= 0.5 and math.ceil(x) or math.floor(x) end")
    .exec()?;

  // ── memory reads ──────────────────────────────────────────────────────

  {
    g.set(
      "readByte",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, addr: Value| {
        let host = host_of(&c)?;
        let a = to_addr(lua, &c, addr)?;
        match host.read_u8(a as usize) {
          Ok(v) => Ok(Value::Integer(v as i64)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
    g.set(
      "readShortInteger",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, addr: Value| {
        let host = host_of(&c)?;
        let a = to_addr(lua, &c, addr)?;
        match host.read_u8(a as usize) {
          Ok(v) => Ok(Value::Integer(v as i64)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
    g.set(
      "readSmallInteger",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, addr: Value| {
        let host = host_of(&c)?;
        let a = to_addr(lua, &c, addr)?;
        match host.read_u16(a as usize) {
          Ok(v) => Ok(Value::Integer((v as i16) as i64)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
    g.set(
      "readInteger",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, addr: Value| {
        let host = host_of(&c)?;
        let a = to_addr(lua, &c, addr)?;
        match host.read_u32(a as usize) {
          Ok(v) => Ok(Value::Integer((v as i32) as i64)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
    g.set(
      "readQword",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, addr: Value| {
        let host = host_of(&c)?;
        let a = to_addr(lua, &c, addr)?;
        match host.read_u64(a as usize) {
          Ok(v) => Ok(Value::Integer(v as i64)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
    g.set(
      "readPointer",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, addr: Value| {
        let host = host_of(&c)?;
        let a = to_addr(lua, &c, addr)?;
        match host.read_ptr(a as usize) {
          Ok(v) => Ok(Value::Integer(v as i64)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
    g.set(
      "readFloat",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, addr: Value| {
        let host = host_of(&c)?;
        let a = to_addr(lua, &c, addr)?;
        match host.read_f32(a as usize) {
          Ok(v) => Ok(Value::Number(v as f64)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
    g.set(
      "readDouble",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, addr: Value| {
        let host = host_of(&c)?;
        let a = to_addr(lua, &c, addr)?;
        match host.read_f64(a as usize) {
          Ok(v) => Ok(Value::Number(v)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
    g.set(
      "readString",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        let maxsize = match it.next() {
          Some(v) => (to_i64_arg(&v)? as usize).min(1 << 20),
          None => 50,
        };
        let wide = match it.next() {
          Some(v) => to_bool_arg(&v)?,
          None => false,
        };
        if wide {
          let mut out: Vec<u16> = Vec::new();
          for i in 0..maxsize / 2 {
            match host.read_u16(a as usize + i * 2) {
              Ok(0) => break,
              Ok(ch) => out.push(ch),
              Err(_) => break,
            }
          }
          if out.is_empty() {
            return Ok(Value::Nil);
          }
          match String::from_utf16(&out) {
            Ok(s) => Ok(Value::String(lua.create_string(s.as_bytes())?)),
            Err(_) => Ok(Value::Nil),
          }
        } else {
          let mut out: Vec<u8> = Vec::new();
          for i in 0..maxsize {
            match host.read_u8(a as usize + i) {
              Ok(0) => break,
              Ok(b) => out.push(b),
              Err(_) => break,
            }
          }
          if out.is_empty() {
            return Ok(Value::Nil);
          }
          Ok(Value::String(lua.create_string(&out)?))
        }
      } })?,
    )?;
    g.set(
      "readBytes",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        let count = match it.next() {
          Some(v) => (to_i64_arg(&v)? as usize).min(16 << 20),
          None => 1,
        };
        let as_table = match it.next() {
          Some(v) => to_bool_arg(&v)?,
          None => false,
        };
        let bytes = match host.read_bytes(a as usize, count) {
          Ok(b) => b,
          Err(_) => return Ok(MultiValue::new()),
        };
        if as_table {
          let t = lua.create_table()?;
          for (i, b) in bytes.iter().enumerate() {
            t.raw_set(i as i64 + 1, *b as i64)?;
          }
          Ok(MultiValue::from_vec(vec![Value::Table(t)]))
        } else {
          Ok(MultiValue::from_vec(bytes.iter().map(|b| Value::Integer(*b as i64)).collect()))
        }
      } })?,
    )?;
  }

  // ── memory writes ─────────────────────────────────────────────────────

  {
    let set_bw = |lua: &Lua, name: &str| -> Result<(), mlua::Error> {
      g.set(
        name,
        lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
          let host = host_of(&c)?;
          let mut it = args.into_iter();
          let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
          let n = to_i64_arg(&it.next().unwrap_or(Value::Nil))? as u64;
          if host.write_u8(a as usize, n as u8).is_err() {
            return Ok(Value::Nil);
          }
          Ok(Value::Nil)
        } })?,
      )?;
      Ok(())
    };
    set_bw(lua, "writeByte")?;
    set_bw(lua, "writeShortInteger")?;

    let set_w = |lua: &Lua, name: &str, size: u32| -> Result<(), mlua::Error> {
      g.set(
        name,
        lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
          let host = host_of(&c)?;
          let mut it = args.into_iter();
          let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
          let n = to_i64_arg(&it.next().unwrap_or(Value::Nil))?;
          let r = match size {
            2 => host.write_u16(a as usize, n as u16),
            4 => host.write_u32(a as usize, n as u32),
            8 => host.write_u64(a as usize, n as u64),
            _ => unreachable!(),
          };
          if r.is_err() {
            return Ok(Value::Nil);
          }
          Ok(Value::Nil)
        } })?,
      )?;
      Ok(())
    };
    set_w(lua, "writeSmallInteger", 2)?;
    set_w(lua, "writeInteger", 4)?;
    set_w(lua, "writeQword", 8)?;

    g.set(
      "writePointer",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        let n = to_i64_arg(&it.next().unwrap_or(Value::Nil))?;
        if host.write_ptr(a as usize, n as usize).is_err() {
          return Ok(Value::Nil);
        }
        Ok(Value::Nil)
      } })?,
    )?;

    g.set(
      "writeFloat",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        let f: f64 = match it.next() {
          Some(Value::Number(n)) => n,
          _ => return Err(err("writeFloat: expected number")),
        };
        if host.write_f32(a as usize, f as f32).is_err() {
          return Ok(Value::Nil);
        }
        Ok(Value::Nil)
      } })?,
    )?;

    g.set(
      "writeDouble",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        let f: f64 = match it.next() {
          Some(Value::Number(n)) => n,
          _ => return Err(err("writeDouble: expected number")),
        };
        if host.write_f64(a as usize, f).is_err() {
          return Ok(Value::Nil);
        }
        Ok(Value::Nil)
      } })?,
    )?;

    g.set(
      "writeString",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        let s = to_str_arg(&it.next().unwrap_or(Value::Nil))?;
        let wide = match it.next() {
          Some(v) => to_bool_arg(&v)?,
          None => false,
        };
        let bytes: Vec<u8> = if wide {
          s.encode_utf16().flat_map(|ch| ch.to_le_bytes()).collect()
        } else {
          s.as_bytes().to_vec()
        };
        let _ = host.write_bytes(a as usize, &bytes);
        Ok(Value::Nil)
      } })?,
    )?;

    g.set(
      "writeBytes",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        let mut bytes: Vec<u8> = Vec::new();
        for v in it {
          match v {
            Value::Table(t) => {
              for i in 1..=t.raw_len() {
                if let Ok(n) = t.raw_get::<i64>(i as i64) {
                  bytes.push(n as u8);
                }
              }
            }
            other => bytes.push(to_i64_arg(&other)? as u8),
          }
        }
        let written = match host.write_bytes(a as usize, &bytes) {
          Ok(()) => bytes.len(),
          Err(_) => 0,
        };
        Ok(Value::Integer(written as i64))
      } })?,
    )?;
  }

  // ── address / process / modules ───────────────────────────────────────

  {
    g.set(
      "getAddress",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, v: Value| match v {
        Value::Integer(i) => Ok(Value::Integer(i)),
        Value::Number(f) => Ok(Value::Integer(f as i64)),
        Value::String(s) => match address::resolve(lua, &c, &s.to_string_lossy()) {
          Ok(a) => Ok(Value::Integer(a as i64)),
          Err(e) => Err(err(e)),
        },
        _ => Err(err("getAddress: expected string or number")),
      } })?,
    )?;
    g.set(
      "getOpenedProcessID",
      lua.create_function({ let c = Arc::clone(ctx); move |_, ()| match c.host() {
        Some(h) => Ok(Value::Integer(h.process().pid() as i64)),
        None => Ok(Value::Nil),
      } })?,
    )?;
    g.set(
      "getModuleSize",
      lua.create_function({ let c = Arc::clone(ctx); move |_, name: String| match c.host().and_then(|h| h.module_by_name(&name)) {
        Some(m) => Ok(Value::Integer(m.size as i64)),
        None => Ok(Value::Nil),
      } })?,
    )?;
    g.set(
      "targetIs64Bit",
      lua.create_function({ let c = Arc::clone(ctx); move |_, ()| {
        let bit = c.host().and_then(|h| dbg::process_bitness(&h.process()).ok()).unwrap_or(0);
        Ok(bit == 64)
      } })?,
    )?;
    g.set("cheatEngineIs64Bit", lua.create_function(|_, ()| Ok(std::mem::size_of::<usize>() == 8))?)?;
  }

  // ── allocation ────────────────────────────────────────────────────────

  {
    g.set(
      "allocateMemory",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let size = to_u64_arg(&it.next().unwrap_or(Value::Nil))? as usize;
        let base = match it.next() {
          Some(Value::Nil) | None => None,
          Some(v) => Some(to_u64_arg(&v)?),
        };
        // 3rd positional arg is CE's protection string ("rwx") — accepted, ignored.
        let result = match base {
          Some(b) => host.allocate_near(size, b),
          None => host.allocate(size),
        };
        match result {
          Ok(a) => Ok(Value::Integer(a as i64)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
    g.set(
      "deAlloc",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        let size = match it.next() {
          Some(v) => to_u64_arg(&v)? as usize,
          None => 1,
        };
        Ok(Value::Boolean(host.deallocate(a, size).is_ok()))
      } })?,
    )?;
  }

  // ── scanning ──────────────────────────────────────────────────────────

  {
    g.set(
      "AOBScan",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let pattern = to_str_arg(&it.next().unwrap_or(Value::Nil))?;
        let _start = it.next(); // range params accepted and unused in v1 (whole-memory scan)
        let _stop = it.next();
        let _prot = it.next();
        match host.scan_aob(&pattern) {
          Ok(addrs) => {
            let t = lua.create_table()?;
            for (i, a) in addrs.into_iter().enumerate() {
              t.raw_set(i as i64 + 1, a as i64)?;
            }
            Ok(Value::Table(t))
          }
          Err(_) => Ok(Value::Table(lua.create_table()?)),
        }
      } })?,
    )?;
    g.set(
      "AOBScanUnique",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let pattern = to_str_arg(&it.next().unwrap_or(Value::Nil))?;
        match host.scan_aob(&pattern) {
          Ok(addrs) => match addrs.into_iter().next() {
            Some(a) => Ok(Value::Integer(a as i64)),
            None => Ok(Value::Nil),
          },
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
    g.set(
      "AOBScanModuleUnique",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let module = to_str_arg(&it.next().unwrap_or(Value::Nil))?;
        let pattern = to_str_arg(&it.next().unwrap_or(Value::Nil))?;
        // CE's `AOBScanModuleUnique`: the first AOB match inside one module,
        // nil when the module is unknown or nothing matches. The signature the
        // shipped templates pass is `xx`-wildcarded and space-less, which the
        // pattern parser accepts (whitespace is stripped, `x` is a wildcard).
        let found = match host.module_by_name(&module) {
          Some(m) => host.scan_aob_range(&pattern, m.address, m.address + m.size),
          None => Ok(vec![]),
        };
        match found {
          Ok(addrs) => match addrs.into_iter().next() {
            Some(a) => Ok(Value::Integer(a as i64)),
            None => Ok(Value::Nil),
          },
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;
  }

  // ── print / sleep ─────────────────────────────────────────────────────

  {
    g.set(
      "print",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let line: Vec<String> = args.into_iter().map(|v| display_value(lua, &v, 0)).collect();
        c.print(&line.join(" "));
        Ok(())
      } })?,
    )?;
    g.set(
      "sleep",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, ms: Value| {
        let ms = to_i64_arg(&ms)?;
        if ms < 0 {
          return Err(err("sleep: negative delay"));
        }
        lua_sleep(lua, &c, ms as u64);
        Ok(())
      } })?,
    )?;
  }

  // ── memory writes (CE-faithful) ───────────────────────────────────────
  //
  // `writeInteger`, `writeQword`, `writeByte`, ... were listed by the editor
  // but never actually registered, so a template that used them stopped at run
  // time with "attempt to call a nil value".  These complete the read/write
  // pair; the widths mirror the reads above (`readShortInteger` reads a byte,
  // so its writer does too).

  {
    macro_rules! ce_write_int {
      ($name:literal, $method:ident, $t:ty) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
            let host = host_of(&c)?;
            let mut it = args.into_iter();
            let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
            let v = to_i64_arg(&it.next().unwrap_or(Value::Nil))?;
            Ok(host.$method(a as usize, v as $t).is_ok())
          } })?,
        )?;
      };
    }
    ce_write_int!("writeByte", write_u8, u8);
    ce_write_int!("writeShortInteger", write_u8, u8);
    ce_write_int!("writeSmallInteger", write_u16, u16);
    ce_write_int!("writeInteger", write_u32, u32);
    ce_write_int!("writeQword", write_u64, u64);
  }

  // ── process control ───────────────────────────────────────────────────

  {
    g.set(
      "openProcess",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, pid: Value| {
        let host = host_of(&c)?;
        host.set_process(common::Process::Unix(to_i64_arg(&pid)? as i32));
        Ok(true)
      } })?,
    )?;
    g.set(
      "processIs64Bit",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, ()| {
        let host = host_of(&c)?;
        Ok(dbg::process_bitness(&host.process()).map(|b| b == 64).unwrap_or(false))
      } })?,
    )?;
  }

  // ── debugger control ──────────────────────────────────────────────────

  {
    macro_rules! ce_flag {
      ($name:literal, $method:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |_lua, ()| {
            let host = host_of(&c)?;
            Ok(host.$method().is_ok())
          } })?,
        )?;
      };
    }
    ce_flag!("pause", pause);
    ce_flag!("resume", resume);
    ce_flag!("terminate", terminate);

    macro_rules! ce_step {
      ($name:literal, $method:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |lua, ()| {
            let host = host_of(&c)?;
            match host.$method() {
              Ok(ev) => Ok(Value::String(lua.create_string(debug_event_name(&ev))?)),
              Err(_) => Ok(Value::Nil),
            }
          } })?,
        )?;
      };
    }
    ce_step!("stepIn", step_in);
    ce_step!("stepOver", step_over);
    ce_step!("stepOut", step_out);
  }

  // ── registers ─────────────────────────────────────────────────────────

  {
    g.set(
      "getRegisters",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, ()| {
        let host = host_of(&c)?;
        match host.registers() {
          Ok(r) => {
            let t = lua.create_table()?;
            for (k, v) in [
              ("rax", r.rax), ("rbx", r.rbx), ("rcx", r.rcx), ("rdx", r.rdx),
              ("rsi", r.rsi), ("rdi", r.rdi), ("rbp", r.rbp), ("rsp", r.rsp),
              ("r8", r.r8), ("r9", r.r9), ("r10", r.r10), ("r11", r.r11),
              ("r12", r.r12), ("r13", r.r13), ("r14", r.r14), ("r15", r.r15),
              ("rip", r.rip), ("eflags", r.eflags),
            ] {
              t.set(k, v as i64)?;
            }
            Ok(Value::Table(t))
          }
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;

    macro_rules! ce_reg {
      ($name:literal, $field:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |_lua, ()| {
            let host = host_of(&c)?;
            Ok(host.registers().map(|r| Value::Integer(r.$field as i64)).unwrap_or(Value::Nil))
          } })?,
        )?;
      };
    }
    ce_reg!("getRAX", rax); ce_reg!("getRBX", rbx); ce_reg!("getRCX", rcx); ce_reg!("getRDX", rdx);
    ce_reg!("getRSI", rsi); ce_reg!("getRDI", rdi); ce_reg!("getRBP", rbp); ce_reg!("getRSP", rsp);
    ce_reg!("getR8", r8); ce_reg!("getR9", r9); ce_reg!("getR10", r10); ce_reg!("getR11", r11);
    ce_reg!("getR12", r12); ce_reg!("getR13", r13); ce_reg!("getR14", r14); ce_reg!("getR15", r15);
    ce_reg!("getRIP", rip); ce_reg!("getEFLAGS", eflags);

    g.set(
      "setRegister",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let name = to_str_arg(&it.next().unwrap_or(Value::Nil))?;
        let val = to_i64_arg(&it.next().unwrap_or(Value::Nil))? as u64;
        let mut regs = match host.registers() { Ok(r) => r, Err(_) => return Ok(false) };
        match name.to_lowercase().as_str() {
          "rax" => regs.rax = val, "rbx" => regs.rbx = val, "rcx" => regs.rcx = val,
          "rdx" => regs.rdx = val, "rsi" => regs.rsi = val, "rdi" => regs.rdi = val,
          "rbp" => regs.rbp = val, "rsp" => regs.rsp = val, "rip" => regs.rip = val,
          "eflags" => regs.eflags = val, "r8" => regs.r8 = val, "r9" => regs.r9 = val,
          "r10" => regs.r10 = val, "r11" => regs.r11 = val, "r12" => regs.r12 = val,
          "r13" => regs.r13 = val, "r14" => regs.r14 = val, "r15" => regs.r15 = val,
          _ => return Ok(false),
        }
        Ok(host.set_registers(&regs).is_ok())
      } })?,
    )?;

    g.set(
      "setRIP",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, addr: Value| {
        let host = host_of(&c)?;
        let a = to_addr(lua, &c, addr)?;
        Ok(host.set_rip(a).is_ok())
      } })?,
    )?;
  }

  // ── breakpoints ───────────────────────────────────────────────────────

  {
    g.set(
      "setBreakpoint",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, addr: Value| {
        let host = host_of(&c)?;
        let a = to_addr(lua, &c, addr)?;
        match host.place_bp(a as usize) {
          Ok(id) => Ok(Value::Integer(id as i64)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;

    g.set(
      "setHardwareBreakpoint",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        let size = match it.next() { Some(v) => to_i64_arg(&v)? as u8, None => 1 };
        let cond = match it.next() { Some(v) => hw_cond_from_name(&to_str_arg(&v)?), None => dbg::HwCondition::Write };
        match host.place_hw_bp(a as usize, size, cond) {
          Ok(id) => Ok(Value::Integer(id as i64)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;

    macro_rules! ce_bp_flag {
      ($name:literal, $method:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |_lua, id: Value| {
            let host = host_of(&c)?;
            Ok(host.$method(to_i64_arg(&id)? as u64).is_ok())
          } })?,
        )?;
      };
    }
    ce_bp_flag!("removeBreakpoint", remove_bp);
    ce_bp_flag!("enableBreakpoint", enable_bp);
    ce_bp_flag!("disableBreakpoint", disable_bp);
  }

  // ── modules, regions, disassembly ─────────────────────────────────────

  {
    g.set(
      "getModuleList",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, ()| {
        let host = host_of(&c)?;
        let mods = match host.modules() { Ok(m) => m, Err(_) => return Ok(Value::Table(lua.create_table()?)) };
        let t = lua.create_table()?;
        for (i, m) in mods.into_iter().enumerate() {
          let row = lua.create_table()?;
          row.set("name", m.name)?;
          row.set("address", m.address as i64)?;
          row.set("size", m.size as i64)?;
          t.set(i + 1, row)?;
        }
        Ok(Value::Table(t))
      } })?,
    )?;

    g.set(
      "getMemoryRegions",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, ()| {
        let host = host_of(&c)?;
        let regs = match host.maps() { Ok(m) => m, Err(_) => return Ok(Value::Table(lua.create_table()?)) };
        let t = lua.create_table()?;
        for (i, r) in regs.into_iter().enumerate() {
          let row = lua.create_table()?;
          row.set("start", r.start as i64)?;
          row.set("end", r.end as i64)?;
          row.set("perms", r.perms)?;
          row.set("offset", r.offset as i64)?;
          row.set("pathname", r.pathname.unwrap_or_default())?;
          t.set(i + 1, row)?;
        }
        Ok(Value::Table(t))
      } })?,
    )?;

    g.set(
      "disassemble",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        let count = match it.next() { Some(v) => to_i64_arg(&v)? as usize, None => 10 };
        let instrs = match host.disassemble(a, count) { Ok(i) => i, Err(_) => return Ok(Value::Table(lua.create_table()?)) };
        let t = lua.create_table()?;
        for (i, ins) in instrs.into_iter().enumerate() {
          let row = lua.create_table()?;
          row.set("address", ins.address as i64)?;
          row.set("text", ins.formatted())?;
          row.set("bytes", lua.create_string(&ins.bytes)?)?;
          t.set(i + 1, row)?;
        }
        Ok(Value::Table(t))
      } })?,
    )?;

    g.set(
      "assemble",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let code = to_str_arg(&it.next().unwrap_or(Value::Nil))?;
        let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
        match host.assemble(&code, a) {
          Ok(bytes) => Ok(Value::String(lua.create_string(&bytes)?)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;

    g.set(
      "refreshMaps",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, ms: Value| {
        let host = host_of(&c)?;
        let ms = to_i64_arg(&ms).unwrap_or(1000).max(0) as u64;
        Ok(host.refresh_maps(std::time::Duration::from_millis(ms)).is_ok())
      } })?,
    )?;
  }

  // ── symbols ───────────────────────────────────────────────────────────

  {
    macro_rules! sym_void {
      ($name:literal, $method:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |_lua, args: Variadic<Value>| {
            let host = host_of(&c)?;
            let mut it = args.into_iter();
            let name = to_str_arg(&it.next().unwrap_or(Value::Nil))?;
            let addr = to_i64_arg(&it.next().unwrap_or(Value::Nil))? as u64;
            host.$method(&name, addr);
            Ok(())
          } })?,
        )?;
      };
    }
    sym_void!("registerSymbol", set_symbol);
    sym_void!("setUserSymbol", set_user_symbol);
    sym_void!("setNativeSymbol", set_native_symbol);

    macro_rules! sym_remove {
      ($name:literal, $method:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |_lua, name: Value| {
            let host = host_of(&c)?;
            host.$method(&to_str_arg(&name)?);
            Ok(())
          } })?,
        )?;
      };
    }
    sym_remove!("unregisterSymbol", remove_symbol);
    sym_remove!("removeUserSymbol", remove_user_symbol);

    g.set(
      "getSymbolAddress",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, name: Value| {
        let host = host_of(&c)?;
        Ok(host.get_symbol(&to_str_arg(&name)?).map(|a| Value::Integer(a as i64)).unwrap_or(Value::Nil))
      } })?,
    )?;

    g.set(
      "getUserSymbol",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, name: Value| {
        let host = host_of(&c)?;
        Ok(host.get_user_symbol(&to_str_arg(&name)?).map(|a| Value::Integer(a as i64)).unwrap_or(Value::Nil))
      } })?,
    )?;

    macro_rules! sym_list {
      ($name:literal, $method:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |lua, ()| {
            let host = host_of(&c)?;
            let list = host.$method();
            let t = lua.create_table()?;
            for (i, (name, addr)) in list.into_iter().enumerate() {
              let row = lua.create_table()?;
              row.set("name", name)?;
              row.set("address", addr as i64)?;
              t.set(i + 1, row)?;
            }
            Ok(Value::Table(t))
          } })?,
        )?;
      };
    }
    sym_list!("getSymbolList", symbols);
    sym_list!("getUserSymbolList", user_symbols);
    sym_list!("getNativeSymbolList", native_symbols);
  }

  // ── allocations ───────────────────────────────────────────────────────

  {
    g.set(
      "getAllocations",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, ()| {
        let host = host_of(&c)?;
        let list = match host.allocations() { Ok(a) => a, Err(_) => return Ok(Value::Table(lua.create_table()?)) };
        let t = lua.create_table()?;
        for (i, (addr, size)) in list.into_iter().enumerate() {
          let row = lua.create_table()?;
          row.set("address", addr as i64)?;
          row.set("size", size as i64)?;
          t.set(i + 1, row)?;
        }
        Ok(Value::Table(t))
      } })?,
    )?;

    g.set(
      "freeAllocation",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, idx: Value| {
        let host = host_of(&c)?;
        Ok(host.free_allocation(to_i64_arg(&idx)? as usize).is_ok())
      } })?,
    )?;

    g.set(
      "freeAllAllocations",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, ()| {
        let host = host_of(&c)?;
        Ok(host.free_allocations().is_ok())
      } })?,
    )?;

    g.set(
      "allocateNear",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let size = to_i64_arg(&it.next().unwrap_or(Value::Nil))? as usize;
        let target = to_i64_arg(&it.next().unwrap_or(Value::Nil))? as u64;
        Ok(host.allocate_near(size, target).map(|a| Value::Integer(a as i64)).unwrap_or(Value::Nil))
      } })?,
    )?;
  }

  // ── hooks ─────────────────────────────────────────────────────────────

  {
    macro_rules! ce_hook_place {
      ($name:literal, $typ:expr) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
            let host = host_of(&c)?;
            let mut it = args.into_iter();
            let name = to_str_arg(&it.next().unwrap_or(Value::Nil))?;
            let a = to_addr(lua, &c, it.next().unwrap_or(Value::Nil))?;
            let asm = to_str_arg(&it.next().unwrap_or(Value::Nil))?;
            Ok(host.place_hook(dbg::HookInfo {
              name,
              address: a as usize,
              typ: $typ,
              assembly: asm,
              org_bytes: Vec::new(),
              jmp_size: 0,
              jumping_address: 0,
              trampoline_size: 0,
              enabled: true,
            }).is_ok())
          } })?,
        )?;
      };
    }
    ce_hook_place!("placeHookPatch", dbg::HookType::Patch);
    ce_hook_place!("placeHookDetour", dbg::HookType::Detour);

    g.set(
      "getHookList",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, ()| {
        let host = host_of(&c)?;
        let list = match host.hooks() { Ok(h) => h, Err(_) => return Ok(Value::Table(lua.create_table()?)) };
        let t = lua.create_table()?;
        for (i, hk) in list.into_iter().enumerate() {
          let row = lua.create_table()?;
          row.set("name", hk.name)?;
          row.set("address", hk.address as i64)?;
          row.set("assembly", hk.assembly)?;
          row.set("enabled", hk.enabled)?;
          t.set(i + 1, row)?;
        }
        Ok(Value::Table(t))
      } })?,
    )?;

    macro_rules! ce_hook_lookup {
      ($name:literal, $method:ident, $variant:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |_lua, v: Value| {
            let host = host_of(&c)?;
            Ok(host.$method(dbg::HookLookup::$variant(to_i64_arg(&v)? as usize)).is_ok())
          } })?,
        )?;
      };
    }
    ce_hook_lookup!("removeHookByAddress", remove_hook, Address);
    ce_hook_lookup!("removeHookByIndex", remove_hook, Index);
    ce_hook_lookup!("enableHookByAddress", enable_hook, Address);
    ce_hook_lookup!("disableHookByAddress", disable_hook, Address);

    macro_rules! ce_hook_name {
      ($name:literal, $method:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |_lua, name: Value| {
            let host = host_of(&c)?;
            Ok(host.$method(dbg::HookLookup::Name(to_str_arg(&name)?)).is_ok())
          } })?,
        )?;
      };
    }
    ce_hook_name!("removeHookByName", remove_hook);
    ce_hook_name!("enableHook", enable_hook);
    ce_hook_name!("disableHook", disable_hook);
  }

  // ── signatures / file identity ────────────────────────────────────────

  {
    g.set(
      "autoSignature",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let a = to_i64_arg(&it.next().unwrap_or(Value::Nil))? as u64;
        let len = to_i64_arg(&it.next().unwrap_or(Value::Nil))? as usize;
        match host.auto_signature(a, len) {
          Ok(sig) => Ok(Value::String(lua.create_string(host.format_signature(&sig, common::SigWildcard::Question))?)),
          Err(_) => Ok(Value::Nil),
        }
      } })?,
    )?;

    g.set(
      "getFileId",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, path: Value| {
        let host = host_of(&c)?;
        match host.file_id(&to_str_arg(&path)?) {
          Some(id) => Ok(Value::String(lua.create_string(&id)?)),
          None => Ok(Value::Nil),
        }
      } })?,
    )?;
  }

  // ── overlay ───────────────────────────────────────────────────────────

  {
    g.set(
      "overlayIsShown",
      lua.create_function({ let c = Arc::clone(ctx); move |_lua, ()| {
        let host = host_of(&c)?;
        Ok(host.overlay_is_shown())
      } })?,
    )?;

    macro_rules! ce_overlay_flag {
      ($name:literal, $method:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |_lua, ()| {
            let host = host_of(&c)?;
            Ok(host.$method().is_ok())
          } })?,
        )?;
      };
    }
    ce_overlay_flag!("overlayShow", overlay_show);
    ce_overlay_flag!("overlayHide", overlay_hide);
    ce_overlay_flag!("overlayClearInjection", overlay_clear_injection);

    macro_rules! ce_overlay_int {
      ($name:literal, $method:ident) => {
        g.set(
          $name,
          lua.create_function({ let c = Arc::clone(ctx); move |_lua, ()| {
            let host = host_of(&c)?;
            Ok(host.$method() as i64)
          } })?,
        )?;
      };
    }
    ce_overlay_int!("overlayFrames", overlay_frames);
    ce_overlay_int!("overlayRows", overlay_rows);

    g.set(
      "overlayReadInjection",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, ()| {
        let host = host_of(&c)?;
        match host.overlay_read_injection() {
          Ok(Some(rec)) => {
            let t = lua.create_table()?;
            t.set("magic", rec.magic as i64)?;
            t.set("backend", rec.backend as i64)?;
            t.set("is_64", rec.is_64 as i64)?;
            t.set("patched_count", rec.patched_count as i64)?;
            t.set("inline_count", rec.inline_count as i64)?;
            t.set("complete", rec.complete as i64)?;
            t.set("base", (((rec.base_addr_hi as u64) << 32) | rec.base_addr_lo as u64) as i64)?;
            t.set("end", (((rec.end_addr_hi as u64) << 32) | rec.end_addr_lo as u64) as i64)?;
            t.set("stop", (((rec.stop_hi as u64) << 32) | rec.stop_lo as u64) as i64)?;
            t.set("inflight", (((rec.inflight_hi as u64) << 32) | rec.inflight_lo as u64) as i64)?;
            Ok(Value::Table(t))
          }
          _ => Ok(Value::Nil),
        }
      } })?,
    )?;
  }

  // ── trace ─────────────────────────────────────────────────────────────

  {
    g.set(
      "runTrace",
      lua.create_function({ let c = Arc::clone(ctx); move |lua, args: Variadic<Value>| {
        let host = host_of(&c)?;
        let mut it = args.into_iter();
        let steps = match it.next() { Some(v) => to_i64_arg(&v)?.max(0) as u64, None => 1000 };
        let start = it.next().map(|v| to_str_arg(&v)).transpose()?;
        let stop = it.next().map(|v| to_str_arg(&v)).transpose()?;
        let mut cfg = dbg::trace::TraceConfig::default();
        cfg.step_count = steps;
        cfg.start_condition = start.filter(|s| !s.trim().is_empty());
        cfg.stop_condition = stop.filter(|s| !s.trim().is_empty());
        let entries = match host.run_trace(cfg) { Ok(e) => e, Err(_) => return Ok(Value::Table(lua.create_table()?)) };
        let t = lua.create_table()?;
        for (i, e) in entries.into_iter().enumerate() {
          let row = lua.create_table()?;
          row.set("address", e.address as i64)?;
          row.set("text", e.disasm_text)?;
          row.set("depth", e.depth as i64)?;
          t.set(i + 1, row)?;
        }
        Ok(Value::Table(t))
      } })?,
    )?;
  }

  // ── timers, address list — in objects module ──────────────────────────

  crate::objects::install_objects(lua, ctx)?;

  Ok(())
}
#[cfg(test)]
mod api_surface_tests {
  use super::*;
  use std::collections::BTreeSet;

  /// Names bound to a function in the interpreter's global table.
  fn global_functions(lua: &Lua) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for pair in lua.globals().pairs::<Value, Value>() {
      if let Ok((Value::String(k), v)) = pair {
        if matches!(v, Value::Function(_)) {
          names.insert(k.to_string_lossy().to_string());
        }
      }
    }
    names
  }

  /// The editor highlights and completes against `LUA_FUNCTIONS`.  If a
  /// registration is added without a list entry (or a list entry without a
  /// registration) the editor lies about what a script can call.  This test
  /// runs the real `install` and compares the two sets.
  #[test]
  fn the_editor_list_matches_the_registrations() {
    let lua = Lua::new();
    let before = global_functions(&lua);
    let ctx = crate::engine::test_ctx();
    install(&lua, &ctx).expect("install");
    let after = global_functions(&lua);

    // What install *added*.  Names it overwrote that already existed (Lua's own
    // `print`) are correctly absent from the diff.  `_`-prefixed names are
    // internal plumbing (`_ce_timer_destroy`) and are not a user surface.
    let added: BTreeSet<String> = after
      .difference(&before)
      .filter(|n| !n.starts_with('_'))
      .cloned()
      .collect();

    let expected: BTreeSet<String> = crate::LUA_FUNCTIONS
      .iter()
      .map(|s| s.to_string())
      .filter(|n| !before.contains(n))
      .collect();

    let missing_from_list: Vec<&String> = added.difference(&expected).collect();
    let listed_but_absent: Vec<&String> = expected.difference(&added).collect();
    assert!(
      missing_from_list.is_empty() && listed_but_absent.is_empty(),
      "LUA_FUNCTIONS drift:\n  registered but unlisted: {missing_from_list:?}\n  listed but not registered: {listed_but_absent:?}"
    );
  }
}
