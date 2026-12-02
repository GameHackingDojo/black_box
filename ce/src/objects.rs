//! CE object models exposed to Lua: timers and the address-list bridge.
//!
//! Objects are plain Lua tables wearing metatables registered under reserved
//! globals, so timer/memoryrecord closures never need to borrow the `Lua`
//! handle beyond the `&Lua` that `mlua` passes to every callback.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use mlua::{Function, Lua, Table, Value, Variadic};

use crate::address;
use crate::api::{err, to_bool_arg, to_i64_arg, to_str_arg, value_key, vtype_to_ce};
use crate::engine::{RunCtx, TimerMeta, TimerMsg};

const TIMERS: &str = "_ce_timers";
const TIMER_MT: &str = "_ce_timer_mt";
const TIMER_DESTROY: &str = "_ce_timer_destroy";
const MR_MT: &str = "_ce_mr_mt";
const MR_METHODS: &str = "_ce_mr_methods";
const AL_MT: &str = "_ce_al_mt";
const AL_METHODS: &str = "_ce_al_methods";

pub(crate) fn install_objects(lua: &Lua, ctx: &Arc<RunCtx>) -> Result<(), mlua::Error> {
  let g = lua.globals();

  // ── timers ─────────────────────────────────────────────────────────────

  let destroy = {
    let ctx = Arc::clone(ctx);
    lua.create_function(move |lua, (tbl,): (Table,)| -> Result<(), mlua::Error> {
      let id: i64 = tbl.get("__id")?;
      let _ = ctx.timers.send(TimerMsg::Stop { id: id as u64 });
      let _ = lua.globals().get::<Table>(TIMERS)?.raw_remove(id)?;
      ctx.timer_meta.lock().remove(&(id as u64));
      Ok(())
    })?
  };
  g.set(TIMER_DESTROY, &destroy)?;

  let timer_mt = lua.create_table()?;
  {
    let ctx = Arc::clone(ctx);
    let idx = lua.create_function(move |lua, (tbl, key): (Table, Value)| -> Result<Value, mlua::Error> {
      let k = value_key(&key);
      match k.as_str() {
        "Interval" => Ok(tbl.get::<Value>("Interval")?),
        "Enabled" => Ok(tbl.get::<Value>("Enabled")?),
        "OnTimer" => Ok(tbl.get::<Value>("OnTimer")?),
        "destroy" => Ok(Value::Function(lua.globals().get::<Function>(TIMER_DESTROY)?)),
        _ => Ok(Value::Nil),
      }
    })?;
    let set = lua.create_function(move |_, (tbl, key, val): (Table, Value, Value)| -> Result<(), mlua::Error> {
      let k = value_key(&key);
      let id: i64 = tbl.get("__id")?;
      let has_func = matches!(tbl.get::<Value>("OnTimer")?, Value::Function(_));
      match k.as_str() {
        "Interval" => {
          let n = to_i64_arg(&val)?;
          tbl.set("Interval", n)?;
          let enabled: bool = tbl.get("Enabled")?;
          if enabled && has_func {
            let _ = ctx.timers.send(TimerMsg::Restart { id: id as u64, interval_ms: n.max(1) as u64 });
          }
          Ok(())
        }
        "Enabled" => {
          let b = to_bool_arg(&val)?;
          tbl.set("Enabled", b)?;
          if b && has_func {
            let interval: i64 = tbl.get("Interval")?;
            let _ = ctx.timers.send(TimerMsg::Start { id: id as u64, interval_ms: interval.max(1) as u64 });
          } else if !b {
            let _ = ctx.timers.send(TimerMsg::Stop { id: id as u64 });
          }
          Ok(())
        }
        "OnTimer" => {
          tbl.set("OnTimer", val)?;
          Ok(())
        }
        _ => Err(err(format!("timer: unknown field {k}"))),
      }
    })?;
    timer_mt.set("__index", idx)?;
    timer_mt.set("__newindex", set)?;
  }
  g.set(TIMER_MT, &timer_mt)?;

  {
    let ctx = Arc::clone(ctx);
    g.set(
      "createTimer",
      lua.create_function(move |lua, args: Variadic<Value>| -> Result<Value, mlua::Error> {
        let mut it = args.into_iter();
        let interval = to_i64_arg(&it.next().unwrap_or(Value::Nil))?;
        let func = it.next().unwrap_or(Value::Nil);
        let params: Vec<Value> = it.collect();
        let id = ctx.next_timer_id.fetch_add(1, Ordering::Relaxed);
        ctx.timer_meta.lock().insert(id, TimerMeta { host: ctx.host() });

        let tbl = lua.create_table()?;
        tbl.set("__id", id as i64)?;
        tbl.set("Interval", interval)?;
        let has_func = matches!(func, Value::Function(_));
        tbl.set("Enabled", has_func)?;
        tbl.set("OnTimer", func)?;
        let p = lua.create_table()?;
        for (i, v) in params.into_iter().enumerate() {
          p.raw_set(i as i64 + 1, v)?;
        }
        tbl.set("__params", p)?;
        lua.globals().get::<Table>(TIMERS)?.raw_set(id as i64, tbl.clone())?;
        let mt: Table = lua.globals().get(TIMER_MT)?;
        tbl.set_metatable(Some(mt));
        if has_func {
          let _ = ctx.timers.send(TimerMsg::Start { id, interval_ms: interval.max(1) as u64 });
        }
        Ok(Value::Table(tbl))
      })?,
    )?;
  }

  // ── memory record object ──────────────────────────────────────────────

  let mr_methods = lua.create_table()?;
  {
    let ctx_a = Arc::clone(ctx);
    mr_methods.set(
      "setActive",
      lua.create_function(move |_, (mr, v): (Table, Value)| -> Result<(), mlua::Error> {
        let id: i64 = mr.get("__id")?;
        ctx_a.entries.action(id as u64, if to_bool_arg(&v)? { "enable" } else { "disable" });
        Ok(())
      })?,
    )?;
    let ctx_b = Arc::clone(ctx);
    mr_methods.set(
      "setDescription",
      lua.create_function(move |_, (mr, v): (Table, Value)| -> Result<(), mlua::Error> {
        let id: i64 = mr.get("__id")?;
        ctx_b.entries.set_attr(id as u64, "description", to_str_arg(&v)?);
        Ok(())
      })?,
    )?;
    let ctx_c = Arc::clone(ctx);
    mr_methods.set(
      "setAddress",
      lua.create_function(move |_, (mr, v): (Table, Value)| -> Result<(), mlua::Error> {
        let id: i64 = mr.get("__id")?;
        ctx_c.entries.set_attr(id as u64, "address", to_str_arg(&v)?);
        Ok(())
      })?,
    )?;
    let ctx_d = Arc::clone(ctx);
    mr_methods.set(
      "setValue",
      lua.create_function(move |_, (mr, v): (Table, Value)| -> Result<(), mlua::Error> {
        let id: i64 = mr.get("__id")?;
        ctx_d.entries.set_attr(id as u64, "value", to_str_arg(&v)?);
        Ok(())
      })?,
    )?;
    let ctx_e = Arc::clone(ctx);
    mr_methods.set(
      "getOffset",
      lua.create_function(move |_, (mr, i): (Table, i64)| -> Result<Value, mlua::Error> {
        let id: i64 = mr.get("__id")?;
        let snap = ctx_e.entries.by_id(id as u64);
        match snap {
          Some(s) if i >= 0 && (i as usize) < s.offsets.len() => {
            // CE exposes offsets innermost-first; ours are stored base-first.
            let n = s.offsets.len();
            let v = s.offsets[n - 1 - (i as usize)];
            Ok(Value::Integer(v as i64))
          }
          _ => Ok(Value::Nil),
        }
      })?,
    )?;
    let ctx_f = Arc::clone(ctx);
    mr_methods.set(
      "getHotkey",
      lua.create_function(move |lua, (mr, i): (Table, i64)| -> Result<Value, mlua::Error> {
        let id: i64 = mr.get("__id")?;
        let snap = ctx_f.entries.by_id(id as u64);
        match snap {
          Some(s) if i >= 0 && (i as usize) < s.hotkeys.len() => {
            let hk = lua_ck_hotkey_table(lua, &s.hotkeys[i as usize])?;
            Ok(Value::Table(hk))
          }
          _ => Ok(Value::Nil),
        }
      })?,
    )?;
  }
  g.set(MR_METHODS, &mr_methods)?;

  let mr_mt = lua.create_table()?;
  {
    let ctx_a = Arc::clone(ctx);
    let idx = lua.create_function(move |lua, (mr, key): (Table, Value)| -> Result<Value, mlua::Error> {
      let k = value_key(&key);
      let id: i64 = mr.get("__id")?;
      let Some(snap) = ctx_a.entries.by_id(id as u64) else { return Ok(Value::Nil) };
      let val = match k.as_str() {
        "Description" => Value::String(lua.create_string(snap.description.as_bytes())?),
        "Address" => match &snap.address {
          Some(a) => Value::String(lua.create_string(a.as_bytes())?),
          None => Value::Nil,
        },
        "CurrentAddress" => match &snap.address {
          Some(a) => match address::resolve(lua, &ctx_a, a) {
            Ok(a) => Value::Integer(a as i64),
            Err(_) => Value::Nil,
          },
          None => Value::Nil,
        },
        "Value" => match &snap.value {
          Some(v) => Value::String(lua.create_string(v.as_bytes())?),
          None => Value::Nil,
        },
        "NumericalValue" => parse_num(&snap.value),
        "Type" => Value::Integer(vtype_to_ce(snap.typ)),
        "Script" => Value::String(lua.create_string(snap.script.as_bytes())?),
        "Active" => Value::Boolean(snap.enabled),
        "Selected" => Value::Boolean(snap.selected),
        "OffsetCount" => Value::Integer(snap.offsets.len() as i64),
        "HotkeyCount" => Value::Integer(snap.hotkeys.len() as i64),
        _ => {
          // Fall back to stored methods so `mr:setActive(true)` dispatches the
          // same way `mr.setActive` would.
          return lua.globals().get::<Table>(MR_METHODS)?.get::<Value>(k.as_str());
        }
      };
      Ok(val)
    })?;
    let ctx_b = Arc::clone(ctx);
    let set = lua.create_function(move |_, (mr, key, val): (Table, Value, Value)| -> Result<(), mlua::Error> {
      let k = value_key(&key);
      let id: i64 = mr.get("__id")?;
      match k.as_str() {
        "Description" => ctx_b.entries.set_attr(id as u64, "description", to_str_arg(&val)?),
        "Address" => ctx_b.entries.set_attr(id as u64, "address", to_str_arg(&val)?),
        "Value" => ctx_b.entries.set_attr(id as u64, "value", to_str_arg(&val)?),
        "Script" => ctx_b.entries.set_attr(id as u64, "script", to_str_arg(&val)?),
        "Active" => ctx_b.entries.action(id as u64, if to_bool_arg(&val)? { "enable" } else { "disable" }),
        _ => return Err(err(format!("memoryrecord: cannot set field {k}"))),
      }
      Ok(())
    })?;
    mr_mt.set("__index", idx)?;
    mr_mt.set("__newindex", set)?;
  }
  g.set(MR_MT, &mr_mt)?;

  // ── address list object ───────────────────────────────────────────────

  let al_methods = lua.create_table()?;
  {
    let ctx_a = Arc::clone(ctx);
    al_methods.set("getCount", lua.create_function(move |_, ()| -> Result<i64, mlua::Error> { Ok(ctx_a.entries.snapshot().len() as i64) })?)?;
    let ctx_b = Arc::clone(ctx);
    al_methods.set(
      "getMemoryRecord",
      lua.create_function(move |lua, (index,): (i64,)| -> Result<Value, mlua::Error> {
        let snaps = ctx_b.entries.snapshot();
        match snaps.into_iter().nth(index.max(0) as usize) {
          Some(s) => Ok(Value::Table(make_mr(lua, s.id)?)),
          None => Ok(Value::Nil),
        }
      })?,
    )?;
    let ctx_c = Arc::clone(ctx);
    al_methods.set(
      "getMemoryRecordByDescription",
      lua.create_function(move |lua, (desc,): (String,)| -> Result<Value, mlua::Error> {
        match ctx_c.entries.by_description(&desc) {
          Some(id) => Ok(Value::Table(make_mr(lua, id)?)),
          None => Ok(Value::Nil),
        }
      })?,
    )?;
    let ctx_d = Arc::clone(ctx);
    al_methods.set(
      "getMemoryRecordByID",
      lua.create_function(move |lua, (id,): (i64,)| -> Result<Value, mlua::Error> {
        if ctx_d.entries.by_id(id.max(0) as u64).is_some() { Ok(Value::Table(make_mr(lua, id.max(0) as u64)?)) } else { Ok(Value::Nil) }
      })?,
    )?;
  }
  g.set(AL_METHODS, &al_methods)?;

  let al_mt = lua.create_table()?;
  {
    let ctx = Arc::clone(ctx);
    let idx = lua.create_function(move |lua, (_al, key): (Table, Value)| -> Result<Value, mlua::Error> {
      match key {
        Value::Integer(i) if i >= 0 => {
          let snaps = ctx.entries.snapshot();
          match snaps.into_iter().nth(i as usize) {
            Some(s) => Ok(Value::Table(make_mr(lua, s.id)?)),
            None => Ok(Value::Nil),
          }
        }
        Value::String(s) => {
          let k = s.to_string_lossy();
          if let Ok(v) = lua.globals().get::<Table>(AL_METHODS)?.get::<Value>(k.as_str()) {
            return Ok(v);
          }
          // `addresslist["description"]` behaves like getMemoryRecordByDescription.
          match ctx.entries.by_description(&k) {
            Some(id) => Ok(Value::Table(make_mr(lua, id)?)),
            None => Ok(Value::Nil),
          }
        }
        _ => Ok(Value::Nil),
      }
    })?;
    al_mt.set("__index", idx)?;
  }
  g.set(AL_MT, &al_mt)?;

  {
    g.set(
      "getAddressList",
      lua.create_function(|lua, ()| -> Result<Value, mlua::Error> {
        let al = lua.create_table()?;
        let mt: Table = lua.globals().get(AL_MT)?;
        al.set_metatable(Some(mt));
        Ok(Value::Table(al))
      })?,
    )?;
  }

  Ok(())
}

fn make_mr(lua: &Lua, id: u64) -> Result<Table, mlua::Error> {
  let t = lua.create_table()?;
  t.set("__id", id as i64)?;
  let mt: Table = lua.globals().get(MR_MT)?;
  t.set_metatable(Some(mt));
  Ok(t)
}

fn lua_ck_hotkey_table(lua: &Lua, keys: &str) -> Result<Table, mlua::Error> {
  // A minimal hotkey object readable from Lua. Full createHotkey wiring lands
  // with the per-entry hotkey persistence work.
  let t = lua.create_table()?;
  t.set("Keys", keys)?;
  t.set("Action", 0)?; // mrhToggleActivation
  Ok(t)
}

fn parse_num(v: &Option<String>) -> Value {
  let Some(s) = v else { return Value::Nil };
  let s = s.trim();
  let negative = s.starts_with('-');
  let digits = s.trim_start_matches(['+', '-']);
  let (radix, body) = match digits.strip_prefix("0x").or_else(|| digits.strip_prefix("0X")) {
    Some(h) => (16u32, h),
    None => (10u32, digits),
  };
  if negative {
    if let Ok(n) = i64::from_str_radix(digits, radix) {
      return Value::Integer(n);
    }
  } else if let Ok(n) = u64::from_str_radix(body, radix) {
    if n > i64::MAX as u64 {
      return Value::Number(n as f64);
    }
    return Value::Integer(n as i64);
  }
  match s.parse::<f64>() {
    Ok(f) => Value::Number(f),
    Err(_) => Value::Nil,
  }
}
