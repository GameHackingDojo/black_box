//! Address-string resolution for Lua (`getAddress`, read/write address args).
//!
//! The resolver itself is shared (`script::address`); this layer only adds the
//! Lua-global namespace, which belongs to the CE interpreter alone.

use mlua::Value;
use script::address::{GlobalValue, resolve_with};
use script::HostApi as _;

use crate::engine::RunCtx;

/// Resolve a CE-style address expression to a numeric address.
pub fn resolve(lua: &mlua::Lua, ctx: &RunCtx, input: &str) -> Result<u64, String> {
  if let Ok(address) = script::address::parse_plain(input) {
    return Ok(address);
  }
  let host = ctx.host().ok_or_else(|| "no process attached".to_string())?;
  let globals = lua.globals();
  let resolver = |name: &str| -> Option<GlobalValue> {
    match globals.get::<mlua::Value>(name) {
      Ok(Value::Integer(i)) if i >= 0 => Some(GlobalValue::Number(i as u64)),
      Ok(Value::Number(f)) if f >= 0.0 && f.fract() == 0.0 => Some(GlobalValue::Number(f as u64)),
      Ok(Value::String(sv)) => Some(GlobalValue::Text(sv.to_string_lossy())),
      _ => None,
    }
  };
  resolve_with(host.as_ref(), input, &resolver)
}
