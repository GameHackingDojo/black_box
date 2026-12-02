//! Shared address-expression resolution.
//!
//! One grammar for every layer: hex literals, decimal, module names (resolved
//! to their base), registered symbols and host-supplied globals, each
//! optionally followed by a `+`/`-` offset.  Every scripting layer and Studio
//! resolve addresses through this one owner; a layer only supplies the extra
//! namespace it owns (Lua globals for CE, none for Studio).

use crate::HostApi;

/// A host-supplied global name, in the namespace of the caller.
#[derive(Clone, Debug)]
pub enum GlobalValue {
  Number(u64),
  Text(String),
}

/// Resolve an address expression using only the host's symbols and modules.
pub fn resolve(host: &dyn HostApi, input: &str) -> Result<u64, String> {
  resolve_with(host, input, &|_| None)
}

/// Resolve an address expression, consulting `globals` after symbols/modules.
///
/// A global may itself be another address expression (for example a Lua string
/// variable), so this recurses through the same resolver.
pub fn resolve_with(
  host: &dyn HostApi,
  input: &str,
  globals: &dyn Fn(&str) -> Option<GlobalValue>,
) -> Result<u64, String> {
  let s = input.trim();
  if s.is_empty() {
    return Err("invalid address: empty string".into());
  }

  if let Ok(n) = parse_plain(s) {
    return Ok(n);
  }

  if let Some((head, is_add, off)) = split_last_offset(s) {
    let base = if let Ok(n) = parse_plain(head) {
      n
    } else {
      resolve_base(host, head.trim(), globals)
        .map_err(|e| format!("getAddress({input}): {e}"))?
    };
    let delta = parse_plain(off).map_err(|_| format!("getAddress({input}): bad offset {:?}", off.trim()))?;
    return Ok(if is_add { base.wrapping_add(delta) } else { base.wrapping_sub(delta) });
  }

  resolve_base(host, s, globals).map_err(|e| format!("getAddress(\"{input}\"): {e}"))
}

/// Parse a plain literal: `0x…`, `x…`, `&…`, bare hex (no 0x) or decimal.
pub fn parse_plain(s: &str) -> Result<u64, ()> {
  let s = s.trim();
  let s = s.strip_prefix("&").unwrap_or(s);
  let (radix, digits) = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
    (16, hex.trim())
  } else if let Some(hex) = s.strip_prefix('x') {
    (16, hex.trim())
  } else {
    (10, s)
  };
  if digits.is_empty() {
    return Err(());
  }
  if let Ok(value) = u64::from_str_radix(digits, radix) {
    return Ok(value);
  }
  if radix == 10 {
    return u64::from_str_radix(digits, 16).map_err(|_| ());
  }
  Err(())
}

fn resolve_base(host: &dyn HostApi, name: &str, globals: &dyn Fn(&str) -> Option<GlobalValue>) -> Result<u64, String> {
  if let Some(a) = host.get_user_symbol(name) {
    return Ok(a);
  }
  if let Some(a) = host.get_symbol(name) {
    return Ok(a);
  }
  if let Some(a) = host.native_symbols().into_iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, a)| a) {
    return Ok(a);
  }
  if let Some(base) = module_base(host, name) {
    return Ok(base);
  }
  match globals(name) {
    Some(GlobalValue::Number(n)) => Ok(n),
    Some(GlobalValue::Text(text)) if text.trim() != name => resolve_with(host, &text, globals),
    _ => Err(format!("symbol {name:?} not found")),
  }
}

fn module_base(host: &dyn HostApi, name: &str) -> Option<u64> {
  let lower = name.to_lowercase();
  let modules = host.modules().ok()?;
  if let Some(m) = modules.iter().find(|m| m.name.to_lowercase() == lower) {
    return Some(m.address as u64);
  }
  if let Some(m) = modules.iter().find(|m| {
    let n = m.name.to_lowercase();
    n.len() > lower.len() && n.starts_with(&lower) && matches!(n.as_bytes()[lower.len()], b'.' | b' ' | b'\0')
  }) {
    return Some(m.address as u64);
  }
  if let Ok(m) = host.main_module() {
    if lower.is_empty() || lower == "main" || m.name.to_lowercase() == lower {
      return Some(m.address as u64);
    }
  }
  None
}

/// Split on the LAST `+` or `-`.  Returns `(head, was_plus, offset)`.
fn split_last_offset(s: &str) -> Option<(&str, bool, &str)> {
  let mut plus: Option<usize> = None;
  let mut minus: Option<usize> = None;
  for (i, b) in s.bytes().enumerate() {
    match b {
      b'+' => plus = Some(i),
      b'-' => minus = Some(i),
      _ => {}
    }
  }
  let (idx, is_add) = match (plus, minus) {
    (Some(p), Some(m)) if p > m => (p, true),
    (Some(_), Some(m)) => (m, false),
    (Some(p), None) => (p, true),
    (None, Some(m)) => (m, false),
    (None, None) => return None,
  };
  if idx == 0 || idx == s.len() - 1 {
    return None;
  }
  Some((&s[..idx], is_add, &s[idx + 1..]))
}

#[cfg(test)]
mod tests {
  use super::parse_plain;

  #[test]
  fn literals_cover_ce_spellings() {
    assert_eq!(parse_plain("0x10"), Ok(0x10));
    assert_eq!(parse_plain("&0x20"), Ok(0x20));
    assert_eq!(parse_plain("x30"), Ok(0x30));
    assert_eq!(parse_plain("42"), Ok(42));
    assert_eq!(parse_plain("7FF6A000"), Ok(0x7FF6A000));
    assert!(parse_plain("").is_err());
  }
}
