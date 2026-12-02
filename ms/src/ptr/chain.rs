//! Watchpoint-driven chain discovery.
//!
//! The map-based search ([`super::search`]) answers "what points at this value"
//! from a snapshot.  This answers it from the target's own behaviour: put an
//! access watchpoint on the address, wait for the access, decode the instruction
//! that performed it, then trace the register that formed the address back to
//! the instruction that loaded it.  That writer names the slot holding the base
//! value, so the next hop needs no second watchpoint.
//!
//! Every hop therefore comes from register dataflow in the bytes captured at
//! the trap, not from a scan for slots that merely happen to contain the base
//! value.  The slots named by the dataflow are read back and verified before
//! they are reported.  Failures keep a sighting with the decoded culprit and a
//! note naming the exact writer or missing route, so they remain followable.

use super::edge::PointerIndex;
use super::path::{PathBase, PointerPath};
use super::region::RegionSet;
use common::Process;
use dbg::analysis::{self, DefSource};
use dbg::DbgHandle;
use std::time::{Duration, Instant};

const CAPTURED_CODE_CAP: usize = 256;

/// How discovery is bounded.
#[derive(Debug, Clone)]
pub struct DiscoverOptions {
  /// Maximum pointer hops from the value to a static root slot.
  pub max_depth: usize,
  /// Maximum candidate writers tried per hop, and maximum hits decoded per hop.
  pub max_branches: usize,
  /// Largest offset a single hop may carry.
  pub max_offset: u32,
  /// Which access arms the watchpoint.  `Read` is a read/write trap on x86.
  pub condition: dbg::HwCondition,
  /// Alignment used by no-map consumers of the region table.
  pub alignment: u64,
  /// Poll interval while waiting for the watchpoint to fire.
  pub poll: Duration,
  /// How long to wait for a hit before giving up on a hop.
  pub timeout: Duration,
  /// Treat thread stacks as restart-stable roots.
  pub stacks_as_static: bool,
}

impl Default for DiscoverOptions {
  fn default() -> Self {
    Self {
      max_depth: 7,
      max_branches: 8,
      max_offset: 0x1000,
      condition: dbg::HwCondition::Read,
      alignment: 8,
      poll: Duration::from_millis(10),
      timeout: Duration::from_secs(5),
      stacks_as_static: false,
    }
  }
}

/// One proven hop: `value + offset` is the address the previous step wrote, and
/// `slot` is where `value` was read from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainStep {
  pub slot: u64,
  pub value: u64,
  pub offset: i32,
  /// Address of the instruction that accessed the address this hop explains.
  pub access_at: u64,
}

/// A watchpoint trap, kept even when it never becomes a hop.  This is the
/// breadcrumb that lets a failed discovery still be followed in a debugger:
/// it names the instruction that trapped, the address that was watched, and
/// exactly why the hop could not be proved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainSighting {
  /// Instruction pointer captured at the trap (the end of the accessing
  /// instruction on x86).
  pub rip: u64,
  /// Address the watchpoint was armed on.
  pub watched: u64,
  /// Instruction start, once the access was decoded successfully.
  pub instruction: Option<u64>,
  /// Base value recovered from the access, once decoded.
  pub base: Option<u64>,
  /// Offset from that base to the watched address, once decoded.
  pub offset: Option<i32>,
  /// What happened at this trap, including the reason for a rejection.
  pub outcome: String,
}

/// What discovery found.
#[derive(Debug, Clone, Default)]
pub struct DiscoverReport {
  /// A chain that resolves to the target.  `None` when no static root was
  /// reached inside the budget.
  pub path: Option<PointerPath>,
  /// Hops from the root down to the value, in display order.
  pub steps: Vec<ChainStep>,
  /// Every trap that was observed, whether or not it became a hop.
  pub sightings: Vec<ChainSighting>,
  /// Why a branch was abandoned, or why discovery stopped.
  pub notes: Vec<String>,
  /// Watchpoint ids that were placed (all removed before returning).
  pub watchpoints: Vec<u64>,
  pub elapsed_ms: u128,
}

impl DiscoverReport {
  /// `Game.exe+1234 -> 10 -> 20`, or why there is no path.
  pub fn describe(&self) -> String {
    match &self.path {
      Some(p) => p.display(),
      None => self.notes.last().cloned().unwrap_or_else(|| "no static root found".into()),
    }
  }
}

struct WatchGuard<'a> {
  handle: &'a DbgHandle,
  id: u64,
}

impl Drop for WatchGuard<'_> {
  fn drop(&mut self) { let _ = self.handle.remove_bp(self.id); }
}

struct ParkGuard<'a> {
  handle: &'a DbgHandle,
  resume_on_drop: bool,
}

impl Drop for ParkGuard<'_> {
  fn drop(&mut self) {
    if self.resume_on_drop {
      if let Err(e) = self.handle.resume() {
        mm::log_mm!("[ptr] could not resume target after route verification: {e}");
      }
    }
  }
}

fn park_for_route(handle: &DbgHandle) -> Result<ParkGuard<'_>, String> {
  let status = handle.status().map_err(|e| format!("cannot read target status before route verification: {e}"))?;
  if status == dbg::ProcessStatus::Paused {
    return Ok(ParkGuard { handle, resume_on_drop: false });
  }
  handle.pause().map_err(|e| format!("cannot park target for route verification: {e}"))?;
  mm::log_mm!("[ptr] route verification: target parked for the read path");
  Ok(ParkGuard { handle, resume_on_drop: true })
}

struct Ctx<'a> {
  handle: &'a DbgHandle,
  proc: &'a Process,
  set: &'a RegionSet,
  opts: &'a DiscoverOptions,
  target: u64,
  bitness: u32,
  budget: usize,
  notes: Vec<String>,
  sightings: Vec<ChainSighting>,
  placed: Vec<u64>,
  /// Steps below the current hop, in target-to-root order.
  below: Vec<ChainStep>,
  /// Offsets below the current hop, in root-to-target order.
  offsets: Vec<i32>,
}

#[derive(Debug, Clone, Copy)]
struct Pending {
  reg: analysis::Register,
  value: u64,
  at: u64,
  offset: i32,
}

#[derive(Clone)]
struct TraceState {
  pending: Pending,
  steps: Vec<ChainStep>,
  offsets: Vec<i32>,
}

/// Discover a chain ending at `target`.
///
/// `index` is optional: it is retained for callers that already built a pointer
/// map, but the route itself comes from register dataflow and live verification
/// so an absent or stale map cannot choose the next hop.
pub fn discover(
  handle: &DbgHandle,
  proc: &Process,
  set: &RegionSet,
  _index: Option<&PointerIndex>,
  target: u64,
  opts: &DiscoverOptions,
) -> Result<DiscoverReport, String> {
  let started = Instant::now();
  if target == 0 {
    return Err("no target address to trace".into());
  }
  let mut ctx = Ctx {
    handle,
    proc,
    set,
    opts,
    target,
    bitness: if set.bitness == 0 { 64 } else { set.bitness },
    budget: opts.max_branches.saturating_mul(opts.max_depth).max(1),
    notes: Vec::new(),
    sightings: Vec::new(),
    placed: Vec::new(),
    below: Vec::new(),
    offsets: Vec::new(),
  };

  let found = walk(&mut ctx, target);
  let mut steps = ctx.below;
  steps.reverse();
  let mut report = DiscoverReport { path: None, steps, sightings: ctx.sightings, notes: ctx.notes, watchpoints: ctx.placed, elapsed_ms: 0 };
  if let Some(path) = found {
    match path.resolve_reason(proc, set) {
      Ok(addr) if addr == target => {
        report.path = Some(path);
      }
      Ok(addr) => report.notes.push(format!("chain resolved to {addr:#x} instead of {target:#x}; discarded")),
      Err(reason) => report.notes.push(format!("chain no longer resolves: {reason}; discarded")),
    }
  } else if report.notes.is_empty() {
    report.notes.push("no static root reached within the budget".into());
  }
  report.elapsed_ms = started.elapsed().as_millis();
  Ok(report)
}

fn walk(ctx: &mut Ctx<'_>, current: u64) -> Option<PointerPath> {
  let Some(region) = ctx.set.find(current) else {
    ctx.notes.push(format!("{current:#x} is not inside the region table"));
    return None;
  };
  if !region.is_writable() {
    ctx.notes.push(format!("{current:#x} is read-only, so it is never written at runtime"));
    return None;
  }

  let width = ctx.set.pointer_width.max(1);
  let id = match ctx.handle.place_hw_wp(current as usize, width, ctx.opts.condition) {
    Ok(id) => id,
    Err(e) => {
      ctx.notes.push(format!("cannot watch {current:#x}: {e}"));
      return None;
    }
  };
  ctx.placed.push(id);
  let _guard = WatchGuard { handle: ctx.handle, id };

  let hits = wait_for_hits(ctx, id, current);
  let mut best: Option<PointerPath> = None;
  for hit in hits.into_iter().take(ctx.opts.max_branches) {
    if ctx.budget == 0 {
      break;
    }
    let sighting = ctx.sightings.len();
    ctx.sightings.push(ChainSighting {
      rip: hit.rip,
      watched: current,
      instruction: None,
      base: None,
      offset: None,
      outcome: "watchpoint fired; decoding the access".into(),
    });
    let code = match code_for_hit(ctx, &hit, current) {
      Ok(code) => code,
      Err(reason) => {
        ctx.notes.push(reason.clone());
        ctx.sightings[sighting].outcome = reason;
        continue;
      }
    };
    let (base_reg, base_value, offset, access_at) = match attribute(ctx, &hit, &code, current, width) {
      Ok(v) => v,
      Err(reason) => {
        ctx.notes.push(reason.clone());
        ctx.sightings[sighting].outcome = reason;
        continue;
      }
    };
    ctx.sightings[sighting].instruction = Some(access_at);
    ctx.sightings[sighting].base = Some(base_value);
    ctx.sightings[sighting].offset = Some(offset);
    if offset.unsigned_abs() > ctx.opts.max_offset {
      let reason = format!("offset {offset:#x} at {access_at:#x} exceeds the {:#x} ceiling", ctx.opts.max_offset);
      ctx.notes.push(reason.clone());
      ctx.sightings[sighting].outcome = reason;
      continue;
    }
    ctx.sightings[sighting].outcome = format!(
      "access at {access_at:#x} used {} = {base_value:#x}; {offset:+#x} reaches {current:#x}; tracing its writer",
      dbg::insn::reg_name(base_reg)
    );
    ctx.notes.push(format!("[ptr] route starts at {access_at:#x}; no recursive watchpoint is needed for the next hop"));

    let initial = Pending { reg: base_reg, value: base_value, at: access_at, offset };
    let roots = match trace_registers(ctx, &hit, &code, initial) {
      Ok(roots) => roots,
      Err(reason) => {
        ctx.notes.push(reason.clone());
        ctx.sightings[sighting].outcome = reason;
        continue;
      }
    };
    let mut sighting_outcome = String::new();
    for (base, offsets, steps) in roots {
      let path = PointerPath::new(base, offsets.clone());
      let verified = match path.resolve_reason(ctx.proc, ctx.set) {
        Ok(addr) if addr == ctx.target => None,
        Ok(addr) => Some(format!("chain resolved to {addr:#x} instead of {:#x}; skipped", ctx.target)),
        Err(reason) => Some(format!("chain could not be verified: {reason}; skipped")),
      };
      if let Some(reason) = verified {
        ctx.notes.push(reason.clone());
        if sighting_outcome.is_empty() {
          sighting_outcome = reason;
        }
        continue;
      }
      let better = match &best {
        None => true,
        Some(b) => super::path::rank(&path, b) == std::cmp::Ordering::Less,
      };
      if better {
        ctx.below = steps;
        ctx.offsets = offsets;
        best = Some(path);
      }
      if sighting_outcome.is_empty() {
        sighting_outcome = format!("register route reached a static root in {} hop(s)", ctx.below.len());
      }
    }
    if !sighting_outcome.is_empty() {
      ctx.sightings[sighting].outcome = sighting_outcome;
    }
    if best.is_some() {
      return best;
    }
  }
  best
}

fn wait_for_hits(ctx: &mut Ctx<'_>, id: u64, current: u64) -> Vec<dbg::WatchpointHit> {
  let deadline = Instant::now() + ctx.opts.timeout;
  loop {
    match ctx.handle.watchpoint_hits(id, true) {
      Ok(hits) if !hits.is_empty() => return hits,
      Ok(_) => {}
      Err(e) => {
        ctx.notes.push(format!("reading hits for {current:#x} failed: {e}"));
        return Vec::new();
      }
    }
    if Instant::now() >= deadline {
      ctx.notes.push(format!("no access to {current:#x} within {:?} (is the target running?)", ctx.opts.timeout));
      return Vec::new();
    }
    std::thread::sleep(ctx.opts.poll);
  }
}

fn code_for_hit(ctx: &Ctx<'_>, hit: &dbg::WatchpointHit, current: u64) -> Result<Vec<u8>, String> {
  if !hit.code_before.is_empty() {
    return Ok(hit.code_before.clone());
  }
  if !hit.code_bytes.is_empty() {
    return Err(format!("trap watching {current:#x} sits at a code-page boundary with no in-target bytes before RIP; no host code read is used for a captured hit"));
  }
  let rip = hit.rip;
  let start = rip.saturating_sub(CAPTURED_CODE_CAP as u64);
  let len = (rip - start) as usize;
  if len == 0 {
    return Err(format!("trap watching {current:#x} reported rip 0; cannot decode the access"));
  }
  ctx
    .handle
    .read_memory(start as usize, len)
    .map_err(|e| format!("cannot read code at {start:#x}..{rip:#x} to decode the access to {current:#x}: {e}"))
}

/// Recover `(base register, base value, offset, instruction address)` from a trap.
/// Every failure names the place and the reason so the sighting is followable.
fn attribute(
  ctx: &Ctx<'_>,
  hit: &dbg::WatchpointHit,
  code: &[u8],
  current: u64,
  width: u8,
) -> Result<(analysis::Register, u64, i32, u64), String> {
  let code_len = code.len();
  let rip = hit.rip;
  let (access, instr) = dbg::insn::access_before(code, rip, current, width as u64, &hit.registers, ctx.bitness)
    .ok_or_else(|| format!("no memory access ending at {rip:#x} covers {current:#x} in the {code_len} captured bytes before the trap"))?;
  if access.is_indexed() {
    return Err(format!("access at {instr:#x} uses an index register; not expressible as a pointer path"));
  }
  if access.ip_rel.is_some() || !access.is_plain() {
    return Err(format!("access at {instr:#x} is not register-based; not expressible as a pointer path"));
  }
  let base = dbg::insn::reg_value(access.base, &hit.registers)
    .ok_or_else(|| format!("cannot read the base register of the access at {instr:#x} from the trap context"))?;
  if base == 0 {
    return Err(format!("access at {instr:#x} used a zero base register; not a pointer dereference"));
  }
  let offset = (current as i64 - base as i64).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
  Ok((access.base, base, offset, instr))
}

fn trace_registers(
  ctx: &mut Ctx<'_>,
  hit: &dbg::WatchpointHit,
  code: &[u8],
  initial: Pending,
) -> Result<Vec<(PathBase, Vec<i32>, Vec<ChainStep>)>, String> {
  let _park = park_for_route(ctx.handle)?;
  let mut stack = vec![TraceState { pending: initial, steps: Vec::new(), offsets: Vec::new() }];
  let mut roots = Vec::new();
  while let Some(state) = stack.pop() {
    if ctx.budget == 0 {
      ctx.notes.push("branch budget exhausted while tracing registers".into());
      break;
    }
    if state.steps.len() >= ctx.opts.max_depth {
      ctx.notes.push(format!("depth limit {} reached while tracing {}", ctx.opts.max_depth, dbg::insn::reg_name(state.pending.reg)));
      continue;
    }
    let proc = ctx.proc;
    let mut read_slot = |address: u64, width: u32| live_ptr(proc, address, width.min(u8::MAX as u32) as u8).map_err(|e| e.to_string());
    let defs = match analysis::register_defs(code, hit.rip, state.pending.at, state.pending.reg, &hit.registers, ctx.bitness, &mut read_slot) {
      Ok(defs) => defs,
      Err(reason) => {
        ctx.notes.push(reason);
        continue;
      }
    };
    let mut continued = false;
    for def in defs {
      if ctx.budget == 0 {
        break;
      }
      match def.source {
        DefSource::Memory { address, base, base_value, displacement, width } => {
          if offset_above_ceiling(base, displacement, ctx.opts.max_offset) {
            ctx.notes.push(format!("writer at {:#x} uses offset {displacement:#x}, above the ceiling", def.at));
            continue;
          }
          let read_width = width.min(u8::MAX as u32) as u8;
          let verified = match live_ptr(ctx.proc, address, read_width) {
            Ok(v) => v,
            Err(e) => {
              ctx.notes.push(format!("cannot read slot {address:#x} named by the writer at {:#x}: {e}", def.at));
              continue;
            }
          };
          if verified != state.pending.value {
            ctx.notes.push(format!("slot {address:#x} named by the writer at {:#x} holds {verified:#x}, expected {:#x}", def.at, state.pending.value));
            continue;
          }
          continued = true;
          let step = ChainStep { slot: address, value: state.pending.value, offset: state.pending.offset, access_at: state.pending.at };
          let mut steps = state.steps.clone();
          steps.push(step);
          let mut offsets = vec![state.pending.offset];
          offsets.extend_from_slice(&state.offsets);
          ctx.notes.push(format!(
            "route: {} at {:#x} was loaded from slot {:#x}, which holds {verified:#x}",
            dbg::insn::reg_name(state.pending.reg),
            def.at,
            address
          ));
          if let Some(root) = ctx.set.static_base(address, ctx.opts.stacks_as_static) {
            roots.push((root, offsets, steps));
            continue;
          }
          if base != analysis::Register::None && !matches!(base, analysis::Register::RIP | analysis::Register::EIP) {
            ctx.budget -= 1;
            stack.push(TraceState {
              pending: Pending { reg: base, value: base_value, at: def.at, offset: displacement.clamp(i32::MIN as i64, i32::MAX as i64) as i32 },
              steps,
              offsets,
            });
          } else {
            ctx.notes.push(format!("slot {address:#x} holds the base but its load has no register to trace further"));
          }
        }
        DefSource::Immediate { value } => {
          ctx.notes.push(format!("writer at {:#x} loaded an immediate {value:#x}; there is no slot to verify", def.at));
        }
        DefSource::Unsupported(reason) => {
          ctx.notes.push(format!("writer at {:#x} cannot continue the route: {reason}", def.at));
        }
      }
    }
    if !continued && roots.is_empty() {
      ctx.notes.push(format!("no usable writer for {} at {:#x} in the captured code", dbg::insn::reg_name(state.pending.reg), state.pending.at));
    }
  }
  if roots.is_empty() {
    ctx.notes.push("register dataflow did not reach a static root".into());
  }
  Ok(roots)
}

fn live_ptr(proc: &Process, slot: u64, width: u8) -> Result<u64, Box<dyn std::error::Error>> { mm::read_ptr_w(proc, slot, width) }

fn offset_above_ceiling(base: analysis::Register, displacement: i64, max_offset: u32) -> bool {
  base != analysis::Register::None && displacement.unsigned_abs() > max_offset as u64
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::ptr::region::{Region, RegionAnchor};

  #[test]
  fn zero_target_is_rejected_before_touching_the_debugger() {
    let set = RegionSet::default();
    let proc = Process::default();
    let (tx, _rx) = crossbeam::channel::unbounded();
    let handle = DbgHandle::new(tx);
    assert!(discover(&handle, &proc, &set, None, 0, &DiscoverOptions::default()).is_err());
  }

  #[test]
  fn default_options_are_bounded() {
    let o = DiscoverOptions::default();
    assert!(o.max_depth >= 1);
    assert!(o.max_branches >= 1);
    assert!(o.max_offset >= 0x100);
    assert!(o.timeout > Duration::ZERO);
  }

  #[test]
  fn base_relative_offsets_still_respect_the_ceiling() {
    assert!(offset_above_ceiling(analysis::Register::EAX, 0x2000, 0x1000));
    assert!(!offset_above_ceiling(analysis::Register::EAX, 0x38, 0x1000));
  }

  #[test]
  fn absolute_addresses_are_not_treated_as_offsets() {
    assert!(!offset_above_ceiling(analysis::Register::None, 0xA2B600, 0x1000));
  }

  #[test]
  fn report_describes_notes_when_there_is_no_path() {
    let mut r = DiscoverReport::default();
    r.notes.push("nothing".into());
    assert_eq!(r.describe(), "nothing");
  }

  #[test]
  fn static_region_is_writable_check_is_real() {
    let mut set = RegionSet { regions: vec![Region { id: 0, base: 0x1000, size: 0x1000, perms: "r--p".into(), anchor: RegionAnchor::Image { name: "a".into(), offset: 0 } }], bitness: 64, pointer_width: 8, ..Default::default() };
    assert!(!set.regions[0].is_writable());
    set.regions[0].perms = "rw-p".into();
    assert!(set.regions[0].is_writable());
  }
}
