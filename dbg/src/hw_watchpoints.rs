//! Mode-independent hardware-watchpoint core (x86 debug registers).
//!
//! Hardware debug registers (DR0–DR3/DR7) are per-thread: a data watchpoint
//! only traps on the accessing thread, so every backend drives the SAME
//! DR-image math and the SAME hit-capture bookkeeping.  What differs per mode
//! is only delivery — ptrace reaping (External, and Internal's probe-tracer
//! child), the probe/SHM path (Internal pure), or a kernel backend.  This
//! module keeps those shared rules in one place so no backend re-derives DR
//! fields or re-implements per-trap counters.

use crate::{BpType, Breakpoint, DebugEvent, HwCondition, WatchpointHit};

pub const SLOT_COUNT: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HardwareSlot {
  pub slot: usize,
  pub address: u64,
  pub size: u8,
  pub condition: HwCondition,
  pub decoded: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BreakpointKind {
  Software,
  HardwareExecute,
  HardwareWatchpoint,
  RecoveredWatchpoint,
  UnrecognizedHardware,
}

pub fn decode_slots(dr: [u64; 4], dr7: u64, is32: bool) -> Vec<HardwareSlot> {
  let mut out = Vec::new();
  for slot in 0..SLOT_COUNT {
    if dr7 & (1u64 << (slot * 2)) == 0 {
      continue;
    }
    let rw = (dr7 >> (16 + slot * 4)) & 3;
    let len = (dr7 >> (18 + slot * 4)) & 3;
    let size = match len {
      0 => 1,
      1 => 2,
      2 => 8,
      _ => 4,
    };
    let (condition, decoded) = match rw {
      0 => (HwCondition::Execute, true),
      1 => (HwCondition::Write, true),
      3 => (HwCondition::Read, true),
      _ => (HwCondition::Write, false),
    };
    let address = if is32 { dr[slot] & 0xFFFF_FFFF } else { dr[slot] };
    out.push(HardwareSlot { slot, address, size, condition, decoded });
  }
  out
}

pub fn orphan_breakpoint(id: u64, slot: HardwareSlot) -> Breakpoint {
  Breakpoint {
    id,
    address: slot.address as usize,
    bp_type: BpType::Hardware,
    size: slot.size,
    condition: None,
    enabled: true,
    hit_count: 0,
    hit_tallies: std::collections::HashMap::new(),
    hw_condition: slot.decoded.then_some(slot.condition),
    original_byte: 0,
    perf_fd: None,
    watchpoint: slot.decoded && slot.condition != HwCondition::Execute,
    orphan: true,
    hits: Vec::new(),
  }
}

pub fn adopt_orphans<F: FnMut() -> u64>(
  breakpoints: &mut Vec<Breakpoint>,
  hw_slots: &mut [Option<u64>; SLOT_COUNT],
  decoded: &[HardwareSlot],
  mut alloc_id: F,
) -> Vec<DebugEvent> {
  let mut events = Vec::new();
  for slot in decoded {
    if slot.slot >= SLOT_COUNT {
      continue;
    }
    let already_owned = match hw_slots[slot.slot] {
      Some(id) => breakpoints.iter().any(|bp| {
        bp.id == id
          && bp.enabled
          && bp.address as u64 == slot.address
          && bp.size == slot.size
          && (!slot.decoded || bp.hw_condition == Some(slot.condition))
      }),
      None => breakpoints.iter().any(|bp| {
        bp.bp_type == BpType::Hardware
          && bp.enabled
          && bp.address as u64 == slot.address
          && bp.size == slot.size
          && (!slot.decoded || bp.hw_condition == Some(slot.condition))
      }),
    };
    if already_owned {
      continue;
    }
    let id = alloc_id();
    let address = slot.address as usize;
    breakpoints.push(orphan_breakpoint(id, *slot));
    hw_slots[slot.slot] = Some(id);
    events.push(DebugEvent::HardwareWatchpointAdopted { bp_id: id, address });
  }
  events
}

pub fn breakpoint_kind(bp: &Breakpoint) -> BreakpointKind {
  if bp.bp_type != BpType::Hardware {
    return BreakpointKind::Software;
  }
  let execute = matches!(bp.hw_condition, Some(HwCondition::Execute) | Some(HwCondition::ExecuteCount));
  if bp.orphan {
    if bp.hw_condition.is_none() {
      BreakpointKind::UnrecognizedHardware
    } else {
      BreakpointKind::RecoveredWatchpoint
    }
  } else if execute && !bp.watchpoint {
    BreakpointKind::HardwareExecute
  } else {
    BreakpointKind::HardwareWatchpoint
  }
}

/// DR7 R/W field for a condition.
pub fn rw_bits(cond: HwCondition) -> u64 {
  match cond {
    HwCondition::Execute => 0,
    HwCondition::Write | HwCondition::WriteCount => 1,
    HwCondition::Read | HwCondition::ReadCount => 3,
    _ => 0,
  }
}

/// DR7 LEN field for a data-breakpoint size.
pub fn len_bits(size: u8) -> u64 {
  match size {
    1 => 0,
    2 => 1,
    8 => 2,
    4 => 3,
    _ => 0,
  }
}

/// Incremental builder for one thread's DR image.  Each backend programs slots
/// in its own order — External keys DR slots to `hw_slots` positions (which can
/// hold holes), Internal keys them to its armed-list order — but the field math
/// is identical.
pub struct DrImage {
  dr: [u64; 4],
  dr7: u64,
  is32: bool,
}

impl DrImage {
  pub fn new(is32: bool) -> Self {
    DrImage { dr: [0; 4], dr7: 0, is32 }
  }

  pub fn arm(&mut self, slot: usize, addr: u64, size: u8, cond: HwCondition) {
    if slot >= SLOT_COUNT {
      return;
    }
    self.dr[slot] = if self.is32 { addr & 0xFFFF_FFFF } else { addr };
    self.dr7 |= 1u64 << (slot * 2);
    self.dr7 |= rw_bits(cond) << (16 + slot * 4);
    self.dr7 |= len_bits(size) << (18 + slot * 4);
  }

  pub fn finish(self) -> ([u64; 4], u64) {
    let dr7 = self.dr7 & 0x0000_0000_FFFF_FFFF;
    (self.dr, dr7)
  }
}

/// Bump a breakpoint's authoritative per-trap counters.  `hit_tallies` is the
/// complete, eviction-free per-location sum; `hit_count` is the total.
pub fn tally(bp: &mut Breakpoint, rip: u64) {
  bp.hit_count += 1;
  *bp.hit_tallies.entry(rip).or_insert(0) += 1;
}

/// Append a captured hit to a breakpoint's capture list.
pub fn push_hit(bp: &mut Breakpoint, hit: WatchpointHit) {
  bp.hits.push(hit);
}

#[cfg(target_os = "linux")]
/// Set RFLAGS.RF so the watched access (store or load) completes exactly once
/// instead of re-firing the debug exception.
pub fn set_rf(regs: &mut nix::libc::user_regs_struct) {
  regs.eflags |= 0x10000;
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::{BpType, Registers};
  use std::collections::HashMap;

  fn bp() -> Breakpoint {
    Breakpoint {
      id: 1,
      address: 0x1000,
      bp_type: BpType::Hardware,
      size: 1,
      condition: None,
      enabled: true,
      hit_count: 0,
      hit_tallies: HashMap::new(),
      hw_condition: Some(HwCondition::Execute),
      original_byte: 0,
      perf_fd: None,
      watchpoint: true,
      orphan: false,
      hits: Vec::new(),
    }
  }

  #[test]
  fn push_hit_keeps_every_capture() {
    let mut b = bp();
    for i in 0..2048u64 {
      let hit = WatchpointHit {
        rip: i,
        registers: Registers::default(),
        fpu: None,
        code_bytes: Vec::new(),
        code_before: Vec::new(),
        timestamp: std::time::Instant::now(),
      };
      tally(&mut b, i);
      push_hit(&mut b, hit);
    }
    assert_eq!(b.hits.len(), 2048);
    assert_eq!(b.hits.first().unwrap().rip, 0);
    assert_eq!(b.hits.last().unwrap().rip, 2047);
    assert_eq!(b.hit_count, 2048);
  }

  #[test]
  fn decode_slots_reads_enabled_local_slots() {
    let dr7 = 1u64 | (1u64 << 16) | (1u64 << 18) | (1u64 << 6) | (3u64 << 24);
    let slots = decode_slots([0x1_0000_1234, 0, 0, 0x5678], dr7, true);
    assert_eq!(
      slots,
      vec![
        HardwareSlot { slot: 0, address: 0x1234, size: 2, condition: HwCondition::Write, decoded: true },
        HardwareSlot { slot: 3, address: 0x5678, size: 1, condition: HwCondition::Execute, decoded: true },
      ]
    );
  }

  #[test]
  fn decode_slots_marks_reserved_rw_as_unrecognized() {
    let dr7 = 1u64 | (2u64 << 16);
    let slots = decode_slots([0x2000, 0, 0, 0], dr7, false);
    assert_eq!(slots.len(), 1);
    assert!(!slots[0].decoded);
    assert!(orphan_breakpoint(9, slots[0]).hw_condition.is_none());
  }

  #[test]
  fn adopt_orphans_uses_real_slot_identity_and_is_idempotent() {
    let mut breakpoints = Vec::new();
    let mut slots = [None, None, None, None];
    let decoded = decode_slots([0x3000, 0, 0, 0], 1u64 | (1u64 << 16), false);
    let mut next = 7;
    let events = adopt_orphans(&mut breakpoints, &mut slots, &decoded, || {
      let id = next;
      next += 1;
      id
    });
    assert_eq!(events.len(), 1);
    match events[0] {
      DebugEvent::HardwareWatchpointAdopted { bp_id, address } => {
        assert_eq!(bp_id, 7);
        assert_eq!(address, 0x3000);
      }
      ref other => panic!("unexpected adoption event: {other:?}"),
    }
    assert_eq!(slots[0], Some(7));
    assert_eq!(breakpoints.len(), 1);
    assert!(breakpoints[0].orphan);
    assert_eq!(breakpoints[0].hw_condition, Some(HwCondition::Write));

    let again = adopt_orphans(&mut breakpoints, &mut slots, &decoded, || 99);
    assert!(again.is_empty());
    assert_eq!(breakpoints.len(), 1);
    assert_eq!(slots[0], Some(7));
  }

  #[test]
  fn breakpoint_kind_names_the_breakpoint_category() {
    let mut b = bp();
    b.watchpoint = false;
    assert_eq!(breakpoint_kind(&b), BreakpointKind::HardwareExecute);
    b.watchpoint = true;
    b.hw_condition = Some(HwCondition::Write);
    assert_eq!(breakpoint_kind(&b), BreakpointKind::HardwareWatchpoint);
    b.orphan = true;
    assert_eq!(breakpoint_kind(&b), BreakpointKind::RecoveredWatchpoint);
    b.hw_condition = None;
    assert_eq!(breakpoint_kind(&b), BreakpointKind::UnrecognizedHardware);
    b.bp_type = BpType::Software;
    assert_eq!(breakpoint_kind(&b), BreakpointKind::Software);
  }
}
