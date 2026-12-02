use crate::{DisasmSyntax, DisassembledInstr};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Register};
use mm::MemoryMap;
use std::collections::{HashMap, HashSet};

const CHUNK: usize = 64 * 1024;
const OVERLAP: usize = 15;
const GUTTER_LANES: usize = 4;
const GUTTER_CONNECTOR: usize = 3;
pub const GUTTER_WIDTH: usize = GUTTER_LANES + GUTTER_CONNECTOR + 1;
pub const GUTTER_CONTEXT: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum XrefKind {
  Call,
  Jump,
  ConditionalJump,
  Data,
}

impl XrefKind {
  pub fn label(self) -> &'static str {
    match self {
      Self::Call => "call",
      Self::Jump => "jmp",
      Self::ConditionalJump => "jcc",
      Self::Data => "data",
    }
  }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeReference {
  pub from: u64,
  pub to: u64,
  pub kind: XrefKind,
  pub text: String,
  pub bytes: Vec<u8>,
  pub bitness: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XrefScan {
  pub module: Option<String>,
  pub refs: Vec<CodeReference>,
  pub skipped: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutableRange {
  pub start: u64,
  pub end: u64,
  pub bitness: u32,
  pub path: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleSpan {
  pub path: Option<String>,
  pub start: u64,
  pub end: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModuleRangeSet {
  pub name: Option<String>,
  pub bitness: u32,
  pub ranges: Vec<ExecutableRange>,
}

pub fn executable_ranges<R>(maps: &[MemoryMap], fallback_bitness: u32, read: &mut R) -> Vec<ExecutableRange>
where
  R: FnMut(u64, usize) -> Result<Vec<u8>, String>,
{
  let paths: Vec<String> = maps.iter().filter_map(|m| m.pathname.clone()).collect();
  executable_ranges_for_paths(maps, &paths, fallback_bitness, read)
}

pub fn executable_ranges_for_paths<R>(maps: &[MemoryMap], paths: &[String], fallback_bitness: u32, read: &mut R) -> Vec<ExecutableRange>
where
  R: FnMut(u64, usize) -> Result<Vec<u8>, String>,
{
  let selected: HashSet<&str> = paths.iter().map(String::as_str).collect();
  let mut bases: HashMap<&str, u64> = HashMap::new();
  for map in maps {
    if let Some(path) = map.pathname.as_deref().filter(|p| selected.contains(p)) {
      let entry = bases.entry(path).or_insert(map.address.0 as u64);
      if (map.address.0 as u64) < *entry {
        *entry = map.address.0 as u64;
      }
    }
  }
  maps
    .iter()
    .filter(|m| m.perms.contains('x') && m.size() > 0 && m.pathname.as_deref().is_some_and(|p| selected.contains(p)))
    .map(|m| {
      let start = m.address.0 as u64;
      let end = m.address.1 as u64;
      let base = m.pathname.as_deref().and_then(|p| bases.get(p)).copied().unwrap_or(start);
      ExecutableRange { start, end, bitness: read_bitness(base, read, fallback_bitness), path: m.pathname.clone() }
    })
    .collect()
}

pub fn executable_ranges_for_modules<R>(maps: &[MemoryMap], modules: &[ModuleSpan], fallback_bitness: u32, read: &mut R) -> Vec<ExecutableRange>
where
  R: FnMut(u64, usize) -> Result<Vec<u8>, String>,
{
  maps
    .iter()
    .filter(|m| m.perms.contains('x') && m.size() > 0)
    .filter_map(|m| {
      let start = m.address.0 as u64;
      let end = m.address.1 as u64;
      let span = modules.iter().find(|span| {
        (span.start <= start && start < span.end)
          || span.path.as_deref().zip(m.pathname.as_deref()).is_some_and(|(a, b)| a == b)
      })?;
      let base = if span.start <= start && start < span.end {
        span.start
      } else {
        maps
          .iter()
          .filter(|other| other.pathname == m.pathname)
          .map(|other| other.address.0 as u64)
          .min()
          .unwrap_or(start)
      };
      Some(ExecutableRange { start, end, bitness: read_bitness(base, read, fallback_bitness), path: m.pathname.clone() })
    })
    .collect()
}

pub fn module_ranges<R>(address: u64, maps: &[MemoryMap], fallback_bitness: u32, read: &mut R) -> Option<ModuleRangeSet>
where
  R: FnMut(u64, usize) -> Result<Vec<u8>, String>,
{
  let containing = maps.iter().find(|m| {
    let start = m.address.0 as u64;
    let end = m.address.1 as u64;
    start <= address && address < end
  })?;
  let selected: Vec<&MemoryMap> = match containing.pathname.as_deref() {
    Some(path) => maps.iter().filter(|m| m.pathname.as_deref() == Some(path)).collect(),
    None => vec![containing],
  };
  let base = selected.iter().map(|m| m.address.0 as u64).min().unwrap_or(containing.address.0 as u64);
  let bitness = read_bitness(base, read, fallback_bitness);
  let ranges = selected
    .into_iter()
    .filter(|m| m.perms.contains('x') && m.size() > 0)
    .map(|m| ExecutableRange {
      start: m.address.0 as u64,
      end: m.address.1 as u64,
      bitness,
      path: m.pathname.clone(),
    })
    .collect();
  Some(ModuleRangeSet { name: containing.pathname.clone(), bitness, ranges })
}

fn read_bitness<R>(base: u64, read: &mut R, fallback: u32) -> u32
where
  R: FnMut(u64, usize) -> Result<Vec<u8>, String>,
{
  let Ok(header) = read(base, 64) else { return fallback };
  if header.len() >= 24 && header.starts_with(b"MZ") {
    let pe_off = u32::from_le_bytes([header[0x3c], header[0x3d], header[0x3e], header[0x3f]]) as u64;
    if let Ok(pe) = read(base.wrapping_add(pe_off), 24) {
      if pe.len() >= 6 && pe.starts_with(b"PE\0\0") {
        return match u16::from_le_bytes([pe[4], pe[5]]) {
          0x014c => 32,
          0x8664 => 64,
          _ => fallback,
        };
      }
    }
  }
  if header.len() >= 5 && header.starts_with(b"\x7fELF") {
    return match header[4] {
      1 => 32,
      2 => 64,
      _ => fallback,
    };
  }
  fallback
}

pub fn code_refs<R>(target: u64, ranges: &[ExecutableRange], read: &mut R) -> XrefScan
where
  R: FnMut(u64, usize) -> Result<Vec<u8>, String>,
{
  let mut refs = Vec::new();
  let mut skipped = Vec::new();
  let mut seen = HashSet::new();
  scan_ranges(ranges, read, &mut skipped, &mut |_, _| {}, |range, instr, bytes, ip| {
    collect_refs(target, instr, bytes, range.bitness, ip, &mut refs, &mut seen);
  });
  refs.sort_by(|a, b| (a.from, a.to, a.kind as u8).cmp(&(b.from, b.to, b.kind as u8)));
  XrefScan { module: None, refs, skipped }
}

pub fn all_code_refs<R>(ranges: &[ExecutableRange], read: &mut R) -> XrefScan
where
  R: FnMut(u64, usize) -> Result<Vec<u8>, String>,
{
  all_code_refs_with_progress(ranges, read, |_, _| {})
}

pub fn all_code_refs_with_progress<R, P>(ranges: &[ExecutableRange], read: &mut R, mut progress: P) -> XrefScan
where
  R: FnMut(u64, usize) -> Result<Vec<u8>, String>,
  P: FnMut(u64, u64),
{
  let mut refs = Vec::new();
  let mut skipped = Vec::new();
  let mut seen = HashSet::new();
  scan_ranges(ranges, read, &mut skipped, &mut progress, |range, instr, bytes, ip| {
    collect_all_refs(instr, bytes, range.bitness, ip, ranges, &mut refs, &mut seen);
  });
  refs.sort_by(|a, b| (a.from, a.to, a.kind as u8).cmp(&(b.from, b.to, b.kind as u8)));
  XrefScan { module: None, refs, skipped }
}

fn scan_ranges<R, F, P>(ranges: &[ExecutableRange], read: &mut R, skipped: &mut Vec<String>, progress: &mut P, mut visit: F)
where
  R: FnMut(u64, usize) -> Result<Vec<u8>, String>,
  F: FnMut(&ExecutableRange, &Instruction, &[u8], u64),
  P: FnMut(u64, u64),
{
  let total: u64 = ranges.iter().map(|range| range.end.saturating_sub(range.start)).sum();
  let mut done = 0u64;
  progress(done, total);
  for range in ranges {
    let mut content = range.start;
    while content < range.end {
      let scan_end = range.end.min(content.saturating_add(CHUNK as u64));
      let read_start = if content == range.start { range.start } else { content.saturating_sub(OVERLAP as u64) };
      let read_end = if scan_end == range.end { range.end } else { scan_end.saturating_add(OVERLAP as u64) };
      let bytes = match read(read_start, (read_end - read_start) as usize) {
        Ok(bytes) => bytes,
        Err(error) => {
          skipped.push(format!("{:#x}-{:#x}: {error}", content, scan_end));
          vec![]
        }
      };
      if !bytes.is_empty() {
        let mut decoder = Decoder::with_ip(range.bitness, &bytes, read_start, DecoderOptions::NONE);
        while decoder.can_decode() {
          let ip = decoder.ip();
          if ip >= scan_end {
            break;
          }
          let instr = decoder.decode();
          if instr.is_invalid() || instr.len() == 0 || ip.saturating_add(instr.len() as u64) > scan_end {
            break;
          }
          let offset = (ip - read_start) as usize;
          visit(range, &instr, &bytes[offset..offset + instr.len() as usize], ip);
        }
      }
      done = done.saturating_add(scan_end.saturating_sub(content));
      progress(done, total);
      content = scan_end;
    }
  }
  progress(total, total);
}

fn collect_refs(
  target: u64,
  instr: &Instruction,
  bytes: &[u8],
  bitness: u32,
  ip: u64,
  refs: &mut Vec<CodeReference>,
  seen: &mut HashSet<(u64, u64, XrefKind)>,
) {
  let from = ip;
  let flow_kind = match instr.flow_control() {
    FlowControl::Call => Some(XrefKind::Call),
    FlowControl::UnconditionalBranch => Some(XrefKind::Jump),
    FlowControl::ConditionalBranch => Some(XrefKind::ConditionalJump),
    _ => None,
  };
  if let Some(kind) = flow_kind {
    let to = instr.near_branch_target();
    if to == target || from == target {
      push_ref(from, to, kind, bytes, bitness, refs, seen);
    }
  }
  for reference in crate::insn::refs_of(instr) {
    let address = reference_address(&reference);
    if address == Some(target) {
      push_ref(from, target, XrefKind::Data, bytes, bitness, refs, seen);
    }
    if from == target {
      if let Some(address) = address {
        push_ref(from, address, XrefKind::Data, bytes, bitness, refs, seen);
      }
    }
  }
}

fn collect_all_refs(
  instr: &Instruction,
  bytes: &[u8],
  bitness: u32,
  ip: u64,
  ranges: &[ExecutableRange],
  refs: &mut Vec<CodeReference>,
  seen: &mut HashSet<(u64, u64, XrefKind)>,
) {
  let from = ip;
  let flow_kind = match instr.flow_control() {
    FlowControl::Call => Some(XrefKind::Call),
    FlowControl::UnconditionalBranch => Some(XrefKind::Jump),
    FlowControl::ConditionalBranch => Some(XrefKind::ConditionalJump),
    _ => None,
  };
  if let Some(kind) = flow_kind {
    push_ref(from, instr.near_branch_target(), kind, bytes, bitness, refs, seen);
  }
  for reference in crate::insn::refs_of(instr) {
    if let Some(address) = reference_address(&reference) {
      if ranges.iter().any(|range| range.start <= address && address < range.end) {
        push_ref(from, address, XrefKind::Data, bytes, bitness, refs, seen);
      }
    }
  }
}

fn reference_address(reference: &crate::insn::MemRef) -> Option<u64> {
  if let Some(ip_rel) = reference.ip_rel {
    Some(ip_rel)
  } else if reference.base == Register::None && reference.index == Register::None {
    Some(reference.disp as u64)
  } else {
    None
  }
}

fn push_ref(
  from: u64,
  to: u64,
  kind: XrefKind,
  bytes: &[u8],
  bitness: u32,
  refs: &mut Vec<CodeReference>,
  seen: &mut HashSet<(u64, u64, XrefKind)>,
) {
  if !seen.insert((from, to, kind)) {
    return;
  }
  let text = crate::disassemble_forward(bytes, from, bitness, DisasmSyntax::default())
    .into_iter()
    .next()
    .map(|d| d.formatted())
    .unwrap_or_default();
  refs.push(CodeReference { from, to, kind, text, bytes: bytes.to_vec(), bitness });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FlowDirection {
  Up,
  Down,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FlowArrow {
  pub from_row: Option<usize>,
  pub to_row: Option<usize>,
  pub from_address: Option<u64>,
  pub to_address: Option<u64>,
  pub direction: FlowDirection,
  pub kind: XrefKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlowGutterCell {
  pub glyph: char,
  pub arrows: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlowGutterDetail {
  pub rows: Vec<Vec<FlowGutterCell>>,
  pub arrows: Vec<FlowArrow>,
}

fn push_arrow_id(ids: &mut Vec<usize>, id: usize) {
  if !ids.contains(&id) {
    ids.push(id);
  }
}

pub fn flow_arrows(instrs: &[DisassembledInstr]) -> Vec<FlowArrow> {
  let rows: HashMap<u64, usize> = instrs.iter().enumerate().map(|(row, i)| (i.address, row)).collect();
  let mut arrows = Vec::new();
  for (row, instr) in instrs.iter().enumerate() {
    let Some(target) = instr.near_branch_target else { continue };
    let kind = match instr.flow_control {
      FlowControl::Call => XrefKind::Call,
      FlowControl::UnconditionalBranch => XrefKind::Jump,
      FlowControl::ConditionalBranch => XrefKind::ConditionalJump,
      _ => continue,
    };
    let to_row = rows.get(&target).copied().filter(|&to| to != row);
    let direction = if target > instr.address { FlowDirection::Down } else { FlowDirection::Up };
    arrows.push(FlowArrow { from_row: Some(row), to_row, from_address: Some(instr.address), to_address: Some(target), direction, kind });
  }
  arrows
}

pub fn flow_arrows_for(refs: &[CodeReference], instrs: &[DisassembledInstr]) -> Vec<FlowArrow> {
  let rows: HashMap<u64, usize> = instrs.iter().enumerate().map(|(row, i)| (i.address, row)).collect();
  let mut arrows = Vec::new();
  for reference in refs {
    let from_row = rows.get(&reference.from).copied();
    let to_row = rows.get(&reference.to).copied().filter(|&to| Some(to) != from_row);
    if from_row.is_none() && to_row.is_none() {
      continue;
    }
    let direction = if reference.to > reference.from { FlowDirection::Down } else { FlowDirection::Up };
    arrows.push(FlowArrow { from_row, to_row, from_address: Some(reference.from), to_address: Some(reference.to), direction, kind: reference.kind });
  }
  arrows
}

fn combined_flow_arrows(refs: &[CodeReference], instrs: &[DisassembledInstr]) -> Vec<FlowArrow> {
  let mut arrows = flow_arrows(instrs);
  arrows.extend(flow_arrows_for(refs, instrs));
  let mut seen = HashSet::new();
  arrows.retain(|arrow| seen.insert((arrow.from_row, arrow.to_row, arrow.from_address, arrow.to_address, arrow.direction, arrow.kind)));
  arrows
}

pub fn flow_gutters(instrs: &[DisassembledInstr]) -> Vec<String> {
  flow_gutters_from_arrows(flow_arrows(instrs), instrs.len())
}

pub fn flow_gutters_for(refs: &[CodeReference], instrs: &[DisassembledInstr]) -> Vec<String> {
  flow_gutters_from_arrows(flow_arrows_for(refs, instrs), instrs.len())
}

pub fn flow_gutters_with_xrefs(refs: &[CodeReference], instrs: &[DisassembledInstr]) -> Vec<String> {
  flow_gutters_with_xrefs_limited(refs, instrs, &[], usize::MAX)
}

pub fn flow_gutters_with_xrefs_limited(refs: &[CodeReference], instrs: &[DisassembledInstr], selected: &[(u64, u64)], route_limit: usize) -> Vec<String> {
  plain_rows(&flow_gutter_detail_with_xrefs_limited(refs, instrs, selected, route_limit))
}

pub fn flow_gutter_detail_with_xrefs(refs: &[CodeReference], instrs: &[DisassembledInstr]) -> FlowGutterDetail {
  flow_gutter_detail_with_xrefs_limited(refs, instrs, &[], usize::MAX)
}

pub fn flow_gutter_detail_with_xrefs_limited(refs: &[CodeReference], instrs: &[DisassembledInstr], selected: &[(u64, u64)], route_limit: usize) -> FlowGutterDetail {
  flow_gutter_detail_from_arrows(combined_flow_arrows(refs, instrs), instrs.len(), selected, route_limit)
}

pub fn flow_gutters_with_xrefs_in_window(refs: &[CodeReference], instrs: &[DisassembledInstr], window_start: usize, window_len: usize) -> Vec<String> {
  plain_rows(&flow_gutter_detail_with_xrefs_in_window(refs, instrs, window_start, window_len))
}

pub fn flow_gutter_detail_with_xrefs_in_window(refs: &[CodeReference], instrs: &[DisassembledInstr], window_start: usize, window_len: usize) -> FlowGutterDetail {
  flow_gutter_detail_with_xrefs_in_window_limited(refs, instrs, window_start, window_len, &[], usize::MAX)
}

pub fn flow_gutter_detail_with_xrefs_in_window_limited(
  refs: &[CodeReference],
  instrs: &[DisassembledInstr],
  window_start: usize,
  window_len: usize,
  selected: &[(u64, u64)],
  route_limit: usize,
) -> FlowGutterDetail {
  let detail = flow_gutter_detail_with_xrefs_limited(refs, instrs, selected, route_limit);
  let start = window_start.min(detail.rows.len());
  let end = start.saturating_add(window_len).min(detail.rows.len());
  FlowGutterDetail { rows: detail.rows[start..end].to_vec(), arrows: detail.arrows }
}

fn plain_rows(detail: &FlowGutterDetail) -> Vec<String> {
  detail.rows.iter().map(|cells| cells.iter().map(|cell| cell.glyph).collect()).collect()
}

fn flow_gutters_from_arrows(arrows: Vec<FlowArrow>, len: usize) -> Vec<String> {
  plain_rows(&flow_gutter_detail_from_arrows(arrows, len, &[], usize::MAX))
}

#[derive(Clone, Copy)]
struct FlowSegment {
  arrow_id: usize,
  start: usize,
  end: usize,
  direction: FlowDirection,
  source_row: Option<usize>,
  destination_row: Option<usize>,
}

fn address_in_ranges(ranges: &[(u64, u64)], addr: u64) -> bool {
  ranges.iter().any(|&(lo, hi)| lo <= addr && addr <= hi)
}

fn route_segments(arrow: &FlowArrow, arrow_id: usize, len: usize, selected: &[(u64, u64)], route_limit: usize) -> Vec<FlowSegment> {
  let limit = route_limit.max(1);
  let expanded = arrow.from_address.is_some_and(|a| address_in_ranges(selected, a)) || arrow.to_address.is_some_and(|a| address_in_ranges(selected, a));
  let segment = |start: usize, end: usize, source_row: Option<usize>, destination_row: Option<usize>| FlowSegment {
    arrow_id,
    start: start.min(end),
    end: start.max(end),
    direction: arrow.direction,
    source_row,
    destination_row,
  };
  match (arrow.from_row, arrow.to_row) {
    (Some(from), Some(to)) => {
      let lo = from.min(to);
      let hi = from.max(to);
      let distance = hi - lo;
      if expanded || distance <= limit {
        return vec![segment(lo, hi, Some(from), Some(to))];
      }
      let source_len = limit.min(distance.saturating_sub(1) / 2);
      let dest_len = limit.min(distance.saturating_sub(source_len + 1));
      if from <= to {
        vec![segment(from, from + source_len, Some(from), None), segment(to.saturating_sub(dest_len), to, None, Some(to))]
      } else {
        vec![segment(from.saturating_sub(source_len), from, Some(from), None), segment(to, to + dest_len, None, Some(to))]
      }
    }
    (Some(from), None) => {
      let (start, end) = if arrow.direction == FlowDirection::Down {
        (from, from.saturating_add(limit).min(len - 1))
      } else {
        (from.saturating_sub(limit), from)
      };
      vec![segment(start, end, Some(from), None)]
    }
    (None, Some(to)) => {
      let (start, end) = if arrow.direction == FlowDirection::Down {
        (to.saturating_sub(limit), to)
      } else {
        (to, to.saturating_add(limit).min(len - 1))
      };
      vec![segment(start, end, None, Some(to))]
    }
    (None, None) => Vec::new(),
  }
}

fn flow_gutter_detail_from_arrows(arrows: Vec<FlowArrow>, len: usize, selected: &[(u64, u64)], route_limit: usize) -> FlowGutterDetail {
  if len == 0 {
    return FlowGutterDetail { rows: Vec::new(), arrows };
  }
  let segments: Vec<FlowSegment> = arrows.iter().enumerate().flat_map(|(id, arrow)| route_segments(arrow, id, len, selected, route_limit)).collect();
  let mut grid = vec![vec![(' ', Vec::new()); GUTTER_LANES]; len];
  let mut marks = vec![(' ', Vec::new()); len];
  let mut source_lanes: Vec<Option<(usize, usize)>> = vec![None; len];
  let mut destination_lanes: Vec<Option<(usize, usize)>> = vec![None; len];
  let mut lane_until = vec![0usize; GUTTER_LANES];
  let mut order: Vec<usize> = (0..segments.len()).collect();
  order.sort_by_key(|&idx| segments[idx].start);
  for idx in order {
    let segment = segments[idx];
    let id = segment.arrow_id;
    let Some(lane) = (0..GUTTER_LANES).find(|&lane| lane_until[lane] <= segment.start) else { continue };
    lane_until[lane] = segment.end.saturating_add(1);
    if let Some(row) = segment.source_row {
      if source_lanes[row].is_none() {
        source_lanes[row] = Some((lane, id));
      }
    }
    if let Some(row) = segment.destination_row {
      if destination_lanes[row].is_none() {
        destination_lanes[row] = Some((lane, id));
      }
      marks[row].0 = '>';
      push_arrow_id(&mut marks[row].1, id);
    }
    for row in segment.start..=segment.end {
      let glyph = if row == segment.start {
        if segment.direction == FlowDirection::Down { '┌' } else { '┐' }
      } else if row == segment.end {
        if segment.direction == FlowDirection::Down { '└' } else { '┘' }
      } else {
        '│'
      };
      if grid[row][lane].0 == ' ' {
        grid[row][lane].0 = glyph;
      }
      push_arrow_id(&mut grid[row][lane].1, id);
    }
  }
  let mut rows = Vec::with_capacity(len);
  for row in 0..len {
    let connector = match (source_lanes[row], destination_lanes[row]) {
      (Some((source, source_id)), Some((destination, destination_id))) => {
        let mut ids = Vec::new();
        push_arrow_id(&mut ids, source_id);
        push_arrow_id(&mut ids, destination_id);
        Some((source.min(destination), ids))
      }
      (Some((lane, id)), None) | (None, Some((lane, id))) => Some((lane, vec![id])),
      (None, None) => None,
    };
    let mut cells = Vec::with_capacity(GUTTER_WIDTH);
    for column in 0..GUTTER_LANES {
      let mut glyph = grid[row][column].0;
      let mut ids = grid[row][column].1.clone();
      if let Some((start_lane, connector_ids)) = &connector {
        if column > *start_lane {
          match glyph {
            ' ' => glyph = '─',
            '│' => glyph = '┼',
            _ => {}
          }
          for id in connector_ids {
            push_arrow_id(&mut ids, *id);
          }
        }
      }
      cells.push(FlowGutterCell { glyph, arrows: ids });
    }
    for _ in 0..GUTTER_CONNECTOR {
      let mut ids = Vec::new();
      let glyph = if let Some((_, connector_ids)) = &connector {
        ids.extend(connector_ids.iter().copied());
        '─'
      } else {
        ' '
      };
      cells.push(FlowGutterCell { glyph, arrows: ids });
    }
    cells.push(FlowGutterCell { glyph: marks[row].0, arrows: marks[row].1.clone() });
    rows.push(cells);
  }
  FlowGutterDetail { rows, arrows }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::{DisassembledInstr, DisasmSyntax};
  use iced_x86::FlowControl;

  fn instr(address: u64, bytes: Vec<u8>, flow_control: FlowControl, target: Option<u64>) -> DisassembledInstr {
    let decoded = crate::disassemble_forward(&bytes, address, 64, DisasmSyntax::default()).into_iter().next().unwrap();
    DisassembledInstr { flow_control, near_branch_target: target, ..decoded }
  }

  #[test]
  fn pe_and_elf_headers_select_the_decoder_bitness() {
    let mut pe = vec![0u8; 0x80];
    pe[0] = b'M';
    pe[1] = b'Z';
    pe[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
    pe[0x40..0x44].copy_from_slice(b"PE\0\0");
    pe[0x44..0x46].copy_from_slice(&0x014cu16.to_le_bytes());
    let elf = [0x7f, b'E', b'L', b'F', 2, 0, 0, 0];
    let maps = vec![
      MemoryMap::new((0x1000, 0x2000), "r-xp", 0, "", 0, Some("app.dll".into()), 0, true),
      MemoryMap::new((0x3000, 0x4000), "r-xp", 0, "", 0, Some("lib.so".into()), 0, true),
    ];
    let mut read = |address: u64, len: usize| -> Result<Vec<u8>, String> {
      Ok(match address {
        0x1000..=0x1080 => {
          let offset = (address - 0x1000) as usize;
          pe[offset..pe.len().min(offset + len)].to_vec()
        }
        0x3000 => elf[..len.min(elf.len())].to_vec(),
        _ => vec![0; len],
      })
    };
    let ranges = executable_ranges(&maps, 64, &mut read);
    assert_eq!(ranges[0].bitness, 32);
    assert_eq!(ranges[1].bitness, 64);
  }

  #[test]
  fn executable_ranges_for_paths_selects_only_chosen_modules() {
    let maps = vec![
      MemoryMap::new((0x1000, 0x2000), "r-xp", 0, "", 0, Some("a.dll".into()), 0, true),
      MemoryMap::new((0x3000, 0x4000), "r-xp", 0, "", 0, Some("b.dll".into()), 0, true),
      MemoryMap::new((0x5000, 0x6000), "rw-p", 0, "", 0, Some("c.dll".into()), 0, true),
    ];
    let mut read = |_address: u64, _len: usize| -> Result<Vec<u8>, String> { Ok(vec![0]) };
    let ranges = executable_ranges_for_paths(&maps, &["b.dll".to_string()], 64, &mut read);
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0].path.as_deref(), Some("b.dll"));
    assert_eq!(ranges[0].start, 0x3000);
  }

  #[test]
  fn executable_ranges_for_modules_includes_pathless_maps_inside_a_module_span() {
    let maps = vec![
      MemoryMap::new((0x400000, 0x401000), "r-xp", 0, "", 0, Some("game.exe".into()), 0, true),
      MemoryMap::new((0x410000, 0x411000), "r-xp", 0, "", 0, None, 0, true),
      MemoryMap::new((0x900000, 0x901000), "r-xp", 0, "", 0, None, 0, true),
    ];
    let spans = [ModuleSpan { path: Some("game.exe".into()), start: 0x400000, end: 0x420000 }];
    let mut read = |_address: u64, _len: usize| -> Result<Vec<u8>, String> { Ok(vec![0]) };
    let ranges = executable_ranges_for_modules(&maps, &spans, 64, &mut read);
    let starts: Vec<u64> = ranges.iter().map(|range| range.start).collect();
    assert_eq!(starts, vec![0x400000, 0x410000]);
  }

  #[test]
  fn module_ranges_select_only_the_containing_module() {
    let maps = vec![
      MemoryMap::new((0x1000, 0x2000), "r-xp", 0, "", 0, Some("a.dll".into()), 0, true),
      MemoryMap::new((0x2000, 0x3000), "rw-p", 0, "", 0, Some("a.dll".into()), 0, true),
      MemoryMap::new((0x4000, 0x5000), "r-xp", 0, "", 0, Some("b.dll".into()), 0, true),
    ];
    let mut read = |_address: u64, _len: usize| -> Result<Vec<u8>, String> { Ok(vec![0]) };
    let module = module_ranges(0x2500, &maps, 64, &mut read).unwrap();
    assert_eq!(module.name.as_deref(), Some("a.dll"));
    assert_eq!(module.ranges.len(), 1);
    assert_eq!(module.ranges[0].start, 0x1000);
    assert!(module_ranges(0x9000, &maps, 64, &mut read).is_none());
  }

  #[test]
  fn code_refs_find_direct_and_data_references() {
    let code = [0xe8, 0x00, 0x00, 0x00, 0x00, 0x8b, 0x05, 0xf5, 0xff, 0xff, 0xff];
    let mut bytes = vec![0x90; 16];
    bytes.extend_from_slice(&code);
    let base = 0x1000u64 - 16;
    let ranges = [ExecutableRange { start: 0x1000, end: 0x1010, bitness: 64, path: None }];
    let mut read = |address: u64, len: usize| -> Result<Vec<u8>, String> {
      let offset = address.saturating_sub(base) as usize;
      Ok(bytes[offset..bytes.len().min(offset + len)].to_vec())
    };
    let to = code_refs(0x1000, &ranges, &mut read);
    assert!(to.refs.iter().any(|r| r.from == 0x1005 && r.to == 0x1000 && r.kind == XrefKind::Data));
    let from = code_refs(0x1000, &ranges, &mut read);
    assert!(from.refs.iter().any(|r| r.from == 0x1000 && r.to == 0x1005 && r.kind == XrefKind::Call));
  }

  #[test]
  fn all_code_refs_collects_branch_and_data_references_without_a_target() {
    let code = [0xe8, 0x00, 0x00, 0x00, 0x00, 0x8b, 0x05, 0xf5, 0xff, 0xff, 0xff];
    let mut bytes = vec![0x90; 16];
    bytes.extend_from_slice(&code);
    let base = 0x1000u64 - 16;
    let ranges = [ExecutableRange { start: 0x1000, end: 0x1010, bitness: 64, path: None }];
    let mut read = |address: u64, len: usize| -> Result<Vec<u8>, String> {
      let offset = address.saturating_sub(base) as usize;
      Ok(bytes[offset..bytes.len().min(offset + len)].to_vec())
    };
    let scan = all_code_refs(&ranges, &mut read);
    assert!(scan.refs.iter().any(|r| r.from == 0x1000 && r.to == 0x1005 && r.kind == XrefKind::Call));
    assert!(scan.refs.iter().any(|r| r.from == 0x1005 && r.to == 0x1000 && r.kind == XrefKind::Data));
  }

  #[test]
  fn all_code_refs_reports_monotonic_progress_to_completion() {
    let code = [0xe8, 0x00, 0x00, 0x00, 0x00];
    let mut bytes = vec![0x90; 16];
    bytes.extend_from_slice(&code);
    let base = 0x1000u64 - 16;
    let ranges = [ExecutableRange { start: 0x1000, end: 0x1010, bitness: 64, path: None }];
    let mut read = |address: u64, len: usize| -> Result<Vec<u8>, String> {
      let offset = address.saturating_sub(base) as usize;
      Ok(bytes[offset..bytes.len().min(offset + len)].to_vec())
    };
    let mut updates = Vec::new();
    all_code_refs_with_progress(&ranges, &mut read, |done, total| updates.push((done, total)));
    let total = 0x10u64;
    assert!(updates.windows(2).all(|pair| pair[0].0 <= pair[1].0));
    assert_eq!(updates.first(), Some(&(0, total)));
    assert_eq!(updates.last(), Some(&(total, total)));
  }

  #[test]
  fn scan_does_not_read_outside_an_executable_range() {
    let ranges = [ExecutableRange { start: 0x1000, end: 0x1005, bitness: 64, path: None }];
    let mut read = |address: u64, len: usize| -> Result<Vec<u8>, String> {
      if address < 0x1000 || address.saturating_add(len as u64) > 0x1005 {
        return Err(format!("read outside range at {address:#x}+{len:#x}"));
      }
      Ok(vec![0xe8, 0, 0, 0, 0])
    };
    let scan = all_code_refs(&ranges, &mut read);
    assert!(scan.skipped.is_empty(), "expected no skipped ranges, got {:?}", scan.skipped);
    assert!(scan.refs.iter().any(|r| r.from == 0x1000 && r.to == 0x1005 && r.kind == XrefKind::Call));
  }

  #[test]
  fn refs_on_a_chunk_boundary_are_not_lost() {
    let base = 0x10000u64;
    let start = base + 16;
    let call_at = start + CHUNK as u64 - 2;
    let mut code = vec![0x90; CHUNK + 96];
    let rel = (0x20000u64.wrapping_sub(call_at + 5)) as i32;
    let offset = (call_at - base) as usize;
    code[offset..offset + 5].copy_from_slice(&[0xe8, rel as u8, (rel >> 8) as u8, (rel >> 16) as u8, (rel >> 24) as u8]);
    let ranges = [ExecutableRange { start, end: start + (CHUNK + 64) as u64, bitness: 64, path: None }];
    let mut read = |address: u64, len: usize| -> Result<Vec<u8>, String> {
      let offset = address.saturating_sub(base) as usize;
      Ok(code[offset..code.len().min(offset + len)].to_vec())
    };
    let scan = code_refs(0x20000, &ranges, &mut read);
    assert!(scan.refs.iter().any(|r| r.from == call_at && r.to == 0x20000 && r.kind == XrefKind::Call));
  }

  #[test]
  fn flow_gutters_route_in_page_and_external_branches() {
    let instrs = vec![
      instr(0x1000, vec![0xeb, 0x02], FlowControl::UnconditionalBranch, Some(0x1004)),
      instr(0x1002, vec![0x90], FlowControl::Next, None),
      instr(0x1003, vec![0x90], FlowControl::Next, None),
      instr(0x1004, vec![0xeb, 0xfa], FlowControl::UnconditionalBranch, Some(0x1000)),
    ];
    let gutters = flow_gutters(&instrs);
    assert_eq!(gutters.len(), 4);
    assert!(gutters[0].contains('┌'));
    assert!(gutters[0].contains('─'));
    assert!(gutters[0].contains('>'));
    assert!(gutters[3].contains('└'));
    assert!(gutters[3].contains('>'));
    assert!(gutters.iter().any(|g| g.contains('│')));
    assert!(!gutters.iter().any(|g| g.contains('↓') || g.contains('↑')));
  }

  #[test]
  fn gutter_marks_destination_and_connects_source() {
    let instrs = vec![
      instr(0x1000, vec![0xeb, 0x02], FlowControl::UnconditionalBranch, Some(0x1004)),
      instr(0x1002, vec![0x90], FlowControl::Next, None),
      instr(0x1004, vec![0xc3], FlowControl::Return, None),
    ];
    let gutters = flow_gutters(&instrs);
    assert_eq!(gutters[0], "┌────── ");
    assert_eq!(gutters[2], "└──────>");
  }

  #[test]
  fn gutters_combine_local_flow_with_scan_xrefs() {
    let instrs = vec![
      instr(0x1000, vec![0xeb, 0x02], FlowControl::UnconditionalBranch, Some(0x1004)),
      instr(0x1002, vec![0x90], FlowControl::Next, None),
      instr(0x1004, vec![0xc3], FlowControl::Return, None),
    ];
    let refs: Vec<CodeReference> = Vec::new();
    let gutters = flow_gutters_with_xrefs(&refs, &instrs);
    assert_eq!(gutters.len(), 3);
    assert!(gutters[0].contains('┌'));
    assert!(gutters[0].contains('─'));
    assert!(!gutters[0].contains('>'));
    assert!(gutters[2].contains('└'));
    assert!(gutters[2].contains('>'));
  }

  #[test]
  fn gutters_can_be_sliced_from_a_larger_context() {
    let instrs = vec![
      instr(0x1000, vec![0xeb, 0x02], FlowControl::UnconditionalBranch, Some(0x1004)),
      instr(0x1002, vec![0x90], FlowControl::Next, None),
      instr(0x1004, vec![0xc3], FlowControl::Return, None),
    ];
    let gutters = flow_gutters_with_xrefs_in_window(&[], &instrs, 1, 2);
    assert_eq!(gutters.len(), 2);
    assert!(gutters[0].contains('│'));
    assert!(gutters[1].contains('>'));
  }

  #[test]
  fn gutters_use_xrefs_from_the_scan() {
    let instrs = vec![
      instr(0x1000, vec![0x90], FlowControl::Next, None),
      instr(0x1001, vec![0x90], FlowControl::Next, None),
      instr(0x1002, vec![0x90], FlowControl::Next, None),
    ];
    let refs = vec![
      CodeReference { from: 0x1000, to: 0x1002, kind: XrefKind::Call, text: String::new(), bytes: Vec::new(), bitness: 64 },
      CodeReference { from: 0x9000, to: 0x1001, kind: XrefKind::Data, text: String::new(), bytes: Vec::new(), bitness: 64 },
    ];
    let gutters = flow_gutters_for(&refs, &instrs);
    assert_eq!(gutters.len(), 3);
    assert!(gutters[0].contains('┌'));
    assert!(gutters[0].contains('─'));
    assert!(gutters[2].contains('└'));
    assert_eq!(gutters.iter().filter(|g| g.contains('>')).count(), 2);
    assert!(!gutters.iter().any(|g| g.contains('↓') || g.contains('↑')));
  }

  #[test]
  fn connectors_cross_occupied_lanes_with_a_crossing_glyph() {
    let instrs = vec![
      instr(0x1000, vec![0x90], FlowControl::Next, None),
      instr(0x1002, vec![0x78, 0x08], FlowControl::ConditionalBranch, Some(0x100c)),
      instr(0x1004, vec![0xeb, 0xfa], FlowControl::UnconditionalBranch, Some(0x1000)),
      instr(0x1006, vec![0x90], FlowControl::Next, None),
      instr(0x1008, vec![0x90], FlowControl::Next, None),
      instr(0x100c, vec![0x90], FlowControl::Next, None),
    ];
    let gutters = flow_gutters(&instrs);
    assert!(gutters[2].starts_with("┘┼─────"), "expected a crossing, got {:?}", gutters[2]);
  }

  #[test]
  fn unselected_xref_routes_are_limited_but_selected_routes_are_full() {
    let instrs: Vec<DisassembledInstr> = (0..41).map(|i| instr(0x1000 + i, vec![0x90], FlowControl::Next, None)).collect();
    let refs = vec![
      CodeReference { from: 0x1000, to: 0x1028, kind: XrefKind::Call, text: String::new(), bytes: Vec::new(), bitness: 64 },
    ];

    let limited = flow_gutters_with_xrefs_limited(&refs, &instrs, &[], 5);
    assert!(limited[0].contains('┌'));
    assert!(limited[5].contains('└'));
    assert!(limited[10].chars().take(GUTTER_LANES).all(|c| c == ' '));
    assert!(limited[40].contains('>'));

    let selected = flow_gutters_with_xrefs_limited(&refs, &instrs, &[(0x1000, 0x1000)], 5);
    assert!(selected[20].chars().take(GUTTER_LANES).any(|c| c != ' '));
    assert!(selected[40].contains('>'));
  }

  #[test]
  fn gutter_detail_keeps_arrow_endpoints_and_cell_ownership() {
    let instrs = vec![
      instr(0x1000, vec![0x90], FlowControl::Next, None),
      instr(0x1002, vec![0x90], FlowControl::Next, None),
      instr(0x1004, vec![0xeb, 0xfa], FlowControl::UnconditionalBranch, Some(0x1000)),
    ];
    let detail = flow_gutter_detail_with_xrefs(&[], &instrs);
    let up = detail.arrows.iter().position(|a| a.from_address == Some(0x1004) && a.to_address == Some(0x1000)).unwrap();
    assert!(detail.rows[1][0].arrows.contains(&up));
    assert!(detail.rows[2][0].arrows.contains(&up));
  }
}
