//! Scanner range selection: presets, explicit entries and their resolution.
//!
//! A preset is a live rule over the target's current maps, never a frozen list
//! of addresses or module names. Persisting the rule is what lets a scan opened
//! in an earlier session pick up modules that were loaded later, at new
//! addresses, the next time it resolves its ranges.

use common::Process;
use mm::MapsGroup;
use std::path::Path;

/// Special (non-module) memory areas that move between process runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SpecialRange {
    Heap,
    Stack,
}

/// One persisted range entry. `Module` accepts either a full map pathname or a
/// file name; `Custom` is a hardcoded address range used verbatim.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RangeEntry {
    Module(String),
    Special(SpecialRange),
    Custom { start: usize, end: usize },
}

/// A named, dynamically evaluated group of ranges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RangePreset {
    All,
    AllNative,
    AllNativeHeap,
    AllNativeHeapStack,
    Heap,
    HeapStack,
    Stack,
}

/// The kind of a generated [`RangeGroup`]. Presets are expressed in kinds so
/// they stay meaningful when a target loads or unloads individual modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RangeKind {
    Native,
    External,
    Heap,
    Stack,
}

/// A current group of maps as offered to the user. `key` is the identity used
/// when a group is frozen into an explicit `RangeEntry`; `label` is display only.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RangeGroup {
    pub key: String,
    pub label: String,
    pub kind: RangeKind,
    pub regions: Vec<(usize, usize)>,
}

/// Everything a scan needs to re-derive its ranges: an optional preset plus
/// explicit additions. `None` means no preset — only `entries` apply.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RangeSelection {
    pub preset: Option<RangePreset>,
    pub entries: Vec<RangeEntry>,
}

impl Default for RangeSelection {
    fn default() -> Self {
        Self { preset: None, entries: Vec::new() }
    }
}

impl RangeSelection {
    pub fn preset(preset: RangePreset) -> Self {
        Self { preset: Some(preset), entries: Vec::new() }
    }

    pub fn custom(entries: Vec<RangeEntry>) -> Self {
        Self { preset: None, entries }
    }

    /// A preset with hand-entered ranges on top of it.
    pub fn with_custom(preset: RangePreset, entries: Vec<RangeEntry>) -> Self {
        Self { preset: Some(preset), entries }
    }
}

/// A map snapshot as used by the pure resolution functions.
pub type RangeMap = (Option<String>, (usize, usize));

/// Every preset, in the order a selector should show them.
pub const ALL_PRESETS: [RangePreset; 7] = [
    RangePreset::All,
    RangePreset::AllNative,
    RangePreset::AllNativeHeap,
    RangePreset::AllNativeHeapStack,
    RangePreset::Heap,
    RangePreset::HeapStack,
    RangePreset::Stack,
];

/// The kinds a preset covers. Kept in one place so the UI's checkboxes and the
/// resolver cannot drift apart.
pub fn preset_kinds(preset: RangePreset) -> &'static [RangeKind] {
    use RangeKind::{External, Heap, Native, Stack};
    match preset {
        RangePreset::All => &[Native, External, Heap, Stack],
        RangePreset::AllNative => &[Native],
        RangePreset::AllNativeHeap => &[Native, Heap],
        RangePreset::AllNativeHeapStack => &[Native, Heap, Stack],
        RangePreset::Heap => &[Heap],
        RangePreset::HeapStack => &[Heap, Stack],
        RangePreset::Stack => &[Stack],
    }
}

/// The preset exactly equal to a set of enabled kinds, or `None` for Custom.
pub fn preset_for_kinds(kinds: &[RangeKind]) -> Option<RangePreset> {
    if kinds.is_empty() {
        return None;
    }
    ALL_PRESETS.into_iter().find(|p| {
        let want = preset_kinds(*p);
        want.iter().all(|k| kinds.contains(k)) && kinds.iter().all(|k| want.contains(k))
    })
}

/// Group a map snapshot into heap / stack / native / external rows.
///
/// `main_dir` is the directory of the main module: modules under it are native,
/// all other file-backed maps are external. Bracketed areas other than heap,
/// anon and stack are not offered, matching the scanner's existing behaviour.
pub fn classify_maps(maps: &[RangeMap], main_dir: Option<&Path>) -> Vec<RangeGroup> {
    let mut heap = Vec::new();
    let mut stack = Vec::new();
    let mut grouped: std::collections::HashMap<String, Vec<(usize, usize)>> = std::collections::HashMap::new();
    for (pathname, addr) in maps {
        match pathname.as_deref() {
            Some(p) if p.starts_with("[heap]") => heap.push(*addr),
            Some(p) if p.starts_with("[stack]") => stack.push(*addr),
            Some(p) if p.starts_with("[anon") => heap.push(*addr),
            Some(p) if p.starts_with('[') => {}
            Some(p) => grouped.entry(p.to_string()).or_default().push(*addr),
            None => heap.push(*addr),
        }
    }
    let mut native = Vec::new();
    let mut external = Vec::new();
    for (path, regions) in grouped {
        let label = Path::new(&path).file_name().map(|f| f.to_string_lossy().into_owned()).unwrap_or_else(|| path.clone());
        let is_native = Path::new(&path)
            .parent()
            .is_some_and(|p| main_dir.is_some_and(|md| p == md || p.starts_with(md)));
        let group = RangeGroup { key: path, label, kind: if is_native { RangeKind::Native } else { RangeKind::External }, regions };
        if is_native {
            native.push(group);
        } else {
            external.push(group);
        }
    }
    let by_label = |a: &RangeGroup, b: &RangeGroup| a.label.cmp(&b.label).then_with(|| a.key.cmp(&b.key));
    native.sort_by(by_label);
    external.sort_by(by_label);

    let mut rows = Vec::new();
    if !heap.is_empty() {
        rows.push(RangeGroup {
            key: "[heap]".into(),
            label: "[heap]".into(),
            kind: RangeKind::Heap,
            regions: heap,
        });
    }
    if !stack.is_empty() {
        rows.push(RangeGroup {
            key: "[stack]".into(),
            label: "[stack]".into(),
            kind: RangeKind::Stack,
            regions: stack,
        });
    }
    rows.extend(native);
    rows.extend(external);
    rows
}

/// Resolve explicit entries against a map snapshot. Pure and unit-testable.
pub fn resolve_range_entries(entries: &[RangeEntry], maps: &[RangeMap]) -> Vec<(usize, usize)> {
    let file_name = |p: &str| -> Option<String> {
        Path::new(p).file_name().map(|f| f.to_string_lossy().into_owned())
    };
    let mut out: Vec<(usize, usize)> = Vec::new();
    for entry in entries {
        match entry {
            RangeEntry::Module(name) => {
                for (pathname, addr) in maps {
                    if let Some(p) = pathname {
                        if p == name || file_name(p).as_deref() == Some(name.as_str()) {
                            out.push(*addr);
                        }
                    }
                }
            }
            RangeEntry::Special(SpecialRange::Heap) => {
                for (pathname, addr) in maps {
                    let is_heap = match pathname {
                        Some(p) if p.starts_with("[heap]") || p.starts_with("[anon") => true,
                        Some(_) => false,
                        None => true,
                    };
                    if is_heap {
                        out.push(*addr);
                    }
                }
            }
            RangeEntry::Special(SpecialRange::Stack) => {
                for (pathname, addr) in maps {
                    if pathname.as_deref().is_some_and(|p| p.starts_with("[stack]")) {
                        out.push(*addr);
                    }
                }
            }
            RangeEntry::Custom { start, end } => out.push((*start, *end)),
        }
    }
    out
}

/// Resolve a selection against one map snapshot. Pure and unit-testable.
pub fn resolve_groups(groups: &[RangeGroup], maps: &[RangeMap], selection: &RangeSelection) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    if let Some(preset) = selection.preset {
        let kinds = preset_kinds(preset);
        for group in groups {
            if kinds.contains(&group.kind) {
                out.extend(group.regions.iter().copied());
            }
        }
    }
    out.extend(resolve_range_entries(&selection.entries, maps));
    out.sort_unstable();
    out.dedup();
    out
}

/// Sort and merge overlapping/adjacent ranges into a minimal, non-overlapping list.
pub fn merge_ranges(ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if ranges.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<(usize, usize)> = ranges.to_vec();
    sorted.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in sorted {
        if s >= e {
            continue;
        }
        if let Some(last) = merged.last_mut() {
            if s <= last.1 {
                last.1 = last.1.max(e);
                continue;
            }
        }
        merged.push((s, e));
    }
    merged
}

/// Whether a `[addr, addr + size)` span fits wholly inside the selected ranges.
/// No ranges means unrestricted, matching an initial scan with no address window.
pub fn span_in_ranges(addr: usize, size: usize, ranges: &[(usize, usize)]) -> bool {
    if ranges.is_empty() {
        return true;
    }
    let end = addr.saturating_add(size);
    ranges.iter().any(|&(s, e)| addr >= s && end <= e)
}

/// The parts of `[addr, addr + size)` that intersect the selected ranges,
/// returned as offsets into the original span. No ranges means the whole span.
pub fn window_intersections(addr: usize, size: usize, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
    if ranges.is_empty() {
        return if size == 0 { Vec::new() } else { vec![(0, size)] };
    }
    let end = addr.saturating_add(size);
    let mut out: Vec<(usize, usize)> = ranges
        .iter()
        .filter_map(|&(s, e)| {
            let a = addr.max(s);
            let b = end.min(e);
            (a < b && b >= addr).then(|| (a - addr, b - addr))
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Current range groups for `proc`, from a freshly refreshed map snapshot.
pub fn range_groups(proc: &Process) -> Result<Vec<RangeGroup>, String> {
    let maps = fresh_maps(proc)?;
    let main_dir = main_module_dir(proc);
    Ok(classify_maps(&maps, main_dir.as_deref()))
}

/// Resolve a persisted selection against the target's current maps.
pub fn resolve_selection(proc: &Process, selection: &RangeSelection) -> Result<Vec<(usize, usize)>, String> {
    let maps = fresh_maps(proc)?;
    let main_dir = main_module_dir(proc);
    Ok(resolve_groups(&classify_maps(&maps, main_dir.as_deref()), &maps, selection))
}

fn main_module_dir(proc: &Process) -> Option<std::path::PathBuf> {
    pm::ModuleInfo::main_module(*proc)
        .ok()
        .and_then(|m| m.path)
        .and_then(|p| Path::new(&p).parent().map(|d| d.to_path_buf()))
}

/// Resolve explicit entries only, for callers that have no preset.
pub fn resolve_ranges(proc: &Process, entries: &[RangeEntry]) -> Result<Vec<(usize, usize)>, String> {
    resolve_selection(proc, &RangeSelection::custom(entries.to_vec()))
}

fn fresh_maps(proc: &Process) -> Result<Vec<RangeMap>, String> {
    // Same freshness rule as the scan itself: module ranges must be resolved
    // against the process's CURRENT layout, not the attach-time snapshot.
    if let Err(e) = mm::refresh_maps(proc, std::time::Duration::from_secs(5)) {
        eprintln!("[scan] range resolve: maps refresh skipped ({e})");
    }
    let maps = mm::maps(proc, MapsGroup::Used).map_err(|e| format!("maps: {e}"))?;
    Ok(maps.iter().map(|m| (m.pathname.clone(), m.address)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn maps() -> Vec<RangeMap> {
        vec![
            (Some("/opt/game/game.exe".into()), (0x1000, 0x2000)),
            (Some("/opt/game/libnative.so".into()), (0x2000, 0x3000)),
            (Some("/usr/lib/libc.so.6".into()), (0x4000, 0x5000)),
            (Some("[heap]".into()), (0x6000, 0x7000)),
            (Some("[anon:foo]".into()), (0x7000, 0x8000)),
            (Some("[stack]".into()), (0x9000, 0xA000)),
            (None, (0xB000, 0xC000)),
        ]
    }

    fn groups() -> Vec<RangeGroup> {
        classify_maps(&maps(), Some(std::path::Path::new("/opt/game")))
    }

    #[test]
    fn groups_are_classified_by_main_module_directory() {
        let rows = groups();
        let kinds: Vec<_> = rows.iter().map(|r| (r.kind, r.label.as_str())).collect();
        assert_eq!(
            kinds,
            vec![
                (RangeKind::Heap, "[heap]"),
                (RangeKind::Stack, "[stack]"),
                (RangeKind::Native, "game.exe"),
                (RangeKind::Native, "libnative.so"),
                (RangeKind::External, "libc.so.6"),
            ]
        );
        assert!(rows[0].regions.contains(&(0x7000, 0x8000)), "anon maps are heap");
        assert!(rows[0].regions.contains(&(0xB000, 0xC000)), "unnamed maps are heap");
    }

    #[test]
    fn every_preset_selects_exactly_its_kinds() {
        let rows = groups();
        let all = |p| resolve_groups(&rows, &maps(), &RangeSelection::preset(p));
        assert_eq!(all(RangePreset::All).len(), 7);
        assert_eq!(all(RangePreset::AllNative), vec![(0x1000, 0x2000), (0x2000, 0x3000)]);
        assert_eq!(all(RangePreset::Heap), vec![(0x6000, 0x7000), (0x7000, 0x8000), (0xB000, 0xC000)]);
        assert_eq!(all(RangePreset::Stack), vec![(0x9000, 0xA000)]);
        assert_eq!(all(RangePreset::HeapStack).len(), 4);
        assert_eq!(all(RangePreset::AllNativeHeap).len(), 5);
        assert_eq!(all(RangePreset::AllNativeHeapStack).len(), 6);
    }

    #[test]
    fn preset_for_kinds_is_exact() {
        assert_eq!(preset_for_kinds(&[]), None);
        assert_eq!(preset_for_kinds(&[RangeKind::Native, RangeKind::Heap]), Some(RangePreset::AllNativeHeap));
        assert_eq!(preset_for_kinds(&[RangeKind::Heap, RangeKind::Native]), Some(RangePreset::AllNativeHeap));
        assert_eq!(preset_for_kinds(&[RangeKind::Native]), Some(RangePreset::AllNative));
        assert_eq!(preset_for_kinds(&[RangeKind::Native, RangeKind::Heap, RangeKind::External]), None);
    }

    #[test]
    fn preset_and_custom_entries_combine() {
        let selection = RangeSelection::with_custom(
            RangePreset::AllNative,
            vec![
                RangeEntry::Module("/usr/lib/libc.so.6".into()),
                RangeEntry::Custom { start: 0xF000, end: 0xF500 },
            ],
        );
        assert_eq!(
            resolve_groups(&groups(), &maps(), &selection),
            vec![(0x1000, 0x2000), (0x2000, 0x3000), (0x4000, 0x5000), (0xF000, 0xF500)]
        );
    }

    #[test]
    fn a_preset_follows_new_maps_and_new_addresses() {
        let selection = RangeSelection::preset(RangePreset::AllNative);
        let before = resolve_groups(&groups(), &maps(), &selection);
        let mut changed = maps();
        changed[0].1 = (0x10000, 0x11000);
        changed.push((Some("/opt/game/late.so".into()), (0x12000, 0x13000)));
        let after = resolve_groups(&classify_maps(&changed, Some(std::path::Path::new("/opt/game"))), &changed, &selection);
        assert_eq!(before, vec![(0x1000, 0x2000), (0x2000, 0x3000)]);
        assert_eq!(after, vec![(0x2000, 0x3000), (0x10000, 0x11000), (0x12000, 0x13000)]);
    }

    #[test]
    fn custom_only_selection_ignores_all_generated_groups() {
        let selection = RangeSelection::custom(vec![RangeEntry::Custom { start: 1, end: 2 }]);
        assert_eq!(resolve_groups(&groups(), &maps(), &selection), vec![(1, 2)]);
    }

    #[test]
    fn explicit_entries_resolve_by_file_name_or_full_path() {
        let maps: Vec<RangeMap> = vec![
            (Some("/usr/lib/libc.so.6".into()), (0x1000, 0x2000)),
            (Some("/usr/lib/libc.so.6".into()), (0x3000, 0x4000)),
            (Some("[heap]".into()), (0x7000, 0x8000)),
            (Some("[anon]".into()), (0x9000, 0xA000)),
            (Some("[stack]".into()), (0xB000, 0xC000)),
            (None, (0xD000, 0xE000)),
        ];
        let entries = vec![
            RangeEntry::Module("libc.so.6".into()),
            RangeEntry::Special(SpecialRange::Heap),
            RangeEntry::Special(SpecialRange::Stack),
            RangeEntry::Custom { start: 0xF000, end: 0xF500 },
        ];
        assert_eq!(
            resolve_range_entries(&entries, &maps),
            vec![(0x1000, 0x2000), (0x3000, 0x4000), (0x7000, 0x8000), (0x9000, 0xA000), (0xD000, 0xE000), (0xB000, 0xC000), (0xF000, 0xF500)]
        );
        assert_eq!(
            resolve_range_entries(&[RangeEntry::Module("/usr/lib/libc.so.6".into())], &maps),
            vec![(0x1000, 0x2000), (0x3000, 0x4000)]
        );
        assert_eq!(
            resolve_range_entries(&[RangeEntry::Module("libgone.so".into())], &maps),
            Vec::new()
        );
    }

    #[test]
    fn merged_ranges_are_sorted_and_deduplicated() {
        assert_eq!(merge_ranges(&[]), Vec::new());
        assert_eq!(merge_ranges(&[(0x30, 0x40), (0x10, 0x20), (0x20, 0x30)]), vec![(0x10, 0x40)]);
        assert_eq!(merge_ranges(&[(0x10, 0x20), (0x30, 0x40)]), vec![(0x10, 0x20), (0x30, 0x40)]);
    }

    #[test]
    fn span_filter_keeps_only_values_fully_inside_the_ranges() {
        let ranges = merge_ranges(&[(0x100, 0x110), (0x200, 0x210)]);
        assert!(span_in_ranges(0x104, 4, &ranges));
        assert!(span_in_ranges(0x20c, 4, &ranges));
        assert!(!span_in_ranges(0x10e, 4, &ranges), "a value crossing the end does not fit");
        assert!(!span_in_ranges(0x180, 4, &ranges));
        assert!(span_in_ranges(0x180, 4, &[]), "no ranges means unrestricted");
    }

    #[test]
    fn window_intersections_trim_a_snapshot_to_the_selected_ranges() {
        let ranges = merge_ranges(&[(0x100, 0x108), (0x110, 0x118)]);
        assert_eq!(window_intersections(0x100, 0x20, &ranges), vec![(0, 8), (0x10, 0x18)]);
        assert_eq!(window_intersections(0x80, 0x20, &ranges), Vec::new());
        assert_eq!(window_intersections(0x180, 0x20, &ranges), Vec::new());
        assert_eq!(window_intersections(0x100, 0x20, &[]), vec![(0, 0x20)]);
    }
}
