//! Pointer scanning: build a pointer map, search it for chains to a value,
//! rescan the chains, save and load maps, and discover chains directly from
//! hardware watchpoints.
//!
//! The engine is split by *job*, and each job has exactly one owner:
//!
//! * [`region`] — the region table and its restart-stable anchors
//! * [`edge`] — pointer edges and the reverse index over them
//! * [`path`] — the path value shared by results, saved rows and the UI
//! * [`build`] — one pass over the target producing the edge set
//! * [`search`] — breadth-first chain search over the index
//! * [`rescan`] — re-validate chains against the live target
//! * [`reverse`] — "who holds this value", without a map
//! * [`file`] — the on-disk format
//! * [`chain`] — watchpoint-driven chain discovery
//!
//! Everything reads through the selected operation mode via `mm`, so a map built
//! in External mode behaves identically in Internal mode and vice versa.

pub mod build;
pub mod chain;
pub mod edge;
pub mod file;
pub mod path;
pub mod region;
pub mod rescan;
pub mod reverse;
pub mod search;

pub use build::{BuildOptions, BuildProgress, BuildReport, PointerMap, SkippedRegion, build};
pub use chain::{ChainSighting, ChainStep, DiscoverOptions, DiscoverReport, discover};
pub use edge::{Edge, Holder, PointerIndex};
pub use path::{PathBase, PointerPath, rank};
pub use region::{Region, RegionAnchor, RegionFilter, RegionSet};
pub use rescan::{RescanOptions, RescanReport, rescan};
pub use reverse::{ReverseReport, holders_of};
pub use search::{SearchOptions, SearchReport, SearchResult, search};
