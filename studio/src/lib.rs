//! Host-side studio logic (all logic lives here).
//! Muramasa is merely a GUI layer consuming this API.

pub mod ops;
pub mod client;
pub mod model;
pub mod graph;
pub mod presets;

pub use ops::*;
pub use client::*;
pub use model::*;
pub use graph::*;
pub use presets::*;

pub use scene::{make_shape, shape_bounds};
pub use shm_abi::{OverlayShape, ShapeKind};
