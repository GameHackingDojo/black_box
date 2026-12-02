//! ImGui UI backend.
//!
//! The panel's implementation is [`crate::model`] -- the one owner of the frame,
//! the caches and the draw calls.  What is named here is the toolkit path, so a
//! second backend can be selected by the same `ui::<toolkit>` shape without the
//! implementation existing twice.

pub mod model {
  pub use crate::model::*;
}

pub use crate::model::*;
