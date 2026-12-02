//! Device-bound pixel production only.
//!
//! `gpu` takes a `Frame` (textured triangle meshes + clip rects + extent)
//! and draws it. It knows nothing about `shm_abi`, `scene`, UI toolkits,
//! or the overlay protocol.

pub mod types;
pub mod mock;

#[cfg(feature = "gl")]
pub mod gl;

#[cfg(feature = "vk")]
pub mod vk;

#[cfg(feature = "d3d8")]
pub mod d3d8;

#[cfg(feature = "d3d9")]
pub mod d3d9;

#[cfg(feature = "d3d10")]
pub mod d3d10;

#[cfg(feature = "d3d11")]
pub mod d3d11;

#[cfg(feature = "d3d12")]
pub mod d3d12;

#[cfg(feature = "metal")]
pub mod metal;

pub use types::*;
