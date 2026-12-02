use shm_abi::OverlayState;

use crate::model::StudioState;
use crate::ops::StudioOp;

#[derive(Clone, Debug)]
pub struct SceneSnapshot {
  pub seq: u64,
  pub shapes: Vec<shm_abi::OverlayShape>,
}

impl SceneSnapshot {
  pub fn of(state: &StudioState) -> Self {
    let seq = match state.page {
      crate::model::Page::Graph => state.compiled().shapes.len() as u64,
      crate::model::Page::Freehand => state.doc.seq,
    };
    Self { seq, shapes: state.output_shapes().to_vec() }
  }
}

#[derive(Default)]
pub struct StudioClient {
  pending: Vec<StudioOp>,
}

impl StudioClient {
  pub fn new() -> Self {
    Self::default()
  }

  pub fn queue(&mut self, op: StudioOp) {
    self.pending.push(op);
  }

  pub fn drain(&mut self) -> Vec<StudioOp> {
    std::mem::take(&mut self.pending)
  }

  pub fn poll_snapshot(_state: &OverlayState) -> Option<SceneSnapshot> {
    None
  }
}
