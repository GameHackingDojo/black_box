use shm_abi::OverlayShape;

use crate::graph::NodeId;
use crate::model::Page;

#[derive(Clone, Debug)]
pub enum StudioOp {
  Add(OverlayShape),
  RemoveLast,
  Clear,
  Undo,
  Redo,
  SetTool(u32),
  SetColor(u32),
  SetWidth(f32),
  Select(Option<usize>),
  SelectNode(Option<NodeId>),
  SetPage(Page),
}
