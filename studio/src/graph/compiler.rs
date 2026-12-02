use std::collections::HashSet;
use shm_abi::{OVERLAY_MAX_SHAPES, OverlayShape, ShapeKind};

use super::{Graph, Node, NodeId, eval::{EvalContext, evaluate}};

#[derive(Clone, Debug, Default)]
pub struct CompileResult {
  pub shapes: Vec<OverlayShape>,
  pub truncated: bool,
  pub errors: Vec<String>,
}

pub fn compile(graph: &Graph, ctx: &EvalContext) -> CompileResult {
  compile_with_layers(graph, ctx, &[])
}

pub fn compile_with_layers(graph: &Graph, ctx: &EvalContext, layers: &[(u64, bool)]) -> CompileResult {
  let mut errors = Vec::new();
  let disabled: HashSet<u64> = layers.iter().filter(|(_, enabled)| !*enabled).map(|(id, _)| *id).collect();
  let is_off = |node: &Node| disabled.contains(&node.layer_id);
  for node in &graph.nodes {
    if is_off(node) {
      continue;
    }
    if node.kind.starts_with("draw/") && node.outputs.is_empty() {
      errors.push(format!("draw node {} has no output port", node.title));
    }
  }
  let mut filtered = graph.clone();
  filtered.nodes.retain(|n| !is_off(n));
  let live: HashSet<NodeId> = filtered.nodes.iter().map(|n| n.id).collect();
  filtered.links.retain(|l| live.contains(&l.from_node) && live.contains(&l.to_node));
  let mut shapes = evaluate(&filtered, ctx);
  let truncated = shapes.len() > OVERLAY_MAX_SHAPES;
  shapes.truncate(OVERLAY_MAX_SHAPES);
  for s in &mut shapes {
    if s.point_count as usize > s.points.len() {
      s.point_count = s.points.len() as u32;
    }
  }
  CompileResult { shapes, truncated, errors }
}

pub fn shape_kind_name(kind: u32) -> &'static str {
  match kind {
    0 => "Pen",
    1 => "Line",
    2 => "Rect",
    3 => "Ellipse",
    4 => "Arrow",
    5 => "Highlight",
    6 => "Text",
    _ => "Erase",
  }
}

pub fn kinds() -> Vec<(u32, &'static str)> {
  (0..8).map(|k| (k, shape_kind_name(k))).collect()
}

pub fn default_shape(kind: ShapeKind) -> OverlayShape {
  let mut s = OverlayShape::default();
  s.kind = kind as u32;
  s
}
