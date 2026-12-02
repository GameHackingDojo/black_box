use std::collections::{HashMap, HashSet};
use serde::{Deserialize, Serialize};
use scene::{Doc, History};
use shm_abi::{OverlayShape, ShapeKind};

use crate::graph::{
  CompileResult, EvalContext, Graph, Link, Node, NodeId, NODE_DEFS, Port, PortDir, PortId, PortType, Value, compile_with_layers, constant_output, make_node,
};
use crate::ops::StudioOp;

const fn rgb(r: u8, g: u8, b: u8) -> u32 {
  u32::from_le_bytes([r, g, b, 0xFF])
}

pub const LAYER_COLORS: [u32; 10] = [
  rgb(0xE3, 0x6B, 0x5A),
  rgb(0xE8, 0xA3, 0x3D),
  rgb(0x8F, 0xBF, 0x4A),
  rgb(0x3F, 0xB6, 0x7A),
  rgb(0x3F, 0xA9, 0xBF),
  rgb(0x4A, 0x7F, 0xE3),
  rgb(0x8C, 0x6B, 0xE0),
  rgb(0xD4, 0x6B, 0xB4),
  rgb(0xE0, 0x5C, 0x8A),
  rgb(0xB0, 0xB7, 0xC3),
];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct StudioDocument {
  #[serde(default)]
  pub graph: Graph,
  #[serde(default)]
  pub layers: Vec<Layer>,
  #[serde(default, alias = "next_group_id")]
  pub next_layer_id: u64,
  #[serde(default)]
  pub page: Page,
  #[serde(default)]
  pub active_layer: Option<u64>,
}

pub const TOOLS: [(&str, ShapeKind); 8] = [
  ("Pen", ShapeKind::Pen),
  ("Line", ShapeKind::Line),
  ("Rect", ShapeKind::Rect),
  ("Ellipse", ShapeKind::Ellipse),
  ("Arrow", ShapeKind::Arrow),
  ("Highlight", ShapeKind::Highlight),
  ("Text", ShapeKind::Text),
  ("Erase", ShapeKind::Erase),
];

pub fn tool_kind(tool: u32) -> ShapeKind {
  TOOLS.get(tool as usize).map(|t| t.1).unwrap_or(ShapeKind::Pen)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Page {
  #[default]
  Graph,
  Freehand,
}

impl Page {
  pub fn label(self) -> &'static str {
    match self {
      Page::Graph => "Node Graph",
      Page::Freehand => "Freehand",
    }
  }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Layer {
  pub id: u64,
  pub name: String,
  #[serde(default)]
  pub hidden: bool,
  #[serde(default = "default_enabled")]
  pub enabled: bool,
  #[serde(default)]
  pub locked: bool,
  #[serde(default)]
  pub color: u32,
  #[serde(default)]
  pub pan: [f32; 2],
  #[serde(default = "default_zoom")]
  pub zoom: f32,
}

fn default_enabled() -> bool {
  true
}

fn default_zoom() -> f32 {
  1.0
}

#[derive(Clone, Debug)]
pub struct StudioState {
  pub doc: Doc,
  pub history: History,
  pub graph: Graph,
  pub page: Page,
  pub tool: u32,
  pub color: u32,
  pub width: f32,
  pub selected: Option<usize>,
  pub selected_nodes: Vec<NodeId>,
  pub ctx: EvalContext,
  compiled: CompileResult,
  pub layers: Vec<Layer>,
  pub next_layer_id: u64,
  pub active_layer: Option<u64>,
  pub isolated_layer: Option<u64>,
}

impl Default for StudioState {
  fn default() -> Self {
    Self::new()
  }
}

impl StudioState {
  pub fn new() -> Self {
    Self {
      doc: Doc::new(),
      history: History::default(),
      graph: Graph::new(),
      page: Page::Graph,
      tool: 0,
      color: 0xFFFFFFFF,
      width: 2.0,
      selected: None,
      selected_nodes: Vec::new(),
      ctx: EvalContext::default(),
      compiled: CompileResult::default(),
      layers: Vec::new(),
      next_layer_id: 1,
      active_layer: None,
      isolated_layer: None,
    }
  }

  pub fn demo() -> Self {
    let mut state = Self::new();
    state.graph = demo_graph();
    state.refresh();
    state
  }

  pub fn apply(&mut self, op: StudioOp) {
    match op {
      StudioOp::Add(shape) => self.add_shape(shape),
      StudioOp::RemoveLast => self.remove_last_shape(),
      StudioOp::Clear => self.clear_shapes(),
      StudioOp::Undo => self.undo(),
      StudioOp::Redo => self.redo(),
      StudioOp::SetTool(tool) => self.tool = tool,
      StudioOp::SetColor(color) => self.color = color,
      StudioOp::SetWidth(width) => self.width = width,
      StudioOp::Select(idx) => self.selected = idx,
      StudioOp::SelectNode(id) => self.select_only(id),
      StudioOp::SetPage(page) => {
        self.page = page;
        self.refresh();
      }
    }
  }

  pub fn add_shape(&mut self, shape: OverlayShape) {
    self.history.push(self.doc.clone());
    self.doc.add(shape);
    self.selected = self.doc.shapes.len().checked_sub(1);
    self.refresh();
  }

  pub fn remove_last_shape(&mut self) {
    if self.doc.shapes.is_empty() {
      return;
    }
    self.history.push(self.doc.clone());
    self.doc.remove_last();
    self.selected = self.doc.shapes.len().checked_sub(1);
    self.refresh();
  }

  pub fn clear_shapes(&mut self) {
    if self.doc.shapes.is_empty() {
      return;
    }
    self.history.push(self.doc.clone());
    self.doc.clear();
    self.selected = None;
    self.refresh();
  }

  pub fn undo(&mut self) {
    match self.page {
      Page::Freehand => {
        let mut doc = std::mem::take(&mut self.doc);
        if self.history.undo(&mut doc) {
          self.doc = doc;
          self.refresh();
        } else {
          self.doc = doc;
        }
      }
      Page::Graph => {}
    }
  }

  pub fn redo(&mut self) {
    match self.page {
      Page::Freehand => {
        let mut doc = std::mem::take(&mut self.doc);
        if self.history.redo(&mut doc) {
          self.doc = doc;
          self.refresh();
        } else {
          self.doc = doc;
        }
      }
      Page::Graph => {}
    }
  }

  pub fn can_undo(&self) -> bool {
    match self.page {
      Page::Freehand => self.history.can_undo(),
      Page::Graph => false,
    }
  }

  pub fn can_redo(&self) -> bool {
    match self.page {
      Page::Freehand => self.history.can_redo(),
      Page::Graph => false,
    }
  }

  pub fn has_content(&self) -> bool {
    match self.page {
      Page::Graph => !self.graph.nodes.is_empty() || !self.graph.links.is_empty(),
      Page::Freehand => !self.doc.shapes.is_empty(),
    }
  }

  pub fn add_node(&mut self, kind: &str, pos: [f32; 2]) -> Option<NodeId> {
    let layer_id = self.ensure_active_layer();
    if !self.is_layer_editable(layer_id) {
      return None;
    }
    let mut node = make_node(kind, pos)?;
    node.layer_id = layer_id;
    let id = self.graph.add_node(node);
    self.select_only(Some(id));
    self.refresh();
    Some(id)
  }

  pub fn remove_node(&mut self, id: NodeId) {
    if !self.is_node_editable(id) {
      return;
    }
    self.graph.remove_node(id);
    self.selected_nodes.retain(|&n| n != id);
    self.refresh();
  }

  pub fn remove_selected_nodes(&mut self) {
    let ids: Vec<NodeId> = self.selected_nodes.iter().copied().filter(|&id| self.is_node_editable(id)).collect();
    if ids.is_empty() {
      return;
    }
    for id in ids {
      self.graph.remove_node(id);
      self.selected_nodes.retain(|&n| n != id);
    }
    self.refresh();
  }

  pub fn is_selected(&self, id: NodeId) -> bool {
    self.selected_nodes.contains(&id)
  }

  pub fn select_only(&mut self, id: Option<NodeId>) {
    self.selected_nodes.clear();
    if let Some(id) = id {
      if self.graph.node(id).is_some() {
        self.selected_nodes.push(id);
      }
    }
  }

  pub fn toggle_selected(&mut self, id: NodeId) -> bool {
    if self.graph.node(id).is_none() {
      return false;
    }
    if let Some(idx) = self.selected_nodes.iter().position(|&n| n == id) {
      self.selected_nodes.remove(idx);
      false
    } else {
      self.selected_nodes.push(id);
      true
    }
  }

  pub fn select_layer_nodes(&mut self, layer_id: u64) {
    self.selected_nodes = self.graph.nodes.iter().filter(|n| n.layer_id == layer_id).map(|n| n.id).collect();
  }

  pub fn clear_selection(&mut self) {
    self.selected_nodes.clear();
  }

  pub fn move_node(&mut self, id: NodeId, pos: [f32; 2]) {
    if !self.is_node_editable(id) {
      return;
    }
    if let Some(node) = self.graph.node_mut(id) {
      node.pos = pos;
    }
  }

  pub fn move_nodes(&mut self, moves: &[(NodeId, [f32; 2])]) {
    for (id, pos) in moves {
      if self.is_node_editable(*id) {
        if let Some(node) = self.graph.node_mut(*id) {
          node.pos = *pos;
        }
      }
    }
  }

  pub fn move_layer_by(&mut self, layer_id: u64, delta: [f32; 2]) -> bool {
    if !self.is_layer_editable(layer_id) {
      return false;
    }
    for node in &mut self.graph.nodes {
      if node.layer_id == layer_id {
        node.pos[0] += delta[0];
        node.pos[1] += delta[1];
      }
    }
    true
  }

  pub fn connect(&mut self, from: (NodeId, PortId), to: (NodeId, PortId)) -> bool {
    let (Some(a), Some(b)) = (self.graph.node(from.0), self.graph.node(to.0)) else {
      return false;
    };
    if a.layer_id != b.layer_id || !self.is_layer_editable(a.layer_id) {
      return false;
    }
    let ok = self.graph.connect(Link {
      from_node: from.0,
      from_port: from.1,
      to_node: to.0,
      to_port: to.1,
      shared: false,
    });
    if ok {
      self.refresh();
    }
    ok
  }

  pub fn disconnect(&mut self, node: NodeId, port: PortId) {
    if !self.is_node_editable(node) {
      return;
    }
    self.graph.disconnect(node, port);
    self.refresh();
  }

  pub fn node(&self, id: NodeId) -> Option<&Node> {
    self.graph.node(id)
  }

  pub fn node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
    self.graph.node_mut(id)
  }

  pub fn set_node_number(&mut self, id: NodeId, idx: usize, value: f64) {
    if !self.is_node_editable(id) {
      return;
    }
    if let Some(node) = self.graph.node_mut(id) {
      if node.params.numbers.len() <= idx {
        node.params.numbers.resize(idx + 1, 0.0);
      }
      node.params.numbers[idx] = value;
      if node.kind == "input/constants" {
        while node.outputs.len() <= idx {
          let n = node.outputs.len();
          node.outputs.push(constant_output(n));
        }
      }
    }
    self.refresh();
  }

  pub fn add_constant_output(&mut self, id: NodeId) {
    if !self.is_node_editable(id) {
      return;
    }
    let Some(node) = self.graph.node_mut(id) else { return };
    if node.kind != "input/constants" {
      return;
    }
    let idx = node.params.numbers.len();
    node.params.numbers.push(0.0);
    node.outputs.push(constant_output(idx));
    self.refresh();
  }

  pub fn remove_constant_output(&mut self, id: NodeId, idx: usize) -> bool {
    if !self.is_node_editable(id) {
      return false;
    }
    let Some(node) = self.graph.node_mut(id) else { return false };
    if node.kind != "input/constants" || node.params.numbers.len() <= 1 || idx >= node.params.numbers.len() {
      return false;
    }
    node.params.numbers.remove(idx);
    node.outputs = (0..node.params.numbers.len()).map(constant_output).collect();
    self.graph.links.retain(|l| !(l.from_node == id && l.from_port as usize == idx));
    for link in &mut self.graph.links {
      if link.from_node == id && link.from_port as usize > idx {
        link.from_port -= 1;
      }
    }
    self.refresh();
    true
  }

  pub fn set_node_string(&mut self, id: NodeId, idx: usize, value: &str) {
    if !self.is_node_editable(id) {
      return;
    }
    if let Some(node) = self.graph.node_mut(id) {
      if node.params.strings.len() <= idx {
        node.params.strings.resize(idx + 1, String::new());
      }
      node.params.strings[idx] = value.to_string();
    }
    self.refresh();
  }

  pub fn set_node_bool(&mut self, id: NodeId, idx: usize, value: bool) {
    if !self.is_node_editable(id) {
      return;
    }
    if let Some(node) = self.graph.node_mut(id) {
      if node.params.bools.len() <= idx {
        node.params.bools.resize(idx + 1, false);
      }
      node.params.bools[idx] = value;
    }
    self.refresh();
  }

  pub fn add_route_step(&mut self, id: NodeId) {
    if !self.is_node_editable(id) {
      return;
    }
    let Some(node) = self.graph.node_mut(id) else { return };
    if node.kind != "address/route" {
      return;
    }
    node.params.numbers.push(0.0);
    node.params.bools.push(false);
    self.refresh();
  }

  pub fn remove_route_step(&mut self, id: NodeId, idx: usize) -> bool {
    if !self.is_node_editable(id) {
      return false;
    }
    let Some(node) = self.graph.node_mut(id) else { return false };
    if node.kind != "address/route" || node.params.numbers.len() <= 1 || idx >= node.params.numbers.len() {
      return false;
    }
    node.params.numbers.remove(idx);
    if idx < node.params.bools.len() {
      node.params.bools.remove(idx);
    }
    self.refresh();
    true
  }

  pub fn set_shape_color(&mut self, idx: usize, color: u32) {
    if let Some(shape) = self.doc.shapes.get_mut(idx) {
      shape.color = color;
      self.doc.seq += 1;
      self.refresh();
    }
  }

  pub fn set_shape_width(&mut self, idx: usize, width: f32) {
    if let Some(shape) = self.doc.shapes.get_mut(idx) {
      shape.width = width;
      self.doc.seq += 1;
      self.refresh();
    }
  }

  pub fn refresh(&mut self) {
    self.ensure_default_layer();
    let layers: Vec<(u64, bool)> = self.layers.iter().map(|l| (l.id, l.enabled)).collect();
    self.compiled = compile_with_layers(&self.graph, &self.ctx, &layers);
  }

  pub fn evaluate_node_values(&self) -> std::collections::HashMap<(crate::graph::NodeId, u32), Value> {
    let mut out = std::collections::HashMap::new();
    let mut eval = crate::graph::eval::Evaluator::new(&self.graph, &self.ctx);
    for node in &self.graph.nodes {
      for i in 0..node.outputs.len() {
        out.insert((node.id, i as u32), eval.output(node.id, i as u32));
      }
      for i in 0..node.inputs.len() {
        let v = match self.graph.input_source(node.id, i as u32) {
          Some((src, src_port)) => {
            let mut eval2 = crate::graph::eval::Evaluator::new(&self.graph, &self.ctx);
            eval2.output(src, src_port)
          }
          None => Value::None,
        };
        out.insert((node.id, i as u32 | 0x8000_0000), v);
      }
    }
    out
  }

  pub fn compiled(&self) -> &CompileResult {
    &self.compiled
  }

  pub fn output_shapes(&self) -> &[OverlayShape] {
    match self.page {
      Page::Graph => &self.compiled.shapes,
      Page::Freehand => &self.doc.shapes,
    }
  }

  pub fn node_count(&self) -> usize {
    self.graph.nodes.len()
  }

  pub fn link_count(&self) -> usize {
    self.graph.links.len()
  }

  pub fn push_stroke(&mut self, kind: shm_abi::ShapeKind, points: &[(f32, f32)], text: &str) {
    let shape = scene::make_shape(kind, self.color, self.width, points, text);
    self.add_shape(shape);
  }

  pub fn remove_selected_shape(&mut self) {
    let Some(idx) = self.selected.filter(|i| *i < self.doc.shapes.len()) else {
      return;
    };
    self.history.push(self.doc.clone());
    self.doc.remove(idx);
    self.selected = self.doc.shapes.len().checked_sub(1);
    self.refresh();
  }

  pub fn clear_graph(&mut self) {
    let locked: HashSet<u64> = self.layers.iter().filter(|l| l.locked).map(|l| l.id).collect();
    self.graph.nodes.retain(|n| locked.contains(&n.layer_id));
    let live: HashSet<NodeId> = self.graph.nodes.iter().map(|n| n.id).collect();
    self.graph.links.retain(|l| live.contains(&l.from_node) && live.contains(&l.to_node));
    self.selected_nodes.clear();
    self.refresh();
  }

  pub fn graph_bounds(&self) -> Option<[f32; 4]> {
    self.graph.bounds()
  }

  pub fn layer(&self, id: u64) -> Option<&Layer> {
    self.layers.iter().find(|l| l.id == id)
  }

  pub fn layer_mut(&mut self, id: u64) -> Option<&mut Layer> {
    self.layers.iter_mut().find(|l| l.id == id)
  }

  pub fn node_layer(&self, id: NodeId) -> Option<u64> {
    self.graph.node(id).map(|n| n.layer_id)
  }

  pub fn layer_node_count(&self, id: u64) -> usize {
    self.graph.nodes.iter().filter(|n| n.layer_id == id).count()
  }

  pub fn is_layer_editable(&self, id: u64) -> bool {
    self.layer(id).is_some_and(|l| !l.locked)
  }

  pub fn is_node_editable(&self, id: NodeId) -> bool {
    self.node_layer(id).is_some_and(|layer| self.is_layer_editable(layer))
  }

  pub fn is_isolated(&self, id: u64) -> bool {
    self.isolated_layer == Some(id)
  }

  pub fn layer_visible(&self, id: u64) -> bool {
    match self.isolated_layer {
      Some(solo) => solo == id,
      None => self.layer(id).is_some_and(|l| !l.hidden),
    }
  }

  pub fn visible_nodes(&self) -> impl Iterator<Item = &Node> {
    self.graph.nodes.iter().filter(|n| self.layer_visible(n.layer_id))
  }

  pub fn visible_bounds(&self) -> Option<[f32; 4]> {
    let mut it = self.visible_nodes();
    let first = it.next()?;
    let mut b = [first.pos[0], first.pos[1], first.pos[0], first.pos[1]];
    for node in it {
      b[0] = b[0].min(node.pos[0]);
      b[1] = b[1].min(node.pos[1]);
      b[2] = b[2].max(node.pos[0]);
      b[3] = b[3].max(node.pos[1]);
    }
    Some(b)
  }

  fn retain_visible_selection(&mut self) {
    let visible: HashSet<NodeId> = self.visible_nodes().map(|n| n.id).collect();
    self.selected_nodes.retain(|id| visible.contains(id));
  }

  fn next_layer_color(&self) -> u32 {
    for color in LAYER_COLORS {
      if !self.layers.iter().any(|l| l.color == color) {
        return color;
      }
    }
    LAYER_COLORS[self.layers.len() % LAYER_COLORS.len()]
  }

  pub fn add_layer(&mut self, name: &str) -> u64 {
    let id = self.next_layer_id.max(self.layers.iter().map(|l| l.id + 1).max().unwrap_or(1));
    self.next_layer_id = id + 1;
    let color = self.next_layer_color();
    let layer = Layer {
      id,
      name: name.to_string(),
      hidden: false,
      enabled: true,
      locked: false,
      color,
      pan: self.graph.pan,
      zoom: self.graph.zoom,
    };
    self.layers.push(layer);
    if self.active_layer.is_none() {
      self.active_layer = Some(id);
    }
    id
  }

  pub fn ensure_default_layer(&mut self) {
    if self.layers.is_empty() {
      self.add_layer("Layer 1");
    }
    let ids: Vec<u64> = self.layers.iter().map(|l| l.id).collect();
    let missing: Vec<u64> = self.layers.iter().filter(|l| l.color == 0).map(|l| l.id).collect();
    for id in missing {
      let color = self.next_layer_color();
      if let Some(layer) = self.layers.iter_mut().find(|l| l.id == id) {
        layer.color = color;
      }
    }
    if self.active_layer.is_none_or(|id| !ids.contains(&id)) {
      self.set_active_layer(Some(ids[0]));
    }
    let first = ids[0];
    for node in &mut self.graph.nodes {
      if !ids.contains(&node.layer_id) {
        node.layer_id = first;
      }
    }
  }

  pub fn ensure_active_layer(&mut self) -> u64 {
    self.ensure_default_layer();
    self.active_layer.unwrap_or(self.layers[0].id)
  }

  pub fn set_active_layer(&mut self, id: Option<u64>) {
    let (pan, zoom) = (self.graph.pan, self.graph.zoom);
    if let Some(cur) = self.active_layer {
      if let Some(layer) = self.layer_mut(cur) {
        layer.pan = pan;
        layer.zoom = zoom;
      }
    }
    self.active_layer = id.filter(|id| self.layer(*id).is_some());
    if let Some(id) = self.active_layer {
      let view = self.layer(id).map(|layer| (layer.pan, layer.zoom));
      if let Some((pan, zoom)) = view {
        self.graph.pan = pan;
        self.graph.zoom = zoom;
      }
    }
  }

  pub fn rename_layer(&mut self, id: u64, name: &str) -> bool {
    if !self.is_layer_editable(id) || name.trim().is_empty() {
      return false;
    }
    if let Some(layer) = self.layer_mut(id) {
      layer.name = name.trim().to_string();
      return true;
    }
    false
  }

  pub fn set_layer_color(&mut self, id: u64, color: u32) -> bool {
    if !self.is_layer_editable(id) {
      return false;
    }
    if let Some(layer) = self.layer_mut(id) {
      layer.color = color;
      return true;
    }
    false
  }

  pub fn set_layer_hidden(&mut self, id: u64, hidden: bool) {
    if let Some(layer) = self.layer_mut(id) {
      layer.hidden = hidden;
    }
    self.retain_visible_selection();
    self.refresh();
  }

  pub fn set_layer_enabled(&mut self, id: u64, enabled: bool) {
    if let Some(layer) = self.layer_mut(id) {
      layer.enabled = enabled;
    }
    self.refresh();
  }

  pub fn set_layer_locked(&mut self, id: u64, locked: bool) {
    if let Some(layer) = self.layer_mut(id) {
      layer.locked = locked;
    }
    self.refresh();
  }

  pub fn set_all_hidden(&mut self, hidden: bool) {
    for layer in &mut self.layers {
      layer.hidden = hidden;
    }
    self.retain_visible_selection();
    self.refresh();
  }

  pub fn set_all_enabled(&mut self, enabled: bool) {
    for layer in &mut self.layers {
      layer.enabled = enabled;
    }
    self.refresh();
  }

  pub fn unlock_all(&mut self) {
    for layer in &mut self.layers {
      layer.locked = false;
    }
    self.refresh();
  }

  pub fn toggle_isolate(&mut self, id: u64) {
    self.isolated_layer = if self.isolated_layer == Some(id) { None } else { Some(id) };
    self.retain_visible_selection();
  }

  pub fn clear_isolate(&mut self) {
    self.isolated_layer = None;
  }

  pub fn set_node_layer(&mut self, node: NodeId, layer_id: u64) -> bool {
    let Some(current) = self.node_layer(node) else {
      return false;
    };
    if current == layer_id {
      return true;
    }
    if !self.is_layer_editable(current) || !self.is_layer_editable(layer_id) {
      return false;
    }
    if let Some(n) = self.graph.node_mut(node) {
      n.layer_id = layer_id;
    }
    self.prune_cross_layer_links();
    self.refresh();
    true
  }

  pub fn move_selected_to_layer(&mut self, layer_id: u64) -> usize {
    let ids: Vec<NodeId> = self
      .selected_nodes
      .iter()
      .copied()
      .filter(|&id| self.node_layer(id) != Some(layer_id))
      .collect();
    if ids.is_empty() || !self.is_layer_editable(layer_id) {
      return 0;
    }
    let mut moved = 0;
    for id in ids {
      if !self.is_node_editable(id) {
        continue;
      }
      if let Some(node) = self.graph.node_mut(id) {
        node.layer_id = layer_id;
        moved += 1;
      }
    }
    if moved > 0 {
      self.prune_cross_layer_links();
      self.refresh();
    }
    moved
  }

  pub fn remove_layer(&mut self, id: u64) -> bool {
    if !self.is_layer_editable(id) {
      return false;
    }
    self.remove_layer_unchecked(id);
    true
  }

  fn remove_layer_unchecked(&mut self, id: u64) {
    self.layers.retain(|l| l.id != id);
    self.graph.nodes.retain(|n| n.layer_id != id);
    let live: HashSet<NodeId> = self.graph.nodes.iter().map(|n| n.id).collect();
    self.graph.links.retain(|l| live.contains(&l.from_node) && live.contains(&l.to_node));
    self.selected_nodes.retain(|id| live.contains(id));
    if self.active_layer == Some(id) {
      self.active_layer = None;
      let next = self.layers.first().map(|l| l.id);
      self.set_active_layer(next);
    }
    if self.isolated_layer == Some(id) {
      self.isolated_layer = None;
    }
    self.retain_visible_selection();
    self.refresh();
  }

  fn prune_cross_layer_links(&mut self) {
    let layers: HashMap<NodeId, u64> = self.graph.nodes.iter().map(|n| (n.id, n.layer_id)).collect();
    self.graph.links.retain(|l| match (layers.get(&l.from_node), layers.get(&l.to_node)) {
      (Some(from), Some(to)) => from == to || l.shared,
      _ => false,
    });
  }

  pub fn save_graph(&self, path: &std::path::Path) -> std::io::Result<()> {
    let ron_str = ron::ser::to_string_pretty(&self.document(), ron::ser::PrettyConfig::default())
      .unwrap_or_else(|_| self.graph_json());
    std::fs::write(path, ron_str)
  }

  pub fn load_graph(&mut self, path: &std::path::Path) -> std::io::Result<bool> {
    let text = std::fs::read_to_string(path)?;
    Ok(self.load_graph_text(&text))
  }

  pub fn graph_json(&self) -> String {
    serde_json::to_string_pretty(&self.graph).unwrap_or_else(|_| "{}".to_string())
  }

  fn document(&self) -> StudioDocument {
    StudioDocument {
      graph: self.graph.clone(),
      layers: self.layers.clone(),
      next_layer_id: self.next_layer_id,
      page: self.page,
      active_layer: self.active_layer,
    }
  }

  pub fn save_document_ron(&self) -> String {
    ron::ser::to_string_pretty(&self.document(), ron::ser::PrettyConfig::default()).unwrap_or_else(|_| self.graph_json())
  }

  pub fn load_document_ron(&mut self, text: &str) -> bool {
    if let Ok(doc) = ron::from_str::<StudioDocument>(text) {
      self.adopt_document(doc);
      return true;
    }
    if let Ok(doc) = serde_json::from_str::<StudioDocument>(text) {
      self.adopt_document(doc);
      return true;
    }
    if let Ok(graph) = serde_json::from_str::<Graph>(text) {
      self.graph = graph;
      self.adopt_graph();
      return true;
    }
    if let Ok(graph) = ron::from_str::<Graph>(text) {
      self.graph = graph;
      self.adopt_graph();
      return true;
    }
    false
  }

  fn adopt_document(&mut self, doc: StudioDocument) {
    self.graph = doc.graph;
    self.layers = doc.layers;
    self.next_layer_id = doc.next_layer_id.max(self.layers.iter().map(|l| l.id + 1).max().unwrap_or(1));
    self.page = doc.page;
    self.active_layer = doc.active_layer;
    self.adopt_graph();
  }

  fn adopt_graph(&mut self) {
    self.isolated_layer = None;
    self.selected_nodes.clear();
    self.migrate_legacy_nodes();
    self.ensure_default_layer();
    self.prune_cross_layer_links();
    self.refresh();
  }

  fn migrate_legacy_nodes(&mut self) {
    for node in &mut self.graph.nodes {
      if node.kind == "input/constant" {
        node.kind = "input/constants".to_string();
        node.title = "Constants".to_string();
        if node.params.numbers.is_empty() {
          node.params.numbers.push(0.0);
        }
        node.outputs = (0..node.params.numbers.len()).map(constant_output).collect();
      }
      if node.kind == "input/constants" {
        continue;
      }
      let Some(def) = NODE_DEFS.iter().find(|def| def.kind == node.kind) else { continue };
      sync_ports(&mut node.inputs, def.inputs, PortDir::In);
      sync_ports(&mut node.outputs, def.outputs, PortDir::Out);
    }
  }

  pub fn load_graph_json(&mut self, text: &str) -> bool {
    self.load_document_ron(text)
  }

  pub fn load_graph_text(&mut self, text: &str) -> bool {
    self.load_document_ron(text)
  }
}

fn sync_ports(ports: &mut Vec<Port>, defs: &[(&str, PortType)], dir: PortDir) {
  for (i, (name, ty)) in defs.iter().enumerate() {
    if let Some(port) = ports.get_mut(i) {
      port.name = (*name).to_string();
      port.ty = *ty;
      port.dir = dir;
    } else {
      ports.push(Port { name: (*name).to_string(), ty: *ty, dir });
    }
  }
}

fn demo_graph() -> Graph {
  let mut g = Graph::new();
  let hp = g.add_node(make_node("input/constants", [40.0, 80.0]).unwrap());
  let max = g.add_node(make_node("input/constants", [40.0, 220.0]).unwrap());
  let div = g.add_node(make_node("math/div", [280.0, 130.0]).unwrap());
  let c360 = g.add_node(make_node("input/constants", [280.0, 300.0]).unwrap());
  let mul = g.add_node(make_node("math/mul", [480.0, 130.0]).unwrap());
  let hsva = g.add_node(make_node("color/hsva", [680.0, 130.0]).unwrap());
  let bar = g.add_node(make_node("draw/bar", [880.0, 120.0]).unwrap());

  g.node_mut(hp).unwrap().params.numbers = vec![73.0];
  g.node_mut(max).unwrap().params.numbers = vec![100.0];
  g.node_mut(c360).unwrap().params.numbers = vec![360.0];

  for (from, from_port, to, to_port) in [
    (hp, 0, div, 0),
    (max, 0, div, 1),
    (div, 0, mul, 0),
    (c360, 0, mul, 1),
    (mul, 0, hsva, 0),
    (div, 0, bar, 4),
    (hsva, 0, bar, 6),
  ] {
    g.connect(Link { from_node: from, from_port, to_node: to, to_port, shared: false });
  }
  g
}

#[cfg(test)]
mod tests {
  use super::*;
  use shm_abi::{ShapeKind, ShapePoint};

  fn rect(x: f32, y: f32, w: f32, h: f32) -> OverlayShape {
    let mut s = OverlayShape::default();
    s.kind = ShapeKind::Rect as u32;
    s.point_count = 2;
    s.points[0] = ShapePoint { x, y };
    s.points[1] = ShapePoint { x: x + w, y: y + h };
    s
  }

  #[test]
  fn demo_compiles_a_colour_driven_bar() {
    let state = StudioState::demo();
    let shapes = state.output_shapes();
    assert_eq!(shapes.len(), 2, "track and fill");
    let width = |s: &OverlayShape| s.points[1].x - s.points[0].x;
    assert!((width(&shapes[1]) - 146.0).abs() < 0.01, "73% of 200");
    assert_ne!(shapes[1].color, shapes[0].color, "fill colour comes from the graph");
    assert!(state.graph.nodes.iter().all(|n| n.layer_id == state.layers[0].id));
  }

  #[test]
  fn editing_a_constant_repaints_the_output() {
    let mut state = StudioState::demo();
    let hp = state.graph.nodes.iter().find(|n| n.title == "Constants").unwrap().id;
    state.set_node_number(hp, 0, 50.0);
    let shapes = state.output_shapes();
    assert!((shapes[1].points[1].x - shapes[1].points[0].x - 100.0).abs() < 0.01);
  }

  #[test]
  fn freehand_doc_supports_undo_and_redo() {
    let mut state = StudioState::new();
    state.apply(StudioOp::SetPage(Page::Freehand));
    state.add_shape(rect(0.0, 0.0, 10.0, 10.0));
    state.add_shape(rect(20.0, 0.0, 10.0, 10.0));
    assert_eq!(state.output_shapes().len(), 2);
    state.undo();
    assert_eq!(state.output_shapes().len(), 1);
    state.redo();
    assert_eq!(state.output_shapes().len(), 2);
    state.clear_shapes();
    assert!(state.output_shapes().is_empty());
  }

  #[test]
  fn connecting_ports_replaces_the_previous_link() {
    let mut state = StudioState::new();
    let a = state.add_node("input/constants", [0.0, 0.0]).unwrap();
    let b = state.add_node("input/constants", [0.0, 100.0]).unwrap();
    let add = state.add_node("math/add", [200.0, 0.0]).unwrap();
    assert!(state.connect((a, 0), (add, 0)));
    assert!(state.connect((b, 0), (add, 0)));
    assert_eq!(state.link_count(), 1);
    assert_eq!(state.graph.input_source(add, 0), Some((b, 0)));
  }

  #[test]
  fn graph_json_round_trips() {
    let state = StudioState::demo();
    let text = state.save_document_ron();
    let mut loaded = StudioState::new();
    assert!(loaded.load_document_ron(&text));
    assert_eq!(loaded.node_count(), state.node_count());
    assert_eq!(loaded.link_count(), state.link_count());
    assert_eq!(loaded.output_shapes().len(), state.output_shapes().len());
    assert_eq!(loaded.layers.len(), state.layers.len());
  }

  #[test]
  fn deleting_a_node_drops_its_links() {
    let mut state = StudioState::new();
    let a = state.add_node("input/constants", [0.0, 0.0]).unwrap();
    let rect = state.add_node("draw/rect", [200.0, 0.0]).unwrap();
    assert!(state.connect((a, 0), (rect, 0)));
    state.remove_node(a);
    assert_eq!(state.link_count(), 0);
    assert_eq!(state.output_shapes().len(), 1, "the rect keeps its defaults");
  }

  #[test]
  fn every_node_has_a_parent_layer() {
    let mut state = StudioState::new();
    let node = state.add_node("draw/rect", [0.0, 0.0]).unwrap();
    assert_eq!(state.layers.len(), 1);
    assert_eq!(state.node_layer(node), Some(state.layers[0].id));
  }

  #[test]
  fn disabled_layer_stops_its_nodes_but_keeps_them_visible() {
    let mut state = StudioState::new();
    state.add_node("draw/rect", [0.0, 0.0]);
    let second = state.add_layer("Second");
    state.set_active_layer(Some(second));
    state.add_node("draw/circle", [0.0, 0.0]);
    assert_eq!(state.output_shapes().len(), 2);

    state.set_layer_enabled(second, false);
    assert_eq!(state.output_shapes().len(), 1);
    assert_eq!(state.node_count(), 2, "disabled nodes stay in the workspace");
    assert!(state.layer_visible(second));
  }

  #[test]
  fn hidden_layer_keeps_its_effect() {
    let mut state = StudioState::new();
    let first = state.ensure_active_layer();
    state.add_node("draw/rect", [0.0, 0.0]);
    state.set_layer_hidden(first, true);
    assert!(!state.layer_visible(first));
    assert_eq!(state.output_shapes().len(), 1, "hidden only affects the editor");
    assert_eq!(state.visible_nodes().count(), 0);
  }

  #[test]
  fn isolation_shows_only_one_layer() {
    let mut state = StudioState::new();
    let first = state.ensure_active_layer();
    let second = state.add_layer("Second");
    state.set_active_layer(Some(second));
    state.add_node("draw/rect", [0.0, 0.0]);
    state.toggle_isolate(second);
    assert!(state.layer_visible(second));
    assert!(!state.layer_visible(first));
    state.toggle_isolate(second);
    assert!(state.layer_visible(first) && state.layer_visible(second));
  }

  #[test]
  fn cross_layer_links_are_rejected() {
    let mut state = StudioState::new();
    let a = state.add_node("input/constants", [0.0, 0.0]).unwrap();
    let second = state.add_layer("Second");
    state.set_active_layer(Some(second));
    let b = state.add_node("draw/rect", [200.0, 0.0]).unwrap();
    assert!(!state.connect((a, 0), (b, 0)));
    assert_eq!(state.link_count(), 0);
  }

  #[test]
  fn moving_a_node_to_another_layer_severs_crossing_links() {
    let mut state = StudioState::new();
    let a = state.add_node("input/constants", [0.0, 0.0]).unwrap();
    let b = state.add_node("draw/rect", [200.0, 0.0]).unwrap();
    assert!(state.connect((a, 0), (b, 0)));
    let second = state.add_layer("Second");
    state.select_only(Some(b));
    assert_eq!(state.move_selected_to_layer(second), 1);
    assert_eq!(state.link_count(), 0);
    assert_eq!(state.node_layer(b), Some(second));
  }

  #[test]
  fn bulk_move_takes_links_that_stay_inside_the_group() {
    let mut state = StudioState::new();
    let a = state.add_node("input/constants", [0.0, 0.0]).unwrap();
    let b = state.add_node("draw/rect", [200.0, 0.0]).unwrap();
    assert!(state.connect((a, 0), (b, 0)));
    let second = state.add_layer("Second");
    state.select_only(Some(a));
    state.toggle_selected(b);
    assert_eq!(state.move_selected_to_layer(second), 2);
    assert_eq!(state.link_count(), 1);
    assert_eq!(state.node_layer(a), Some(second));
    assert_eq!(state.node_layer(b), Some(second));
  }

  #[test]
  fn removing_a_layer_removes_its_nodes() {
    let mut state = StudioState::new();
    let first = state.ensure_active_layer();
    state.add_node("draw/rect", [0.0, 0.0]);
    assert!(state.remove_layer(first));
    assert_eq!(state.node_count(), 0);
    assert_eq!(state.layers.len(), 1, "a fresh default layer replaces it");
  }

  #[test]
  fn layer_colours_are_unique_until_the_palette_runs_out() {
    let mut state = StudioState::new();
    for i in 0..LAYER_COLORS.len() {
      state.add_layer(&format!("Layer {i}"));
    }
    let mut seen = HashSet::new();
    for layer in &state.layers {
      assert!(seen.insert(layer.color), "duplicate layer colour");
    }
  }

  #[test]
  fn removing_a_constant_output_drops_and_remaps_links() {
    let mut state = StudioState::new();
    let c = state.add_node("input/constants", [0.0, 0.0]).unwrap();
    state.add_constant_output(c);
    state.add_constant_output(c);
    state.set_node_number(c, 0, 1.0);
    state.set_node_number(c, 1, 2.0);
    state.set_node_number(c, 2, 3.0);
    let a = state.add_node("draw/rect", [200.0, 0.0]).unwrap();
    let b = state.add_node("draw/rect", [200.0, 100.0]).unwrap();
    let d = state.add_node("draw/rect", [200.0, 200.0]).unwrap();
    assert!(state.connect((c, 0), (a, 0)));
    assert!(state.connect((c, 1), (b, 0)));
    assert!(state.connect((c, 2), (d, 0)));

    assert!(state.remove_constant_output(c, 1));
    let node = state.node(c).unwrap();
    assert_eq!(node.params.numbers, vec![1.0, 3.0]);
    assert_eq!(node.outputs.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), vec!["Value 1", "Value 2"]);
    assert_eq!(state.graph.input_source(a, 0), Some((c, 0)));
    assert_eq!(state.graph.input_source(b, 0), None);
    assert_eq!(state.graph.input_source(d, 0), Some((c, 1)));

    assert!(state.remove_constant_output(c, 0));
    assert!(!state.remove_constant_output(c, 0), "one constant always remains");
    assert_eq!(state.node(c).unwrap().params.numbers.len(), 1);
  }

  #[test]
  fn legacy_constant_nodes_load_as_constants() {
    let mut graph = Graph::new();
    let mut legacy = make_node("input/constants", [10.0, 10.0]).unwrap();
    legacy.kind = "input/constant".to_string();
    legacy.title = "Constant".to_string();
    legacy.outputs[0].name = "Value".to_string();
    legacy.params.numbers = vec![42.0];
    let id = graph.add_node(legacy);
    let rect = graph.add_node(make_node("draw/rect", [200.0, 10.0]).unwrap());
    graph.connect(Link { from_node: id, from_port: 0, to_node: rect, to_port: 0, shared: false });
    let doc = StudioDocument {
      graph,
      layers: Vec::new(),
      next_layer_id: 0,
      page: Page::Graph,
      active_layer: None,
    };
    let text = ron::ser::to_string(&doc).unwrap();

    let mut state = StudioState::new();
    assert!(state.load_document_ron(&text));
    let node = state.node(id).unwrap();
    assert_eq!(node.kind, "input/constants");
    assert_eq!(node.title, "Constants");
    assert_eq!(node.params.numbers, vec![42.0]);
    assert_eq!(node.outputs[0].name, "Value 1");
    assert_eq!(state.graph.input_source(rect, 0), Some((id, 0)));
  }

  #[test]
  fn loading_keeps_existing_links_and_appends_definition_ports() {
    let mut graph = Graph::new();
    let mut text = make_node("draw/text", [10.0, 10.0]).unwrap();
    text.inputs.truncate(4);
    let text = graph.add_node(text);
    let mut memory = make_node("input/memory", [10.0, 120.0]).unwrap();
    memory.inputs[0].ty = PortType::Float;
    let memory = graph.add_node(memory);
    let colour = graph.add_node(make_node("color/rgba", [200.0, 10.0]).unwrap());
    graph.connect(Link { from_node: colour, from_port: 0, to_node: text, to_port: 3, shared: false });
    graph.connect(Link { from_node: memory, from_port: 0, to_node: text, to_port: 0, shared: false });
    let doc = StudioDocument { graph, layers: Vec::new(), next_layer_id: 0, page: Page::Graph, active_layer: None };
    let serialized = ron::ser::to_string(&doc).unwrap();

    let mut state = StudioState::new();
    assert!(state.load_document_ron(&serialized));
    let text = state.node(text).unwrap();
    assert_eq!(text.inputs.len(), 5);
    assert_eq!(text.inputs[4].name, "Text");
    assert_eq!(state.graph.input_source(text.id, 3), Some((colour, 0)));
    assert_eq!(state.node(memory).unwrap().inputs[0].ty, PortType::Address);
  }

  #[test]
  fn locked_layer_refuses_edits_and_moves() {
    let mut state = StudioState::new();
    let layer = state.ensure_active_layer();
    let node = state.add_node("draw/rect", [0.0, 0.0]).unwrap();
    state.set_layer_locked(layer, true);
    assert!(!state.remove_layer(layer));
    assert!(!state.move_layer_by(layer, [10.0, 0.0]));
    state.set_node_number(node, 0, 5.0);
    assert_eq!(state.node(node).unwrap().params.numbers.len(), 0);
    state.remove_node(node);
    assert_eq!(state.node_count(), 1);
    state.select_only(Some(node));
    state.remove_selected_nodes();
    assert_eq!(state.node_count(), 1);
  }

  #[test]
  fn moving_a_layer_moves_all_of_its_nodes() {
    let mut state = StudioState::new();
    let layer = state.ensure_active_layer();
    let a = state.add_node("draw/rect", [10.0, 10.0]).unwrap();
    let b = state.add_node("draw/circle", [40.0, 10.0]).unwrap();
    assert!(state.move_layer_by(layer, [25.0, -5.0]));
    assert_eq!(state.node(a).unwrap().pos, [35.0, 5.0]);
    assert_eq!(state.node(b).unwrap().pos, [65.0, 5.0]);
  }

  #[test]
  fn locked_layer_refuses_new_nodes_and_incoming_moves() {
    let mut state = StudioState::new();
    let first = state.ensure_active_layer();
    let node = state.add_node("draw/rect", [0.0, 0.0]).unwrap();
    let second = state.add_layer("Second");
    state.set_active_layer(Some(second));
    let other = state.add_node("draw/circle", [100.0, 0.0]).unwrap();
    state.set_layer_locked(second, true);
    assert!(state.add_node("draw/circle", [0.0, 0.0]).is_none());
    state.select_only(Some(node));
    assert_eq!(state.move_selected_to_layer(second), 0);
    assert_eq!(state.node_layer(node), Some(first));
    assert_eq!(state.node_layer(other), Some(second));
  }

  #[test]
  fn removing_a_layer_leaves_other_layers_untouched() {
    let mut state = StudioState::new();
    let first = state.ensure_active_layer();
    let keep = state.add_node("draw/rect", [0.0, 0.0]).unwrap();
    let second = state.add_layer("Second");
    state.set_active_layer(Some(second));
    state.add_node("draw/circle", [100.0, 0.0]);
    assert_eq!(state.output_shapes().len(), 2);
    assert!(state.remove_layer(second));
    assert_eq!(state.layers.len(), 1);
    assert_eq!(state.node_count(), 1);
    assert_eq!(state.output_shapes().len(), 1);
    assert_eq!(state.node_layer(keep), Some(first));
  }

  #[test]
  fn each_layer_keeps_its_own_camera() {
    let mut state = StudioState::new();
    let first = state.ensure_active_layer();
    state.graph.pan = [10.0, 20.0];
    state.graph.zoom = 0.8;
    let second = state.add_layer("Second");
    state.set_active_layer(Some(second));
    state.graph.pan = [100.0, 200.0];
    state.graph.zoom = 1.4;
    state.set_active_layer(Some(first));
    assert_eq!(state.graph.pan, [10.0, 20.0]);
    assert_eq!(state.graph.zoom, 0.8);
    state.set_active_layer(Some(second));
    assert_eq!(state.graph.pan, [100.0, 200.0]);
    assert_eq!(state.graph.zoom, 1.4);
  }

  #[test]
  fn hiding_or_isolating_prunes_invisible_selection() {
    let mut state = StudioState::new();
    let first = state.ensure_active_layer();
    let a = state.add_node("draw/rect", [0.0, 0.0]).unwrap();
    let second = state.add_layer("Second");
    state.set_active_layer(Some(second));
    let b = state.add_node("draw/circle", [100.0, 0.0]).unwrap();
    state.select_only(Some(b));
    state.set_layer_hidden(second, true);
    assert!(state.selected_nodes.is_empty());
    state.set_layer_hidden(second, false);
    state.select_only(Some(b));
    state.toggle_isolate(first);
    assert!(state.selected_nodes.is_empty());
    assert_eq!(state.node_layer(a), Some(first));
  }
}
