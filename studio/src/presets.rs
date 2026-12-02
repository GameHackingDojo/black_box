use crate::graph::{Graph, Link, NodeId, make_node};
use crate::model::StudioState;

struct Builder<'a> {
  graph: &'a mut Graph,
  layer: u64,
  offset: f32,
}

impl<'a> Builder<'a> {
  fn new(graph: &'a mut Graph, layer: u64) -> Self {
    Self { graph, layer, offset: layer as f32 * 40.0 }
  }

  fn at(&self, x: f32, y: f32) -> [f32; 2] {
    [x + self.offset, y + self.offset]
  }

  fn add(&mut self, kind: &str, pos: [f32; 2]) -> NodeId {
    let mut node = make_node(kind, pos).expect("known preset node kind");
    node.layer_id = self.layer;
    let id = self.graph.add_node(node);
    id
  }

  fn ensure(&mut self, kind: &str, pos: [f32; 2]) -> (NodeId, bool) {
    if let Some(node) = self.graph.nodes.iter().find(|node| node.kind == kind) {
      return (node.id, false);
    }
    (self.add(kind, pos), true)
  }

  fn numbers(&mut self, id: NodeId, values: &[f64]) {
    if let Some(node) = self.graph.node_mut(id) {
      node.params.numbers = values.to_vec();
    }
  }

  fn strings(&mut self, id: NodeId, values: &[&str]) {
    if let Some(node) = self.graph.node_mut(id) {
      node.params.strings = values.iter().map(|value| value.to_string()).collect();
    }
  }

  fn bools(&mut self, id: NodeId, values: &[bool]) {
    if let Some(node) = self.graph.node_mut(id) {
      node.params.bools = values.to_vec();
    }
  }

  fn link(&mut self, from: NodeId, from_port: u32, to: NodeId, to_port: u32) {
    let from_layer = self.graph.node(from).map(|node| node.layer_id);
    let to_layer = self.graph.node(to).map(|node| node.layer_id);
    self.graph.connect(Link {
      from_node: from,
      from_port,
      to_node: to,
      to_port,
      shared: from_layer != to_layer,
    });
  }

  fn base_address(&mut self, target: NodeId, pos: [f32; 2]) {
    if self.graph.input_source(target, 0).is_some() {
      return;
    }
    let address = self.add("address/expression", self.at(pos[0], pos[1]));
    let route = self.add("address/route", self.at(pos[0] + 180.0, pos[1]));
    self.numbers(route, &[0.0]);
    self.bools(route, &[false]);
    self.link(address, 0, route, 0);
    self.link(route, 0, target, 0);
  }

  fn camera_address(&mut self, camera: NodeId, pos: [f32; 2]) {
    if self.graph.input_source(camera, 0).is_some() {
      return;
    }
    let Some(node) = self.graph.node(camera) else { return };
    let memory = node.params.string(0).eq_ignore_ascii_case("memory");
    let literal = node.params.number(17, 0.0);
    let expression = node.params.string(3);
    if !memory || literal != 0.0 || !expression.trim().is_empty() {
      return;
    }
    self.base_address(camera, pos);
  }
}

fn entity_list(builder: &mut Builder) -> NodeId {
  let (entity, created) = builder.ensure("entity/list", builder.at(40.0, 60.0));
  if created {
    builder.numbers(entity, &[0.0, 8.0, 64.0, 256.0, 0.0]);
    builder.strings(entity, &["pointer", "literal", "u32", ""]);
  }
  builder.base_address(entity, [40.0, 180.0]);
  entity
}

fn camera(builder: &mut Builder) -> NodeId {
  let (camera, created) = builder.ensure("cam/matrix", builder.at(40.0, 520.0));
  if created {
    builder.strings(camera, &["memory", "f32", "row", ""]);
    builder.bools(camera, &[false]);
    builder.numbers(camera, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
  }
  builder.camera_address(camera, [40.0, 660.0]);
  camera
}

fn viewport(builder: &mut Builder) -> NodeId {
  let (viewport, created) = builder.ensure("cam/viewport", builder.at(40.0, 820.0));
  if created {
    builder.numbers(viewport, &[0.0, 0.0, 1920.0, 1080.0]);
  }
  viewport
}

fn colour(builder: &mut Builder, pos: [f32; 2], rgba: [f64; 4]) -> NodeId {
  let id = builder.add("color/rgba", builder.at(pos[0], pos[1]));
  builder.numbers(id, &rgba);
  id
}

fn constant(builder: &mut Builder, pos: [f32; 2], value: f64) -> NodeId {
  let id = builder.add("input/constants", builder.at(pos[0], pos[1]));
  builder.numbers(id, &[value]);
  id
}

pub fn apply_preset(state: &mut StudioState, preset: &str) -> bool {
  state.ensure_default_layer();
  let layer_id = state.active_layer.unwrap_or_else(|| {
    let id = state.add_layer("Layer");
    state.set_active_layer(Some(id));
    id
  });
  let mut graph = state.graph.clone();
  let mut b = Builder::new(&mut graph, layer_id);
  match preset {
    "minimap" => {
      let entity = entity_list(&mut b);
      let position = b.add("memory/read_vector", b.at(280.0, 60.0));
      b.numbers(position, &[0.0, 4.0, 8.0]);
      b.strings(position, &["f32"]);
      let project = b.add("project/map", b.at(500.0, 60.0));
      b.numbers(project, &[20.0, 20.0, 240.0, 240.0, -1000.0, 1000.0, -1000.0, 1000.0, 4.0]);
      b.bools(project, &[false]);
      let marker = b.add("draw/marker", b.at(740.0, 60.0));
      let size = constant(&mut b, [740.0, 220.0], 4.0);
      let tint = colour(&mut b, [740.0, 320.0], [80.0, 220.0, 120.0, 255.0]);
      b.link(entity, 0, position, 0);
      b.link(position, 0, project, 0);
      b.link(project, 0, marker, 0);
      b.link(project, 1, marker, 1);
      b.link(size, 0, marker, 2);
      b.link(tint, 0, marker, 3);
      state.graph = graph;
      state.refresh();
      true
    }
    "healthbar3d" => {
      let entity = entity_list(&mut b);
      let camera = camera(&mut b);
      let viewport = viewport(&mut b);
      let position = b.add("memory/read_vector", b.at(280.0, 60.0));
      b.numbers(position, &[0.0, 4.0, 8.0]);
      b.strings(position, &["f32"]);
      let anchor = b.add("world/offset", b.at(500.0, 60.0));
      b.numbers(anchor, &[0.0, 0.0, 0.0]);
      let project = b.add("project/screen", b.at(700.0, 60.0));
      b.numbers(project, &[0.0001, 10.0]);
      b.bools(project, &[true]);
      let hp = b.add("memory/read_field", b.at(280.0, 260.0));
      b.numbers(hp, &[0.0]);
      b.strings(hp, &["f32"]);
      let max = b.add("memory/read_field", b.at(280.0, 380.0));
      b.numbers(max, &[4.0]);
      b.strings(max, &["f32"]);
      let ratio = b.add("math/div", b.at(500.0, 300.0));
      let width = b.add("math/mul", b.at(700.0, 300.0));
      let height = b.add("math/mul", b.at(700.0, 400.0));
      let half = b.add("math/mul", b.at(880.0, 300.0));
      let x = b.add("math/sub", b.at(1060.0, 240.0));
      let y = b.add("math/sub", b.at(1060.0, 340.0));
      let base_width = constant(&mut b, [500.0, 420.0], 100.0);
      let base_height = constant(&mut b, [500.0, 500.0], 10.0);
      let half_const = constant(&mut b, [700.0, 500.0], 0.5);
      let back = colour(&mut b, [1060.0, 460.0], [0.0, 0.0, 0.0, 180.0]);
      let front = colour(&mut b, [1060.0, 560.0], [80.0, 220.0, 120.0, 255.0]);
      let bar = b.add("draw/bar", b.at(1260.0, 240.0));
      b.link(entity, 0, position, 0);
      b.link(position, 0, anchor, 0);
      b.link(anchor, 0, project, 0);
      b.link(camera, 0, project, 1);
      b.link(viewport, 0, project, 2);
      b.link(entity, 0, hp, 0);
      b.link(entity, 0, max, 0);
      b.link(hp, 0, ratio, 0);
      b.link(max, 0, ratio, 1);
      b.link(project, 2, width, 0);
      b.link(base_width, 0, width, 1);
      b.link(project, 2, height, 0);
      b.link(base_height, 0, height, 1);
      b.link(width, 0, half, 0);
      b.link(half_const, 0, half, 1);
      b.link(project, 0, x, 0);
      b.link(half, 0, x, 1);
      b.link(project, 1, y, 0);
      b.link(height, 0, y, 1);
      b.link(x, 0, bar, 0);
      b.link(y, 0, bar, 1);
      b.link(width, 0, bar, 2);
      b.link(height, 0, bar, 3);
      b.link(ratio, 0, bar, 4);
      b.link(back, 0, bar, 5);
      b.link(front, 0, bar, 6);
      state.graph = graph;
      state.refresh();
      true
    }
    "entityinfo3d" => {
      let entity = entity_list(&mut b);
      let camera = camera(&mut b);
      let viewport = viewport(&mut b);
      let position = b.add("memory/read_vector", b.at(280.0, 60.0));
      b.numbers(position, &[0.0, 4.0, 8.0]);
      b.strings(position, &["f32"]);
      let anchor = b.add("world/offset", b.at(500.0, 60.0));
      let project = b.add("project/screen", b.at(700.0, 60.0));
      b.numbers(project, &[0.0001, 10.0]);
      b.bools(project, &[true]);
      let label = b.add("memory/read_text", b.at(280.0, 300.0));
      b.numbers(label, &[0.0, 32.0]);
      b.strings(label, &["utf8"]);
      let format = b.add("text/format", b.at(500.0, 300.0));
      b.strings(format, &["{0}"]);
      let size = b.add("math/mul", b.at(700.0, 300.0));
      let base_size = constant(&mut b, [500.0, 420.0], 14.0);
      let text_y = b.add("math/sub", b.at(880.0, 300.0));
      let tint = colour(&mut b, [700.0, 460.0], [255.0, 255.0, 255.0, 255.0]);
      let text = b.add("draw/text", b.at(1060.0, 200.0));
      b.link(entity, 0, position, 0);
      b.link(position, 0, anchor, 0);
      b.link(anchor, 0, project, 0);
      b.link(camera, 0, project, 1);
      b.link(viewport, 0, project, 2);
      b.link(entity, 0, label, 0);
      b.link(label, 0, format, 0);
      b.link(project, 2, size, 0);
      b.link(base_size, 0, size, 1);
      b.link(project, 1, text_y, 0);
      b.link(size, 0, text_y, 1);
      b.link(project, 0, text, 0);
      b.link(text_y, 0, text, 1);
      b.link(size, 0, text, 2);
      b.link(tint, 0, text, 3);
      b.link(format, 0, text, 4);
      state.graph = graph;
      state.refresh();
      true
    }
    _ => false,
  }
}

pub fn list_presets() -> Vec<(&'static str, &'static str)> {
  vec![
    ("minimap", "Mini Map"),
    ("healthbar3d", "Entity Health Bar"),
    ("entityinfo3d", "Entity Info"),
  ]
}

#[cfg(test)]
mod tests {
  use super::*;

  fn count(state: &StudioState, kind: &str) -> usize {
    state.graph.nodes.iter().filter(|node| node.kind == kind).count()
  }

  #[test]
  fn presets_reuse_shared_entity_camera_and_viewport_nodes() {
    let mut state = StudioState::new();
    let first = state.add_layer("Mini Map");
    state.set_active_layer(Some(first));
    assert!(apply_preset(&mut state, "minimap"));

    let second = state.add_layer("Health");
    state.set_active_layer(Some(second));
    assert!(apply_preset(&mut state, "healthbar3d"));

    let third = state.add_layer("Info");
    state.set_active_layer(Some(third));
    assert!(apply_preset(&mut state, "entityinfo3d"));

    assert_eq!(count(&state, "entity/list"), 1);
    assert_eq!(count(&state, "cam/matrix"), 1);
    assert_eq!(count(&state, "cam/viewport"), 1);
    assert_eq!(count(&state, "draw/marker"), 1);
    assert_eq!(count(&state, "draw/bar"), 1);
    assert_eq!(count(&state, "draw/text"), 1);
    assert!(state.graph.links.iter().any(|link| link.shared), "preset links cross layers through shared links");

    let saved = state.save_document_ron();
    let mut loaded = StudioState::new();
    assert!(loaded.load_document_ron(&saved));
    assert_eq!(count(&loaded, "entity/list"), 1);
    assert_eq!(count(&loaded, "cam/matrix"), 1);
    assert_eq!(count(&loaded, "cam/viewport"), 1);
    assert!(loaded.graph.links.iter().any(|link| link.shared), "shared preset links survive save and load");
  }
}
