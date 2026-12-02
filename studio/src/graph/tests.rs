use crate::graph::{EvalContext, Graph, Link, compile, evaluate, make_node, nodes::defs::{NODE_DEFS, categories, def_for}};
use shm_abi::ShapeKind;

fn add(graph: &mut Graph, kind: &str) -> u64 {
  graph.add_node(make_node(kind, [0.0, 0.0]).expect("known node kind"))
}

fn link(graph: &mut Graph, from: (u64, u32), to: (u64, u32)) {
  assert!(graph.connect(Link { from_node: from.0, from_port: from.1, to_node: to.0, to_port: to.1, shared: false }));
}

#[test]
fn every_def_builds_a_node_with_named_ports() {
  for def in NODE_DEFS {
    let node = make_node(def.kind, [0.0, 0.0]).unwrap_or_else(|| panic!("{} has no builder", def.kind));
    assert_eq!(node.inputs.len(), def.inputs.len(), "{} inputs", def.kind);
    assert_eq!(node.outputs.len(), def.outputs.len(), "{} outputs", def.kind);
    assert_eq!(node.title, def.title);
    assert!(!categories().is_empty());
    assert!(def_for(def.kind).is_some());
  }
}

#[test]
fn a_rect_draw_node_compiles_to_one_shape() {
  let mut g = Graph::new();
  let rect = add(&mut g, "draw/rect");
  let out = evaluate(&g, &EvalContext::default());
  assert_eq!(out.len(), 1, "one draw node, one shape");
  assert_eq!(out[0].kind, ShapeKind::Rect as u32);
  assert_eq!(out[0].point_count, 2);
  assert!(g.node(rect).is_some());
}

fn gated_branch(op: &str) -> Vec<shm_abi::OverlayShape> {
  let mut g = Graph::new();
  let cond = add(&mut g, "logic/compare");
  let t = add(&mut g, "draw/rect");
  let f = add(&mut g, "draw/circle");
  let gate = add(&mut g, "logic/if");
  let one = add(&mut g, "input/constants");

  g.node_mut(cond).unwrap().params.strings.push(op.into());
  g.node_mut(one).unwrap().params.numbers[0] = 1.0;

  link(&mut g, (one, 0), (cond, 0));
  link(&mut g, (one, 0), (cond, 1));
  link(&mut g, (cond, 0), (gate, 0));
  link(&mut g, (t, 0), (gate, 1));
  link(&mut g, (f, 0), (gate, 2));

  evaluate(&g, &EvalContext::default())
}

#[test]
fn if_selects_the_matching_branch_only() {
  let taken = gated_branch(">=");
  assert_eq!(taken.len(), 1, "only the taken branch reaches the output");
  assert_eq!(taken[0].kind, ShapeKind::Rect as u32);

  let other = gated_branch("<");
  assert_eq!(other.len(), 1, "only the taken branch reaches the output");
  assert_eq!(other[0].kind, ShapeKind::Ellipse as u32);
}

#[test]
fn math_chain_feeds_a_bar_fill() {
  let mut g = Graph::new();
  let hp = add(&mut g, "input/constants");
  let max = add(&mut g, "input/constants");
  let div = add(&mut g, "math/div");
  let bar = add(&mut g, "draw/bar");

  g.node_mut(hp).unwrap().params.numbers[0] = 25.0;
  g.node_mut(max).unwrap().params.numbers[0] = 100.0;

  link(&mut g, (hp, 0), (div, 0));
  link(&mut g, (max, 0), (div, 1));
  link(&mut g, (div, 0), (bar, 4));

  let shapes = evaluate(&g, &EvalContext::default());
  assert_eq!(shapes.len(), 2, "a bar is a background rect plus a fill rect");
  assert!(shapes.iter().all(|s| s.kind == ShapeKind::Rect as u32));
  let filled = &shapes[1];
  assert!((filled.points[1].x - filled.points[0].x - 50.0).abs() < 0.01, "fill is a quarter of 200px");
  assert!((shapes[0].points[1].x - shapes[0].points[0].x - 200.0).abs() < 0.01, "track stays full width");
}

#[test]
fn constants_expose_one_value_per_output() {
  let mut g = Graph::new();
  let c = add(&mut g, "input/constants");
  let node = g.node_mut(c).unwrap();
  node.params.numbers = vec![4.0, 9.0];
  node.outputs = vec![crate::graph::constant_output(0), crate::graph::constant_output(1)];

  let ctx = EvalContext::default();
  let mut ev = crate::graph::Evaluator::new(&g, &ctx);
  assert_eq!(ev.output(c, 0).as_f64(), 4.0);
  assert_eq!(ev.output(c, 1).as_f64(), 9.0);
  assert_eq!(g.node(c).unwrap().outputs[1].name, "Value 2");
}

#[test]
fn cycles_do_not_hang_or_stack_overflow() {
  let mut g = Graph::new();
  let a = add(&mut g, "math/add");
  let b = add(&mut g, "math/add");
  link(&mut g, (a, 0), (b, 0));
  link(&mut g, (b, 0), (a, 0));
  let out = evaluate(&g, &EvalContext::default());
  assert!(out.is_empty(), "no draw nodes, no shapes");
}

#[test]
fn compile_truncates_to_the_abi_capacity() {
  let mut g = Graph::new();
  for _ in 0..300 {
    add(&mut g, "draw/rect");
  }
  let res = compile(&g, &EvalContext::default());
  assert_eq!(res.shapes.len(), shm_abi::OVERLAY_MAX_SHAPES);
  assert!(res.truncated);
}

#[test]
fn memory_node_reads_published_values() {
  let mut g = Graph::new();
  let addr = add(&mut g, "input/constants");
  let read = add(&mut g, "input/memory");
  g.node_mut(addr).unwrap().params.numbers[0] = 0x1000 as f64;
  link(&mut g, (addr, 0), (read, 0));

  let mut ctx = EvalContext::default();
  ctx.values.insert(0x1000, 42.0);
  let mut ev = crate::graph::Evaluator::new(&g, &ctx);
  assert_eq!(ev.output(read, 0).as_f64(), 42.0);
}

#[test]
fn graph_owns_its_links_on_delete() {
  let mut g = Graph::new();
  let a = add(&mut g, "math/add");
  let b = add(&mut g, "draw/rect");
  link(&mut g, (a, 0), (b, 0));
  assert_eq!(g.links.len(), 1);
  g.remove_node(a);
  assert!(g.links.is_empty(), "links to a deleted node go with it");
}

use crate::graph::{Evaluator, MemorySource};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

struct Fake {
  bytes: HashMap<u64, u8>,
  reads: Mutex<Vec<(u64, usize)>>,
}

impl Fake {
  fn new() -> Self {
    Self { bytes: HashMap::new(), reads: Mutex::new(Vec::new()) }
  }

  fn bytes(&mut self, address: u64, bytes: &[u8]) {
    for (i, byte) in bytes.iter().enumerate() {
      self.bytes.insert(address + i as u64, *byte);
    }
  }

  fn u32(&mut self, address: u64, value: u32) {
    self.bytes(address, &value.to_le_bytes());
  }

  fn u64(&mut self, address: u64, value: u64) {
    self.bytes(address, &value.to_le_bytes());
  }

  fn f32(&mut self, address: u64, value: f32) {
    self.bytes(address, &value.to_le_bytes());
  }

  fn text(&mut self, address: u64, value: &str) {
    self.bytes(address, value.as_bytes());
    self.bytes(address + value.len() as u64, &[0]);
  }

  fn reads_at(&self, address: u64) -> usize {
    self.reads.lock().unwrap().iter().filter(|(at, _)| *at == address).count()
  }
}

impl MemorySource for Fake {
  fn read(&self, address: u64, length: usize) -> Result<Vec<u8>, String> {
    self.reads.lock().unwrap().push((address, length));
    let mut out = Vec::with_capacity(length);
    for i in 0..length {
      out.push(*self.bytes.get(&(address + i as u64)).ok_or_else(|| format!("unmapped {:#x}", address + i as u64))?);
    }
    Ok(out)
  }

  fn resolve(&self, expression: &str) -> Result<u64, String> {
    let text = expression.trim().trim_start_matches("0x");
    u64::from_str_radix(text, 16).map_err(|_| format!("bad literal {expression:?}"))
  }

  fn pointer_size(&self) -> usize {
    8
  }
}

fn source(mem: &Arc<Fake>) -> EvalContext {
  let mut ctx = EvalContext::default();
  ctx.source = Some(mem.clone());
  ctx
}

fn set_strings(g: &mut Graph, id: u64, values: &[&str]) {
  g.node_mut(id).unwrap().params.strings = values.iter().map(|value| value.to_string()).collect();
}

fn set_numbers(g: &mut Graph, id: u64, values: &[f64]) {
  g.node_mut(id).unwrap().params.numbers = values.to_vec();
}

fn set_bools(g: &mut Graph, id: u64, values: &[bool]) {
  g.node_mut(id).unwrap().params.bools = values.to_vec();
}

fn address(g: &mut Graph, text: &str) -> u64 {
  let id = add(g, "address/expression");
  set_strings(g, id, &[text]);
  id
}

fn entity_list(g: &mut Graph, base: u64) -> u64 {
  let entity = add(g, "entity/list");
  let address = address(g, &format!("0x{base:X}"));
  link(g, (address, 0), (entity, 0));
  entity
}

#[test]
fn address_route_follows_pointers_then_adds_offsets() {
  let mut mem = Fake::new();
  mem.u64(0x1000, 0x2000);
  mem.f32(0x2008, 12.5);
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let base = address(&mut g, "0x1000");
  let route = add(&mut g, "address/route");
  set_numbers(&mut g, route, &[0.0, 8.0]);
  set_bools(&mut g, route, &[true, false]);
  let read = add(&mut g, "memory/read_field");
  set_numbers(&mut g, read, &[0.0]);
  link(&mut g, (base, 0), (route, 0));
  link(&mut g, (route, 0), (read, 0));

  let ctx = source(&mem);
  let mut ev = Evaluator::new(&g, &ctx);
  assert_eq!(ev.output(read, 0).as_f64(), 12.5);
}

#[test]
fn entity_list_iterates_once_for_every_branch() {
  let mut mem = Fake::new();
  for (slot, entity, hp, max) in [(0x3000, 0x4000, 25.0, 100.0), (0x3008, 0x5000, 50.0, 200.0)] {
    mem.u64(slot, entity);
    mem.f32(entity, hp);
    mem.f32(entity + 4, max);
  }
  mem.u64(0x3010, 0);
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let entity = entity_list(&mut g, 0x3000);
  set_numbers(&mut g, entity, &[0.0, 8.0, 8.0, 256.0, 0.0]);
  set_strings(&mut g, entity, &["pointer", "literal", "u32", ""]);
  let hp = add(&mut g, "memory/read_field");
  set_numbers(&mut g, hp, &[0.0]);
  let max = add(&mut g, "memory/read_field");
  set_numbers(&mut g, max, &[4.0]);
  link(&mut g, (entity, 0), (hp, 0));
  link(&mut g, (entity, 0), (max, 0));

  let ctx = source(&mem);
  let mut ev = Evaluator::new(&g, &ctx);
  let hp = ev.output(hp, 0);
  let max = ev.output(max, 0);
  assert_eq!(hp.as_items().len(), 2);
  assert_eq!(hp.as_items()[0].as_f64(), 25.0);
  assert_eq!(max.as_items()[1].as_f64(), 200.0);
  assert_eq!(mem.reads_at(0x3000), 1, "two field branches share one list iteration");
}

#[test]
fn entity_list_supports_inline_and_linked_layouts() {
  let mut mem = Fake::new();
  mem.f32(0x6010, 1.0);
  mem.f32(0x6014, 2.0);
  mem.f32(0x6018, 3.0);
  mem.u64(0x7000, 0x7100);
  mem.u64(0x7100, 0x7200);
  mem.u64(0x7200, 0);
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let inline = entity_list(&mut g, 0x6000);
  set_numbers(&mut g, inline, &[0x10 as f64, 4.0, 3.0, 256.0, 0.0]);
  set_strings(&mut g, inline, &["inline", "literal", "u32", ""]);
  let read = add(&mut g, "memory/read_field");
  link(&mut g, (inline, 0), (read, 0));
  let ctx = source(&mem);
  let mut ev = Evaluator::new(&g, &ctx);
  assert_eq!(ev.output(read, 0).as_items().len(), 3);
  assert_eq!(ev.output(inline, 1).as_f64(), 3.0);

  let mut g = Graph::new();
  let linked = entity_list(&mut g, 0x7000);
  set_numbers(&mut g, linked, &[0.0, 0.0, 8.0, 256.0, 0.0]);
  set_strings(&mut g, linked, &["linked", "literal", "u32", ""]);
  let ctx = source(&mem);
  let mut ev = Evaluator::new(&g, &ctx);
  assert_eq!(ev.output(linked, 1).as_f64(), 3.0);
}

#[test]
fn entity_limit_comes_from_a_literal_input_address_or_base_offset() {
  let mut mem = Fake::new();
  for (i, entity) in [0x4000, 0x5000, 0x6000].into_iter().enumerate() {
    mem.u64(0x3000 + i as u64 * 8, entity);
  }
  mem.u64(0x3018, 0);
  mem.u32(0x8000, 1);
  mem.u32(0x3020, 2);
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let entity = entity_list(&mut g, 0x3000);
  let input = add(&mut g, "input/constants");
  set_numbers(&mut g, input, &[3.0]);
  link(&mut g, (input, 0), (entity, 1));

  set_strings(&mut g, entity, &["pointer", "address", "u32", "0x8000"]);
  set_numbers(&mut g, entity, &[0.0, 8.0, 8.0, 256.0, 0.0]);
  assert_eq!(Evaluator::new(&g, &source(&mem)).output(entity, 1).as_f64(), 1.0);

  set_strings(&mut g, entity, &["pointer", "base", "u32", ""]);
  set_numbers(&mut g, entity, &[0.0, 8.0, 8.0, 256.0, 0x20 as f64]);
  assert_eq!(Evaluator::new(&g, &source(&mem)).output(entity, 1).as_f64(), 2.0);

  set_strings(&mut g, entity, &["pointer", "input", "u32", ""]);
  set_numbers(&mut g, entity, &[0.0, 8.0, 8.0, 256.0, 0.0]);
  assert_eq!(Evaluator::new(&g, &source(&mem)).output(entity, 1).as_f64(), 3.0);

  set_strings(&mut g, entity, &["pointer", "literal", "u32", ""]);
  set_numbers(&mut g, entity, &[0.0, 8.0, 2.0, 256.0, 0.0]);
  assert_eq!(Evaluator::new(&g, &source(&mem)).output(entity, 1).as_f64(), 2.0);
}

#[test]
fn screen_projection_uses_viewport_and_distance_scale() {
  let mut mem = Fake::new();
  mem.f32(0xA000, 0.0);
  mem.f32(0xA004, 0.0);
  mem.f32(0xA008, 1.0);
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let entity = entity_list(&mut g, 0xA000);
  set_strings(&mut g, entity, &["inline", "literal", "u32", ""]);
  set_numbers(&mut g, entity, &[0.0, 16.0, 1.0, 256.0, 0.0]);
  let point = add(&mut g, "memory/read_vector");
  let camera = add(&mut g, "cam/matrix");
  let mut matrix = vec![0.0; 18];
  matrix[0] = 1.0;
  matrix[5] = 1.0;
  matrix[10] = 1.0;
  matrix[15] = 1.0;
  set_strings(&mut g, camera, &["constant", "f32", "row", ""]);
  set_numbers(&mut g, camera, &matrix);
  let viewport = add(&mut g, "cam/viewport");
  let project = add(&mut g, "project/screen");
  link(&mut g, (entity, 0), (point, 0));
  link(&mut g, (point, 0), (project, 0));
  link(&mut g, (camera, 0), (project, 1));
  link(&mut g, (viewport, 0), (project, 2));

  let ctx = source(&mem);
  let mut ev = Evaluator::new(&g, &ctx);
  assert_eq!(ev.output(project, 0).as_f64(), 960.0);
  assert_eq!(ev.output(project, 1).as_f64(), 540.0);
  assert_eq!(ev.output(project, 2).as_f64(), 10.0);
  assert_eq!(ev.output(project, 3).as_f64(), 1.0);
}

#[test]
fn camera_projection_keeps_series_alignment_when_an_entity_is_behind_the_camera() {
  let mut mem = Fake::new();
  mem.f32(0xB000, 0.0);
  mem.f32(0xB004, 0.0);
  mem.f32(0xB008, 1.0);
  mem.f32(0xB00C, 0.5);
  mem.f32(0xB010, 0.0);
  mem.f32(0xB014, 0.0);
  mem.f32(0xB018, -1.0);
  mem.f32(0xB01C, 0.5);
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let entity = entity_list(&mut g, 0xB000);
  set_strings(&mut g, entity, &["inline", "literal", "u32", ""]);
  set_numbers(&mut g, entity, &[0.0, 16.0, 2.0, 256.0, 0.0]);
  let point = add(&mut g, "memory/read_vector");
  let hp = add(&mut g, "memory/read_field");
  set_numbers(&mut g, hp, &[12.0]);
  let camera = add(&mut g, "cam/matrix");
  let mut matrix = vec![0.0; 18];
  matrix[0] = 1.0;
  matrix[5] = 1.0;
  matrix[10] = 1.0;
  matrix[14] = 1.0;
  set_strings(&mut g, camera, &["constant", "f32", "row", ""]);
  set_numbers(&mut g, camera, &matrix);
  let viewport = add(&mut g, "cam/viewport");
  let project = add(&mut g, "project/screen");
  let bar = add(&mut g, "draw/bar");
  link(&mut g, (entity, 0), (point, 0));
  link(&mut g, (entity, 0), (hp, 0));
  link(&mut g, (point, 0), (project, 0));
  link(&mut g, (camera, 0), (project, 1));
  link(&mut g, (viewport, 0), (project, 2));
  link(&mut g, (project, 0), (bar, 0));
  link(&mut g, (project, 1), (bar, 1));
  link(&mut g, (project, 2), (bar, 2));
  link(&mut g, (project, 2), (bar, 3));
  link(&mut g, (hp, 0), (bar, 4));

  let ctx = source(&mem);
  let mut ev = Evaluator::new(&g, &ctx);
  let xs = ev.output(project, 0).as_items();
  assert_eq!(xs.len(), 2);
  assert_eq!(xs[0].as_f64(), 960.0);
  assert!(xs[1].as_f64().is_nan());
  let bar_output = ev.output(bar, 0);
  let shapes = bar_output.as_shapes();
  assert_eq!(shapes.len(), 2);
  for shape in shapes {
    for point in shape.points.iter().take(shape.point_count as usize) {
      assert!(point.x.is_finite() && point.y.is_finite());
    }
  }
}

#[test]
fn map_projection_clamps_every_finite_point_inside_the_border() {
  let mut mem = Fake::new();
  mem.f32(0xA000, 5000.0);
  mem.f32(0xA004, 0.0);
  mem.f32(0xA008, -5000.0);
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let entity = entity_list(&mut g, 0xA000);
  set_strings(&mut g, entity, &["inline", "literal", "u32", ""]);
  set_numbers(&mut g, entity, &[0.0, 16.0, 1.0, 256.0, 0.0]);
  let point = add(&mut g, "memory/read_vector");
  let map = add(&mut g, "project/map");
  set_numbers(&mut g, map, &[20.0, 20.0, 240.0, 240.0, -1000.0, 1000.0, -1000.0, 1000.0, 4.0]);
  link(&mut g, (entity, 0), (point, 0));
  link(&mut g, (point, 0), (map, 0));

  let ctx = source(&mem);
  let mut ev = Evaluator::new(&g, &ctx);
  let x = ev.output(map, 0).as_f64();
  let y = ev.output(map, 1).as_f64();
  assert!((x - 256.0).abs() < 0.01, "x {x}");
  assert!((y - 24.0).abs() < 0.01, "y {y}");
  assert!((24.0..=256.0).contains(&x));
  assert!((24.0..=256.0).contains(&y));
}

#[test]
fn map_projection_keeps_series_alignment_when_a_position_is_not_finite() {
  let mut mem = Fake::new();
  mem.f32(0xA000, 0.0);
  mem.f32(0xA004, 0.0);
  mem.f32(0xA008, 0.0);
  mem.f32(0xA010, f32::NAN);
  mem.f32(0xA014, 0.0);
  mem.f32(0xA018, 0.0);
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let entity = entity_list(&mut g, 0xA000);
  set_strings(&mut g, entity, &["inline", "literal", "u32", ""]);
  set_numbers(&mut g, entity, &[0.0, 16.0, 2.0, 256.0, 0.0]);
  let point = add(&mut g, "memory/read_vector");
  let map = add(&mut g, "project/map");
  link(&mut g, (entity, 0), (point, 0));
  link(&mut g, (point, 0), (map, 0));

  let ctx = source(&mem);
  let mut ev = Evaluator::new(&g, &ctx);
  let xs = ev.output(map, 0).as_items();
  assert_eq!(xs.len(), 2);
  assert!(xs[0].as_f64().is_finite());
  assert!(xs[1].as_f64().is_nan());
}

#[test]
fn text_reads_are_truncated_and_overlay_text_is_capped() {
  let mut mem = Fake::new();
  mem.bytes(0xA000, &[0u8; 256]);
  mem.text(0xA000, "Health Long Enough To Overflow The Overlay Text Buffer And Then Some More Text");
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let entity = entity_list(&mut g, 0xA000);
  set_strings(&mut g, entity, &["inline", "literal", "u32", ""]);
  set_numbers(&mut g, entity, &[0.0, 16.0, 1.0, 256.0, 0.0]);
  let label = add(&mut g, "memory/read_text");
  set_numbers(&mut g, label, &[0.0, 6.0]);
  let format = add(&mut g, "text/format");
  set_strings(&mut g, format, &["HP {0}"]);
  let text = add(&mut g, "draw/text");
  link(&mut g, (entity, 0), (label, 0));
  link(&mut g, (label, 0), (format, 0));
  link(&mut g, (format, 0), (text, 4));

  let shapes = evaluate(&g, &source(&mem));
  assert_eq!(shapes.len(), 1);
  assert_eq!(shapes[0].kind, ShapeKind::Text as u32);
  let first = &shapes[0].text;
  let end = first.iter().position(|byte| *byte == 0).unwrap_or(first.len());
  assert_eq!(&first[..end], b"HP Health");

  set_numbers(&mut g, label, &[0.0, 200.0]);
  let shapes = evaluate(&g, &source(&mem));
  let written = shapes[0].text.iter().take_while(|byte| **byte != 0).count();
  assert_eq!(written, 63, "the ABI text field keeps one byte for NUL");
}

#[test]
fn one_marker_node_draws_every_minimap_object_with_one_style() {
  let mut mem = Fake::new();
  for (i, entity) in [0x4000, 0x5000, 0x6000].into_iter().enumerate() {
    mem.u64(0x3000 + i as u64 * 8, entity);
    mem.f32(entity, -100.0 + i as f32 * 100.0);
    mem.f32(entity + 4, 0.0);
    mem.f32(entity + 8, -100.0 + i as f32 * 100.0);
  }
  mem.u64(0x3018, 0);
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let entity = entity_list(&mut g, 0x3000);
  let point = add(&mut g, "memory/read_vector");
  let map = add(&mut g, "project/map");
  set_numbers(&mut g, map, &[20.0, 20.0, 240.0, 240.0, -1000.0, 1000.0, -1000.0, 1000.0, 4.0]);
  let marker = add(&mut g, "draw/marker");
  set_strings(&mut g, marker, &["square"]);
  link(&mut g, (entity, 0), (point, 0));
  link(&mut g, (point, 0), (map, 0));
  link(&mut g, (map, 0), (marker, 0));
  link(&mut g, (map, 1), (marker, 1));

  let shapes = evaluate(&g, &source(&mem));
  assert_eq!(shapes.len(), 3);
  assert!(shapes.iter().all(|shape| shape.kind == ShapeKind::Rect as u32));
  assert!(shapes.iter().all(|shape| shape.points[0].x >= 24.0 && shape.points[0].x <= 256.0));
}

#[test]
fn camera_matrix_reads_an_address_expression_in_column_major_order() {
  let mut mem = Fake::new();
  let desired = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0];
  for row in 0..4 {
    for col in 0..4 {
      mem.f32(0x2000 + ((col * 4 + row) * 4) as u64, desired[row * 4 + col]);
    }
  }
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let camera = add(&mut g, "cam/matrix");
  set_strings(&mut g, camera, &["memory", "f32", "column", "0x2000"]);
  let ctx = source(&mem);
  let matrix = Evaluator::new(&g, &ctx).output(camera, 0);
  assert_eq!(matrix.as_matrix(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
}

#[test]
fn camera_matrix_reads_rows_with_a_padded_stride() {
  let mut mem = Fake::new();
  let desired = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0];
  for row in 0..4 {
    for col in 0..4 {
      mem.f32(0x3000 + (row * 24 + col * 4) as u64, desired[row * 4 + col]);
    }
  }
  let mem = Arc::new(mem);

  let mut g = Graph::new();
  let camera = add(&mut g, "cam/matrix");
  set_strings(&mut g, camera, &["memory", "f32", "row", "0x3000"]);
  set_numbers(&mut g, camera, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 24.0, 0.0]);
  let ctx = source(&mem);
  let matrix = Evaluator::new(&g, &ctx).output(camera, 0);
  assert_eq!(matrix.as_matrix(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
}
