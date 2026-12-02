use crate::graph::{Node, NodeParams, Port, PortDir, PortType};

pub struct NodeDef {
  pub kind: &'static str,
  pub title: &'static str,
  pub category: &'static str,
  pub inputs: &'static [(&'static str, PortType)],
  pub outputs: &'static [(&'static str, PortType)],
}

pub const NODE_DEFS: &[NodeDef] = &[
  // Input
  NodeDef { kind: "input/constants", title: "Constants", category: "Input", inputs: &[], outputs: &[("Value", PortType::Float)] },
  NodeDef { kind: "input/memory", title: "Read Memory", category: "Input", inputs: &[("Address", PortType::Address)], outputs: &[("Value", PortType::Float)] },
  NodeDef { kind: "input/register", title: "Read Register", category: "Input", inputs: &[("Index", PortType::Int)], outputs: &[("Value", PortType::Float)] },
  NodeDef { kind: "input/time", title: "Time", category: "Input", inputs: &[], outputs: &[("Seconds", PortType::Float)] },
  // Addresses
  NodeDef { kind: "address/expression", title: "Address", category: "Address", inputs: &[], outputs: &[("Address", PortType::Address)] },
  NodeDef { kind: "address/route", title: "Address Route", category: "Address", inputs: &[("Base", PortType::Address)], outputs: &[("Address", PortType::Address)] },
  // Entities
  NodeDef { kind: "entity/list", title: "Entity List", category: "Entity", inputs: &[("Base", PortType::Address), ("Limit", PortType::Float)], outputs: &[("Entities", PortType::Series), ("Count", PortType::Float)] },
  // Memory
  NodeDef { kind: "memory/read_field", title: "Read Field", category: "Memory", inputs: &[("Addresses", PortType::Series)], outputs: &[("Value", PortType::Float)] },
  NodeDef { kind: "memory/read_vector", title: "Read Vector", category: "Memory", inputs: &[("Addresses", PortType::Series)], outputs: &[("Point", PortType::Vec3)] },
  NodeDef { kind: "memory/read_text", title: "Read Text", category: "Memory", inputs: &[("Addresses", PortType::Series)], outputs: &[("Text", PortType::Text)] },
  NodeDef { kind: "memory/read_matrix", title: "Read Matrix", category: "Memory", inputs: &[("Address", PortType::Address)], outputs: &[("Matrix", PortType::Matrix)] },
  // Camera
  NodeDef { kind: "cam/matrix", title: "Camera Matrix", category: "Camera", inputs: &[("Address", PortType::Address)], outputs: &[("Matrix", PortType::Matrix)] },
  NodeDef { kind: "cam/viewport", title: "Viewport", category: "Camera", inputs: &[], outputs: &[("Viewport", PortType::Viewport), ("X", PortType::Float), ("Y", PortType::Float), ("Width", PortType::Float), ("Height", PortType::Float)] },
  NodeDef { kind: "world/offset", title: "World Offset", category: "World", inputs: &[("Point", PortType::Vec3)], outputs: &[("Point", PortType::Vec3)] },
  // Projection
  NodeDef { kind: "project/screen", title: "Project Screen", category: "Project", inputs: &[("Points", PortType::Vec3), ("Matrix", PortType::Matrix), ("Viewport", PortType::Viewport)], outputs: &[("X", PortType::Float), ("Y", PortType::Float), ("Scale", PortType::Float), ("Depth", PortType::Float)] },
  NodeDef { kind: "project/map", title: "Project Map", category: "Project", inputs: &[("Points", PortType::Vec3)], outputs: &[("X", PortType::Float), ("Y", PortType::Float)] },
  // Text
  NodeDef { kind: "text/format", title: "Format Text", category: "Text", inputs: &[("Value 1", PortType::Any), ("Value 2", PortType::Any), ("Value 3", PortType::Any), ("Value 4", PortType::Any)], outputs: &[("Text", PortType::Text)] },
  // Logic
  NodeDef { kind: "logic/if", title: "If", category: "Logic", inputs: &[("Condition", PortType::Bool), ("True", PortType::Shape), ("False", PortType::Shape)], outputs: &[("Result", PortType::Shape)] },
  NodeDef { kind: "logic/compare", title: "Compare", category: "Logic", inputs: &[("A", PortType::Float), ("B", PortType::Float)], outputs: &[("Result", PortType::Bool)] },
  NodeDef { kind: "logic/and", title: "And", category: "Logic", inputs: &[("A", PortType::Bool), ("B", PortType::Bool)], outputs: &[("Result", PortType::Bool)] },
  NodeDef { kind: "logic/or", title: "Or", category: "Logic", inputs: &[("A", PortType::Bool), ("B", PortType::Bool)], outputs: &[("Result", PortType::Bool)] },
  NodeDef { kind: "logic/not", title: "Not", category: "Logic", inputs: &[("Value", PortType::Bool)], outputs: &[("Result", PortType::Bool)] },
  // Math
  NodeDef { kind: "math/add", title: "Add", category: "Math", inputs: &[("A", PortType::Float), ("B", PortType::Float)], outputs: &[("Result", PortType::Float)] },
  NodeDef { kind: "math/sub", title: "Subtract", category: "Math", inputs: &[("A", PortType::Float), ("B", PortType::Float)], outputs: &[("Result", PortType::Float)] },
  NodeDef { kind: "math/mul", title: "Multiply", category: "Math", inputs: &[("A", PortType::Float), ("B", PortType::Float)], outputs: &[("Result", PortType::Float)] },
  NodeDef { kind: "math/div", title: "Divide", category: "Math", inputs: &[("A", PortType::Float), ("B", PortType::Float)], outputs: &[("Result", PortType::Float)] },
  NodeDef { kind: "math/clamp", title: "Clamp", category: "Math", inputs: &[("Value", PortType::Float), ("Min", PortType::Float), ("Max", PortType::Float)], outputs: &[("Result", PortType::Float)] },
  NodeDef { kind: "math/lerp", title: "Lerp", category: "Math", inputs: &[("A", PortType::Float), ("B", PortType::Float), ("T", PortType::Float)], outputs: &[("Result", PortType::Float)] },
  NodeDef { kind: "math/map", title: "Map Range", category: "Math", inputs: &[("Value", PortType::Float), ("In Min", PortType::Float), ("In Max", PortType::Float), ("Out Min", PortType::Float), ("Out Max", PortType::Float)], outputs: &[("Result", PortType::Float)] },
  // Color
  NodeDef { kind: "color/rgba", title: "Color", category: "Color", inputs: &[("R", PortType::Float), ("G", PortType::Float), ("B", PortType::Float), ("A", PortType::Float)], outputs: &[("Color", PortType::Color)] },
  NodeDef { kind: "color/hsva", title: "HSVA", category: "Color", inputs: &[("H", PortType::Float), ("S", PortType::Float), ("V", PortType::Float), ("A", PortType::Float)], outputs: &[("Color", PortType::Color)] },
  NodeDef { kind: "color/blend", title: "Blend", category: "Color", inputs: &[("A", PortType::Color), ("B", PortType::Color), ("T", PortType::Float)], outputs: &[("Color", PortType::Color)] },
  // Draw
  NodeDef { kind: "draw/rect", title: "Draw Rect", category: "Draw", inputs: &[("X", PortType::Float), ("Y", PortType::Float), ("W", PortType::Float), ("H", PortType::Float), ("Color", PortType::Color)], outputs: &[("Shape", PortType::Shape)] },
  NodeDef { kind: "draw/line", title: "Draw Line", category: "Draw", inputs: &[("X1", PortType::Float), ("Y1", PortType::Float), ("X2", PortType::Float), ("Y2", PortType::Float), ("Width", PortType::Float), ("Color", PortType::Color)], outputs: &[("Shape", PortType::Shape)] },
  NodeDef { kind: "draw/circle", title: "Draw Circle", category: "Draw", inputs: &[("X", PortType::Float), ("Y", PortType::Float), ("Radius", PortType::Float), ("Color", PortType::Color)], outputs: &[("Shape", PortType::Shape)] },
  NodeDef { kind: "draw/marker", title: "Draw Marker", category: "Draw", inputs: &[("X", PortType::Float), ("Y", PortType::Float), ("Size", PortType::Float), ("Color", PortType::Color)], outputs: &[("Shape", PortType::Shape)] },
  NodeDef { kind: "draw/text", title: "Draw Text", category: "Draw", inputs: &[("X", PortType::Float), ("Y", PortType::Float), ("Size", PortType::Float), ("Color", PortType::Color), ("Text", PortType::Text)], outputs: &[("Shape", PortType::Shape)] },
  NodeDef { kind: "draw/bar", title: "Draw Bar", category: "Draw", inputs: &[("X", PortType::Float), ("Y", PortType::Float), ("W", PortType::Float), ("H", PortType::Float), ("Fill", PortType::Float), ("Back", PortType::Color), ("Front", PortType::Color)], outputs: &[("Shape", PortType::Shape)] },
  // Utility
  NodeDef { kind: "util/comment", title: "Comment", category: "Utility", inputs: &[], outputs: &[] },
  NodeDef { kind: "util/debug", title: "Debug", category: "Utility", inputs: &[("Value", PortType::Any)], outputs: &[("Value", PortType::Any)] },
];

pub fn def_for(kind: &str) -> Option<&'static NodeDef> {
  NODE_DEFS.iter().find(|d| d.kind == kind)
}

pub fn constant_output(index: usize) -> Port {
  Port { name: format!("Value {}", index + 1), ty: PortType::Float, dir: PortDir::Out }
}

pub fn make_node(kind: &str, pos: [f32; 2]) -> Option<Node> {
  let def = def_for(kind)?;
  let inputs = def.inputs.iter().map(|(name, ty)| Port { name: name.to_string(), ty: *ty, dir: PortDir::In }).collect::<Vec<_>>();
  let mut outputs = def.outputs.iter().map(|(name, ty)| Port { name: name.to_string(), ty: *ty, dir: PortDir::Out }).collect::<Vec<_>>();
  let mut params = NodeParams::default();
  if kind == "input/constants" {
    outputs = vec![constant_output(0)];
    params.numbers = vec![0.0];
  }
  seed_params(kind, &mut params);
  Some(Node {
    id: 0,
    kind: def.kind.to_string(),
    title: def.title.to_string(),
    pos,
    inputs,
    outputs,
    params,
    layer_id: 0,
  })
}

fn seed_params(kind: &str, params: &mut NodeParams) {
  match kind {
    "input/memory" => params.strings = vec!["f64".into()],
    "address/expression" => params.strings = vec![String::new()],
    "address/route" => {
      params.numbers = vec![0.0, 0.0];
      params.bools = vec![false, false];
    }
    "entity/list" => {
      params.strings = vec!["pointer".into(), "literal".into(), "u32".into(), String::new()];
      params.numbers = vec![0.0, 8.0, 64.0, 256.0, 0.0];
    }
    "memory/read_field" => {
      params.strings = vec!["f32".into()];
      params.numbers = vec![0.0];
    }
    "memory/read_vector" => {
      params.strings = vec!["f32".into()];
      params.numbers = vec![0.0, 4.0, 8.0];
    }
    "memory/read_text" => {
      params.strings = vec!["utf8".into()];
      params.numbers = vec![0.0, 32.0];
    }
    "memory/read_matrix" => {
      params.strings = vec!["f32".into(), "row".into()];
      params.numbers = vec![0.0];
      params.bools = vec![false];
    }
    "cam/matrix" => {
      params.strings = vec!["memory".into(), "f32".into(), "row".into(), String::new()];
      let mut m = vec![0.0; 18];
      m[0] = 1.0;
      m[5] = 1.0;
      m[10] = 1.0;
      m[15] = 1.0;
      params.numbers = m;
      params.bools = vec![false];
    }
    "cam/viewport" => params.numbers = vec![0.0, 0.0, 1920.0, 1080.0],
    "world/offset" => params.numbers = vec![0.0, 0.0, 0.0],
    "project/screen" => {
      params.numbers = vec![0.0001, 10.0];
      params.bools = vec![true];
    }
    "project/map" => {
      params.numbers = vec![0.0, 0.0, 256.0, 256.0, -1000.0, 1000.0, -1000.0, 1000.0, 4.0];
      params.bools = vec![false];
    }
    "draw/marker" => params.strings = vec!["circle".into()],
    "color/rgba" => params.numbers = vec![255.0, 255.0, 255.0, 255.0],
    "color/hsva" => params.numbers = vec![0.0, 1.0, 1.0, 1.0],
    "text/format" => params.strings = vec!["{0}".into()],
    _ => {}
  }
}

pub fn categories() -> Vec<&'static str> {
  let mut out: Vec<&'static str> = Vec::new();
  for d in NODE_DEFS {
    if !out.contains(&d.category) {
      out.push(d.category);
    }
  }
  out
}
