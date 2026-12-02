use serde::{Deserialize, Serialize};

pub type NodeId = u64;
pub type PortId = u32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortDir {
  In,
  Out,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PortType {
  Any,
  Float,
  Int,
  Bool,
  Color,
  Vec2,
  Vec3,
  Address,
  Series,
  Matrix,
  Viewport,
  Shape,
  Text,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Port {
  pub name: String,
  pub ty: PortType,
  pub dir: PortDir,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Node {
  pub id: NodeId,
  pub kind: String,
  pub title: String,
  pub pos: [f32; 2],
  pub inputs: Vec<Port>,
  pub outputs: Vec<Port>,
  pub params: NodeParams,
  #[serde(default)]
  pub layer_id: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct NodeParams {
  pub numbers: Vec<f64>,
  pub strings: Vec<String>,
  pub colors: Vec<[u8; 4]>,
  pub bools: Vec<bool>,
}

impl NodeParams {
  pub fn number(&self, idx: usize, default: f64) -> f64 {
    self.numbers.get(idx).copied().unwrap_or(default)
  }

  pub fn string(&self, idx: usize) -> &str {
    self.strings.get(idx).map(|s| s.as_str()).unwrap_or("")
  }

  pub fn color(&self, idx: usize, default: [u8; 4]) -> [u8; 4] {
    self.colors.get(idx).copied().unwrap_or(default)
  }

  pub fn bool(&self, idx: usize, default: bool) -> bool {
    self.bools.get(idx).copied().unwrap_or(default)
  }
}
