use serde::{Deserialize, Serialize};

use super::{Node, NodeId, PortId};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Link {
  pub from_node: NodeId,
  pub from_port: PortId,
  pub to_node: NodeId,
  pub to_port: PortId,
  #[serde(default)]
  pub shared: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Graph {
  pub nodes: Vec<Node>,
  pub links: Vec<Link>,
  pub next_id: NodeId,
  pub pan: [f32; 2],
  pub zoom: f32,
}

impl Graph {
  pub fn new() -> Self {
    Self {
      nodes: Vec::new(),
      links: Vec::new(),
      next_id: 1,
      pan: [0.0, 0.0],
      zoom: 1.0,
    }
  }

  pub fn add_node(&mut self, mut node: Node) -> NodeId {
    let id = self.next_id;
    self.next_id += 1;
    node.id = id;
    self.nodes.push(node);
    id
  }

  pub fn remove_node(&mut self, id: NodeId) {
    self.nodes.retain(|n| n.id != id);
    self.links.retain(|l| l.from_node != id && l.to_node != id);
  }

  pub fn connect(&mut self, link: Link) -> bool {
    if link.from_node == link.to_node {
      return false;
    }
    self.links.retain(|l| !(l.to_node == link.to_node && l.to_port == link.to_port));
    self.links.push(link);
    true
  }

  pub fn disconnect(&mut self, to_node: NodeId, to_port: PortId) {
    self.links.retain(|l| !(l.to_node == to_node && l.to_port == to_port));
  }

  pub fn node(&self, id: NodeId) -> Option<&Node> {
    self.nodes.iter().find(|n| n.id == id)
  }

  pub fn node_mut(&mut self, id: NodeId) -> Option<&mut Node> {
    self.nodes.iter_mut().find(|n| n.id == id)
  }

  pub fn input_source(&self, node: NodeId, port: PortId) -> Option<(NodeId, PortId)> {
    self.links.iter().find(|l| l.to_node == node && l.to_port == port).map(|l| (l.from_node, l.from_port))
  }

  pub fn draw_nodes(&self) -> impl Iterator<Item = &Node> {
    self.nodes.iter().filter(|n| n.kind.starts_with("draw/"))
  }

  pub fn bounds(&self) -> Option<[f32; 4]> {
    let mut it = self.nodes.iter();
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
}
