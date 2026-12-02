use crate::{Frame, Renderer};

#[derive(Default)]
pub struct MockRenderer {
  pub frames: Vec<Frame>,
}

impl Renderer for MockRenderer {
  type Error = ();

  fn new() -> Result<Self, ()> {
    Ok(Self { frames: Vec::new() })
  }

  fn draw(&mut self, frame: &Frame) -> Result<(), ()> {
    self.frames.push(frame.clone());
    Ok(())
  }

  fn resize(&mut self, _w: u32, _h: u32) {}
}

impl MockRenderer {
  pub fn last_frame(&self) -> Option<&Frame> {
    self.frames.last()
  }

  pub fn vertex_count(&self) -> usize {
    self.frames.iter().flat_map(|f| &f.cmds).map(|c| c.mesh.vertices.len()).sum()
  }
}
