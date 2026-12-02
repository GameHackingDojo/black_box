#[derive(Clone, Debug)]
pub struct Vertex {
  pub pos: [f32; 2],
  pub uv: [f32; 2],
  pub col: [u8; 4],
}

#[derive(Clone, Debug)]
pub struct Mesh {
  pub vertices: Vec<Vertex>,
  pub indices: Vec<u32>,
  pub texture_id: u32,
}

#[derive(Clone, Debug)]
pub struct DrawCmd {
  pub mesh: Mesh,
  pub clip_rect: [f32; 4], // (x0,y0,x1,y1)
}

#[derive(Clone, Debug)]
pub struct Frame {
  pub width: f32,
  pub height: f32,
  pub cmds: Vec<DrawCmd>,
  pub textures: TextureDeltas,
}

#[derive(Clone, Debug, Default)]
pub struct TextureDelta {
  pub id: u32,
  pub data: Option<Vec<u8>>, // RGBA32
  pub width: u32,
  pub height: u32,
  pub x: Option<u32>,
  pub y: Option<u32>,
  pub free: bool,
}

#[derive(Clone, Debug, Default)]
pub struct TextureDeltas {
  pub set: Vec<TextureDelta>,
  pub free: Vec<u32>,
}

pub trait Renderer {
  type Error;
  fn new() -> Result<Self, Self::Error>
  where
    Self: Sized;
  fn draw(&mut self, frame: &Frame) -> Result<(), Self::Error>;
  fn resize(&mut self, w: u32, h: u32);
}
