// GL backend stub - to be filled by extracting from overlay backend
#[derive(Default)]
pub struct Renderer;
impl crate::Renderer for Renderer {
  type Error = ();
  fn new() -> Result<Self, ()> { Ok(Self) }
  fn draw(&mut self, _frame: &crate::Frame) -> Result<(), ()> { Ok(()) }
  fn resize(&mut self, _w: u32, _h: u32) {}
}
