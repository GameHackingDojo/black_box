use shm_abi::{OVERLAY_MAX_SHAPES, OverlayShape, ShapeKind, ShapePoint};

pub fn make_shape(kind: ShapeKind, color: u32, width: f32, points: &[(f32, f32)], text: &str) -> OverlayShape {
  let mut shape = OverlayShape::default();
  shape.kind = kind as u32;
  shape.color = color;
  shape.width = width;
  let n = points.len().min(shape.points.len());
  for (dst, (x, y)) in shape.points.iter_mut().zip(points.iter()).take(n) {
    *dst = ShapePoint { x: *x, y: *y };
  }
  shape.point_count = n as u32;
  let bytes = text.as_bytes();
  let len = bytes.len().min(shape.text.len() - 1);
  shape.text[..len].copy_from_slice(&bytes[..len]);
  shape
}

pub fn shape_bounds(shape: &OverlayShape) -> Option<(f32, f32, f32, f32)> {
  let n = (shape.point_count as usize).min(shape.points.len());
  if n == 0 {
    return None;
  }
  let mut b = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
  for p in shape.points.iter().take(n) {
    b.0 = b.0.min(p.x);
    b.1 = b.1.min(p.y);
    b.2 = b.2.max(p.x);
    b.3 = b.3.max(p.y);
  }
  if shape.kind == ShapeKind::Ellipse as u32 && n == 2 {
    let (cx, cy) = ((b.0 + b.2) * 0.5, (b.1 + b.3) * 0.5);
    let (rx, ry) = ((b.2 - b.0) * 0.5, (b.3 - b.1) * 0.5);
    b = (cx - rx, cy - ry, cx + rx, cy + ry);
  }
  Some(b)
}

#[derive(Clone, Debug, Default)]
pub struct Doc {
  pub shapes: Vec<OverlayShape>,
  pub seq: u64,
}

impl Doc {
  pub fn new() -> Self {
    Self { shapes: Vec::with_capacity(OVERLAY_MAX_SHAPES), seq: 0 }
  }

  pub fn clear(&mut self) {
    self.shapes.clear();
    self.seq += 1;
  }

  pub fn add(&mut self, shape: OverlayShape) {
    if self.shapes.len() < OVERLAY_MAX_SHAPES {
      self.shapes.push(shape);
      self.seq += 1;
    }
  }

  pub fn remove_last(&mut self) {
    if self.shapes.pop().is_some() {
      self.seq += 1;
    }
  }

  pub fn remove(&mut self, idx: usize) {
    if idx < self.shapes.len() {
      self.shapes.remove(idx);
      self.seq += 1;
    }
  }
}

#[derive(Clone, Debug)]
pub struct History {
  pub undo: Vec<Doc>,
  pub redo: Vec<Doc>,
}

impl Default for History {
  fn default() -> Self {
    Self { undo: Vec::new(), redo: Vec::new() }
  }
}

impl History {
  pub fn push(&mut self, doc: Doc) {
    self.undo.push(doc);
    self.redo.clear();
  }

  pub fn undo(&mut self, cur: &mut Doc) -> bool {
    if let Some(prev) = self.undo.pop() {
      self.redo.push(cur.clone());
      *cur = prev;
      true
    } else {
      false
    }
  }

  pub fn redo(&mut self, cur: &mut Doc) -> bool {
    if let Some(next) = self.redo.pop() {
      self.undo.push(cur.clone());
      *cur = next;
      true
    } else {
      false
    }
  }

  pub fn can_undo(&self) -> bool {
    !self.undo.is_empty()
  }

  pub fn can_redo(&self) -> bool {
    !self.redo.is_empty()
  }
}
