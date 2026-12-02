use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use super::{Graph, NodeId, PortId};
use shm_abi::{OverlayShape, ShapeKind, ShapePoint, STUDIO_BASE_H, STUDIO_BASE_W};

/// A source of target memory and address names for the graph.
///
/// Studio owns the evaluator; the application supplies this trait so every
/// graph read goes through the selected black_box `Accessor` and its operation
/// mode instead of a second, external read path.
pub trait MemorySource: Send + Sync {
  fn read(&self, address: u64, length: usize) -> Result<Vec<u8>, String>;
  fn resolve(&self, expression: &str) -> Result<u64, String>;
  fn pointer_size(&self) -> usize;
  fn is_little_endian(&self) -> bool {
    true
  }
}

#[derive(Clone, Debug)]
pub enum Value {
  Float(f64),
  Int(i64),
  Bool(bool),
  Color([u8; 4]),
  Vec2([f32; 2]),
  Vec3([f64; 3]),
  Address(u64),
  Matrix([f64; 16]),
  Viewport([f64; 4]),
  Shapes(Vec<OverlayShape>),
  Text(String),
  List(Vec<Value>),
  None,
}

impl Value {
  pub fn as_f64(&self) -> f64 {
    match self {
      Value::Float(v) => *v,
      Value::Int(v) => *v as f64,
      Value::Bool(v) => {
        if *v {
          1.0
        } else {
          0.0
        }
      }
      Value::Address(v) => *v as f64,
      Value::Matrix(m) => m[0],
      Value::Viewport(v) => v[0],
      Value::Vec2(v) => v[0] as f64,
      Value::Vec3(v) => v[0],
      Value::List(v) => v.first().map(Value::as_f64).unwrap_or(0.0),
      _ => 0.0,
    }
  }

  pub fn as_bool(&self) -> bool {
    match self {
      Value::Bool(v) => *v,
      Value::Float(v) => *v != 0.0,
      Value::Int(v) => *v != 0,
      Value::Address(v) => *v != 0,
      Value::List(v) => v.first().is_some_and(Value::as_bool),
      _ => false,
    }
  }

  pub fn as_color(&self) -> [u8; 4] {
    match self {
      Value::Color(c) => *c,
      Value::List(v) => v.first().map(Value::as_color).unwrap_or([255, 255, 255, 255]),
      _ => [255, 255, 255, 255],
    }
  }

  pub fn as_address(&self) -> u64 {
    match self {
      Value::Address(v) => *v,
      Value::Float(v) if v.is_finite() => *v as u64,
      Value::Int(v) => *v as u64,
      Value::List(v) => v.first().map(Value::as_address).unwrap_or(0),
      _ => 0,
    }
  }

  pub fn as_vec3(&self) -> [f64; 3] {
    match self {
      Value::Vec3(v) => *v,
      Value::Vec2(v) => [v[0] as f64, v[1] as f64, 0.0],
      Value::List(v) => v.first().map(Value::as_vec3).unwrap_or([0.0; 3]),
      _ => [0.0; 3],
    }
  }

  pub fn as_matrix(&self) -> [f64; 16] {
    match self {
      Value::Matrix(m) => *m,
      Value::List(v) => v.first().map(Value::as_matrix).unwrap_or_else(identity_matrix),
      _ => identity_matrix(),
    }
  }

  pub fn as_viewport(&self) -> [f64; 4] {
    match self {
      Value::Viewport(v) => *v,
      Value::List(v) => v.first().map(Value::as_viewport).unwrap_or([0.0, 0.0, STUDIO_BASE_W as f64, STUDIO_BASE_H as f64]),
      _ => [0.0, 0.0, STUDIO_BASE_W as f64, STUDIO_BASE_H as f64],
    }
  }

  pub fn as_text(&self) -> String {
    match self {
      Value::Text(s) => s.clone(),
      Value::Float(v) => format_number(*v),
      Value::Int(v) => v.to_string(),
      Value::Bool(v) => if *v { "true" } else { "false" }.to_string(),
      Value::Address(v) => format!("0x{v:X}"),
      Value::Color(c) => format!("#{:02X}{:02X}{:02X}{:02X}", c[0], c[1], c[2], c[3]),
      Value::Vec3(v) => format!("{}, {}, {}", format_number(v[0]), format_number(v[1]), format_number(v[2])),
      Value::Vec2(v) => format!("{}, {}", format_number(v[0] as f64), format_number(v[1] as f64)),
      Value::List(v) => v.first().map(Value::as_text).unwrap_or_default(),
      _ => String::new(),
    }
  }

  pub fn as_items(&self) -> Vec<Value> {
    match self {
      Value::List(v) => v.clone(),
      Value::None => Vec::new(),
      _ => vec![self.clone()],
    }
  }

  pub fn as_shapes(&self) -> &[OverlayShape] {
    match self {
      Value::Shapes(s) => s,
      _ => &[],
    }
  }

  pub fn is_shapes(&self) -> bool {
    matches!(self, Value::Shapes(_))
  }
}

#[derive(Clone, Default)]
pub struct EvalContext {
  pub time: f64,
  pub values: HashMap<u64, f64>,
  pub source: Option<Arc<dyn MemorySource>>,
}

impl fmt::Debug for EvalContext {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("EvalContext")
      .field("time", &self.time)
      .field("values", &self.values.len())
      .field("source", &self.source.is_some())
      .finish()
  }
}

impl EvalContext {
  pub fn with_source(mut self, source: Arc<dyn MemorySource>) -> Self {
    self.source = Some(source);
    self
  }
}

pub struct Evaluator<'a> {
  graph: &'a Graph,
  ctx: &'a EvalContext,
  cache: HashMap<(NodeId, PortId), Value>,
  entities: HashMap<NodeId, Vec<u64>>,
  screen: HashMap<NodeId, Vec<Projected>>,
  map_points: HashMap<NodeId, Vec<(f64, f64)>>,
  visiting: Vec<NodeId>,
}

impl<'a> Evaluator<'a> {
  pub fn new(graph: &'a Graph, ctx: &'a EvalContext) -> Self {
    Self {
      graph,
      ctx,
      cache: HashMap::new(),
      entities: HashMap::new(),
      screen: HashMap::new(),
      map_points: HashMap::new(),
      visiting: Vec::new(),
    }
  }

  pub fn output(&mut self, node: NodeId, port: PortId) -> Value {
    if let Some(v) = self.cache.get(&(node, port)) {
      return v.clone();
    }
    if self.visiting.contains(&node) {
      return Value::None;
    }
    self.visiting.push(node);
    let value = self.eval_node(node, port);
    self.visiting.pop();
    self.cache.insert((node, port), value.clone());
    value
  }

  fn input(&mut self, node: NodeId, port: PortId, default: Value) -> Value {
    match self.graph.input_source(node, port) {
      Some((src, src_port)) => self.output(src, src_port),
      None => default,
    }
  }

  fn input_f64(&mut self, node: NodeId, port: PortId, default: f64) -> f64 {
    self.input(node, port, Value::Float(default)).as_f64()
  }

  fn input_bool(&mut self, node: NodeId, port: PortId, default: bool) -> bool {
    self.input(node, port, Value::Bool(default)).as_bool()
  }

  fn input_color(&mut self, node: NodeId, port: PortId, default: [u8; 4]) -> [u8; 4] {
    self.input(node, port, Value::Color(default)).as_color()
  }

  fn input_series(&mut self, node: NodeId, port: PortId, default: Value) -> Vec<Value> {
    self.input(node, port, default).as_items()
  }

  fn item_count(series: &[Vec<Value>]) -> Option<usize> {
    if series.iter().any(Vec::is_empty) {
      return None;
    }
    Some(series.iter().map(Vec::len).max().unwrap_or(1))
  }

  fn item_at(series: &[Vec<Value>], index: usize, defaults: &[Value]) -> Vec<Value> {
    series
      .iter()
      .zip(defaults)
      .map(|(items, default)| {
        if items.len() == 1 {
          items[0].clone()
        } else {
          items.get(index).cloned().unwrap_or_else(|| default.clone())
        }
      })
      .collect()
  }

  fn broadcast_value(&mut self, id: NodeId, ports: &[(usize, Value)], f: impl Fn(&[Value]) -> Value) -> Value {
    let series: Vec<Vec<Value>> = ports.iter().map(|(port, default)| self.input_series(id, *port as PortId, default.clone())).collect();
    let defaults: Vec<Value> = ports.iter().map(|(_, default)| default.clone()).collect();
    let Some(count) = Self::item_count(&series) else { return Value::List(Vec::new()) };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
      out.push(f(&Self::item_at(&series, i, &defaults)));
    }
    series_value(out)
  }

  fn broadcast_shapes(&mut self, id: NodeId, ports: &[(usize, Value)], mut f: impl FnMut(&[Value]) -> Vec<OverlayShape>) -> Value {
    let series: Vec<Vec<Value>> = ports.iter().map(|(port, default)| self.input_series(id, *port as PortId, default.clone())).collect();
    let defaults: Vec<Value> = ports.iter().map(|(_, default)| default.clone()).collect();
    let Some(count) = Self::item_count(&series) else { return Value::Shapes(Vec::new()) };
    let mut out = Vec::new();
    for i in 0..count {
      out.extend(f(&Self::item_at(&series, i, &defaults)));
    }
    Value::Shapes(out)
  }

  fn eval_node(&mut self, id: NodeId, port: PortId) -> Value {
    let Some(node) = self.graph.node(id) else { return Value::None };
    let kind = node.kind.clone();
    let params = node.params.clone();
    match kind.as_str() {
      "input/constants" => {
        if (port as usize) < params.numbers.len() {
          Value::Float(params.numbers[port as usize])
        } else {
          Value::Float(params.number(0, 0.0))
        }
      }
      "input/time" => Value::Float(self.ctx.time),
      "input/memory" => {
        let ty = ScalarType::parse(params.string(0));
        let addresses = self.input_series(id, 0, Value::Address(0));
        let values: Vec<Value> = addresses
          .iter()
          .map(|address| {
            let address = address.as_address();
            Value::Float(read_scalar_source_or_values(self.ctx.source.as_deref(), &self.ctx.values, address, ty).unwrap_or(0.0))
          })
          .collect();
        series_value(values)
      }
      "input/register" => {
        let idx = self.input_f64(id, 0, 0.0) as u64;
        Value::Float(self.ctx.values.get(&(0x1_0000_0000 + idx)).copied().unwrap_or(0.0))
      }
      "address/expression" => {
        let expr = params.string(0);
        let address = match self.ctx.source.as_deref() {
          Some(source) => source.resolve(expr).unwrap_or(0),
          None => parse_literal(expr).unwrap_or(0),
        };
        Value::Address(address)
      }
      "address/route" => {
        let bases = self.input_series(id, 0, Value::Address(0));
        let steps = params.numbers.clone();
        let follow = params.bools.clone();
        let source = self.ctx.source.clone();
        let mut out = Vec::new();
        for base in bases {
          let mut current = base.as_address();
          let mut valid = true;
          for (i, offset) in steps.iter().enumerate() {
            current = current.wrapping_add(*offset as i64 as u64);
            if follow.get(i).copied().unwrap_or(false) {
              match source.as_deref().and_then(|s| read_pointer(s, current).ok()) {
                Some(next) if next != 0 => current = next,
                _ => {
                  valid = false;
                  break;
                }
              }
            }
          }
          if valid {
            out.push(Value::Address(current));
          }
        }
        series_value(out)
      }
      "entity/list" => {
        let entities = self.entity_list(id);
        if port == 0 {
          series_value(entities.into_iter().map(Value::Address).collect())
        } else {
          Value::Float(entities.len() as f64)
        }
      }
      "memory/read_field" => {
        let ty = ScalarType::parse(params.string(0));
        let offset = params.number(0, 0.0) as i64 as u64;
        let addresses = self.input_series(id, 0, Value::List(Vec::new()));
        let values = addresses
          .iter()
          .map(|address| {
            let address = address.as_address().wrapping_add(offset);
            read_scalar_source_or_values(self.ctx.source.as_deref(), &self.ctx.values, address, ty).unwrap_or(0.0)
          })
          .map(Value::Float)
          .collect();
        series_value(values)
      }
      "memory/read_vector" => {
        let ty = ScalarType::parse(params.string(0));
        let offsets = [params.number(0, 0.0) as i64 as u64, params.number(1, 4.0) as i64 as u64, params.number(2, 8.0) as i64 as u64];
        let addresses = self.input_series(id, 0, Value::List(Vec::new()));
        let values = addresses
          .iter()
          .map(|address| {
            let base = address.as_address();
            let mut point = [0.0; 3];
            for (axis, offset) in offsets.iter().enumerate() {
              point[axis] =
                read_scalar_source_or_values(self.ctx.source.as_deref(), &self.ctx.values, base.wrapping_add(*offset), ty).unwrap_or(0.0);
            }
            Value::Vec3(point)
          })
          .collect();
        series_value(values)
      }
      "memory/read_text" => {
        let offset = params.number(0, 0.0) as i64 as u64;
        let max_len = (params.number(1, 32.0) as usize).clamp(1, 4096);
        let encoding = params.string(0);
        let addresses = self.input_series(id, 0, Value::List(Vec::new()));
        let values = addresses
          .iter()
          .map(|address| {
            let address = address.as_address().wrapping_add(offset);
            let text = self
              .ctx
              .source
              .as_deref()
              .and_then(|source| read_text(source, address, max_len, encoding).ok())
              .unwrap_or_default();
            Value::Text(text)
          })
          .collect();
        series_value(values)
      }
      "memory/read_matrix" => {
        let address = self.input(id, 0, Value::Address(0)).as_address();
        let ty = ScalarType::parse(params.string(0));
        let layout = params.string(1);
        let stride = params.number(0, 0.0) as usize;
        let transpose = params.bools.first().copied().unwrap_or(false);
        let matrix = self
          .ctx
          .source
          .as_deref()
          .and_then(|source| read_matrix(source, address, ty, stride, layout, transpose).ok())
          .unwrap_or_else(identity_matrix);
        Value::Matrix(matrix)
      }
      "cam/matrix" => {
        let source_mode = params.string(0);
        let transpose = params.bools.first().copied().unwrap_or(false);
        let matrix = if source_mode.eq_ignore_ascii_case("constant") {
          let mut raw = [0.0; 16];
          for (i, value) in raw.iter_mut().enumerate() {
            *value = params.number(i, if i % 5 == 0 { 1.0 } else { 0.0 });
          }
          if transpose {
            transpose_matrix(&raw)
          } else {
            raw
          }
        } else {
          let ty = ScalarType::parse(params.string(1));
          let layout = params.string(2);
          let stride = params.number(16, 0.0) as usize;
          let input = self.input(id, 0, Value::Address(0)).as_address();
          let expression = params.string(3);
          let address = if input != 0 {
            input
          } else if !expression.trim().is_empty() {
            self.ctx.source.as_deref().and_then(|source| source.resolve(expression).ok()).unwrap_or(0)
          } else {
            params.number(17, 0.0) as i64 as u64
          };
          self
            .ctx
            .source
            .as_deref()
            .and_then(|source| read_matrix(source, address, ty, stride, layout, transpose).ok())
            .unwrap_or_else(identity_matrix)
        };
        Value::Matrix(matrix)
      }
      "cam/viewport" => {
        let viewport = [params.number(0, 0.0), params.number(1, 0.0), params.number(2, 1920.0), params.number(3, 1080.0)];
        match port {
          0 => Value::Viewport(viewport),
          1 => Value::Float(viewport[0]),
          2 => Value::Float(viewport[1]),
          3 => Value::Float(viewport[2]),
          _ => Value::Float(viewport[3]),
        }
      }
      "world/offset" => {
        let offset = [params.number(0, 0.0), params.number(1, 0.0), params.number(2, 0.0)];
        let points = self.input_series(id, 0, Value::List(Vec::new()));
        let out = points
          .into_iter()
          .map(|point| {
            let p = point.as_vec3();
            Value::Vec3([p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]])
          })
          .collect();
        series_value(out)
      }
      "project/screen" => {
        let points = self.screen_points(id);
        let values: Vec<Value> = points
          .iter()
          .map(|p| match port {
            0 => Value::Float(p.x),
            1 => Value::Float(p.y),
            2 => Value::Float(p.scale),
            _ => Value::Float(p.depth),
          })
          .collect();
        series_value(values)
      }
      "project/map" => {
        let points = self.map_projection(id);
        let values: Vec<Value> = points
          .iter()
          .map(|(x, y)| Value::Float(if port == 0 { *x } else { *y }))
          .collect();
        series_value(values)
      }
      "text/format" => {
        let template = params.string(0).to_string();
        let defaults = [Value::Text(String::new()), Value::Text(String::new()), Value::Text(String::new()), Value::Text(String::new())];
        self.broadcast_value(id, &[(0, defaults[0].clone()), (1, defaults[1].clone()), (2, defaults[2].clone()), (3, defaults[3].clone())], |values| {
          Value::Text(format_template(&template, values))
        })
      }
      "logic/if" => {
        if self.input_bool(id, 0, false) {
          self.input(id, 1, Value::None)
        } else {
          self.input(id, 2, Value::None)
        }
      }
      "logic/compare" => {
        let op = params.string(0).to_string();
        self.broadcast_value(id, &[(0, Value::Float(0.0)), (1, Value::Float(0.0))], |values| {
          let a = values[0].as_f64();
          let b = values[1].as_f64();
          Value::Bool(match op.as_str() {
            "==" => a == b,
            "!=" => a != b,
            "<" => a < b,
            "<=" => a <= b,
            ">" => a > b,
            ">=" => a >= b,
            _ => false,
          })
        })
      }
      "logic/and" => {
        self.broadcast_value(id, &[(0, Value::Bool(false)), (1, Value::Bool(false))], |v| Value::Bool(v[0].as_bool() && v[1].as_bool()))
      }
      "logic/or" => {
        self.broadcast_value(id, &[(0, Value::Bool(false)), (1, Value::Bool(false))], |v| Value::Bool(v[0].as_bool() || v[1].as_bool()))
      }
      "logic/not" => self.broadcast_value(id, &[(0, Value::Bool(false))], |v| Value::Bool(!v[0].as_bool())),
      "math/add" => self.broadcast_value(id, &[(0, Value::Float(0.0)), (1, Value::Float(0.0))], |v| Value::Float(v[0].as_f64() + v[1].as_f64())),
      "math/sub" => self.broadcast_value(id, &[(0, Value::Float(0.0)), (1, Value::Float(0.0))], |v| Value::Float(v[0].as_f64() - v[1].as_f64())),
      "math/mul" => self.broadcast_value(id, &[(0, Value::Float(1.0)), (1, Value::Float(1.0))], |v| Value::Float(v[0].as_f64() * v[1].as_f64())),
      "math/div" => self.broadcast_value(id, &[(0, Value::Float(0.0)), (1, Value::Float(1.0))], |v| {
        let b = v[1].as_f64();
        Value::Float(if b == 0.0 { 0.0 } else { v[0].as_f64() / b })
      }),
      "math/clamp" => self.broadcast_value(id, &[(0, Value::Float(0.0)), (1, Value::Float(0.0)), (2, Value::Float(1.0))], |v| {
        let value = v[0].as_f64();
        let lo = v[1].as_f64();
        let hi = v[2].as_f64();
        Value::Float(value.clamp(lo.min(hi), hi.max(lo)))
      }),
      "math/lerp" => self.broadcast_value(id, &[(0, Value::Float(0.0)), (1, Value::Float(1.0)), (2, Value::Float(0.5))], |v| {
        let a = v[0].as_f64();
        let b = v[1].as_f64();
        let t = v[2].as_f64();
        Value::Float(a + (b - a) * t)
      }),
      "math/map" => self.broadcast_value(
        id,
        &[
          (0, Value::Float(0.0)),
          (1, Value::Float(0.0)),
          (2, Value::Float(1.0)),
          (3, Value::Float(0.0)),
          (4, Value::Float(1.0)),
        ],
        |v| {
          let value = v[0].as_f64();
          let i0 = v[1].as_f64();
          let i1 = v[2].as_f64();
          let o0 = v[3].as_f64();
          let o1 = v[4].as_f64();
          Value::Float(if (i1 - i0).abs() < f64::EPSILON { o0 } else { o0 + (value - i0) / (i1 - i0) * (o1 - o0) })
        },
      ),
      "color/rgba" => self.broadcast_value(
        id,
        &[
          (0, Value::Float(params.number(0, 255.0))),
          (1, Value::Float(params.number(1, 255.0))),
          (2, Value::Float(params.number(2, 255.0))),
          (3, Value::Float(params.number(3, 255.0))),
        ],
        |v| {
          Value::Color([
            v[0].as_f64().clamp(0.0, 255.0) as u8,
            v[1].as_f64().clamp(0.0, 255.0) as u8,
            v[2].as_f64().clamp(0.0, 255.0) as u8,
            v[3].as_f64().clamp(0.0, 255.0) as u8,
          ])
        },
      ),
      "color/hsva" => self.broadcast_value(
        id,
        &[
          (0, Value::Float(params.number(0, 0.0))),
          (1, Value::Float(params.number(1, 1.0))),
          (2, Value::Float(params.number(2, 1.0))),
          (3, Value::Float(params.number(3, 1.0))),
        ],
        |v| {
          let h = v[0].as_f64() / 360.0;
          let s = v[1].as_f64();
          let value = v[2].as_f64();
          let a = v[3].as_f64();
          let [r, g, b] = hsv_to_rgb(h, s, value);
          Value::Color([r, g, b, (a.clamp(0.0, 1.0) * 255.0) as u8])
        },
      ),
      "color/blend" => self.broadcast_value(
        id,
        &[(0, Value::Color([0, 0, 0, 255])), (1, Value::Color([255, 255, 255, 255])), (2, Value::Float(0.5))],
        |v| {
          let a = v[0].as_color();
          let b = v[1].as_color();
          let t = v[2].as_f64().clamp(0.0, 1.0);
          let mix = |x: u8, y: u8| (x as f64 + (y as f64 - x as f64) * t) as u8;
          Value::Color([mix(a[0], b[0]), mix(a[1], b[1]), mix(a[2], b[2]), mix(a[3], b[3])])
        },
      ),
      "draw/rect" => self.broadcast_shapes(
        id,
        &[(0, Value::Float(0.0)), (1, Value::Float(0.0)), (2, Value::Float(100.0)), (3, Value::Float(100.0)), (4, Value::Color([255, 255, 255, 255]))],
        |v| {
          let (x, y, w, h) = (v[0].as_f64() as f32, v[1].as_f64() as f32, v[2].as_f64() as f32, v[3].as_f64() as f32);
          if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() {
            return Vec::new();
          }
          vec![Self::rect(x, y, w, h, v[4].as_color())]
        },
      ),
      "draw/line" => self.broadcast_shapes(
        id,
        &[
          (0, Value::Float(0.0)),
          (1, Value::Float(0.0)),
          (2, Value::Float(100.0)),
          (3, Value::Float(100.0)),
          (4, Value::Float(2.0)),
          (5, Value::Color([255, 255, 255, 255])),
        ],
        |v| {
          let (x1, y1, x2, y2, width) = (v[0].as_f64() as f32, v[1].as_f64() as f32, v[2].as_f64() as f32, v[3].as_f64() as f32, v[4].as_f64() as f32);
          if !x1.is_finite() || !y1.is_finite() || !x2.is_finite() || !y2.is_finite() || !width.is_finite() {
            return Vec::new();
          }
          let mut shape = OverlayShape::default();
          shape.kind = ShapeKind::Line as u32;
          shape.color = u32::from_le_bytes(v[5].as_color());
          shape.width = width;
          shape.point_count = 2;
          shape.points[0] = ShapePoint { x: x1, y: y1 };
          shape.points[1] = ShapePoint { x: x2, y: y2 };
          vec![shape]
        },
      ),
      "draw/circle" => self.broadcast_shapes(
        id,
        &[(0, Value::Float(0.0)), (1, Value::Float(0.0)), (2, Value::Float(50.0)), (3, Value::Color([255, 255, 255, 255]))],
        |v| {
          let (x, y, r) = (v[0].as_f64() as f32, v[1].as_f64() as f32, v[2].as_f64() as f32);
          if !x.is_finite() || !y.is_finite() || !r.is_finite() {
            return Vec::new();
          }
          vec![Self::ellipse(x, y, r, v[3].as_color())]
        },
      ),
      "draw/marker" => {
        let style = params.string(0).to_string();
        self.broadcast_shapes(
          id,
          &[(0, Value::Float(0.0)), (1, Value::Float(0.0)), (2, Value::Float(4.0)), (3, Value::Color([255, 255, 255, 255]))],
          |v| marker(v[0].as_f64() as f32, v[1].as_f64() as f32, v[2].as_f64() as f32, v[3].as_color(), &style),
        )
      }
      "draw/text" => {
        let fallback = params.string(0).to_string();
        self.broadcast_shapes(
          id,
          &[
            (0, Value::Float(0.0)),
            (1, Value::Float(0.0)),
            (2, Value::Float(14.0)),
            (3, Value::Color([255, 255, 255, 255])),
            (4, Value::Text(fallback)),
          ],
          |v| {
            let (x, y, size) = (v[0].as_f64() as f32, v[1].as_f64() as f32, v[2].as_f64() as f32);
            if !x.is_finite() || !y.is_finite() || !size.is_finite() {
              return Vec::new();
            }
            let mut shape = OverlayShape::default();
            shape.kind = ShapeKind::Text as u32;
            shape.color = u32::from_le_bytes(v[3].as_color());
            shape.width = size;
            shape.point_count = 1;
            shape.points[0] = ShapePoint { x, y };
            set_shape_text(&mut shape, &v[4].as_text());
            vec![shape]
          },
        )
      }
      "draw/bar" => self.broadcast_shapes(
        id,
        &[
          (0, Value::Float(0.0)),
          (1, Value::Float(0.0)),
          (2, Value::Float(200.0)),
          (3, Value::Float(16.0)),
          (4, Value::Float(1.0)),
          (5, Value::Color([0, 0, 0, 180])),
          (6, Value::Color([80, 220, 120, 255])),
        ],
        |v| {
          let x = v[0].as_f64() as f32;
          let y = v[1].as_f64() as f32;
          let w = v[2].as_f64() as f32;
          let h = v[3].as_f64() as f32;
          if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() {
            return Vec::new();
          }
          let fill = v[4].as_f64();
          let fill = if fill.is_nan() { 0.0 } else { fill.clamp(0.0, 1.0) } as f32;
          vec![Self::rect(x, y, w, h, v[5].as_color()), Self::rect(x, y, w * fill, h, v[6].as_color())]
        },
      ),
      "util/debug" => self.input(id, 0, Value::None),
      _ => Value::None,
    }
  }

  fn entity_list(&mut self, id: NodeId) -> Vec<u64> {
    if let Some(entities) = self.entities.get(&id) {
      return entities.clone();
    }
    let Some(node) = self.graph.node(id) else { return Vec::new() };
    let params = node.params.clone();
    let mode = params.string(0).to_ascii_lowercase();
    let first = params.number(0, 0.0) as i64 as u64;
    let stride = params.number(1, 8.0).max(1.0) as i64 as u64;
    let literal = params.number(2, 64.0).max(0.0) as usize;
    let cap = (params.number(3, 256.0).max(1.0) as usize).min(MAX_ENTITIES);
    let bases = self.input_series(id, 0, Value::List(Vec::new()));
    let limit_mode = params.string(1).trim().to_ascii_lowercase();
    let limit_type = ScalarType::parse(params.string(2));
    let limit_offset = params.number(4, 0.0) as i64 as u64;
    let first_base = bases.first().map(Value::as_address).unwrap_or(0);
    let mut limit = literal;
    if limit_mode == "input" && self.graph.input_source(id, 1).is_some() {
      limit = self.input_series(id, 1, Value::Float(0.0)).first().map(Value::as_f64).unwrap_or(0.0).max(0.0) as usize;
    } else if limit_mode == "address" || limit_mode == "base" {
      let address = if limit_mode == "base" {
        first_base.wrapping_add(limit_offset)
      } else {
        self.ctx.source.as_deref().and_then(|source| source.resolve(params.string(3)).ok()).unwrap_or(0).wrapping_add(limit_offset)
      };
      if address != 0 {
        if let Some(value) = self.ctx.source.as_deref().and_then(|source| read_scalar(source, address, limit_type).ok()) {
          limit = value.max(0.0) as usize;
        }
      }
    }
    let limit = limit.min(cap);

    let source = self.ctx.source.clone();
    let mut out = Vec::new();
    for base in bases {
      let base = base.as_address();
      if base == 0 {
        continue;
      }
      match mode.as_str() {
        "inline" | "array" => {
          for i in 0..limit {
            out.push(base.wrapping_add(first).wrapping_add((i as u64).wrapping_mul(stride)));
          }
        }
        "linked" | "list" => {
          let mut current = base;
          let mut seen = HashSet::new();
          while out.len() < limit && current != 0 && seen.insert(current) {
            out.push(current);
            current = source
              .as_deref()
              .and_then(|source| read_pointer(source, current.wrapping_add(first)).ok())
              .unwrap_or(0);
          }
        }
        _ => {
          for i in 0..limit {
            let slot = base.wrapping_add(first).wrapping_add((i as u64).wrapping_mul(stride));
            let pointer = source
              .as_deref()
              .and_then(|source| read_pointer(source, slot).ok())
              .unwrap_or(0);
            if pointer == 0 {
              break;
            }
            out.push(pointer);
          }
        }
      }
    }
    out.truncate(cap);
    self.entities.insert(id, out.clone());
    out
  }

  fn screen_points(&mut self, id: NodeId) -> Vec<Projected> {
    if let Some(points) = self.screen.get(&id) {
      return points.clone();
    }
    let Some(node) = self.graph.node(id) else { return Vec::new() };
    let params = node.params.clone();
    let points = self.input_series(id, 0, Value::List(Vec::new()));
    let matrix = self.input(id, 1, Value::Matrix(identity_matrix())).as_matrix();
    let viewport = self.input(id, 2, Value::Viewport([0.0, 0.0, STUDIO_BASE_W as f64, STUDIO_BASE_H as f64])).as_viewport();
    let near = params.number(0, 0.0001).max(0.0);
    let reference_w = params.number(1, 10.0);
    let flip_y = params.bools.first().copied().unwrap_or(true);
    let mut out = Vec::new();
    for point in points {
      let point = point.as_vec3();
      let clip = transform_point(&matrix, point);
      let w = clip[3];
      if !w.is_finite() || w <= near {
        out.push(Projected { x: f64::NAN, y: f64::NAN, scale: 0.0, depth: w });
        continue;
      }
      let ndc_x = clip[0] / w;
      let ndc_y = clip[1] / w;
      if !ndc_x.is_finite() || !ndc_y.is_finite() {
        out.push(Projected { x: f64::NAN, y: f64::NAN, scale: 0.0, depth: w });
        continue;
      }
      let ndc_y = if flip_y { -ndc_y } else { ndc_y };
      let screen_x = viewport[0] + (ndc_x * 0.5 + 0.5) * viewport[2];
      let screen_y = viewport[1] + (ndc_y * 0.5 + 0.5) * viewport[3];
      let (x, y) = target_to_studio(screen_x, screen_y, viewport);
      out.push(Projected { x, y, scale: reference_w / w, depth: w });
    }
    self.screen.insert(id, out.clone());
    out
  }

  fn map_projection(&mut self, id: NodeId) -> Vec<(f64, f64)> {
    if let Some(points) = self.map_points.get(&id) {
      return points.clone();
    }
    let Some(node) = self.graph.node(id) else { return Vec::new() };
    let params = node.params.clone();
    let points = self.input_series(id, 0, Value::List(Vec::new()));
    let rect_x = params.number(0, 0.0);
    let rect_y = params.number(1, 0.0);
    let rect_w = params.number(2, 256.0);
    let rect_h = params.number(3, 256.0);
    let min_x = params.number(4, -1000.0);
    let max_x = params.number(5, 1000.0);
    let min_z = params.number(6, -1000.0);
    let max_z = params.number(7, 1000.0);
    let margin = params.number(8, 0.0).max(0.0);
    let flip_z = params.bools.first().copied().unwrap_or(false);

    let (left, width) = ordered(rect_x, rect_w);
    let (top, height) = ordered(rect_y, rect_h);
    let margin = margin.min(width * 0.5).min(height * 0.5);
    let draw_w = (width - margin * 2.0).max(0.0);
    let draw_h = (height - margin * 2.0).max(0.0);

    let mut out = Vec::new();
    for point in points {
      let p = point.as_vec3();
      if !p[0].is_finite() || !p[2].is_finite() {
        out.push((f64::NAN, f64::NAN));
        continue;
      }
      let nx = normalize(p[0], min_x, max_x).clamp(0.0, 1.0);
      let mut nz = normalize(p[2], min_z, max_z).clamp(0.0, 1.0);
      if flip_z {
        nz = 1.0 - nz;
      }
      out.push((left + margin + nx * draw_w, top + margin + nz * draw_h));
    }
    self.map_points.insert(id, out.clone());
    out
  }

  fn rect(x: f32, y: f32, w: f32, h: f32, c: [u8; 4]) -> OverlayShape {
    let mut shape = OverlayShape::default();
    shape.kind = ShapeKind::Rect as u32;
    shape.color = u32::from_le_bytes(c);
    shape.point_count = 2;
    shape.points[0] = ShapePoint { x, y };
    shape.points[1] = ShapePoint { x: x + w, y: y + h };
    shape
  }

  fn ellipse(x: f32, y: f32, r: f32, c: [u8; 4]) -> OverlayShape {
    let mut shape = OverlayShape::default();
    shape.kind = ShapeKind::Ellipse as u32;
    shape.color = u32::from_le_bytes(c);
    shape.point_count = 2;
    shape.points[0] = ShapePoint { x: x - r, y: y - r };
    shape.points[1] = ShapePoint { x: x + r, y: y + r };
    shape
  }

  pub fn run(mut self) -> Vec<OverlayShape> {
    let terminals: Vec<NodeId> = self
      .graph
      .nodes
      .iter()
      .filter(|n| !n.outputs.is_empty())
      .filter(|n| !self.graph.links.iter().any(|l| l.from_node == n.id))
      .map(|n| n.id)
      .collect();
    let mut shapes = Vec::new();
    for id in terminals {
      shapes.extend_from_slice(self.output(id, 0).as_shapes());
    }
    shapes
  }
}

const MAX_ENTITIES: usize = 4096;

#[derive(Clone, Copy, Debug)]
struct Projected {
  x: f64,
  y: f64,
  scale: f64,
  depth: f64,
}

#[derive(Clone, Copy, Debug)]
enum ScalarType {
  U8,
  U16,
  U32,
  U64,
  I8,
  I16,
  I32,
  I64,
  F32,
  F64,
}

impl ScalarType {
  fn parse(name: &str) -> Self {
    match name.trim().to_ascii_lowercase().as_str() {
      "u8" | "byte" => Self::U8,
      "u16" => Self::U16,
      "u32" | "int" | "int32" => Self::U32,
      "u64" | "int64" | "ptr" | "pointer" => Self::U64,
      "i8" => Self::I8,
      "i16" => Self::I16,
      "i32" => Self::I32,
      "i64" => Self::I64,
      "f32" | "float" => Self::F32,
      _ => Self::F64,
    }
  }

  fn size(self) -> usize {
    match self {
      Self::U8 | Self::I8 => 1,
      Self::U16 | Self::I16 => 2,
      Self::U32 | Self::I32 | Self::F32 => 4,
      Self::U64 | Self::I64 | Self::F64 => 8,
    }
  }
}

fn series_value(mut values: Vec<Value>) -> Value {
  match values.len() {
    0 => Value::List(Vec::new()),
    1 => values.pop().unwrap(),
    _ => Value::List(values),
  }
}

fn parse_literal(s: &str) -> Option<u64> {
  let s = s.trim().strip_prefix('&').unwrap_or(s.trim());
  if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
    return u64::from_str_radix(hex.trim(), 16).ok();
  }
  if let Some(hex) = s.strip_prefix('x') {
    return u64::from_str_radix(hex.trim(), 16).ok();
  }
  s.parse().ok()
}

fn format_number(value: f64) -> String {
  if !value.is_finite() {
    return "0".into();
  }
  if value.fract() == 0.0 && value.abs() < 1e15 {
    format!("{}", value as i64)
  } else {
    let text = format!("{value:.2}");
    text.trim_end_matches('0').trim_end_matches('.').to_string()
  }
}

fn format_template(template: &str, values: &[Value]) -> String {
  let mut out = template.to_string();
  for (i, value) in values.iter().enumerate() {
    out = out.replace(&format!("{{{i}}}"), &value.as_text());
  }
  out
}

fn normalize(value: f64, low: f64, high: f64) -> f64 {
  if (high - low).abs() < f64::EPSILON {
    0.5
  } else {
    (value - low) / (high - low)
  }
}

fn ordered(start: f64, length: f64) -> (f64, f64) {
  if length < 0.0 {
    (start + length, -length)
  } else {
    (start, length)
  }
}

fn set_shape_text(shape: &mut OverlayShape, text: &str) {
  let max = shape.text.len().saturating_sub(1);
  let mut end = text.len().min(max);
  while end > 0 && !text.is_char_boundary(end) {
    end -= 1;
  }
  shape.text[..end].copy_from_slice(&text.as_bytes()[..end]);
}

fn read_scalar_source_or_values(
  source: Option<&dyn MemorySource>,
  values: &HashMap<u64, f64>,
  address: u64,
  ty: ScalarType,
) -> Result<f64, String> {
  match source {
    Some(source) => read_scalar(source, address, ty),
    None => Ok(values.get(&address).copied().unwrap_or(0.0)),
  }
}

fn read_scalar(source: &dyn MemorySource, address: u64, ty: ScalarType) -> Result<f64, String> {
  let bytes = source.read(address, ty.size())?;
  if bytes.len() < ty.size() {
    return Err("short read".into());
  }
  let mut buf = [0u8; 8];
  buf[..bytes.len()].copy_from_slice(&bytes);
  let little = source.is_little_endian();
  Ok(match ty {
    ScalarType::U8 => buf[0] as f64,
    ScalarType::I8 => (buf[0] as i8) as f64,
    ScalarType::U16 => (if little { u16::from_le_bytes([buf[0], buf[1]]) } else { u16::from_be_bytes([buf[0], buf[1]]) }) as f64,
    ScalarType::I16 => (if little { i16::from_le_bytes([buf[0], buf[1]]) } else { i16::from_be_bytes([buf[0], buf[1]]) }) as f64,
    ScalarType::U32 => (if little {
      u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])
    } else {
      u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]])
    }) as f64,
    ScalarType::I32 => (if little {
      i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])
    } else {
      i32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]])
    }) as f64,
    ScalarType::F32 => {
      let bits = if little {
        u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])
      } else {
        u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]])
      };
      f32::from_bits(bits) as f64
    }
    ScalarType::U64 => (if little {
      u64::from_le_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]])
    } else {
      u64::from_be_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]])
    }) as f64,
    ScalarType::I64 => (if little {
      i64::from_le_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]])
    } else {
      i64::from_be_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]])
    }) as f64,
    ScalarType::F64 => {
      let bits = if little {
        u64::from_le_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]])
      } else {
        u64::from_be_bytes([buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6], buf[7]])
      };
      f64::from_bits(bits)
    }
  })
}

fn read_pointer(source: &dyn MemorySource, address: u64) -> Result<u64, String> {
  let size = source.pointer_size().clamp(1, 8);
  let bytes = source.read(address, size)?;
  if bytes.len() < size {
    return Err("short pointer read".into());
  }
  let mut buf = [0u8; 8];
  buf[..size].copy_from_slice(&bytes[..size]);
  Ok(if source.is_little_endian() {
    u64::from_le_bytes(buf)
  } else {
    u64::from_be_bytes(buf)
  })
}

fn read_text(source: &dyn MemorySource, address: u64, max_len: usize, encoding: &str) -> Result<String, String> {
  let bytes = source.read(address, max_len)?;
  let enc = encoding.trim().to_ascii_lowercase();
  if enc.starts_with("utf16") || enc.starts_with("utf-16") {
    let big = enc.ends_with("be") || enc.ends_with("big");
    let mut units = Vec::new();
    for pair in bytes.chunks_exact(2) {
      let unit = if big { u16::from_be_bytes([pair[0], pair[1]]) } else { u16::from_le_bytes([pair[0], pair[1]]) };
      if unit == 0 {
        break;
      }
      units.push(unit);
    }
    Ok(String::from_utf16_lossy(&units))
  } else {
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    Ok(String::from_utf8_lossy(&bytes[..end]).into_owned())
  }
}

fn identity_matrix() -> [f64; 16] {
  let mut m = [0.0; 16];
  m[0] = 1.0;
  m[5] = 1.0;
  m[10] = 1.0;
  m[15] = 1.0;
  m
}

fn transpose_matrix(m: &[f64; 16]) -> [f64; 16] {
  let mut out = [0.0; 16];
  for r in 0..4 {
    for c in 0..4 {
      out[r * 4 + c] = m[c * 4 + r];
    }
  }
  out
}

fn read_matrix(
  source: &dyn MemorySource,
  address: u64,
  ty: ScalarType,
  stride: usize,
  layout: &str,
  transpose: bool,
) -> Result<[f64; 16], String> {
  if address == 0 {
    return Err("no matrix address".into());
  }
  let size = ty.size();
  let stride = if stride == 0 { size * 4 } else { stride };
  let column = layout.eq_ignore_ascii_case("column") || layout.eq_ignore_ascii_case("col");
  let mut raw = [0.0; 16];
  for row in 0..4 {
    for col in 0..4 {
      let (major, minor) = if column { (col, row) } else { (row, col) };
      raw[row * 4 + col] = read_scalar(source, address.wrapping_add((major * stride + minor * size) as u64), ty)?;
    }
  }
  Ok(if transpose { transpose_matrix(&raw) } else { raw })
}

fn transform_point(m: &[f64; 16], p: [f64; 3]) -> [f64; 4] {
  [
    m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
    m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
    m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
    m[12] * p[0] + m[13] * p[1] + m[14] * p[2] + m[15],
  ]
}

fn target_to_studio(x: f64, y: f64, viewport: [f64; 4]) -> (f64, f64) {
  let width = viewport[2].abs().max(1.0);
  let height = viewport[3].abs().max(1.0);
  let scale = (width / STUDIO_BASE_W as f64).min(height / STUDIO_BASE_H as f64).max(1e-6);
  let origin_x = viewport[0] + (width - STUDIO_BASE_W as f64 * scale) * 0.5;
  let origin_y = viewport[1] + (height - STUDIO_BASE_H as f64 * scale) * 0.5;
  ((x - origin_x) / scale, (y - origin_y) / scale)
}

fn marker(x: f32, y: f32, size: f32, colour: [u8; 4], style: &str) -> Vec<OverlayShape> {
  if !x.is_finite() || !y.is_finite() || !size.is_finite() {
    return Vec::new();
  }
  let size = size.max(0.0);
  match style.trim().to_ascii_lowercase().as_str() {
    "square" | "box" => vec![Evaluator::rect(x - size, y - size, size * 2.0, size * 2.0, colour)],
    "diamond" => vec![polygon(&[(x, y - size), (x + size, y), (x, y + size), (x - size, y), (x, y - size)], colour)],
    "triangle" => vec![polygon(&[(x, y - size), (x + size, y + size), (x - size, y + size), (x, y - size)], colour)],
    "cross" => vec![
      line(x - size, y, x + size, y, 2.0, colour),
      line(x, y - size, x, y + size, 2.0, colour),
    ],
    _ => vec![Evaluator::ellipse(x, y, size, colour)],
  }
}

fn polygon(points: &[(f32, f32)], colour: [u8; 4]) -> OverlayShape {
  let mut shape = OverlayShape::default();
  shape.kind = ShapeKind::Pen as u32;
  shape.color = u32::from_le_bytes(colour);
  shape.width = 1.5;
  shape.point_count = points.len().min(shape.points.len()) as u32;
  for (i, (x, y)) in points.iter().take(shape.points.len()).enumerate() {
    shape.points[i] = ShapePoint { x: *x, y: *y };
  }
  shape
}

fn line(x1: f32, y1: f32, x2: f32, y2: f32, width: f32, colour: [u8; 4]) -> OverlayShape {
  let mut shape = OverlayShape::default();
  shape.kind = ShapeKind::Line as u32;
  shape.color = u32::from_le_bytes(colour);
  shape.width = width;
  shape.point_count = 2;
  shape.points[0] = ShapePoint { x: x1, y: y1 };
  shape.points[1] = ShapePoint { x: x2, y: y2 };
  shape
}

fn hsv_to_rgb(h: f64, s: f64, v: f64) -> [u8; 3] {
  let h = h - h.floor();
  let s = s.clamp(0.0, 1.0);
  let v = v.clamp(0.0, 1.0);
  let i = (h * 6.0).floor() as i32;
  let f = h * 6.0 - i as f64;
  let p = v * (1.0 - s);
  let q = v * (1.0 - f * s);
  let t = v * (1.0 - (1.0 - f) * s);
  let (r, g, b) = match i % 6 {
    0 => (v, t, p),
    1 => (q, v, p),
    2 => (p, v, t),
    3 => (p, q, v),
    4 => (t, p, v),
    _ => (v, p, q),
  };
  [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

pub fn evaluate(graph: &Graph, ctx: &EvalContext) -> Vec<OverlayShape> {
  Evaluator::new(graph, ctx).run()
}
