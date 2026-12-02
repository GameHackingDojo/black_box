//! Hand-rolled D3D10 renderer for ImGui draw data.
//!
//! Direct port of `render.rs` (D3D11) to `ID3D10Device`, which is device and
//! context rolled into one.  D3D10 has no class-instance plumbing, so the
//! shader backup/restore is simpler.  The vertex and clip-space math (NDC
//! baked CPU-side, clip rects scaled by extent/display_size) is identical.

#![allow(unsafe_op_in_unsafe_fn)]  // FFI-heavy backend; every call is already inside an `unsafe fn`.
use std::ffi::c_void;
use std::mem::ManuallyDrop;
use std::ptr::null_mut;

use imgui::{DrawCmd, DrawData, TextureId};
use windows::core::{s, PCSTR, Interface};
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::Graphics::Direct3D::{
  D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST, Fxc::*, ID3DBlob, ID3DInclude,
};
use windows::Win32::Graphics::Direct3D10::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;

use super::trace;
use crate::diag::note;

const VERTEX_STRIDE: u32 = 20;
const INITIAL_VB_BYTES: u32 = 256 * 1024;
const INITIAL_IB_BYTES: u32 = 64 * 1024;
const BOUND: u32 = 1 << 1;

// Vertex in D3D10 layout: pos(R32G32), uv(R32G32), col(R8G8B8A8_UNORM)
#[repr(C)]
#[derive(Clone, Copy)]
struct Vert {
  pos: [f32; 2],
  uv: [f32; 2],
  col: [u8; 4],
}

/// Compiled bytecode blobs.
struct Blobs {
  vs: Vec<u8>,
  ps: Vec<u8>,
}

fn compile_shader(entry: PCSTR, target: PCSTR, source: &str) -> Result<Vec<u8>, &'static str> {
  let mut code: Option<ID3DBlob> = None;
  let mut errors: Option<ID3DBlob> = None;
  unsafe {
    let hr = D3DCompile(
      source.as_ptr() as *const c_void,
      source.len(),
      s!("muramasa_d3d10"),
      None,
      None::<&ID3DInclude>,
      entry,
      target,
      0,
      0,
      &mut code as *mut Option<ID3DBlob>,
      Some(&mut errors as *mut Option<ID3DBlob>),
    );
    if let Err(e) = hr {
      if let Some(err) = errors.as_ref() {
        let ptr = err.GetBufferPointer() as *const u8;
        let len = err.GetBufferSize();
        if len > 0 {
          let msg = std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len));
          note("overlay/dx: shader compile error: ");
          note(msg);
          note("\n");
        }
      } else {
        note("overlay/dx: shader compile failed hr=");
        crate::diag::note_hex("", e.code().0 as u64);
      }
      return Err("shader compile failed");
    }
  }
  let code = code.ok_or("no shader bytecode")?;
  unsafe {
    let ptr = code.GetBufferPointer() as *const u8;
    let len = code.GetBufferSize();
    Ok(std::slice::from_raw_parts(ptr, len).to_vec())
  }
}

fn create_buffer(device: &ID3D10Device, bytes: u32, bind: u32, cpu_write: bool) -> Result<ID3D10Buffer, &'static str> {
  let mut buf = None;
  let mut desc = D3D10_BUFFER_DESC::default();
  desc.ByteWidth = bytes;
  desc.Usage = if cpu_write { D3D10_USAGE_DYNAMIC } else { D3D10_USAGE_DEFAULT };
  desc.BindFlags = bind;
  desc.CPUAccessFlags = if cpu_write { D3D10_CPU_ACCESS_WRITE.0 as u32 } else { 0 };
  desc.MiscFlags = 0;
  unsafe {
    device
      .CreateBuffer(&desc, None, Some(&mut buf))
      .map_err(|_| "CreateBuffer failed")?;
  }
  buf.ok_or("null buffer")
}

const VS_SRC: &str = r#"
struct In {
  float2 pos : POSITION;
  float2 uv  : TEXCOORD0;
  float4 col : COLOR0;
};
struct Out {
  float4 pos : SV_POSITION;
  float2 uv  : TEXCOORD0;
  float4 col : COLOR0;
};
Out main(In i) {
  Out o;
  o.pos = float4(i.pos, 0.0, 1.0);
  o.uv  = i.uv;
  o.col = i.col;
  return o;
}
"#;

const PS_SRC: &str = r#"
Texture2D tex0 : register(t0);
SamplerState smp0 : register(s0);
struct Out {
  float4 pos : SV_POSITION;
  float2 uv  : TEXCOORD0;
  float4 col : COLOR0;
};
float4 main(Out i) : SV_TARGET {
  return i.col * tex0.Sample(smp0, i.uv);
}
"#;

#[derive(Clone, Debug)]
struct Backup {
  rasterizer: Option<ID3D10RasterizerState>,
  blend: Option<ID3D10BlendState>,
  blend_factor: [f32; 4],
  sample_mask: u32,
  layout: Option<ID3D10InputLayout>,
  topology: D3D_PRIMITIVE_TOPOLOGY,
  vs: Option<ID3D10VertexShader>,
  ps: Option<ID3D10PixelShader>,
  rtv: Option<ID3D10RenderTargetView>,
  dsv: Option<ID3D10DepthStencilView>,
  viewport_count: u32,
  viewports: [D3D10_VIEWPORT; 16],
  scissor_count: u32,
  scissors: [RECT; 16],
  vb: Option<ID3D10Buffer>,
  vb_stride: u32,
  vb_offset: u32,
  ib: Option<ID3D10Buffer>,
  ib_format: DXGI_FORMAT,
  ib_offset: u32,
  ps_srv: [Option<ID3D10ShaderResourceView>; 1],
  ps_samp: [Option<ID3D10SamplerState>; 1],
}

pub(crate) struct Renderer {
  device: ID3D10Device,
  hwnd: HWND,
  extent: [u32; 2],
  font_tex_id: TextureId,
  vs: ID3D10VertexShader,
  ps: ID3D10PixelShader,
  layout: ID3D10InputLayout,
  blend: ID3D10BlendState,
  raster: ID3D10RasterizerState,
  sampler: ID3D10SamplerState,
  font_srv: ID3D10ShaderResourceView,
  rtv: ID3D10RenderTargetView,
  vb: ID3D10Buffer,
  ib: ID3D10Buffer,
  vb_bytes: usize,
  ib_bytes: usize,
}

impl Renderer {
  pub(crate) unsafe fn bind(swapchain: *mut c_void, ctx: &mut imgui::Context) -> Result<Self, &'static str> {
    let Some(ptr) = std::ptr::NonNull::new(swapchain) else { return Err("null swapchain"); };
    let sc = ManuallyDrop::new(IDXGISwapChain::from_raw(ptr.as_ptr()));
    let device: ID3D10Device = sc.GetDevice().map_err(|_| "GetDevice failed")?;
    let desc = sc.GetDesc().map_err(|_| "GetDesc failed")?;
    let hwnd = desc.OutputWindow;
    let size = sc.GetDesc().map_err(|_| "GetDesc failed")?;
    let backbuffer: ID3D10Texture2D = sc.GetBuffer(0).map_err(|_| "GetBuffer failed")?;
    let mut tdesc = D3D10_TEXTURE2D_DESC::default();
    backbuffer.GetDesc(&mut tdesc);
    let extent = [tdesc.Width, tdesc.Height];
    if extent[0] == 0 || extent[1] == 0 || size.BufferDesc.Width == 0 {
      return Err("zero extent");
    }
    let mut rtv = None;
    device.CreateRenderTargetView(&backbuffer, None, Some(&mut rtv)).map_err(|_| "CreateRTV failed")?;
    let rtv = rtv.ok_or("null rtv")?;
    let blobs = {
      let vsb = compile_shader(s!("main"), s!("vs_4_0"), VS_SRC)?;
      let psb = compile_shader(s!("main"), s!("ps_4_0"), PS_SRC)?;
      Blobs { vs: vsb, ps: psb }
    };
    let mut vs = None;
    device.CreateVertexShader(&blobs.vs[..], Some(&mut vs)).map_err(|_| "CreateVertexShader failed")?;
    let vs = vs.ok_or("null vs")?;
    let mut ps = None;
    device.CreatePixelShader(&blobs.ps[..], Some(&mut ps)).map_err(|_| "CreatePixelShader failed")?;
    let ps = ps.ok_or("null ps")?;
    let elements = [
      D3D10_INPUT_ELEMENT_DESC { SemanticName: s!("POSITION"), SemanticIndex: 0, Format: DXGI_FORMAT_R32G32_FLOAT, InputSlot: 0, AlignedByteOffset: 0, InputSlotClass: D3D10_INPUT_PER_VERTEX_DATA, InstanceDataStepRate: 0 },
      D3D10_INPUT_ELEMENT_DESC { SemanticName: s!("TEXCOORD"), SemanticIndex: 0, Format: DXGI_FORMAT_R32G32_FLOAT, InputSlot: 0, AlignedByteOffset: 8, InputSlotClass: D3D10_INPUT_PER_VERTEX_DATA, InstanceDataStepRate: 0 },
      D3D10_INPUT_ELEMENT_DESC { SemanticName: s!("COLOR"), SemanticIndex: 0, Format: DXGI_FORMAT_R8G8B8A8_UNORM, InputSlot: 0, AlignedByteOffset: 16, InputSlotClass: D3D10_INPUT_PER_VERTEX_DATA, InstanceDataStepRate: 0 },
    ];
    let mut layout = None;
    device.CreateInputLayout(&elements, &blobs.vs[..], Some(&mut layout)).map_err(|_| "CreateInputLayout failed")?;
    let layout = layout.ok_or("null layout")?;
    let blend_desc = D3D10_BLEND_DESC {
      AlphaToCoverageEnable: windows::core::BOOL(0),
      BlendEnable: [windows::core::BOOL(0); 8],
      SrcBlend: D3D10_BLEND_SRC_ALPHA,
      DestBlend: D3D10_BLEND_INV_SRC_ALPHA,
      BlendOp: D3D10_BLEND_OP_ADD,
      SrcBlendAlpha: D3D10_BLEND_ONE,
      DestBlendAlpha: D3D10_BLEND_INV_SRC_ALPHA,
      BlendOpAlpha: D3D10_BLEND_OP_ADD,
      RenderTargetWriteMask: [15, 0, 0, 0, 0, 0, 0, 0],
    };
    let mut blend = None;
    device.CreateBlendState(&blend_desc, Some(&mut blend)).map_err(|_| "CreateBlendState failed")?;
    let blend = blend.ok_or("null blend")?;
    let raster_desc = D3D10_RASTERIZER_DESC {
      FillMode: D3D10_FILL_SOLID,
      CullMode: D3D10_CULL_NONE,
      FrontCounterClockwise: windows::core::BOOL(0),
      DepthBias: 0,
      DepthBiasClamp: 0.0,
      SlopeScaledDepthBias: 0.0,
      DepthClipEnable: windows::core::BOOL(1),
      ScissorEnable: windows::core::BOOL(1),
      MultisampleEnable: windows::core::BOOL(0),
      AntialiasedLineEnable: windows::core::BOOL(0),
    };
    let mut raster = None;
    device.CreateRasterizerState(&raster_desc, Some(&mut raster)).map_err(|_| "CreateRasterizerState failed")?;
    let raster = raster.ok_or("null raster")?;
    let samp_desc = D3D10_SAMPLER_DESC {
      Filter: D3D10_FILTER_MIN_MAG_MIP_LINEAR,
      AddressU: D3D10_TEXTURE_ADDRESS_CLAMP,
      AddressV: D3D10_TEXTURE_ADDRESS_CLAMP,
      AddressW: D3D10_TEXTURE_ADDRESS_CLAMP,
      MipLODBias: 0.0,
      MaxAnisotropy: 1,
      ComparisonFunc: D3D10_COMPARISON_ALWAYS,
      BorderColor: [0.0, 0.0, 0.0, 0.0],
      MinLOD: -3.4028235e38f32,
      MaxLOD: 3.4028235e38f32,
    };
    let mut sampler = None;
    device.CreateSamplerState(&samp_desc, Some(&mut sampler)).map_err(|_| "CreateSamplerState failed")?;
    let sampler = sampler.ok_or("null sampler")?;
    let vb = create_buffer(&device, INITIAL_VB_BYTES, D3D10_BIND_VERTEX_BUFFER.0 as u32, true)?;
    let ib = create_buffer(&device, INITIAL_IB_BYTES, D3D10_BIND_INDEX_BUFFER.0 as u32, true)?;
    let tex = {
      let fonts = ctx.fonts();
      fonts.build_rgba32_texture()
    };
    let tdesc = D3D10_TEXTURE2D_DESC {
      Width: tex.width,
      Height: tex.height,
      MipLevels: 1,
      ArraySize: 1,
      Format: DXGI_FORMAT_R8G8B8A8_UNORM,
      SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
      Usage: D3D10_USAGE_DEFAULT,
      BindFlags: D3D10_BIND_SHADER_RESOURCE.0 as u32,
      CPUAccessFlags: 0,
      MiscFlags: 0,
    };
    let data = D3D10_SUBRESOURCE_DATA {
      pSysMem: tex.data.as_ptr() as *const c_void,
      SysMemPitch: (tex.width * 4) as u32,
      SysMemSlicePitch: 0,
    };
    let t = device.CreateTexture2D(&tdesc, Some(&data)).map_err(|_| "CreateTexture2D failed")?;
    let mut srv = None;
    device.CreateShaderResourceView(&t, None, Some(&mut srv)).map_err(|_| "CreateSRV failed")?;
    let srv_ref = srv.as_ref().unwrap();
    let font_tex_id = TextureId::new(srv_ref.as_raw() as usize);
    drop(tex);
    ctx.fonts().tex_id = font_tex_id;
    let font_srv = srv.ok_or("null srv")?;
    trace::once(BOUND, "overlay/dx: bound (d3d10)\n");
    Ok(Self {
      device,
      hwnd,
      extent,
      font_tex_id,
      vs,
      ps,
      layout,
      blend,
      raster,
      sampler,
      font_srv,
      rtv,
      vb,
      ib,
      vb_bytes: INITIAL_VB_BYTES as usize,
      ib_bytes: INITIAL_IB_BYTES as usize,
    })
  }

  pub(crate) fn hwnd(&self) -> HWND {
    self.hwnd
  }

  pub(crate) fn extent(&self) -> [f32; 2] {
    [self.extent[0] as f32, self.extent[1] as f32]
  }

  pub(crate) unsafe fn draw(&mut self, data: &DrawData) -> bool {
    if data.display_size[0] <= 0.0 || data.display_size[1] <= 0.0 {
      return false;
    }
    let backup = self.take_backup();
    self.set_pipeline();
    if !self.upload_all(data) {
      self.restore_backup(backup);
      return false;
    }
    let mut vb_base: usize = 0;
    let mut ib_base: usize = 0;
    // Same ortho map as the D3D11 renderer: clip rects scale by
    // extent/display_size, vertices become NDC during the upload.
    let scale_x = self.extent[0] as f32 / data.display_size[0];
    let scale_y = self.extent[1] as f32 / data.display_size[1];
    let dp = data.display_pos;
    for list in data.draw_lists() {
      let vb_off_bytes = (vb_base as u32) * VERTEX_STRIDE;
      {
        let vbs = Some(self.vb.clone());
        let strides = [VERTEX_STRIDE];
        let offsets = [vb_off_bytes];
        self.device.IASetVertexBuffers(0, 1, Some(&vbs as *const Option<ID3D10Buffer>), Some(strides.as_ptr()), Some(offsets.as_ptr()));
        self.device.IASetIndexBuffer(&self.ib, DXGI_FORMAT_R16_UINT, 0);
      }
      for cmd in list.commands() {
        match cmd {
          DrawCmd::Elements { count, cmd_params } => {
            if cmd_params.texture_id != self.font_tex_id {
              continue;
            }
            let clip = cmd_params.clip_rect;
            let x0 = ((clip[0] - dp[0]) * scale_x).floor().max(0.0) as i32;
            let y0 = ((clip[1] - dp[1]) * scale_y).floor().max(0.0) as i32;
            let x1 = ((clip[2] - dp[0]) * scale_x).floor().min(self.extent[0] as f32) as i32;
            let y1 = ((clip[3] - dp[1]) * scale_y).floor().min(self.extent[1] as f32) as i32;
            if x1 <= x0 || y1 <= y0 {
              continue;
            }
            let r = RECT { left: x0, top: y0, right: x1, bottom: y1 };
            self.device.RSSetScissorRects(Some(&[r]));
            let start = ib_base + cmd_params.idx_offset;
            let basev = cmd_params.vtx_offset as i32;
            self.device.DrawIndexed(count as u32, start as u32, basev);
          }
          DrawCmd::ResetRenderState => {
            self.set_pipeline();
          }
          DrawCmd::RawCallback { callback, raw_cmd } => unsafe {
            (callback)(std::ptr::null(), raw_cmd);
          }
        }
      }
      vb_base += list.vtx_buffer().len();
      ib_base += list.idx_buffer().len();
    }
    self.restore_backup(backup);
    true
  }

  unsafe fn take_backup(&self) -> Backup {
    let rasterizer = self.device.RSGetState().ok();
    let (blend, bf, mask) = {
      let mut blend: Option<ID3D10BlendState> = None;
      let mut bf = [1.0f32; 4];
      let mut mask = u32::MAX;
      self.device.OMGetBlendState(Some(&mut blend), Some(&mut bf), Some(&mut mask));
      (blend, bf, mask)
    };
    let layout = self.device.IAGetInputLayout().ok();
    let topology = self.device.IAGetPrimitiveTopology();
    let vs = self.device.VSGetShader().ok();
    let ps = self.device.PSGetShader().ok();
    let (rtv, dsv) = {
      let mut rtv_arr: [Option<ID3D10RenderTargetView>; 1] = [None];
      let mut dsv_arr: Option<ID3D10DepthStencilView> = None;
      self.device.OMGetRenderTargets(Some(&mut rtv_arr[..]), Some(&mut dsv_arr));
      (rtv_arr[0].clone(), dsv_arr)
    };
    let (v_count, v_list) = {
      let mut c: u32 = 16;
      let mut v = [D3D10_VIEWPORT::default(); 16];
      self.device.RSGetViewports(&mut c, Some(v.as_mut_ptr()));
      (c, v)
    };
    let (s_count, s_list) = {
      let mut c: u32 = 16;
      let mut s = [RECT::default(); 16];
      self.device.RSGetScissorRects(&mut c, Some(s.as_mut_ptr()));
      (c, s)
    };
    let (vb, vb_s, vb_o) = {
      let mut vb: Option<ID3D10Buffer> = None;
      let mut s: u32 = 0; let mut o: u32 = 0;
      self.device.IAGetVertexBuffers(0, 1, Some(&mut vb), Some(&mut s), Some(&mut o));
      (vb, s, o)
    };
    let (ib, ib_f, ib_o) = {
      let mut ib: Option<ID3D10Buffer> = None;
      let mut f = DXGI_FORMAT_UNKNOWN;
      let mut o: u32 = 0;
      self.device.IAGetIndexBuffer(Some(&mut ib), Some(&mut f), Some(&mut o));
      (ib, f, o)
    };
    let ps_srv = {
      let mut a: [Option<ID3D10ShaderResourceView>; 1] = [None];
      self.device.PSGetShaderResources(0, Some(&mut a[..]));
      a
    };
    let ps_samp = {
      let mut a: [Option<ID3D10SamplerState>; 1] = [None];
      self.device.PSGetSamplers(0, Some(&mut a[..]));
      a
    };
    Backup {
      rasterizer, blend, blend_factor: bf, sample_mask: mask, layout, topology,
      vs, ps, rtv, dsv, viewport_count: v_count, viewports: v_list,
      scissor_count: s_count, scissors: s_list,
      vb, vb_stride: vb_s, vb_offset: vb_o, ib, ib_format: ib_f, ib_offset: ib_o,
      ps_srv, ps_samp,
    }
  }

  unsafe fn restore_backup(&self, b: Backup) {
    self.device.IASetPrimitiveTopology(b.topology);
    self.device.RSSetState(b.rasterizer.as_ref());
    self.device.OMSetBlendState(b.blend.as_ref(), &b.blend_factor, b.sample_mask);
    self.device.IASetInputLayout(b.layout.as_ref());
    self.device.VSSetShader(b.vs.as_ref());
    self.device.PSSetShader(b.ps.as_ref());
    let rtv_arr = [b.rtv.clone()];
    self.device.OMSetRenderTargets(Some(&rtv_arr[..]), b.dsv.as_ref());
    if b.viewport_count > 0 {
      self.device.RSSetViewports(Some(&b.viewports[..b.viewport_count as usize]));
    }
    if b.scissor_count > 0 {
      self.device.RSSetScissorRects(Some(&b.scissors[..b.scissor_count as usize]));
    }
    {
      let vbs = [b.vb.clone()];
      let strides = [b.vb_stride];
      let offsets = [b.vb_offset];
      self.device.IASetVertexBuffers(0, 1, Some(vbs.as_ptr() as *const Option<ID3D10Buffer>), Some(strides.as_ptr()), Some(offsets.as_ptr()));
    }
    self.device.IASetIndexBuffer(b.ib.as_ref(), b.ib_format, b.ib_offset);
    self.device.PSSetShaderResources(0, Some(&b.ps_srv[..]));
    self.device.PSSetSamplers(0, Some(&b.ps_samp[..]));
  }

  unsafe fn set_pipeline(&self) {
    self.device.OMSetRenderTargets(Some(&[Some(self.rtv.clone())]), None::<&ID3D10DepthStencilView>);
    let vp = D3D10_VIEWPORT { TopLeftX: 0, TopLeftY: 0, Width: self.extent[0], Height: self.extent[1], MinDepth: 0.0, MaxDepth: 1.0 };
    self.device.RSSetViewports(Some(&[vp]));
    self.device.OMSetBlendState(Some(&self.blend), &[1.0f32; 4], u32::MAX);
    self.device.RSSetState(&self.raster);
    self.device.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    self.device.IASetInputLayout(&self.layout);
    self.device.VSSetShader(&self.vs);
    self.device.PSSetShader(&self.ps);
    self.device.PSSetShaderResources(0, Some(&[Some(self.font_srv.clone())]));
    self.device.PSSetSamplers(0, Some(&[Some(self.sampler.clone())]));
    self.device.RSSetScissorRects(None::<&[RECT]>);
  }

  unsafe fn upload_all(&mut self, data: &DrawData) -> bool {
    let total_v = data.total_vtx_count as usize;
    let total_i = data.total_idx_count as usize;
    if total_v == 0 || total_i == 0 {
      return true;
    }
    let need_vb = total_v * (VERTEX_STRIDE as usize);
    let need_ib = total_i * 2;
    if need_vb > self.vb_bytes {
      let mut new_bytes = self.vb_bytes * 2;
      if new_bytes < need_vb { new_bytes = need_vb; }
      if let Ok(b) = create_buffer(&self.device, new_bytes as u32, D3D10_BIND_VERTEX_BUFFER.0 as u32, true) {
        self.vb = b; self.vb_bytes = new_bytes;
      } else { return false; }
    }
    if need_ib > self.ib_bytes {
      let mut new_bytes = self.ib_bytes * 2;
      if new_bytes < need_ib { new_bytes = need_ib; }
      if let Ok(b) = create_buffer(&self.device, new_bytes as u32, D3D10_BIND_INDEX_BUFFER.0 as u32, true) {
        self.ib = b; self.ib_bytes = new_bytes;
      } else { return false; }
    }
    let mut mapped_v: *mut c_void = null_mut();
    if self.vb.Map(D3D10_MAP_WRITE_DISCARD, 0, &mut mapped_v).is_err() { return false; }
    let dst_v = mapped_v as *mut Vert;
    let vscale_x = 2.0 / data.display_size[0];
    let vscale_y = 2.0 / data.display_size[1];
    let dp = data.display_pos;
    let mut vpos: usize = 0;
    for list in data.draw_lists() {
      for v in list.vtx_buffer() {
        if vpos >= total_v { break; }
        let d = dst_v.add(vpos);
        (*d).pos = [(v.pos[0] - dp[0]) * vscale_x - 1.0, (v.pos[1] - dp[1]) * vscale_y - 1.0];
        (*d).uv = v.uv;
        (*d).col = v.col;
        vpos += 1;
      }
    }
    self.vb.Unmap();
    let mut mapped_i: *mut c_void = null_mut();
    if self.ib.Map(D3D10_MAP_WRITE_DISCARD, 0, &mut mapped_i).is_err() { return false; }
    let dst_i = mapped_i as *mut u16;
    let mut ipos: usize = 0;
    for list in data.draw_lists() {
      let idxs = list.idx_buffer();
      let c = idxs.len();
      std::ptr::copy_nonoverlapping(idxs.as_ptr(), dst_i.add(ipos), c);
      ipos += c;
    }
    self.ib.Unmap();
    if vpos != total_v || ipos != total_i { return false; }
    true
  }
}