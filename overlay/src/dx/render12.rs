//! Hand-rolled D3D12 renderer for ImGui draw data.
//!
//! D3D12 keeps no mutable device state — everything lives in per-draw
//! command lists — so the clobber/backup dance the D3D11 renderer does is
//! unnecessary: our state cannot disturb the target's.  Two hooks worth knowing:
//!
//! * GPU ordering: the app's DIRECT queue is captured by patching
//!   `CreateCommandQueue` (vtable slot 8) on every device the
//!   `D3D12CreateDevice` forwarder returns.  Our command list is submitted to
//!   that same queue, so it executes after the target's frame work.
//! * Syncing: one command allocator, one command list, one fence.  Each draw
//!   waits for the previous frame's fence value before recycling the
//!   allocator or rewriting the vertex/index upload buffers (a full stall —
//!   fine for an overlay, and much simpler than an allocator ring).
//!
//! Projection is baked CPU-side exactly like the D3D11 renderer: vertices are
//! premultiplied into NDC by `(pos - display_pos) * 2/display_size - 1`, so
//! the root signature only needs an SRV descriptor table (t0) and the VS/PS
//! just pass the fields through.
//!
//! The `WriteToSubresource` font upload keeps the texture in `COMMON` state so
//! no upload queue is needed; back buffers are bound as RTVs without explicit
//! barriers (matches how the Vulkan renderer skips layout transitions).

#![allow(unsafe_op_in_unsafe_fn)]  // FFI-heavy backend; every call is already inside an `unsafe fn`.
use std::ffi::c_void;
use std::mem::{offset_of, size_of, transmute, ManuallyDrop};
use std::ptr::{null_mut, NonNull};
use std::sync::Mutex;

use imgui::{DrawCmd, DrawData, TextureId};
use windows::core::{s, PCSTR, HRESULT, Interface};
use windows::Win32::Foundation::{CloseHandle, HWND, RECT};
use windows::Win32::Graphics::Direct3D::{Fxc::*, ID3DBlob, ID3DInclude};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use super::trace;
use crate::diag::note;

const VERTEX_STRIDE: u32 = 20;
const INITIAL_VB_BYTES: u64 = 256 * 1024;
const INITIAL_IB_BYTES: u64 = 64 * 1024;
const MAX_BACK_BUFFERS: usize = 8;
const BOUND: u32 = 1 << 2;

/// `CreateCommandQueue` vtable slot on `ID3D12Device` (the first derived slot
/// after `ID3D12Object`'s base methods), computed structurally like the DXGI
/// slots in `mod.rs`.
const SLOT_CCQ: usize = offset_of!(ID3D12Device_Vtbl, CreateCommandQueue) / size_of::<usize>();

// Vtables whose CreateCommandQueue slot we replaced -> original slot value.
static ORIG_CCQ: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static PATCHED_CCQ: Mutex<Vec<usize>> = Mutex::new(Vec::new());
// (device, queue) capture pairs: the queue holds one extra reference owned by
// this list; renderers take their own when they bind.
static CAPTURED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Intercept `CreateCommandQueue` on the class vtable of `dev` so the app's
/// real DIRECT queue can be recovered for GPU-ordered rendering.
pub(crate) unsafe fn patch_device(dev: *mut c_void) {
  if dev.is_null() { return; }
  let vtab = *(dev as *const usize);
  if vtab == 0 || !super::is_readable(vtab) { return; }
  let orig = *(vtab as *const usize).add(SLOT_CCQ);
  if !super::is_executable(orig) { return; }
  {
    let mut g = PATCHED_CCQ.lock().unwrap_or_else(|e| e.into_inner());
    if g.contains(&vtab) { return; }
    g.push(vtab);
  }
  ORIG_CCQ.lock().unwrap_or_else(|e| e.into_inner()).push((vtab, orig));
  let _ = super::write_slot(vtab, SLOT_CCQ, proxy_create_queue as *const () as usize);
}

unsafe extern "system" fn proxy_create_queue(
  this: *mut c_void,
  pdesc: *const D3D12_COMMAND_QUEUE_DESC,
  riid: *const (),
  ppv: *mut *mut c_void,
) -> HRESULT {
  let vtab = *(this as *const usize);
  let orig = ORIG_CCQ.lock().unwrap_or_else(|e| e.into_inner())
    .iter().find(|(v, _)| *v == vtab).map(|&(_, f)| f).unwrap_or(0);
  if orig == 0 { return HRESULT(0x80004005u32 as i32); }
  let real: unsafe extern "system" fn(*mut c_void, *const D3D12_COMMAND_QUEUE_DESC, *const (), *mut *mut c_void) -> HRESULT = transmute(orig);
  let hr = real(this, pdesc, riid, ppv);
  if hr.is_ok() && !ppv.is_null() && !(*ppv).is_null() && !this.is_null() {
    let q = *ppv;
    let qvtab = *(q as *const usize);
    if qvtab != 0 {
      // Keep one reference for the capture list.
      let addref: unsafe extern "system" fn(*mut c_void) -> u32 = transmute(*(qvtab as *const usize).add(1));
      let _ = addref(q);
      CAPTURED.lock().unwrap_or_else(|e| e.into_inner()).push((this as usize, q as usize));
    }
  }
  hr
}

/// The app's queue for `device`, if one was captured.  Borrowed by `bind`,
/// which adds its own reference.
pub(crate) fn find_queue(device: *mut c_void) -> Option<*mut c_void> {
  CAPTURED.lock().unwrap_or_else(|e| e.into_inner())
    .iter()
    .find(|(d, _)| *d == device as usize)
    .map(|&(_, q)| q as *mut c_void)
}

/// Put the patched `CreateCommandQueue` slots back and release captured
/// queues.
pub(crate) fn shutdown() {
  let origs = std::mem::take(&mut *ORIG_CCQ.lock().unwrap_or_else(|e| e.into_inner()));
  for (vtab, orig) in origs {
    let _ = super::write_slot(vtab, SLOT_CCQ, orig);
  }
  PATCHED_CCQ.lock().unwrap_or_else(|e| e.into_inner()).clear();
  let captured = std::mem::take(&mut *CAPTURED.lock().unwrap_or_else(|e| e.into_inner()));
  for (_, q) in captured {
    unsafe {
      let qvtab = *(q as *const usize);
      if qvtab != 0 {
        let release: unsafe extern "system" fn(*mut c_void) -> u32 = transmute(*(qvtab as *const usize).add(2));
        let _ = release(q as *mut c_void);
      }
    }
  }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Vert {
  pos: [f32; 2],
  uv: [f32; 2],
  col: [u8; 4],
}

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
      s!("muramasa_d3d12"),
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

fn upload_heap_props() -> D3D12_HEAP_PROPERTIES {
  D3D12_HEAP_PROPERTIES {
    Type: D3D12_HEAP_TYPE_UPLOAD,
    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
    CreationNodeMask: 1,
    VisibleNodeMask: 1,
  }
}

fn default_heap_props() -> D3D12_HEAP_PROPERTIES {
  D3D12_HEAP_PROPERTIES {
    Type: D3D12_HEAP_TYPE_DEFAULT,
    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
    CreationNodeMask: 1,
    VisibleNodeMask: 1,
  }
}

fn buffer_desc(width: u64) -> D3D12_RESOURCE_DESC {
  D3D12_RESOURCE_DESC {
    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
    Alignment: 0,
    Width: width,
    Height: 1,
    DepthOrArraySize: 1,
    MipLevels: 1,
    Format: DXGI_FORMAT_UNKNOWN,
    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
    Flags: D3D12_RESOURCE_FLAG_NONE,
  }
}

fn create_upload_buffer(device: &ID3D12Device, bytes: u64) -> Result<ID3D12Resource, &'static str> {
  let mut res: Option<ID3D12Resource> = None;
  let hp = upload_heap_props();
  let desc = buffer_desc(bytes);
  unsafe {
    device
      .CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut res)
      .map_err(|_| "CreateCommittedResource failed")?;
  }
  res.ok_or("null upload buffer")
}

pub(crate) struct Renderer {
  device: ID3D12Device,
  queue: ID3D12CommandQueue,
  hwnd: HWND,
  extent: [u32; 2],
  font_tex_id: TextureId,
  // Kept alive for the pipeline state and bound before drawing; the RTV heap
  // is held for the views it owns.
  root_sig: ID3D12RootSignature,
  pso: ID3D12PipelineState,
  srv_heap: ID3D12DescriptorHeap,
  srv_gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
  _rtv_heap: ID3D12DescriptorHeap,
  rtv_start: D3D12_CPU_DESCRIPTOR_HANDLE,
  rtv_incr: u32,
  rtv_count: usize,
  vb: ID3D12Resource,
  ib: ID3D12Resource,
  vb_bytes: u64,
  ib_bytes: u64,
  allocator: ID3D12CommandAllocator,
  cmd_list: ID3D12GraphicsCommandList,
  fence: ID3D12Fence,
  fence_event: windows::Win32::Foundation::HANDLE,
  fence_value: u64,
  frame_count: u64,
}

impl Renderer {
  pub(crate) unsafe fn bind(swapchain: *mut c_void, ctx: &mut imgui::Context) -> Result<Self, &'static str> {
    let Some(ptr) = NonNull::new(swapchain) else { return Err("null swapchain"); };
    let sc = ManuallyDrop::new(IDXGISwapChain::from_raw(ptr.as_ptr()));
    let device: ID3D12Device = sc.GetDevice().map_err(|_| "GetDevice failed")?;
    let sdesc = sc.GetDesc().map_err(|_| "GetDesc failed")?;
    let hwnd = sdesc.OutputWindow;
    let back_format = sdesc.BufferDesc.Format;
    let rtv_count = (sdesc.BufferCount as usize).clamp(1, MAX_BACK_BUFFERS);
    let buf0: ID3D12Resource = sc.GetBuffer(0).map_err(|_| "GetBuffer failed")?;
    let rdesc = buf0.GetDesc();
    let extent = [rdesc.Width as u32, rdesc.Height as u32];
    if extent[0] == 0 || extent[1] == 0 {
      return Err("zero extent");
    }
    let queue = match find_queue(device.as_raw() as *mut c_void) {
      Some(q) => ID3D12CommandQueue::from_raw(q as *mut _),
      None => {
        // No captured queue (device pre-dates us): private fallback.  Drawing
        // can't be ordered after the target's frame on a foreign queue, but the
        // overlay still renders.
        let qd = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, Priority: 0, Flags: D3D12_COMMAND_QUEUE_FLAG_NONE, NodeMask: 0 };
        device.CreateCommandQueue(&qd).map_err(|_| "CreateCommandQueue failed")?
      }
    };
    // Root signature: a single pixel-shader-visible SRV descriptor table (t0).
    let range = D3D12_DESCRIPTOR_RANGE {
      RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
      NumDescriptors: 1,
      BaseShaderRegister: 0,
      RegisterSpace: 0,
      OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
    };
    let table = D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range };
    let param = D3D12_ROOT_PARAMETER {
      ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
      Anonymous: D3D12_ROOT_PARAMETER_0 { DescriptorTable: table },
      ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    };
    // Static sampler at s0, matching the pixel shader's `smp0`.
    let sampler = D3D12_STATIC_SAMPLER_DESC {
      Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
      AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
      AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
      AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
      MipLODBias: 0.0,
      MaxAnisotropy: 1,
      ComparisonFunc: D3D12_COMPARISON_FUNC_ALWAYS,
      BorderColor: D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE,
      MinLOD: 0.0,
      MaxLOD: f32::MAX,
      ShaderRegister: 0,
      RegisterSpace: 0,
      ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
    };
    let sig_desc = D3D12_ROOT_SIGNATURE_DESC {
      NumParameters: 1,
      pParameters: &param as *const D3D12_ROOT_PARAMETER,
      NumStaticSamplers: 1,
      pStaticSamplers: &sampler,
      Flags: D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
    };
    let mut sig_blob: Option<ID3DBlob> = None;
    let mut sig_err: Option<ID3DBlob> = None;
    D3D12SerializeRootSignature(&sig_desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut sig_blob, Some(&mut sig_err)).map_err(|_| "serialize root sig failed")?;
    let sig = sig_blob.ok_or("no root sig blob")?;
    let sig_bytes = {
      let ptr = sig.GetBufferPointer() as *const u8;
      let len = sig.GetBufferSize();
      std::slice::from_raw_parts(ptr, len).to_vec()
    };
    let root_sig: ID3D12RootSignature = device.CreateRootSignature(0, &sig_bytes).map_err(|_| "CreateRootSignature failed")?;
    let blobs = {
      let vsb = compile_shader(s!("main"), s!("vs_5_0"), VS_SRC)?;
      let psb = compile_shader(s!("main"), s!("ps_5_0"), PS_SRC)?;
      Blobs { vs: vsb, ps: psb }
    };
    let blend_rt = D3D12_RENDER_TARGET_BLEND_DESC {
      BlendEnable: windows::core::BOOL(1),
      LogicOpEnable: windows::core::BOOL(0),
      SrcBlend: D3D12_BLEND_SRC_ALPHA,
      DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
      BlendOp: D3D12_BLEND_OP_ADD,
      SrcBlendAlpha: D3D12_BLEND_ONE,
      DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
      BlendOpAlpha: D3D12_BLEND_OP_ADD,
      LogicOp: D3D12_LOGIC_OP_NOOP,
      RenderTargetWriteMask: 0xf,
    };
    let ds_ops = D3D12_DEPTH_STENCILOP_DESC {
      StencilFailOp: D3D12_STENCIL_OP_KEEP,
      StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
      StencilPassOp: D3D12_STENCIL_OP_KEEP,
      StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
    };
    let elements = [
      D3D12_INPUT_ELEMENT_DESC { SemanticName: s!("POSITION"), SemanticIndex: 0, Format: DXGI_FORMAT_R32G32_FLOAT, InputSlot: 0, AlignedByteOffset: 0, InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, InstanceDataStepRate: 0 },
      D3D12_INPUT_ELEMENT_DESC { SemanticName: s!("TEXCOORD"), SemanticIndex: 0, Format: DXGI_FORMAT_R32G32_FLOAT, InputSlot: 0, AlignedByteOffset: 8, InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, InstanceDataStepRate: 0 },
      D3D12_INPUT_ELEMENT_DESC { SemanticName: s!("COLOR"), SemanticIndex: 0, Format: DXGI_FORMAT_R8G8B8A8_UNORM, InputSlot: 0, AlignedByteOffset: 16, InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, InstanceDataStepRate: 0 },
    ];
    let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC::default();
    pso_desc.pRootSignature = ManuallyDrop::new(Some(root_sig.clone()));
    pso_desc.VS = D3D12_SHADER_BYTECODE { pShaderBytecode: blobs.vs.as_ptr() as *const c_void, BytecodeLength: blobs.vs.len() };
    pso_desc.PS = D3D12_SHADER_BYTECODE { pShaderBytecode: blobs.ps.as_ptr() as *const c_void, BytecodeLength: blobs.ps.len() };
    pso_desc.BlendState = D3D12_BLEND_DESC {
      AlphaToCoverageEnable: windows::core::BOOL(0),
      IndependentBlendEnable: windows::core::BOOL(0),
      RenderTarget: [blend_rt; 8],
    };
    pso_desc.SampleMask = u32::MAX;
    pso_desc.RasterizerState = D3D12_RASTERIZER_DESC {
      FillMode: D3D12_FILL_MODE_SOLID,
      CullMode: D3D12_CULL_MODE_NONE,
      FrontCounterClockwise: windows::core::BOOL(0),
      DepthBias: 0,
      DepthBiasClamp: 0.0,
      SlopeScaledDepthBias: 0.0,
      DepthClipEnable: windows::core::BOOL(1),
      MultisampleEnable: windows::core::BOOL(0),
      AntialiasedLineEnable: windows::core::BOOL(0),
      ForcedSampleCount: 0,
      ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
    };
    pso_desc.DepthStencilState = D3D12_DEPTH_STENCIL_DESC {
      DepthEnable: windows::core::BOOL(0),
      DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
      DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
      StencilEnable: windows::core::BOOL(0),
      StencilReadMask: 0xff,
      StencilWriteMask: 0xff,
      FrontFace: ds_ops,
      BackFace: ds_ops,
    };
    pso_desc.InputLayout = D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elements.as_ptr(), NumElements: 3 };
    pso_desc.IBStripCutValue = D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED;
    pso_desc.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pso_desc.NumRenderTargets = 1;
    pso_desc.RTVFormats = [back_format, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN, DXGI_FORMAT_UNKNOWN];
    pso_desc.DSVFormat = DXGI_FORMAT_UNKNOWN;
    pso_desc.SampleDesc = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
    pso_desc.Flags = D3D12_PIPELINE_STATE_FLAG_NONE;
    let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&pso_desc).map_err(|_| "CreateGraphicsPipelineState failed")?;
    // Descriptor heaps.
    let srv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0 };
    let srv_heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&srv_heap_desc).map_err(|_| "SRV heap failed")?;
    let srv_cpu = srv_heap.GetCPUDescriptorHandleForHeapStart();
    let srv_gpu = srv_heap.GetGPUDescriptorHandleForHeapStart();
    let rtv_heap_desc = D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: rtv_count as u32, Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE, NodeMask: 0 };
    let rtv_heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&rtv_heap_desc).map_err(|_| "RTV heap failed")?;
    let rtv_start = rtv_heap.GetCPUDescriptorHandleForHeapStart();
    let rtv_incr = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    // Submission plumbing, created before the font upload so the atlas can be
    // filled with a real copy (Wine's vkd3d does not implement
    // `WriteToSubresource` for default-heap textures).
    let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(|_| "allocator failed")?;
    let cmd_list: ID3D12GraphicsCommandList = device
      .CreateCommandList::<&ID3D12CommandAllocator, Option<&ID3D12PipelineState>, ID3D12GraphicsCommandList>(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None::<&ID3D12PipelineState>)
      .map_err(|_| "CreateCommandList failed")?;
    let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(|_| "CreateFence failed")?;
    let fence_event = CreateEventW(None, false, false, None).map_err(|_| "no fence event")?;
    // Font atlas texture (default heap, filled by an upload-buffer copy).
    // Copy the atlas out of the ImGui borrow before touching `ctx.fonts()`
    // again to publish the texture id.
    let (tex_width, tex_height, tex_pixels) = {
      let fonts = ctx.fonts();
      let t = fonts.build_rgba32_texture();
      (t.width, t.height, t.data.to_vec())
    };
    let tex_desc = D3D12_RESOURCE_DESC {
      Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
      Alignment: 0,
      Width: tex_width as u64,
      Height: tex_height,
      DepthOrArraySize: 1,
      MipLevels: 1,
      Format: DXGI_FORMAT_R8G8B8A8_UNORM,
      SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
      Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
      Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut font_tex: Option<ID3D12Resource> = None;
    let hp = default_heap_props();
    device.CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &tex_desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut font_tex).map_err(|_| "font tex failed")?;
    let font_tex = font_tex.ok_or("no font tex")?;
    let row_pitch = tex_width * 4;
    let upload = create_upload_buffer(&device, (row_pitch * tex_height) as u64)?;
    {
      let mut mapped: *mut c_void = null_mut();
      upload.Map(0, None, Some(&mut mapped)).map_err(|_| "map font upload failed")?;
      for y in 0..tex_height as usize {
        let src = tex_pixels.as_ptr().add(y * row_pitch as usize);
        let dst = (mapped as *mut u8).add(y * row_pitch as usize);
        std::ptr::copy_nonoverlapping(src, dst, row_pitch as usize);
      }
      upload.Unmap(0, None);
    }
    let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
      pResource: ManuallyDrop::new(Some(font_tex.clone())),
      Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
      Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    let src_loc = D3D12_TEXTURE_COPY_LOCATION {
      pResource: ManuallyDrop::new(Some(upload.clone())),
      Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
      Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
          Offset: 0,
          Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Width: tex_width,
            Height: tex_height,
            Depth: 1,
            RowPitch: row_pitch,
          },
        },
      },
    };
    let barrier = D3D12_RESOURCE_BARRIER {
      Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
      Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
      Anonymous: D3D12_RESOURCE_BARRIER_0 {
        Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
          pResource: ManuallyDrop::new(Some(font_tex.clone())),
          Subresource: 0,
          StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
          StateAfter: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        }),
      },
    };
    // The list returned by `CreateCommandList` is already open and empty, so
    // record the copy straight into it (resetting the allocator here would fail
    // because the list still references it).
    cmd_list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
    cmd_list.ResourceBarrier(&[barrier]);
    if cmd_list.Close().is_err() { return Err("close list failed"); }
    let Ok(upload_list) = cmd_list.cast::<ID3D12CommandList>() else { return Err("cast list failed"); };
    queue.ExecuteCommandLists(&[Some(upload_list)]);
    if queue.Signal(&fence, 1).is_err() { return Err("signal failed"); }
    let _ = fence.SetEventOnCompletion(1, fence_event);
    let _ = WaitForSingleObject(fence_event, 5000);
    let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
      Format: DXGI_FORMAT_R8G8B8A8_UNORM,
      ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
      Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
      Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
        Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, PlaneSlice: 0, ResourceMinLODClamp: 0.0 },
      },
    };
    device.CreateShaderResourceView(&font_tex, Some(&srv_desc), srv_cpu);
    let font_tex_id = TextureId::new(font_tex.as_raw() as usize);
    ctx.fonts().tex_id = font_tex_id;
    // RTV per back buffer (stable swapchain resources).
    for i in 0..rtv_count {
      let buf: ID3D12Resource = sc.GetBuffer(i as u32).map_err(|_| "GetBuffer for RTV failed")?;
      let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: rtv_start.ptr + i * (rtv_incr as usize) };
      device.CreateRenderTargetView(&buf, None, handle);
    }
    let vb = create_upload_buffer(&device, INITIAL_VB_BYTES)?;
    let ib = create_upload_buffer(&device, INITIAL_IB_BYTES)?;
    trace::once(BOUND, "overlay/dx: bound (d3d12)\n");
    Ok(Self {
      device,
      queue,
      hwnd,
      extent,
      font_tex_id,
      root_sig,
      pso,
      srv_heap,
      srv_gpu,
      _rtv_heap: rtv_heap,
      rtv_start,
      rtv_incr,
      rtv_count,
      vb,
      ib,
      vb_bytes: INITIAL_VB_BYTES,
      ib_bytes: INITIAL_IB_BYTES,
      allocator,
      cmd_list,
      fence,
      fence_event,
      fence_value: 1,
      frame_count: 0,
    })
  }

  pub(crate) fn hwnd(&self) -> HWND {
    self.hwnd
  }

  pub(crate) fn extent(&self) -> [f32; 2] {
    [self.extent[0] as f32, self.extent[1] as f32]
  }

  pub(crate) unsafe fn draw(&mut self, swapchain: *mut c_void, data: &DrawData) -> bool {
    if data.display_size[0] <= 0.0 || data.display_size[1] <= 0.0 {
      return false;
    }
    // Wait for all previous overlay work to complete before recycling the
    // allocator or rewriting the upload buffers underneath the GPU.
    if self.fence_value > 0 {
      let target = self.fence_value;
      if self.fence.GetCompletedValue() < target {
        let _ = WaitForSingleObject(self.fence_event, 2000);
        if self.fence.GetCompletedValue() < target {
          return false; // GPU wedged; skip this frame rather than stomp it.
        }
      }
    }
    if !self.upload_all(data) {
      return false;
    }
    if self.allocator.Reset().is_err() {
      return false;
    }
    if self.cmd_list.Reset(&self.allocator, Some(&self.pso)).is_err() {
      return false;
    }
    // The root signature has to be bound before any root descriptor table can
    // be set; without it Wine dereferences a null root signature.
    self.cmd_list.SetGraphicsRootSignature(&self.root_sig);
    let Some(ptr) = NonNull::new(swapchain) else { return false };
    let sc = ManuallyDrop::new(IDXGISwapChain::from_raw(ptr.as_ptr()));
    let idx = if let Ok(s3) = sc.cast::<IDXGISwapChain3>() {
      (s3.GetCurrentBackBufferIndex() as usize) % self.rtv_count
    } else {
      (self.frame_count as usize) % self.rtv_count
    };
    let rtv = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.rtv_start.ptr + idx * (self.rtv_incr as usize) };
    self.cmd_list.SetDescriptorHeaps(&[Some(self.srv_heap.clone())]);
    self.cmd_list.SetGraphicsRootDescriptorTable(0, self.srv_gpu);
    self.cmd_list.OMSetRenderTargets(1, Some(&rtv), false, None);
    let vp = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: self.extent[0] as f32, Height: self.extent[1] as f32, MinDepth: 0.0, MaxDepth: 1.0 };
    self.cmd_list.RSSetViewports(&[vp]);
    let vbv = D3D12_VERTEX_BUFFER_VIEW {
      BufferLocation: self.vb.GetGPUVirtualAddress(),
      SizeInBytes: self.vb_bytes as u32,
      StrideInBytes: VERTEX_STRIDE,
    };
    self.cmd_list.IASetVertexBuffers(0, Some(&[vbv]));
    let ibv = D3D12_INDEX_BUFFER_VIEW {
      BufferLocation: self.ib.GetGPUVirtualAddress(),
      SizeInBytes: (data.total_idx_count as u64 * 2).min(self.ib_bytes) as u32,
      Format: DXGI_FORMAT_R16_UINT,
    };
    self.cmd_list.IASetIndexBuffer(Some(&ibv));
    // Ortho map: clip rects scale by extent/display_size, vertices were put
    // into NDC during the upload.
    let scale_x = self.extent[0] as f32 / data.display_size[0];
    let scale_y = self.extent[1] as f32 / data.display_size[1];
    let dp = data.display_pos;
    let mut ib_base: usize = 0;
    for list in data.draw_lists() {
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
            self.cmd_list.RSSetScissorRects(&[r]);
            let start = ib_base + cmd_params.idx_offset;
            let basev = cmd_params.vtx_offset as i32;
            self.cmd_list.DrawIndexedInstanced(count as u32, 1, start as u32, basev, 0);
          }
          DrawCmd::ResetRenderState => {
            // Every list still uses our font texture and state; nothing to
            // reapply except the bindings that are part of this list.
            self.cmd_list.SetGraphicsRootDescriptorTable(0, self.srv_gpu);
          }
          DrawCmd::RawCallback { callback, raw_cmd } => unsafe {
            (callback)(std::ptr::null(), raw_cmd);
          }
        }
      }
      ib_base += list.idx_buffer().len();
    }
    if self.cmd_list.Close().is_err() {
      return false;
    }
    let Ok(list) = self.cmd_list.cast::<ID3D12CommandList>() else { return false };
    self.queue.ExecuteCommandLists(&[Some(list)]);
    self.fence_value += 1;
    if self.queue.Signal(&self.fence, self.fence_value).is_err() {
      return false;
    }
    let _ = self.fence.SetEventOnCompletion(self.fence_value, self.fence_event);
    self.frame_count += 1;
    true
  }

  unsafe fn upload_all(&mut self, data: &DrawData) -> bool {
    let total_v = data.total_vtx_count as usize;
    let total_i = data.total_idx_count as usize;
    if total_v == 0 || total_i == 0 {
      return true;
    }
    let need_vb = total_v * (VERTEX_STRIDE as usize);
    let need_ib = total_i * 2;
    if need_vb as u64 > self.vb_bytes {
      let mut new_bytes = self.vb_bytes * 2;
      if new_bytes < need_vb as u64 { new_bytes = need_vb as u64; }
      if let Ok(b) = create_upload_buffer(&self.device, new_bytes) {
        self.vb = b; self.vb_bytes = new_bytes;
      } else { return false; }
    }
    if need_ib as u64 > self.ib_bytes {
      let mut new_bytes = self.ib_bytes * 2;
      if new_bytes < need_ib as u64 { new_bytes = need_ib as u64; }
      if let Ok(b) = create_upload_buffer(&self.device, new_bytes) {
        self.ib = b; self.ib_bytes = new_bytes;
      } else { return false; }
    }
    let mut mapped_v: *mut c_void = null_mut();
    if self.vb.Map(0, None, Some(&mut mapped_v)).is_err() { return false; }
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
    self.vb.Unmap(0, None);
    let mut mapped_i: *mut c_void = null_mut();
    if self.ib.Map(0, None, Some(&mut mapped_i)).is_err() { return false; }
    let dst_i = mapped_i as *mut u16;
    let mut ipos: usize = 0;
    for list in data.draw_lists() {
      let idxs = list.idx_buffer();
      let c = idxs.len();
      std::ptr::copy_nonoverlapping(idxs.as_ptr(), dst_i.add(ipos), c);
      ipos += c;
    }
    self.ib.Unmap(0, None);
    if vpos != total_v || ipos != total_i { return false; }
    true
  }
}

impl Drop for Renderer {
  fn drop(&mut self) {
    unsafe {
      // Leave the fence event with the OS.
      let _ = CloseHandle(self.fence_event);
    }
  }
}