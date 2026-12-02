//! The Metal renderer: ImGui draw data into an encoder the target already owns.
//!
//! Every other backend in this crate hands ImGui's draw data to someone else's
//! renderer -- `imgui-glow-renderer` for OpenGL, `imgui-rs-vulkan-renderer` for
//! Vulkan and D3D.  There is no maintained equivalent for Metal, so this file is
//! the renderer: pipelines, the font texture, and the per-command encode loop.
//!
//! # Where the state lives, and when it is thrown away
//!
//! A [`Renderer`] is built against one [`MTLDevice`] and everything in it --
//! library, pipelines, sampler, font texture -- is only valid for that device.
//! The device is not ours: it comes from the target's first drawable, so a
//! target that swaps devices (rare, but a Mac target can rebuild its layer after a
//! display change) would otherwise leave us handing objects to the wrong device.
//! Rather than guess, [`Renderer::for_device`] compares the device's identity
//! against the one the renderer was built for and rebuilds from scratch when it
//! differs.  That is cheap because it happens once per device, not per frame.
//!
//! # Why the vertex transform is on the CPU
//!
//! ImGui hands back vertex positions in framebuffer pixels.  A GPU renderer
//! would usually upload them untouched and carry the projection in a uniform
//! buffer, but the transform here is two multiplies and two adds per vertex and
//! the overlay's vertex counts are in the hundreds.  Folding it into the copy
//! that already has to happen removes a uniform buffer, a bind point and a whole
//! class of "the uniform is stale because the surface resized mid-frame" bug
//! from a path that cannot be run in this repository.  The shader is left with
//! nothing to do but pass the position through.
//!
//! # Why there is no vertex descriptor
//!
//! `[[stage_in]]` would make the pipeline validate our vertex layout against a
//! `MTLVertexDescriptor`, and the vertex format that says "four unsigned bytes,
//! normalised" (`UChar4Normalized`) does not have an obvious matching MSL type.
//! Reading the same bytes through a `device` pointer in the shader skips the
//! descriptor, the format table and the matching question entirely.

use std::collections::HashMap;
use std::ffi::c_void;
use std::mem::size_of;
use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::*;

/// One vertex as `overlay_vs` reads it.
///
/// Deliberately not `imgui::DrawVert`, which is 20 bytes.  A `float2` in a
/// Metal struct has eight-byte alignment, so Metal rounds the struct's size up
/// to a multiple of eight and the shader's element stride is 24.  Uploading
/// 20-byte vertices to a 24-byte stride would skew every triangle after the
/// first, so the pad is load-bearing rather than cosmetic: the size here has to
/// equal the size the shader computes.
#[repr(C)]
#[derive(Clone, Copy)]
struct VsVert {
  pos: [f32; 2],
  uv: [f32; 2],
  col: [u8; 4],
  /// See the type's docs.  Never read by anything.
  _pad: [u8; 4],
}

/// The whole renderer, in one place because it is compiled once at runtime.
///
/// `[[buffer(0)]]` is the vertex array and `[[texture(0)]]`/`[[sampler(0)]]` are
/// the font.  The fragment function multiplies the sampled alpha into the
/// per-vertex colour, which is what makes ImGui's anti-aliased glyph coverage
/// and its alpha-blended rectangles come out right with the same pipeline.
const SHADER_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct VsVert {
  float2 pos;
  float2 uv;
  uchar4 col;
};

struct VsOut {
  float4 pos [[position]];
  float2 uv;
  float4 col;
};

vertex VsOut overlay_vs(uint vid [[vertex_id]],
                        const device VsVert *vb [[buffer(0)]]) {
  VsVert v = vb[vid];
  VsOut o;
  o.pos = float4(v.pos.x, v.pos.y, 0.0, 1.0);
  o.uv = v.uv;
  o.col = float4(float(v.col.x), float(v.col.y),
                 float(v.col.z), float(v.col.w)) * (1.0 / 255.0);
  return o;
}

fragment float4 overlay_fs(VsOut in [[stage_in]],
                           texture2d<float> tex [[texture(0)]],
                           sampler smp [[sampler(0)]]) {
  return in.col * tex.sample(smp, in.uv);
}
"#;

/// Everything that has to be rebuilt when the device changes.
pub(crate) struct Renderer {
  /// The device these objects belong to, as an identity rather than a borrow,
  /// so that "is this still the right device" costs no Objective-C message.
  device: *const c_void,
  /// The two shader functions the pipelines are built from.
  vs: Retained<ProtocolObject<dyn MTLFunction>>,
  fs: Retained<ProtocolObject<dyn MTLFunction>>,
  /// One pipeline per colour-attachment pixel format, because the format is
  /// what the target chose and we only find out when the first drawable
  /// arrives.  Targets do not usually juggle formats, so this stays tiny.
  pipelines: HashMap<u64, Retained<ProtocolObject<dyn MTLRenderPipelineState>>>,
  sampler: Retained<ProtocolObject<dyn MTLSamplerState>>,
  /// The font atlas, uploaded on the first frame that has a device to upload
  /// it to.  ImGui's atlas cannot be rebuilt after this without re-linking
  /// every `TextureId` the UI has ever recorded, so it is built once.
  font: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
}

impl Renderer {
  /// The renderer for `device`, or the existing one if it already matches.
  ///
  /// Returns `None` only when Metal itself refuses to compile the shader, which
  /// would mean a driver or MSL version this file does not support.
  pub(crate) fn for_device<'a>(
    current: &'a mut Option<Renderer>,
    device: &ProtocolObject<dyn MTLDevice>,
  ) -> Option<&'a mut Renderer> {
    let wanted = device as *const ProtocolObject<dyn MTLDevice> as *const c_void;
    if current.as_ref().map(|r| r.device) != Some(wanted) {
      *current = Some(Renderer::new(device)?);
    }
    current.as_mut()
  }

  fn new(device: &ProtocolObject<dyn MTLDevice>) -> Option<Self> {
    let source = NSString::from_str(SHADER_SOURCE);
    let library = device.newLibraryWithSource_options_error(&source, None).ok()?;
    let vs = library.newFunctionWithName(&NSString::from_str("overlay_vs"))?;
    let fs = library.newFunctionWithName(&NSString::from_str("overlay_fs"))?;

    // Linear on both ends and clamped: ImGui's atlas is sampled at arbitrary
    // scale factors on a Retina display, where nearest turns glyphs into a
    // checkerboard and repeating wraps the edge pixels around.
    let sampler_desc = MTLSamplerDescriptor::new();
    sampler_desc.setMinFilter(MTLSamplerMinMagFilter::Linear);
    sampler_desc.setMagFilter(MTLSamplerMinMagFilter::Linear);
    sampler_desc.setSAddressMode(MTLSamplerAddressMode::ClampToEdge);
    sampler_desc.setTAddressMode(MTLSamplerAddressMode::ClampToEdge);
    let sampler = device.newSamplerStateWithDescriptor(&sampler_desc)?;

    Some(Self {
      device: device as *const ProtocolObject<dyn MTLDevice> as *const c_void,
      vs,
      fs,
      pipelines: HashMap::new(),
      sampler,
      font: None,
    })
  }

  /// Upload the font atlas if it has not been uploaded yet.
  ///
  /// Called after `imgui::Context::new_frame`/model build and before
  /// `render()`, which is both the last moment the atlas can still change and
  /// the first moment the rest of the frame is committed to it.
  pub(crate) fn ensure_font(
    &mut self,
    device: &ProtocolObject<dyn MTLDevice>,
    ctx: &mut imgui::Context,
  ) -> bool {
    if self.font.is_some() {
      return true;
    }
    let atlas = ctx.fonts();
    // The id is a name, not a pointer: nothing else in this backend registers a
    // texture, so the whole UI shares the atlas and the id only has to be
    // stable.
    atlas.tex_id = super::FONT_TEXTURE_ID;
    let texels = atlas.build_rgba32_texture();
    let (width, height) = (texels.width, texels.height);
    if width == 0 || height == 0 {
      return false;
    }

    // `texture2DDescriptorWithPixelFormat:width:height:mipmapped:` is the
    // convenience constructor; everything it does not set, we do.
    let desc = unsafe {
      MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
        MTLPixelFormat::RGBA8Unorm,
        width as usize,
        height as usize,
        false,
      )
    };
    desc.setUsage(MTLTextureUsage::ShaderRead);
    // Not the default on macOS, and `replaceRegion` below is illegal on a
    // private texture.
    desc.setStorageMode(MTLStorageMode::Shared);
    let Some(texture) = device.newTextureWithDescriptor(&desc) else {
      return false;
    };

    let Some(pixels) = NonNull::new(texels.data.as_ptr() as *mut c_void) else {
      return false;
    };
    let region = MTLRegion {
      origin: MTLOrigin { x: 0, y: 0, z: 0 },
      size: MTLSize { width: width as usize, height: height as usize, depth: 1 },
    };
    unsafe {
      texture.replaceRegion_mipmapLevel_withBytes_bytesPerRow(
        region,
        0,
        pixels,
        (width as usize) * 4,
      );
    }
    self.font = Some(texture);
    true
  }

  fn pipeline(
    &mut self,
    device: &ProtocolObject<dyn MTLDevice>,
    format: MTLPixelFormat,
  ) -> Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    if let Some(found) = self.pipelines.get(&(format.0 as u64)) {
      return Some(found.clone());
    }

    let desc = MTLRenderPipelineDescriptor::new();
    desc.setVertexFunction(Some(&self.vs));
    desc.setFragmentFunction(Some(&self.fs));
    // SAFETY: index 0 of a pipeline's colour attachments always exists; the
    // array is a fixed-size slots table, not a growable one.
    let attachment = unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) };
    attachment.setPixelFormat(format);
    attachment.setBlendingEnabled(true);
    // Straight source-over in the target's own (non-premultiplied) colours,
    // which is what ImGui emits: its vertex colour is the blend weight and the
    // font texture is coverage in the alpha channel.
    attachment.setSourceRGBBlendFactor(MTLBlendFactor::SourceAlpha);
    attachment.setDestinationRGBBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    attachment.setRgbBlendOperation(MTLBlendOperation::Add);
    attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
    attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
    attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
    attachment.setWriteMask(MTLColorWriteMask::All);

    let state = device.newRenderPipelineStateWithDescriptor_error(&desc).ok()?;
    self.pipelines.insert(format.0 as u64, state.clone());
    Some(state)
  }

  /// Encode `data` into `encoder`, which is already open on the target's
  /// command buffer.
  ///
  /// `target` is the drawable's size in pixels and `format` its pixel format;
  /// together they are everything the pipeline and the scissor rectangles need
  /// from the surface.  Returns false when nothing could be encoded, which is
  /// the caller's signal that this frame is not worth presenting.
  pub(crate) fn encode(
    &mut self,
    device: &ProtocolObject<dyn MTLDevice>,
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    target: [u32; 2],
    format: MTLPixelFormat,
    data: &imgui::DrawData,
  ) -> bool {
    self.try_encode(device, encoder, target, format, data).is_some()
  }

  fn try_encode(
    &mut self,
    device: &ProtocolObject<dyn MTLDevice>,
    encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    target: [u32; 2],
    format: MTLPixelFormat,
    data: &imgui::DrawData,
  ) -> Option<()> {
    let [width, height] = target;
    let [dw, dh] = data.display_size;
    let display_pos = data.display_pos;
    let fb_scale = data.framebuffer_scale;
    // A zero-sized surface is a minimised window, and a zero display size would
    // divide into the vertex transform.  Neither is an error, both mean there
    // is nothing to draw.
    if width == 0 || height == 0 || dw <= 0.0 || dh <= 0.0 {
      return None;
    }
    let sx = 2.0 / dw;
    let sy = 2.0 / dh;

    // One flat vertex buffer and one flat index buffer for the whole frame.
    // ImGui hands back one buffer pair per draw *list*; the index buffer needs
    // no fixing up because each list's indices already count from the start of
    // that list's vertices, so a list's vertices only have to be found again by
    // offset.  `lists` records where each list's vertices landed here, and
    // `base_vtx`/`base_idx` carry that offset into the per-command binding.
    let mut verts: Vec<VsVert> = Vec::with_capacity(data.total_vtx_count.max(0) as usize);
    let mut indices: Vec<u16> = Vec::with_capacity(data.total_idx_count.max(0) as usize);
    let mut lists: Vec<(usize, usize)> = Vec::with_capacity(data.draw_lists_count());
    for list in data.draw_lists() {
      lists.push((indices.len(), verts.len()));
      for v in list.vtx_buffer() {
        verts.push(VsVert {
          // Framebuffer pixels to clip space, with the y flip ImGui's
          // top-left origin needs and Metal's bottom-left one does not provide.
          pos: [(v.pos[0] - display_pos[0]) * sx - 1.0, 1.0 - (v.pos[1] - display_pos[1]) * sy],
          uv: v.uv,
          col: v.col,
          _pad: [0; 4],
        });
      }
      indices.extend_from_slice(list.idx_buffer());
    }
    if verts.is_empty() || indices.is_empty() {
      return None;
    }

    // Fresh buffers every frame rather than a rotating set: a shared buffer
    // written while the previous frame's command buffer is still reading it
    // would race, and "how many frames in flight" is the target's business, not
    // ours.  The overlay's buffers are tens of kilobytes.
    let options = MTLResourceOptions::StorageModeShared | MTLResourceOptions::CPUCacheModeDefaultCache;
    let vb = unsafe {
      device.newBufferWithBytes_length_options(
        NonNull::new(verts.as_ptr() as *mut c_void)?,
        verts.len() * size_of::<VsVert>(),
        options,
      )?
    };
    let ib = unsafe {
      device.newBufferWithBytes_length_options(
        NonNull::new(indices.as_ptr() as *mut c_void)?,
        indices.len() * size_of::<u16>(),
        options,
      )?
    };

    let pipeline = self.pipeline(device, format)?;
    let font = self.font.as_ref()?;
    // SAFETY: every pointer here is an object this function just built and
    // still owns; the encoder outlives all of them.
    unsafe {
      encoder.setRenderPipelineState(&pipeline);
      encoder.setVertexBuffer_offset_atIndex(Some(&vb), 0, 0);
      encoder.setFragmentTexture_atIndex(Some(font), 0);
      encoder.setFragmentSamplerState_atIndex(Some(&self.sampler), 0);
    }

    for (list_index, list) in data.draw_lists().enumerate() {
      let (base_idx, base_vtx) = lists[list_index];
      for command in list.commands() {
        let imgui::DrawCmd::Elements { count, cmd_params } = command else {
          // `ResetRenderState` and raw callbacks are the only other variants,
          // and this backend re-establishes state per command anyway, so both
          // are no-ops.
          continue;
        };
        if count == 0 || cmd_params.texture_id != super::FONT_TEXTURE_ID {
          continue;
        }

        // ImGui's clip rectangle is in display units; the scissor rectangle is
        // in framebuffer pixels, which is the whole reason `framebuffer_scale`
        // exists.  Clamped to the drawable because a scissor wider than the
        // attachment is a validation error.
        let clip = cmd_params.clip_rect;
        let (left, top) = ((clip[0] - display_pos[0]) * fb_scale[0], (clip[1] - display_pos[1]) * fb_scale[1]);
        let (right, bottom) = ((clip[2] - display_pos[0]) * fb_scale[0], (clip[3] - display_pos[1]) * fb_scale[1]);
        let x0 = left.floor().clamp(0.0, width as f32) as usize;
        let y0 = top.floor().clamp(0.0, height as f32) as usize;
        let x1 = right.ceil().clamp(0.0, width as f32) as usize;
        let y1 = bottom.ceil().clamp(0.0, height as f32) as usize;
        if x1 <= x0 || y1 <= y0 {
          continue;
        }

        // The vertex buffer is rebound per command rather than bound once,
        // because `vtx_offset` is where the command's indices count from and
        // Metal has no `baseVertex` in the draw call this loop uses.
        let vertex_offset = (base_vtx + cmd_params.vtx_offset) * size_of::<VsVert>();
        let index_offset = (base_idx + cmd_params.idx_offset) * size_of::<u16>();
        encoder.setScissorRect(MTLScissorRect { x: x0, y: y0, width: x1 - x0, height: y1 - y0 });
        unsafe {
          encoder.setVertexBuffer_offset_atIndex(Some(&vb), vertex_offset, 0);
          encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset(
            MTLPrimitiveType::Triangle,
            count,
            MTLIndexType::UInt16,
            &ib,
            index_offset,
          );
        }
      }
    }

    Some(())
  }
}

/// `u16` indices are what `imgui` is built with here; the cast in `try_encode`
/// relies on it, and a build configured for `u32` would fail to compile rather
/// than read the buffer at the wrong stride.  Spelled out so the failure is a
/// sentence instead of a type error.
const _: () = assert!(size_of::<imgui::DrawIdx>() == size_of::<u16>());
