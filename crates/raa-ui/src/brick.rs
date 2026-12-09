//! The GPU side of the UI brick. See the crate docs.
//!
//! **Texture-backed mode (WebGL2).** [`UiBrick::new`] picks its [`DataMode`] from the device limits:
//! with fewer than [`ITEM_STORAGE_BUFFERS`] storage buffers per shader stage (WebGL2 has none) every
//! read-only storage array of the item and text shaders becomes a 2D data texture
//! [`DATA_WIDTH`](crate::data_tex::DATA_WIDTH) texels wide, read with `textureLoad` and never sampled:
//! the word pools (segs, cells, windings, grid headers, paints, effects) are `R32Uint` (float and
//! signed words bitcast), the instance and glyph records `Rgba32Uint` (10 and 9 texels a record).
//! Rows grow by doubling up to `max_texture_dimension_2d` and are uploaded whole with
//! `write_texture` (the last row zero padded); words beyond the largest texture are not resident and
//! counted in [`UiStats::data_overflows`] (at least 4 Mi words a pool, 419 430 item instances and
//! 466 033 glyphs with WebGL2's guaranteed 2048 rows). The texture variants of the shaders are
//! generated from uaa's verbatim WGSL by [`crate::data_tex::texture_source`], so the drawing code is
//! shared. In this mode the intermediate target is `Rgba8UnormSrgb` (renderable and blendable on every
//! WebGL2 context; the hardware blends in linear) instead of `Rgba16Float`, which would need a
//! float-renderable extension. The storage mode is unchanged.
use crate::data_tex::{self, GrowTex};
use crate::pools::Pools;
use crate::stage::FrameStage;
use crate::wgsl;
use raa_ui_stream::{AtlasRect, StreamError, layout as l};

const STORAGE_TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const TEXTURE_TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
const MIN_BYTES: u64 = 256;
/// The storage buffers the item pipeline binds in its fragment stage.
pub const ITEM_STORAGE_BUFFERS: u32 = 7;

/// Where the brick keeps its pools and frame records on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DataMode {
    /// Read-only storage buffers (WebGPU).
    Storage,
    /// 2D data textures read with `textureLoad` (devices without enough storage buffers: WebGL2).
    Texture,
}

impl DataMode {
    /// The mode a device with `limits` gets.
    pub fn for_limits(limits: &wgpu::Limits) -> Self {
        if limits.max_storage_buffers_per_shader_stage < ITEM_STORAGE_BUFFERS {
            DataMode::Texture
        } else {
            DataMode::Storage
        }
    }

    /// The format of the intermediate (linear premultiplied) target.
    pub fn target_format(self) -> wgpu::TextureFormat {
        match self {
            DataMode::Storage => STORAGE_TARGET_FORMAT,
            DataMode::Texture => TEXTURE_TARGET_FORMAT,
        }
    }
}

/// The item shader of a mode: uaa's source verbatim, or its data-texture variant.
pub fn item_source(mode: DataMode) -> Result<String, String> {
    match mode {
        DataMode::Storage => Ok(wgsl::ITEM.to_string()),
        DataMode::Texture => data_tex::texture_source(wgsl::ITEM),
    }
}

/// The text shader of a mode: uaa's source verbatim, or its data-texture variant.
pub fn text_source(mode: DataMode) -> Result<String, String> {
    match mode {
        DataMode::Storage => Ok(wgsl::TEXT.to_string()),
        DataMode::Texture => data_tex::texture_source(wgsl::TEXT),
    }
}
const PREMULTIPLIED: wgpu::BlendComponent = wgpu::BlendComponent {
    src_factor: wgpu::BlendFactor::One,
    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
    operation: wgpu::BlendOperation::Add,
};

/// The present shader for a surface that is (`srgb`) or is not an sRGB format: the second has the
/// shader encode, the first lets the hardware do it.
pub fn present_source(srgb: bool) -> String {
    if srgb {
        let mut s = wgsl::PRESENT.replace(
            "return select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));",
            "return c;",
        );
        assert!(s != wgsl::PRESENT, "encode_srgb body changed upstream");
        s.shrink_to_fit();
        s
    } else {
        wgsl::PRESENT.to_string()
    }
}

/// Counters, for evidence and tests.
#[derive(Debug, Clone, Copy, Default)]
pub struct UiStats {
    pub frames_submitted: u64,
    pub frames_drawn: u64,
    pub draws: u32,
    /// Item instances skipped in the last frame because their asset handle is not resident.
    pub missing_assets: u32,
    pub buffer_growths: u64,
    pub target_recreations: u64,
    /// Texture mode: syncs where a pool or the frame records outgrew the largest data texture.
    pub data_overflows: u64,
}

/// A storage buffer that grows by doubling and mirrors a CPU `Vec<u32>` append-only.
struct GrowBuf {
    buf: wgpu::Buffer,
    cap: u64,
    uploaded: usize,
    label: &'static str,
}

impl GrowBuf {
    fn new(device: &wgpu::Device, label: &'static str) -> Self {
        Self {
            buf: Self::make(device, label, MIN_BYTES),
            cap: MIN_BYTES,
            uploaded: 0,
            label,
        }
    }

    fn make(device: &wgpu::Device, label: &'static str, bytes: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Makes `data` followed by `tail` resident. Only the part of `data` after the previously
    /// uploaded prefix is written (unless `full`); the tail is always rewritten. True when the
    /// buffer was recreated (its bind groups are stale).
    fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u32],
        tail: &[u32],
        full: bool,
    ) -> bool {
        let need = ((data.len() + tail.len()) * 4) as u64;
        let mut grew = false;
        if need > self.cap {
            self.cap = need.next_power_of_two().max(MIN_BYTES);
            self.buf = Self::make(device, self.label, self.cap);
            self.uploaded = 0;
            grew = true;
        }
        let from = if full || grew {
            0
        } else {
            self.uploaded.min(data.len())
        };
        if data.len() > from {
            queue.write_buffer(
                &self.buf,
                (from * 4) as u64,
                bytemuck::cast_slice(&data[from..]),
            );
        }
        self.uploaded = data.len();
        if !tail.is_empty() {
            queue.write_buffer(
                &self.buf,
                (data.len() * 4) as u64,
                bytemuck::cast_slice(tail),
            );
        }
        grew
    }
}

/// One GPU array: a storage buffer or a data texture.
enum Pool {
    Buf(GrowBuf),
    Tex(GrowTex),
}

impl Pool {
    /// `texel_words` (texture mode): 1 for a word pool, 4 for a record array.
    fn new(device: &wgpu::Device, mode: DataMode, label: &'static str, texel_words: u32) -> Self {
        match mode {
            DataMode::Storage => Pool::Buf(GrowBuf::new(device, label)),
            DataMode::Texture => Pool::Tex(GrowTex::new(device, label, texel_words)),
        }
    }

    /// See `GrowBuf::sync`; `overflow` is set when a data texture could not hold everything.
    fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &[u32],
        tail: &[u32],
        full: bool,
        overflow: &mut bool,
    ) -> bool {
        match self {
            Pool::Buf(b) => b.sync(device, queue, data, tail, full),
            Pool::Tex(t) => {
                let grew = t.sync(device, queue, data, tail, full);
                *overflow |= t.overflowed;
                grew
            }
        }
    }

    fn entry(&self, binding: u32) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: match self {
                Pool::Buf(b) => b.buf.as_entire_binding(),
                Pool::Tex(t) => wgpu::BindingResource::TextureView(&t.view),
            },
        }
    }
}

struct Page {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    group: Option<wgpu::BindGroup>,
}

pub struct UiBrick {
    device: wgpu::Device,
    queue: wgpu::Queue,
    format: wgpu::TextureFormat,
    mode: DataMode,
    item_layout: wgpu::BindGroupLayout,
    text_layout: wgpu::BindGroupLayout,
    present_layout: wgpu::BindGroupLayout,
    item_pipeline: wgpu::RenderPipeline,
    text_pipeline: wgpu::RenderPipeline,
    present_pipeline: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    globals: wgpu::Buffer,
    pools: Pools,
    pool_epoch: u32,
    segs: Pool,
    cells: Pool,
    windings: Pool,
    grid_headers: Pool,
    paints: Pool,
    effects: Pool,
    instances: Pool,
    glyphs: Pool,
    item_group: Option<wgpu::BindGroup>,
    pages: Vec<Option<Page>>,
    /// The dedicated image textures (id -> texture with its mip chain), drawn by batches whose page is `IMAGE_PAGE_BASE + id`.
    images: std::collections::HashMap<u32, Page>,
    target: Option<(wgpu::Texture, wgpu::BindGroup, (u32, u32))>,
    // The staged frame (CPU copies, reused every frame).
    stage: FrameStage,
    pixel_ratio: f32,
    staged: bool,
    stats: UiStats,
}

fn storage_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// A data texture (texture mode's stand-in for a storage array).
fn data_entry(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    source: &str,
    entries: (&str, &str),
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module: &module,
            entry_point: Some(entries.0),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: &module,
            entry_point: Some(entries.1),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn entry(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}

impl UiBrick {
    /// Creates the pipelines and the empty pools. Call at load, before the first frame.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
    ) -> Self {
        let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
        let f = wgpu::ShaderStages::FRAGMENT;
        let mode = DataMode::for_limits(&device.limits());
        let data = match mode {
            DataMode::Storage => storage_entry,
            DataMode::Texture => data_entry,
        };
        let item_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa-ui-items"),
            entries: &[
                uniform_entry(0),
                data(1, f),
                data(2, f),
                data(3, f),
                data(4, f),
                data(5, f),
                data(6, f),
                data(7, vf),
            ],
        });
        let text_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa-ui-text"),
            entries: &[
                uniform_entry(0),
                data(1, f),
                data(2, vf),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: f,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: f,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let present_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa-ui-present"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: f,
                ty: wgpu::BindingType::Texture {
                    // The target is filterable, but the present shader uses textureLoad.
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let over = Some(wgpu::BlendState {
            color: PREMULTIPLIED,
            alpha: PREMULTIPLIED,
        });
        // A rewrite failure (pinned by the shader tests) leaves an empty module: a validation error, not a panic.
        let item_pipeline = pipeline(
            device,
            "raa-ui-items",
            &item_layout,
            &item_source(mode).unwrap_or_default(),
            ("vs_item", "fs_item"),
            mode.target_format(),
            over,
        );
        let text_pipeline = pipeline(
            device,
            "raa-ui-text",
            &text_layout,
            &text_source(mode).unwrap_or_default(),
            ("vs_text", "fs_text"),
            mode.target_format(),
            over,
        );
        let present_pipeline = pipeline(
            device,
            "raa-ui-present",
            &present_layout,
            &present_source(surface_format.is_srgb()),
            ("vs_present", "fs_present"),
            surface_format,
            over,
        );
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("raa-ui-sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raa-ui-globals"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            device: device.clone(),
            queue: queue.clone(),
            format: surface_format,
            mode,
            item_layout,
            text_layout,
            present_layout,
            item_pipeline,
            text_pipeline,
            present_pipeline,
            sampler,
            globals,
            pools: Pools::default(),
            pool_epoch: 0,
            segs: Pool::new(device, mode, "raa-ui-segs", 1),
            cells: Pool::new(device, mode, "raa-ui-cells", 1),
            windings: Pool::new(device, mode, "raa-ui-windings", 1),
            grid_headers: Pool::new(device, mode, "raa-ui-grids", 1),
            paints: Pool::new(device, mode, "raa-ui-paints", 1),
            effects: Pool::new(device, mode, "raa-ui-effects", 1),
            instances: Pool::new(device, mode, "raa-ui-instances", 4),
            glyphs: Pool::new(device, mode, "raa-ui-glyphs", 4),
            item_group: None,
            pages: Vec::new(),
            images: std::collections::HashMap::new(),
            target: None,
            stage: FrameStage::default(),
            pixel_ratio: 1.0,
            staged: false,
            stats: UiStats::default(),
        }
    }

    pub fn stats(&self) -> UiStats {
        self.stats
    }

    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Storage buffers or data textures, chosen from the device limits at creation.
    pub fn data_mode(&self) -> DataMode {
        self.mode
    }

    /// Adds or replaces an asset block (the resource stream). Returns its handle.
    pub fn set_asset(&mut self, block: &[u32]) -> Result<u32, StreamError> {
        self.pools.insert(block)?;
        Ok(block[raa_ui_stream::asset::HANDLE])
    }

    pub fn release_asset(&mut self, handle: u32) -> bool {
        self.pools.release(handle)
    }

    /// Creates (or replaces) the dedicated texture of an image widget with `mips` levels; its levels follow with `image_level`.
    pub fn image_texture(&mut self, id: u32, width: u32, height: u32, mips: u32) {
        let max = self.device.limits().max_texture_dimension_2d;
        let (width, height) = (width.clamp(1, max), height.clamp(1, max));
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("raa-ui-image"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mips.max(1),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.images.insert(
            id,
            Page {
                texture,
                view,
                group: None,
            },
        );
    }

    /// Uploads mip `level` of an image texture (tightly packed RGBA8).
    pub fn image_level(&mut self, id: u32, level: u32, bytes: &[u8]) -> Result<(), StreamError> {
        let Some(page) = self.images.get(&id) else {
            return Err(StreamError::Section("image texture"));
        };
        let size = page.texture.size();
        let (w, h) = ((size.width >> level).max(1), (size.height >> level).max(1));
        if bytes.len() != (w * h * 4) as usize {
            return Err(StreamError::Section("image bytes"));
        }
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &page.texture,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// Uploads a dirty rect of an atlas page (`rect` = [`AtlasRect::encode`] words, `bytes` the
    /// tightly packed RGBA8). A page is created by the first rect that names it.
    pub fn atlas_rect(&mut self, rect: &[u32], bytes: &[u8]) -> Result<(), StreamError> {
        let r = AtlasRect::decode(rect)?;
        if bytes.len() != r.bytes() {
            return Err(StreamError::Section("atlas bytes"));
        }
        let index = r.page as usize;
        if index > self.pages.len() + 8 {
            return Err(StreamError::Section("atlas page"));
        }
        if self.pages.len() <= index {
            self.pages.resize_with(index + 1, || None);
        }
        if self.pages[index].is_none() {
            let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("raa-ui-atlas"),
                size: wgpu::Extent3d {
                    width: l::ATLAS_SIZE,
                    height: l::ATLAS_SIZE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            self.pages[index] = Some(Page {
                texture,
                view,
                group: None,
            });
        }
        let page = self.pages[index].as_ref().expect("page just created");
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &page.texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: r.x,
                    y: r.y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(r.w * 4),
                rows_per_image: Some(r.h),
            },
            wgpu::Extent3d {
                width: r.w,
                height: r.h,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    /// Stages a frame command buffer: validates it, rebases the instances onto the pools and
    /// copies the records into reused CPU vectors. Nothing is allocated once the vectors have
    /// grown to the frame's size. On error the previously staged frame is kept.
    pub fn submit_frame(&mut self, words: &[u32]) -> Result<(), StreamError> {
        self.stage.stage(&self.pools, words)?;
        self.pixel_ratio = self.stage.pixel_ratio;
        self.stats.missing_assets = self.stage.missing;
        self.stats.frames_submitted += 1;
        self.staged = true;
        Ok(())
    }

    /// Forgets the staged frame: nothing is drawn until the next `submit_frame`.
    pub fn clear_frame(&mut self) {
        self.staged = false;
    }

    fn ensure_target(&mut self, size: (u32, u32)) {
        if let Some((_, _, s)) = &self.target
            && *s == size
        {
            return;
        }
        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("raa-ui-target"),
            size: wgpu::Extent3d {
                width: size.0,
                height: size.1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.mode.target_format(),
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa-ui-present"),
            layout: &self.present_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(
                    &texture.create_view(&wgpu::TextureViewDescriptor::default()),
                ),
            }],
        });
        self.target = Some((texture, group, size));
        self.stats.target_recreations += 1;
    }

    /// Uploads the pools and the staged frame; recreated buffers drop the cached bind groups.
    fn sync(&mut self, size: (u32, u32)) {
        let full = self.pool_epoch != self.pools.epoch;
        self.pool_epoch = self.pools.epoch;
        let (d, q) = (&self.device, &self.queue);
        let mut stale = false;
        let mut o = false;
        let p = &self.pools;
        stale |= self.segs.sync(d, q, &p.segs, &[], full, &mut o);
        stale |= self.cells.sync(d, q, &p.cells, &[], full, &mut o);
        stale |= self.windings.sync(d, q, &p.windings, &[], full, &mut o);
        stale |= self
            .grid_headers
            .sync(d, q, &p.grid_headers, &[], full, &mut o);
        stale |= self
            .paints
            .sync(d, q, &p.paints, &self.stage.paint, full, &mut o);
        stale |= self.effects.sync(d, q, &p.effects, &[], full, &mut o);
        stale |= self
            .instances
            .sync(d, q, &self.stage.inst, &[], true, &mut o);
        stale |= self.glyphs.sync(d, q, &self.stage.glyph, &[], true, &mut o);
        if o {
            self.stats.data_overflows += 1;
        }
        if stale {
            self.stats.buffer_growths += 1;
            self.item_group = None;
            for p in self.pages.iter_mut().flatten() {
                p.group = None;
            }
            // An image's group binds the same pools: it goes stale with them (the picture stayed bound to the old glyph
            // buffer, so a screen drawn after a frame that grew the buffers lost its image for good).
            for p in self.images.values_mut() {
                p.group = None;
            }
        }
        let g = [size.0 as f32, size.1 as f32, self.pixel_ratio, 0.0];
        self.queue
            .write_buffer(&self.globals, 0, bytemuck::cast_slice(&g));
    }

    fn make_groups(&mut self, need_pages: &[usize]) {
        if self.item_group.is_none() {
            self.item_group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raa-ui-items"),
                layout: &self.item_layout,
                entries: &[
                    entry(0, &self.globals),
                    self.segs.entry(1),
                    self.cells.entry(2),
                    self.windings.entry(3),
                    self.grid_headers.entry(4),
                    self.paints.entry(5),
                    self.effects.entry(6),
                    self.instances.entry(7),
                ],
            }));
        }
        for &i in need_pages {
            let Some(Some(page)) = self.pages.get_mut(i) else {
                continue;
            };
            if page.group.is_none() {
                page.group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("raa-ui-text"),
                    layout: &self.text_layout,
                    entries: &[
                        entry(0, &self.globals),
                        self.paints.entry(1),
                        self.glyphs.entry(2),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&page.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                }));
            }
        }
    }

    fn make_image_groups(&mut self, ids: &[u32]) {
        for id in ids {
            let Some(page) = self.images.get_mut(id) else {
                continue;
            };
            if page.group.is_none() {
                page.group = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("raa-ui-image-group"),
                    layout: &self.text_layout,
                    entries: &[
                        entry(0, &self.globals),
                        self.paints.entry(1),
                        self.glyphs.entry(2),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::TextureView(&page.view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                }));
            }
        }
    }

    /// Draws the staged frame over `view` (the presented frame, `size` = its size in px).
    /// A no-op when no frame is staged or the staged frame has no batches.
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        size: (u32, u32),
    ) {
        if !self.staged || self.stage.batches.is_empty() || size.0 == 0 || size.1 == 0 {
            return;
        }
        self.ensure_target(size);
        self.sync(size);
        let mut pages_used = [false; 16];
        let mut images_used: Vec<u32> = Vec::new();
        for b in self.stage.batches.chunks_exact(l::BATCH_U32) {
            if b[l::B_KIND] != l::BATCH_TEXT {
                continue;
            }
            if b[l::B_PAGE] >= l::IMAGE_PAGE_BASE {
                images_used.push(b[l::B_PAGE] - l::IMAGE_PAGE_BASE);
            } else if let Some(u) = pages_used.get_mut(b[l::B_PAGE] as usize) {
                *u = true;
            }
        }
        let used: Vec<usize> = (0..16).filter(|i| pages_used[*i]).collect();
        self.make_groups(&used);
        self.make_image_groups(&images_used);
        let (target, present_group, _) = self.target.as_ref().expect("target ensured");
        let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());
        let mut draws = 0;
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raa-ui-target"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            for b in self.stage.batches.chunks_exact(l::BATCH_U32) {
                let (x, y) = (b[l::B_SCISSOR].min(size.0), b[l::B_SCISSOR + 1].min(size.1));
                let w = b[l::B_SCISSOR + 2].min(size.0 - x);
                let h = b[l::B_SCISSOR + 3].min(size.1 - y);
                if w == 0 || h == 0 {
                    continue;
                }
                let range = b[l::B_FIRST]..b[l::B_FIRST] + b[l::B_COUNT];
                if b[l::B_KIND] == l::BATCH_ITEMS {
                    pass.set_pipeline(&self.item_pipeline);
                    pass.set_bind_group(0, self.item_group.as_ref(), &[]);
                } else {
                    let found = if b[l::B_PAGE] >= l::IMAGE_PAGE_BASE {
                        self.images.get(&(b[l::B_PAGE] - l::IMAGE_PAGE_BASE))
                    } else {
                        self.pages
                            .get(b[l::B_PAGE] as usize)
                            .and_then(Option::as_ref)
                    };
                    let Some(Page {
                        group: Some(group), ..
                    }) = found
                    else {
                        continue;
                    };
                    pass.set_pipeline(&self.text_pipeline);
                    pass.set_bind_group(0, Some(group), &[]);
                }
                pass.set_scissor_rect(x, y, w, h);
                pass.draw(0..6, range);
                draws += 1;
            }
        }
        {
            let mut present = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raa-ui-present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            present.set_pipeline(&self.present_pipeline);
            present.set_bind_group(0, Some(present_group), &[]);
            present.draw(0..3, 0..1);
        }
        self.stats.draws = draws;
        self.stats.frames_drawn += 1;
    }
}

/// The brick shared between the engine (which feeds it) and the runtime (which draws it).
#[derive(Clone)]
pub struct SharedUi(pub std::rc::Rc<std::cell::RefCell<UiBrick>>);

impl raa_web::PresentOverlay for SharedUi {
    fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        size: (u32, u32),
    ) {
        self.0.borrow_mut().encode(encoder, view, size);
    }
}
