//! The GPU side of `algorithm = "cortao"` of the `ao.gtao` passes: the CORTAO prepass, main
//! pass and filter of `raa-cortao` (a port of the MIT CORTAO reference, see that crate) over
//! the pass's own AO textures: main writes `raw`, the filter writes `blur` and the denoised
//! AO, and the pass's upsample (more than 1 pixel per texel) follows as for GTAO.
//!
//! [`CortaoKernels`] (pipelines, occluder table, uniform) are made once per pass, the first
//! time it builds CORTAO textures; [`CortaoSurface`] (packed mips and bind groups) with every
//! build of the pass's textures. A frame allocates nothing.

use raa_core::{GpuContext, wgpu};
use raa_cortao::{
    FILTER_WGSL, FILTER_WORKGROUP, MAIN_WGSL, MAIN_WORKGROUP, MAX_MIPS, PREPASS_HEAD_MIPS,
    PREPASS_WGSL, PREPASS_WORKGROUP, lut, params,
};

use crate::feature::{Kernel, buffer_entry, view_entry};

/// What every CORTAO build of one pass shares.
pub(crate) struct CortaoKernels {
    prepass: Kernel,
    tail: Kernel,
    main: Kernel,
    filter: Kernel,
    pub(crate) uniform: wgpu::Buffer,
    /// CPU copy of the uniform, rewritten each prepare.
    pub(crate) bytes: [u8; params::PARAMS_SIZE],
    lut: wgpu::TextureView,
}

/// The textures and bind groups of one build.
pub(crate) struct CortaoSurface {
    prepass_group: wgpu::BindGroup,
    /// None for a packed texture of at most 4 mips.
    tail_group: Option<wgpu::BindGroup>,
    main_group: wgpu::BindGroup,
    filter_group: wgpu::BindGroup,
    /// Full resolution and the AO grid.
    size: (u32, u32),
    low: (u32, u32),
}

/// The views a build reads and writes.
pub(crate) struct CortaoViews<'a> {
    pub(crate) depth: &'a wgpu::TextureView,
    pub(crate) normal: &'a wgpu::TextureView,
    pub(crate) raw: &'a wgpu::TextureView,
    pub(crate) blur: &'a wgpu::TextureView,
    /// The denoised `rgba16float` target (full resolution, or the upsample's source).
    pub(crate) denoised: &'a wgpu::TextureView,
}

fn module(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

fn r32uint(device: &wgpu::Device, label: &str, size: (u32, u32), mips: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Uint,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

fn mip_view(texture: &wgpu::Texture, mip: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        base_mip_level: mip,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

fn occluder_texture(gpu: &GpuContext) -> wgpu::TextureView {
    let size = wgpu::Extent3d {
        width: lut::DIRECTION_RESOLUTION,
        height: lut::DIRECTION_RESOLUTION,
        depth_or_array_layers: lut::RADIUS_RESOLUTION,
    };
    let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("raa-gtao.cortao.occluders"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R16Uint,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue().write_texture(
        texture.as_image_copy(),
        &lut::occluder_table_bytes(),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.width * 2),
            rows_per_image: Some(size.height),
        },
        size,
    );
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

impl CortaoKernels {
    pub(crate) fn new(gpu: &GpuContext) -> Self {
        let device = gpu.device();
        let prepass = module(device, "raa-gtao.cortao.prepass", PREPASS_WGSL);
        let main = module(device, "raa-gtao.cortao.main", MAIN_WGSL);
        let filter = module(device, "raa-gtao.cortao.filter", FILTER_WGSL);
        CortaoKernels {
            prepass: Kernel::new(device, &prepass, "cortao_prepass"),
            tail: Kernel::new(device, &prepass, "cortao_prepass_tail"),
            main: Kernel::new(device, &main, "cortao_main"),
            filter: Kernel::new(device, &filter, "cortao_filter"),
            uniform: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("raa-gtao.cortao.params"),
                size: params::PARAMS_SIZE as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            bytes: [0; params::PARAMS_SIZE],
            lut: occluder_texture(gpu),
        }
    }

    /// The packed depth and normal texture at `size` and every group over it and `views`.
    pub(crate) fn surface(
        &self,
        device: &wgpu::Device,
        size: (u32, u32),
        low: (u32, u32),
        views: &CortaoViews<'_>,
    ) -> CortaoSurface {
        let mips = params::mip_count(size.0, size.1);
        let packed = r32uint(device, "raa-gtao.cortao.packed", size, mips);
        // An entry binds all four of its storage mips; the ones past the chain get their own
        // 1x1 stand-in, which the shader never writes (level < mip count).
        let level_view = |level: u32| {
            if level < mips {
                mip_view(&packed, level)
            } else {
                let stand_in = r32uint(device, "raa-gtao.cortao.no-mip", (1, 1), 1);
                mip_view(&stand_in, 0)
            }
        };
        let head: [wgpu::TextureView; PREPASS_HEAD_MIPS as usize] =
            std::array::from_fn(|i| level_view(i as u32));
        let prepass_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa-gtao.cortao.prepass"),
            layout: &self.prepass.layout,
            entries: &[
                buffer_entry(0, &self.uniform),
                view_entry(1, views.depth),
                view_entry(2, views.normal),
                view_entry(3, &head[0]),
                view_entry(4, &head[1]),
                view_entry(5, &head[2]),
                view_entry(6, &head[3]),
            ],
        });
        let tail_group = (mips > PREPASS_HEAD_MIPS).then(|| {
            let source = mip_view(&packed, PREPASS_HEAD_MIPS - 1);
            let tail: [wgpu::TextureView; (MAX_MIPS - PREPASS_HEAD_MIPS) as usize] =
                std::array::from_fn(|i| level_view(PREPASS_HEAD_MIPS + i as u32));
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("raa-gtao.cortao.prepass-tail"),
                layout: &self.tail.layout,
                entries: &[
                    buffer_entry(0, &self.uniform),
                    view_entry(7, &source),
                    view_entry(8, &tail[0]),
                    view_entry(9, &tail[1]),
                    view_entry(10, &tail[2]),
                    view_entry(11, &tail[3]),
                ],
            })
        });
        let all_mips = packed.create_view(&wgpu::TextureViewDescriptor::default());
        let main_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa-gtao.cortao.main"),
            layout: &self.main.layout,
            entries: &[
                buffer_entry(0, &self.uniform),
                view_entry(1, &all_mips),
                view_entry(2, views.normal),
                view_entry(3, &self.lut),
                view_entry(4, views.raw),
            ],
        });
        let filter_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa-gtao.cortao.filter"),
            layout: &self.filter.layout,
            entries: &[
                buffer_entry(0, &self.uniform),
                view_entry(1, &all_mips),
                view_entry(2, views.raw),
                view_entry(3, views.blur),
                view_entry(4, views.denoised),
            ],
        });
        CortaoSurface {
            prepass_group,
            tail_group,
            main_group,
            filter_group,
            size,
            low,
        }
    }

    /// Records prepass (two dispatches above 4 mips), main pass and filter into `pass`.
    pub(crate) fn record(&self, pass: &mut wgpu::ComputePass<'_>, s: &CortaoSurface) {
        let mut dispatch = |kernel: &Kernel, group: &wgpu::BindGroup, x: u32, y: u32| {
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(x, y, 1);
        };
        let groups = |size: u32, edge: u32| size.div_ceil(edge);
        dispatch(
            &self.prepass,
            &s.prepass_group,
            groups(s.size.0, PREPASS_WORKGROUP),
            groups(s.size.1, PREPASS_WORKGROUP),
        );
        if let Some(tail) = s.tail_group.as_ref() {
            let mip3 = |side: u32| (side >> (PREPASS_HEAD_MIPS - 1)).max(1);
            dispatch(
                &self.tail,
                tail,
                groups(mip3(s.size.0), PREPASS_WORKGROUP),
                groups(mip3(s.size.1), PREPASS_WORKGROUP),
            );
        }
        dispatch(
            &self.main,
            &s.main_group,
            groups(s.low.0, MAIN_WORKGROUP),
            groups(s.low.1, MAIN_WORKGROUP),
        );
        // One filter thread per 2x2 block.
        dispatch(
            &self.filter,
            &s.filter_group,
            groups(s.low.0.div_ceil(2), FILTER_WORKGROUP),
            groups(s.low.1.div_ceil(2), FILTER_WORKGROUP),
        );
    }
}
