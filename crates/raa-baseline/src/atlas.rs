//! The material texture atlas of the baseline path: one Rgba8Unorm texture with
//! [`raa_lit::ATLAS_MIP_LEVELS`] levels, shelf-packed with raa-lit's packer (16-texel aligned, so
//! the levels stay inside their rects), and the rect table as an Rgba32Float texture (one texel per
//! texture id). A texture that does not fit is halved (at most three times) before it is refused.

use raa_core::RaaError;
use raa_lit::{ATLAS_MIP_LEVELS, ShelfPacker, downsample_rgba8, level_size, texture_levels};

/// Texture ids the rect table holds (id 0 is never handed out).
pub const MAX_TEXTURES: u32 = 1024;

pub(crate) struct Atlas {
    size: u32,
    packer: ShelfPacker,
    pub(crate) texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    pub(crate) rects: wgpu::Texture,
    pub(crate) rects_view: wgpu::TextureView,
    allocated: bool,
    /// Bytes of texel data uploaded (level 0, after any halving).
    pub(crate) bytes: u64,
    /// Textures that were halved to fit.
    pub(crate) halved: u32,
}

fn atlas_texture(device: &wgpu::Device, size: u32, levels: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("raa.baseline.atlas"),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn write_level(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    level: u32,
    origin: (u32, u32),
    size: (u32, u32),
    data: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d {
                x: origin.0,
                y: origin.1,
                z: 0,
            },
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(size.0 * 4),
            rows_per_image: Some(size.1),
        },
        wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
    );
}

impl Atlas {
    /// An atlas of `size` x `size` texels, allocated at the first texture (a 1 x 1 placeholder
    /// until then).
    pub(crate) fn new(device: &wgpu::Device, size: u32) -> Self {
        let texture = atlas_texture(device, 1, 1);
        let rects = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("raa.baseline.texture_rects"),
            size: wgpu::Extent3d {
                width: MAX_TEXTURES,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        Atlas {
            size,
            packer: ShelfPacker::new(size, MAX_TEXTURES),
            view: texture.create_view(&Default::default()),
            texture,
            rects_view: rects.create_view(&Default::default()),
            rects,
            allocated: false,
            bytes: 0,
            halved: 0,
        }
    }

    pub(crate) fn size(&self) -> u32 {
        if self.allocated { self.size } else { 1 }
    }

    pub(crate) fn levels(&self) -> u32 {
        if self.allocated { ATLAS_MIP_LEVELS } else { 1 }
    }

    /// Adds rgba8 texels (`width * height * 4` bytes, rows top first) and returns the texture
    /// id. Returns whether the atlas texture was (re)created, which invalidates bind groups.
    pub(crate) fn add(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        data: &[u8],
        mips: bool,
        srgb: bool,
    ) -> Result<(u32, bool), RaaError> {
        if width == 0 || height == 0 || data.len() != (width * height * 4) as usize {
            return Err(RaaError::FrameGraph {
                code: "texture.invalid",
                message: format!(
                    "texture {width} x {height} needs {} rgba8 bytes, got {}",
                    u64::from(width) * u64::from(height) * 4,
                    data.len()
                ),
            });
        }
        let mut level0: std::borrow::Cow<'_, [u8]> = std::borrow::Cow::Borrowed(data);
        let (mut w, mut h) = (width, height);
        let mut halvings = 0;
        let (id, rect) = loop {
            match self.packer.alloc(w, h) {
                Ok(found) => break found,
                Err(e) if halvings < 3 && w > 16 && h > 16 => {
                    let _ = e;
                    let (next, nw, nh) = downsample_rgba8(&level0, w, h, srgb);
                    level0 = std::borrow::Cow::Owned(next);
                    (w, h) = (nw, nh);
                    halvings += 1;
                }
                Err(e) => return Err(e),
            }
        };
        if halvings > 0 {
            self.halved += 1;
        }
        let mut created = false;
        if !self.allocated {
            self.texture = atlas_texture(device, self.size, ATLAS_MIP_LEVELS);
            self.view = self.texture.create_view(&Default::default());
            self.allocated = true;
            created = true;
        }
        write_level(queue, &self.texture, 0, (rect.x, rect.y), (w, h), &level0);
        self.bytes += u64::from(w) * u64::from(h) * 4;
        let levels = if mips { texture_levels(w, h) } else { 1 };
        let mut prev = level0.into_owned();
        let (mut pw, mut ph) = (w, h);
        for k in 1..levels {
            let (next, _, _) = downsample_rgba8(&prev, pw, ph, srgb);
            let (lw, lh) = (level_size(w, k), level_size(h, k));
            write_level(
                queue,
                &self.texture,
                k,
                (rect.x >> k, rect.y >> k),
                (lw, lh),
                &next,
            );
            (prev, pw, ph) = (next, lw, lh);
        }
        let s = self.size as f32;
        let mut r = [
            rect.x as f32 / s,
            rect.y as f32 / s,
            w as f32 / s,
            h as f32 / s,
        ];
        if !mips {
            r[2] = -r[2];
        }
        let bytes: Vec<u8> = r.iter().flat_map(|v| v.to_le_bytes()).collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.rects,
                mip_level: 0,
                origin: wgpu::Origin3d { x: id, y: 0, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        Ok((id, created))
    }

    /// Frees texture `id`; its rect reads zero again (an unknown id is ignored).
    pub(crate) fn remove(&mut self, queue: &wgpu::Queue, id: u32) -> bool {
        if !self.packer.free(id) {
            return false;
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.rects,
                mip_level: 0,
                origin: wgpu::Origin3d { x: id, y: 0, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &[0u8; 16],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        true
    }
}
