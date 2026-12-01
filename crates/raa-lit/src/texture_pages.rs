//! Storage for authored-size material images, in growable texture-array pages.
//! Paged images have their own ID range. The legacy atlas keeps its original
//! binding, packing, and direct sampling API.
use raa_core::{GpuContext, RaaError};

use super::textures::{
    ATLAS_FORMAT, ATLAS_MIP_LEVELS, AtlasRect, MAX_TEXTURES, ShelfPacker, TEXTURE_RECT_SIZE,
    texture_error,
};

/// Paged IDs follow the legacy atlas's range, including its reserved zero ID.
const ID_BASE: u32 = MAX_TEXTURES;
/// Start with a relatively small page. Larger individual textures grow the side.
const INITIAL_SIDE: u32 = 2048;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Placement {
    pub rect: AtlasRect,
    pub layer: u32,
    packer_id: u32,
}

impl Placement {
    /// Origin X in the first word; Y and layer in the second word.
    /// Width/height are in texels, with the original negative width mip flag.
    pub(crate) fn gpu_bytes(self, mips: bool) -> [u8; TEXTURE_RECT_SIZE] {
        let w = self.rect.width as f32 * if mips { 1.0 } else { -1.0 };
        [
            self.rect.x.to_le_bytes(),
            ((self.layer << 16) | self.rect.y).to_le_bytes(),
            w.to_le_bytes(),
            (self.rect.height as f32).to_le_bytes(),
        ]
        .concat()
        .try_into()
        .expect("four texture rect words")
    }
}

#[derive(Default)]
struct Packing {
    side: u32,
    pages: Vec<ShelfPacker>,
    slots: Vec<Option<Placement>>,
}

impl Packing {
    fn allocate(
        &mut self,
        width: u32,
        height: u32,
        max_side: u32,
        max_layers: u32,
        max_ids: u32,
    ) -> Result<(u32, Placement), RaaError> {
        if width == 0 || height == 0 || width > max_side || height > max_side {
            return Err(texture_error(
                "texture.invalid",
                format!(
                    "paged texture size {width} x {height} exceeds the device's 1..={max_side} texture size"
                ),
            ));
        }
        let slot = self
            .slots
            .iter()
            .position(Option::is_none)
            .unwrap_or(self.slots.len());
        let id = (slot as u32).saturating_add(ID_BASE);
        if id >= max_ids {
            return Err(texture_error(
                "texture.paged_full",
                "the device material texture metadata is full".into(),
            ));
        }
        let needed = width.max(height).next_power_of_two();
        let side = self.side.max(needed.max(INITIAL_SIDE).min(max_side));
        // Growing a page preserves every origin. When the allocator is already
        // using all physical layers, stage the growth so a refused placement is atomic.
        if side > self.side && self.pages.len() as u32 >= max_layers {
            let mut staged = self.pages.clone();
            for page in &mut staged {
                page.grow_size(side);
            }
            let placement = Self::in_page(&mut staged, width, height).ok_or_else(|| {
                texture_error(
                    "texture.paged_full",
                    format!("the device's {max_layers} material texture pages are full"),
                )
            })?;
            self.pages = staged;
            self.side = side;
            return Ok((id, self.remember(slot, placement)));
        }
        for page in &mut self.pages {
            page.grow_size(side);
        }
        let placement = if let Some(placement) = Self::in_page(&mut self.pages, width, height) {
            placement
        } else {
            if self.pages.len() as u32 >= max_layers {
                return Err(texture_error(
                    "texture.paged_full",
                    format!("the device's {max_layers} material texture pages are full"),
                ));
            }
            let mut page = ShelfPacker::new(side, max_ids);
            let (packer_id, rect) = page.alloc(width, height)?;
            let layer = self.pages.len() as u32;
            self.pages.push(page);
            Placement {
                rect,
                layer,
                packer_id,
            }
        };
        self.side = side;
        Ok((id, self.remember(slot, placement)))
    }

    fn in_page(pages: &mut [ShelfPacker], width: u32, height: u32) -> Option<Placement> {
        pages.iter_mut().enumerate().find_map(|(layer, page)| {
            let (packer_id, rect) = page.alloc(width, height).ok()?;
            Some(Placement {
                rect,
                layer: layer as u32,
                packer_id,
            })
        })
    }

    fn remember(&mut self, slot: usize, placement: Placement) -> Placement {
        if slot == self.slots.len() {
            self.slots.push(Some(placement));
        } else {
            self.slots[slot] = Some(placement);
        }
        placement
    }

    fn remove(&mut self, id: u32) -> bool {
        let Some(p) = id
            .checked_sub(ID_BASE)
            .and_then(|i| self.slots.get_mut(i as usize))
            .and_then(Option::take)
        else {
            return false;
        };
        self.pages[p.layer as usize].free(p.packer_id);
        true
    }

    fn is_empty(&self) -> bool {
        self.pages.iter().all(ShelfPacker::is_empty)
    }
}

fn extent(side: u32, layers: u32) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: side,
        height: side,
        depth_or_array_layers: layers,
    }
}

fn texture(gpu: &GpuContext, side: u32, layers: u32, levels: u32) -> wgpu::Texture {
    gpu.device().create_texture(&wgpu::TextureDescriptor {
        label: Some("raa.lit.material_texture_pages"),
        size: extent(side, layers),
        mip_level_count: levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: ATLAS_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn page_view(texture: &wgpu::Texture) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// WebGPU's real device limits, within the metadata's 16-bit pixel/layer indices.
pub(crate) fn limits(gpu: &GpuContext) -> (u32, u32, u32) {
    let limits = gpu.limits();
    let max_side = limits.max_texture_dimension_2d.min(65536);
    (
        // Packing reserves 16 texel units even for non-power-of-two images.
        max_side - max_side % super::textures::ATLAS_ALIGN,
        limits.max_texture_array_layers.min(65536),
        (limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size)
            / TEXTURE_RECT_SIZE as u64)
            .min(u64::from(u32::MAX)) as u32,
    )
}

pub(crate) struct TexturePages {
    packing: Packing,
    pub(crate) storage: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
}

impl TexturePages {
    pub(crate) fn new(gpu: &GpuContext) -> Self {
        let storage = texture(gpu, 1, 1, 1);
        let view = page_view(&storage);
        Self {
            packing: Packing::default(),
            storage,
            view,
        }
    }

    pub(crate) fn allocate(
        &mut self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
    ) -> Result<(u32, Placement, bool), RaaError> {
        let (max_side, max_layers, max_ids) = limits(gpu);
        let (id, placement) = self
            .packing
            .allocate(width, height, max_side, max_layers, max_ids)?;
        let layers = self.packing.pages.len() as u32;
        let old_layers = self.storage.depth_or_array_layers();
        let side = self.packing.side;
        if side == self.storage.width() && layers <= old_layers {
            return Ok((id, placement, false));
        }
        // Reserve modest headroom for small pages, but avoid reserving
        // another large image's worth of memory for bigger pages.
        let chunk = ((4096 * 4096) / side.saturating_mul(side).max(1)).clamp(1, 4);
        let spare = (old_layers / 4).clamp(1, chunk);
        let capacity = if self.storage.width() > 1 {
            layers.max(old_layers + spare).min(max_layers)
        } else {
            layers
        };
        let next = texture(gpu, side, capacity, ATLAS_MIP_LEVELS);
        if self.storage.width() > 1 {
            let mut encoder =
                gpu.device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("raa.lit.material_texture_pages.grow"),
                    });
            for level in 0..ATLAS_MIP_LEVELS {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &self.storage,
                        mip_level: level,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &next,
                        mip_level: level,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    extent(self.storage.width() >> level, old_layers),
                );
            }
            gpu.queue().submit([encoder.finish()]);
        }
        self.view = page_view(&next);
        self.storage = next;
        Ok((id, placement, true))
    }

    /// The second flag tells the frame owner to replace its GPU binding.
    pub(crate) fn remove(&mut self, gpu: &GpuContext, id: u32) -> (bool, bool) {
        if !self.packing.remove(id) {
            return (false, false);
        }
        if self.packing.is_empty() {
            *self = Self::new(gpu);
            return (true, true);
        }
        (true, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocates_across_pages_at_exact_rectangular_sizes() {
        let mut p = Packing::default();
        for n in 0..3 {
            let (id, pos) = p.allocate(4096, 3071, 8192, 3, 4096).unwrap();
            assert_eq!(id, ID_BASE + n);
            assert_eq!(pos.layer, n);
            assert_eq!(
                pos.rect,
                AtlasRect {
                    x: 0,
                    y: 0,
                    width: 4096,
                    height: 3071
                }
            );
        }
        assert!(p.allocate(4096, 3071, 8192, 3, 4096).is_err());
        assert!(p.remove(ID_BASE + 1));
        let (id, pos) = p.allocate(4096, 3071, 8192, 3, 4096).unwrap();
        assert_eq!((id, pos.layer), (ID_BASE + 1, 1));
    }

    #[test]
    fn larger_page_keeps_existing_rects_and_rejects_bad_dimensions() {
        let mut p = Packing::default();
        let (_, before) = p.allocate(111, 153, 8192, 1, 4096).unwrap();
        assert!(p.allocate(8193, 100, 8192, 1, 4096).is_err());
        assert_eq!(p.side, INITIAL_SIDE);
        assert!(p.allocate(8192, 8192, 8192, 1, 4096).is_err());
        assert_eq!(p.side, INITIAL_SIDE);
        p.allocate(7000, 707, 8192, 1, 4096).unwrap();
        assert_eq!(p.side, 8192);
        assert_eq!(p.slots[0], Some(before));
    }

    #[test]
    fn authored_sponza_size_set_surpasses_one_atlas() {
        let mut p = Packing::default();
        for (size, count) in [(1024, 118), (512, 58)] {
            for _ in 0..count {
                let (_, placed) = p.allocate(size, size, 8192, 256, 4096).unwrap();
                assert_eq!((placed.rect.width, placed.rect.height), (size, size));
            }
        }
        let texels: u32 = p
            .slots
            .iter()
            .flatten()
            .map(|pos| pos.rect.width * pos.rect.height)
            .sum();
        assert_eq!(texels, 138_936_320);
        assert!(p.pages.len() > 9);
        assert!(p.pages.len() < 40);
    }

    #[test]
    fn adjacent_odd_rectangles_retain_separate_mip_texels() {
        let mut p = Packing::default();
        let (_, first) = p.allocate(1001, 641, 8192, 20, 4096).unwrap();
        let (_, second) = p.allocate(825, 641, 8192, 20, 4096).unwrap();
        assert_eq!(first.layer, second.layer);
        assert_eq!(first.rect.y, second.rect.y);
        assert_eq!(second.rect.x, 1008);
        for lod in 0..ATLAS_MIP_LEVELS {
            let first_end =
                (first.rect.x >> lod) + crate::textures::level_size(first.rect.width, lod);
            assert!(first_end <= second.rect.x >> lod);
        }
    }

    #[test]
    fn metadata_preserves_texels_layer_and_mip_flag() {
        let p = Placement {
            rect: AtlasRect {
                x: 4096,
                y: 8128,
                width: 67,
                height: 49,
            },
            layer: 257,
            packer_id: 1,
        };
        let packed = p.gpu_bytes(false);
        let word = |i: usize| u32::from_le_bytes(packed[4 * i..4 * i + 4].try_into().unwrap());
        assert_eq!(word(0), 4096);
        assert_eq!(word(1) & 0xffff, 8128);
        assert_eq!(word(1) >> 16, 257);
        assert_eq!(
            (f32::from_bits(word(2)), f32::from_bits(word(3))),
            (-67., 49.)
        );
    }
}
