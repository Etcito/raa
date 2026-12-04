//! The resident impostor atlas, the instance batch of the prepared view and its draws.
//!
//! All assets share one set of texture arrays, one table buffer and one bind group; a pass
//! records at most one `draw(0..6, 0..instances)`. Frames allocate nothing: the instance
//! bytes are rebuilt in place and uploaded only when they changed.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;

use raa_core::{GpuContext, RaaError};
use raa_math::{Aabb, Mat4, Vec3};
use raa_shader::{
    Composer, IMPOSTOR_ATLAS_VISIBILITY, ImpostorStage, MaterialFnRegistry,
    VARIANT_FLAG_FORWARD_LAYERS,
};

use raa_impostor::asset::{BLOCK_BYTES, CHANNELS, ImpostorData, Occupancy, orient_image, view_mip};
use raa_impostor::grid::ViewGrid;
use raa_impostor::pack::{
    ATLAS_BLOCK, ATLAS_MIPS, PAGE_BLOCKS, PAGE_TEXELS, Packer, Placement, Shape, packed_height,
    place_asset,
};

use super::{budget, invalid};
use crate::handle::PipelineSpec;

/// GPU bytes of one atlas page (four channels, three mips).
pub const IMPOSTOR_PAGE_BYTES: u64 = (PAGE_BLOCKS as u64) * (PAGE_BLOCKS as u64) * BLOCK_BYTES;
/// Default cap of all atlas pages.
const DEFAULT_ATLAS_BUDGET: u64 = 256 << 20;
const INSTANCE_BYTES: usize = 64;
/// The atlas textures: 0 the sRGB albedo (one layer per page), 1 the linear normal, surface
/// and emissive channels ([`LINEAR_CHANNELS`] layers per page, `raa_imp_linear`): one
/// sampled-texture binding for the three, so the impostor forward layout stays within the
/// WebGPU default of 16 fragment sampled textures beside groups 0 and 1.
const FORMATS: [wgpu::TextureFormat; ATLAS_TEXTURES] = [
    wgpu::TextureFormat::Rgba8UnormSrgb,
    wgpu::TextureFormat::Rgba8Unorm,
];
const ATLAS_TEXTURES: usize = 2;
/// Channels 1..CHANNELS (normal, surface, emissive) of page p are layers 3p, 3p + 1, 3p + 2.
const LINEAR_CHANNELS: u32 = CHANNELS as u32 - 1;

/// Array layers per atlas page of atlas texture `texture`.
fn layers_per_page(texture: usize) -> u32 {
    if texture == 0 { 1 } else { LINEAR_CHANNELS }
}

/// The atlas texture and array layer of data channel `channel` of page `page`.
fn channel_slot(channel: usize, page: u32) -> (usize, u32) {
    if channel == 0 {
        (0, page)
    } else {
        (1, page * LINEAR_CHANNELS + channel as u32 - 1)
    }
}

/// One visible placement of a resident asset.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ImpostorPlacement {
    pub asset: u32,
    /// Object frame of the bake -> world.
    pub world: Mat4,
    pub cast_shadow: bool,
    /// The transform changed since the last frame: temporal history is rejected.
    pub moved: bool,
}

/// The resident facts of one asset.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ImpostorInfo {
    pub center: [f32; 3],
    pub radius: f32,
    pub views: u32,
    pub triangles: u32,
    pub occupancy: Occupancy,
    /// Blocks actually reserved in the atlas, and their bytes.
    pub resident_blocks: u64,
    pub resident_bytes: u64,
    /// Atlas block rows this asset needs alone on empty pages, shaped and as rectangles.
    pub shaped_rows: u32,
    pub rectangle_rows: u32,
}

/// What the batch of the last uploaded view holds and how often it was drawn since.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ImpostorDraws {
    pub instances: u32,
    pub shadow_instances: u32,
    /// Distinct assets in the batch.
    pub sources: u32,
    /// Native draw calls: camera prepass, camera forward, shadow caster layers.
    pub prepass: u32,
    pub forward: u32,
    pub shadow: u32,
    pub shadow_layers: u32,
}

/// The whole system.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ImpostorStats {
    pub assets: u32,
    pub atlas_pages: u32,
    pub atlas_bytes: u64,
    pub atlas_budget_bytes: u64,
    /// Cumulative creations of the atlas texture set and of the instance buffer.
    pub atlas_allocations: u32,
    pub instance_buffer_allocations: u32,
    pub resident_blocks: u64,
    pub rectangle_blocks: u64,
    pub covered_texels: u64,
    /// Sums over the assets of the block rows each needs alone on empty pages: the packed
    /// footprint of shaped packing against same-size rectangle packing.
    pub shaped_rows: u64,
    pub rectangle_rows: u64,
    pub draws: ImpostorDraws,
}

struct Resident {
    data_table: Vec<[f32; 4]>,
    placements: Vec<Placement>,
    info: ImpostorInfo,
}

struct Atlas {
    layers: u32,
    textures: [wgpu::Texture; ATLAS_TEXTURES],
}

struct Batch {
    bytes: Vec<u8>,
    uploaded: Vec<u8>,
    sources: Vec<u32>,
    /// World boxes of this and the previous batch's shadow casters.
    casters: Vec<Aabb>,
    previous_casters: Vec<Aabb>,
    buffer: Option<wgpu::Buffer>,
}

/// A pipeline by stage, sample count, variant flags and fixed-function state.
type CachedPipeline = (
    (ImpostorStage, u32, u32),
    PipelineSpec,
    wgpu::RenderPipeline,
);

pub(crate) struct ImpostorSystem {
    next_id: u32,
    budget: u64,
    packer: Packer,
    assets: BTreeMap<u32, Resident>,
    /// Table base of each asset in `table`.
    bases: BTreeMap<u32, u32>,
    atlas: Option<Atlas>,
    atlas_allocations: u32,
    instance_allocations: u32,
    layout: Option<wgpu::BindGroupLayout>,
    bind_group: Option<wgpu::BindGroup>,
    batch: Batch,
    draws: Cell<ImpostorDraws>,
    /// Boxes whose cached shadow pages are stale; drained by the virtual shadow map.
    shadow_changes: RefCell<Vec<Aabb>>,
    pipelines: RefCell<Vec<CachedPipeline>>,
}

impl Default for ImpostorSystem {
    fn default() -> Self {
        ImpostorSystem {
            next_id: 1,
            budget: DEFAULT_ATLAS_BUDGET,
            packer: Packer::default(),
            assets: BTreeMap::new(),
            bases: BTreeMap::new(),
            atlas: None,
            atlas_allocations: 0,
            instance_allocations: 0,
            layout: None,
            bind_group: None,
            batch: Batch {
                bytes: Vec::new(),
                uploaded: Vec::new(),
                sources: Vec::new(),
                casters: Vec::new(),
                previous_casters: Vec::new(),
                buffer: None,
            },
            shadow_changes: RefCell::new(Vec::new()),
            draws: Cell::default(),
            pipelines: RefCell::new(Vec::new()),
        }
    }
}

/// The group-2 (shadow: group 3) layout: 0 the albedo array, 1 the normal/surface/emissive
/// array, 4 their sampler and 5 the table (bindings 2 and 3 are unused).
pub(crate) fn atlas_layout_entries() -> Vec<wgpu::BindGroupLayoutEntry> {
    let all: [wgpu::BindGroupLayoutEntry; CHANNELS + 2] = std::array::from_fn(|binding| {
        let v = IMPOSTOR_ATLAS_VISIBILITY[binding];
        let mut visibility = wgpu::ShaderStages::NONE;
        if v.vertex {
            visibility |= wgpu::ShaderStages::VERTEX;
        }
        if v.fragment {
            visibility |= wgpu::ShaderStages::FRAGMENT;
        }
        let ty = match binding {
            0..CHANNELS => wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2Array,
                multisampled: false,
            },
            CHANNELS => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            _ => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        };
        wgpu::BindGroupLayoutEntry {
            binding: binding as u32,
            visibility,
            ty,
            count: None,
        }
    });
    all.into_iter()
        .filter(|entry| !matches!(entry.binding, 2 | 3))
        .collect()
}

/// The world box of the placed bounding sphere.
fn world_box(world: &Mat4, center: [f32; 3], radius: f32) -> Aabb {
    let local = Aabb {
        min: Vec3::from_array(center) - Vec3::new(radius, radius, radius),
        max: Vec3::from_array(center) + Vec3::new(radius, radius, radius),
    };
    local.transform(world)
}

fn atlas_textures(gpu: &GpuContext, pages: u32) -> [wgpu::Texture; ATLAS_TEXTURES] {
    std::array::from_fn(|texture| {
        gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("raa.lit.impostor.atlas"),
            size: wgpu::Extent3d {
                width: PAGE_TEXELS,
                height: PAGE_TEXELS,
                depth_or_array_layers: pages * layers_per_page(texture),
            },
            mip_level_count: ATLAS_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMATS[texture],
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    })
}

impl ImpostorSystem {
    pub(crate) fn clear_pipelines(&mut self) {
        self.pipelines.get_mut().clear();
    }

    pub(crate) fn set_budget(&mut self, bytes: u64) -> Result<(), RaaError> {
        let held = u64::from(self.atlas.as_ref().map_or(0, |a| a.layers)) * IMPOSTOR_PAGE_BYTES;
        if bytes < held {
            return Err(budget(format!(
                "the resident atlas already holds {held} bytes"
            )));
        }
        self.budget = bytes;
        Ok(())
    }

    fn max_pages(&self, gpu: &GpuContext) -> u32 {
        u32::try_from(self.budget / IMPOSTOR_PAGE_BYTES)
            .unwrap_or(u32::MAX)
            .min(gpu.device().limits().max_texture_array_layers / LINEAR_CHANNELS)
    }

    /// Makes `data` resident: all or nothing. `limit` bounds this asset's atlas bytes.
    pub(crate) fn publish(
        &mut self,
        gpu: &GpuContext,
        data: &ImpostorData,
        limit: u64,
    ) -> Result<u32, RaaError> {
        let grid =
            ViewGrid::new(data.grid).ok_or_else(|| invalid("the impostor has a bad grid"))?;
        let (indices, shapes) = data.shapes();
        if data.resident_bytes() > limit {
            return Err(budget(format!(
                "the impostor needs {} atlas bytes, its budget is {limit}",
                data.resident_bytes()
            )));
        }
        let (packer, placed) =
            place_asset(&self.packer, &shapes, self.max_pages(gpu)).ok_or_else(|| {
                budget(format!(
                    "the global impostor atlas budget of {} bytes is full",
                    self.budget
                ))
            })?;
        let resident_blocks: u64 = placed.iter().map(|p| u64::from(p.shape.blocks())).sum();
        if resident_blocks * BLOCK_BYTES > limit {
            return Err(budget("the impostor placement exceeds its budget"));
        }
        let alone = |shapes: &[Shape]| {
            Packer::default()
                .place(shapes, u32::MAX, true)
                .map_or(0, |p| packed_height(&p))
        };
        let rectangles: Vec<Shape> = shapes
            .iter()
            .map(|s| Shape::rectangle(s.width, s.height()))
            .collect();
        let info = ImpostorInfo {
            center: data.center,
            radius: data.radius,
            views: data.views.len() as u32,
            triangles: data.triangles.len() as u32,
            occupancy: data.occupancy(),
            resident_blocks,
            resident_bytes: resident_blocks * BLOCK_BYTES,
            shaped_rows: alone(&shapes),
            rectangle_rows: alone(&rectangles),
        };
        self.reserve_layers(gpu, packer.pages_in_use())?;
        self.packer = packer;
        let mut per_view: Vec<Option<Placement>> = vec![None; data.views.len()];
        for (&index, placement) in indices.iter().zip(&placed) {
            self.upload_view(gpu, data, index, placement);
            per_view[index] = Some(placement.clone());
        }
        let id = self.next_id;
        self.next_id = self.next_id.saturating_add(1);
        self.assets.insert(
            id,
            Resident {
                data_table: data.table(&grid, &per_view),
                placements: placed,
                info,
            },
        );
        self.rebuild_table(gpu);
        Ok(id)
    }

    fn reserve_layers(&mut self, gpu: &GpuContext, pages: u32) -> Result<(), RaaError> {
        let held = self.atlas.as_ref().map_or(0, |a| a.layers);
        if pages <= held {
            return Ok(());
        }
        gpu.ensure_live()?;
        let textures = atlas_textures(gpu, pages);
        self.atlas_allocations += 1;
        if let Some(old) = self.atlas.take() {
            let mut encoder = gpu.device().create_command_encoder(&Default::default());
            for (texture, (from, to)) in old.textures.iter().zip(&textures).enumerate() {
                for mip in 0..ATLAS_MIPS {
                    let at = |texture| wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: mip,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    };
                    encoder.copy_texture_to_texture(
                        at(from),
                        at(to),
                        wgpu::Extent3d {
                            width: PAGE_TEXELS >> mip,
                            height: PAGE_TEXELS >> mip,
                            depth_or_array_layers: old.layers * layers_per_page(texture),
                        },
                    );
                }
            }
            gpu.queue().submit([encoder.finish()]);
            for t in &old.textures {
                t.destroy();
            }
        }
        self.atlas = Some(Atlas {
            layers: pages,
            textures,
        });
        Ok(())
    }

    /// Writes only the blocks the view owns, at every mip.
    fn upload_view(
        &self,
        gpu: &GpuContext,
        data: &ImpostorData,
        index: usize,
        placement: &Placement,
    ) {
        let Some(atlas) = &self.atlas else { return };
        for mip in 0..ATLAS_MIPS {
            let (w, h, channels) = view_mip(&data.views[index], mip);
            let block = (ATLAS_BLOCK >> mip) as usize;
            for (channel, image) in channels.iter().enumerate() {
                let (texture, layer) = channel_slot(channel, placement.page);
                let texture = &atlas.textures[texture];
                let (ow, _, oriented) = orient_image(image, w, h, placement.orientation);
                for (row, &(start, len)) in placement.shape.rows.iter().enumerate() {
                    if len == 0 {
                        continue;
                    }
                    let (start, len) = (start as usize, len as usize);
                    let from = (row * block * ow + start * block) * 4;
                    let to = from + ((block - 1) * ow + len * block) * 4;
                    gpu.queue().write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture,
                            mip_level: mip,
                            origin: wgpu::Origin3d {
                                x: ((placement.x as usize + start) * block) as u32,
                                y: ((placement.y as usize + row) * block) as u32,
                                z: layer,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        &oriented[from..to],
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some((ow * 4) as u32),
                            rows_per_image: Some(block as u32),
                        },
                        wgpu::Extent3d {
                            width: (len * block) as u32,
                            height: block as u32,
                            depth_or_array_layers: 1,
                        },
                    );
                }
            }
        }
    }

    pub(crate) fn release(&mut self, gpu: &GpuContext, id: u32) -> bool {
        let Some(resident) = self.assets.remove(&id) else {
            return false;
        };
        self.packer.free(&resident.placements);
        if self.assets.is_empty() {
            if let Some(atlas) = self.atlas.take() {
                for t in &atlas.textures {
                    t.destroy();
                }
            }
            self.batch.buffer = None;
        }
        self.rebuild_table(gpu);
        true
    }

    /// Concatenates the asset tables and binds them; the batch is emptied because its
    /// table bases may have moved.
    fn rebuild_table(&mut self, gpu: &GpuContext) {
        self.batch.bytes.clear();
        self.batch.uploaded.clear();
        self.batch.sources.clear();
        self.draws.set(ImpostorDraws::default());
        self.bases.clear();
        self.bind_group = None;
        if self.assets.is_empty() {
            return;
        }
        let mut bytes = Vec::new();
        for (&id, resident) in &self.assets {
            self.bases.insert(id, (bytes.len() / 16) as u32);
            for v in resident.data_table.iter().flatten() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let table = gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("raa.lit.impostor.table"),
            size: bytes.len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue().write_buffer(&table, 0, &bytes);
        let layout = self.layout.get_or_insert_with(|| {
            gpu.device()
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("raa.lit.impostor.layout"),
                    entries: &atlas_layout_entries(),
                })
        });
        let Some(atlas) = &self.atlas else { return };
        let views = std::array::from_fn::<_, ATLAS_TEXTURES, _>(|i| {
            atlas.textures[i].create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            })
        });
        let sampler = gpu.device().create_sampler(&wgpu::SamplerDescriptor {
            label: Some("raa.lit.impostor.sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let mut entries: Vec<wgpu::BindGroupEntry<'_>> = views
            .iter()
            .enumerate()
            .map(|(i, view)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: wgpu::BindingResource::TextureView(view),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 4,
            resource: wgpu::BindingResource::Sampler(&sampler),
        });
        entries.push(wgpu::BindGroupEntry {
            binding: 5,
            resource: table.as_entire_binding(),
        });
        self.bind_group = Some(gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa.lit.impostor.atlas"),
            layout,
            entries: &entries,
        }));
    }

    /// Installs the placements of the view about to be recorded and resets the draw
    /// counters. Placements of unknown assets are skipped. Shadow casters lead, so both
    /// the camera and the shadow batch are one contiguous instance range.
    pub(crate) fn set_placements(&mut self, gpu: &GpuContext, placements: &[ImpostorPlacement]) {
        let batch = &mut self.batch;
        batch.bytes.clear();
        batch.sources.clear();
        std::mem::swap(&mut batch.casters, &mut batch.previous_casters);
        batch.casters.clear();
        let mut draws = ImpostorDraws::default();
        for casters in [true, false] {
            for p in placements.iter().filter(|p| p.cast_shadow == casters) {
                let Some(&base) = self.bases.get(&p.asset) else {
                    continue;
                };
                batch.sources.push(p.asset);
                if casters {
                    let Some(info) = self.assets.get(&p.asset).map(|r| r.info) else {
                        continue;
                    };
                    batch
                        .casters
                        .push(world_box(&p.world, info.center, info.radius));
                }
                let m = p.world.to_cols_array();
                for row in 0..3 {
                    for column in 0..4 {
                        batch
                            .bytes
                            .extend_from_slice(&m[column * 4 + row].to_le_bytes());
                    }
                }
                for word in [base, u32::from(p.moved), 0, 0] {
                    batch.bytes.extend_from_slice(&word.to_le_bytes());
                }
                draws.instances += 1;
                draws.shadow_instances += u32::from(casters);
            }
        }
        batch.sources.sort_unstable();
        batch.sources.dedup();
        draws.sources = batch.sources.len() as u32;
        self.draws.set(draws);
        if batch.casters != batch.previous_casters {
            let mut changes = self.shadow_changes.borrow_mut();
            let (old, new) = (&batch.previous_casters, &batch.casters);
            for (a, b) in [(old, new), (new, old)] {
                changes.extend(
                    a.iter()
                        .enumerate()
                        .filter(|(i, x)| b.get(*i) != Some(x))
                        .map(|(_, x)| *x),
                );
            }
            // Without a consumer the list stays bounded as one union box.
            if changes.len() > 64 {
                let all = changes.iter().fold(Aabb::EMPTY, |u, b| u.union(b));
                changes.clear();
                changes.push(all);
            }
        }
        if batch.bytes == batch.uploaded || batch.bytes.is_empty() {
            return;
        }
        let size = batch.bytes.len() as u64;
        if batch.buffer.as_ref().is_none_or(|b| b.size() < size) {
            self.instance_allocations += 1;
            batch.buffer = Some(gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("raa.lit.impostor.instances"),
                size: size.next_power_of_two().max(16 * INSTANCE_BYTES as u64),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &batch.buffer {
            gpu.queue().write_buffer(buffer, 0, &batch.bytes);
            batch.uploaded.clone_from(&batch.bytes);
        }
    }

    /// Moves the stale caster boxes since the last call into `out`.
    pub(crate) fn drain_shadow_changes(&self, out: &mut Vec<Aabb>) {
        out.append(&mut self.shadow_changes.borrow_mut());
    }

    /// The instances a `stage` draw covers; 0 means no draw.
    pub(crate) fn instance_count(&self, stage: ImpostorStage) -> u32 {
        if self.bind_group.is_none() {
            return 0;
        }
        let draws = self.draws.get();
        match stage {
            ImpostorStage::Shadow => draws.shadow_instances,
            _ => draws.instances,
        }
    }

    pub(crate) fn count_shadow_layer(&self) {
        let mut draws = self.draws.get();
        draws.shadow_layers += 1;
        self.draws.set(draws);
    }

    /// Records the one instanced draw of `stage`. The caller has bound group 0 and the
    /// stage's other groups; this sets the pipeline, the atlas group and vertex slot 0.
    pub(crate) fn record(
        &self,
        gpu: &GpuContext,
        pass: &mut wgpu::RenderPass<'_>,
        variant: (ImpostorStage, u32, u32),
        spec: &PipelineSpec,
        shared: PipelineParts<'_>,
    ) -> Result<(), RaaError> {
        let stage = variant.0;
        let count = self.instance_count(stage);
        let (Some(bind_group), Some(layout), Some(instances)) =
            (&self.bind_group, &self.layout, &self.batch.buffer)
        else {
            return Ok(());
        };
        if count == 0 {
            return Ok(());
        }
        let cached = self
            .pipelines
            .borrow()
            .iter()
            .find(|(v, p, _)| *v == variant && p == spec)
            .map(|(.., pipeline)| pipeline.clone());
        let pipeline = match cached {
            Some(p) => p,
            None => {
                let p = build_pipeline(gpu, variant, spec, layout, shared)?;
                self.pipelines
                    .borrow_mut()
                    .push((variant, spec.clone(), p.clone()));
                p
            }
        };
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(stage.atlas_group(), bind_group, &[]);
        pass.set_vertex_buffer(0, instances.slice(..));
        pass.draw(0..6, 0..count);
        let mut draws = self.draws.get();
        match stage {
            ImpostorStage::Prepass => draws.prepass += 1,
            ImpostorStage::Forward => draws.forward += 1,
            ImpostorStage::Shadow => draws.shadow += 1,
        }
        self.draws.set(draws);
        Ok(())
    }

    pub(crate) fn info(&self, id: u32) -> Option<ImpostorInfo> {
        self.assets.get(&id).map(|r| r.info)
    }

    pub(crate) fn stats(&self) -> ImpostorStats {
        let pages = self.atlas.as_ref().map_or(0, |a| a.layers);
        let mut stats = ImpostorStats {
            assets: self.assets.len() as u32,
            atlas_pages: pages,
            atlas_bytes: u64::from(pages) * IMPOSTOR_PAGE_BYTES,
            atlas_budget_bytes: self.budget,
            atlas_allocations: self.atlas_allocations,
            instance_buffer_allocations: self.instance_allocations,
            draws: self.draws.get(),
            ..ImpostorStats::default()
        };
        for r in self.assets.values() {
            stats.resident_blocks += r.info.resident_blocks;
            stats.rectangle_blocks += r.info.occupancy.rectangle_blocks;
            stats.covered_texels += r.info.occupancy.covered_texels;
            stats.shaped_rows += u64::from(r.info.shaped_rows);
            stats.rectangle_rows += u64::from(r.info.rectangle_rows);
        }
        stats
    }
}

/// The renderer state an impostor pipeline is composed and laid out with.
#[derive(Copy, Clone)]
pub(crate) struct PipelineParts<'a> {
    pub composer: &'a Composer,
    pub fns: &'a MaterialFnRegistry,
    pub frame_layout: &'a wgpu::BindGroupLayout,
    /// Prepass and forward: the opaque lighting layout (fewer sampled textures).
    pub lighting_layout: &'a wgpu::BindGroupLayout,
}

/// The stable pipeline (and shader module) labels external capture tools match on: each
/// starts with `octahedral.impostor` and ends with the stage.
fn pipeline_label(stage: ImpostorStage, flags: u32) -> &'static str {
    match stage {
        ImpostorStage::Prepass => "octahedral.impostor.prepass",
        ImpostorStage::Shadow => "octahedral.impostor.shadow",
        ImpostorStage::Forward if flags & VARIANT_FLAG_FORWARD_LAYERS != 0 => {
            "octahedral.impostor.layers.forward"
        }
        ImpostorStage::Forward => "octahedral.impostor.forward",
    }
}

fn build_pipeline(
    gpu: &GpuContext,
    (stage, msaa, flags): (ImpostorStage, u32, u32),
    spec: &PipelineSpec,
    atlas: &wgpu::BindGroupLayout,
    parts: PipelineParts<'_>,
) -> Result<wgpu::RenderPipeline, RaaError> {
    let shader_error = |e: raa_shader::ShaderError| RaaError::FrameGraph {
        code: e.code,
        message: e.message,
    };
    let wgsl = parts
        .composer
        .compose_impostor(parts.fns, stage, msaa, flags)
        .map_err(shader_error)?;
    Composer::validate(&wgsl).map_err(shader_error)?;
    let label = pipeline_label(stage, flags);
    let device = gpu.device();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    });
    let groups = match stage {
        ImpostorStage::Shadow => vec![
            Some(parts.frame_layout),
            None,
            spec.extra_layout.as_ref(),
            Some(atlas),
        ],
        _ => vec![
            Some(parts.frame_layout),
            Some(parts.lighting_layout),
            Some(atlas),
        ],
    };
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("raa.lit.impostor.pipeline_layout"),
        bind_group_layouts: &groups,
        immediate_size: 0,
    });
    const ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Uint32x4
    ];
    let buffers = [Some(wgpu::VertexBufferLayout {
        array_stride: INSTANCE_BYTES as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ATTRIBUTES,
    })];
    Ok(
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &buffers,
            },
            // The two triangles turn with the viewer: no culling.
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: spec.depth.clone(),
            multisample: wgpu::MultisampleState {
                count: msaa,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &spec.color_targets,
            }),
            multiview_mask: None,
            cache: None,
        }),
    )
}
