//! Optional editor overlays. No textures, buffers, uploads or commands while inactive.
//!
//! The `editor` entry draws after tone mapping onto the display colour target, at its extent:
//! with or without a render graph (where `output.display` composites it, raa-graph
//! `DISPLAY_OVERLAY_ENTRIES`), at any scene render scale. The scene depth is read at the scene
//! scale and the geometry is projected without the temporal jitter.
use crate::handle::LitShared;
use crate::{DrawClass, LitHandle, LitMeshId};
use raa_core::{MaterialId, MeshId, RaaError};
use raa_pipeline::{FeaturePass, RecordCtx};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WireframeMode {
    #[default]
    Off,
    Overlay,
    Only,
}

#[derive(Default)]
pub(crate) struct EditorState {
    pub global: WireframeMode,
    pub wire: HashMap<u32, WireframeMode>,
    pub outlines: HashMap<u32, [f32; 3]>,
}
impl EditorState {
    fn active(&self) -> bool {
        self.global != WireframeMode::Off
            || self.wire.values().any(|m| *m != WireframeMode::Off)
            || !self.outlines.is_empty()
    }
    fn mode(&self, tag: u32) -> WireframeMode {
        self.wire.get(&tag).copied().unwrap_or(self.global)
    }
}
/// The persistent record of camera id `i`: the id stream holds stable scene slots.
fn record(s: &LitShared, i: u32) -> Option<&[u8]> {
    let at = i as usize * 4;
    let slot = u32::from_le_bytes(s.select.id_bytes().get(at..at + 4)?.try_into().ok()?);
    s.store.record(slot)
}

fn tag(s: &LitShared, i: u32) -> u32 {
    record(s, i)
        .and_then(|r| r.get(116..120))
        .and_then(|b| b.try_into().ok())
        .map(u32::from_le_bytes)
        .unwrap_or(0)
}
impl LitHandle {
    /// Global default; an instance override wins.
    ///
    /// The skin overlay requests are rebuilt only when the call changes something: a host that
    /// clears every removed instance (raa-js `remove_node` clears each stale group) rebuilt them
    /// once per instance and per removal, seconds per Stop of a level Play that kept growing.
    pub fn set_wireframe(&self, mode: WireframeMode, instance: Option<u32>) {
        let mut s = self.shared.borrow_mut();
        let changed = if let Some(tag) = instance {
            s.editor.wire.insert(tag, mode) != Some(mode)
        } else {
            std::mem::replace(&mut s.editor.global, mode) != mode
        };
        if changed {
            s.sync_skin_overlays();
        }
    }
    /// Removes the instance wireframe override, restoring the global default.
    pub fn clear_wireframe(&self, instance: u32) {
        let mut s = self.shared.borrow_mut();
        if s.editor.wire.remove(&instance).is_some() {
            s.sync_skin_overlays();
        }
    }
    /// Outline colour is display sRGB. None disables this instance's outline.
    pub fn set_outline(&self, instance: u32, color: Option<[f32; 3]>) {
        let mut s = self.shared.borrow_mut();
        // The skin overlay requests hold the outlined tags only (not their colours).
        let changed = if let Some(color) = color {
            s.editor.outlines.insert(instance, color).is_none()
        } else {
            s.editor.outlines.remove(&instance).is_some()
        };
        if changed {
            s.sync_skin_overlays();
        }
    }
    /// Draws surface instances, respecting editor edges-only overrides.
    /// Contributors drawing mesh surfaces should use this instead of draw_indexed.
    pub fn draw_surface_instances(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        indices: std::ops::Range<u32>,
        instances: std::ops::Range<u32>,
    ) {
        let only = self.surface_edges_only();
        self.draw_surface_instances_with(pass, indices, instances, only);
    }

    /// Whether any instance (or the global default) is in edges-only wireframe mode: read
    /// once per draw loop for [`draw_surface_instances_with`](Self::draw_surface_instances_with).
    pub(crate) fn surface_edges_only(&self) -> bool {
        let s = self.shared.borrow();
        s.editor.global == WireframeMode::Only
            || s.editor.wire.values().any(|m| *m == WireframeMode::Only)
    }

    /// [`draw_surface_instances`](Self::draw_surface_instances) with the edges-only test
    /// already taken (`only` from [`surface_edges_only`](Self::surface_edges_only)).
    pub(crate) fn draw_surface_instances_with(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        indices: std::ops::Range<u32>,
        instances: std::ops::Range<u32>,
        only: bool,
    ) {
        if !only {
            pass.draw_indexed(indices, 0, instances);
            return;
        }
        let s = self.shared.borrow();
        for i in instances {
            if s.editor.mode(tag(&s, i)) != WireframeMode::Only {
                pass.draw_indexed(indices.clone(), 0, i..i + 1);
            }
        }
    }

    pub(crate) fn editor_active(&self) -> bool {
        self.shared.borrow().editor.active()
    }
    /// Replaces optional polygon edges after the caller validates all vertex indices.
    pub fn set_mesh_edges(&self, mesh: LitMeshId, m: &crate::AttributedMesh, edges: &[u32]) {
        self.shared
            .borrow_mut()
            .meshes
            .set_edges(mesh, crate::meshes::edge_bytes(m, edges));
    }
}

pub(crate) struct EditorPass {
    lit: LitHandle,
    resources: Option<Resources>,
    bytes: Vec<u8>,
    /// The 128 B instance records of the camera ids, in id order, then those of
    /// `virtual_members`.
    records: Vec<u8>,
    record_buffer: Option<wgpu::Buffer>,
    /// The virtualized members of this frame that are outlined or have a wireframe, drawn
    /// after the camera ids: the virtualized set leaves them out of the camera draw lists, so
    /// neither the selection's mask nor the wire overlay would ever see them.
    virtual_members: Vec<VirtualMember>,
}
/// A virtualized (raa-vg) member drawn by the editor overlays from the frame's item snapshot.
#[derive(Clone, Copy)]
struct VirtualMember {
    mesh: MeshId,
    material: MaterialId,
    mode: WireframeMode,
    outlined: bool,
}
/// The overlay resources. The mask and every overlay draw use the display extent (the colour
/// target, after the upscale and tone mapping) so that outlines and edges stay sharp when the
/// scene renders at a reduced scale; the scene depth is read at `scene` / `display`.
struct Resources {
    size: (u32, u32),
    display: (u32, u32),
    depth: wgpu::Texture,
    format: wgpu::TextureFormat,
    settings: wgpu::Buffer,
    /// `View { display: vec2, scene: vec2 }` of editor.wgsl (group 1, binding 2).
    view: wgpu::Buffer,
    capacity: u64,
    mask: wgpu::TextureView,
    group: wgpu::BindGroup,
    mask_group: wgpu::BindGroup,
    wire: wgpu::RenderPipeline,
    wire_posed: wgpu::RenderPipeline,
    silhouette: wgpu::RenderPipeline,
    silhouette_double: wgpu::RenderPipeline,
    only: wgpu::RenderPipeline,
    only_double: wgpu::RenderPipeline,
    outline: wgpu::RenderPipeline,
}
impl EditorPass {
    pub(crate) fn new(lit: LitHandle) -> Self {
        Self {
            lit,
            resources: None,
            bytes: Vec::new(),
            records: Vec::new(),
            record_buffer: None,
            virtual_members: Vec::new(),
        }
    }
}
const INSTANCE: [wgpu::VertexAttribute; 4] =
    wgpu::vertex_attr_array![2=>Float32x4,3=>Float32x4,4=>Float32x4,5=>Float32x4];
const SETTINGS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![6=>Float32x4,7=>Float32x4];
const SEGMENT: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0=>Float32x3,1=>Float32x3];
/// A posed edge record holds two S1 vertices: the second starts at byte 24.
const POSED_SEGMENT: [wgpu::VertexAttribute; 2] = [
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 0,
        shader_location: 0,
    },
    wgpu::VertexAttribute {
        format: wgpu::VertexFormat::Float32x3,
        offset: 24,
        shader_location: 1,
    },
];
const POSITION: [wgpu::VertexAttribute; 1] = wgpu::vertex_attr_array![0=>Float32x3];
fn instance(stride: u64) -> Option<wgpu::VertexBufferLayout<'static>> {
    Some(wgpu::VertexBufferLayout {
        array_stride: stride,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &INSTANCE,
    })
}
fn settings_layout(stride: u64) -> Option<wgpu::VertexBufferLayout<'static>> {
    Some(wgpu::VertexBufferLayout {
        array_stride: stride,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &SETTINGS,
    })
}
/// The display extent of the colour target the overlays draw onto.
fn display_size(ctx: &RecordCtx<'_>) -> (u32, u32) {
    let size = ctx.backbuffer.texture().size();
    (size.width.max(1), size.height.max(1))
}
impl Resources {
    fn new(ctx: &RecordCtx<'_>, lit: &LitHandle, capacity: u64) -> Self {
        let d = ctx.gpu.device();
        let display = display_size(ctx);
        let view = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raa.editor.view"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let settings = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raa.editor.settings"),
            size: capacity,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mask = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("raa.editor.mask"),
                size: wgpu::Extent3d {
                    width: display.0,
                    height: display.1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("raa.editor.textures"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa.editor.textures"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(ctx.targets.depth()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&mask),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: view.as_entire_binding(),
                },
            ],
        });
        let mask_group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raa.editor.mask-depth"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(ctx.targets.depth()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(ctx.targets.normal()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: view.as_entire_binding(),
                },
            ],
        });
        let frame_layout = lit.frame_layout();
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("raa.editor"),
            bind_group_layouts: &[Some(&frame_layout), Some(&layout)],
            immediate_size: 0,
        });
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raa.editor"),
            source: wgpu::ShaderSource::Wgsl(include_str!("wgsl/editor.wgsl").into()),
        });
        let build = |vertex,
                     fragment,
                     buffers: &[Option<wgpu::VertexBufferLayout<'_>>],
                     format,
                     blend,
                     cull| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fragment),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vertex),
                    compilation_options: Default::default(),
                    buffers,
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode: cull,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fragment),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let wire_buffers = |stride, attributes| {
            [
                Some(wgpu::VertexBufferLayout {
                    array_stride: stride,
                    step_mode: wgpu::VertexStepMode::Instance,
                    attributes,
                }),
                instance(0),
                settings_layout(0),
            ]
        };
        let wire = build(
            "vs_wire",
            "fs_wire",
            &wire_buffers(24, &SEGMENT),
            ctx.backbuffer_format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            None,
        );
        let wire_posed = build(
            "vs_wire",
            "fs_wire",
            &wire_buffers(crate::SKINNED_EDGE_STRIDE, &POSED_SEGMENT),
            ctx.backbuffer_format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            None,
        );
        let silhouette = build(
            "vs_mask",
            "fs_mask",
            &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: 24,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &POSITION,
                }),
                instance(128),
                settings_layout(32),
            ],
            wgpu::TextureFormat::Rgba8Unorm,
            None,
            Some(wgpu::Face::Back),
        );
        let silhouette_double = build(
            "vs_mask",
            "fs_mask",
            &[
                Some(wgpu::VertexBufferLayout {
                    array_stride: 24,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &POSITION,
                }),
                instance(128),
                settings_layout(32),
            ],
            wgpu::TextureFormat::Rgba8Unorm,
            None,
            None,
        );
        let only_buffers = [
            Some(wgpu::VertexBufferLayout {
                array_stride: 24,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &POSITION,
            }),
            instance(128),
            settings_layout(32),
        ];
        let only = build(
            "vs_only",
            "fs_only",
            &only_buffers,
            ctx.backbuffer_format,
            None,
            Some(wgpu::Face::Back),
        );
        let only_double = build(
            "vs_only",
            "fs_only",
            &only_buffers,
            ctx.backbuffer_format,
            None,
            None,
        );
        let outline = build(
            "vs_full",
            "fs_outline",
            &[],
            ctx.backbuffer_format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
            None,
        );
        Self {
            size: ctx.size,
            display,
            depth: ctx.targets.depth_texture().clone(),
            format: ctx.backbuffer_format,
            settings,
            view,
            capacity,
            mask,
            group,
            mask_group,
            wire,
            wire_posed,
            silhouette,
            silhouette_double,
            only,
            only_double,
            outline,
        }
    }
}
/// editor.wgsl `View`: the display extent, then the scene-grid scale per axis.
fn view_bytes(display: (u32, u32), scene: (u32, u32)) -> [u8; 16] {
    let (w, h) = (display.0.max(1) as f32, display.1.max(1) as f32);
    let mut out = [0u8; 16];
    for (chunk, f) in out
        .chunks_exact_mut(4)
        .zip([w, h, scene.0 as f32 / w, scene.1 as f32 / h])
    {
        chunk.copy_from_slice(&f.to_le_bytes());
    }
    out
}
/// The wireframe mode as the overlay settings record carries it.
fn wire_value(mode: WireframeMode) -> f32 {
    match mode {
        WireframeMode::Off => 0.0,
        WireframeMode::Overlay => 1.0,
        WireframeMode::Only => 2.0,
    }
}
fn attachment(
    view: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> Option<wgpu::RenderPassColorAttachment<'_>> {
    Some(wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target: None,
        ops: wgpu::Operations {
            load,
            store: wgpu::StoreOp::Store,
        },
    })
}
impl FeaturePass for EditorPass {
    fn name(&self) -> &str {
        "editor"
    }
    fn order(&self) -> u32 {
        210
    }
    fn output_overlay(&self) -> bool {
        true
    }
    fn record(&mut self, ctx: &mut RecordCtx<'_>) -> Result<(), RaaError> {
        if !self.lit.editor_active() {
            return Ok(());
        }
        let mut s = self.lit.shared.borrow_mut();
        let wire = s.editor.global != WireframeMode::Off
            || s.editor.wire.values().any(|m| *m != WireframeMode::Off);
        let outlined = !s.editor.outlines.is_empty();
        if wire {
            s.meshes.prepare_edges(ctx.gpu);
        }
        self.bytes.clear();
        self.records.clear();
        for i in 0..s.select.camera_count() {
            let tag = tag(&s, i);
            self.records
                .extend_from_slice(record(&s, i).unwrap_or(&[0u8; 128]));
            let mode = wire_value(s.editor.mode(tag));
            let color = s.editor.outlines.get(&tag);
            let c = color.copied().unwrap_or([0.0; 3]);
            let background = ctx.lighting.env().background;
            for f in [
                background[0],
                background[1],
                background[2],
                mode,
                c[0],
                c[1],
                c[2],
                if color.is_some() { 1.0 } else { 0.0 },
            ] {
                self.bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        // A virtualized member is drawn by raa-vg, not by the camera draw lists, so its outline
        // mask and its wireframe are drawn from the frame's item snapshot: its persistent record
        // and settings follow the camera ids, at instance index `camera_count + k`.
        self.virtual_members.clear();
        if outlined || wire {
            let background = ctx.lighting.env().background;
            for (index, item) in s.items.items.iter().enumerate() {
                let Some(&slot) = s.item_slots.get(index) else {
                    continue;
                };
                if !crate::virtual_set::slot_member(&s.virtual_bits, slot as usize)
                    || s.lods.is_level(item.mesh)
                {
                    continue;
                }
                let tag = s.item_tags.get(index).copied().unwrap_or(0);
                let color = s.editor.outlines.get(&tag).copied();
                let mode = s.editor.mode(tag);
                if color.is_none() && mode == WireframeMode::Off {
                    continue;
                }
                let Some(record) = s.store.record(slot) else {
                    continue;
                };
                self.records.extend_from_slice(record);
                let c = color.unwrap_or([0.0; 3]);
                for f in [
                    background[0],
                    background[1],
                    background[2],
                    wire_value(mode),
                    c[0],
                    c[1],
                    c[2],
                    if color.is_some() { 1.0 } else { 0.0 },
                ] {
                    self.bytes.extend_from_slice(&f.to_le_bytes());
                }
                self.virtual_members.push(VirtualMember {
                    mesh: item.mesh,
                    material: item.material,
                    mode,
                    outlined: color.is_some(),
                });
            }
        }
        drop(s);
        let needed = (self.records.len() as u64).max(128);
        if self
            .record_buffer
            .as_ref()
            .is_none_or(|b| b.size() < needed)
        {
            let mut size = self
                .record_buffer
                .as_ref()
                .map_or(128, |b| b.size().max(128));
            while size < needed {
                size = size.saturating_mul(2);
            }
            self.record_buffer = Some(ctx.gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some("raa.editor.instances"),
                size,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let records = self.record_buffer.clone();
        if let Some(buffer) = &records
            && !self.records.is_empty()
        {
            ctx.gpu.queue().write_buffer(buffer, 0, &self.records);
        }
        let capacity = (self.bytes.len() as u64).max(32).next_power_of_two();
        // The bind groups hold the scene depth: split views swap the targets between views.
        let display = display_size(ctx);
        if self.resources.as_ref().is_none_or(|r| {
            r.size != ctx.size
                || r.display != display
                || r.depth != *ctx.targets.depth_texture()
                || r.format != ctx.backbuffer_format
                || r.capacity < capacity
        }) {
            self.resources = Some(Resources::new(ctx, &self.lit, capacity));
        }
        let Some(r) = &self.resources else {
            return Ok(());
        };
        if !self.bytes.is_empty() {
            ctx.gpu.queue().write_buffer(&r.settings, 0, &self.bytes);
        }
        ctx.gpu
            .queue()
            .write_buffer(&r.view, 0, &view_bytes(display, ctx.size));
        let frame = self.lit.frame_bind_group();
        let s = self.lit.shared.borrow();
        if outlined {
            // Mask must not bind itself as a sampled resource while being an attachment.
            let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("raa.editor.mask"),
                color_attachments: &[attachment(
                    &r.mask,
                    wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                )],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&r.silhouette);
            pass.set_bind_group(0, &frame, &[]);
            pass.set_bind_group(1, &r.mask_group, &[]);
            if let Some(buffer) = &records {
                pass.set_vertex_buffer(1, buffer.slice(..));
            }
            pass.set_vertex_buffer(2, r.settings.slice(..));
            for class in [DrawClass::Opaque, DrawClass::Fur, DrawClass::Transparent] {
                for draw in s.select.draws(class) {
                    let double_sided = s
                        .materials
                        .get(draw.material)
                        .is_some_and(|m| m.flags & crate::FLAG_DOUBLE_SIDED != 0);
                    pass.set_pipeline(if double_sided {
                        &r.silhouette_double
                    } else {
                        &r.silhouette
                    });
                    let source_mesh = s.select.mesh_binding(draw.mesh).0;
                    let (mesh, first, count) = s.meshes.resolve(source_mesh)?;
                    pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
                    for i in draw.first_instance..draw.first_instance + draw.instance_count {
                        let tag = tag(&s, i);
                        if s.editor.outlines.contains_key(&tag) {
                            // Selected instances write their own posed mesh view.
                            let geometry = crate::skin_editor::OverlayGeometry::select(
                                &s.skin_source,
                                tag,
                                &mesh.stream0,
                                mesh.edges.as_ref(),
                            );
                            pass.set_vertex_buffer(0, geometry.stream0.slice(..));
                            pass.draw_indexed(first..first + count, 0, i..i + 1);
                        }
                    }
                }
            }
            // Virtualized members are rigid (never skinned), so their rest stream is drawn.
            let base = s.select.camera_count();
            for (k, member) in self.virtual_members.iter().enumerate() {
                if !member.outlined {
                    continue;
                }
                let (source_mesh, material) = (member.mesh, member.material);
                let Ok((mesh, first, count)) = s.meshes.resolve(source_mesh) else {
                    continue;
                };
                let double_sided = s
                    .materials
                    .get(material)
                    .is_some_and(|m| m.flags & crate::FLAG_DOUBLE_SIDED != 0);
                pass.set_pipeline(if double_sided {
                    &r.silhouette_double
                } else {
                    &r.silhouette
                });
                pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
                pass.set_vertex_buffer(0, mesh.stream0.slice(..));
                let i = base + k as u32;
                pass.draw_indexed(first..first + count, 0, i..i + 1);
            }
        }
        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raa.editor.overlay"),
            color_attachments: &[attachment(ctx.backbuffer, wgpu::LoadOp::Load)],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, &frame, &[]);
        pass.set_bind_group(1, &r.group, &[]);
        if wire {
            if let Some(buffer) = &records {
                pass.set_vertex_buffer(1, buffer.slice(..));
            }
            pass.set_vertex_buffer(2, r.settings.slice(..));
            for class in [DrawClass::Opaque, DrawClass::Fur, DrawClass::Transparent] {
                for draw in s.select.draws(class) {
                    let double_sided = s
                        .materials
                        .get(draw.material)
                        .is_some_and(|m| m.flags & crate::FLAG_DOUBLE_SIDED != 0);
                    pass.set_pipeline(if double_sided {
                        &r.only_double
                    } else {
                        &r.only
                    });
                    let source_mesh = s.select.mesh_binding(draw.mesh).0;
                    let (mesh, first, count) = s.meshes.resolve(source_mesh)?;
                    pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
                    for i in draw.first_instance..draw.first_instance + draw.instance_count {
                        let tag = tag(&s, i);
                        if s.editor.mode(tag) == WireframeMode::Only {
                            // The flat fill must cover the same silhouette as the posed edges.
                            let geometry = crate::skin_editor::OverlayGeometry::select(
                                &s.skin_source,
                                tag,
                                &mesh.stream0,
                                mesh.edges.as_ref(),
                            );
                            pass.set_vertex_buffer(0, geometry.stream0.slice(..));
                            pass.draw_indexed(first..first + count, 0, i..i + 1);
                        }
                    }
                }
            }
            for class in [DrawClass::Opaque, DrawClass::Fur, DrawClass::Transparent] {
                for draw in s.select.draws(class) {
                    let source_mesh = s.select.mesh_binding(draw.mesh).0;
                    let Some(record) = s.meshes.submesh(source_mesh) else {
                        continue;
                    };
                    if s.meshes.submesh_ids(record.lit).and_then(|ids| ids.first())
                        != Some(&source_mesh)
                    {
                        continue;
                    }
                    let (mesh, _, _) = s.meshes.resolve(source_mesh)?;
                    for i in draw.first_instance..draw.first_instance + draw.instance_count {
                        let tag = tag(&s, i);
                        if s.editor.mode(tag) == WireframeMode::Off {
                            continue;
                        }
                        // Each instance expands its own rest or posed edge segments.
                        let geometry = crate::skin_editor::OverlayGeometry::select(
                            &s.skin_source,
                            tag,
                            &mesh.stream0,
                            mesh.edges.as_ref(),
                        );
                        let Some(edges) = &geometry.edges else {
                            continue;
                        };
                        pass.set_pipeline(if geometry.edge_stride == crate::SKINNED_EDGE_STRIDE {
                            &r.wire_posed
                        } else {
                            &r.wire
                        });
                        pass.set_vertex_buffer(0, edges.slice(..));
                        // Repeat the world/settings record for all segments of this instance.
                        let start = i as u64 * 128;
                        if let Some(buffer) = &records {
                            pass.set_vertex_buffer(1, buffer.slice(start..start + 128));
                        }
                        pass.set_vertex_buffer(
                            2,
                            r.settings.slice(i as u64 * 32..i as u64 * 32 + 32),
                        );
                        // Instance streams 1/2 have a zero stride in the wire pipeline.
                        pass.draw(0..6, 0..geometry.edge_count());
                    }
                }
            }
            // Virtualized members are rigid (never skinned): their rest stream and rest edges.
            let base = s.select.camera_count();
            for (k, member) in self.virtual_members.iter().enumerate() {
                if member.mode == WireframeMode::Off {
                    continue;
                }
                let i = base + k as u32;
                if member.mode == WireframeMode::Only {
                    let Ok((mesh, first, count)) = s.meshes.resolve(member.mesh) else {
                        continue;
                    };
                    let double_sided = s
                        .materials
                        .get(member.material)
                        .is_some_and(|m| m.flags & crate::FLAG_DOUBLE_SIDED != 0);
                    pass.set_pipeline(if double_sided {
                        &r.only_double
                    } else {
                        &r.only
                    });
                    if let Some(buffer) = &records {
                        pass.set_vertex_buffer(1, buffer.slice(..));
                    }
                    pass.set_vertex_buffer(2, r.settings.slice(..));
                    pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
                    pass.set_vertex_buffer(0, mesh.stream0.slice(..));
                    pass.draw_indexed(first..first + count, 0, i..i + 1);
                }
                // One draw of the edges per lit mesh: its first submesh carries them.
                let Some(sub) = s.meshes.submesh(member.mesh) else {
                    continue;
                };
                if s.meshes.submesh_ids(sub.lit).and_then(|ids| ids.first()) != Some(&member.mesh) {
                    continue;
                }
                let Ok((mesh, _, _)) = s.meshes.resolve(member.mesh) else {
                    continue;
                };
                let Some(edges) = mesh.edges.as_ref() else {
                    continue;
                };
                let count = (edges.size() / crate::REST_EDGE_STRIDE) as u32;
                pass.set_pipeline(&r.wire);
                pass.set_vertex_buffer(0, edges.slice(..));
                let start = i as u64 * 128;
                if let Some(buffer) = &records {
                    pass.set_vertex_buffer(1, buffer.slice(start..start + 128));
                }
                pass.set_vertex_buffer(2, r.settings.slice(i as u64 * 32..i as u64 * 32 + 32));
                pass.draw(0..6, 0..count);
            }
        }
        if outlined {
            pass.set_pipeline(&r.outline);
            pass.draw(0..3, 0..1);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shader_validates() {
        raa_shader::Composer::validate(include_str!("wgsl/editor.wgsl")).unwrap();
    }
    #[test]
    fn view_record_holds_the_display_extent_and_the_scene_scale() {
        let bytes = view_bytes((1920, 1080), (960, 540));
        let f = |i: usize| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        assert_eq!([f(0), f(1), f(2), f(3)], [1920.0, 1080.0, 0.5, 0.5]);
        let native = view_bytes((800, 600), (800, 600));
        assert_eq!(f32::from_le_bytes(native[8..12].try_into().unwrap()), 1.0);
    }
    #[test]
    fn instance_override_and_multiple_outlines() {
        let mut state = EditorState::default();
        assert!(!state.active());
        state.global = WireframeMode::Overlay;
        state.wire.insert(7, WireframeMode::Off);
        assert_eq!(state.mode(7), WireframeMode::Off);
        assert_eq!(state.mode(8), WireframeMode::Overlay);
        state.outlines.insert(7, [1.0, 0.0, 0.0]);
        state.outlines.insert(8, [0.0, 1.0, 0.0]);
        assert_eq!(state.outlines.len(), 2);
    }
}
