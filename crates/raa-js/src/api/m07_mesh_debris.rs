//! GPU-only rigid motion for the convex cells of an ordinary lit mesh.
use std::collections::BTreeMap;

use js_sys::{Float32Array, Uint32Array};
use raa_core::{GpuContext, RaaError};
use raa_math::{Aabb, Vec3};
use raa_web::FrameInput;
use wasm_bindgen::prelude::*;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

use crate::convert::{INVALID_ARGUMENT, api_error};
use crate::engine::{Engine, InstallCtx};
use crate::state::{EngineState, MeshOrigin, MeshSources};

const WGSL: &str = include_str!("mesh_debris.wgsl");
const MAX_CHIPS: usize = 1024;

#[derive(Default)]
pub(crate) struct MeshDebris {
    pipelines: Option<DebrisPipelines>,
    active: BTreeMap<u32, Debris>,
}

pub(crate) fn install(ctx: &mut InstallCtx<'_>) -> Result<(), RaaError> {
    ctx.features.insert(MeshDebris::default());
    Ok(())
}

pub(crate) fn frame(
    _st: &mut EngineState,
    _gpu: &GpuContext,
    _input: &FrameInput,
) -> Result<(), RaaError> {
    Ok(())
}

impl MeshDebris {
    pub(crate) fn forget(st: &mut EngineState, id: u32) {
        if let Some(debris) = st.features.get_mut::<Self>() {
            debris.active.remove(&id);
        }
    }

    pub(crate) fn contains(st: &EngineState, id: u32) -> bool {
        st.features
            .get::<Self>()
            .is_some_and(|debris| debris.active.contains_key(&id))
    }
}

struct DebrisPipelines {
    integrate: wgpu::ComputePipeline,
    rewrite: wgpu::ComputePipeline,
}

impl DebrisPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raa.mesh_debris"),
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        Self {
            integrate: pipeline("integrate"),
            rewrite: pipeline("rewrite_vertices"),
        }
    }
}

struct Debris {
    integrate: [wgpu::BindGroup; 2],
    rewrite: [wgpu::BindGroup; 2],
    params: wgpu::Buffer,
    selection: wgpu::Buffer,
    localized: bool,
    rewrite_rest: bool,
    current: usize,
    chips: u32,
    vertices: u32,
}

fn invalid(message: &str) -> RaaError {
    api_error(INVALID_ARGUMENT, message)
}

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: Usage) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

fn typed_buffer<T: Copy>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    encode: impl Fn(T) -> [u8; 4],
    usage: Usage,
) -> wgpu::Buffer {
    let bytes: Vec<u8> = data.iter().copied().flat_map(encode).collect();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &bytes,
        usage,
    })
}

fn bind(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    buffers: &[(u32, &wgpu::Buffer)],
) -> wgpu::BindGroup {
    let entries: Vec<_> = buffers
        .iter()
        .map(|&(binding, buffer)| wgpu::BindGroupEntry {
            binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raa.mesh_debris.bind"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

fn vec3(values: &[f32]) -> Vec3 {
    Vec3::new(values[0], values[1], values[2])
}

#[wasm_bindgen(js_class = Engine)]
impl Engine {
    /// Starts rigid GPU debris for an ordinary, unskinned mesh created via addMesh.
    #[wasm_bindgen(js_name = startMeshDebris)]
    pub fn start_mesh_debris(
        &mut self,
        mesh: u32,
        owners: Uint32Array,
        centers: Float32Array,
        impact: Float32Array,
        neighbors: Option<Uint32Array>,
    ) -> Result<(), JsValue> {
        self.with_state(|gpu, st| {
            let entry = st.mesh(mesh)?;
            if entry.origin != MeshOrigin::M07 || st.skin(entry.lit).is_some() {
                return Err(invalid(
                    "startMeshDebris requires an unskinned addMesh mesh",
                ));
            }
            if MeshDebris::contains(st, mesh) {
                return Err(invalid("mesh debris already started"));
            }
            let lit = st
                .lit
                .info(entry.lit)
                .ok_or_else(|| invalid("missing lit mesh"))?;
            let stream = st
                .lit
                .submesh_ids(entry.lit)
                .and_then(|ids| ids.first().copied())
                .and_then(|id| st.lit.handle().mesh_storage(id))
                .ok_or_else(|| invalid("missing lit vertex stream"))?;
            let source = &st
                .features
                .get::<MeshSources>()
                .and_then(|sources| sources.get(mesh))
                .ok_or_else(|| invalid("missing mesh rest positions"))?
                .mesh;

            let chips = centers.length() as usize / 4;
            if owners.length() != lit.vertices
                || !(1..=MAX_CHIPS).contains(&chips)
                || centers.length() as usize != chips * 4
                || impact.length() != 10
            {
                return Err(invalid(
                    "invalid debris owner, center or impact array length",
                ));
            }
            let localized = neighbors.is_some();
            let neighbors = neighbors
                .map(|array| array.to_vec())
                .unwrap_or_else(|| vec![u32::MAX]);
            if localized
                && (neighbors.len() != lit.vertices as usize
                    || neighbors
                        .iter()
                        .any(|&id| id != u32::MAX && id as usize >= chips))
            {
                return Err(invalid("invalid local debris face neighbors"));
            }
            let owners = owners.to_vec();
            let mut centers = centers.to_vec();
            let impact = impact.to_vec();
            let direction = vec3(&impact[3..6]);
            let direction_len = direction.length();
            if !centers.iter().chain(&impact).all(|x| x.is_finite())
                || centers.chunks_exact(4).any(|center| center[3] <= 0.0)
                || !(0.999..=1.001).contains(&direction_len)
                || impact[6] < 0.0
                || impact[7] <= 0.0
                || !(0.0..=1.0).contains(&impact[9])
            {
                return Err(invalid("invalid debris centers, radii or impact values"));
            }

            let mut groups = vec![Vec::new(); chips];
            for (vertex, (&chip, position)) in owners.iter().zip(&source.positions).enumerate() {
                let group = groups
                    .get_mut(chip as usize)
                    .ok_or_else(|| invalid("unknown debris owner"))?;
                group.push(vertex as u32);
                let center = &mut centers[chip as usize * 4..][..4];
                let radius = (Vec3::from_array(*position) - vec3(center)).length();
                center[3] = center[3].max(radius);
            }
            if groups.iter().any(Vec::is_empty) {
                return Err(invalid("every debris center must own vertices"));
            }
            let mut vertex_table = Vec::with_capacity(chips * 4 + 1 + owners.len());
            let mut offset = 0u32;
            vertex_table.push(offset);
            for group in &groups {
                offset += group.len() as u32;
                vertex_table.push(offset);
            }
            vertex_table.extend(groups.into_iter().flatten());
            vertex_table.extend(
                centers
                    .chunks_exact(4)
                    .flat_map(|center| center[..3].iter().map(|v| v.to_bits())),
            );

            let device = gpu.device();
            let limits = device.limits();
            let binding_limit = u64::from(limits.max_storage_buffer_binding_size);
            if stream.stream0.size() > binding_limit
                || vertex_table.len() as u64 * 4 > binding_limit
                || lit.vertices.div_ceil(64) > limits.max_compute_workgroups_per_dimension
            {
                return Err(invalid("mesh debris exceeds the device compute limits"));
            }
            let max_radius = centers.chunks_exact(4).map(|c| c[3]).fold(0.0, f32::max);
            let mut travel = lit.bounds;
            for center in centers.chunks_exact(4) {
                travel.include(vec3(center));
            }
            let floor = impact[8];
            let pad = Vec3::splat(8.0);
            travel.min -= pad;
            travel.max += pad;
            travel.max.y = travel.max.y.max(floor + max_radius);
            let bounds = Aabb {
                min: Vec3::new(travel.min.x, floor.min(lit.bounds.min.y), travel.min.z)
                    - Vec3::splat(max_radius),
                max: travel.max + Vec3::splat(max_radius),
            };
            if !bounds
                .min
                .to_array()
                .into_iter()
                .chain(bounds.max.to_array())
                .all(f32::is_finite)
            {
                return Err(invalid("nonfinite bounds for mesh debris"));
            }
            let mut initial = Vec::with_capacity(chips * 16);
            let direction = direction / direction_len;
            for (chip, center) in centers.chunks_exact(4).enumerate() {
                let offset = vec3(center) - vec3(&impact);
                let distance = offset.length();
                let radial = offset / distance.max(0.001);
                let falloff = (1.0 - distance / impact[7]).clamp(0.0, 1.0);
                let speed = impact[6].min(45.0) * falloff.powi(2);
                let velocity = (direction * 0.68 + radial * 0.52 + Vec3::Y * 0.22) * speed;
                let turn = (chip as f32 * 2.399_963).sin();
                let spin =
                    Vec3::new(radial.z + turn, radial.x * 0.7 - turn, -radial.x) * speed.min(8.0);
                initial.extend_from_slice(center);
                initial.extend([0.0, 0.0, 0.0, 1.0]);
                initial.extend([
                    velocity.x,
                    velocity.y,
                    velocity.z,
                    if localized { 0.0 } else { 1.0 },
                ]);
                initial.extend([spin.x, spin.y, spin.z, 0.0]);
            }
            let states = [
                typed_buffer(
                    device,
                    "raa.mesh_debris.pose0",
                    &initial,
                    f32::to_le_bytes,
                    Usage::STORAGE,
                ),
                buffer(
                    device,
                    "raa.mesh_debris.pose1",
                    initial.len() as u64 * 4,
                    Usage::STORAGE,
                ),
            ];
            let owners = typed_buffer(
                device,
                "raa.mesh_debris.owners",
                &owners,
                u32::to_le_bytes,
                Usage::STORAGE,
            );
            let table = typed_buffer(
                device,
                "raa.mesh_debris.table",
                &vertex_table,
                u32::to_le_bytes,
                Usage::STORAGE,
            );
            let selection = typed_buffer(
                device,
                "raa.mesh_debris.selection",
                &vec![0u32; chips + 8],
                u32::to_le_bytes,
                Usage::STORAGE | Usage::COPY_DST,
            );
            let neighbors = typed_buffer(
                device,
                "raa.mesh_debris.neighbors",
                &neighbors,
                u32::to_le_bytes,
                Usage::STORAGE,
            );
            let params = [
                travel.min.x.to_bits(),
                travel.min.z.to_bits(),
                travel.max.x.to_bits(),
                travel.max.z.to_bits(),
                0,
                floor.to_bits(),
                impact[9].to_bits(),
                travel.max.y.to_bits(),
                chips as u32,
                lit.vertices,
                u32::from(localized),
                0,
            ];
            let params = typed_buffer(
                device,
                "raa.mesh_debris.params",
                &params,
                u32::to_le_bytes,
                Usage::UNIFORM | Usage::COPY_DST,
            );
            let rest = buffer(
                device,
                "raa.mesh_debris.rest",
                stream.stream0.size(),
                Usage::STORAGE | Usage::COPY_DST,
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(&stream.stream0, 0, &rest, 0, stream.stream0.size());
            gpu.queue().submit([encoder.finish()]);

            st.lit.set_gpu_mesh_bounds(entry.lit, bounds)?;
            st.forget_mesh_source(mesh);
            let debris = st
                .features
                .get_mut::<MeshDebris>()
                .expect("mesh debris installed");
            let pipelines = debris
                .pipelines
                .get_or_insert_with(|| DebrisPipelines::new(device));
            let integrate = [0, 1].map(|i| {
                bind(
                    device,
                    &pipelines.integrate,
                    &[
                        (0, &states[i]),
                        (1, &states[1 - i]),
                        (2, &rest),
                        (3, &table),
                        (4, &params),
                        (7, &selection),
                    ],
                )
            });
            let rewrite = [0, 1].map(|i| {
                bind(
                    device,
                    &pipelines.rewrite,
                    &[
                        (0, &states[i]),
                        (2, &rest),
                        (3, &table),
                        (4, &params),
                        (5, &owners),
                        (6, &stream.stream0),
                        (8, &neighbors),
                    ],
                )
            });
            debris.active.insert(
                mesh,
                Debris {
                    integrate,
                    rewrite,
                    params,
                    selection,
                    localized,
                    rewrite_rest: localized,
                    current: 0,
                    chips: chips as u32,
                    vertices: lit.vertices,
                },
            );
            Ok(())
        })
    }

    /// Queues selected cells of resident local debris for activation at the next step.
    #[wasm_bindgen(js_name = activateMeshDebris)]
    pub fn activate_mesh_debris(
        &mut self,
        mesh: u32,
        cells: Uint32Array,
        impact: Float32Array,
    ) -> Result<(), JsValue> {
        self.with_state(|gpu, st| {
            let debris = st
                .features
                .get_mut::<MeshDebris>()
                .and_then(|feature| feature.active.get_mut(&mesh))
                .filter(|debris| debris.localized)
                .ok_or_else(|| invalid("mesh has no resident local debris"))?;
            let impact = impact.to_vec();
            let cells = cells.to_vec();
            if impact.len() != 10
                || !impact.iter().all(|value| value.is_finite())
                || impact[6] < 0.0
                || impact[7] <= 0.0
                || cells.is_empty()
                || cells.iter().any(|&cell| cell >= debris.chips)
                || !(0.999..=1.001).contains(&vec3(&impact[3..6]).length())
            {
                return Err(invalid("invalid local debris selection or impact"));
            }
            let mut command = vec![0u32; debris.chips as usize + 8];
            for cell in cells {
                command[cell as usize + 8] = 1;
            }
            for (word, value) in command.iter_mut().zip(&impact[..8]) {
                *word = value.to_bits();
            }
            let bytes: Vec<_> = command.into_iter().flat_map(u32::to_le_bytes).collect();
            gpu.queue().write_buffer(&debris.selection, 0, &bytes);
            debris.rewrite_rest = true;
            Ok(())
        })
    }

    /// Advances GPU debris and rewrites lit stream 0. Call before Engine.render.
    #[wasm_bindgen(js_name = stepMeshDebris)]
    pub fn step_mesh_debris(&mut self, mesh: u32, dt_seconds: f32) -> Result<(), JsValue> {
        self.with_state(|gpu, st| {
            st.mesh(mesh)?;
            if !dt_seconds.is_finite() || !(0.0..=0.1).contains(&dt_seconds) {
                return Err(invalid(
                    "debris timestep must be finite and in [0, 0.1] seconds",
                ));
            }
            let feature = st
                .features
                .get_mut::<MeshDebris>()
                .expect("mesh debris installed");
            let debris = feature
                .active
                .get_mut(&mesh)
                .ok_or_else(|| invalid("mesh debris has not started"))?;
            let pipelines = feature
                .pipelines
                .as_ref()
                .expect("debris pipelines installed");
            if dt_seconds == 0.0 {
                return Ok(());
            }
            let substeps = (dt_seconds * 120.0).ceil() as u32;
            let dt = dt_seconds / substeps as f32;
            gpu.queue()
                .write_buffer(&debris.params, 16, &dt.to_le_bytes());
            if debris.localized {
                gpu.queue().write_buffer(
                    &debris.params,
                    44,
                    &u32::from(debris.rewrite_rest).to_le_bytes(),
                );
                debris.rewrite_rest = false;
            }
            let mut encoder = gpu.device().create_command_encoder(&Default::default());
            for _ in 0..substeps {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipelines.integrate);
                pass.set_bind_group(0, &debris.integrate[debris.current], &[]);
                pass.dispatch_workgroups(debris.chips.div_ceil(64), 1, 1);
                debris.current = 1 - debris.current;
            }
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&pipelines.rewrite);
                pass.set_bind_group(0, &debris.rewrite[debris.current], &[]);
                pass.dispatch_workgroups(debris.vertices.div_ceil(64), 1, 1);
            }
            gpu.queue().submit([encoder.finish()]);
            Ok(())
        })
    }
}
