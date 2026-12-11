//! GPU-resident fixed-topology cloth. Static attributes and indices stay in the ordinary lit mesh.
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

use js_sys::{Float32Array, Object, Reflect};
use raa_core::{GpuContext, RaaError};
use raa_math::{Aabb, Vec3};
use raa_web::FrameInput;
use wasm_bindgen::prelude::*;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

use crate::api::MeshDebris;
use crate::cloth_topology::{FIBER_SLOTS, NONE, STEP, Topology, pack_settings};
use crate::convert::{INVALID_ARGUMENT, api_error};
use crate::engine::{Engine, InstallCtx};
use crate::state::{EngineState, MeshOrigin, MeshSources};

const WGSL: &str = include_str!("mesh_cloth.wgsl");
const EVENT_FLOATS: usize = 12;
const EVENT_BYTES: u64 = (EVENT_FLOATS * 4) as u64;
const MAX_SHOTS: usize = 32;

#[derive(Default)]
pub(crate) struct MeshCloth {
    pipelines: Option<BTreeMap<&'static str, Kernel>>,
    cloths: BTreeMap<u32, Cloth>,
}

pub(crate) fn install(ctx: &mut InstallCtx<'_>) -> Result<(), RaaError> {
    ctx.features.insert(MeshCloth::default());
    Ok(())
}

pub(crate) fn frame(_: &mut EngineState, _: &GpuContext, _: &FrameInput) -> Result<(), RaaError> {
    Ok(())
}

impl MeshCloth {
    pub(crate) fn forget(st: &mut EngineState, mesh: u32) {
        if let Some(feature) = st.features.get_mut::<Self>() {
            feature.cloths.remove(&mesh);
        }
    }

    pub(crate) fn contains(st: &EngineState, mesh: u32) -> bool {
        st.features
            .get::<Self>()
            .is_some_and(|feature| feature.cloths.contains_key(&mesh))
    }
}

struct Work {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    groups: u32,
}

impl Work {
    fn run(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.groups, 1, 1);
    }
}

#[derive(Default)]
struct Events {
    pending: BTreeMap<u32, [f32; EVENT_FLOATS]>,
    cursor: u32,
    latest: [f32; EVENT_FLOATS],
    fault: Option<String>,
    has_hit: bool,
}

struct Cloth {
    regular: BTreeMap<&'static str, Work>,
    solve: Vec<Work>,
    layout: wgpu::Buffer,
    control: wgpu::Buffer,
    stream: wgpu::Buffer,
    clock: wgpu::Buffer,
    event: wgpu::Buffer,
    events: Rc<RefCell<Events>>,
    cell_groups: u32,
    seam_groups: u32,
    accumulated: f64,
    wall_time: f64,
    wind_driven: bool,
    submitted_steps: u32,
    frames: u32,
    shots: u32,
    vertices: u32,
    cells: u32,
    seams: u32,
}

fn invalid(message: &str) -> RaaError {
    api_error(INVALID_ARGUMENT, message)
}

fn located(message: &str) -> JsValue {
    raa_web::error_to_js(&invalid(message))
}

fn bytes_buffer(device: &wgpu::Device, label: &str, words: &[u32], usage: Usage) -> wgpu::Buffer {
    let bytes: Vec<_> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &bytes,
        usage,
    })
}

fn allocate(device: &wgpu::Device, label: &str, bytes: u64, usage: Usage) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage,
        mapped_at_creation: false,
    })
}

fn work(
    device: &wgpu::Device,
    (pipeline, layout): &Kernel,
    slots: &[(u32, &wgpu::Buffer)],
    groups: u32,
) -> Work {
    let entries: Vec<_> = slots
        .iter()
        .map(|(binding, buffer)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: buffer.as_entire_binding(),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raa.cloth"),
        layout,
        entries: &entries,
    });
    Work {
        pipeline: pipeline.clone(),
        group,
        groups,
    }
}

/// A cloth kernel and its bind group layout.
type Kernel = (wgpu::ComputePipeline, wgpu::BindGroupLayout);

/// Each entry point and the group 0 bindings it reads (mesh_cloth.wgsl: 0 particles, 1 rest, 2 control,
/// 3 surface, 4 constraints, 5 step, 6 shot, 7 event). Explicit layouts let the kernels compile
/// asynchronously: with `layout: None` (auto layout) all 20 were built synchronously on the browser's
/// GPU thread when the first cloth started, holding every WebGPU call of the page behind them.
const ENTRIES: &[(&str, &[u32])] = &[
    ("begin_frame", &[2]),
    ("begin_step", &[1, 2, 5]),
    ("integrate", &[0, 1, 2, 5]),
    ("solve_cells", &[0, 1, 2, 4]),
    ("solve_seams", &[0, 1, 2, 4]),
    ("support", &[0, 1, 2]),
    ("motion", &[0, 1, 2]),
    ("measure_constraints", &[0, 1, 2, 4]),
    ("end_step", &[1, 2, 5]),
    ("write_positions", &[0, 1, 2, 3]),
    ("write_normals", &[1, 2, 3]),
    ("write_fibers", &[1, 2, 3]),
    ("end_surface", &[2]),
    ("begin_shot", &[2, 6]),
    ("raycast", &[1, 2, 3, 6]),
    ("choose_hit", &[1, 2, 6]),
    ("wake_hit", &[2]),
    ("tear_cells", &[1, 2, 3, 6]),
    ("tear_seams", &[1, 2, 3, 6]),
    ("write_event", &[2, 3, 6, 7]),
];

fn binding_type(binding: u32) -> wgpu::BindingType {
    let storage = |read_only| wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    match binding {
        1 | 4 => storage(true),
        5 | 6 => wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        _ => storage(false),
    }
}

fn pipelines(device: &wgpu::Device) -> BTreeMap<&'static str, Kernel> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("raa.mesh_cloth"),
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    ENTRIES
        .iter()
        .map(|&(name, bindings)| {
            let entries: Vec<_> = bindings
                .iter()
                .map(|&binding| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: binding_type(binding),
                    count: None,
                })
                .collect();
            let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(name),
                entries: &entries,
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(name),
                bind_group_layouts: &[Some(&group)],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&layout),
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            });
            (name, (pipeline, group))
        })
        .collect()
}

impl Cloth {
    fn new(
        gpu: &GpuContext,
        pipelines: &BTreeMap<&str, Kernel>,
        topology: Topology,
        stream: wgpu::Buffer,
    ) -> Self {
        let device = gpu.device();
        let particles = bytes_buffer(
            device,
            "raa.cloth.particles",
            &topology.particles,
            Usage::STORAGE,
        );
        let layout = bytes_buffer(device, "raa.cloth.rest", &topology.rest, Usage::STORAGE);
        let control = allocate(
            device,
            "raa.cloth.control",
            u64::from(16 + topology.cells * 2 + topology.seams * 2 + FIBER_SLOTS) * 4,
            Usage::STORAGE | Usage::COPY_DST,
        );
        // The authored gathered mesh is a stable sleeping pose from the start.
        let wind_driven = f32::from_bits(topology.rest[8]) > 0.0;
        gpu.queue()
            .write_buffer(&control, 0, &u32::from(!wind_driven).to_le_bytes());
        let clock = allocate(
            device,
            "raa.cloth.clock",
            16,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let event = allocate(
            device,
            "raa.cloth.event",
            EVENT_BYTES,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let vertices = topology.cells * 3;
        let vertex_groups = vertices.div_ceil(64);
        let node_groups = ((topology.nx + 1) * (topology.ny + 1)).div_ceil(64);
        let mut regular = BTreeMap::new();
        let mut pass = |name, slots: &[(u32, &wgpu::Buffer)], groups| {
            regular.insert(name, work(device, &pipelines[name], slots, groups));
        };
        pass("begin_frame", &[(2, &control)], 1);
        pass("begin_step", &[(1, &layout), (2, &control), (5, &clock)], 1);
        pass(
            "integrate",
            &[(0, &particles), (1, &layout), (2, &control), (5, &clock)],
            vertex_groups,
        );
        pass(
            "support",
            &[(0, &particles), (1, &layout), (2, &control)],
            (topology.nx + 1).div_ceil(64),
        );
        pass(
            "motion",
            &[(0, &particles), (1, &layout), (2, &control)],
            vertex_groups,
        );
        // Only load-bearing distances and welds count toward settling; a free hinge can retain a bend.
        let mut edges = Vec::new();
        for group in &topology.groups {
            for edge in group.chunks_exact(6) {
                if edge[5] == NONE || edge[2] == 0 {
                    edges.extend_from_slice(edge);
                }
            }
        }
        let residuals = bytes_buffer(device, "raa.cloth.residuals", &edges, Usage::STORAGE);
        pass(
            "measure_constraints",
            &[
                (0, &particles),
                (1, &layout),
                (2, &control),
                (4, &residuals),
            ],
            (edges.len() as u32 / 6).div_ceil(64),
        );
        pass("end_step", &[(1, &layout), (2, &control), (5, &clock)], 1);
        pass(
            "write_positions",
            &[(0, &particles), (1, &layout), (2, &control), (3, &stream)],
            node_groups,
        );
        pass(
            "write_normals",
            &[(1, &layout), (2, &control), (3, &stream)],
            node_groups,
        );
        pass(
            "write_fibers",
            &[(1, &layout), (2, &control), (3, &stream)],
            FIBER_SLOTS.div_ceil(64),
        );
        pass("end_surface", &[(2, &control)], 1);
        let solve = topology
            .groups
            .iter()
            .enumerate()
            .filter(|(_, edges)| !edges.is_empty())
            .map(|(index, group)| {
                let edges = bytes_buffer(device, "raa.cloth.constraints", group, Usage::STORAGE);
                let (pipeline, stride) = if index == 0 {
                    ("solve_cells", 18)
                } else {
                    ("solve_seams", 18)
                };
                work(
                    device,
                    &pipelines[pipeline],
                    &[(0, &particles), (1, &layout), (2, &control), (4, &edges)],
                    ((group.len() / stride) as u32).div_ceil(64),
                )
            })
            .collect();
        Self {
            regular,
            solve,
            layout,
            control,
            stream,
            clock,
            event,
            events: Rc::new(RefCell::new(Events::default())),
            cell_groups: topology.cells.div_ceil(64),
            seam_groups: topology.seams.div_ceil(64),
            accumulated: 0.0,
            wall_time: 0.0,
            wind_driven,
            submitted_steps: 0,
            frames: 0,
            shots: 0,
            vertices,
            cells: topology.cells,
            seams: topology.seams,
        }
    }

    fn rewrite(&self, pass: &mut wgpu::ComputePass<'_>) {
        for stage in [
            "write_positions",
            "write_normals",
            "write_fibers",
            "end_surface",
        ] {
            self.regular[stage].run(pass);
        }
    }

    fn step(
        &mut self,
        gpu: &GpuContext,
        pipelines: &BTreeMap<&str, Kernel>,
        elapsed: f64,
        shots: &[[f32; 12]],
    ) {
        // Kernels still compiling (asynchronously): the cloth waits as it is, a frame or two of
        // the load, instead of building them a second time synchronously.
        if pipelines.values().any(|(pipeline, _)| pipeline.is_compiling()) {
            return;
        }
        self.wall_time += elapsed;
        if shots.is_empty() && !self.wind_driven {
            let events = self.events.borrow();
            if !events.has_hit {
                self.accumulated = if events.cursor < self.shots {
                    self.accumulated + elapsed.min(0.25)
                } else {
                    0.0
                };
                return;
            }
        }
        self.accumulated += elapsed.min(0.25);
        let substeps = (self.accumulated / STEP).floor() as u32;
        self.accumulated -= f64::from(substeps) * STEP;
        if substeps == 0 && shots.is_empty() {
            return;
        }
        let device = gpu.device();
        let queue = gpu.queue();
        let start = (self.wall_time
            - self.accumulated
            - f64::from(substeps.saturating_sub(1)) * STEP) as f32;
        queue.write_buffer(&self.clock, 0, &start.to_le_bytes());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("raa.cloth.frame"),
        });
        let mut copies = Vec::new();
        for shot in shots {
            let shot = bytes_buffer(
                device,
                "raa.cloth.shot",
                &shot.map(f32::to_bits),
                Usage::UNIFORM,
            );
            let inputs = |name, bindings: &[(u32, &wgpu::Buffer)], groups| {
                work(device, &pipelines[name], bindings, groups)
            };
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("raa.cloth.tear"),
                    timestamp_writes: None,
                });
                let layout = &self.layout;
                let control = &self.control;
                let stream = &self.stream;
                inputs("begin_shot", &[(2, control), (6, &shot)], 1).run(&mut pass);
                inputs(
                    "raycast",
                    &[(1, layout), (2, control), (3, stream), (6, &shot)],
                    self.cell_groups,
                )
                .run(&mut pass);
                inputs(
                    "choose_hit",
                    &[(1, layout), (2, control), (6, &shot)],
                    self.cell_groups,
                )
                .run(&mut pass);
                inputs("wake_hit", &[(2, control)], 1).run(&mut pass);
                inputs(
                    "tear_cells",
                    &[(1, layout), (2, control), (3, stream), (6, &shot)],
                    self.cell_groups,
                )
                .run(&mut pass);
                inputs(
                    "tear_seams",
                    &[(1, layout), (2, control), (3, stream), (6, &shot)],
                    self.seam_groups,
                )
                .run(&mut pass);
                inputs(
                    "write_event",
                    &[(2, control), (3, stream), (6, &shot), (7, &self.event)],
                    1,
                )
                .run(&mut pass);
                self.rewrite(&mut pass);
            }
            let copy = allocate(
                device,
                "raa.cloth.hit",
                EVENT_BYTES,
                Usage::COPY_DST | Usage::MAP_READ,
            );
            encoder.copy_buffer_to_buffer(&self.event, 0, &copy, 0, EVENT_BYTES);
            copies.push((self.shots, copy));
            self.shots += 1;
        }
        if substeps > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("raa.cloth.solve"),
                timestamp_writes: None,
            });
            self.regular["begin_frame"].run(&mut pass);
            for _ in 0..substeps {
                self.regular["begin_step"].run(&mut pass);
                self.regular["integrate"].run(&mut pass);
                for _ in 0..2 {
                    for color in &self.solve {
                        color.run(&mut pass);
                    }
                }
                for stage in ["support", "motion", "measure_constraints", "end_step"] {
                    self.regular[stage].run(&mut pass);
                }
            }
            self.rewrite(&mut pass);
        }
        queue.submit([encoder.finish()]);
        for (sequence, buffer) in copies {
            let events = self.events.clone();
            let mapped = buffer.clone();
            buffer
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |ready| {
                    let mut events = events.borrow_mut();
                    if let Err(error) = ready {
                        events.fault = Some(error.to_string());
                        return;
                    }
                    let mut result = [0.0; EVENT_FLOATS];
                    {
                        let Ok(view) = mapped.slice(..).get_mapped_range() else {
                            events.fault = Some("cloth event mapped range unavailable".into());
                            return;
                        };
                        for (dst, raw) in result.iter_mut().zip(view.chunks_exact(4)) {
                            *dst = f32::from_le_bytes(raw.try_into().expect("f32 bytes"));
                        }
                    }
                    mapped.unmap();
                    events.has_hit |= result[1] == 1.0;
                    events.pending.insert(sequence, result);
                });
        }
        self.submitted_steps += substeps;
        self.frames += 1;
    }
}

#[wasm_bindgen(js_class = Engine)]
impl Engine {
    /// Allocates resident simulation buffers for a single-submesh woven fabric.

    #[wasm_bindgen(js_name = startMeshCloth)]
    pub fn start_mesh_cloth(&mut self, mesh: u32, settings: Float32Array) -> Result<(), JsValue> {
        self.with_state(|gpu, st| {
            let entry = st.mesh(mesh)?;
            if entry.origin != MeshOrigin::M07
                || st.skin(entry.lit).is_some()
                || MeshDebris::contains(st, mesh)
                || MeshCloth::contains(st, mesh)
            {
                return Err(invalid(
                    "startMeshCloth requires an unused unskinned addMesh mesh",
                ));
            }
            let lit = st
                .lit
                .info(entry.lit)
                .ok_or_else(|| invalid("missing cloth mesh info"))?;
            let ids = st
                .lit
                .submesh_ids(entry.lit)
                .ok_or_else(|| invalid("missing cloth submesh"))?;
            if ids.len() != 1 {
                return Err(invalid("cloth requires one submesh"));
            }
            let submesh = ids[0];
            drop(ids);
            let stream = st
                .lit
                .handle()
                .mesh_storage(submesh)
                .ok_or_else(|| invalid("missing cloth vertex stream"))?
                .stream0;
            let source = st
                .features
                .get::<MeshSources>()
                .and_then(|sources| sources.get(mesh))
                .ok_or_else(|| invalid("missing cloth rest positions"))?;
            let settings = settings.to_vec();
            let topology = pack_settings(&source.mesh.positions, &settings)?;
            let pad = Vec3::splat(settings[2].max(settings[3]) * 2.0 + 2.0);
            let bounds = Aabb {
                min: lit.bounds.min - pad,
                max: lit.bounds.max + pad,
            };
            st.lit.set_gpu_mesh_bounds(entry.lit, bounds)?;
            st.forget_mesh_source(mesh);
            let feat = st
                .features
                .get_mut::<MeshCloth>()
                .expect("MeshCloth installed");
            let pipes = feat
                .pipelines
                .get_or_insert_with(|| pipelines(gpu.device()));
            feat.cloths
                .insert(mesh, Cloth::new(gpu, pipes, topology, stream));
            Ok(())
        })
    }

    /// Submits fixed 120 Hz cloth solver work and optional packed local-space ray events.
    #[wasm_bindgen(js_name = stepMeshCloth)]
    pub fn step_mesh_cloth(
        &mut self,
        mesh: u32,
        elapsed_seconds: f64,
        shots: Float32Array,
        stride: Option<u32>,
    ) -> Result<(), JsValue> {
        let stride = stride.unwrap_or(8);
        if !elapsed_seconds.is_finite()
            || elapsed_seconds < 0.0
            || !matches!(stride, 8 | 9)
            || shots.length() % stride != 0
            || (shots.length() / stride) as usize > MAX_SHOTS
        {
            return Err(located("invalid cloth delta or ray count"));
        }
        let mut packed = Vec::new();
        for shot in shots.to_vec().chunks_exact(stride as usize) {
            let ray = Vec3::new(shot[4], shot[5], shot[6]);
            let length = ray.length();
            let energy = shot.get(8).copied().unwrap_or(1.0);
            if shot.iter().any(|x| !x.is_finite())
                || !length.is_finite()
                || length < 1e-9
                || shot[7] <= 0.0 || energy <= 0.0
            {
                return Err(located("invalid cloth ray"));
            }
            let unit = (ray / length).to_array();
            packed.push([
                shot[1], shot[2], shot[3], shot[0], unit[0], unit[1], unit[2], shot[7], energy, 0.0, 0.0, 0.0,
            ]);
        }
        self.with_state(|gpu, st| {
            let feature = st
                .features
                .get_mut::<MeshCloth>()
                .expect("MeshCloth installed");
            let cloth = feature
                .cloths
                .get_mut(&mesh)
                .ok_or_else(|| invalid("cloth was not started"))?;
            cloth.step(
                gpu,
                feature.pipelines.as_ref().expect("cloth pipelines"),
                elapsed_seconds,
                &packed,
            );
            Ok(())
        })
    }

    /// Collects completed event records in submission order. Never reads a vertex buffer.
    #[wasm_bindgen(js_name = meshClothEvents)]
    pub fn mesh_cloth_events(&mut self, mesh: u32) -> Result<Float32Array, JsValue> {
        let mut result = Vec::new();
        self.with_state(|_, st| {
            let cloth = st
                .features
                .get::<MeshCloth>()
                .and_then(|feat| feat.cloths.get(&mesh))
                .ok_or_else(|| invalid("cloth was not started"))?;
            let mut events = cloth.events.borrow_mut();
            if let Some(fault) = &events.fault {
                return Err(invalid(fault));
            }
            loop {
                let cursor = events.cursor;
                let Some(event) = events.pending.remove(&cursor) else {
                    break;
                };
                events.cursor += 1;
                events.latest = event;
                result.extend(event);
            }
            Ok(())
        })?;
        Ok(Float32Array::from(result.as_slice()))
    }

    /// Host submission counts and the latest completed event's GPU topology counts.
    #[wasm_bindgen(js_name = meshClothStats)]
    pub fn mesh_cloth_stats(&mut self, mesh: u32) -> Result<JsValue, JsValue> {
        let mut stats = Vec::new();
        self.with_state(|_, st| {
            let cloth = st
                .features
                .get::<MeshCloth>()
                .and_then(|feat| feat.cloths.get(&mesh))
                .ok_or_else(|| invalid("cloth was not started"))?;
            let last = cloth.events.borrow().latest;
            stats.extend([
                ("frames", cloth.frames as f64),
                ("fixedSteps", cloth.submitted_steps as f64),
                ("time", f64::from(cloth.submitted_steps) * STEP),
                ("surfaceDispatches", cloth.frames as f64),
                ("shots", cloth.shots as f64),
                ("cutSeams", last[8].into()),
                ("seamCount", cloth.seams as f64),
                ("removedCells", last[9].into()),
                ("activeCells", f64::from(cloth.cells) - f64::from(last[9])),
                ("activeFiberSlots", last[11].into()),
                ("vertices", cloth.vertices as f64),
            ]);
            Ok(())
        })?;
        let object = Object::new();
        for (key, value) in stats {
            Reflect::set(&object, &JsValue::from_str(key), &JsValue::from_f64(value))?;
        }
        Reflect::set(
            &object,
            &JsValue::from_str("backend"),
            &JsValue::from_str("webgpu"),
        )?;
        Ok(object.into())
    }
}
