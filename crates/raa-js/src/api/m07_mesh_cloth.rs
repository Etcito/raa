//! GPU-resident fixed-topology cloth. Static attributes and indices stay in the ordinary lit mesh.
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

use js_sys::{Float32Array, Object, Reflect};
use raa_core::{GpuContext, RaaError};
use raa_math::{Aabb, Vec3};
use raa_web::FrameInput;
use wasm_bindgen::prelude::*;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

use crate::api::MeshDebris;
use crate::convert::{INVALID_ARGUMENT, api_error};
use crate::engine::{Engine, InstallCtx};
use crate::state::{EngineState, MeshOrigin, MeshSources};

const WGSL: &str = include_str!("mesh_cloth.wgsl");
const NONE: u32 = u32::MAX;
const FIBER_SLOTS: u32 = 512;
const STEP: f64 = 1.0 / 120.0;
const EVENT_FLOATS: usize = 12;
const EVENT_BYTES: u64 = (EVENT_FLOATS * 4) as u64;
const MAX_SHOTS: usize = 32;

#[derive(Default)]
pub(crate) struct MeshCloth {
    pipelines: Option<BTreeMap<&'static str, wgpu::ComputePipeline>>,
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
    pipeline: &wgpu::ComputePipeline,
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
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    Work {
        pipeline: pipeline.clone(),
        group,
        groups,
    }
}

const ENTRIES: &[&str] = &[
    "begin_frame",
    "begin_step",
    "integrate",
    "solve_cells",
    "solve_seams",
    "support",
    "motion",
    "end_step",
    "write_positions",
    "write_normals",
    "write_fibers",
    "end_surface",
    "begin_shot",
    "raycast",
    "choose_hit",
    "wake_hit",
    "tear_cells",
    "tear_seams",
    "write_event",
];

fn pipelines(device: &wgpu::Device) -> BTreeMap<&'static str, wgpu::ComputePipeline> {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("raa.mesh_cloth"),
        source: wgpu::ShaderSource::Wgsl(WGSL.into()),
    });
    ENTRIES
        .iter()
        .map(|&name| {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &shader,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            });
            (name, pipeline)
        })
        .collect()
}

struct Topology {
    nx: u32,
    ny: u32,
    cells: u32,
    seams: u32,
    rest: Vec<u32>,
    groups: [Vec<u32>; 5],
    particles: Vec<u32>,
}

fn pack_settings(source: &[[f32; 3]], settings: &[f32]) -> Result<Topology, RaaError> {
    if settings.len() != 10 || settings.iter().any(|v| !v.is_finite()) {
        return Err(invalid("cloth settings need 10 finite values"));
    }
    let nx = settings[0] as u32;
    let ny = settings[1] as u32;
    if !(8..=192).contains(&nx)
        || !(6..=192).contains(&ny)
        || nx as f32 != settings[0]
        || ny as f32 != settings[1]
    {
        return Err(invalid(
            "cloth dimensions must be an integer grid between 8x6 and 192x192",
        ));
    }
    let width = settings[2];
    let height = settings[3];
    let wind = settings[4];
    let stretch = settings[5];
    let bend = settings[6];
    let tear_radius = settings[7];
    let tear_threshold = settings[8];
    let fiber_length = settings[9];
    if !(0.1..=100.0).contains(&width)
        || !(0.1..=100.0).contains(&height)
        || !(0.0..=50.0).contains(&wind)
        || !(0.05..=1.0).contains(&stretch)
        || !(0.0..=1.0).contains(&bend)
        || !(0.001..=10.0).contains(&tear_radius)
        || !(0.001..=100.0).contains(&tear_threshold)
        || !(0.0..=2.0).contains(&fiber_length)
    {
        return Err(invalid("cloth settings out of range"));
    }
    let cells = nx * ny;
    let vertex_count = cells * 4;
    if source.len() as u32 != vertex_count + FIBER_SLOTS * 9 {
        return Err(invalid(
            "cloth needs four vertices per cell plus its reserved fringe stream",
        ));
    }
    let v_count = (nx - 1) * ny;
    let seams = v_count + nx * (ny - 1);
    let mut groups: [Vec<u32>; 5] = std::array::from_fn(|_| Vec::new());
    let mut connect =
        |group: usize, a: u32, b: u32, length: f32, stiffness: f32, owner: u32, seam: u32| {
            groups[group].extend([a, b, length.to_bits(), stiffness.to_bits(), owner, seam]);
        };
    let dist = |a: u32, b: u32| {
        (Vec3::from_array(source[b as usize]) - Vec3::from_array(source[a as usize])).length()
    };
    for cell in 0..cells {
        let b = cell * 4;
        for (a, z) in [(0, 1), (1, 2), (2, 3), (3, 0)] {
            connect(0, b + a, b + z, dist(b + a, b + z), stretch, cell, NONE);
        }
        for (a, z) in [(0, 2), (1, 3)] {
            connect(
                0,
                b + a,
                b + z,
                dist(b + a, b + z),
                stretch * 0.68,
                cell,
                NONE,
            );
        }
    }

    let mut seam_records = vec![0_u32; (seams * 6) as usize];
    let mut vs = vec![NONE; cells as usize];
    let mut hs = vec![NONE; cells as usize];
    let mut join = |group: usize, seam: u32, left: u32, right: u32, a: [u32; 4], b: [u32; 4]| {
        seam_records[seam as usize * 6..(seam as usize + 1) * 6]
            .copy_from_slice(&[left, right, a[0], a[1], b[0], b[1]]);
        for k in 0..2 {
            connect(group, a[k], b[k], 0.0, stretch, NONE, seam);
        }
        for k in 2..4 {
            connect(group, a[k], b[k], dist(a[k], b[k]), bend, NONE, seam);
        }
    };
    for i in 1..nx {
        for j in 0..ny {
            let seam = (i - 1) * ny + j;
            let right = j * nx + i;
            let left = right - 1;
            let a = left * 4;
            let b = right * 4;
            join(
                1 + (i % 2) as usize,
                seam,
                left,
                right,
                [a + 1, a + 2, a, a + 3],
                [b, b + 3, b + 2, b + 1],
            );
            vs[right as usize] = seam;
        }
    }
    for j in 1..ny {
        for i in 0..nx {
            let seam = v_count + i * (ny - 1) + j - 1;
            let lower = j * nx + i;
            let upper = lower - nx;
            let a = upper * 4;
            let b = lower * 4;
            join(
                3 + (j % 2) as usize,
                seam,
                upper,
                lower,
                [a + 3, a + 2, a, a + 1],
                [b, b + 1, b + 2, b + 3],
            );
            hs[lower as usize] = seam;
        }
    }
    let mut points = Vec::with_capacity(((nx + 1) * (ny + 1)) as usize);
    for j in 0..=ny {
        for i in 0..=nx {
            let col = i.min(nx - 1);
            let row = j.min(ny - 1);
            let corner = match (i == nx, j == ny) {
                (false, false) => 0,
                (true, false) => 1,
                (true, true) => 2,
                (false, true) => 3,
            };
            points.push(Vec3::from_array(
                source[((row * nx + col) * 4 + corner) as usize],
            ));
        }
    }
    let cw = width / nx as f32;
    let ch = height / ny as f32;
    let avg = (cw + ch) * 0.5;
    let floor = (2.7 - height).min(0.0);
    let mut rest = vec![
        nx,
        ny,
        seams,
        16,
        16 + seams * 6,
        16 + seams * 6 + cells,
        16 + seams * 6 + cells * 2,
        0,
    ];
    rest.extend(
        [
            wind,
            (tear_threshold * cw.max(ch) * 4.0).powi(2),
            (avg * 0.35).powi(2),
            floor,
            fiber_length,
            (tear_radius * 2.0).max(avg * 1.5) / avg,
            tear_radius,
            avg,
        ]
        .map(f32::to_bits),
    );
    rest.extend(seam_records);
    rest.extend(vs);
    rest.extend(hs);
    for (i, current) in points.iter().enumerate() {
        let above = i.checked_sub((nx + 1) as usize);
        rest.push(
            above
                .map_or(0.0, |above| (*current - points[above]).length())
                .to_bits(),
        );
    }
    let mut particles = Vec::with_capacity(vertex_count as usize * 12);
    for v in 0..vertex_count {
        let cell = v / 4;
        let corner = v % 4;
        let i = cell % nx + u32::from(corner == 1 || corner == 2);
        let j = cell / nx + u32::from(corner == 2 || corner == 3);
        let u = i as f32 / nx as f32;
        let v_ratio = j as f32 / ny as f32;
        let wind_scale =
            0.7 + 0.3 * (u * 5.3 + v_ratio * 3.1).sin() + 0.08 * (v_ratio * 11.7).sin();
        let [x, y, z] = source[v as usize];
        particles.extend(
            [
                x,
                y,
                z,
                if j == 0 { 0.0 } else { 1.0 },
                x,
                y,
                z,
                wind_scale,
                x,
                y,
                z,
                0.0,
            ]
            .map(f32::to_bits),
        );
    }
    Ok(Topology {
        nx,
        ny,
        cells,
        seams,
        rest,
        groups,
        particles,
    })
}

impl Cloth {
    fn new(
        gpu: &GpuContext,
        pipelines: &BTreeMap<&str, wgpu::ComputePipeline>,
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
        gpu.queue().write_buffer(&control, 0, &1u32.to_le_bytes());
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
        let vertices = topology.cells * 4;
        let vertex_groups = vertices.div_ceil(64);
        let node_groups = ((topology.nx + 1) * (topology.ny + 1)).div_ceil(64);
        let mut regular = BTreeMap::new();
        let mut pass = |name, slots: &[(u32, &wgpu::Buffer)], groups| {
            regular.insert(name, work(device, &pipelines[name], slots, groups));
        };
        pass("begin_frame", &[(2, &control)], 1);
        pass("begin_step", &[(2, &control)], 1);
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
        pass("end_step", &[(1, &layout), (2, &control)], 1);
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
                    ("solve_cells", 36)
                } else {
                    ("solve_seams", 24)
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
        pipelines: &BTreeMap<&str, wgpu::ComputePipeline>,
        elapsed: f64,
        shots: &[[f32; 8]],
    ) {
        self.wall_time += elapsed;
        if shots.is_empty() {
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
                inputs("tear_cells", &[(1, layout), (2, control)], self.cell_groups).run(&mut pass);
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
                for stage in ["support", "motion", "end_step"] {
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
    ) -> Result<(), JsValue> {
        if !elapsed_seconds.is_finite()
            || elapsed_seconds < 0.0
            || shots.length() % 8 != 0
            || shots.length() as usize / 8 > MAX_SHOTS
        {
            return Err(located("invalid cloth delta or ray count"));
        }
        let mut packed = Vec::new();
        for shot in shots.to_vec().chunks_exact(8) {
            let ray = Vec3::new(shot[4], shot[5], shot[6]);
            let length = ray.length();
            if shot.iter().any(|x| !x.is_finite())
                || !length.is_finite()
                || length < 1e-9
                || shot[7] <= 0.0
            {
                return Err(located("invalid cloth ray"));
            }
            let unit = (ray / length).to_array();
            packed.push([
                shot[1], shot[2], shot[3], shot[0], unit[0], unit[1], unit[2], shot[7],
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
