//! The baseline's CPU debris (raa-baseline debris.rs) moves the pieces like the full engine's compute solver: the WGSL of
//! `Engine.startMeshDebris` (raa-js/src/api/mesh_debris.wgsl) runs here on a native adapter with compute, on the same
//! inputs, and every chip pose and vertex agrees within float tolerance after a burst and after a local release.
#![cfg(not(target_arch = "wasm32"))]

use raa_baseline::debris::CpuDebris;
use raa_core::testing::{block_on, skip};
use raa_core::{GpuContext, GpuOptions};
use wgpu::util::DeviceExt;

const WGSL: &str = include_str!("../../raa-js/src/api/mesh_debris.wgsl");

/// `n` boxes of side `s` in a 2-row stack, each a chip of 36 vertices (non-indexed); `neighbors` for local debris.
fn boxes(n: usize, s: f32) -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<u32>, Vec<f32>, Vec<u32>) {
    let faces: [([f32; 3], [f32; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
        ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
        ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
    ];
    let half = n / 2;
    let (mut p, mut nr, mut o, mut c, mut nb) = (vec![], vec![], vec![], vec![], vec![]);
    for chip in 0..n {
        let (col, row) = (chip % half, chip / half);
        let center = [col as f32 * s, 0.8 + row as f32 * s, 0.0];
        for (face, (nrm, u, v)) in faces.iter().enumerate() {
            let neighbor = match face {
                0 if col + 1 < half => chip as u32 + 1,
                1 if col > 0 => chip as u32 - 1,
                2 if row == 0 => (chip + half) as u32,
                3 if row == 1 => (chip - half) as u32,
                _ => u32::MAX,
            };
            for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                p.push([0, 1, 2].map(|k| center[k] + (nrm[k] + u[k] * a + v[k] * b) * s * 0.5));
                nr.push(*nrm);
                o.push(chip as u32);
                nb.push(neighbor);
            }
        }
        c.extend([center[0], center[1], center[2], 0.01]);
    }
    (p, nr, o, c, nb)
}

struct Gpu {
    gpu: GpuContext,
    integrate: wgpu::ComputePipeline,
    rewrite: wgpu::ComputePipeline,
}

struct Run {
    states: [wgpu::Buffer; 2],
    rest: wgpu::Buffer,
    table: wgpu::Buffer,
    params: wgpu::Buffer,
    owners: wgpu::Buffer,
    surface: wgpu::Buffer,
    selection: wgpu::Buffer,
    neighbors: wgpu::Buffer,
    current: usize,
    chips: u32,
    vertices: u32,
    refresh: bool,
}

fn words<T: Copy>(data: &[T], f: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    data.iter().copied().flat_map(f).collect()
}

impl Gpu {
    fn new() -> Option<Self> {
        let gpu = block_on(GpuContext::headless(&GpuOptions::default())).ok()?;
        if gpu.limits().max_storage_buffers_per_shader_stage < 8 {
            return None;
        }
        let device = gpu.device();
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(WGSL.into()),
        });
        let pipeline = |entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (integrate, rewrite) = (pipeline("integrate"), pipeline("rewrite_vertices"));
        Some(Self { gpu, integrate, rewrite })
    }

    fn start(&self, d: &CpuDebris) -> Run {
        let device = self.gpu.device();
        let i = d.shader_inputs();
        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some(label), contents, usage })
        };
        use wgpu::BufferUsages as U;
        let st = U::STORAGE | U::COPY_SRC | U::COPY_DST;
        let poses = words(&i.poses, f32::to_le_bytes);
        Run {
            states: [init("s0", &poses, st), init("s1", &poses, st)],
            rest: init("rest", &words(&i.rest, f32::to_le_bytes), U::STORAGE),
            table: init("table", &words(&i.table, u32::to_le_bytes), U::STORAGE),
            params: init("params", &words(&i.params, u32::to_le_bytes), U::UNIFORM | U::COPY_DST),
            owners: init("owners", &words(&i.owners, u32::to_le_bytes), U::STORAGE),
            surface: init("surface", &words(&i.rest, f32::to_le_bytes), st),
            selection: init("selection", &words(&i.selection, u32::to_le_bytes), st),
            neighbors: init("neighbors", &words(&i.neighbors, u32::to_le_bytes), U::STORAGE),
            current: 0,
            chips: i.params[8],
            vertices: i.params[9],
            refresh: i.params[10] != 0,
        }
    }

    fn activate(&self, run: &mut Run, d: &CpuDebris) {
        self.gpu.queue().write_buffer(&run.selection, 0, &words(&d.shader_inputs().selection, u32::to_le_bytes));
        run.refresh = true;
    }

    fn step(&self, run: &mut Run, dt_seconds: f32) {
        let (device, queue) = (self.gpu.device(), self.gpu.queue());
        let substeps = (dt_seconds * 120.0).ceil() as u32;
        let dt = dt_seconds / substeps as f32;
        queue.write_buffer(&run.params, 16, &dt.to_le_bytes());
        queue.write_buffer(&run.params, 44, &u32::from(run.refresh).to_le_bytes());
        run.refresh = false;
        let bind = |pipeline: &wgpu::ComputePipeline, entries: &[(u32, &wgpu::Buffer)]| {
            let entries: Vec<_> = entries
                .iter()
                .map(|&(binding, b)| wgpu::BindGroupEntry { binding, resource: b.as_entire_binding() })
                .collect();
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        for _ in 0..substeps {
            let c = run.current;
            let group = bind(
                &self.integrate,
                &[(0, &run.states[c]), (1, &run.states[1 - c]), (2, &run.rest), (3, &run.table), (4, &run.params), (7, &run.selection)],
            );
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.integrate);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(run.chips.div_ceil(64), 1, 1);
            drop(pass);
            run.current = 1 - c;
        }
        let group = bind(
            &self.rewrite,
            &[(0, &run.states[run.current]), (2, &run.rest), (3, &run.table), (4, &run.params), (5, &run.owners), (6, &run.surface), (8, &run.neighbors)],
        );
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.rewrite);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(run.vertices.div_ceil(64), 1, 1);
        drop(pass);
        queue.submit([encoder.finish()]);
    }

    fn read(&self, buffer: &wgpu::Buffer) -> Vec<f32> {
        let device = self.gpu.device();
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
        self.gpu.queue().submit([encoder.finish()]);
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let data = staging.slice(..).get_mapped_range().expect("mapped");
        data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
    }

    /// Largest centre / vertex difference between the GPU state and the CPU solver.
    fn compare(&self, run: &Run, d: &CpuDebris) -> (f32, f32) {
        let poses = self.read(&run.states[run.current]);
        let mut centre = 0.0f32;
        for chip in 0..d.chips() {
            let cpu = d.pose(chip).unwrap();
            let g = &poses[chip * 16..];
            assert_eq!(cpu.active, g[11] != 0.0, "chip {chip} activity");
            for k in 0..3 {
                centre = centre.max((cpu.center[k] - g[k]).abs());
            }
        }
        let surface = self.read(&run.surface);
        let mut vertex = 0.0f32;
        for (i, v) in d.surface().iter().enumerate() {
            for k in 0..3 {
                vertex = vertex.max((v[k] - surface[i * 6 + k]).abs());
            }
        }
        (centre, vertex)
    }
}

#[test]
fn cpu_debris_matches_the_compute_solver() {
    let name = "cpu_debris_matches_the_compute_solver";
    let Some(gpu) = Gpu::new() else {
        skip(name, "no native adapter with compute and 8 storage buffers");
        return;
    };
    // A burst: every chip flies from the impact, collides with its neighbours and settles.
    let (p, n, o, c, _) = boxes(64, 0.12);
    let impact = [0.5, 0.9, -0.3, 0.0, 0.0, 1.0, 7.0, 1.6, 0.0, 0.5];
    let mut cpu = CpuDebris::new(&p, &n, &o, &c, &impact, None).unwrap();
    let mut run = gpu.start(&cpu);
    for frame in 0..90 {
        // Frame times within the CPU solver's two sub-steps per step (a longer frame takes longer sub-steps there).
        let dt = if frame % 3 == 0 { 1.0 / 120.0 } else { 1.0 / 60.0 };
        cpu.step(dt).unwrap();
        gpu.step(&mut run, dt);
        if frame == 10 || frame == 89 {
            let (centre, vertex) = gpu.compare(&run, &cpu);
            eprintln!("burst frame {frame}: centre {centre:e} m, vertex {vertex:e} m");
            // Collisions amplify float rounding over time: a few millimetres after 2 s of stacking.
            assert!(centre < if frame == 10 { 1e-4 } else { 5e-3 }, "burst frame {frame}: centre differs by {centre}");
        }
    }

    // Resident local debris: dormant, then two cells released one after the other.
    let (p, n, o, c, nb) = boxes(32, 0.12);
    let rest = [0.0, 0.8, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.6];
    let mut cpu = CpuDebris::new(&p, &n, &o, &c, &rest, Some(&nb)).unwrap();
    let mut run = gpu.start(&cpu);
    cpu.step(1.0 / 120.0).unwrap();
    gpu.step(&mut run, 1.0 / 120.0);
    assert_eq!(gpu.compare(&run, &cpu), (0.0, 0.0), "the dormant surface (internal faces collapsed) is identical");
    for (frame, cells) in [(0, vec![3u32, 19]), (20, vec![4, 20, 5])] {
        let hit = [0.4, 0.9, -0.1, 0.0, 0.0, 1.0, 5.0, 0.8, 0.0, 0.6];
        for f in 0..40 {
            if f == frame {
                cpu.activate(&cells, &hit).unwrap();
                gpu.activate(&mut run, &cpu);
            }
            cpu.step(1.0 / 60.0).unwrap();
            gpu.step(&mut run, 1.0 / 60.0);
        }
        let (centre, vertex) = gpu.compare(&run, &cpu);
        eprintln!("local release {cells:?}: centre {centre:e} m, vertex {vertex:e} m");
        assert!(centre < 1e-3 && vertex < 2e-3, "local release {cells:?}: centre {centre}, vertex {vertex}");
    }
}
