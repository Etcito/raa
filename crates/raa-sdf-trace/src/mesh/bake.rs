//! Static lighting bake over the shared world-space mesh BVH (`mesh_bake.wgsl`).
//!
//! The editor bakes the lighting of a level for the WebGL2 baseline path (ARCHITECTURE.md S52):
//! per vertex (and per face of a probe's ambient cube) the indirect light the full engine computes
//! (the DDGI probe field, with near-field AO traced here, a sky / bounce estimate where the field
//! has no confidence) and optionally the direct light (sun and local lights with traced
//! visibility). One call bakes one chunk of points; the caller reads the result back.

use raa_core::{GpuContext, RaaError};
use wgpu::{Buffer, BufferUsages as Usage};

use super::MeshTraceScene;
use super::pass::{buffer, buffer_entry};

/// Most points one bake call takes.
pub const LIGHT_BAKE_MAX_POINTS: usize = 262_144;
/// Most local lights one bake call evaluates.
pub const LIGHT_BAKE_MAX_LIGHTS: usize = 4096;
/// Floats per baked point in the read-back buffer: indirect rgb, AO, direct rgb, back-face share.
pub const LIGHT_BAKE_FLOATS: usize = 8;
const PARAMS_BYTES: u64 = 96;
const OPTIONS_BYTES: u64 = 64;
const WORKGROUP: u32 = 64;

/// One local light as the bake evaluates it (S17 descriptor, world space).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightBakeLight {
    /// 0 point, 1 spot, 3 area (a one-sided point at its centre).
    pub kind: u32,
    pub position: [f32; 3],
    pub range: f32,
    /// Colour x intensity.
    pub radiance: [f32; 3],
    /// Unit travel direction (spot, area).
    pub direction: [f32; 3],
    /// Cosines of the outer and inner half-angles (spot).
    pub cos_outer: f32,
    pub cos_inner: f32,
    /// Emitter radius (m): shadow rays are jittered over it and stop short of it.
    pub radius: f32,
}

/// What one bake call computes.
#[derive(Clone, Debug, PartialEq)]
pub struct LightBakeSettings {
    /// Hemisphere rays per point (1..=1024).
    pub samples: u32,
    /// Distance (m) over which a hit darkens the near-field AO.
    pub ao_radius: f32,
    /// Ray origins are pushed this far (m) along the normal.
    pub normal_bias: f32,
    /// Bake the sun's direct light.
    pub sun: bool,
    /// Unit vector toward the sun.
    pub sun_direction: [f32; 3],
    /// Sun colour x intensity.
    pub sun_radiance: [f32; 3],
    /// Half-angle (radians) of the soft sun cone.
    pub sun_angle: f32,
    /// Bake the local lights' direct light.
    pub lights: Vec<LightBakeLight>,
    pub local_lights: bool,
    /// Read the DDGI field (when the buffer is given and active).
    pub ddgi: bool,
    /// Fill what the field does not cover with the sky / bounce estimate.
    pub sky_fill: bool,
    pub sky_zenith: [f32; 3],
    pub sky_horizon: [f32; 3],
    /// Radiance of a surface a sky ray hits.
    pub bounce: [f32; 3],
    /// Length (m) of sky and sun rays.
    pub far: f32,
    pub seed: u32,
}

impl Default for LightBakeSettings {
    fn default() -> Self {
        Self {
            samples: 64,
            ao_radius: 1.5,
            normal_bias: 0.01,
            sun: false,
            sun_direction: [0.0, 1.0, 0.0],
            sun_radiance: [0.0; 3],
            sun_angle: 0.02,
            lights: Vec::new(),
            local_lights: false,
            ddgi: true,
            sky_fill: true,
            sky_zenith: [0.0; 3],
            sky_horizon: [0.0; 3],
            bounce: [0.0; 3],
            far: 500.0,
            seed: 0,
        }
    }
}

impl LightBakeSettings {
    pub fn validate(&self) -> Result<(), RaaError> {
        let invalid = |message: String| RaaError::FrameGraph {
            code: "bake.invalid",
            message,
        };
        if !(1..=1024).contains(&self.samples) {
            return Err(invalid(format!(
                "samples must be in 1..=1024 (got {})",
                self.samples
            )));
        }
        let finite = [self.ao_radius, self.normal_bias, self.sun_angle, self.far]
            .into_iter()
            .chain(self.sun_direction)
            .chain(self.sun_radiance)
            .chain(self.sky_zenith)
            .chain(self.sky_horizon)
            .chain(self.bounce)
            .all(f32::is_finite);
        if !finite {
            return Err(invalid("every number must be finite".into()));
        }
        if self.ao_radius <= 0.0 || self.far <= 0.0 || self.normal_bias < 0.0 {
            return Err(invalid(
                "aoRadius and far must be positive, normalBias not negative".into(),
            ));
        }
        if self.lights.len() > LIGHT_BAKE_MAX_LIGHTS {
            return Err(invalid(format!(
                "at most {LIGHT_BAKE_MAX_LIGHTS} lights (got {})",
                self.lights.len()
            )));
        }
        Ok(())
    }

    fn params_bytes(&self, points: u32) -> Vec<u8> {
        let flags = u32::from(self.sun)
            | (u32::from(self.local_lights && !self.lights.is_empty()) << 1)
            | (u32::from(self.ddgi) << 2)
            | (u32::from(self.sky_fill) << 3);
        let lights = if self.local_lights {
            self.lights.len() as u32
        } else {
            0
        };
        let [sx, sy, sz] = normalized(self.sun_direction);
        let mut bytes = Vec::with_capacity(PARAMS_BYTES as usize);
        for word in [points, self.samples, lights, flags] {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        let rows: [[f32; 4]; 5] = [
            [sx, sy, sz, self.sun_angle.clamp(0.0, 0.5).cos()],
            [
                self.sun_radiance[0],
                self.sun_radiance[1],
                self.sun_radiance[2],
                self.ao_radius,
            ],
            [
                self.sky_zenith[0],
                self.sky_zenith[1],
                self.sky_zenith[2],
                self.normal_bias,
            ],
            [
                self.sky_horizon[0],
                self.sky_horizon[1],
                self.sky_horizon[2],
                self.far,
            ],
            [
                self.bounce[0],
                self.bounce[1],
                self.bounce[2],
                f32::from_bits(self.seed),
            ],
        ];
        for value in rows.iter().flatten() {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    fn light_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(64 * self.lights.len().max(1));
        for l in &self.lights {
            let [dx, dy, dz] = normalized(l.direction);
            let rows: [[f32; 4]; 4] = [
                [l.position[0], l.position[1], l.position[2], l.range],
                [l.radiance[0], l.radiance[1], l.radiance[2], l.kind as f32],
                [dx, dy, dz, l.cos_outer],
                [l.cos_inner, l.radius, 0.0, 0.0],
            ];
            for value in rows.iter().flatten() {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        }
        if bytes.is_empty() {
            bytes.resize(64, 0);
        }
        bytes
    }
}

fn normalized(v: [f32; 3]) -> [f32; 3] {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if length > 1e-12 {
        v.map(|c| c / length)
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Packs `[px, py, pz, nx, ny, nz]` per point into the kernel's two vec4 per point.
pub fn pack_points(points: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(points.len() / 6 * 32);
    for p in points.chunks_exact(6) {
        for value in [p[0], p[1], p[2], 0.0, p[3], p[4], p[5], 0.0] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

pub(super) struct Kernel {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    empty_field: Buffer,
}

/// A submitted bake: map `readback` (LIGHT_BAKE_FLOATS f32 per point) after the queue ran.
pub struct LightBakeSubmission {
    pub readback: Buffer,
    pub points: u32,
    /// Triangles of the traced BVH.
    pub triangles: u32,
    /// Whether the DDGI field was read.
    pub ddgi: bool,
}

pub(crate) fn bake_module() -> String {
    format!(
        "{}\n{}\n{}\n{}\n{}\n{}",
        include_str!("../wgsl/ray_interval.wgsl"),
        include_str!("../wgsl/mesh_traversal.wgsl"),
        raa_shader::SPHERICAL_CUBE_WGSL,
        raa_shader::SPHERICAL_GI_WGSL,
        raa_shader::DDGI_GI_WGSL,
        include_str!("../wgsl/mesh_bake.wgsl"),
    )
}

fn kernel(device: &wgpu::Device) -> Kernel {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bake.lighting"),
        source: wgpu::ShaderSource::Wgsl(bake_module().into()),
    });
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let buf = |ty| wgpu::BindingType::Buffer {
        ty,
        has_dynamic_offset: false,
        min_binding_size: None,
    };
    let read = buf(wgpu::BufferBindingType::Storage { read_only: true });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bake.lighting"),
        entries: &[
            entry(0, buf(wgpu::BufferBindingType::Uniform)),
            entry(1, buf(wgpu::BufferBindingType::Uniform)),
            entry(2, read),
            entry(3, read),
            entry(4, read),
            entry(
                5,
                buf(wgpu::BufferBindingType::Storage { read_only: false }),
            ),
            entry(6, read),
            entry(7, read),
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("bake.lighting"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("bake.lighting"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("bake_points"),
        compilation_options: Default::default(),
        cache: None,
    });
    // Zero rows: raa_ddgi_active() is false (row 3 holds no magic).
    let empty_field = buffer(
        device,
        "bake.lighting.no_field",
        256,
        Usage::STORAGE | Usage::COPY_DST,
    );
    Kernel {
        pipeline,
        layout,
        empty_field,
    }
}

impl MeshTraceScene {
    /// Bakes `points` (`[px, py, pz, nx, ny, nz]` each, world space) against the current trace
    /// geometry (update it first) and submits the work. `field`: the DDGI probe buffer, if any.
    pub fn bake_lighting(
        &mut self,
        gpu: &GpuContext,
        points: &[f32],
        settings: &LightBakeSettings,
        field: Option<&Buffer>,
    ) -> Result<LightBakeSubmission, RaaError> {
        settings.validate()?;
        let invalid = |message: String| RaaError::FrameGraph {
            code: "bake.invalid",
            message,
        };
        if points.len() % 6 != 0 {
            return Err(invalid(
                "points holds 6 floats per point (position, normal)".into(),
            ));
        }
        let count = points.len() / 6;
        if count == 0 || count > LIGHT_BAKE_MAX_POINTS {
            return Err(invalid(format!(
                "a bake call takes 1..={LIGHT_BAKE_MAX_POINTS} points (got {count})"
            )));
        }
        if !points.iter().all(|v| v.is_finite()) {
            return Err(invalid("points must be finite".into()));
        }
        let triangles = self.geometry.count();
        let geometry = self.geometry_buffers(gpu);
        let device = gpu.device();
        let queue = gpu.queue();
        let kernel = self.bake_kernel.get_or_insert_with(|| kernel(device));
        let params = buffer(
            device,
            "bake.lighting.params",
            PARAMS_BYTES,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        queue.write_buffer(&params, 0, &settings.params_bytes(count as u32));
        let options = buffer(
            device,
            "bake.lighting.options",
            OPTIONS_BYTES,
            Usage::UNIFORM | Usage::COPY_DST,
        );
        let mut option_bytes = vec![0u8; OPTIONS_BYTES as usize];
        option_bytes[..4].copy_from_slice(&triangles.to_le_bytes());
        queue.write_buffer(&options, 0, &option_bytes);
        let packed = pack_points(points);
        let input = buffer(
            device,
            "bake.lighting.points",
            packed.len() as u64,
            Usage::STORAGE | Usage::COPY_DST,
        );
        queue.write_buffer(&input, 0, &packed);
        let out_bytes = (count * LIGHT_BAKE_FLOATS * 4) as u64;
        let output = buffer(
            device,
            "bake.lighting.output",
            out_bytes,
            Usage::STORAGE | Usage::COPY_SRC,
        );
        let light_bytes = settings.light_bytes();
        let lights = buffer(
            device,
            "bake.lighting.lights",
            light_bytes.len() as u64,
            Usage::STORAGE | Usage::COPY_DST,
        );
        queue.write_buffer(&lights, 0, &light_bytes);
        let readback = buffer(
            device,
            "bake.lighting.readback",
            out_bytes,
            Usage::MAP_READ | Usage::COPY_DST,
        );
        let ddgi = settings.ddgi && field.is_some();
        let field = field.filter(|_| settings.ddgi).unwrap_or(&kernel.empty_field);
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake.lighting"),
            layout: &kernel.layout,
            entries: &[
                buffer_entry(0, &params),
                buffer_entry(1, &options),
                buffer_entry(2, &geometry[0]),
                buffer_entry(3, &geometry[1]),
                buffer_entry(4, &input),
                buffer_entry(5, &output),
                buffer_entry(6, field),
                buffer_entry(7, &lights),
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("bake.lighting"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bake.lighting"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, &group, &[]);
            let groups = (count as u32).div_ceil(WORKGROUP);
            let x = groups.min(32_768);
            pass.dispatch_workgroups(x, groups.div_ceil(x), 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, out_bytes);
        queue.submit([encoder.finish()]);
        Ok(LightBakeSubmission {
            readback,
            points: count as u32,
            triangles,
            ddgi,
        })
    }

    /// Frees the trace geometry's GPU buffers when no pass needs them (after a bake).
    pub fn release_idle_geometry(&mut self) {
        self.release_gpu_geometry_if_idle();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bake_module_validates() {
        raa_shader::Composer::validate(&bake_module()).expect("bake WGSL");
    }

    #[test]
    fn params_layout_is_96_bytes_and_flags_follow_settings() {
        let mut s = LightBakeSettings {
            sun: true,
            ..Default::default()
        };
        let bytes = s.params_bytes(10);
        assert_eq!(bytes.len() as u64, PARAMS_BYTES);
        let flags = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        assert_eq!(flags, 1 | 4 | 8);
        s.local_lights = true;
        s.lights.push(LightBakeLight {
            kind: 0,
            position: [0.0; 3],
            range: 4.0,
            radiance: [1.0; 3],
            direction: [0.0, -1.0, 0.0],
            cos_outer: 0.5,
            cos_inner: 0.7,
            radius: 0.1,
        });
        let bytes = s.params_bytes(10);
        assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 1);
        assert_eq!(u32::from_le_bytes(bytes[12..16].try_into().unwrap()), 1 | 2 | 4 | 8);
        assert_eq!(s.light_bytes().len(), 64);
    }

    #[test]
    fn settings_refuse_bad_values() {
        assert!(LightBakeSettings::default().validate().is_ok());
        for bad in [
            LightBakeSettings {
                samples: 0,
                ..Default::default()
            },
            LightBakeSettings {
                ao_radius: 0.0,
                ..Default::default()
            },
            LightBakeSettings {
                far: f32::NAN,
                ..Default::default()
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn points_pack_to_two_vec4() {
        let bytes = pack_points(&[1.0, 2.0, 3.0, 0.0, 1.0, 0.0]);
        assert_eq!(bytes.len(), 32);
        assert_eq!(f32::from_le_bytes(bytes[16..20].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(bytes[20..24].try_into().unwrap()), 1.0);
    }
}
