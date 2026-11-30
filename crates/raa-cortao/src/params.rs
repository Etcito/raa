//! The CPU parameter derivation: a port of `CORTAOParameters.h` (CORTAO v1.0.3, MIT,
//! Copyright (c) 2026 Daniel Isheden; see `LICENSE-CORTAO`) from RAA matrices, plus the
//! per-sample constants upstream folds into its unrolled loop.
//!
//! RAA's conventions are fixed here: column-major matrices (`Mat4::cols[column][row]`),
//! right-handed view space looking down -Z, texture origin top-left (upstream `flipY`) and
//! standard-Z depth cleared to 1 (sky).

use raa_math::Mat4;

use crate::{CortaoError, MAX_MIPS, MAX_SAMPLES};

/// Byte size of the WGSL `CortaoParams`: 9 vec4 then [`MAX_SAMPLES`] samples of 2 vec4.
pub const PARAMS_SIZE: usize = 144 + MAX_SAMPLES as usize * 32;
/// The frame index wraps here before it is hashed into the random seed (as in GTAO).
const FRAME_WRAP: u64 = 1024;
/// `CORTAO_GOLDEN_ANGLE`.
const GOLDEN_ANGLE: f32 = crate::rules::GOLDEN_ANGLE_F64 as f32;
/// The upstream sample distribution skew (`computeRayOcclusion`).
const SKEW: f32 = 3.5;

/// The tuning of `CORTAOConfigurationParameters`; [`Default`] holds the upstream values.
/// RAA exposes only the radius (`AoDesc::radius_m`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CortaoConfig {
    /// World radius of the occlusion, > 0.
    pub max_radius: f32,
    /// Largest screen radius as a fraction of the screen height, > 0 (perspective only).
    pub max_screen_radius_height_ratio: f32,
    /// Bias of the packed texture mip level.
    pub mip_bias: f32,
    /// Largest occluder enlargement on slopes, >= 1.
    pub max_slope_compensation: f32,
    /// Front/back occluder classification threshold, in `[0, 1]`.
    pub backface_threshold: f32,
    /// Slope compensation of back-facing occluders, in `[0, 1]`.
    pub backface_boost: f32,
    /// Depth rejection of the filter, >= 0.
    pub filter_depth_sensitivity: f32,
    /// Normal rejection of the filter, >= 0.
    pub filter_normal_sensitivity: f32,
}

impl Default for CortaoConfig {
    fn default() -> Self {
        CortaoConfig {
            max_radius: 0.8,
            max_screen_radius_height_ratio: 0.2,
            mip_bias: -4.0,
            max_slope_compensation: 4.0,
            backface_threshold: 0.5,
            backface_boost: 0.0,
            filter_depth_sensitivity: 512.0,
            filter_normal_sensitivity: 128.0,
        }
    }
}

impl CortaoConfig {
    /// Refuses the first non-finite or out-of-range field, naming it.
    pub fn validate(&self) -> Result<(), CortaoError> {
        let checks = [
            ("max_radius", self.max_radius, f32::MIN_POSITIVE, f32::MAX),
            (
                "max_screen_radius_height_ratio",
                self.max_screen_radius_height_ratio,
                f32::MIN_POSITIVE,
                f32::MAX,
            ),
            ("mip_bias", self.mip_bias, f32::MIN, f32::MAX),
            (
                "max_slope_compensation",
                self.max_slope_compensation,
                1.0,
                f32::MAX,
            ),
            ("backface_threshold", self.backface_threshold, 0.0, 1.0),
            ("backface_boost", self.backface_boost, 0.0, 1.0),
            (
                "filter_depth_sensitivity",
                self.filter_depth_sensitivity,
                0.0,
                f32::MAX,
            ),
            (
                "filter_normal_sensitivity",
                self.filter_normal_sensitivity,
                0.0,
                f32::MAX,
            ),
        ];
        for (name, value, min, max) in checks {
            if !(value.is_finite() && (min..=max).contains(&value)) {
                return Err(CortaoError(format!("`{name}` is out of range: {value}")));
            }
        }
        Ok(())
    }
}

/// The camera-dependent constants (`populatePrepassParameters` and
/// `populateMainPassParameters`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CortaoProjection {
    pub orthographic: bool,
    /// Perspective: `linear = 1 / (depth * depth_scale + depth_offset)`; orthographic:
    /// `linear = depth * depth_scale + depth_offset`.
    pub depth_scale: f32,
    pub depth_offset: f32,
    /// Offset of the shaded point along its normal: per unit of linear depth (perspective)
    /// or in world units (orthographic).
    pub normal_bias: f32,
    /// `direction = uv * xy + zw`.
    pub unproject: [f32; 4],
    /// `uv = (xy * view.xy + zw * view.z) / -view.z` (perspective); orthographic uses `xy`.
    pub project: [f32; 4],
    pub max_apparent_radius_coefficient: f32,
    pub mip_bias: f32,
}

impl CortaoProjection {
    /// Derives the constants from the camera's projection and its inverse at `width` x
    /// `height`. Refuses non-finite matrices, sizes outside `1..=65535`, projections with
    /// anything but scale, off-centre offset and depth terms, and a pair that is not inverse.
    pub fn new(
        proj: &Mat4,
        inv_proj: &Mat4,
        width: u32,
        height: u32,
        config: &CortaoConfig,
    ) -> Result<Self, CortaoError> {
        config.validate()?;
        if !(1..=65535).contains(&width) || !(1..=65535).contains(&height) {
            return Err(CortaoError(format!(
                "the resolution must be 1..=65535 per side, got {width}x{height}"
            )));
        }
        let p = &proj.cols;
        let q = &inv_proj.cols;
        if !p.iter().chain(q).flatten().all(|v| v.is_finite()) {
            return Err(CortaoError("the projection matrices must be finite".into()));
        }
        let orthographic = p[2][3] == 0.0 && p[3][3] == 1.0;
        let perspective = p[2][3] == -1.0 && p[3][3] == 0.0;
        // (column, row) pairs that must be zero in the supported forms.
        let shared = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 2), (1, 3)];
        let own = if orthographic {
            [(2, 0), (2, 1)]
        } else {
            [(3, 0), (3, 1)]
        };
        if !(orthographic || perspective) || shared.iter().chain(&own).any(|&(c, r)| p[c][r] != 0.0)
        {
            return Err(CortaoError(
                "unsupported projection: only perspective (w = -z) or orthographic with \
                 scale, offset and depth terms"
                    .into(),
            ));
        }
        let (proj_x, proj_y) = (p[0][0], p[1][1]);
        let (inv_x, inv_y) = (q[0][0], q[1][1]);
        let inverse = |a: f32, b: f32| a > 0.0 && (a * b - 1.0).abs() < 1e-3;
        if !inverse(proj_x, inv_x) || !inverse(proj_y, inv_y) {
            return Err(CortaoError(
                "the x and y scales must be positive and `inv_proj` the inverse of `proj`".into(),
            ));
        }
        let (e, f) = (p[2][2], p[3][2]);
        let (depth_scale, depth_offset) = if orthographic {
            (-1.0 / e, f / e)
        } else {
            (1.0 / f, e / f)
        };
        if !depth_scale.is_finite() || !depth_offset.is_finite() || depth_scale == 0.0 {
            return Err(CortaoError("the projection has no invertible depth".into()));
        }
        let (offset_x, offset_y) = (q[3][0], q[3][1]);
        let max_apparent = inv_y * config.max_screen_radius_height_ratio * 2.0;
        Ok(CortaoProjection {
            orthographic,
            depth_scale,
            depth_offset,
            normal_bias: inv_x / width as f32 * std::f32::consts::SQRT_2,
            unproject: [
                2.0 * inv_x,
                -2.0 * inv_y,
                -inv_x + offset_x,
                inv_y + offset_y,
            ],
            project: [
                0.5 * proj_x,
                -0.5 * proj_y,
                -0.5 + 0.5 * p[2][0],
                -0.5 - 0.5 * p[2][1],
            ],
            max_apparent_radius_coefficient: max_apparent
                / (max_apparent * max_apparent + 1.0).sqrt(),
            mip_bias: (proj_y * height as f32 * 0.5).log2() + config.mip_bias,
        })
    }

    /// The linear view depth of a hardware depth value.
    pub fn linear_depth(&self, depth: f32) -> f32 {
        let linear = depth * self.depth_scale + self.depth_offset;
        if self.orthographic {
            linear
        } else {
            1.0 / linear
        }
    }

    /// `cortao_unproject`: the view position of texture coordinates at a linear depth.
    pub fn unproject(&self, uv: [f32; 2], linear: f32) -> [f32; 3] {
        let u = self.unproject;
        let direction = [uv[0] * u[0] + u[2], uv[1] * u[1] + u[3]];
        let scale = if self.orthographic { 1.0 } else { linear };
        [direction[0] * scale, direction[1] * scale, -linear]
    }
}

/// The constants of occluder sample `index` of `count`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Sample {
    /// Inner spiral position on the unit disk.
    pub inner: [f32; 2],
    /// Outer minus inner position: the dither interpolates along it.
    pub delta: [f32; 2],
    /// Square root of the share of the disk area the sample stands for.
    pub weight: f32,
    /// `log2` of the outer radius, added to the mip bias.
    pub mip: f32,
}

/// The constants of `count` samples; the unused rest of the table is zero.
pub fn sample_table(count: u32) -> Result<[Sample; MAX_SAMPLES as usize], CortaoError> {
    check_samples(count)?;
    let mut table = [Sample::default(); MAX_SAMPLES as usize];
    let inverse = 1.0 / count as f32;
    for (i, sample) in table.iter_mut().take(count as usize).enumerate() {
        let angle = i as f32 * GOLDEN_ANGLE;
        let spiral = [angle.cos(), angle.sin()];
        let inner = (i as f32 * inverse).powf(SKEW * 0.5);
        let outer = ((i + 1) as f32 * inverse).powf(SKEW * 0.5);
        *sample = Sample {
            inner: [spiral[0] * inner, spiral[1] * inner],
            delta: [spiral[0] * (outer - inner), spiral[1] * (outer - inner)],
            weight: (outer * outer - inner * inner).sqrt(),
            mip: outer.log2(),
        };
    }
    Ok(table)
}

/// Refuses a sample count outside `1..=`[`MAX_SAMPLES`].
pub fn check_samples(count: u32) -> Result<(), CortaoError> {
    if (1..=MAX_SAMPLES).contains(&count) {
        Ok(())
    } else {
        Err(CortaoError(format!(
            "`cortaoSamples` must be in 1..={MAX_SAMPLES}, got {count}"
        )))
    }
}

/// Mips of the packed texture at a full resolution: the full chain, at most [`MAX_MIPS`].
pub fn mip_count(width: u32, height: u32) -> u32 {
    (u32::BITS - width.max(height).max(1).leading_zeros()).min(MAX_MIPS)
}

/// The random seed of a frame: a PCG hash of the wrapped frame index, so a capture of a given
/// frame is reproducible.
pub fn frame_seed(frame: u64) -> u32 {
    let state = ((frame % FRAME_WRAP) as u32)
        .wrapping_mul(747_796_405)
        .wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// The AO grid of a frame: one AO texel per `factor` x `factor` pixel block, computed at the
/// pixel `block_offset` inside the block.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CortaoFrame {
    /// Full resolution.
    pub size: (u32, u32),
    /// Pixels per AO texel side, `1..=8`.
    pub factor: u32,
    pub block_offset: [u32; 2],
    /// Occluder samples per pixel, `1..=`[`MAX_SAMPLES`].
    pub samples: u32,
    /// Frame index.
    pub frame: u64,
    /// `AO = 1 - intensity * (1 - visibility^power)`, the output tweak shared with GTAO.
    pub intensity: f32,
    pub power: f32,
}

impl CortaoFrame {
    /// The size of the AO grid.
    pub fn low_size(&self) -> (u32, u32) {
        let factor = self.factor.max(1);
        (self.size.0.div_ceil(factor), self.size.1.div_ceil(factor))
    }
}

/// Writes the WGSL `CortaoParams` of a frame into `out` without allocating a copy of it.
/// Refuses without touching `out`.
pub fn pack_params(
    out: &mut [u8; PARAMS_SIZE],
    proj: &Mat4,
    inv_proj: &Mat4,
    frame: &CortaoFrame,
    config: &CortaoConfig,
) -> Result<(), CortaoError> {
    let (width, height) = frame.size;
    let camera = CortaoProjection::new(proj, inv_proj, width, height, config)?;
    let table = sample_table(frame.samples)?;
    if !(1..=8).contains(&frame.factor) {
        return Err(CortaoError(format!(
            "`scale` must be in 1..=8, got {}",
            frame.factor
        )));
    }
    if frame.block_offset.iter().any(|&o| o >= frame.factor) {
        return Err(CortaoError("the block offset must lie in the block".into()));
    }
    if !(frame.intensity.is_finite() && (0.0..=1.0).contains(&frame.intensity)) {
        return Err(CortaoError(
            "`intensity` must be finite and in [0, 1]".into(),
        ));
    }
    if !(frame.power.is_finite() && frame.power > 0.0 && frame.power <= 8.0) {
        return Err(CortaoError("`power` must be finite and in (0, 8]".into()));
    }
    let low = frame.low_size();
    let mut at = 0;
    let mut word = |bytes: [u8; 4]| {
        out[at..at + 4].copy_from_slice(&bytes);
        at += 4;
    };
    for v in [
        width,
        height,
        mip_count(width, height),
        frame_seed(frame.frame),
        low.0,
        low.1,
        frame.factor,
        frame.samples,
        frame.block_offset[0],
        frame.block_offset[1],
        u32::from(camera.orthographic),
        0,
    ] {
        word(v.to_le_bytes());
    }
    let floats = [
        [
            camera.depth_scale,
            camera.depth_offset,
            camera.normal_bias,
            config.max_radius,
        ],
        camera.unproject,
        camera.project,
        [
            camera.max_apparent_radius_coefficient,
            camera.mip_bias,
            1.0 / config.max_slope_compensation,
            config.backface_threshold,
        ],
        [config.backface_boost, frame.intensity, frame.power, 0.0],
        [
            config.filter_depth_sensitivity,
            config.filter_normal_sensitivity,
            0.0,
            0.0,
        ],
    ];
    for v in floats.into_iter().flatten() {
        word(v.to_le_bytes());
    }
    for s in table {
        for v in [
            s.inner[0], s.inner[1], s.delta[0], s.delta[1], s.weight, s.mip, 0.0, 0.0,
        ] {
            word(v.to_le_bytes());
        }
    }
    Ok(())
}
