//! The occluder lookup table: a port of `utils/generators/OccluderLookupTableGenerator.py`
//! (CORTAO v1.0.1, MIT, Copyright (c) 2026 Daniel Isheden; see `LICENSE-CORTAO`).
//!
//! The table is the upstream recommendation for 16 rays, `24x24x16x16_R16_UINT`. x and y are
//! the sphere-map coordinates of an occluder direction in the ray tangent space, z is the
//! occluder radius over `[0, sqrt(2)]`; bit i of an entry says that the occluder blocks ray i.
//! It is generated here (binary assets stay out of the repository) with the generator's f64
//! arithmetic; `tests/core.rs` pins the bytes to the shipped upstream file.

use crate::RAY_COUNT;
use crate::rules::GOLDEN_ANGLE_F64;

/// Entries along each sphere-map axis.
pub const DIRECTION_RESOLUTION: u32 = 24;
/// Radius slices.
pub const RADIUS_RESOLUTION: u32 = 16;
/// Entries of the table.
pub const LEN: usize = (DIRECTION_RESOLUTION * DIRECTION_RESOLUTION * RADIUS_RESOLUTION) as usize;

/// The unit direction of ray `index`: a golden-angle spiral on the unit disk lifted onto the
/// hemisphere, so every ray has the same cosine-weighted measure (`cortao_rayDirection`).
pub fn ray_direction(index: u32) -> [f64; 3] {
    let angle = f64::from(index) * GOLDEN_ANGLE_F64;
    let radius = ((f64::from(index) + 0.5) / f64::from(RAY_COUNT)).sqrt();
    let x = angle.cos() * radius;
    let y = angle.sin() * radius;
    [x, y, (1.0 - x * x - y * y).sqrt()]
}

/// The direction stored at sphere-map coordinates `(x, y)` in `[0, 1]`.
pub fn decode_sphere_map(x: f64, y: f64) -> [f64; 3] {
    let ex = x * 2.0 - 1.0;
    let ey = y * 2.0 - 1.0;
    let z = (1.0 - ex * ex - ey * ey).max(0.0);
    let mul = 2.0 * z.sqrt();
    [ex * mul, ey * mul, z * 2.0 - 1.0]
}

/// The radius at the centre of radius slice `slice`.
pub fn slice_radius(slice: u32) -> f64 {
    2.0f64.sqrt() * (f64::from(slice) + 0.5) / f64::from(RADIUS_RESOLUTION)
}

/// The table, x fastest then y then radius slice. In every slice each ray is also set in the
/// entry whose direction is closest to it, so no ray can be missed by every small occluder.
pub fn occluder_table() -> Vec<u16> {
    let rays: [[f64; 3]; RAY_COUNT as usize] = std::array::from_fn(|i| ray_direction(i as u32));
    let side = DIRECTION_RESOLUTION;
    let mut out = Vec::with_capacity(LEN);
    for slice in 0..RADIUS_RESOLUTION {
        let radius = slice_radius(slice);
        // The cosine of the cone whose cap area matches the occluder disk.
        let cos_angle = 1.0 - radius * radius * 0.5;
        let mut closest = [(0usize, -1.0f64); RAY_COUNT as usize];
        let base = out.len();
        for y in 0..side {
            for x in 0..side {
                let d = decode_sphere_map(
                    (f64::from(x) + 0.5) / f64::from(side),
                    (f64::from(y) + 0.5) / f64::from(side),
                );
                let mut bits = 0u16;
                if d[2] != -1.0 {
                    for (i, ray) in rays.iter().enumerate() {
                        let c = d[0] * ray[0] + d[1] * ray[1] + d[2] * ray[2];
                        if c > closest[i].1 {
                            closest[i] = (out.len() - base, c);
                        }
                        if c > cos_angle {
                            bits |= 1 << i;
                        }
                    }
                }
                out.push(bits);
            }
        }
        for (i, (index, _)) in closest.iter().enumerate() {
            out[base + index] |= 1 << i;
        }
    }
    out
}

/// [`occluder_table`] as little-endian `r16uint` texture data.
pub fn occluder_table_bytes() -> Vec<u8> {
    occluder_table()
        .into_iter()
        .flat_map(u16::to_le_bytes)
        .collect()
}
