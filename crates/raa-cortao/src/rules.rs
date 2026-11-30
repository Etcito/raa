//! CPU forms of the packing, sampling and resolve rules of the WGSL port (`CORTAOBase.h`,
//! `CORTAOPrepass.h`, `CORTAOMainPass.h`; MIT, Copyright (c) 2026 Daniel Isheden; see
//! `LICENSE-CORTAO`). The shaders do not call them; they state the contract in a form the CPU
//! tests can check.

use crate::{PACKED_NORMAL_BITS, RAY_COUNT, lut};

/// `PI * (3 - sqrt(5))`, as the table generator computes it.
pub const GOLDEN_ANGLE_F64: f64 = 2.399_963_229_728_653_5;

const COMPONENT_BITS: u32 = PACKED_NORMAL_BITS / 2;
const COMPONENT_MASK: u32 = (1 << COMPONENT_BITS) - 1;
const COMPONENT_MAX: u32 = COMPONENT_MASK >> 1;
/// The low bits of a packed texel that hold the normal.
pub const NORMAL_MASK: u32 = (1 << PACKED_NORMAL_BITS) - 1;

/// `cortao_encodeNormal`: the dithered sphere-map code of a unit view-space normal.
pub fn encode_normal(n: [f32; 3], dither: [f32; 2]) -> u32 {
    let scale = 1.0 / (n[2] * 2.0 + 2.0).max(1e-8).sqrt();
    let code = |v: f32, d: f32| (v * scale * COMPONENT_MAX as f32 + d).floor() as i32 as u32;
    (code(n[0], dither[0]) & COMPONENT_MASK)
        | ((code(n[1], dither[1]) & COMPONENT_MASK) << COMPONENT_BITS)
}

/// `cortao_decodeNormal`: the normal of the low bits of a packed texel.
pub fn decode_normal(packed: u32) -> [f32; 3] {
    let signed = |offset: u32| {
        let shift = 32 - COMPONENT_BITS;
        (((packed >> offset) as i32) << shift) >> shift
    };
    let ex = signed(0) as f32 / COMPONENT_MAX as f32;
    let ey = signed(COMPONENT_BITS) as f32 / COMPONENT_MAX as f32;
    let z = 1.0 - ex * ex - ey * ey;
    let mul = 2.0 * z.max(0.0).sqrt();
    [ex * mul, ey * mul, z * 2.0 - 1.0]
}

/// A packed texel: the f32 bits of the linear depth with the normal code in the low bits.
pub fn pack_texel(linear_depth: f32, normal_code: u32) -> u32 {
    (linear_depth.to_bits() & !NORMAL_MASK) | (normal_code & NORMAL_MASK)
}

/// The linear depth the main and filter passes read from a packed texel (normal bits
/// included, as upstream).
pub fn unpack_depth(packed: u32) -> f32 {
    f32::from_bits(packed)
}

/// The prepass mip rule: whether the texel at `pixel` of mip `level - 1` is the one of its
/// 2x2 block that moves to mip `level` (1..8) for this frame seed. A rotated-grid point
/// subsample: values are never averaged.
pub fn moves_to_mip(pixel: [u32; 2], level: u32, seed: u32) -> bool {
    let next = [pixel[0] >> 1, pixel[1] >> 1];
    let dither = [seed >> (level * 2), seed >> (level * 2 + 1)];
    ((pixel[0] ^ next[1] ^ dither[0]) | (pixel[1] ^ next[0] ^ dither[1])) & 1 == 0
}

/// The table entry the main pass reads for an occluder at unit tangent-space `direction` with
/// normalised `radius`: nearest texel, clamped to the edge. `None` where the sphere map is
/// singular (the shader then contributes no ray).
pub fn table_index(direction: [f32; 3], radius: f32) -> Option<usize> {
    if direction[2] <= -0.99 {
        return None;
    }
    let mul = 1.0 / (direction[2] * 8.0 + 8.0).sqrt();
    let coords = [
        direction[0] * mul + 0.5,
        direction[1] * mul + 0.5,
        radius * 0.5f32.sqrt(),
    ];
    let dims = [
        lut::DIRECTION_RESOLUTION,
        lut::DIRECTION_RESOLUTION,
        lut::RADIUS_RESOLUTION,
    ];
    let texel: [usize; 3] = std::array::from_fn(|i| {
        (coords[i] * dims[i] as f32)
            .floor()
            .clamp(0.0, (dims[i] - 1) as f32) as usize
    });
    let side = lut::DIRECTION_RESOLUTION as usize;
    Some((texel[2] * side + texel[1]) * side + texel[0])
}

/// `cortao_resolveOcclusion`: the visibility, 1 minus the fraction of blocked rays. The rays
/// are cosine distributed, so this is the cosine-weighted ambient visibility.
pub fn visibility(ray_bits: u32) -> f32 {
    1.0 - ray_bits.count_ones() as f32 / RAY_COUNT as f32
}
