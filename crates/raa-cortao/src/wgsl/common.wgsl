// CORTAO for WebGPU: shared declarations of the three modules.
// Derived from the CORTAO Reference Implementation v1.0.3 (CORTAOBase.h),
// https://github.com/theagentd/CORTAO commit 420b168.
// The whole notice is kept in this header so it ships inside every build that embeds the
// shaders (also crates/raa-cortao/LICENSE-CORTAO):
//
// MIT License
//
// Copyright (c) 2026 Daniel Isheden
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// Core WGSL only: no subgroups, no 16-bit types, no samplers and no optional feature.

struct CortaoSample {
    spiral: vec4<f32>,  // inner.xy, outer - inner
    weights: vec4<f32>, // sqrt(area share), log2(outer radius), 0, 0
}

// Written by raa_cortao::params::pack_params.
struct CortaoParams {
    frame: vec4<u32>,     // @0   width, height, mip count, random seed
    grid: vec4<u32>,      // @16  AO grid width, height, pixels per texel, sample count
    place: vec4<u32>,     // @32  pixel offset in the block x, y, orthographic, 0
    depth: vec4<f32>,     // @48  depth scale, depth offset, normal bias, radius
    unproject: vec4<f32>, // @64
    project: vec4<f32>,   // @80
    trace: vec4<f32>,     // @96  max apparent radius coefficient, mip bias,
                          //      1 / max slope compensation, backface threshold
    shade: vec4<f32>,     // @112 backface boost, intensity, power, 0
    blur: vec4<f32>,      // @128 depth sensitivity, normal sensitivity, 0, 0
    samples: array<CortaoSample, 32>, // @144
}

@group(0) @binding(0) var<uniform> cortao: CortaoParams;

// The full-resolution pixel an AO texel is computed at (itself at 1 pixel per texel).
fn cortao_pixel_of(texel: vec2<u32>) -> vec2<u32> {
    return min(texel * cortao.grid.z + cortao.place.xy, cortao.frame.xy - vec2<u32>(1u));
}

fn cortao_seed(coords: vec2<u32>) -> u32 {
    // 1719413 * 929 and 140473 * 2467 * 11.
    let q = coords * vec2<u32>(1597334677u, 3812015801u);
    return q.x ^ q.y;
}

fn cortao_hash(n: u32) -> u32 {
    return n * (n ^ (n >> 15u));
}

fn cortao_unpack16(x: u32) -> vec2<u32> {
    return vec2<u32>(x & 0xFFFFu, x >> 16u);
}

// The loaded normal as upstream requires it: unit length. A zero texel (nothing wrote a
// normal) faces the viewer.
fn cortao_unit_normal(n: vec3<f32>) -> vec3<f32> {
    let length_squared = dot(n, n);
    if (!(length_squared > 1.0e-12)) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return n * inverseSqrt(length_squared);
}
