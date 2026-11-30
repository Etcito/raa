// CORTAO spatial filter, occlusion only: port of CORTAOFilterPass.h with CORTAO_LARGE_FILTER 1
// and CORTAO_FILTER_SYMMETRY 1, the configuration of both upstream reference integrations (MIT,
// Copyright (c) 2026 Daniel Isheden). One thread filters a 2x2 block from 13 symmetric taps;
// each tap is a gather, written here as 4 loads with a 0 border. The weights reject
// depth off the centre plane and normal differences.
// The filter works on the AO grid: its guide for a texel is the packed mip 0 value of the
// pixel the texel was computed at (the texel itself at 1 pixel per texel).

@group(0) @binding(1) var packed_tex: texture_2d<u32>;
@group(0) @binding(2) var raw_tex: texture_2d<f32>;
@group(0) @binding(3) var out_blur: texture_storage_2d<r32float, write>;
@group(0) @binding(4) var out_ao: texture_storage_2d<rgba16float, write>;

fn cortao_inside(texel: vec2<i32>) -> bool {
    return all(texel >= vec2<i32>(0)) && all(texel < vec2<i32>(cortao.grid.xy));
}

fn cortao_guide(texel: vec2<i32>) -> u32 {
    if (!cortao_inside(texel)) {
        return 0u;
    }
    let pixel = cortao_pixel_of(vec2<u32>(texel));
    return textureLoad(packed_tex, vec2<i32>(pixel), 0).r;
}

fn cortao_raw(texel: vec2<i32>) -> f32 {
    if (!cortao_inside(texel)) {
        return 0.0;
    }
    return textureLoad(raw_tex, texel, 0).r;
}

// textureGather order around the texel corner `corner`: (-1, 0), (0, 0), (0, -1), (-1, -1).
fn cortao_gather_guide(corner: vec2<i32>) -> vec4<u32> {
    return vec4<u32>(
        cortao_guide(corner + vec2<i32>(-1, 0)),
        cortao_guide(corner),
        cortao_guide(corner + vec2<i32>(0, -1)),
        cortao_guide(corner + vec2<i32>(-1, -1)),
    );
}

fn cortao_gather_raw(corner: vec2<i32>) -> vec4<f32> {
    return vec4<f32>(
        cortao_raw(corner + vec2<i32>(-1, 0)),
        cortao_raw(corner),
        cortao_raw(corner + vec2<i32>(0, -1)),
        cortao_raw(corner + vec2<i32>(-1, -1)),
    );
}

fn cortao_normal_x(packed: vec4<u32>) -> vec4<i32> {
    return extractBits(bitcast<vec4<i32>>(packed), 0u, 5u);
}

fn cortao_normal_y(packed: vec4<u32>) -> vec4<i32> {
    return extractBits(bitcast<vec4<i32>>(packed), 5u, 5u);
}

struct CortaoWeights {
    depth_mul: vec4<f32>,
    depth_offset: f32,
    delta_x: vec4<f32>,
    delta_y: vec4<f32>,
    normal_x: vec4<i32>,
    normal_y: vec4<i32>,
    normal_error_mul: f32,
}

fn cortao_weight(w: CortaoWeights, packed: vec4<u32>, offset: vec2<i32>) -> vec4<f32> {
    let depth = bitcast<vec4<f32>>(packed) * w.depth_mul + vec4<f32>(w.depth_offset);
    var error = abs(w.delta_x * f32(offset.x) + w.delta_y * f32(offset.y) + depth);
    let dx = cortao_normal_x(packed) - w.normal_x;
    let dy = cortao_normal_y(packed) - w.normal_y;
    error = vec4<f32>(dx * dx + dy * dy) * w.normal_error_mul + error;
    return exp2(-error);
}

@compute @workgroup_size(8, 8)
fn cortao_filter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let size = cortao.grid.xy;
    let corner_u = gid.xy * 2u + vec2<u32>(1u);
    // ">" is correct: texel corner - 1 is written too.
    if (corner_u.x > size.x || corner_u.y > size.y) {
        return;
    }
    let corner = vec2<i32>(corner_u);
    let center = cortao_gather_guide(corner);
    var filtered = vec4<f32>(1.0);
    if (any(center != vec4<u32>(0u))) {
        let center_depth = bitcast<vec4<f32>>(center);
        // A sky lane keeps depth 0 in the slopes; its own result is replaced by 1 below.
        let inverse_depth = vec4<f32>(1.0)
            / select(center_depth, vec4<f32>(1.0), center == vec4<u32>(0u));
        let sensitivity = cortao.blur.x;
        var w: CortaoWeights;
        w.depth_mul = inverse_depth * sensitivity;
        w.depth_offset = -sensitivity;
        w.delta_x = (center_depth.xxww - center_depth.yyzz) * inverse_depth * sensitivity;
        w.delta_y = (center_depth.wzzw - center_depth.xyyx) * inverse_depth * sensitivity;
        w.normal_x = cortao_normal_x(center);
        w.normal_y = cortao_normal_y(center);
        w.normal_error_mul = cortao.blur.y * (1.0 / 32.0);

        var sum = cortao_gather_raw(corner);
        var weight_sum = vec4<f32>(1.0);
        var offsets = array<vec2<i32>, 6>(
            vec2<i32>(3, 0), vec2<i32>(6, 0), vec2<i32>(3, 3),
            vec2<i32>(0, 3), vec2<i32>(0, 6), vec2<i32>(3, -3),
        );
        for (var i = 0u; i < 6u; i = i + 1u) {
            let offset = offsets[i];
            let a = cortao_weight(w, cortao_gather_guide(corner - offset), -offset);
            let b = cortao_weight(w, cortao_gather_guide(corner + offset), offset);
            let weight = min(a, b);
            weight_sum = weight * 2.0 + weight_sum;
            sum = cortao_gather_raw(corner - offset) * weight + sum;
            sum = cortao_gather_raw(corner + offset) * weight + sum;
        }
        filtered = sum / weight_sum;
    }
    var texels = array<vec2<i32>, 4>(
        corner + vec2<i32>(-1, 0),
        corner,
        corner + vec2<i32>(0, -1),
        corner + vec2<i32>(-1, -1),
    );
    for (var i = 0u; i < 4u; i = i + 1u) {
        let texel = texels[i];
        if (!cortao_inside(texel)) {
            continue;
        }
        // Sky is unoccluded.
        var ao = 1.0;
        if (center[i] != 0u) {
            ao = clamp(filtered[i], 0.0, 1.0);
        }
        textureStore(out_blur, texel, vec4<f32>(ao));
        textureStore(out_ao, texel, vec4<f32>(ao, 0.0, 0.0, 1.0));
    }
}
