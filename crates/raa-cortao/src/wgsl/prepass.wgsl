// CORTAO prepass: linear depth and a dithered 10-bit sphere-map normal in one u32, and its
// point-subsampled mips. Port of CORTAOPrepass.h and cortao_encodeNormal (MIT, Copyright (c)
// 2026 Daniel Isheden). Upstream writes 8 mips in one dispatch; WebGPU guarantees 4 storage
// textures per stage, so `cortao_prepass` writes mips 0..3 and `cortao_prepass_tail` carries
// the same per-texel chain from mip 3 to mips 4..7. RAA depth is standard Z: sky is 1.

@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var normal_tex: texture_2d<f32>;
@group(0) @binding(3) var mip0: texture_storage_2d<r32uint, write>;
@group(0) @binding(4) var mip1: texture_storage_2d<r32uint, write>;
@group(0) @binding(5) var mip2: texture_storage_2d<r32uint, write>;
@group(0) @binding(6) var mip3: texture_storage_2d<r32uint, write>;
@group(0) @binding(7) var source_mip3: texture_2d<u32>;
@group(0) @binding(8) var mip4: texture_storage_2d<r32uint, write>;
@group(0) @binding(9) var mip5: texture_storage_2d<r32uint, write>;
@group(0) @binding(10) var mip6: texture_storage_2d<r32uint, write>;
@group(0) @binding(11) var mip7: texture_storage_2d<r32uint, write>;

const CORTAO_NORMAL_MASK: u32 = 1023u;

fn cortao_encode_normal(n: vec3<f32>, dither: vec2<f32>) -> u32 {
    let encoded = n.xy * inverseSqrt(max(n.z * 2.0 + 2.0, 1.0e-8));
    let values = vec2<i32>(floor(encoded * 15.0 + dither));
    return (u32(values.x) & 31u) | ((u32(values.y) & 31u) << 5u);
}

// One step of the mip chain: moves `pixel` from mip `level - 1` to `level`. False when the
// chain ends: past the last mip, not the texel its 2x2 block selects, or outside the mip.
fn cortao_advance(
    pixel: ptr<function, vec2<u32>>,
    size: ptr<function, vec2<u32>>,
    level: u32,
) -> bool {
    let current = *pixel;
    let next = current >> vec2<u32>(1u);
    let seed = cortao.frame.w;
    let dither = vec2<u32>(seed >> (level * 2u), seed >> (level * 2u + 1u));
    let wrong = (((current.x ^ next.y ^ dither.x) | (current.y ^ next.x ^ dither.y)) & 1u) != 0u;
    *pixel = next;
    *size = max(*size >> vec2<u32>(1u), vec2<u32>(1u));
    return level < cortao.frame.z && !wrong && next.x < (*size).x && next.y < (*size).y;
}

@compute @workgroup_size(8, 8)
fn cortao_prepass(@builtin(global_invocation_id) gid: vec3<u32>) {
    let resolution = cortao.frame.xy;
    if (gid.x >= resolution.x || gid.y >= resolution.y) {
        return;
    }
    let coord = vec2<i32>(gid.xy);
    let d = textureLoad(depth_tex, coord, 0);
    var packed = 0u;
    if (d < 1.0) {
        var linear = d * cortao.depth.x + cortao.depth.y;
        if (cortao.place.z == 0u) {
            linear = 1.0 / linear;
        }
        let normal = cortao_unit_normal(textureLoad(normal_tex, coord, 0).xyz);
        let seed = cortao_hash(cortao_seed(gid.xy) + cortao.frame.w);
        let dither = vec2<f32>(cortao_unpack16(seed)) * (1.0 / 65535.0);
        packed = (bitcast<u32>(linear) & ~CORTAO_NORMAL_MASK)
            | (cortao_encode_normal(normal, dither) & CORTAO_NORMAL_MASK);
    }
    let texel = vec4<u32>(packed, 0u, 0u, 0u);
    textureStore(mip0, coord, texel);
    var pixel = gid.xy;
    var size = resolution;
    if (!cortao_advance(&pixel, &size, 1u)) {
        return;
    }
    textureStore(mip1, vec2<i32>(pixel), texel);
    if (!cortao_advance(&pixel, &size, 2u)) {
        return;
    }
    textureStore(mip2, vec2<i32>(pixel), texel);
    if (!cortao_advance(&pixel, &size, 3u)) {
        return;
    }
    textureStore(mip3, vec2<i32>(pixel), texel);
}

// Dispatched over the size of mip 3, only when the texture has more than 4 mips.
@compute @workgroup_size(8, 8)
fn cortao_prepass_tail(@builtin(global_invocation_id) gid: vec3<u32>) {
    var size = max(cortao.frame.xy >> vec2<u32>(3u), vec2<u32>(1u));
    if (gid.x >= size.x || gid.y >= size.y) {
        return;
    }
    let texel = vec4<u32>(textureLoad(source_mip3, vec2<i32>(gid.xy), 0).r, 0u, 0u, 0u);
    var pixel = gid.xy;
    if (!cortao_advance(&pixel, &size, 4u)) {
        return;
    }
    textureStore(mip4, vec2<i32>(pixel), texel);
    if (!cortao_advance(&pixel, &size, 5u)) {
        return;
    }
    textureStore(mip5, vec2<i32>(pixel), texel);
    if (!cortao_advance(&pixel, &size, 6u)) {
        return;
    }
    textureStore(mip6, vec2<i32>(pixel), texel);
    if (!cortao_advance(&pixel, &size, 7u)) {
        return;
    }
    textureStore(mip7, vec2<i32>(pixel), texel);
}
