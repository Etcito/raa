// CORTAO main pass: ray traces 16 rays per pixel against circular occluders taken from the
// packed depth and normal mips. Port of CORTAOMainPass.h and cortao_decodeNormal with
// CORTAO_RAY_COUNT 16 and CORTAO_OCCLUDER_LOOKUP_TABLE 1, perspective and orthographic, occlusion
// output only (MIT, Copyright (c) 2026 Daniel Isheden). Output: 1 = unoccluded.

@group(0) @binding(1) var packed_tex: texture_2d<u32>;
@group(0) @binding(2) var normal_tex: texture_2d<f32>;
@group(0) @binding(3) var occluder_lut: texture_3d<u32>;
@group(0) @binding(4) var out_raw: texture_storage_2d<r32float, write>;

const CORTAO_PI2: f32 = 6.283185307179586;

// textureLod through a nearest, border-0 sampler, which WebGPU lacks for integer textures:
// the nearest mip, the containing texel, 0 outside the image (and for a NaN coordinate).
fn cortao_sample_packed(uv: vec2<f32>, mip: f32) -> u32 {
    let level = i32(clamp(floor(mip + 0.5), 0.0, f32(cortao.frame.z - 1u)));
    let size = vec2<f32>(textureDimensions(packed_tex, level));
    let at = floor(uv * size);
    if (!(all(at >= vec2<f32>(0.0)) && all(at < size))) {
        return 0u;
    }
    return textureLoad(packed_tex, vec2<i32>(at), level).r;
}

// Nearest, clamp-to-edge lookup of the 24x24x16 occluder table.
fn cortao_lookup(coords: vec3<f32>) -> u32 {
    let size = vec3<f32>(textureDimensions(occluder_lut));
    let at = clamp(floor(coords * size), vec3<f32>(0.0), size - vec3<f32>(1.0));
    return textureLoad(occluder_lut, vec3<i32>(at), 0).r;
}

fn cortao_decode_normal(packed: u32) -> vec3<f32> {
    let bits = bitcast<i32>(packed);
    let e = vec2<f32>(
        f32(extractBits(bits, 0u, 5u)),
        f32(extractBits(bits, 5u, 5u)),
    ) * (1.0 / 15.0);
    let z = 1.0 - e.x * e.x - e.y * e.y;
    return vec3<f32>(e * (2.0 * sqrt(max(z, 0.0))), z * 2.0 - 1.0);
}

fn cortao_unproject(uv: vec2<f32>, linear: f32) -> vec3<f32> {
    let direction = uv * cortao.unproject.xy + cortao.unproject.zw;
    if (cortao.place.z != 0u) {
        return vec3<f32>(direction, -linear);
    }
    return vec3<f32>(direction, -1.0) * linear;
}

// Frisvad's basis as upstream writes it, with the pole at z = -1 guarded.
fn cortao_basis(n: vec3<f32>) -> mat2x3<f32> {
    let a = 1.0 / max(1.0 + n.z, 1.0e-6);
    let b = n.x * n.y * a;
    return mat2x3<f32>(
        vec3<f32>(n.x * n.x * a - 1.0, b, n.x),
        vec3<f32>(b, n.y * n.y * a - 1.0, n.y),
    );
}

// The blocked rays of the pixel at `view_position`: the OR of the table masks of every sample
// inside the hemisphere.
fn cortao_ray_occlusion(
    dither: f32,
    offset_transform: mat3x3<f32>,
    tangent_space: mat3x3<f32>,
    mip_bias: f32,
    view_position: vec3<f32>,
    normal: vec3<f32>,
    view_direction: vec3<f32>,
    max_radius: f32,
) -> u32 {
    var ray_bits = 0u;
    let count = cortao.grid.w;
    for (var i = 0u; i < count; i = i + 1u) {
        let spiral = cortao.samples[i].spiral;
        let weights = cortao.samples[i].weights;
        let sample_offset = spiral.zw * dither + spiral.xy;
        let projected = offset_transform * vec3<f32>(sample_offset, 1.0);
        var sample_coords = projected.xy;
        if (cortao.place.z == 0u) {
            sample_coords = sample_coords / projected.z;
        }
        let packed = cortao_sample_packed(sample_coords, mip_bias + weights.y);
        // Sky and off-screen samples. In perspective the radius test below already rejects
        // them; an orthographic camera needs the explicit test.
        if (packed == 0u) {
            continue;
        }
        let d_pos = cortao_unproject(sample_coords, bitcast<f32>(packed)) - view_position;
        let length_squared = dot(d_pos, d_pos);
        if (!(length_squared < max_radius * max_radius && dot(d_pos, normal) > 0.0)) {
            continue;
        }
        let inverse_length = inverseSqrt(length_squared);
        var direction = d_pos * inverse_length;
        let sample_normal = cortao_decode_normal(packed);
        let slope = inverseSqrt(max(dot(sample_normal, view_direction), cortao.trace.z));
        var occluder_radius = (max_radius * weights.x) * (slope * inverse_length);
        if (dot(sample_normal, direction) < cortao.trace.w) {
            // Front face: move the disk one radius into the occluder (no self occlusion).
            let offset = -occluder_radius
                / max(1.0 - occluder_radius * occluder_radius * 0.5, 0.000001);
            direction = normalize(sample_normal * offset + direction);
        } else {
            occluder_radius = occluder_radius * mix(1.0, slope, cortao.shade.x);
        }
        let hemisphere = direction * tangent_space;
        let scale = inverseSqrt(max(hemisphere.z * 8.0 + 8.0, 1.0e-8));
        let lookup = vec3<f32>(
            hemisphere.xy * scale + vec2<f32>(0.5),
            occluder_radius * sqrt(0.5),
        );
        // The sphere map is singular at (0, 0, -1).
        if (hemisphere.z > -0.99) {
            ray_bits = ray_bits | cortao_lookup(lookup);
        }
    }
    return ray_bits;
}

// Visibility of the AO texel computed at full-resolution `pixel`, before the output remap.
fn cortao_visibility(pixel: vec2<u32>, linear: f32) -> f32 {
    let resolution = vec2<f32>(cortao.frame.xy);
    let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / resolution;
    let normal = cortao_unit_normal(textureLoad(normal_tex, vec2<i32>(pixel), 0).xyz);
    var view_position = cortao_unproject(uv, linear);

    let seed = cortao.frame.w;
    let key = vec2<u32>(cortao_seed(pixel)) + cortao_unpack16(seed);
    let random = vec2<u32>(cortao_hash(key.x), cortao_hash(key.y));
    let sample_angle = f32(random.x) * (CORTAO_PI2 / 4294967295.0);
    let offset_dither = f32(random.y) * (1.0 / 4294967295.0);
    let tangent_angle = f32(random.x ^ random.y ^ seed) * (CORTAO_PI2 / 4294967295.0);
    let rotation = vec2<f32>(sin(sample_angle), cos(sample_angle));

    var radius = cortao.depth.w;
    var view_direction = vec3<f32>(0.0, 0.0, 1.0);
    var mip_bias = cortao.trace.y;
    var offset_transform: mat3x3<f32>;
    if (cortao.place.z == 0u) {
        // The screen radius limit as a linear function of depth, then the apparent radius
        // of the sampling sphere seen from the eye.
        radius = min(cortao.depth.w, linear * cortao.trace.x);
        let apparent = radius * inverseSqrt(linear * linear - radius * radius);
        let circle_radius = apparent * linear;
        view_direction = -normalize(view_position);
        // The pattern stretches toward the screen edges: raise the mip there.
        mip_bias = log2(apparent * inverseSqrt(view_direction.z)) + cortao.trace.y;
        view_position = view_position + normal * (cortao.depth.z * linear);
        let scaled = rotation * circle_radius;
        let rotate = mat3x3<f32>(
            vec3<f32>(scaled.x, -scaled.y, 0.0),
            vec3<f32>(scaled.y, scaled.x, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        let basis = cortao_basis(view_direction);
        var right = basis[0];
        // Random spiral handedness.
        if ((random.x & 1u) == 0u) {
            right = -right;
        }
        let circle = mat3x3<f32>(right, basis[1], view_position);
        let projection = mat3x3<f32>(
            vec3<f32>(cortao.project.x, 0.0, 0.0),
            vec3<f32>(0.0, cortao.project.y, 0.0),
            vec3<f32>(cortao.project.zw, -1.0),
        );
        offset_transform = projection * (circle * rotate);
    } else {
        view_position = view_position + normal * cortao.depth.z;
        let rotate = mat3x3<f32>(
            vec3<f32>(rotation.x, -rotation.y, 0.0),
            vec3<f32>(rotation.y, rotation.x, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
        let projection = mat3x3<f32>(
            vec3<f32>(radius * cortao.project.x, 0.0, 0.0),
            vec3<f32>(0.0, radius * cortao.project.y, 0.0),
            vec3<f32>(uv, 1.0),
        );
        offset_transform = projection * rotate;
    }

    let basis = cortao_basis(normal);
    let s = sin(tangent_angle);
    let c = cos(tangent_angle);
    let tangent = basis[0] * c + basis[1] * s;
    let bitangent = basis[1] * c - basis[0] * s;
    let tangent_space = mat3x3<f32>(tangent, bitangent, normal);

    let ray_bits = cortao_ray_occlusion(
        offset_dither, offset_transform, tangent_space, mip_bias, view_position, normal,
        view_direction, radius,
    );
    return 1.0 - f32(countOneBits(ray_bits)) * (1.0 / 16.0);
}

// Reorders the threads of a workgroup to be more cache coherent (the upstream integration).
fn cortao_deinterleave(index: u32) -> vec2<u32> {
    var p = vec2<u32>(index, index >> 1u);
    p = p & vec2<u32>(0x5555u);
    p = (p ^ (p >> vec2<u32>(1u))) & vec2<u32>(0x3333u);
    p = (p ^ (p >> vec2<u32>(2u))) & vec2<u32>(0x0f0fu);
    p = (p ^ (p >> vec2<u32>(4u))) & vec2<u32>(0x00ffu);
    return p;
}

@compute @workgroup_size(16, 16)
fn cortao_main(
    @builtin(workgroup_id) workgroup: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    let texel = workgroup.xy * 16u + cortao_deinterleave(index);
    if (texel.x >= cortao.grid.x || texel.y >= cortao.grid.y) {
        return;
    }
    let pixel = cortao_pixel_of(texel);
    let packed = textureLoad(packed_tex, vec2<i32>(pixel), 0).r;
    var ao = 1.0;
    if (packed != 0u) {
        let visibility = cortao_visibility(pixel, bitcast<f32>(packed));
        // The output callback: ao.gtao's `intensity` and `power` remap.
        var shaped = 0.0;
        if (visibility > 0.0) {
            shaped = pow(visibility, cortao.shade.z);
        }
        ao = clamp(1.0 - cortao.shade.y * (1.0 - shaped), 0.0, 1.0);
    }
    textureStore(out_raw, vec2<i32>(texel), vec4<f32>(ao));
}
