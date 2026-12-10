// Baseline prelude (ARCHITECTURE.md S52): the material-facing names of the full prelude
// (S11 structs, flag constants, raa_default_output, material data words, material textures,
// the instance tint) re-declared over WebGL2-legal resources: uniforms and textures read with
// textureLoad, no storage buffer. Group 0 = per frame, group 1 = per batch (dynamic offset).

struct SurfaceMaterialGpu {
    base: vec4<f32>,
    emissive: vec4<f32>,
    surface: vec4<f32>,
    sheen: vec4<f32>,
    transmission: vec4<f32>,
    attenuation: vec4<f32>,
    header: vec4<u32>,
    p: array<vec4<f32>, 8>,
    fur: vec4<f32>,
}

// The frame: the FrameGpu names material code may read (camera_pos.w = time in seconds,
// viewport, clip, reserved2[0].x = texture lod bias, .y = atlas mip levels; reserved2[1].rgb = the baseline's
// downward ambient) plus the baseline's own lanes.
struct BaselineFrame {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient: vec4<f32>,
    viewport: vec4<f32>,
    // near, far, cluster depth scale (slices / ln(far / near)), environment specular scale
    clip: vec4<f32>,
    // cluster columns, rows, slices, lights per cluster
    clusters: vec4<u32>,
    // exposure multiplier, mapper (agx 0, aces 1, linear 2), look, flags (1 encode sRGB, 2 dither)
    tone: vec4<f32>,
    // density, height falloff, base height, start distance
    fog: vec4<f32>,
    // fog colour, w = sun inscatter
    fog_color: vec4<f32>,
    // background colour, w = 1 when the sky gradient draws, 0 for the flat colour
    background: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
    reserved2: array<vec4<f32>, 2>,
    // The sun's shadow map (world -> light clip, depth 0..1) and x = on, y = 1 / map width, z = normal offset (m), w = 0.
    // With two cascades this is the far cascade, drawn in the right half of the map.
    shadow_mat: mat4x4<f32>,
    shadow: vec4<f32>,
    // x = cascades (1 or 2), y = 1 / map height, z = PCF (0 3x3, 1 2x2, 2 one tap), w = near cascade normal offset (m)
    shadow2: vec4<f32>,
    // The near cascade (the first quarter of the shadow distance, left half of the map).
    shadow_near_mat: mat4x4<f32>,
    // The spot light's shadow map: x = on, y = its light index, z = texel size per metre of distance, w = normal offset (texels)
    spot: vec4<f32>,
    // x = 1 / spot map size
    spot2: vec4<f32>,
    // world -> the spot's clip space (perspective, depth 0..1)
    spot_mat: mat4x4<f32>,
    // x = ambient mode (0 flat, 1 hemisphere, 2 sky), y = ambient kept where the sun's map shadows, z = ambient specular
    // scale, w = flags (1 no specular, 2 no normal maps)
    shading: vec4<f32>,
    // Sky-mode ambient: rgb = flat ambient, w = sky share (environment diffuse and intensity included)
    ambient_sky: vec4<f32>,
    // Sky-mode ambient: rgb = warm ground bounce, w = sky saturation kept
    ambient_bounce: vec4<f32>,
    // x = baked mode (0 off, 1 indirect, 2 all), y = baked intensity, z = 1 when probe-lit instances read their ambient cube
    baked: vec4<f32>,
}

struct BaselineLight {
    position_range: vec4<f32>,
    color_inv_range_sq: vec4<f32>,
    direction_cos_outer: vec4<f32>,
    // x = cos inner, y = kind (point 0, spot 1, directional 2, area 3 drawn as point)
    params: vec4<f32>,
}

struct BaselineBatch {
    record: SurfaceMaterialGpu,
    // x = flags of the batch (1 skinned), y = tint mode (0 multiply, 1 opacity only)
    info: vec4<u32>,
}

@group(0) @binding(0) var<uniform> raa_frame: BaselineFrame;
// Four vec4 per light, NOT an array of structs: ANGLE's D3D11 translator turns a dynamically indexed uniform array of
// structs into code FXC takes ~100 s to compile (the context is lost); a vec4 array compiles in milliseconds.
@group(0) @binding(1) var<uniform> raa_lights: array<vec4<f32>, 1024>;

fn raa_light(i: u32) -> BaselineLight {
    let b = i * 4u;
    return BaselineLight(raa_lights[b], raa_lights[b + 1u], raa_lights[b + 2u], raa_lights[b + 3u]);
}
// Light clusters (R32Uint): column = x + y * columns, row = slice * (cap + 1) + k; k 0 = count.
@group(0) @binding(2) var raa_cluster_tex: texture_2d<u32>;
// Instance records (Rgba32Float), RAA_INSTANCE_TEXELS texels each, 2048 texels per row.
@group(0) @binding(3) var raa_instance_tex: texture_2d<f32>;
// Joint palette (Rgba32Float): 3 texels (affine rows) per joint.
@group(0) @binding(4) var raa_palette_tex: texture_2d<f32>;
// Material data words (R32Uint), 2048 per row.
@group(0) @binding(5) var raa_material_data_tex: texture_2d<u32>;
// Material texture atlas (Rgba8Unorm with mips) and its sampler.
@group(0) @binding(6) var raa_texture_atlas: texture_2d<f32>;
@group(0) @binding(7) var raa_texture_sampler: sampler;
// Texture rects (Rgba32Float, one texel per texture id): (x, y, w, h) / atlas size, w < 0 =
// no mips, all zero = unknown id.
@group(0) @binding(8) var raa_texture_rects: texture_2d<f32>;
// The sun's shadow map (a 1x1 placeholder while shadows are off or the shadow pass renders).
@group(0) @binding(9) var raa_shadow_map: texture_depth_2d;
@group(0) @binding(10) var raa_shadow_sampler: sampler_comparison;
// The spot light's shadow map (a 1x1 placeholder while off).
@group(0) @binding(11) var raa_spot_shadow_map: texture_depth_2d;

@group(1) @binding(0) var<uniform> raa_batch: BaselineBatch;

const RAA_DATA_WIDTH: u32 = 2048u;
const RAA_INSTANCE_TEXELS: u32 = 16u;

const RAA_MODEL_FLAT: u32 = 0u;
const RAA_MODEL_STANDARD: u32 = 1u;
const RAA_MODEL_FUNCTION: u32 = 2u;
const RAA_FLAG_TRANSPARENT: u32 = 1u;
const RAA_FLAG_TRANSMISSIVE: u32 = 2u;
const RAA_FLAG_FUR: u32 = 4u;
const RAA_FLAG_DOUBLE_SIDED: u32 = 8u;
const RAA_FLAG_NO_SHADOW: u32 = 16u;
const RAA_FLAG_VERTEX_FN: u32 = 32u;
const RAA_FLAG_UNLIT: u32 = 64u;
const RAA_FLAG_CEL: u32 = 128u;
const RAA_FLAG_TRACE_MIRROR: u32 = 256u;
const RAA_FLAG_DIFFUSE_TRANSMISSION: u32 = 512u;

struct MaterialInput {
    position: vec3<f32>,
    local_position: vec3<f32>,
    normal: vec3<f32>,
    tangent: vec4<f32>,
    uv: vec2<f32>,
    color: vec4<f32>,
    view_dir: vec3<f32>,
    time: f32,
    front_facing: bool,
    frag_coord: vec4<f32>,
    instance_params: array<vec4<f32>, 4>,
    record: SurfaceMaterialGpu,
}

struct MaterialOutput {
    base_color: vec3<f32>,
    metallic: f32,
    roughness: f32,
    emissive: vec3<f32>,
    normal: vec3<f32>,
    ao: f32,
    opacity: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    sheen_color: vec3<f32>,
    sheen_roughness: f32,
    transmission: f32,
    ior: f32,
    thickness: f32,
    attenuation_color: vec3<f32>,
    attenuation_distance: f32,
}

struct VertexMaterialInput {
    local_position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    color: vec4<f32>,
    time: f32,
    instance_params: array<vec4<f32>, 4>,
    record: SurfaceMaterialGpu,
}

struct VertexMaterialOutput {
    local_position: vec3<f32>,
    normal: vec3<f32>,
}

fn raa_default_output(in: MaterialInput) -> MaterialOutput {
    let r = in.record;
    var o: MaterialOutput;
    o.base_color = r.base.rgb * in.color.rgb;
    o.metallic = r.surface.y;
    o.roughness = r.surface.x;
    o.emissive = r.emissive.rgb;
    o.normal = in.normal;
    o.ao = 1.0;
    o.opacity = r.base.a * in.color.a;
    o.clearcoat = r.surface.z;
    o.clearcoat_roughness = r.surface.w;
    o.sheen_color = r.sheen.rgb;
    o.sheen_roughness = r.sheen.w;
    o.transmission = r.transmission.x;
    o.ior = r.transmission.y;
    o.thickness = r.transmission.z;
    o.attenuation_color = r.attenuation.rgb;
    o.attenuation_distance = r.attenuation.w;
    return o;
}

// Instance tint of the shaded instance, readable by material graph code (S23).
var<private> mat_instance_tint: vec4<f32>;
var<private> mat_instance_tint_set: f32;

fn raa_material_data_base(record: SurfaceMaterialGpu) -> u32 {
    return record.header.w;
}

// Material data word `i`; 0 past the end of the data texture.
fn raa_material_word(i: u32) -> u32 {
    let dims = textureDimensions(raa_material_data_tex, 0);
    let row = i / RAA_DATA_WIDTH;
    if (row >= dims.y) {
        return 0u;
    }
    return textureLoad(raa_material_data_tex, vec2<i32>(i32(i % RAA_DATA_WIDTH), i32(row)), 0).r;
}

fn raa_material_f32(i: u32) -> f32 {
    return bitcast<f32>(raa_material_word(i));
}

fn raa_texture_rect(id: u32) -> vec4<f32> {
    let dims = textureDimensions(raa_texture_rects, 0);
    if (id >= dims.x) {
        return vec4<f32>(0.0);
    }
    return textureLoad(raa_texture_rects, vec2<i32>(i32(id), 0), 0);
}

// Material texture `id` at `uv` (clamped to [0, 1], kept inside its atlas rect), level 0.
fn raa_texture(id: u32, uv: vec2<f32>) -> vec4<f32> {
    let r = raa_texture_rect(id);
    if (r.z == 0.0) { return vec4<f32>(0.0); }
    let e = abs(r.zw);
    let half_texel = 0.5 / vec2<f32>(textureDimensions(raa_texture_atlas, 0));
    let p = r.xy + clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * e;
    let q = clamp(p, r.xy + half_texel, max(r.xy + e - half_texel, r.xy + half_texel));
    return textureSampleLevel(raa_texture_atlas, raa_texture_sampler, q, 0.0);
}

// Material texture `id` with an explicit lod from the caller's uv derivatives (one tap).
fn raa_texture_grad(id: u32, uv: vec2<f32>, duv_dx: vec2<f32>, duv_dy: vec2<f32>) -> vec4<f32> {
    let r = raa_texture_rect(id);
    if (r.z == 0.0) { return vec4<f32>(0.0); }
    let e = abs(r.zw);
    let atlas = vec2<f32>(textureDimensions(raa_texture_atlas, 0));
    let size = e * atlas;
    let levels = select(min(max(raa_frame.reserved2[0].y, 1.0), 1.0 + floor(log2(max(min(size.x, size.y), 1.0)))), 1.0, r.z < 0.0);
    let gx = duv_dx * size;
    let gy = duv_dy * size;
    let rho2 = max(dot(gx, gx), dot(gy, gy));
    let lod = clamp(0.5 * log2(max(rho2, 1e-12)) + raa_frame.reserved2[0].x, 0.0, levels - 1.0);
    let inset = 0.5 * exp2(ceil(lod)) / atlas;
    let lo = r.xy + inset;
    let hi = max(r.xy + e - inset, lo);
    let q = clamp(r.xy + clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)) * e, lo, hi);
    return textureSampleLevel(raa_texture_atlas, raa_texture_sampler, q, lod);
}
