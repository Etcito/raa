// Cached cube shadow maps of local lights (`shadow.local`, mesh/local_shadow.rs): one invocation per
// texel of one cube face traces the shared world-space mesh BVH (the DDGI tracer's) from the light
// and stores the distance from the light to the first occluder. Rays start `near` metres from the
// light (its emitter radius: the light's own housing, a lantern's bulb and glass, casts nothing)
// and stop at its range; a miss stores 1e30. The forward reads the faces with textureLoad
// (raa-shader local_lighting.wgsl `raa_local_shadow`), whose face mapping this file inverts.
//
// Group 0: 0 params, 1 options (options[0].x = BVH triangle count, as the mesh trace), 2 BVH nodes,
// 3 indexed geometry, 5 the R32Float face array (layer 6 x slot + face).

struct TraceNode { lo: vec3<f32>, left: u32, hi: vec3<f32>, count: u32 }

// One face to bake: origin.xyz = light position, origin.w = near; lanes.x = layer, lanes.y = face,
// lanes.z = bitcast range (metres).
struct ShadowJob { origin: vec4<f32>, lanes: vec4<u32> }

struct ShadowParams {
    resolution: u32,
    jobs: u32,
    pad0: u32,
    pad1: u32,
    items: array<ShadowJob, LOCAL_SHADOW_MAX_JOBS>,
}

@group(0) @binding(0) var<uniform> params: ShadowParams;
@group(0) @binding(1) var<uniform> options: array<vec4<u32>, 4>;
@group(0) @binding(2) var<storage, read> nodes: array<TraceNode>;
@group(0) @binding(3) var<storage, read> mesh_geometry: array<u32>;
@group(0) @binding(5) var out_faces: texture_storage_2d_array<r32float, write>;

const LOCAL_SHADOW_MISS: f32 = 1e30;
const LOCAL_SHADOW_EPS: f32 = 0.001;

const MISS: u32 = 0xffffffffu;
const EPS: f32 = LOCAL_SHADOW_EPS;
fn nearest_hit(origin: vec3<f32>, direction: vec3<f32>, limit: f32) -> f32 {
    return closest(Ray(origin, direction), limit, false).t;
}

// Inverse of raa_local_shadow_face: the direction through (s, t) in [-1, 1]^2 of `face`.
fn face_direction(face: u32, s: f32, t: f32) -> vec3<f32> {
    switch face {
        case 0u: { return vec3<f32>(1.0, -t, -s); }
        case 1u: { return vec3<f32>(-1.0, -t, s); }
        case 2u: { return vec3<f32>(s, 1.0, t); }
        case 3u: { return vec3<f32>(s, -1.0, -t); }
        case 4u: { return vec3<f32>(s, -t, 1.0); }
        default: { return vec3<f32>(-s, -t, -1.0); }
    }
}

@compute @workgroup_size(8, 8, 1)
fn bake_faces(@builtin(global_invocation_id) id: vec3<u32>) {
    let res = params.resolution;
    if id.x >= res || id.y >= res || id.z >= params.jobs { return; }
    let job = params.items[id.z];
    let uv = (vec2<f32>(id.xy) + 0.5) / f32(res) * 2.0 - 1.0;
    let direction = normalize(face_direction(job.lanes.y, uv.x, uv.y));
    let near = max(job.origin.w, 0.0);
    let range = bitcast<f32>(job.lanes.z);
    var stored = LOCAL_SHADOW_MISS;
    if range > near {
        let t = nearest_hit(job.origin.xyz + direction * near, direction, range - near);
        if t < range - near { stored = near + t; }
    }
    textureStore(out_faces, vec2<i32>(id.xy), i32(job.lanes.x), vec4<f32>(stored, 0.0, 0.0, 0.0));
}
