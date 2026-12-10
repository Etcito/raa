// Static lighting bake (`MeshTraceScene::bake_lighting`, mesh/bake.rs): one invocation per point
// (a mesh vertex or one face of a probe's ambient cube) traces the shared world-space mesh BVH
// (the DDGI tracer's, mesh_traversal.wgsl) and writes, in the units of the lit renderer's
// diffuse term (irradiance / pi; diffuse = base x L x (1 - metallic)):
//   out[2i]     = indirect rgb (the DDGI probe field at the point x near-field AO, filled where
//                 the field has no confidence by a sky / bounce estimate), AO
//   out[2i + 1] = direct rgb (sun with traced visibility over a soft cone, local lights with
//                 traced visibility, falloff and cone as local_lighting.wgsl), back-face share
// Rays: `samples` cosine-weighted, stratified (spherical Fibonacci rotated per point).
//
// Group 0: 0 params, 1 options (options[0].x = BVH triangle count), 2 BVH nodes, 3 indexed
// geometry, 4 points (2 vec4 per point: position + 0, normal + 0), 5 output, 6 the DDGI probe
// buffer (raa_spherical_data; zero rows when DDGI is off), 7 lights (4 vec4 per light).

struct TraceNode { lo: vec3<f32>, left: u32, hi: vec3<f32>, count: u32 }

struct BakeParams {
    // points, samples, lights, flags (1 sun direct, 2 local lights direct, 4 DDGI, 8 sky fill)
    counts: vec4<u32>,
    // unit vector toward the sun, cosine of the soft cone half-angle
    sun: vec4<f32>,
    // sun radiance rgb (colour x intensity), AO radius (m)
    sun_radiance: vec4<f32>,
    // sky radiance at the zenith rgb, normal bias (m)
    zenith: vec4<f32>,
    // sky radiance at the horizon rgb, far limit of sky rays (m)
    horizon: vec4<f32>,
    // radiance of a surface a sky ray hits (the bounce estimate) rgb, seed (bits)
    bounce: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: BakeParams;
@group(0) @binding(1) var<uniform> options: array<vec4<u32>, 4>;
@group(0) @binding(2) var<storage, read> nodes: array<TraceNode>;
@group(0) @binding(3) var<storage, read> mesh_geometry: array<u32>;
@group(0) @binding(4) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> baked: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> raa_spherical_data: array<vec4<u32>>;
@group(0) @binding(7) var<storage, read> lights: array<vec4<f32>>;

fn raa_ddgi_word(index: u32) -> vec4<u32> { return raa_spherical_data[index]; }

const MISS: u32 = 0xffffffffu;
const EPS: f32 = 0.0005;
const PI: f32 = 3.14159265;
const GOLDEN: f32 = 2.39996323;

fn bake_hash(x: u32) -> u32 {
    var v = x * 747796405u + 2891336453u;
    v = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (v >> 22u) ^ v;
}

fn bake_unit(x: u32) -> f32 { return f32(bake_hash(x) >> 8u) / 16777216.0; }

fn bake_basis(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let u = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, u, n);
}

// Sample i of n, cosine-weighted around +Z, rotated by `spin` (radians).
fn bake_cosine(i: u32, n: u32, spin: f32) -> vec3<f32> {
    let u = (f32(i) + 0.5) / f32(n);
    let r = sqrt(u);
    let phi = f32(i) * GOLDEN + spin;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u, 0.0)));
}

fn bake_sky(d: vec3<f32>) -> vec3<f32> {
    return mix(params.horizon.rgb, params.zenith.rgb, sqrt(saturate(d.y)));
}

// Geometric normal of a hit in world space (orientation of the stored winding).
fn bake_hit_normal(hit: Hit) -> vec3<f32> {
    let refs = triangle_refs(hit.object);
    let a = geometry_vec3(vertex_at(refs.x));
    let e1 = geometry_vec3(vertex_at(refs.y)) - a;
    let e2 = geometry_vec3(vertex_at(refs.z)) - a;
    let local = cross(e1, e2);
    if hit.instance == MISS { return local; }
    let at = instance_record(hit.instance);
    if (mesh_geometry[at + 2u] & 2u) != 0u {
        let w = trace_matrix(at + 4u);
        return cross((w * vec4<f32>(e1, 0.0)).xyz, (w * vec4<f32>(e2, 0.0)).xyz);
    }
    let inv = trace_matrix(at + 20u);
    let m = mat3x3<f32>(inv[0].xyz, inv[1].xyz, inv[2].xyz);
    return transpose(m) * local;
}

fn bake_visible(origin: vec3<f32>, direction: vec3<f32>, limit: f32) -> bool {
    if limit <= EPS { return true; }
    return closest(Ray(origin, direction), limit, true).object == MISS;
}

// Local light k: radiance x falloff x cone x n.l / pi with traced visibility (`rays` jittered
// over the emitter radius). Kinds: 0 point, 1 spot, 3 area (a one-sided point at its centre).
fn bake_light(k: u32, p: vec3<f32>, n: vec3<f32>, origin: vec3<f32>, rays: u32, seed: u32) -> vec3<f32> {
    let a = lights[4u * k];
    let b = lights[4u * k + 1u];
    let c = lights[4u * k + 2u];
    let d = lights[4u * k + 3u];
    let range = a.w;
    let to_light = a.xyz - p;
    let distance = length(to_light);
    if distance <= 1e-4 || distance >= range { return vec3<f32>(0.0); }
    let l = to_light / distance;
    let n_dot_l = dot(n, l);
    if n_dot_l <= 0.0 { return vec3<f32>(0.0); }
    let ratio = distance / range;
    let ratio2 = ratio * ratio;
    let window = saturate(1.0 - ratio2 * ratio2);
    var falloff = window * window / max(distance * distance, 0.04);
    let kind = u32(b.w);
    if kind == 1u {
        let cosine = dot(c.xyz, -l);
        let outer = c.w;
        let inner = d.x;
        if inner <= outer { falloff *= select(0.0, 1.0, cosine >= outer); }
        else { falloff *= smoothstep(outer, inner, cosine); }
    } else if kind == 3u {
        falloff *= saturate(dot(c.xyz, -l));
    }
    if falloff <= 0.0 { return vec3<f32>(0.0); }
    let radius = max(d.y, 0.0);
    var seen = 0.0;
    for (var r = 0u; r < rays; r++) {
        var target_point = a.xyz;
        if radius > 0.0 && rays > 1u {
            let h = seed ^ (r * 0x9e3779b9u) ^ (k * 0x85ebca6bu);
            let z = bake_unit(h) * 2.0 - 1.0;
            let phi = bake_unit(h ^ 0x68bc21ebu) * 2.0 * PI;
            let s = sqrt(max(1.0 - z * z, 0.0));
            target_point += radius * 0.7 * vec3<f32>(s * cos(phi), s * sin(phi), z);
        }
        let ray = target_point - origin;
        let length_to = length(ray);
        // Rays stop short of the emitter's own housing (its radius), as the traced cube shadows.
        if bake_visible(origin, ray / length_to, length_to - max(radius, 0.02)) { seen += 1.0; }
    }
    return b.rgb * (falloff * n_dot_l * seen / (f32(rays) * PI));
}

@compute @workgroup_size(64, 1, 1)
fn bake_points(@builtin(global_invocation_id) id: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let index = id.x + id.y * groups.x * 64u;
    if index >= params.counts.x { return; }
    let p = points[2u * index].xyz;
    var n = points[2u * index + 1u].xyz;
    let length_n = length(n);
    if length_n < 1e-6 {
        baked[2u * index] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        baked[2u * index + 1u] = vec4<f32>(0.0);
        return;
    }
    n /= length_n;
    let samples = max(params.counts.y, 1u);
    let flags = params.counts.w;
    let seed = bake_hash(index ^ bitcast<u32>(params.bounce.w));
    let spin = bake_unit(seed) * 2.0 * PI;
    let basis = bake_basis(n);
    let origin = p + n * params.zenith.w;
    let radius = max(params.sun_radiance.w, 1e-3);

    // DDGI field at the point (irradiance / pi, w = confidence).
    var field = vec4<f32>(0.0);
    if (flags & 4u) != 0u && raa_ddgi_active() {
        field = raa_ddgi_sample(p, n, n);
        field.w = saturate(field.w);
    }
    let fill = (flags & 8u) != 0u && field.w < 0.999;

    var open = 0.0;
    var backfaces = 0.0;
    var fallback = vec3<f32>(0.0);
    for (var i = 0u; i < samples; i++) {
        let d = basis * bake_cosine(i, samples, spin);
        let limit = select(radius, params.horizon.w, fill);
        let hit = closest(Ray(origin, d), limit, false);
        if hit.object == MISS {
            open += 1.0;
            fallback += bake_sky(d);
            continue;
        }
        let t = hit.t;
        let near = saturate(t / radius);
        open += near * near;
        if dot(bake_hit_normal(hit), d) > 0.0 { backfaces += 1.0; }
        fallback += params.bounce.rgb;
    }
    let ao = open / f32(samples);
    fallback /= f32(samples);
    let indirect = field.rgb * field.w * ao + fallback * (1.0 - field.w);

    var direct = vec3<f32>(0.0);
    if (flags & 1u) != 0u {
        let l = params.sun.xyz;
        let n_dot_l = dot(n, l);
        if n_dot_l > 0.0 {
            let rays = max(samples / 4u, 4u);
            let cone = bake_basis(l);
            let cos_max = params.sun.w;
            var seen = 0.0;
            for (var i = 0u; i < rays; i++) {
                // Uniform over the cone around the sun direction.
                let u = (f32(i) + 0.5) / f32(rays);
                let z = mix(1.0, cos_max, u);
                let s = sqrt(max(1.0 - z * z, 0.0));
                let phi = f32(i) * GOLDEN + spin;
                let d = cone * vec3<f32>(s * cos(phi), s * sin(phi), z);
                if bake_visible(origin, d, params.horizon.w) { seen += 1.0; }
            }
            direct += params.sun_radiance.rgb * (n_dot_l * seen / (f32(rays) * PI));
        }
    }
    if (flags & 2u) != 0u {
        let rays = max(samples / 8u, 1u);
        for (var k = 0u; k < params.counts.z; k++) {
            direct += bake_light(k, p, n, origin, rays, seed);
        }
    }
    baked[2u * index] = vec4<f32>(indirect, ao);
    baked[2u * index + 1u] = vec4<f32>(direct, backfaces / f32(samples));
}
