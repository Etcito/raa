// Octahedral impostor runtime. Assembled by Composer::compose_impostor from the parts
// marked `raa impostor part:`. Every visible placement of every asset is one instance of a
// six-vertex (two-triangle) draw without vertex or index buffers: one pipeline per stage,
// one bind group over the shared atlas. RAA_IMP_GROUP is substituted by the composer.

// raa impostor part: common
@group(RAA_IMP_GROUP) @binding(0) var raa_imp_albedo: texture_2d_array<f32>;
// The three linear Rgba8Unorm channels (normal, surface, emissive) of atlas page p are layers
// 3p, 3p + 1 and 3p + 2 of one texture: same size, mips, data and sampler as three textures,
// one sampled-texture binding (bindings 2 and 3 are unused), so the forward stays within 16
// fragment sampled textures beside groups 0 and 1.
@group(RAA_IMP_GROUP) @binding(1) var raa_imp_linear: texture_2d_array<f32>;
@group(RAA_IMP_GROUP) @binding(4) var raa_imp_sampler: sampler;
// All assets: header (centre, radius), (grid, views at, triangles at, emissive scale),
// grid vertex -> view map, 6 records per view, 3 per grid triangle.
@group(RAA_IMP_GROUP) @binding(5) var<storage, read> raa_imp_table: array<vec4<f32>>;

const RAA_IMP_NORMAL: i32 = 0;
const RAA_IMP_SURFACE: i32 = 1;
const RAA_IMP_EMISSIVE: i32 = 2;
const RAA_IMP_PAGE_TEXELS: f32 = 1024.0;
const RAA_IMP_MAX_LOD: f32 = 2.0;
const RAA_IMP_HIT_TOLERANCE: f32 = 0.125;
const RAA_IMP_VIEW_RECORDS: u32 = 6u;
const RAA_IMP_TRIANGLE_RECORDS: u32 = 3u;
const RAA_IMP_MOVED: u32 = 1u;
// Depth preference between overlapping view hits, per radius.
const RAA_IMP_DEPTH_SHARPNESS: f32 = 12.0;

struct RaaImpInstance {
    // Object -> world affine rows.
    @location(0) row0: vec4<f32>,
    @location(1) row1: vec4<f32>,
    @location(2) row2: vec4<f32>,
    // Asset table base, flags.
    @location(3) info: vec4<u32>,
}

struct RaaImpVaryings {
    @builtin(position) clip: vec4<f32>,
    // Quad point in the object frame, relative to the bounding centre.
    @location(0) point: vec3<f32>,
    // Camera: eye relative to the centre (w 1) or unit direction towards it (w 0).
    @location(1) @interpolate(flat, either) eye: vec4<f32>,
    // Three view record indices, asset table base.
    @location(2) @interpolate(flat, either) views: vec4<u32>,
    // Barycentric view weights, texture lod.
    @location(3) @interpolate(flat, either) weights: vec4<f32>,
    @location(4) @interpolate(flat, either) row0: vec4<f32>,
    @location(5) @interpolate(flat, either) row1: vec4<f32>,
    @location(6) @interpolate(flat, either) row2: vec4<f32>,
    @location(7) @interpolate(flat, either) flags: u32,
}

fn raa_imp_oct_encode(d: vec3<f32>) -> vec2<f32> {
    let p = d / max(abs(d.x) + abs(d.y) + abs(d.z), 1e-20);
    if (p.y < 0.0) {
        let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), p.xz >= vec2<f32>(0.0));
        return (vec2<f32>(1.0) - abs(p.zx)) * s;
    }
    return p.xz;
}

struct RaaImpBlend {
    triangle: u32,
    vertex: array<vec2<u32>, 3>,
    weights: vec3<f32>,
}

// WGSL twin of ViewGrid::lookup.
fn raa_imp_lookup(d: vec3<f32>, grid: u32) -> RaaImpBlend {
    let cells = grid - 1u;
    let g = clamp((raa_imp_oct_encode(d) * 0.5 + vec2<f32>(0.5)) * f32(cells), vec2<f32>(0.0), vec2<f32>(f32(cells)));
    let c = min(vec2<u32>(floor(g)), vec2<u32>(cells - 1u));
    let f = g - vec2<f32>(c);
    let centre = vec2<i32>(2u * c + vec2<u32>(1u)) - vec2<i32>(i32(cells));
    let v00 = c;
    let v10 = c + vec2<u32>(1u, 0u);
    let v01 = c + vec2<u32>(0u, 1u);
    let v11 = c + vec2<u32>(1u, 1u);
    var out: RaaImpBlend;
    var half = 0u;
    if (centre.x * centre.y > 0) {
        if (f.x + f.y <= 1.0) {
            out.vertex = array<vec2<u32>, 3>(v00, v10, v01);
            out.weights = vec3<f32>(1.0 - f.x - f.y, f.x, f.y);
        } else {
            half = 1u;
            out.vertex = array<vec2<u32>, 3>(v11, v01, v10);
            out.weights = vec3<f32>(f.x + f.y - 1.0, 1.0 - f.x, 1.0 - f.y);
        }
    } else if (f.x >= f.y) {
        out.vertex = array<vec2<u32>, 3>(v00, v10, v11);
        out.weights = vec3<f32>(1.0 - f.x, f.x - f.y, f.y);
    } else {
        half = 1u;
        out.vertex = array<vec2<u32>, 3>(v00, v11, v01);
        out.weights = vec3<f32>(1.0 - f.y, f.x, f.y - f.x);
    }
    out.triangle = (c.y * cells + c.x) * 2u + half;
    out.weights = max(out.weights, vec3<f32>(0.0));
    out.weights = out.weights / (out.weights.x + out.weights.y + out.weights.z);
    return out;
}

struct RaaImpBasis {
    right: vec3<f32>,
    up: vec3<f32>,
}

fn raa_imp_plane_basis(reference: vec3<f32>, d: vec3<f32>) -> RaaImpBasis {
    let right = normalize(cross(reference, d));
    return RaaImpBasis(right, cross(d, right));
}

fn raa_imp_view_basis(v: vec3<f32>) -> RaaImpBasis {
    let reference = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(v.y) > 0.999);
    return raa_imp_plane_basis(reference, v);
}

// Columns of the inverse of the linear part of the affine rows, as rows of the result's
// transpose: cofactor columns divided by the determinant. `n_world = cofactor * n_object`.
fn raa_imp_cofactor(row0: vec4<f32>, row1: vec4<f32>, row2: vec4<f32>) -> mat3x3<f32> {
    let m = transpose(mat3x3<f32>(row0.xyz, row1.xyz, row2.xyz));
    let c = mat3x3<f32>(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));
    let det = dot(m[0], c[0]);
    let inv = 1.0 / select(det, 1e-20, abs(det) < 1e-20);
    return mat3x3<f32>(c[0] * inv, c[1] * inv, c[2] * inv);
}

fn raa_imp_to_world(row0: vec4<f32>, row1: vec4<f32>, row2: vec4<f32>, p: vec3<f32>) -> vec3<f32> {
    let h = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(row0, h), dot(row1, h), dot(row2, h));
}

// The vertex stage for a viewer: world eye (w 1) or world unit direction towards it (w 0).
// `texel_scale` is the world size of one pixel at unit distance (perspective) or absolute
// (orthographic); 0 keeps lod 0.
fn raa_imp_vertex(vertex: u32, inst: RaaImpInstance, viewer: vec4<f32>, texel_scale: f32) -> RaaImpVaryings {
    let base = inst.info.x;
    let head = raa_imp_table[base];
    let layout_record = raa_imp_table[base + 1u];
    let grid = u32(layout_record.x);
    let views_at = base + u32(layout_record.y);
    let triangles_at = base + u32(layout_record.z);
    let centre = head.xyz;
    let radius = head.w;
    // transpose(cofactor) is the inverse of the model 3x3.
    let to_object = transpose(raa_imp_cofactor(inst.row0, inst.row1, inst.row2));
    let translation = vec3<f32>(inst.row0.w, inst.row1.w, inst.row2.w);
    var eye: vec4<f32>;
    if (viewer.w > 0.5) {
        eye = vec4<f32>(to_object * (viewer.xyz - translation) - centre, 1.0);
    } else {
        eye = vec4<f32>(normalize(to_object * viewer.xyz), 0.0);
    }
    let distance = length(eye.xyz);
    let d = eye.xyz / max(distance, 1e-20);
    let blend = raa_imp_lookup(d, grid);
    var ids: vec4<u32>;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let index = blend.vertex[i].y * grid + blend.vertex[i].x;
        let id = u32(raa_imp_table[base + 2u + index / 4u][index % 4u]);
        ids[i] = views_at + id * RAA_IMP_VIEW_RECORDS;
    }
    ids.w = base;
    let t = triangles_at + blend.triangle * RAA_IMP_TRIANGLE_RECORDS;
    let basis = raa_imp_plane_basis(raa_imp_table[t].xyz, d);
    let a = raa_imp_table[t + 1u];
    let b = raa_imp_table[t + 2u];
    var corners = array<vec2<f32>, 4>(a.xy, a.zw, b.xy, b.zw);
    var order = array<u32, 6>(0u, 1u, 2u, 0u, 2u, 3u);
    var q = corners[order[vertex]];
    if (eye.w > 0.5) {
        // Perspective: points nearer than the centre plane project outside their
        // orthographic position. The quad holds the centre, so scaling about it covers them.
        let reach = radius * 1.15;
        q = q * min(distance / max(distance - reach, radius * 0.05), 20.0);
    }
    let point = basis.right * q.x + basis.up * q.y;
    let world = raa_imp_to_world(inst.row0, inst.row1, inst.row2, point + centre);
    var lod = 0.0;
    if (texel_scale > 0.0) {
        let scale = length(vec3<f32>(inst.row0.x, inst.row1.x, inst.row2.x));
        let pixel = texel_scale * select(1.0, distance, eye.w > 0.5) / select(max(scale, 1e-20), 1.0, eye.w > 0.5);
        let resolution = raa_imp_table[ids.x + 1u].w;
        lod = clamp(log2(max(pixel * resolution / (2.0 * radius), 1e-6)), 0.0, RAA_IMP_MAX_LOD);
    }
    var out: RaaImpVaryings;
    out.point = point;
    out.eye = eye;
    out.views = ids;
    out.weights = vec4<f32>(blend.weights, lod);
    out.row0 = inst.row0;
    out.row1 = inst.row1;
    out.row2 = inst.row2;
    out.flags = inst.info.y;
    out.clip = vec4<f32>(world, 1.0);
    return out;
}

struct RaaImpHit {
    alpha: f32,
    t: f32,
    position: vec3<f32>,
    albedo: vec3<f32>,
    normal: vec3<f32>,
    // roughness, metallic, ao
    material: vec3<f32>,
    emissive: vec3<f32>,
}

// Parallax search of one view along the object ray `o + t w`. The accepted hit lies inside
// the view's two triangles at a height within the tolerance of its stored depth.
fn raa_imp_view_hit(record: u32, o: vec3<f32>, w: vec3<f32>, radius: f32, lod: f32) -> RaaImpHit {
    var hit: RaaImpHit;
    let matrix = raa_imp_table[record];
    let place = raa_imp_table[record + 1u];
    let p0 = raa_imp_table[record + 2u];
    let p1 = raa_imp_table[record + 3u];
    let p2 = raa_imp_table[record + 4u];
    let p3 = raa_imp_table[record + 5u];
    let v = vec3<f32>(p0.w, p1.w, p2.w);
    let facing = dot(w, v);
    if (facing > -0.05) {
        return hit;
    }
    let basis = raa_imp_view_basis(v);
    let resolution = place.w;
    let layer = i32(place.z);
    let m = mat2x2<f32>(matrix.xy, matrix.zw);
    var height = 0.0;
    var stored = 0.0;
    var texel = vec2<f32>(0.0);
    var q = vec3<f32>(0.0);
    var t = 0.0;
    var inside = false;
    for (var step = 0u; step < 4u; step = step + 1u) {
        if (step > 0u) {
            height = stored;
        }
        t = (height - dot(o, v)) / facing;
        q = o + w * t;
        texel = vec2<f32>(dot(q, basis.right) / radius * 0.5 + 0.5, 0.5 - dot(q, basis.up) / radius * 0.5) * resolution;
        let e0 = dot(p0.xy, texel) - p0.z;
        let e1 = dot(p1.xy, texel) - p1.z;
        let e2 = dot(p2.xy, texel) - p2.z;
        let e3 = dot(p3.xy, texel) - p3.z;
        inside = max(max(e0, e1), max(e2, e3)) <= 0.01
            && all(texel >= vec2<f32>(0.0)) && all(texel <= vec2<f32>(resolution));
        // Outside the footprint the nearest edge's depth guides the next step.
        var guide = texel;
        guide = guide - p0.xy * max(dot(p0.xy, guide) - p0.z, 0.0);
        guide = guide - p1.xy * max(dot(p1.xy, guide) - p1.z, 0.0);
        guide = guide - p2.xy * max(dot(p2.xy, guide) - p2.z, 0.0);
        guide = guide - p3.xy * max(dot(p3.xy, guide) - p3.z, 0.0);
        guide = clamp(guide, vec2<f32>(0.5), vec2<f32>(resolution - 0.5));
        let uv = (m * guide + place.xy) / RAA_IMP_PAGE_TEXELS;
        let s = textureSampleLevel(raa_imp_linear, raa_imp_sampler, uv, layer * 3 + RAA_IMP_SURFACE, 0.0);
        let z = (s.r * 65280.0 + s.g * 255.0) / 65535.0;
        stored = radius * (1.0 - 2.0 * z);
    }
    if (!inside || abs(stored - height) > radius * RAA_IMP_HIT_TOLERANCE) {
        return hit;
    }
    let uv = (m * texel + place.xy) / RAA_IMP_PAGE_TEXELS;
    let albedo = textureSampleLevel(raa_imp_albedo, raa_imp_sampler, uv, layer, lod);
    if (albedo.a <= 0.0) {
        return hit;
    }
    let normal = textureSampleLevel(raa_imp_linear, raa_imp_sampler, uv, layer * 3 + RAA_IMP_NORMAL, lod);
    let surface = textureSampleLevel(raa_imp_linear, raa_imp_sampler, uv, layer * 3 + RAA_IMP_SURFACE, lod);
    let emissive = textureSampleLevel(raa_imp_linear, raa_imp_sampler, uv, layer * 3 + RAA_IMP_EMISSIVE, lod);
    hit.alpha = albedo.a;
    hit.t = t;
    hit.position = q;
    hit.albedo = albedo.rgb;
    hit.normal = normal.rgb * 2.0 - vec3<f32>(1.0);
    hit.material = vec3<f32>(normal.a, surface.b, surface.a);
    hit.emissive = emissive.rgb;
    return hit;
}

struct RaaImpSurface {
    coverage: f32,
    // World position and shading normal.
    position: vec3<f32>,
    normal: vec3<f32>,
    albedo: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ao: f32,
    emissive: vec3<f32>,
}

// Blends the three views: coverage by the continuous barycentric weights, channels by
// weight x coverage x a soft nearest-hit preference (continuous, as every factor vanishes
// with its barycentric weight).
fn raa_imp_resolve(v: RaaImpVaryings) -> RaaImpSurface {
    let head = raa_imp_table[v.views.w];
    let radius = head.w;
    let emissive_scale = raa_imp_table[v.views.w + 1u].w;
    var w = -v.eye.xyz;
    var o = v.point;
    if (v.eye.w > 0.5) {
        w = normalize(v.point - v.eye.xyz);
    }
    var hits: array<RaaImpHit, 3>;
    var coverage = 0.0;
    var nearest = 1e30;
    for (var i = 0u; i < 3u; i = i + 1u) {
        hits[i] = raa_imp_view_hit(v.views[i], o, w, radius, v.weights.w);
        coverage = coverage + v.weights[i] * hits[i].alpha;
        if (hits[i].alpha > 0.0 && v.weights[i] > 0.001) {
            nearest = min(nearest, hits[i].t);
        }
    }
    var total = 0.0;
    var position = vec3<f32>(0.0);
    var normal = vec3<f32>(0.0);
    var albedo = vec3<f32>(0.0);
    var material = vec3<f32>(0.0);
    var emissive = vec3<f32>(0.0);
    for (var i = 0u; i < 3u; i = i + 1u) {
        let behind = clamp((hits[i].t - nearest) / radius, -1.0, 4.0);
        let k = v.weights[i] * hits[i].alpha * exp(-RAA_IMP_DEPTH_SHARPNESS * behind);
        total = total + k;
        position = position + hits[i].position * k;
        normal = normal + hits[i].normal * k;
        albedo = albedo + hits[i].albedo * k;
        material = material + hits[i].material * k;
        emissive = emissive + hits[i].emissive * k;
    }
    let scale = 1.0 / max(total, 1e-12);
    var out: RaaImpSurface;
    out.coverage = coverage;
    out.position = raa_imp_to_world(v.row0, v.row1, v.row2, position * scale + head.xyz);
    let n = raa_imp_cofactor(v.row0, v.row1, v.row2) * (normal * scale);
    out.normal = n * inverseSqrt(max(dot(n, n), 1e-20));
    out.albedo = albedo * scale;
    out.roughness = material.x * scale;
    out.metallic = material.y * scale;
    out.ao = material.z * scale;
    out.emissive = emissive * scale * emissive_scale;
    return out;
}

// raa impostor part: camera
fn raa_imp_camera_viewer() -> vec4<f32> {
    if (raa_frame.proj[3][3] > 0.5) {
        return vec4<f32>(raa_frame.inv_view[2].xyz, 0.0);
    }
    return vec4<f32>(raa_frame.camera_pos.xyz, 1.0);
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, inst: RaaImpInstance) -> RaaImpVaryings {
    let pixel = 2.0 / max(abs(raa_frame.proj[1][1]) * raa_frame.viewport.y, 1e-6);
    var out = raa_imp_vertex(vertex, inst, raa_imp_camera_viewer(), pixel);
    out.clip = raa_frame.view_proj * out.clip;
    // Depth comes from the fragment; only keep the quad itself from near/far clipping.
    out.clip.z = clamp(out.clip.z, 0.0, max(out.clip.w, 0.0));
    return out;
}

struct RaaImpFragment {
    in: MaterialInput,
    s: MaterialOutput,
    depth: f32,
}

// The resolved surface as the RAA standard-model material interface.
fn raa_imp_fragment(v: RaaImpVaryings) -> RaaImpFragment {
    let r = raa_imp_resolve(v);
    if (r.coverage < 0.5) {
        discard;
    }
    let clip = raa_frame.view_proj * vec4<f32>(r.position, 1.0);
    let depth = clamp(clip.z / clip.w, 0.0, 1.0);
    var record: SurfaceMaterialGpu;
    record.header = vec4<u32>(RAA_MODEL_STANDARD, 0u, 0u, 0u);
    var in: MaterialInput;
    in.position = r.position;
    in.local_position = v.point;
    in.normal = r.normal;
    in.tangent = vec4<f32>(1.0, 0.0, 0.0, 1.0);
    in.uv = vec2<f32>(0.0);
    in.color = vec4<f32>(1.0);
    in.view_dir = normalize(raa_frame.camera_pos.xyz - r.position);
    in.time = raa_frame.camera_pos.w;
    in.front_facing = true;
    in.frag_coord = vec4<f32>(v.clip.xy, depth, v.clip.w);
    in.record = record;
    var s: MaterialOutput;
    s.base_color = r.albedo;
    s.metallic = r.metallic;
    s.roughness = max(r.roughness, 0.03);
    s.emissive = r.emissive;
    s.normal = r.normal;
    s.ao = r.ao;
    s.opacity = 1.0;
    s.ior = 1.5;
    s.attenuation_color = vec3<f32>(1.0);
    s.attenuation_distance = 1e30;
    return RaaImpFragment(in, s, depth);
}

// raa impostor part: prepass
struct RaaImpPrepassTargets {
    @location(0) normal: vec4<f32>,
    @location(1) material: vec4<f32>,
    @location(2) motion: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

fn raa_imp_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

// Camera motion of the resolved point; a moved placement rejects history.
fn raa_imp_motion(world: vec3<f32>, flags: u32) -> vec4<f32> {
    let current = raa_frame.unjittered_view_proj * vec4<f32>(world, 1.0);
    let previous = raa_frame.previous_view_proj * vec4<f32>(world, 1.0);
    if (raa_frame.temporal.z == 0u || current.w <= 0.0 || previous.w <= 0.0) {
        return vec4<f32>(0.0, 0.0, 1.0, 0.0);
    }
    let a = current.xy / current.w;
    let b = previous.xy / previous.w - raa_frame.camera_jitter.zw;
    let reject = select(0.0, 1.0, (flags & RAA_IMP_MOVED) != 0u);
    return vec4<f32>((a.x - b.x) * 0.5, (b.y - a.y) * 0.5, reject, 0.0);
}

@fragment
fn fs_main(v: RaaImpVaryings) -> RaaImpPrepassTargets {
    let f = raa_imp_fragment(v);
    let n = normalize((raa_frame.view * vec4<f32>(f.s.normal, 0.0)).xyz);
    let ior = (f.s.ior - 1.0) / (f.s.ior + 1.0);
    let f0 = mix(vec3<f32>(ior * ior), f.s.base_color, clamp(f.s.metallic, 0.0, 1.0));
    var out: RaaImpPrepassTargets;
    out.normal = vec4<f32>(n, clamp(f.s.roughness, 0.0, 1.0));
    out.material = vec4<f32>(raa_imp_srgb(f0), clamp(f.s.metallic, 0.0, 1.0));
    out.motion = raa_imp_motion(f.in.position, v.flags);
    out.motion.w = raa_reflection_class(f.s, f.in.record);
    out.depth = f.depth;
    return out;
}

// raa impostor part: forward
struct RaaImpForwardTargets {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_main(v: RaaImpVaryings) -> RaaImpForwardTargets {
    let f = raa_imp_fragment(v);
    var out: RaaImpForwardTargets;
    out.color = raa_opaque_lighting(f.in, f.s);
    out.depth = f.depth;
    return out;
}

// raa impostor part: layers
// Forward lightingOutput "layers*": an impostor pixel is already final. It goes to layerEm
// and clears every demodulated layer of whatever it covers.
struct RaaImpLayerTargets {
    @location(0) d0: vec4<f32>,
    @location(1) kd: vec4<f32>,
    @location(2) s0: vec4<f32>,
    @location(3) em: vec4<f32>,
    RAA_IMP_EXTRA_TARGETS
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_main(v: RaaImpVaryings) -> RaaImpLayerTargets {
    let f = raa_imp_fragment(v);
    let color = raa_opaque_lighting(f.in, f.s);
    // Interlaced marks the signal alphas "no sample" (-1), as on every unsampled pixel.
    let interlaced = (RAA_VARIANT_FLAGS & RAA_IMP_INTERLACED) != 0u;
    let signal = select(0.0, -1.0, interlaced);
    var out: RaaImpLayerTargets;
    out.d0 = vec4<f32>(0.0, 0.0, 0.0, signal);
    out.kd = vec4<f32>(0.0, 0.0, 0.0, signal);
    out.s0 = vec4<f32>(0.0);
    out.em = vec4<f32>(color.rgb, 1.0);
    RAA_IMP_EXTRA_WRITES
    out.depth = f.depth;
    return out;
}

// raa impostor part: shadow
struct RaaShadowCasterGpu {
    view_proj: mat4x4<f32>,
}

@group(2) @binding(0) var<uniform> raa_shadow_caster: RaaShadowCasterGpu;

// The centre of projection of `m`: the point (w 1) or direction towards it (w 0) that
// leaves clip x, y and w unchanged.
fn raa_imp_caster_viewer(m: mat4x4<f32>) -> vec4<f32> {
    let t = transpose(m);
    let a = t[0];
    let b = t[1];
    let c = t[3];
    let e = vec4<f32>(
        determinant(mat3x3<f32>(a.yzw, b.yzw, c.yzw)),
        -determinant(mat3x3<f32>(a.xzw, b.xzw, c.xzw)),
        determinant(mat3x3<f32>(a.xyw, b.xyw, c.xyw)),
        -determinant(mat3x3<f32>(a.xyz, b.xyz, c.xyz)),
    );
    let size = length(e.xyz);
    if (abs(e.w) <= size * 1e-6) {
        // Towards the light, depth decreases.
        let d = e.xyz / max(size, 1e-30);
        return vec4<f32>(select(d, -d, dot(t[2].xyz, d) > 0.0), 0.0);
    }
    return vec4<f32>(e.xyz / e.w, 1.0);
}

@vertex
fn vs_main(@builtin(vertex_index) vertex: u32, inst: RaaImpInstance) -> RaaImpVaryings {
    var out = raa_imp_vertex(vertex, inst, raa_imp_caster_viewer(raa_shadow_caster.view_proj), 0.0);
    // The fragment stage casts the light's ray; for an orthographic caster `eye` is its
    // direction.
    out.clip = raa_shadow_caster.view_proj * out.clip;
    out.clip.z = clamp(out.clip.z, 0.0, max(out.clip.w, 0.0));
    return out;
}

@fragment
fn fs_main(v: RaaImpVaryings) -> @builtin(frag_depth) f32 {
    let r = raa_imp_resolve(v);
    if (r.coverage < 0.5) {
        discard;
    }
    let clip = raa_shadow_caster.view_proj * vec4<f32>(r.position, 1.0);
    // frag_depth replaces the rasterizer's biased depth: apply a constant offset here.
    return clamp(clip.z / clip.w + 0.0015, 0.0, 1.0);
}
