struct Particle {
    p: vec4f,      // xyz and inverse mass
    previous: vec4f, // xyz and wind scale
    before_step: vec4f,
}
struct Constraint {
    ends: vec2u,
    rest_weight: vec2f,
    owner: u32,
    seam: u32,
}
struct Step {
    clock: vec4f, // wall time before first fixed step
}
struct Shot {
    origin_id: vec4f,
    direction_reach: vec4f,
    response: vec4f, // energy after falloff and material response
}
@group(0) @binding(0) var<storage, read_write> particles: array<Particle>;
@group(0) @binding(1) var<storage, read> rest_data: array<u32>;
@group(0) @binding(2) var<storage, read_write> control: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> surface: array<f32>;
@group(0) @binding(4) var<storage, read> constraints: array<Constraint>;
@group(0) @binding(5) var<uniform> step: Step;
@group(0) @binding(6) var<uniform> shot: Shot;
@group(0) @binding(7) var<storage, read_write> event: array<f32>;
var<workgroup> motion_reduce: array<vec2u, 64>;

const NONE: u32 = 0xffffffffu;
const DT: f32 = 1.0 / 120.0;
const HEADER: u32 = 16u;
const FIBER_COUNT: u32 = 512u;
const SLEEP: u32 = 0u;
const QUIET: u32 = 1u;
const MOTION: u32 = 2u;
const PEAK: u32 = 3u;
const CUT: u32 = 4u;
const REMOVED: u32 = 5u;
const FIBER_CURSOR: u32 = 6u;
const RAY_DISTANCE: u32 = 7u;
const RAY_CELL: u32 = 8u;
const STEP_NO: u32 = 9u;
const DIRTY: u32 = 10u;
const STRAIN: u32 = 11u;
const WAKE: u32 = 12u;
const SLEEP_WIND_X: u32 = 13u;
const SLEEP_WIND_Z: u32 = 14u;

fn nx() -> u32 { return rest_data[0]; }
fn ny() -> u32 { return rest_data[1]; }
fn cells() -> u32 { return nx() * ny() * 2u; }
fn vertices() -> u32 { return cells() * 3u; }
fn seams() -> u32 { return rest_data[2]; }
fn inactive(cell: u32) -> bool { return atomicLoad(&control[HEADER + cell]) != 0u; }
fn broken(seam: u32) -> bool {
    return seam != NONE && atomicLoad(&control[HEADER + cells() + seam]) != 0u;
}
fn fibers_offset() -> u32 { return HEADER + cells() + seams() * 2u; }
fn candidates_offset() -> u32 { return fibers_offset() + FIBER_COUNT; }
fn setting(i: u32) -> f32 { return bitcast<f32>(rest_data[8u + i]); }
fn seam_data(s: u32, field: u32) -> u32 { return rest_data[rest_data[3] + s * 6u + field]; }
fn node_record(i: u32, j: u32) -> u32 { return rest_data[4] + (j * (nx() + 1u) + i) * 12u; }
fn rest_warp(i: u32, j: u32) -> f32 { return bitcast<f32>(rest_data[rest_data[6] + j * (nx() + 1u) + i]); }

fn point(vertex: u32) -> vec3f {
    let a = vertex * 6u;
    return vec3f(surface[a], surface[a + 1u], surface[a + 2u]);
}
fn store_point(vertex: u32, p: vec3f) {
    let a = vertex * 6u;
    surface[a] = p.x;
    surface[a + 1u] = p.y;
    surface[a + 2u] = p.z;
}
fn store_normal(vertex: u32, n: vec3f) {
    let a = vertex * 6u + 3u;
    surface[a] = n.x;
    surface[a + 1u] = n.y;
    surface[a + 2u] = n.z;
}
fn safe_normal(v: vec3f) -> vec3f {
    if (dot(v, v) <= 1e-20) { return vec3f(0, 0, -1); }
    return normalize(v);
}
fn face_normal(cell: u32) -> vec3f {
    let a = cell * 3u;
    let p = point(a);
    return cross(point(a + 1u) - p, point(a + 2u) - p);
}
fn hash01(seed: u32) -> f32 {
    var n = (seed ^ 61u) ^ (seed >> 16u);
    n += n << 3u;
    n ^= n >> 4u;
    n *= 0x27d4eb2du;
    n ^= n >> 15u;
    return f32(n) / 4294967296.0;
}
fn add_fiber(s: u32, side: u32) {
    let slot = atomicAdd(&control[FIBER_CURSOR], 1u) % FIBER_COUNT;
    atomicStore(&control[fibers_offset() + slot], s * 2u + side + 1u);
}
fn break_seam(s: u32) {
    if (atomicExchange(&control[HEADER + cells() + s], 1u) != 0u) { return; }
    atomicAdd(&control[CUT], 1u);
    if (!inactive(seam_data(s, 0u))) { add_fiber(s, 0u); }
    if (!inactive(seam_data(s, 1u))) { add_fiber(s, 1u); }
}

@compute @workgroup_size(1)
fn begin_frame() { atomicStore(&control[STEP_NO], 0u); }

fn wind_at_step() -> vec2f {
    let t = step.clock.x + f32(atomicLoad(&control[STEP_NO]) - 1u) * DT;
    let wind = setting(0u);
    let gust = wind * (0.62 + 0.24 * sin(t * 1.31) + 0.14 * sin(t * 2.71 + 1.2));
    return vec2f(wind * 0.13 * sin(t * 0.83 + 0.4), gust * (0.58 + 0.24 * sin(t * 2.13 + 1.1)));
}
@compute @workgroup_size(1)
fn begin_step() {
    atomicAdd(&control[STEP_NO], 1u);
    if (atomicLoad(&control[SLEEP]) != 0u) {
        let prior = vec2f(bitcast<f32>(atomicLoad(&control[SLEEP_WIND_X])), bitcast<f32>(atomicLoad(&control[SLEEP_WIND_Z])));
        if (distance(wind_at_step(), prior) < 0.20) { return; }
        atomicStore(&control[SLEEP], 0u);
        atomicStore(&control[QUIET], 0u);
        atomicStore(&control[WAKE], 1u);
    }
    atomicStore(&control[MOTION], 0u);
    atomicStore(&control[PEAK], 0u);
    atomicStore(&control[STRAIN], 0u);
    atomicStore(&control[DIRTY], 1u);
}
@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) g: vec3u) {
    let v = g.x;
    if (v >= vertices() || atomicLoad(&control[SLEEP]) != 0u || inactive(v / 3u)) { return; }
    let old = particles[v];
    if (old.p.w == 0.0) { return; }
    let velocity = select(old.p.xyz - old.previous.xyz, vec3f(0), atomicLoad(&control[WAKE]) != 0u);
    let wind = wind_at_step();
    particles[v].before_step = old.p;
    particles[v].p = vec4f(old.p.xyz + velocity * setting(8u)
        + vec3f(wind.x * old.previous.w, -9.81, wind.y * old.previous.w) * (DT * DT), old.p.w);
    particles[v].previous = vec4f(old.p.xyz, old.previous.w);
}
fn solve_constraint(c: Constraint) {
    if (c.seam == NONE) {
        if (inactive(c.owner)) { return; }
    } else if (broken(c.seam)) { return; }
    let a = particles[c.ends.x].p;
    let b = particles[c.ends.y].p;
    let delta = b.xyz - a.xyz;
    let d2 = dot(delta, delta);
    if (d2 <= 1e-18 || a.w + b.w == 0.0) { return; }
    var weight = c.rest_weight.y;
    if (c.rest_weight.x != 0.0) {
        let distance = sqrt(d2);
        weight *= (distance - c.rest_weight.x) / distance;
    } else if (c.seam != NONE && d2 > setting(1u)) {
        if (atomicLoad(&control[HEADER + cells() + seams() + c.seam]) != 0u) {
            break_seam(c.seam);
            return;
        }
        weight = 1.0;
    }
    let adjustment = delta * (weight / (a.w + b.w));
    particles[c.ends.x].p = vec4f(a.xyz + adjustment * a.w, a.w);
    particles[c.ends.y].p = vec4f(b.xyz - adjustment * b.w, b.w);
}

// Each lane owns a triangle, or a seam between two triangles in a disjoint matching.
@compute @workgroup_size(64)
fn solve_cells(@builtin(global_invocation_id) g: vec3u) {
    let first = g.x * 3u;
    if (first >= arrayLength(&constraints) || atomicLoad(&control[SLEEP]) != 0u) { return; }
    for (var i = 0u; i < 3u; i++) { solve_constraint(constraints[first + i]); }
}
@compute @workgroup_size(64)
fn solve_seams(@builtin(global_invocation_id) g: vec3u) {
    let first = g.x * 3u;
    if (first >= arrayLength(&constraints) || atomicLoad(&control[SLEEP]) != 0u) { return; }
    for (var i = 0u; i < 3u; i++) { solve_constraint(constraints[first + i]); }
}

fn corners(i: u32, j: u32) -> array<u32, 6> {
    let record=node_record(i,j);
    var v: array<u32,6>;
    for (var k=0u;k<6u;k++) { v[k]=rest_data[record+k]; }
    return v;
}
@compute @workgroup_size(64)
fn support(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x;
    if (i > nx() || atomicLoad(&control[SLEEP]) != 0u) { return; }
    var prior = vec3f(0);
    var has_prior = false;
    for (var j = 0u; j <= ny(); j++) {
        let v = corners(i, j);
        var average = vec3f(0);
        var count = 0u;
        var live = 0u;
        for (var k = 0u; k < 6u; k++) {
            if (v[k] == NONE || inactive(v[k] / 3u)) { continue; }
            average += particles[v[k]].p.xyz;
            count++;
            live |= 1u << k;
        }
        if (count == 0u) { has_prior = false; continue; }
        average /= f32(count);
        let welds=joined(i,j,v);
        var split=false;
        for (var k=0u;k<6u;k++) {
            if ((live&(1u<<k))!=0u && welds[k]!=live) { split=true; }
        }
        if (split) { has_prior=false; continue; }
        var spread = 0.0;
        for (var k = 0u; k < 6u; k++) {
            if ((live & (1u << k)) == 0u) { continue; }
            let d = particles[v[k]].p.xyz - average;
            spread = max(spread, dot(d, d));
        }
        if (spread > setting(2u)) { has_prior = false; continue; }
        if (j == 0u || !has_prior) { prior = average; has_prior = true; continue; }
        var d = average - prior;
        let d2 = dot(d, d);
        let rest = rest_warp(i, j);
        if (d2 > (rest + 1e-5) * (rest + 1e-5)) {
            d *= rest * inverseSqrt(d2);
            let correction = prior + d - average;
            for (var k = 0u; k < 6u; k++) {
                if ((live & (1u << k)) == 0u) { continue; }
                let p = particles[v[k]];
                particles[v[k]].p = vec4f(p.p.xyz + correction, p.p.w);
                particles[v[k]].previous = vec4f(p.previous.xyz + correction, p.previous.w);
            }
        }
        prior += d;
    }
}
@compute @workgroup_size(64)
fn motion(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    let v = g.x;
    var sample = vec2u(0);
    if (v < vertices() && atomicLoad(&control[SLEEP]) == 0u && !inactive(v / 3u)) {
        var p = particles[v];
        if (p.p.w != 0.0) {
            let floor = setting(3u);
            if (p.p.y < floor) {
                p.p.y = floor;
                p.previous = vec4f((p.previous.x + p.p.x) * 0.5, floor,
                    (p.previous.z + p.p.z) * 0.5, p.previous.w);
                particles[v] = p;
            }
            let d = p.p.xyz - p.before_step.xyz;
            let length2 = dot(d, d);
            sample = vec2u(u32(min(20000.0, length2 * 1e9)), bitcast<u32>(length2));
        }
    }
    motion_reduce[lane] = sample;
    workgroupBarrier();
    for (var half = 32u; half > 0u; half >>= 1u) {
        if (lane < half) {
            let other = motion_reduce[lane + half];
            let current = motion_reduce[lane];
            motion_reduce[lane] = vec2u(current.x + other.x, max(current.y, other.y));
        }
        workgroupBarrier();
    }
    if (lane == 0u && motion_reduce[0].y > 0u) {
        atomicAdd(&control[MOTION], motion_reduce[0].x);
        atomicMax(&control[PEAK], motion_reduce[0].y);
    }
}
// Post-projection residual of structural edges and unbroken welds, in cell-width units.
@compute @workgroup_size(64)
fn measure_constraints(@builtin(global_invocation_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    var residual = 0.0;
    if (atomicLoad(&control[SLEEP]) == 0u && g.x < arrayLength(&constraints)) {
        let c = constraints[g.x];
        if ((c.seam == NONE && !inactive(c.owner)) || (c.seam != NONE && !broken(c.seam))) {
            let length_now = distance(particles[c.ends.x].p.xyz, particles[c.ends.y].p.xyz);
            residual = abs(length_now - c.rest_weight.x) / max(c.rest_weight.x, setting(7u));
        }
    }
    motion_reduce[lane].x = bitcast<u32>(residual);
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { motion_reduce[lane].x = max(motion_reduce[lane].x, motion_reduce[lane + stride].x); }
        workgroupBarrier();
    }
    if (lane == 0u) { atomicMax(&control[STRAIN], motion_reduce[0].x); }
}
@compute @workgroup_size(1)
fn end_step() {
    if (atomicLoad(&control[SLEEP]) != 0u) { return; }
    let count = (cells() - atomicLoad(&control[REMOVED])) * 3u;
    let residual = bitcast<f32>(atomicLoad(&control[STRAIN]));
    let quiet = residual <= 0.10 && atomicLoad(&control[MOTION]) <= 65u * count
        && bitcast<f32>(atomicLoad(&control[PEAK])) <= (0.14 * DT) * (0.14 * DT);
    if (quiet) {
        if (atomicAdd(&control[QUIET], 1u) + 1u >= u32(setting(9u))) {
            let wind = wind_at_step();
            atomicStore(&control[SLEEP_WIND_X], bitcast<u32>(wind.x));
            atomicStore(&control[SLEEP_WIND_Z], bitcast<u32>(wind.y));
            atomicStore(&control[SLEEP], 1u);
        }
    } else {
        let count_before = atomicLoad(&control[QUIET]);
        let strong = residual > 0.14 || atomicLoad(&control[MOTION]) > 180u * count
            || bitcast<f32>(atomicLoad(&control[PEAK])) > (0.20 * DT) * (0.20 * DT);
        atomicStore(&control[QUIET], select(count_before - min(count_before, 2u), 0u, strong));
    }
    atomicStore(&control[WAKE], 0u);
}

fn joined(i: u32, j: u32, v: array<u32, 6>) -> array<u32, 6> {
    var group = array<u32, 6>(1u, 2u, 4u, 8u, 16u, 32u);
    var live = 0u;
    for (var k = 0u; k < 6u; k++) {
        if (v[k] != NONE && !inactive(v[k] / 3u)) { live |= 1u << k; }
    }
    let record=node_record(i,j)+6u;
    for (var k=0u;k<6u;k++) {
        let link=rest_data[record+k];
        if (link==NONE || broken(link>>6u)) { continue; }
        let a=(link>>3u)&7u;
        let b=link&7u;
        let pair=(1u<<a)|(1u<<b);
        if ((live&pair)==pair) { group[a]|=1u<<b; group[b]|=1u<<a; }
    }
    for (var k=0u;k<6u;k++) {
        for (var n=0u;n<6u;n++) {
            if ((group[n]&(1u<<k))!=0u) { group[n]|=group[k]; }
        }
    }
    return group;
}
@compute @workgroup_size(64)
fn write_positions(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x % (nx() + 1u);
    let j = g.x / (nx() + 1u);
    if (j > ny() || atomicLoad(&control[DIRTY]) == 0u) { return; }
    let v = corners(i, j);
    let groups = joined(i, j, v);
    for (var k = 0u; k < 6u; k++) {
        if (v[k] == NONE) { continue; }
        var p = vec3f(0);
        if (inactive(v[k] / 3u)) {
            let a = (v[k] / 3u) * 3u;
            p = (particles[a].p.xyz + particles[a+1u].p.xyz + particles[a+2u].p.xyz) / 3.0;
        } else {
            for (var m = 0u; m < 6u; m++) {
                if ((groups[k] & (1u << m)) != 0u) { p += particles[v[m]].p.xyz; }
            }
            p /= f32(countOneBits(groups[k]));
        }
        store_point(v[k], p);
    }
}
@compute @workgroup_size(64)
fn write_normals(@builtin(global_invocation_id) g: vec3u) {
    let i = g.x % (nx() + 1u);
    let j = g.x / (nx() + 1u);
    if (j > ny() || atomicLoad(&control[DIRTY]) == 0u) { return; }
    let v = corners(i, j);
    let groups = joined(i, j, v);
    for (var k = 0u; k < 6u; k++) {
        if (v[k] == NONE) { continue; }
        var n = vec3f(0);
        if (!inactive(v[k] / 3u)) {
            for (var m = 0u; m < 6u; m++) {
                if ((groups[k] & (1u << m)) != 0u) { n += face_normal(v[m] / 3u); }
            }
        }
        store_normal(v[k], safe_normal(n));
    }
}
@compute @workgroup_size(64)
fn write_fibers(@builtin(global_invocation_id) g: vec3u) {
    let slot = g.x;
    if (slot >= FIBER_COUNT || atomicLoad(&control[DIRTY]) == 0u) { return; }
    let assignment = atomicLoad(&control[fibers_offset() + slot]);
    let s = (assignment - 1u) / 2u;
    let side = (assignment - 1u) % 2u;
    let base = vertices() + slot * 9u;
    var p = vec3f(0);
    var q = vec3f(0);
    var n = vec3f(0, 0, -1);
    var usable = false;
    if (assignment > 0u) {
        let cell = seam_data(s, side);
        if (!inactive(cell)) {
            p = point(seam_data(s, 2u + side * 2u));
            q = point(seam_data(s, 3u + side * 2u));
            n = safe_normal(face_normal(cell));
            usable = true;
        }
    }
    let edge = q - p;
    let curl = safe_normal(cross(edge, n)) * select(1.0, -1.0, side == 1u);
    for (var f = 0u; f < 3u; f++) {
        let t = 0.22 + 0.28 * f32(f);
        let l = select(0.0, setting(4u) * (0.72 + 0.7 * hash01(s * 53u + f * 17u + side * 7u)), usable);
        let p0 = p + edge * (t - 0.055);
        let p1 = p + edge * (t + 0.055);
        let p2 = p + edge * t + curl * l * 0.42 - vec3f(0, l * 0.86, 0);
        store_point(base + f * 3u, p0);
        store_point(base + f * 3u + 1u, p1);
        store_point(base + f * 3u + 2u, p2);
        let normal = safe_normal(cross(p1 - p0, p2 - p0));
        for (var k = 0u; k < 3u; k++) { store_normal(base + f * 3u + k, normal); }
    }
}
@compute @workgroup_size(1)
fn end_surface() { atomicStore(&control[DIRTY], 0u); }

@compute @workgroup_size(1)
fn begin_shot() {
    atomicStore(&control[RAY_DISTANCE], bitcast<u32>(shot.direction_reach.w));
    atomicStore(&control[RAY_CELL], NONE);
}
fn ray_triangle(a: u32, b: u32, c: u32, best: f32) -> f32 {
    let p = point(a);
    let e1 = point(b) - p;
    let e2 = point(c) - p;
    let dir = shot.direction_reach.xyz;
    let cross_dir = cross(dir, e2);
    let det = dot(e1, cross_dir);
    if (abs(det) < 1e-9) { return best; }
    let offset = shot.origin_id.xyz - p;
    let u = dot(offset, cross_dir) / det;
    let q = cross(offset, e1);
    let v = dot(dir, q) / det;
    let t = dot(e2, q) / det;
    if (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > 1e-6 && t < best) { return t; }
    return best;
}
@compute @workgroup_size(64)
fn raycast(@builtin(global_invocation_id) g: vec3u) {
    let cell = g.x;
    if (cell >= cells()) { return; }
    var t = shot.direction_reach.w;
    if (!inactive(cell)) {
        let a = cell * 3u;
        t = ray_triangle(a, a + 1u, a + 2u, t);
    }
    let bits = bitcast<u32>(t);
    atomicStore(&control[candidates_offset() + cell], bits);
    if (t < shot.direction_reach.w) { atomicMin(&control[RAY_DISTANCE], bits); }
}
@compute @workgroup_size(64)
fn choose_hit(@builtin(global_invocation_id) g: vec3u) {
    let cell = g.x;
    if (cell >= cells()) { return; }
    let t = atomicLoad(&control[RAY_DISTANCE]);
    if (t != bitcast<u32>(shot.direction_reach.w) && t == atomicLoad(&control[candidates_offset() + cell])) {
        atomicMin(&control[RAY_CELL], cell);
    }
}
@compute @workgroup_size(1)
fn wake_hit() {
    if (atomicLoad(&control[RAY_CELL]) == NONE) { return; }
    if (atomicExchange(&control[SLEEP], 0u) != 0u) { atomicStore(&control[WAKE], 1u); }
    atomicStore(&control[QUIET], 0u);
    atomicStore(&control[DIRTY], 1u);
}
@compute @workgroup_size(64)
fn tear_cells(@builtin(global_invocation_id) g: vec3u) {
    let cell = g.x;
    let hit = atomicLoad(&control[RAY_CELL]);
    if (cell >= cells() || hit == NONE || inactive(cell)) { return; }
    let quad=cell/2u;
    let hit_quad=hit/2u;
    let d=vec2f(f32(quad%nx())-f32(hit_quad%nx()),f32(quad/nx())-f32(hit_quad/nx()));
    let scale=clamp(sqrt(shot.response.x),0.1,3.0);
    let rr=setting(5u)*scale;
    if(dot(d,d)>rr*rr) {return;}
    let t=bitcast<f32>(atomicLoad(&control[RAY_DISTANCE]));
    let x=shot.origin_id.xyz+shot.direction_reach.xyz*t;
    let a=cell*3u;
    let center=(point(a)+point(a+1u)+point(a+2u))/3.0;
    let r=setting(6u)*scale*(0.79+0.25*hash01(cell*53u+hit*17u));
    if (cell==hit || distance(center,x)<=r) {
        atomicStore(&control[HEADER + cell], 1u);
        atomicAdd(&control[REMOVED], 1u);
    }
}
@compute @workgroup_size(64)
fn tear_seams(@builtin(global_invocation_id) g: vec3u) {
    let s = g.x;
    let hit = atomicLoad(&control[RAY_CELL]);
    if (s >= seams() || hit == NONE || broken(s)) { return; }
    let cell_a = seam_data(s, 0u);
    let cell_b = seam_data(s, 1u);
    if (inactive(cell_a) || inactive(cell_b)) { break_seam(s); return; }
    let t = bitcast<f32>(atomicLoad(&control[RAY_DISTANCE]));
    let dir = shot.direction_reach.xyz;
    let x = shot.origin_id.xyz + dir * t;
    let normal = safe_normal(face_normal(hit));
    let projected = dir - normal * dot(dir, normal);
    let down = vec3f(0, -1, 0);
    let tangent = safe_normal(select(projected, down - normal * dot(down, normal), length(projected) < 0.2));
    let radius = setting(6u) * clamp(sqrt(shot.response.x),0.1,3.0);
    let sweep = min(shot.direction_reach.w - t, max(0.16, radius * 5.0));
    let midpoint = (point(seam_data(s, 2u)) + point(seam_data(s, 3u))) * 0.5;
    let delta = midpoint - x;
    let away = delta - tangent * clamp(dot(delta, tangent), 0.0, sweep);
    if (dot(away, away) > radius * radius * 1.5876) { return; }
    let increment = max(setting(7u) * 0.4, radius * 0.5);
    var sample_index = 0u;
    for (var travel = 0.0; travel <= sweep; travel += increment) {
        let offset = delta - tangent * travel;
        let d2 = dot(offset, offset);
        let ragged = radius * (0.78 + 0.48 * hash01(s * 31u + sample_index * 131u));
        if (d2 <= ragged * ragged) { break_seam(s); return; }
        if (d2 <= radius * radius) { atomicStore(&control[HEADER + cells() + seams() + s], 1u); }
        sample_index++;
    }
}
@compute @workgroup_size(1)
fn write_event() {
    let hit = atomicLoad(&control[RAY_CELL]);
    event[0] = shot.origin_id.w;
    event[1] = select(0.0, 1.0, hit != NONE);
    if (hit != NONE) {
        let t = bitcast<f32>(atomicLoad(&control[RAY_DISTANCE]));
        let x = shot.origin_id.xyz + shot.direction_reach.xyz * t;
        var n = safe_normal(face_normal(hit));
        if (dot(n, shot.direction_reach.xyz) > 0.0) { n = -n; }
        event[2] = x.x; event[3] = x.y; event[4] = x.z;
        event[5] = n.x; event[6] = n.y; event[7] = n.z;
    }
    event[8] = f32(atomicLoad(&control[CUT]));
    event[9] = f32(atomicLoad(&control[REMOVED]));
    event[10] = f32(atomicLoad(&control[SLEEP]));
    event[11] = f32(min(FIBER_COUNT, atomicLoad(&control[FIBER_CURSOR])));
}
