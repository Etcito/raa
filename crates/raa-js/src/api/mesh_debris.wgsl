struct Pose {
    center_radius: vec4f,
    rotation: vec4f,
    velocity: vec4f,
    spin: vec4f,
}

struct Step {
    // xz limits of chip centers; remaining vertical limit, floor and drag in motion.
    limits: vec4f,
    motion: vec4f, // dt, floor, floor friction, ceiling
    counts: vec4u, // chip count, vertex count
}

@group(0) @binding(0) var<storage, read> previous: array<Pose>;
@group(0) @binding(1) var<storage, read_write> next: array<Pose>;
@group(0) @binding(2) var<storage, read> rest: array<f32>;
@group(0) @binding(3) var<storage, read> vertices: array<u32>;
@group(0) @binding(4) var<uniform> step: Step;
@group(0) @binding(5) var<storage, read> owners: array<u32>;
@group(0) @binding(6) var<storage, read_write> surface: array<f32>;

fn rotate(q: vec4f, v: vec3f) -> vec3f {
    let twice_cross = 2.0 * cross(q.xyz, v);
    return v + q.w * twice_cross + cross(q.xyz, twice_cross);
}

fn rest_position(index: u32) -> vec3f {
    let i = index * 6u;
    return vec3f(rest[i], rest[i + 1u], rest[i + 2u]);
}

@compute @workgroup_size(64)
fn integrate(@builtin(global_invocation_id) invocation: vec3u) {
    let chip = invocation.x;
    if (chip >= step.counts.x) { return; }
    let pose = previous[chip];
    let dt = step.motion.x;
    var velocity = (pose.velocity.xyz + vec3f(0.0, -9.81 * dt, 0.0)) * exp(-0.45 * dt);
    var spin = pose.spin.xyz * exp(-0.6 * dt);
    var center = pose.center_radius.xyz + velocity * dt;
    var correction = vec3f(0.0);
    var impulse = vec3f(0.0);
    let radius = pose.center_radius.w;

    // Jacobi update: each invocation reads only the immutable prior pose of every neighbor.
    for (var other = 0u; other < step.counts.x; other += 1u) {
        if (other == chip) { continue; }
        let neighbor = previous[other];
        let sum_radius = 0.67 * (radius + neighbor.center_radius.w);
        let separation = center - (neighbor.center_radius.xyz + neighbor.velocity.xyz * dt);
        let distance2 = dot(separation, separation);
        if (distance2 < sum_radius * sum_radius) {
            let distance = sqrt(distance2);
            let fallback = select(-1.0, 1.0, chip > other);
            let direction = select(vec3f(fallback, 0.0, 0.0), separation / max(distance, 1e-6), distance > 1e-6);
            correction += direction * max(0.0, sum_radius - distance - 0.002) * 0.22;
            let closing = dot(velocity - neighbor.velocity.xyz, direction);
            impulse -= direction * min(closing, 0.0) * 0.42;
        }
    }
    center += clamp(correction, vec3f(-0.15), vec3f(0.15));
    velocity += clamp(impulse, vec3f(-7.0), vec3f(7.0));

    let q = pose.rotation;
    let derivative = vec4f(q.w * spin + cross(spin, q.xyz), -dot(spin, q.xyz));
    let rotation = normalize(q + derivative * (0.5 * dt));

    // The collision sphere is deliberately cheap for pairs. For the floor, find the actual
    // lowest rotated hull vertex so a shard settles on its geometry, including narrow slices.
    let base = step.counts.x + 1u;
    var support = 0.0;
    for (var i = vertices[chip]; i < vertices[chip + 1u]; i += 1u) {
        let center_index = base + step.counts.y + chip * 3u;
        let initial = vec3f(
            bitcast<f32>(vertices[center_index]),
            bitcast<f32>(vertices[center_index + 1u]),
            bitcast<f32>(vertices[center_index + 2u])
        );
        support = min(support, rotate(rotation, rest_position(vertices[base + i]) - initial).y);
    }
    if (center.y + support < step.motion.y) {
        center.y = step.motion.y - support;
        let bounce = select(0.0, 0.21, velocity.y < -0.8);
        velocity.y = max(velocity.y, -velocity.y * bounce);
        let drag = exp(-mix(2.0, 18.0, step.motion.z) * dt);
        velocity.x *= drag;
        velocity.z *= drag;
        spin *= drag;
    }
    let clamped_xz = clamp(center.xz, step.limits.xy, step.limits.zw);
    if (center.x != clamped_xz.x) { velocity.x = 0.0; }
    if (center.z != clamped_xz.y) { velocity.z = 0.0; }
    if (center.y > step.motion.w) { velocity.y = min(velocity.y, 0.0); }
    center = vec3f(clamped_xz.x, min(center.y, step.motion.w), clamped_xz.y);
    next[chip] = Pose(vec4f(center, radius), rotation, vec4f(velocity, 0.0), vec4f(spin, 0.0));
}

@compute @workgroup_size(64)
fn rewrite_vertices(@builtin(global_invocation_id) invocation: vec3u) {
    let index = invocation.x;
    if (index >= step.counts.y) { return; }
    let chip = owners[index];
    let center_index = step.counts.x + 1u + step.counts.y + chip * 3u;
    let initial = vec3f(
        bitcast<f32>(vertices[center_index]),
        bitcast<f32>(vertices[center_index + 1u]),
        bitcast<f32>(vertices[center_index + 2u])
    );
    let pose = previous[chip];
    let i = index * 6u;
    let position = pose.center_radius.xyz + rotate(pose.rotation, rest_position(index) - initial);
    let normal = rotate(pose.rotation, vec3f(rest[i + 3u], rest[i + 4u], rest[i + 5u]));
    surface[i] = position.x;
    surface[i + 1u] = position.y;
    surface[i + 2u] = position.z;
    surface[i + 3u] = normal.x;
    surface[i + 4u] = normal.y;
    surface[i + 5u] = normal.z;
}
