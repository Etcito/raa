// Baseline particles (S52): CPU-simulated camera-facing quads, one instance per particle (no
// storage, no compute). Additive kinds (flame, spark, sparkles) blend One/One, the others alpha.

struct PIn {
    // xyz centre, w size (metres)
    @location(0) center: vec4<f32>,
    // linear rgb radiance (emissive included), a opacity
    @location(1) color: vec4<f32>,
    // x rotation (radians), y shape (0 soft disc, 1 streak along the velocity), zw unused
    @location(2) params: vec4<f32>,
    // velocity (streaks)
    @location(3) velocity: vec4<f32>,
}

struct POut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) world: vec3<f32>,
}

@vertex
fn vs_particle(@builtin(vertex_index) index: u32, in: PIn) -> POut {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = corners[index % 6u];
    let right = vec3<f32>(raa_frame.view[0].x, raa_frame.view[1].x, raa_frame.view[2].x);
    let up = vec3<f32>(raa_frame.view[0].y, raa_frame.view[1].y, raa_frame.view[2].y);
    var a = right;
    var b = up;
    var half = vec2<f32>(in.center.w * 0.5);
    if (in.params.y > 0.5 && dot(in.velocity.xyz, in.velocity.xyz) > 1e-6) {
        // Streak: long axis along the screen-projected velocity.
        let v = in.velocity.xyz;
        let fwd = normalize(cross(right, up));
        let along = normalize(v - fwd * dot(v, fwd) + vec3<f32>(1e-6));
        a = along;
        b = normalize(cross(fwd, along));
        half = vec2<f32>(in.center.w * 0.5 + length(v) * 0.03, in.center.w * 0.35);
    } else {
        let s = sin(in.params.x);
        let k = cos(in.params.x);
        a = right * k + up * s;
        b = up * k - right * s;
    }
    let world = in.center.xyz + a * (c.x * half.x) + b * (c.y * half.y);
    var out: POut;
    out.clip = raa_frame.view_proj * vec4<f32>(world, 1.0);
    out.uv = c;
    out.color = in.color;
    out.world = world;
    return out;
}

@fragment
fn fs_particle_alpha(in: POut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    let a = in.color.a * clamp(1.0 - r2, 0.0, 1.0);
    if (a <= 0.002) { discard; }
    let c = apply_fog(in.color.rgb, in.world, false);
    return vec4<f32>(display(c, in.clip), a);
}

@fragment
fn fs_particle_add(in: POut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    let w = clamp(1.0 - r2, 0.0, 1.0);
    let k = w * w * in.color.a;
    if (k <= 0.002) { discard; }
    // Display-referred additive light: the particle's own tone-mapped colour, faded by fog.
    let c = display(in.color.rgb, in.clip) * k;
    let camera = raa_frame.camera_pos.xyz;
    let d = length(in.world - camera);
    let fog = exp(-raa_frame.fog.x * max(d - raa_frame.fog.w, 0.0));
    return vec4<f32>(c * fog, 0.0);
}
