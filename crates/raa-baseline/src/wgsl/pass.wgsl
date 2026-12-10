// Baseline forward pass (S52): composed as prelude + LIB + one material function + this file.
// Static and skinned vertex entry points; one fragment entry point shades the material output
// with the sun (one shadow map), the flat ambient and the cluster's capped local lights, then applies
// the height fog and the display transform inline (no HDR target, no post pass).

struct VIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(7) slot: u32,
}

struct VInSkinned {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
    @location(7) slot: u32,
}

// Baked instances (gl.baked): per-vertex RGBM8 light, L = rgb * a * 8 (linear).
struct VInBaked {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(7) slot: u32,
    @location(8) indirect: vec4<f32>,
    @location(9) direct: vec4<f32>,
}

struct VInSkinnedBaked {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
    @location(7) slot: u32,
    @location(8) indirect: vec4<f32>,
    @location(9) direct: vec4<f32>,
}

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) local: vec3<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) tangent: vec4<f32>,
    @location(4) uv: vec2<f32>,
    @location(5) color: vec4<f32>,
    @location(6) @interpolate(flat) instance: u32,
    // Baked light (linear), w = 1 when the instance holds that data (0 from the unbaked entry points).
    @location(7) baked_i: vec4<f32>,
    @location(8) baked_d: vec4<f32>,
}

fn raa_instance_texel(instance: u32, k: u32) -> vec4<f32> {
    let t = instance * RAA_INSTANCE_TEXELS + k;
    return textureLoad(raa_instance_tex, vec2<i32>(i32(t % RAA_DATA_WIDTH), i32(t / RAA_DATA_WIDTH)), 0);
}

fn raa_palette_texel(t: u32) -> vec4<f32> {
    return textureLoad(raa_palette_tex, vec2<i32>(i32(t % RAA_DATA_WIDTH), i32(t / RAA_DATA_WIDTH)), 0);
}

// Affine transform as three rows (x, y, z of the result).
struct Affine {
    r0: vec4<f32>,
    r1: vec4<f32>,
    r2: vec4<f32>,
}

fn affine_point(m: Affine, p: vec3<f32>) -> vec3<f32> {
    let h = vec4<f32>(p, 1.0);
    return vec3<f32>(dot(m.r0, h), dot(m.r1, h), dot(m.r2, h));
}

fn affine_dir(m: Affine, d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(dot(m.r0.xyz, d), dot(m.r1.xyz, d), dot(m.r2.xyz, d));
}

// Normal transform: the cofactor matrix of the 3x3 part (inverse transpose up to scale).
fn affine_normal(m: Affine, n: vec3<f32>) -> vec3<f32> {
    let c0 = vec3<f32>(m.r0.x, m.r1.x, m.r2.x);
    let c1 = vec3<f32>(m.r0.y, m.r1.y, m.r2.y);
    let c2 = vec3<f32>(m.r0.z, m.r1.z, m.r2.z);
    let cof = mat3x3<f32>(cross(c1, c2), cross(c2, c0), cross(c0, c1));
    let det = dot(c0, cross(c1, c2));
    return (cof * n) * select(1.0, -1.0, det < 0.0);
}

fn instance_model(instance: u32) -> Affine {
    return Affine(raa_instance_texel(instance, 0u), raa_instance_texel(instance, 1u), raa_instance_texel(instance, 2u));
}

fn finish_vertex(instance: u32, local: vec3<f32>, normal: vec3<f32>, tangent: vec4<f32>, uv: vec2<f32>, color: vec4<f32>) -> VOut {
    let m = instance_model(instance);
    let world = affine_point(m, local);
    var out: VOut;
    out.clip = raa_frame.view_proj * vec4<f32>(world, 1.0);
    out.world = world;
    out.local = local;
    out.normal = affine_normal(m, normal);
    out.tangent = vec4<f32>(affine_dir(m, tangent.xyz), tangent.w);
    out.uv = uv;
    out.color = color;
    out.instance = instance;
    out.baked_i = vec4<f32>(0.0);
    out.baked_d = vec4<f32>(0.0);
    return out;
}

// Instance texel 9: x = holds indirect light, y = holds direct light, z = probe-lit (texels 10..15 = its ambient cube).
fn with_baked(o: VOut, indirect: vec4<f32>, direct: vec4<f32>) -> VOut {
    let f = raa_instance_texel(o.instance, 9u);
    var out = o;
    out.baked_i = vec4<f32>(indirect.rgb * (indirect.a * 8.0), f.x);
    out.baked_d = vec4<f32>(direct.rgb * (direct.a * 8.0), f.y);
    return out;
}

// The ambient cube (+X, -X, +Y, -Y, +Z, -Z) of a probe-lit instance along `n`.
fn ambient_cube(instance: u32, n: vec3<f32>) -> vec3<f32> {
    let n2 = n * n;
    let x = select(raa_instance_texel(instance, 11u), raa_instance_texel(instance, 10u), n.x >= 0.0).rgb;
    let y = select(raa_instance_texel(instance, 13u), raa_instance_texel(instance, 12u), n.y >= 0.0).rgb;
    let z = select(raa_instance_texel(instance, 15u), raa_instance_texel(instance, 14u), n.z >= 0.0).rgb;
    return n2.x * x + n2.y * y + n2.z * z;
}

@vertex
fn vs_static(in: VIn) -> VOut {
    return finish_vertex(in.slot, in.position, in.normal, in.tangent, in.uv, in.color);
}

fn joint(base: u32, j: u32) -> Affine {
    let t = (base + j) * 3u;
    return Affine(raa_palette_texel(t), raa_palette_texel(t + 1u), raa_palette_texel(t + 2u));
}

fn skinned_vertex(in: VInSkinned) -> VOut {
    let info = raa_instance_texel(in.slot, 4u);
    let base = u32(info.y);
    let count = u32(info.z);
    var p = in.position;
    var n = in.normal;
    var t = in.tangent.xyz;
    if (count > 0u) {
        let w = in.weights;
        let j = min(in.joints, vec4<u32>(count - 1u));
        let a = joint(base, j.x);
        let b = joint(base, j.y);
        let c = joint(base, j.z);
        let d = joint(base, j.w);
        let m = Affine(
            a.r0 * w.x + b.r0 * w.y + c.r0 * w.z + d.r0 * w.w,
            a.r1 * w.x + b.r1 * w.y + c.r1 * w.z + d.r1 * w.w,
            a.r2 * w.x + b.r2 * w.y + c.r2 * w.z + d.r2 * w.w,
        );
        p = affine_point(m, in.position);
        n = affine_dir(m, in.normal);
        t = affine_dir(m, in.tangent.xyz);
    }
    return finish_vertex(in.slot, p, n, vec4<f32>(t, in.tangent.w), in.uv, in.color);
}

@vertex
fn vs_skinned(in: VInSkinned) -> VOut {
    return skinned_vertex(in);
}

@vertex
fn vs_static_baked(in: VInBaked) -> VOut {
    return with_baked(finish_vertex(in.slot, in.position, in.normal, in.tangent, in.uv, in.color), in.indirect, in.direct);
}

@vertex
fn vs_skinned_baked(in: VInSkinnedBaked) -> VOut {
    let s = VInSkinned(in.position, in.normal, in.uv, in.tangent, in.color, in.joints, in.weights, in.slot);
    return with_baked(skinned_vertex(s), in.indirect, in.direct);
}

// ---- the sun's shadow map (depth only, no fragment stage) ----
// The shadow entry points take only what they read: each vertex attribute costs GL calls at every draw under WebGL2.

struct VInShadow {
    @location(0) position: vec3<f32>,
    @location(7) slot: u32,
}

struct VInShadowSkinned {
    @location(0) position: vec3<f32>,
    @location(5) joints: vec4<u32>,
    @location(6) weights: vec4<f32>,
    @location(7) slot: u32,
}

// Merged static casters (S52.4): positions already in world space.
struct VInWorld {
    @location(0) position: vec3<f32>,
}

// The world position `skinned_vertex` gives (the same arithmetic, without the normal and tangent).
fn shadow_skinned_world(in: VInShadowSkinned) -> vec3<f32> {
    let info = raa_instance_texel(in.slot, 4u);
    let base = u32(info.y);
    let count = u32(info.z);
    var p = in.position;
    if (count > 0u) {
        let w = in.weights;
        let j = min(in.joints, vec4<u32>(count - 1u));
        let a = joint(base, j.x);
        let b = joint(base, j.y);
        let c = joint(base, j.z);
        let d = joint(base, j.w);
        let m = Affine(
            a.r0 * w.x + b.r0 * w.y + c.r0 * w.z + d.r0 * w.w,
            a.r1 * w.x + b.r1 * w.y + c.r1 * w.z + d.r1 * w.w,
            a.r2 * w.x + b.r2 * w.y + c.r2 * w.z + d.r2 * w.w,
        );
        p = affine_point(m, in.position);
    }
    return affine_point(instance_model(in.slot), p);
}

@vertex
fn vs_shadow(in: VInShadow) -> @builtin(position) vec4<f32> {
    let world = affine_point(instance_model(in.slot), in.position);
    return raa_frame.shadow_mat * vec4<f32>(world, 1.0);
}

@vertex
fn vs_shadow_skinned(in: VInShadowSkinned) -> @builtin(position) vec4<f32> {
    return raa_frame.shadow_mat * vec4<f32>(shadow_skinned_world(in), 1.0);
}

@vertex
fn vs_shadow_world(in: VInWorld) -> @builtin(position) vec4<f32> {
    return raa_frame.shadow_mat * vec4<f32>(in.position, 1.0);
}

// The near sun cascade and the spot light's map.
@vertex
fn vs_shadow_near(in: VInShadow) -> @builtin(position) vec4<f32> {
    let world = affine_point(instance_model(in.slot), in.position);
    return raa_frame.shadow_near_mat * vec4<f32>(world, 1.0);
}

@vertex
fn vs_shadow_near_skinned(in: VInShadowSkinned) -> @builtin(position) vec4<f32> {
    return raa_frame.shadow_near_mat * vec4<f32>(shadow_skinned_world(in), 1.0);
}

@vertex
fn vs_shadow_near_world(in: VInWorld) -> @builtin(position) vec4<f32> {
    return raa_frame.shadow_near_mat * vec4<f32>(in.position, 1.0);
}

@vertex
fn vs_shadow_spot(in: VInShadow) -> @builtin(position) vec4<f32> {
    let world = affine_point(instance_model(in.slot), in.position);
    return raa_frame.spot_mat * vec4<f32>(world, 1.0);
}

@vertex
fn vs_shadow_spot_skinned(in: VInShadowSkinned) -> @builtin(position) vec4<f32> {
    return raa_frame.spot_mat * vec4<f32>(shadow_skinned_world(in), 1.0);
}

@vertex
fn vs_shadow_spot_world(in: VInWorld) -> @builtin(position) vec4<f32> {
    return raa_frame.spot_mat * vec4<f32>(in.position, 1.0);
}

// ---- fragment ----

struct FOut {
    @location(0) color: vec4<f32>,
}

@fragment
fn fs_main(in: VOut, @builtin(front_facing) front: bool) -> FOut {
    let record = raa_batch.record;
    let tint = raa_instance_texel(in.instance, 3u);
    let info = raa_instance_texel(in.instance, 4u);
    mat_instance_tint = tint;
    mat_instance_tint_set = info.x;
    let view = raa_frame.camera_pos.xyz - in.world;
    let v = normalize(view);
    var n = normalize(in.normal);
    if (!front && (record.header.z & RAA_FLAG_DOUBLE_SIDED) != 0u) {
        n = -n;
    }
    var mi: MaterialInput;
    mi.position = in.world;
    mi.local_position = in.local;
    mi.normal = n;
    mi.tangent = vec4<f32>(normalize(in.tangent.xyz + vec3<f32>(1e-6)), in.tangent.w);
    mi.uv = in.uv;
    mi.color = in.color;
    mi.view_dir = v;
    mi.time = raa_frame.camera_pos.w;
    mi.front_facing = front;
    mi.frag_coord = in.clip;
    mi.instance_params = array<vec4<f32>, 4>(
        raa_instance_texel(in.instance, 5u), raa_instance_texel(in.instance, 6u),
        raa_instance_texel(in.instance, 7u), raa_instance_texel(in.instance, 8u));
    mi.record = record;
    var s = material_main(mi);
    let shading_flags = u32(raa_frame.shading.w);
    if ((shading_flags & 2u) != 0u) {
        // gl.materials normal maps off: the interpolated vertex normal.
        s.normal = n;
    }
    if (raa_batch.info.y == 0u) {
        s.base_color = s.base_color * tint.rgb;
    }
    s.opacity = s.opacity * tint.a;
    s.roughness = clamp(s.roughness, 0.03, 1.0);
    var hdr: vec3<f32>;
    let flags = record.header.z;
    if (record.header.x == RAA_MODEL_FLAT || (flags & RAA_FLAG_UNLIT) != 0u) {
        hdr = s.base_color + s.emissive;
    } else {
        let sn = normalize(s.normal);
        let gn = normalize(in.normal);
        hdr = s.emissive;
        // gl.baked: indirect replaces the ambient; with mode all, the direct light replaces the sun and local lights.
        let baked_mode = u32(raa_frame.baked.x);
        let baked_i = baked_mode >= 1u && in.baked_i.w > 0.5;
        let baked_d = baked_mode == 2u && in.baked_d.w > 0.5;
        var sun_vis = 1.0;
        if (!baked_d) {
            sun_vis = sun_shadow(in.world, gn);
            hdr = hdr + direct(s, sn, v, -raa_frame.sun_dir.xyz, raa_frame.sun_color.rgb) * sun_vis;
        }
        var sky_ambient: vec3<f32>;
        var diffuse_k = 1.0 - 0.5 * s.metallic;
        if (baked_i) {
            sky_ambient = in.baked_i.rgb * raa_frame.baked.y;
            diffuse_k = 1.0 - s.metallic;
        } else if (raa_frame.baked.z > 0.5 && raa_instance_texel(in.instance, 9u).z > 0.5) {
            // A dynamic instance under the baked probe grid: its ambient cube (PS3-style).
            sky_ambient = ambient_cube(in.instance, sn) * raa_frame.baked.y;
        } else {
            // Hemisphere ambient: the sky above, reserved2[1] (ground bounce) below (flat: both the flat ambient; sky: the
            // gradient along the normal). With no GI or AO, what the sun does not reach (under arcades, behind walls)
            // mostly sees little sky either: its ambient drops to the shadowed share (30 %).
            var amb: vec3<f32>;
            if (u32(raa_frame.shading.x) == 2u) {
                amb = sky_gradient_ambient(sn);
            } else {
                amb = mix(raa_frame.reserved2[1].rgb, raa_frame.ambient.rgb, clamp(sn.y * 0.5 + 0.5, 0.0, 1.0));
            }
            sky_ambient = amb * mix(raa_frame.shading.y, 1.0, sun_vis);
        }
        let ambient = sky_ambient * s.base_color * diffuse_k * s.ao;
        hdr = hdr + ambient;
        if ((shading_flags & 1u) == 0u) {
            let f0 = mix(vec3<f32>(0.04), s.base_color, s.metallic);
            let spec_ambient = sky_ambient * f0 * (1.0 - s.roughness) * s.ao * raa_frame.clip.w * raa_frame.shading.z;
            hdr = hdr + spec_ambient;
        }
        if (baked_d) {
            hdr = hdr + in.baked_d.rgb * raa_frame.baked.y * s.base_color * (1.0 - s.metallic);
        } else {
            hdr = hdr + local_lighting(s, sn, gn, v, in.world, in.clip);
        }
    }
    hdr = apply_fog(hdr, in.world, false);
    var out: FOut;
    let transparent = (flags & (RAA_FLAG_TRANSPARENT | RAA_FLAG_TRANSMISSIVE)) != 0u;
    out.color = vec4<f32>(display(hdr, in.clip), select(1.0, clamp(s.opacity, 0.0, 1.0), transparent));
    return out;
}
