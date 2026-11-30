// Octahedral impostor bake targets. Appended to the vertex stage and varyings of
// pass_billboard_bake.wgsl. Unlit capture of the material outputs; orthographic view, so
// clip.z is linear depth.
struct RaaImpostorBakeTargets {
    // sRGB-encoded base colour, coverage (alpha-tested at 0.5).
    @location(0) albedo: vec4<f32>,
    // Object-space shading normal * 0.5 + 0.5, roughness.
    @location(1) normal: vec4<f32>,
    // Depth high byte, depth low byte, metallic, ambient occlusion.
    @location(2) surface: vec4<f32>,
    // Linear emissive.
    @location(3) emissive: vec4<f32>,
}

fn raa_imp_bake_srgb(c: vec3<f32>) -> vec3<f32> {
    let x = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = x * 12.92;
    let hi = 1.055 * pow(x, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, x <= vec3<f32>(0.0031308));
}

@fragment
fn fs_main(v: RaaBakeVaryings, @builtin(front_facing) front_facing: bool) -> RaaImpostorBakeTargets {
    let record = raa_materials[v.material_index];
    var n = normalize(v.normal);
    if (!front_facing && (record.header.z & RAA_FLAG_DOUBLE_SIDED) != 0u) {
        n = -n;
    }
    var input: MaterialInput;
    input.position = v.world_position;
    input.local_position = v.local_position;
    input.normal = n;
    input.tangent = v.tangent;
    input.uv = v.uv;
    input.color = v.color;
    input.view_dir = normalize(raa_frame.camera_pos.xyz - v.world_position);
    input.time = raa_frame.camera_pos.w;
    input.front_facing = front_facing;
    input.frag_coord = v.clip;
    input.instance_params = raa_extras[v.instance_index].params;
    input.record = record;
    let x = raa_extras[v.instance_index];
    raa_set_instance_tint(x);
    let surface = raa_apply_tint(material_main(input), x);
    if (surface.opacity < 0.5) {
        discard;
    }
    let inst = raa_instance(v.instance_index);
    let model3 = mat3x3<f32>(inst.model0.xyz, inst.model1.xyz, inst.model2.xyz);
    let object_normal = normalize(transpose(model3) * surface.normal);
    let unlit = record.header.x == RAA_MODEL_FLAT || (record.header.z & RAA_FLAG_UNLIT) != 0u;
    let depth = u32(round(clamp(v.clip.z, 0.0, 1.0) * 65535.0));
    var out: RaaImpostorBakeTargets;
    out.albedo = vec4<f32>(select(raa_imp_bake_srgb(surface.base_color), vec3<f32>(0.0), unlit), 1.0);
    out.normal = vec4<f32>(object_normal * 0.5 + vec3<f32>(0.5), clamp(surface.roughness, 0.0, 1.0));
    out.surface = vec4<f32>(f32(depth / 256u) / 255.0, f32(depth % 256u) / 255.0,
        clamp(surface.metallic, 0.0, 1.0), clamp(surface.ao, 0.0, 1.0));
    out.emissive = vec4<f32>(select(surface.emissive, surface.base_color + surface.emissive, unlit), 1.0);
    return out;
}
