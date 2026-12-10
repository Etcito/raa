// raa.liquid.water on the baseline path (S52): the PS3-style stand-in for the full engine's transmissive Gerstner water
// (raa-liquid), with the same record layout (`p[5] = (deepColor, clarity)`, `p[6] = (shallowColor, foamWidth)`,
// `p[7] = (foamAmount, detailStrength, detailScale, 0)`). No refraction, no OIT, no vertex stage: a dark tinted body over
// which the sky gradient (`sky_radiance`, common.wgsl) is mirrored along a cheaply rippled normal (Schlick's fresnel over a stylised floor),
// dimmed where the sun's map shadows it; it blends over the ground below by the fresnel (clear water shows more ground).

fn baseline_water_normal(n: vec3<f32>, p: vec3<f32>, t: f32, strength: f32, scale: f32) -> vec3<f32> {
    // Two crossing ripple trains: the slope of sin waves, a few ALU and no texture.
    let k = 6.2831853 / max(scale, 1e-3);
    let a = p.xz * k;
    let d1 = cos(a.x * 1.7 + a.y * 0.6 + t * 2.1) * 1.7;
    let d2 = cos(a.y * 2.3 - a.x * 0.9 + t * 1.6) * 2.3;
    let slope = vec2<f32>(d1 + d2 * -0.39, d1 * 0.35 + d2) * strength * 0.35;
    return normalize(n + vec3<f32>(-slope.x, 0.0, -slope.y));
}

fn material_main(in: MaterialInput) -> MaterialOutput {
    var o = raa_default_output(in);
    let deep = max(in.record.p[5].rgb, vec3<f32>(0.0));
    let shallow = max(in.record.p[6].rgb, vec3<f32>(0.0));
    let clarity = clamp(in.record.p[5].w, 0.0, 1.0);
    let detail = clamp(in.record.p[7].y, 0.0, 1.0);
    let detail_scale = max(in.record.p[7].z, 1e-3);
    let n = baseline_water_normal(in.normal, in.position, in.time, max(detail * 8.0, 0.08), detail_scale * 0.25);
    let v = normalize(in.view_dir);
    let nv = clamp(dot(n, v), 0.0, 1.0);
    let schlick = pow(1.0 - nv, 5.0);
    let fresnel = 0.02 + 0.98 * schlick;
    // A puddle reads as a mirror of the sky (the full engine adds screen-space reflections of the walls): a stylised floor
    // on the reflected share, as the PS3-era cube-map puddles had, rising to the full sky at grazing angles.
    let mirror = mix(0.3, 1.0, schlick);
    var r = reflect(-v, n);
    // Bent toward the horizon: with no environment map the surroundings a puddle mirrors (walls, props) are stood in by
    // the pale low sky rather than the deep zenith a flat mirror seen from above would show.
    r = normalize(vec3<f32>(r.x, abs(r.y) * 0.35, r.z));
    // Sky light reaches a puddle in the sun's shadow less (the stand-in for sky occlusion the ambient uses too).
    let lit = mix(raa_frame.shading.y, 1.0, sun_shadow(in.position, in.normal));
    o.base_color = mix(deep, shallow, clarity) * 0.06;
    o.metallic = 0.0;
    o.roughness = 0.06;
    o.clearcoat = 0.0;
    o.transmission = 0.0;
    o.normal = n;
    o.emissive = sky_radiance(r) * mirror * lit;
    o.opacity = mix(mix(0.85, 0.6, clarity), 1.0, fresnel);
    return o;
}
