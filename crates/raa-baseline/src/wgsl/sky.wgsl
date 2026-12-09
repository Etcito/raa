// Baseline sky (S52): a fullscreen triangle at depth 1 drawn after the opaque geometry (depth test
// less-equal, no write): the sky gradient or the flat background, the height fog toward the horizon
// and the display transform.

struct SkyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
}

@vertex
fn vs_sky(@builtin(vertex_index) index: u32) -> SkyOut {
    let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - vec2<f32>(1.0);
    var out: SkyOut;
    out.clip = vec4<f32>(p, 1.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
    let far = raa_frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let near = raa_frame.inv_view_proj * vec4<f32>(in.ndc, 0.0, 1.0);
    let dir = normalize(far.xyz / far.w - near.xyz / near.w);
    if (raa_frame.background.w < 0.5) {
        // S12 background rule: a constant background is the display colour, unchanged.
        return vec4<f32>(raa_frame.background.rgb, 1.0);
    }
    let c = apply_fog(sky_radiance(dir), raa_frame.camera_pos.xyz + dir, true);
    return vec4<f32>(display(c, in.clip), 1.0);
}
