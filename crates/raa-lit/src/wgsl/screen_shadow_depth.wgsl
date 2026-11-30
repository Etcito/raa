@group(0) @binding(0) var source_depth: texture_depth_2d;
@group(0) @binding(1) var contact_mask: texture_2d<f32>;
@group(0) @binding(2) var packed_contact: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn pack_depth(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(packed_contact)) { return; }
    let pixel = vec2<i32>(id.xy);
    let contact_pixel = min(pixel, vec2<i32>(textureDimensions(contact_mask)) - vec2<i32>(1));
    let contact = textureLoad(contact_mask, contact_pixel, 0);
    let depth = textureLoad(source_depth, pixel, 0);
    // Keep the sun's R/G/B lanes and its A > 1.5 cached-mask test. The magnitude
    // of A encodes standard Z logarithmically to retain precision near the far plane.
    let magnitude = select(3.0, 4.0 - log2(max(1e-8, 1.0 - depth)), depth < 1.0);
    let alpha = select(-magnitude, magnitude, contact.a > 1.5);
    textureStore(packed_contact, pixel, vec4<f32>(contact.rgb, alpha));
}
