// Screen-space sun shadow mask (pass `shadow.csm#mask`, order 46: after the prepass and the contact
// shadows, before the forward). Appended to PRELUDE_WGSL + CLOUD_SHADOW_WGSL + csm.wgsl + vsm.wgsl:
// it calls raa_csm_sun (the exact kernel of the Shadow slot, CSM or VSM) once per pixel from the
// prepass depth and normal instead of once per shaded fragment.
//
// Groups: 0 = raa_frame (the lit renderer's FrameGpu uniform); 1 = raa_shadow_map, raa_shadow_cmp,
// raa_shadow (bindings 0-2 as the lit group 1, the pass owns a copy of the ShadowGpu bytes);
// 2 = the pass's own bindings, a different subset per entry point (each pipeline layout lists the
// bindings its entry reads, so no bind group uses one texture as input and output).
//
// Records (Rgba16Float, "LR" textures C = current and H = history of the last resolved frame, at
// 1/scale of the surface): r sun visibility, g view depth m (<= 0: sky), b relative depth slope per
// pixel (edge-rejecting), a 1. The full-resolution output B read by the forward at group 1 binding 8:
// r contact shadow, g sun visibility, b view depth m (<= 0: sky), a 2.
//
// Entries: mask_resolve (a full resolve at LR resolution, writes C and H and the view-projection of
// the frame), mask_reproject (a frame between two resolves: the visibility of the history H found
// through the stored view-projection; a pixel that moved on its own, was disoccluded or has no
// matching history is resolved), mask_compose (full resolution: depth-aware 2 x 2 upsample of C,
// contact from the contact texture; a pixel with no matching LR neighbour is resolved).

struct RaaMaskParams {
    // Surface size (w, h) and mask size (w, h) in pixels.
    size: vec4<f32>,
    // Scale (1 or 2), has contact texture (0/1), period (frames between resolves), 0.
    info: vec4<u32>,
}

@group(2) @binding(0) var mk_depth: texture_depth_2d;
@group(2) @binding(1) var mk_normal: texture_2d<f32>;
@group(2) @binding(2) var mk_contact: texture_2d<f32>;
@group(2) @binding(3) var mk_motion: texture_2d<f32>;
@group(2) @binding(4) var<uniform> mk: RaaMaskParams;
@group(2) @binding(5) var mk_hist: texture_2d<f32>;
@group(2) @binding(6) var mk_cur: texture_2d<f32>;
@group(2) @binding(7) var mk_out_cur: texture_storage_2d<rgba16float, write>;
@group(2) @binding(8) var mk_out_hist: texture_storage_2d<rgba16float, write>;
@group(2) @binding(9) var mk_out_full: texture_storage_2d<rgba16float, write>;
// View-projection (4 columns) and view-matrix row 2 of the last resolved frame.
@group(2) @binding(10) var<storage, read_write> mk_hist_cam: array<vec4<f32>, 8>;

fn mk_surface() -> vec2<i32> {
    return vec2<i32>(mk.size.xy);
}

fn mk_mask_size() -> vec2<i32> {
    return vec2<i32>(mk.size.zw);
}

// Linear view depth of a depth-buffer value (standard Z).
fn mk_linear(d: f32) -> f32 {
    let h = raa_frame.inv_proj * vec4<f32>(0.0, 0.0, d, 1.0);
    return -h.z / h.w;
}

fn mk_ndc(p: vec2<i32>) -> vec2<f32> {
    let uv = (vec2<f32>(p) + 0.5) / mk.size.xy;
    return vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
}

// World position of pixel `p` at depth `d` (inv_proj carries the camera jitter).
fn mk_world(p: vec2<i32>, d: f32) -> vec3<f32> {
    let h = raa_frame.inv_proj * vec4<f32>(mk_ndc(p), d, 1.0);
    return (raa_frame.inv_view * vec4<f32>(h.xyz / h.w, 1.0)).xyz;
}

fn mk_depth_at(p: vec2<i32>) -> f32 {
    return textureLoad(mk_depth, clamp(p, vec2<i32>(0), mk_surface() - vec2<i32>(1)), 0);
}

fn mk_contact_at(p: vec2<i32>) -> f32 {
    if mk.info.y == 0u {
        return 1.0;
    }
    let cs = vec2<i32>(textureDimensions(mk_contact));
    return textureLoad(mk_contact, clamp(p, vec2<i32>(0), cs - vec2<i32>(1)), 0).r;
}

// Scale 1: the LR entries write the full-resolution output themselves (no compose pass).
fn mk_store_full(p: vec2<i32>, r: vec4<f32>) {
    textureStore(mk_out_full, p, vec4<f32>(mk_contact_at(p), r.r, r.g, 2.0));
}

// The sun visibility of a visible pixel: the Shadow slot's kernel.
fn mk_sun(p: vec2<i32>, d: f32) -> f32 {
    let world = mk_world(p, d);
    let view_depth = -(raa_frame.view * vec4<f32>(world, 1.0)).z;
    let nv = textureLoad(mk_normal, p, 0).xyz;
    var n = vec3<f32>(0.0, 1.0, 0.0);
    if dot(nv, nv) > 1e-8 {
        n = normalize((raa_frame.inv_view * vec4<f32>(nv, 0.0)).xyz);
    }
    let vis = raa_csm_sun(world, n, vec4<f32>(vec2<f32>(p) + 0.5, d, 1.0), view_depth);
    // A kernel result is never NaN; keep a bad pixel lit rather than black.
    return select(1.0, clamp(vis, 0.0, 1.0), vis == vis);
}

// Relative depth change per pixel at `p`: on each axis the smaller of the two one-sided
// differences, so a depth edge on one side does not widen the tolerance.
fn mk_slope(p: vec2<i32>, z: f32) -> f32 {
    let zl = mk_linear(mk_depth_at(p - vec2<i32>(1, 0)));
    let zr = mk_linear(mk_depth_at(p + vec2<i32>(1, 0)));
    let zu = mk_linear(mk_depth_at(p - vec2<i32>(0, 1)));
    let zd = mk_linear(mk_depth_at(p + vec2<i32>(0, 1)));
    let gx = min(abs(z - zl), abs(zr - z));
    let gy = min(abs(z - zu), abs(zd - z));
    return min((gx + gy) / max(z, 1e-4), 1.0);
}

// The full pixel an LR texel stands for: itself at scale 1, else the one of its 2 x 2 block
// whose depth is closest to the block mean (a block across an edge follows the majority).
fn mk_rep(t: vec2<i32>) -> vec2<i32> {
    if mk.info.x == 1u {
        return t;
    }
    let o = t * 2;
    var q: array<vec2<i32>, 4>;
    var dq: array<f32, 4>;
    var sum = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        q[i] = min(o + vec2<i32>(i & 1, i >> 1), mk_surface() - vec2<i32>(1));
        dq[i] = mk_depth_at(q[i]);
        sum = sum + dq[i];
    }
    let mean = sum * 0.25;
    var best = 0;
    var best_e = abs(dq[0] - mean);
    for (var i = 1; i < 4; i = i + 1) {
        let e = abs(dq[i] - mean);
        if e < best_e {
            best_e = e;
            best = i;
        }
    }
    return q[best];
}

// A full resolve of one LR texel: (visibility, view depth, slope, 1); sky is (1, -1, 0, 1).
fn mk_record(t: vec2<i32>) -> vec4<f32> {
    let p = mk_rep(t);
    let d = mk_depth_at(p);
    if d >= 1.0 {
        return vec4<f32>(1.0, -1.0, 0.0, 1.0);
    }
    let z = mk_linear(d);
    return vec4<f32>(mk_sun(p, d), z, mk_slope(p, z), 1.0);
}

// The reprojecting entry's output: the full-resolution texture at scale 1, else C.
fn mk_store_lr(t: vec2<i32>, r: vec4<f32>) {
    if mk.info.x == 1u {
        mk_store_full(t, r);
    } else {
        textureStore(mk_out_cur, t, r);
    }
}

@compute @workgroup_size(8, 8, 1)
fn mask_resolve(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = mk_mask_size();
    if i32(id.x) >= size.x || i32(id.y) >= size.y {
        return;
    }
    if id.x == 0u && id.y == 0u {
        for (var c = 0u; c < 4u; c = c + 1u) {
            mk_hist_cam[c] = raa_frame.view_proj[c];
        }
        mk_hist_cam[4] = vec4<f32>(raa_frame.view[0].z, raa_frame.view[1].z, raa_frame.view[2].z, raa_frame.view[3].z);
    }
    let t = vec2<i32>(id.xy);
    let r = mk_record(t);
    if mk.info.x == 1u {
        mk_store_full(t, r);
        if mk.info.z > 1u {
            textureStore(mk_out_hist, t, r);
        }
    } else {
        textureStore(mk_out_cur, t, r);
        textureStore(mk_out_hist, t, r);
    }
}

@compute @workgroup_size(8, 8, 1)
fn mask_reproject(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = mk_mask_size();
    if i32(id.x) >= size.x || i32(id.y) >= size.y {
        return;
    }
    let t = vec2<i32>(id.xy);
    let p = mk_rep(t);
    let d = mk_depth_at(p);
    if d >= 1.0 {
        mk_store_lr(t, vec4<f32>(1.0, -1.0, 0.0, 1.0));
        return;
    }
    let z = mk_linear(d);
    let world = mk_world(p, d);
    let hw = vec4<f32>(world, 1.0);
    let clip = mat4x4<f32>(mk_hist_cam[0], mk_hist_cam[1], mk_hist_cam[2], mk_hist_cam[3]) * hw;
    let expected = -dot(mk_hist_cam[4], hw);
    var usable = clip.w > 1e-4 && expected > 1e-4;
    // The pixel moved on its own (animated or skinned object) when its motion vector differs from
    // the one the camera alone gives; a pixel with no object history is resolved too.
    let mo = textureLoad(mk_motion, p, 0);
    let uv_unjittered = vec2<f32>(mk_ndc(p) - raa_frame.camera_jitter.xy) * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5);
    let prev_clip = raa_frame.previous_view_proj * hw;
    if prev_clip.w > 1e-4 {
        let prev_ndc = prev_clip.xy / prev_clip.w - raa_frame.camera_jitter.zw;
        let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
        let object_uv = uv_unjittered - mo.xy;
        if length((prev_uv - object_uv) * mk.size.xy) > 1.0 || mo.z > 0.5 {
            usable = false;
        }
    } else {
        usable = false;
    }
    var r = vec4<f32>(0.0);
    if usable {
        let ndc = clip.xy / clip.w;
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if all(uv > vec2<f32>(0.0)) && all(uv < vec2<f32>(1.0)) {
            let h = textureLoad(mk_hist, vec2<i32>(uv * mk.size.zw), 0);
            let tol = 0.004 + 3.0 * h.b;
            if h.g > 0.0 && abs(h.g - expected) <= tol * expected {
                r = vec4<f32>(h.r, z, mk_slope(p, z), 1.0);
            } else {
                usable = false;
            }
        } else {
            usable = false;
        }
    }
    if !usable {
        r = vec4<f32>(mk_sun(p, d), z, mk_slope(p, z), 1.0);
    }
    mk_store_lr(t, r);
}

@compute @workgroup_size(8, 8, 1)
fn mask_compose(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = mk_surface();
    if i32(id.x) >= size.x || i32(id.y) >= size.y {
        return;
    }
    let p = vec2<i32>(id.xy);
    let contact = mk_contact_at(p);
    let d = mk_depth_at(p);
    if d >= 1.0 {
        textureStore(mk_out_full, p, vec4<f32>(contact, 1.0, -1.0, 2.0));
        return;
    }
    let z = mk_linear(d);
    var vis = 1.0;
    {
        let fp = (vec2<f32>(p) + 0.5) * 0.5 - 0.5;
        let base = vec2<i32>(floor(fp));
        let f = fp - floor(fp);
        let msize = mk_mask_size();
        var sum = 0.0;
        var wsum = 0.0;
        var vmin = 1.0;
        var vmax = 0.0;
        for (var k = 0; k < 4; k = k + 1) {
            let dx = k & 1;
            let dy = k >> 1;
            let r = textureLoad(mk_cur, clamp(base + vec2<i32>(dx, dy), vec2<i32>(0), msize - vec2<i32>(1)), 0);
            let bw = select(1.0 - f.x, f.x, dx == 1) * select(1.0 - f.y, f.y, dy == 1);
            let tol = 0.004 + 3.0 * r.b;
            if r.g > 0.0 && abs(r.g - z) <= tol * z {
                sum = sum + bw * r.r;
                wsum = wsum + bw;
                vmin = min(vmin, r.r);
                vmax = max(vmax, r.r);
            }
        }
        // A shadow edge or penumbra (the taps disagree) is resolved at full resolution: no half-resolution staircase.
        if wsum > 0.1 && vmax - vmin < 0.06 {
            vis = sum / wsum;
        } else {
            vis = mk_sun(p, d);
        }
    }
    textureStore(mk_out_full, p, vec4<f32>(contact, vis, z, 2.0));
}
