// Baseline post chain (S52, gl.bloom / gl.grade / gl.fxaa): fragment passes over the display-referred LDR image the
// forward pass wrote (the tone mapping stays inline: PS3-style display-referred post). Bloom = a bright pass with a
// 13-tap downsample to half resolution, 13-tap downsamples below, tent upsamples added back level by level; composite =
// the bloom added to the image, grading and vignette; FXAA 3.11 (quality, console-style step schedules) last. The last
// pass writes the backbuffer at its own size: it is also the upscale of the render scale.
//
// Every texture in the surface format holds display values (an sRGB format decodes on sampling and encodes on writing,
// flag 8: `enc` / `dec` bring the values to display space and back); the bloom chain (Rgba8Unorm) holds display values.

struct PostParams {
    // xy = source texel size, z = bloom threshold, w = bloom knee
    src: vec4<f32>,
    // x = bloom intensity (over the level count), y = upsample radius (texels), z = flags (1 bloom, 2 grade, 4 dither,
    // 8 sRGB target format, 16 last pass), w = FXAA subpixel removal
    bloom: vec4<f32>,
    // saturation, contrast, lift, vignette strength
    grade: vec4<f32>,
    // gain rgb, vignette radius (0..1 of the half diagonal)
    gain: vec4<f32>,
    // x = FXAA edge threshold, y = edge threshold min, z = 1 for the high step schedule, w = aspect (width / height)
    fxaa: vec4<f32>,
}

@group(0) @binding(0) var<uniform> post: PostParams;
@group(0) @binding(1) var post_src: texture_2d<f32>;
@group(0) @binding(2) var post_aux: texture_2d<f32>;
@group(0) @binding(3) var post_sampler: sampler;

struct PostOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_post(@builtin(vertex_index) index: u32) -> PostOut {
    let p = vec2<f32>(f32((index << 1u) & 2u), f32(index & 2u)) * 2.0 - vec2<f32>(1.0);
    var out: PostOut;
    out.clip = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn post_flags() -> u32 {
    return u32(post.bloom.z);
}

fn srgb_encode(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055), v * 12.92, v <= vec3<f32>(0.0031308));
}

fn srgb_decode(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(pow((v + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4)), v / 12.92, v <= vec3<f32>(0.04045));
}

// Sampled surface-format values to display values, and back.
fn enc(c: vec3<f32>) -> vec3<f32> {
    if ((post_flags() & 8u) != 0u) {
        return srgb_encode(c);
    }
    return c;
}

fn dec(c: vec3<f32>) -> vec3<f32> {
    if ((post_flags() & 8u) != 0u) {
        return srgb_decode(c);
    }
    return c;
}

fn tap(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(post_src, post_sampler, uv, 0.0).rgb;
}

// The 13-tap downsample (Jimenez 2014): four overlapping 2x2 boxes around the centre box, weights 0.5 / 0.125 x 4.
fn down13(uv: vec2<f32>) -> vec3<f32> {
    let t = post.src.xy;
    let a = tap(uv + t * vec2<f32>(-2.0, -2.0));
    let b = tap(uv + t * vec2<f32>(0.0, -2.0));
    let c = tap(uv + t * vec2<f32>(2.0, -2.0));
    let d = tap(uv + t * vec2<f32>(-1.0, -1.0));
    let e = tap(uv + t * vec2<f32>(1.0, -1.0));
    let f = tap(uv + t * vec2<f32>(-2.0, 0.0));
    let g = tap(uv);
    let h = tap(uv + t * vec2<f32>(2.0, 0.0));
    let i = tap(uv + t * vec2<f32>(-1.0, 1.0));
    let j = tap(uv + t * vec2<f32>(1.0, 1.0));
    let k = tap(uv + t * vec2<f32>(-2.0, 2.0));
    let l = tap(uv + t * vec2<f32>(0.0, 2.0));
    let m = tap(uv + t * vec2<f32>(2.0, 2.0));
    var o = (d + e + i + j) * 0.125;
    o = o + (a + b + g + f) * 0.03125;
    o = o + (b + c + h + g) * 0.03125;
    o = o + (f + g + l + k) * 0.03125;
    o = o + (g + h + m + l) * 0.03125;
    return o;
}

// Bright pass + first downsample (half resolution): what exceeds the display-referred threshold, with a soft knee.
@fragment
fn fs_bloom_bright(in: PostOut) -> @location(0) vec4<f32> {
    let c = enc(down13(in.uv));
    let br = max(c.r, max(c.g, c.b));
    let knee = post.src.w;
    var soft = clamp(br - post.src.z + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    let w = max(soft, br - post.src.z) / max(br, 1e-4);
    return vec4<f32>(c * max(w, 0.0), 1.0);
}

@fragment
fn fs_bloom_down(in: PostOut) -> @location(0) vec4<f32> {
    return vec4<f32>(down13(in.uv), 1.0);
}

// Tent (3x3) upsample of the smaller level, blended additively into the larger one.
@fragment
fn fs_bloom_up(in: PostOut) -> @location(0) vec4<f32> {
    let t = post.src.xy * post.bloom.y;
    var c = tap(in.uv) * 4.0;
    c = c + (tap(in.uv + vec2<f32>(-t.x, 0.0)) + tap(in.uv + vec2<f32>(t.x, 0.0))
        + tap(in.uv + vec2<f32>(0.0, -t.y)) + tap(in.uv + vec2<f32>(0.0, t.y))) * 2.0;
    c = c + tap(in.uv - t) + tap(in.uv + t) + tap(in.uv + vec2<f32>(t.x, -t.y)) + tap(in.uv + vec2<f32>(-t.x, t.y));
    return vec4<f32>(c * (1.0 / 16.0), 1.0);
}

// Interleaved gradient noise: one 8-bit step at most (the dither of the display transform, kept on the last write).
fn dither(c: vec3<f32>, frag: vec4<f32>) -> vec3<f32> {
    if ((post_flags() & 20u) != 20u) {
        return c;
    }
    let n = fract(52.9829189 * fract(dot(frag.xy, vec2<f32>(0.06711056, 0.00583715))));
    return c + vec3<f32>((n - 0.5) / 255.0);
}

fn grade(color: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let l = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    var c = vec3<f32>(l) + (color - vec3<f32>(l)) * post.grade.x;
    c = (c - vec3<f32>(0.5)) * post.grade.y + vec3<f32>(0.5);
    c = c * post.gain.rgb;
    c = c + post.grade.z * (vec3<f32>(1.0) - c);
    if (post.grade.w > 0.0) {
        let a = max(post.fxaa.w, 1e-3);
        let d = length((uv - vec2<f32>(0.5)) * vec2<f32>(a, 1.0)) / length(vec2<f32>(a, 1.0) * 0.5);
        c = c * (1.0 - post.grade.w * smoothstep(post.gain.w, max(post.gain.w + 0.5, 1.0), d));
    }
    return max(c, vec3<f32>(0.0));
}

// The image with the bloom added back, graded; written for FXAA or as the last pass.
@fragment
fn fs_composite(in: PostOut) -> @location(0) vec4<f32> {
    var c = enc(tap(in.uv));
    let flags = post_flags();
    if ((flags & 1u) != 0u) {
        c = c + textureSampleLevel(post_aux, post_sampler, in.uv, 0.0).rgb * post.bloom.x;
    }
    if ((flags & 2u) != 0u) {
        c = grade(c, in.uv);
    }
    return vec4<f32>(dec(dither(c, in.clip)), 1.0);
}

// ---- FXAA 3.11 quality (Timothy Lottes), luma from the display values ----

fn fxaa_luma(uv: vec2<f32>) -> f32 {
    let l = dot(tap(uv), vec3<f32>(0.299, 0.587, 0.114));
    return select(l, sqrt(max(l, 0.0)), (post_flags() & 8u) != 0u);
}

// The edge search step of iteration `i`: preset 39 (12 steps) for high, preset 12 (5 steps) for low.
fn fxaa_step(i: i32, high: bool) -> f32 {
    if (high) {
        if (i < 5) { return 1.0; }
        if (i == 5) { return 1.5; }
        if (i < 10) { return 2.0; }
        if (i == 10) { return 4.0; }
        return 8.0;
    }
    if (i == 0) { return 1.0; }
    if (i == 1) { return 1.5; }
    if (i == 2) { return 2.0; }
    if (i == 3) { return 4.0; }
    return 12.0;
}

@fragment
fn fs_fxaa(in: PostOut) -> @location(0) vec4<f32> {
    let t = post.src.xy;
    let high = post.fxaa.z > 0.5;
    let steps = select(5, 12, high);
    var pos_m = in.uv;
    let rgb_m = tap(pos_m);
    let luma_m = fxaa_luma(pos_m);
    var luma_s = fxaa_luma(pos_m + vec2<f32>(0.0, t.y));
    let luma_e = fxaa_luma(pos_m + vec2<f32>(t.x, 0.0));
    var luma_n = fxaa_luma(pos_m + vec2<f32>(0.0, -t.y));
    let luma_w = fxaa_luma(pos_m + vec2<f32>(-t.x, 0.0));
    let range_max = max(max(max(luma_s, luma_m), luma_e), max(luma_n, luma_w));
    let range_min = min(min(min(luma_s, luma_m), luma_e), min(luma_n, luma_w));
    let range = range_max - range_min;
    if (range < max(post.fxaa.y, range_max * post.fxaa.x)) {
        return vec4<f32>(dec(dither(enc(rgb_m), in.clip)), 1.0);
    }
    let luma_nw = fxaa_luma(pos_m + vec2<f32>(-t.x, -t.y));
    let luma_se = fxaa_luma(pos_m + vec2<f32>(t.x, t.y));
    let luma_ne = fxaa_luma(pos_m + vec2<f32>(t.x, -t.y));
    let luma_sw = fxaa_luma(pos_m + vec2<f32>(-t.x, t.y));
    let luma_ns = luma_n + luma_s;
    let luma_we = luma_w + luma_e;
    let subpix_rcp_range = 1.0 / range;
    let subpix_nswe = luma_ns + luma_we;
    let edge_horz1 = -2.0 * luma_m + luma_ns;
    let edge_vert1 = -2.0 * luma_m + luma_we;
    let luma_nese = luma_ne + luma_se;
    let luma_nwne = luma_nw + luma_ne;
    let edge_horz2 = -2.0 * luma_e + luma_nese;
    let edge_vert2 = -2.0 * luma_n + luma_nwne;
    let luma_nwsw = luma_nw + luma_sw;
    let luma_swse = luma_sw + luma_se;
    let edge_horz4 = abs(edge_horz1) * 2.0 + abs(edge_horz2);
    let edge_vert4 = abs(edge_vert1) * 2.0 + abs(edge_vert2);
    let edge_horz3 = -2.0 * luma_w + luma_nwsw;
    let edge_vert3 = -2.0 * luma_s + luma_swse;
    let edge_horz = abs(edge_horz3) + edge_horz4;
    let edge_vert = abs(edge_vert3) + edge_vert4;
    let subpix_nwswnese = luma_nwsw + luma_nese;
    var length_sign = t.x;
    let horz_span = edge_horz >= edge_vert;
    let subpix_a = subpix_nswe * 2.0 + subpix_nwswnese;
    if (!horz_span) {
        luma_n = luma_w;
        luma_s = luma_e;
    } else {
        length_sign = t.y;
    }
    let subpix_b = subpix_a * (1.0 / 12.0) - luma_m;
    let gradient_n = luma_n - luma_m;
    let gradient_s = luma_s - luma_m;
    var luma_nn = luma_n + luma_m;
    let luma_ss = luma_s + luma_m;
    let pair_n = abs(gradient_n) >= abs(gradient_s);
    let gradient = max(abs(gradient_n), abs(gradient_s));
    if (pair_n) {
        length_sign = -length_sign;
    }
    let subpix_c = clamp(abs(subpix_b) * subpix_rcp_range, 0.0, 1.0);
    var pos_b = pos_m;
    var off_np = vec2<f32>(0.0, t.y);
    if (!horz_span) {
        pos_b.x = pos_b.x + length_sign * 0.5;
    } else {
        pos_b.y = pos_b.y + length_sign * 0.5;
        off_np = vec2<f32>(t.x, 0.0);
    }
    var pos_n = pos_b - off_np * fxaa_step(0, high);
    var pos_p = pos_b + off_np * fxaa_step(0, high);
    let subpix_d = -2.0 * subpix_c + 3.0;
    var luma_end_n = fxaa_luma(pos_n);
    let subpix_e = subpix_c * subpix_c;
    var luma_end_p = fxaa_luma(pos_p);
    if (!pair_n) {
        luma_nn = luma_ss;
    }
    let gradient_scaled = gradient * 0.25;
    let luma_mm = luma_m - luma_nn * 0.5;
    let subpix_f = subpix_d * subpix_e;
    let luma_mltzero = luma_mm < 0.0;
    luma_end_n = luma_end_n - luma_nn * 0.5;
    luma_end_p = luma_end_p - luma_nn * 0.5;
    var done_n = abs(luma_end_n) >= gradient_scaled;
    var done_p = abs(luma_end_p) >= gradient_scaled;
    if (!done_n) {
        pos_n = pos_n - off_np * fxaa_step(1, high);
    }
    if (!done_p) {
        pos_p = pos_p + off_np * fxaa_step(1, high);
    }
    for (var i = 2; i < steps; i = i + 1) {
        if (done_n && done_p) {
            break;
        }
        if (!done_n) {
            luma_end_n = fxaa_luma(pos_n) - luma_nn * 0.5;
        }
        if (!done_p) {
            luma_end_p = fxaa_luma(pos_p) - luma_nn * 0.5;
        }
        done_n = abs(luma_end_n) >= gradient_scaled;
        done_p = abs(luma_end_p) >= gradient_scaled;
        if (!done_n) {
            pos_n = pos_n - off_np * fxaa_step(i, high);
        }
        if (!done_p) {
            pos_p = pos_p + off_np * fxaa_step(i, high);
        }
    }
    var dst_n = pos_m.x - pos_n.x;
    var dst_p = pos_p.x - pos_m.x;
    if (!horz_span) {
        dst_n = pos_m.y - pos_n.y;
        dst_p = pos_p.y - pos_m.y;
    }
    let good_span_n = (luma_end_n < 0.0) != luma_mltzero;
    let span_length = dst_p + dst_n;
    let good_span_p = (luma_end_p < 0.0) != luma_mltzero;
    let span_length_rcp = 1.0 / max(span_length, 1e-8);
    let direction_n = dst_n < dst_p;
    let dst = min(dst_n, dst_p);
    let good_span = select(good_span_p, good_span_n, direction_n);
    let subpix_g = subpix_f * subpix_f;
    let pixel_offset = dst * (-span_length_rcp) + 0.5;
    let subpix_h = subpix_g * post.bloom.w;
    let pixel_offset_good = select(0.0, pixel_offset, good_span);
    let pixel_offset_subpix = max(pixel_offset_good, subpix_h);
    if (!horz_span) {
        pos_m.x = pos_m.x + pixel_offset_subpix * length_sign;
    } else {
        pos_m.y = pos_m.y + pixel_offset_subpix * length_sign;
    }
    return vec4<f32>(dec(dither(enc(tap(pos_m)), in.clip)), 1.0);
}
