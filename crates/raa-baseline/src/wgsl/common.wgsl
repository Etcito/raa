// Baseline shading helpers (S52), shared by the material, sky and particle modules: S1 PbrLite
// direct light, the clustered local lights, height fog, the display transform and the sky gradient.

// ---- shading ----

const PI: f32 = 3.14159265;

fn ggx_d(n_dot_h: f32, roughness: f32) -> f32 {
    let alpha = roughness * roughness;
    let alpha2 = alpha * alpha;
    let d = n_dot_h * n_dot_h * (alpha2 - 1.0) + 1.0;
    return alpha2 / max(PI * d * d, 1e-6);
}

fn smith_g(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    let k = (roughness + 1.0) * (roughness + 1.0) / 8.0;
    let gv = n_dot_v / (n_dot_v * (1.0 - k) + k);
    let gl = n_dot_l / (n_dot_l * (1.0 - k) + k);
    return gv * gl;
}

// S1 PbrLite: Lambert x (1 - metallic) + GGX with Schlick Fresnel and Smith-Schlick G.
fn direct(s: MaterialOutput, n: vec3<f32>, v: vec3<f32>, l: vec3<f32>, radiance: vec3<f32>) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let diffuse = s.base_color / PI * (1.0 - s.metallic);
    if ((u32(raa_frame.shading.w) & 1u) != 0u) {
        // gl.forward specular off: diffuse only.
        return diffuse * radiance * n_dot_l;
    }
    let h = normalize(l + v);
    let n_dot_v = max(dot(n, v), 1e-4);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);
    let f0 = mix(vec3<f32>(0.04), s.base_color, s.metallic);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - v_dot_h, 5.0);
    let spec = ggx_d(n_dot_h, s.roughness) * smith_g(n_dot_v, n_dot_l, s.roughness) * fresnel
        / max(4.0 * n_dot_v * n_dot_l, 1e-6);
    return (diffuse + spec) * radiance * n_dot_l;
}

fn cluster_texel(column: u32, row: u32) -> u32 {
    return textureLoad(raa_cluster_tex, vec2<i32>(i32(column), i32(row)), 0).r;
}

// The local lights of the pixel's cluster (S11 falloff, spot cone; area lights as points). `gn` = the geometric normal
// (the spot shadow's normal offset).
fn local_lighting(s: MaterialOutput, n: vec3<f32>, gn: vec3<f32>, v: vec3<f32>, p: vec3<f32>, frag: vec4<f32>) -> vec3<f32> {
    let dims = raa_frame.clusters;
    if (dims.x == 0u) {
        return vec3<f32>(0.0);
    }
    let view_z = max(-(raa_frame.view * vec4<f32>(p, 1.0)).z, raa_frame.clip.x);
    let cx = min(u32(frag.x * raa_frame.viewport.z * f32(dims.x)), dims.x - 1u);
    let cy = min(u32(frag.y * raa_frame.viewport.w * f32(dims.y)), dims.y - 1u);
    let slice = u32(clamp(log(view_z / raa_frame.clip.x) * raa_frame.clip.z, 0.0, f32(dims.z - 1u)));
    let column = cx + cy * dims.x;
    let row = slice * (dims.w + 1u);
    let count = min(cluster_texel(column, row), dims.w);
    var c = vec3<f32>(0.0);
    for (var k = 0u; k < count; k = k + 1u) {
        let index = cluster_texel(column, row + 1u + k);
        let light = raa_light(index);
        let kind = u32(light.params.y);
        var l: vec3<f32>;
        var radiance = light.color_inv_range_sq.rgb;
        if (kind == 2u) {
            l = -light.direction_cos_outer.xyz;
        } else {
            let to_light = light.position_range.xyz - p;
            let d2 = dot(to_light, to_light);
            let d = sqrt(d2);
            let range = light.position_range.w;
            if (d >= range || d <= 0.0) {
                continue;
            }
            l = to_light / d;
            let ratio = d / range;
            let window = clamp(1.0 - ratio * ratio * ratio * ratio, 0.0, 1.0);
            radiance = radiance * (window * window / max(d2, 0.04));
            if (kind == 1u) {
                let cos_angle = dot(-l, light.direction_cos_outer.xyz);
                radiance = radiance * smoothstep(light.direction_cos_outer.w, light.params.x, cos_angle);
                if (raa_frame.spot.x > 0.5 && index == u32(raa_frame.spot.y)) {
                    radiance = radiance * spot_shadow(p, gn, d);
                }
            }
        }
        c = c + direct(s, n, v, l, radiance);
    }
    return c;
}

fn height_optical_depth(origin_y: f32, dir_y: f32, end_m: f32) -> f32 {
    let density = raa_frame.fog.x;
    let falloff = raa_frame.fog.y;
    let t0 = max(raa_frame.fog.w, 0.0);
    if (end_m <= t0 || density <= 0.0) {
        return 0.0;
    }
    let k = falloff * dir_y;
    let span = end_m - t0;
    let scale = density * exp(-falloff * (origin_y - raa_frame.fog.z));
    var integral: f32;
    if (abs(k * span) < 1e-4) {
        let kd = k * span;
        integral = scale * exp(-k * t0) * span * (1.0 - 0.5 * kd + kd * kd / 6.0);
    } else {
        integral = scale * (exp(-k * t0) - exp(-k * end_m)) / k;
    }
    return max(integral, 0.0);
}

fn fog_radiance(dir: vec3<f32>) -> vec3<f32> {
    let ambient = raa_frame.ambient.rgb * raa_frame.fog_color.rgb;
    let g = 0.6;
    let cos_sun = dot(dir, -raa_frame.sun_dir.xyz);
    let denom = max(1.0 + g * g - 2.0 * g * cos_sun, 1e-4);
    let phase = (1.0 - g * g) / (4.0 * PI * denom * sqrt(denom));
    return ambient + phase * raa_frame.sun_color.rgb * raa_frame.fog_color.w;
}

// Height fog toward `world` (sky: integrated far away, weighted toward the horizon).
fn apply_fog(color: vec3<f32>, world: vec3<f32>, sky: bool) -> vec3<f32> {
    if (raa_frame.fog.x <= 0.0) {
        return color;
    }
    let camera = raa_frame.camera_pos.xyz;
    let to_point = world - camera;
    let dist = length(to_point);
    if (dist <= 0.0) {
        return color;
    }
    let dir = to_point / dist;
    let end_m = select(dist, 20000.0, sky);
    let t = exp(-height_optical_depth(camera.y, dir.y, end_m));
    let fogged = color * t + fog_radiance(dir) * (1.0 - t);
    if (sky) {
        return mix(color, fogged, 1.0 - smoothstep(0.0, 0.25, abs(dir.y)));
    }
    return fogged;
}

// ---- display transform (raa-tonemap's curves) ----

const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 = 4.026069;
const AGX_INSET = mat3x3<f32>(
    vec3<f32>(0.84247906, 0.042328242, 0.042375655),
    vec3<f32>(0.0784336, 0.8784686, 0.0784336),
    vec3<f32>(0.079223745, 0.07916613, 0.879143),
);
const AGX_OUTSET = mat3x3<f32>(
    vec3<f32>(1.196879, -0.05289685, -0.052971635),
    vec3<f32>(-0.09802088, 1.1519031, -0.09804345),
    vec3<f32>(-0.09902974, -0.09896118, 1.1510737),
);
const ACES_INPUT = mat3x3<f32>(
    vec3<f32>(0.59719, 0.07600, 0.02840),
    vec3<f32>(0.35458, 0.90834, 0.13383),
    vec3<f32>(0.04823, 0.01566, 0.83777),
);
const ACES_OUTPUT = mat3x3<f32>(
    vec3<f32>(1.60475, -0.10208, -0.00327),
    vec3<f32>(-0.53108, 1.10813, -0.07276),
    vec3<f32>(-0.07367, -0.00605, 1.07602),
);

fn tm_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn agx_sigmoid(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2
        + 0.1191 * x - 0.00232;
}

fn agx_look(encoded: vec3<f32>, look: u32) -> vec3<f32> {
    var slope = vec3<f32>(1.0);
    var power = vec3<f32>(1.0);
    var saturation = 1.0;
    if (look == 1u) {
        power = vec3<f32>(1.35);
        saturation = 1.4;
    } else if (look == 2u) {
        slope = vec3<f32>(1.0, 0.9, 0.5);
        power = vec3<f32>(0.8);
        saturation = 0.8;
    } else {
        return encoded;
    }
    let luma = tm_luma(encoded);
    let graded = pow(max(encoded * slope, vec3<f32>(0.0)), power);
    return vec3<f32>(luma) + saturation * (graded - vec3<f32>(luma));
}

fn tm_agx(rgb: vec3<f32>, look: u32) -> vec3<f32> {
    let inset = AGX_INSET * rgb;
    let ev = clamp(log2(max(inset, vec3<f32>(1e-10))), vec3<f32>(AGX_MIN_EV), vec3<f32>(AGX_MAX_EV));
    let encoded = clamp(agx_sigmoid((ev - vec3<f32>(AGX_MIN_EV)) / (AGX_MAX_EV - AGX_MIN_EV)), vec3<f32>(0.0), vec3<f32>(1.0));
    let looked = agx_look(encoded, look);
    return pow(clamp(AGX_OUTSET * looked, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
}

fn tm_aces(rgb: vec3<f32>) -> vec3<f32> {
    let v = ACES_INPUT * (max(rgb, vec3<f32>(0.0)) * (1.0 / 0.6));
    let a = v * (v + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
    let b = v * (0.983729 * v + vec3<f32>(0.432951)) + vec3<f32>(0.238081);
    return clamp(ACES_OUTPUT * (a / b), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn srgb_oetf(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    let low = v * 12.92;
    let high = 1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(high, low, v <= vec3<f32>(0.0031308));
}

// Exposure, curve, optional sRGB encode (non-sRGB surface) and dither.
fn display(hdr: vec3<f32>, frag: vec4<f32>) -> vec3<f32> {
    let x = max(hdr, vec3<f32>(0.0)) * raa_frame.tone.x;
    let mapper = u32(raa_frame.tone.y);
    var color: vec3<f32>;
    if (mapper == 0u) {
        color = tm_agx(x, u32(raa_frame.tone.z));
    } else if (mapper == 1u) {
        color = tm_aces(x);
    } else {
        color = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let flags = u32(raa_frame.tone.w);
    if ((flags & 1u) != 0u) {
        color = srgb_oetf(color);
    }
    if ((flags & 2u) != 0u) {
        // Interleaved gradient noise: one 8-bit step at most.
        let n = fract(52.9829189 * fract(dot(frag.xy, vec2<f32>(0.06711056, 0.00583715))));
        color = color + vec3<f32>((n - 0.5) / 255.0);
    }
    return color;
}

fn sky_radiance(dir: vec3<f32>) -> vec3<f32> {
    if (raa_frame.background.w < 0.5) {
        return raa_frame.background.rgb;
    }
    let y = dir.y;
    // The blend exponent fitted to the physical sky's profile (atmosphere.rs) rides in sky_zenith.w.
    let up = mix(raa_frame.sky_horizon.rgb, raa_frame.sky_zenith.rgb, pow(clamp(y, 0.0, 1.0), max(raa_frame.sky_zenith.w, 0.1)));
    let down = mix(raa_frame.sky_horizon.rgb, raa_frame.sky_ground.rgb, clamp(-y * 4.0, 0.0, 1.0));
    var c = select(down, up, y >= 0.0);
    let sun = max(dot(dir, -raa_frame.sun_dir.xyz), 0.0);
    c = c + raa_frame.sun_color.rgb * pow(sun, 512.0) * 4.0;
    return c;
}


// Hardware-compared taps of the sun's map around `uv`: 3x3 (the look of 2338bbaa), 2x2 or one, as gl.shadow.sun's PCF says.
fn sun_taps(uv: vec2<f32>, z: f32, t: vec2<f32>) -> f32 {
    let mode = u32(raa_frame.shadow2.z);
    if (mode == 2u) {
        return textureSampleCompareLevel(raa_shadow_map, raa_shadow_sampler, uv, z);
    }
    var lit = 0.0;
    if (mode == 1u) {
        for (var y = 0; y < 2; y = y + 1) {
            for (var x = 0; x < 2; x = x + 1) {
                lit = lit + textureSampleCompareLevel(raa_shadow_map, raa_shadow_sampler, uv + (vec2<f32>(f32(x), f32(y)) - vec2<f32>(0.5)) * t, z);
            }
        }
        return lit / 4.0;
    }
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            lit = lit + textureSampleCompareLevel(raa_shadow_map, raa_shadow_sampler, uv + vec2<f32>(f32(x), f32(y)) * t, z);
        }
    }
    return lit / 9.0;
}

// The sun's visibility at `world` (1 lit, 0 shadowed): an orthographic map (two cascades side by side when the near
// cascade is on: left = the first quarter of the distance), hardware PCF taps, offset along the geometric normal against
// acne. 1 outside the map.
fn sun_shadow(world: vec3<f32>, n: vec3<f32>) -> f32 {
    if (raa_frame.shadow.x < 0.5) {
        return 1.0;
    }
    let t = vec2<f32>(raa_frame.shadow.y, raa_frame.shadow2.y);
    let cascades = raa_frame.shadow2.x > 1.5;
    if (cascades) {
        let nc = raa_frame.shadow_near_mat * vec4<f32>(world + n * raa_frame.shadow2.w, 1.0);
        let nuv = vec2<f32>(nc.x * 0.5 + 0.5, 0.5 - nc.y * 0.5);
        // Two texels of margin (a near-cascade texel is 2 t.x wide in the map's uv), so the taps stay in its half.
        let m = vec2<f32>(4.0 * t.x, 2.0 * t.y);
        if (all(nuv > m) && all(nuv < vec2<f32>(1.0) - m) && nc.z < 1.0) {
            return sun_taps(vec2<f32>(nuv.x * 0.5, nuv.y), nc.z, t);
        }
    }
    let lc = raa_frame.shadow_mat * vec4<f32>(world + n * raa_frame.shadow.z, 1.0);
    var uv = vec2<f32>(lc.x * 0.5 + 0.5, 0.5 - lc.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || lc.z >= 1.0) {
        return 1.0;
    }
    if (cascades) {
        uv.x = clamp(0.5 + uv.x * 0.5, 0.5 + 1.5 * t.x, 1.0 - 1.5 * t.x);
    }
    return sun_taps(uv, lc.z, t);
}

fn spot_taps(uv: vec2<f32>, z: f32, t: f32) -> f32 {
    let mode = u32(raa_frame.shadow2.z);
    if (mode == 2u) {
        return textureSampleCompareLevel(raa_spot_shadow_map, raa_shadow_sampler, uv, z);
    }
    var lit = 0.0;
    if (mode == 1u) {
        for (var y = 0; y < 2; y = y + 1) {
            for (var x = 0; x < 2; x = x + 1) {
                lit = lit + textureSampleCompareLevel(raa_spot_shadow_map, raa_shadow_sampler, uv + (vec2<f32>(f32(x), f32(y)) - vec2<f32>(0.5)) * t, z);
            }
        }
        return lit / 4.0;
    }
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            lit = lit + textureSampleCompareLevel(raa_spot_shadow_map, raa_shadow_sampler, uv + vec2<f32>(f32(x), f32(y)) * t, z);
        }
    }
    return lit / 9.0;
}

// The shadow-casting spot's visibility at `p` (`d` = distance to the light): one perspective map, PCF as the sun's.
fn spot_shadow(p: vec3<f32>, gn: vec3<f32>, d: f32) -> f32 {
    let lc = raa_frame.spot_mat * vec4<f32>(p + gn * (raa_frame.spot.z * d * raa_frame.spot.w), 1.0);
    if (lc.w <= 1e-5) {
        return 1.0;
    }
    let ndc = lc.xyz / lc.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z >= 1.0 || ndc.z <= 0.0) {
        return 1.0;
    }
    return spot_taps(uv, ndc.z, raa_frame.spot2.x);
}

// gl.ambient mode sky: the flat ambient + the sky gradient along `n` (desaturated, scaled by the sky share) + the warm
// ground bounce from below.
fn sky_gradient_ambient(n: vec3<f32>) -> vec3<f32> {
    let y = n.y;
    let up = mix(raa_frame.sky_horizon.rgb, raa_frame.sky_zenith.rgb, pow(clamp(y, 0.0, 1.0), max(raa_frame.sky_zenith.w, 0.1)));
    let down = mix(raa_frame.sky_horizon.rgb, raa_frame.sky_ground.rgb, clamp(-y * 4.0, 0.0, 1.0));
    let g = select(down, up, y >= 0.0);
    let l = tm_luma(g);
    let sky = vec3<f32>(l) + (g - vec3<f32>(l)) * raa_frame.ambient_bounce.w;
    return raa_frame.ambient_sky.rgb + sky * raa_frame.ambient_sky.w
        + raa_frame.ambient_bounce.rgb * clamp(0.5 - 0.5 * y, 0.0, 1.0);
}
