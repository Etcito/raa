
struct Globals { viewport: vec2f, pixelRatio: f32, pad: f32 }

struct TextInstance {
  quad: vec4f,
  uv: vec4f,
  fill: vec4f,
  outline: vec4f,
  shadow: vec4f,
  shadowGeo: vec4f,
  xf: vec4f,
  xfT: vec4f,
  passId: u32, paint: u32, opacity: f32, pad: f32,
}

const NO_PAINT = 0xffffffffu;

@group(0) @binding(0) var<uniform> u: Globals;
@group(0) @binding(1) var<storage, read> paints: array<f32>;
@group(0) @binding(2) var<storage, read> glyphs: array<TextInstance>;
@group(0) @binding(3) var page: texture_2d<f32>;
@group(0) @binding(4) var pageSampler: sampler;

struct TextOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
  @location(1) @interpolate(flat, either) inst: u32,
}

@vertex
fn vs_text(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> TextOut {
  var corners = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0));
  let t = glyphs[ii];
  var q = t.quad;
  if (t.passId == 0u) { q = q + t.shadowGeo.xyxy; }
  let px = mix(q.xy, q.zw, corners[vi]) * u.pixelRatio;
  let ndc = px / u.viewport * 2.0 - 1.0;
  var o: TextOut;
  o.pos = vec4f(ndc.x, -ndc.y, 0.0, 1.0);
  o.uv = mix(t.uv.xy, t.uv.zw, corners[vi]);
  o.inst = ii;
  return o;
}

// ---- S2 paints: premultiplied linear rgba ----

fn stop_color(at: u32) -> vec4f {
  let a = paints[at + 4u];
  return vec4f(vec3f(paints[at + 1u], paints[at + 2u], paints[at + 3u]) * a, a);
}

fn paint_at(base: u32, p: vec2f) -> vec4f {
  let kind = u32(paints[base]);
  let count = u32(paints[base + 1u]);
  if (kind == 0u) { return stop_color(base + 16u); }
  let q = vec2f(paints[base + 2u] * p.x + paints[base + 4u] * p.y + paints[base + 6u],
    paints[base + 3u] * p.x + paints[base + 5u] * p.y + paints[base + 7u]);
  let pa = vec2f(paints[base + 8u], paints[base + 9u]);
  var t = 0.0;
  if (kind == 1u) {
    // Linear: t = clamp(dot(q - from, to - from) / |to - from|^2, 0, 1).
    let dir = vec2f(paints[base + 10u], paints[base + 11u]) - pa;
    let dd = dot(dir, dir);
    t = select(0.0, clamp(dot(q - pa, dir) / dd, 0.0, 1.0), dd > 0.0);
  } else {
    // Radial: a = d.d - r^2, b = q.d, c = q.q, s = (b - sqrt(b^2 - a c)) / a.
    let r = paints[base + 10u];
    let focal = vec2f(paints[base + 12u], paints[base + 13u]);
    let dv = pa - focal;
    let qv = q - focal;
    let a = dot(dv, dv) - r * r;
    let b = dot(qv, dv);
    let c = dot(qv, qv);
    t = clamp((b - sqrt(max(b * b - a * c, 0.0))) / a, 0.0, 1.0);
  }
  // Pad; between the bracketing stops (the last one with at <= t and the next one).
  var i = 0u;
  for (var k = 1u; k < count; k = k + 1u) {
    if (paints[base + 16u + 5u * k] <= t) { i = k; }
  }
  let s0 = base + 16u + 5u * i;
  if (i + 1u >= count || t <= paints[s0]) { return stop_color(s0); }
  let s1 = s0 + 5u;
  let f = (t - paints[s0]) / (paints[s1] - paints[s0]);
  return mix(stop_color(s0), stop_color(s1), f);
}

fn median3(r: f32, g: f32, b: f32) -> f32 {
  return max(min(r, g), min(max(r, g), b));
}

// cov(x) with tau = 1 device px.
fn cov1(x: f32) -> f32 {
  return clamp(0.5 - x, 0.0, 1.0);
}

// B(x, b) with tau = 1: cov(x) when b <= 1, else 1 - ss(-b/2, b/2, x).
fn blur1(x: f32, b: f32) -> f32 {
  if (b <= 1.0) { return cov1(x); }
  return 1.0 - smoothstep(-b / 2.0, b / 2.0, x);
}

fn premul(c: vec4f, alpha: f32) -> vec4f {
  let a = c.a * alpha;
  return vec4f(c.rgb * a, a);
}

@fragment
fn fs_text(i: TextOut) -> @location(0) vec4f {
  let t = glyphs[i.inst];
  if (t.passId == 3u) {
    // Mip level from the texels one device pixel covers (an image drawn smaller than its texture reads a reduced level).
    let dims = vec2f(textureDimensions(page));
    let quadPx = max((t.quad.zw - t.quad.xy) * u.pixelRatio, vec2f(1.0));
    let span = abs(t.uv.zw - t.uv.xy) * dims / quadPx;
    let lod = max(log2(max(span.x, span.y)), 0.0);
    let texel = textureSampleLevel(page, pageSampler, i.uv, lod);
    // An image widget: the straight sRGB texel decoded to linear, tinted by fill.rgb, alpha from the texel and the widget opacity.
    let lin = select(pow((texel.rgb + vec3f(0.055)) / 1.055, vec3f(2.4)), texel.rgb / 12.92, texel.rgb <= vec3f(0.04045));
    return premul(vec4f(lin * t.fill.rgb, texel.a * t.fill.a), t.opacity);
  }
  let texel = textureSampleLevel(page, pageSampler, i.uv, 0.0);
  let s = texel.rgb;
  let range = t.xfT.w;
  let d = -(median3(s.r, s.g, s.b) - 0.5) * range;
  let pr = u.pixelRatio;
  var c = vec4f(0.0);
  if (t.passId == 0u) {
    // shadow = B(d(p - offset) - spread, blur), the blur limited by the range.
    let blur = min(t.shadowGeo.z * pr, range);
    c = premul(t.shadow, blur1(d - t.shadowGeo.w * pr, blur));
  } else if (t.passId == 1u) {
    // outline = cov(d - width), the width clamped to range / 2.
    let w = min(t.xfT.z * pr, range * 0.5);
    c = premul(t.outline, cov1(d - w));
  } else {
    // fill = cov(d), a flat colour or a gradient paint at the art point.
    var fill = premul(t.fill, 1.0);
    if (t.paint != NO_PAINT) {
      let cs = i.pos.xy / pr;
      let p = vec2f(t.xf.x * cs.x + t.xf.z * cs.y + t.xfT.x, t.xf.y * cs.x + t.xf.w * cs.y + t.xfT.y);
      fill = paint_at(t.paint * 96u, p);
    }
    c = fill * cov1(d);
  }
  return c * t.opacity;
}
