
struct Globals { viewport: vec2f, pixelRatio: f32, pad: f32 }

struct Instance {
  grid: u32, paint: u32, effect: u32, parts: u32,
  quad: vec4f,
  inv: vec4f,
  invT: vec4f,
  x0: vec4f, x1: vec4f,
  y0: vec4f, y1: vec4f,
  art: vec4f,
  pad: vec4f,
}

@group(0) @binding(0) var<uniform> u: Globals;
@group(0) @binding(1) var<storage, read> segs: array<f32>;
@group(0) @binding(2) var<storage, read> cells: array<u32>;
@group(0) @binding(3) var<storage, read> windings: array<i32>;
@group(0) @binding(4) var<storage, read> gridHeaders: array<u32>;
@group(0) @binding(5) var<storage, read> paints: array<f32>;
@group(0) @binding(6) var<storage, read> effects: array<f32>;
@group(0) @binding(7) var<storage, read> instances: array<Instance>;

struct VsOut {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat, either) inst: u32,
}

@vertex
fn vs_item(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
  var corners = array<vec2f, 6>(vec2f(0.0, 0.0), vec2f(1.0, 0.0), vec2f(0.0, 1.0),
    vec2f(0.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0));
  let q = instances[ii].quad;
  let px = mix(q.xy, q.zw, corners[vi]);
  let ndc = px / u.viewport * 2.0 - 1.0;
  var o: VsOut;
  o.pos = vec4f(ndc.x, -ndc.y, 0.0, 1.0);
  o.inst = ii;
  return o;
}

// ---- the mapping inverse (bandAxis.inv) ----

fn axis_inv(a0: vec4f, a1: vec4f, t: f32) -> f32 {
  if (t < a0.y) { return t / a0.w; }
  if (t > a0.z) { return a1.z - a1.w - (a0.z - t) / a0.w; }
  return select(a1.y, a1.y + (t - a0.y) / a1.x, a1.x > 0.0);
}

fn axis_slope(a0: vec4f, a1: vec4f, t: f32) -> f32 {
  return select(a1.x, a0.w, t < a0.y || t > a0.z);
}

// ---- the shape grid (shapeDistanceCpu) ----

struct Grid {
  segOff: u32, startOff: u32, partOff: u32, ruleOff: u32, windOff: u32,
  cols: u32, rows: u32, nParts: u32,
  minv: vec2f, cell: f32, margin: f32,
}

fn load_grid(gi: u32) -> Grid {
  let h = gi * 16u;
  var g: Grid;
  g.segOff = gridHeaders[h];
  g.startOff = gridHeaders[h + 2u];
  g.partOff = gridHeaders[h + 4u];
  g.ruleOff = gridHeaders[h + 5u];
  g.windOff = gridHeaders[h + 6u];
  g.cols = gridHeaders[h + 7u];
  g.rows = gridHeaders[h + 8u];
  g.nParts = gridHeaders[h + 9u];
  g.minv = vec2f(bitcast<f32>(gridHeaders[h + 10u]), bitcast<f32>(gridHeaders[h + 11u]));
  g.cell = bitcast<f32>(gridHeaders[h + 12u]);
  g.margin = bitcast<f32>(gridHeaders[h + 13u]);
  return g;
}

// cross(b - a, q - a): > 0 when q is left of the directed segment a -> b.
fn side(a: vec2f, b: vec2f, q: vec2f) -> f32 {
  return (b.x - a.x) * (q.y - a.y) - (b.y - a.y) * (q.x - a.x);
}

fn sign_or(v: f32, tie: f32) -> f32 {
  let s = sign(v);
  return select(s, tie, s == 0.0);
}

// The signed crossing of c -> p with a -> b, both shifted by (eps, eps^2) as in the ray cast:
// +1 when p ends on the left of a -> b, -1 on its right, 0 without a crossing (half-open rule).
fn crossing(c: vec2f, p: vec2f, a: vec2f, b: vec2f) -> i32 {
  let dp = p - c;
  let de = b - a;
  if ((dp.x == 0.0 && dp.y == 0.0) || (de.x == 0.0 && de.y == 0.0)) { return 0; }
  let tiePath = select(-sign(dp.x), sign(dp.y), dp.y != 0.0);
  let sa = sign_or(dp.x * (a.y - c.y) - dp.y * (a.x - c.x), tiePath);
  let sb = sign_or(dp.x * (b.y - c.y) - dp.y * (b.x - c.x), tiePath);
  if (sa == sb) { return 0; }
  let tieSeg = select(sign(de.x), -sign(de.y), de.y != 0.0);
  let sc = sign_or(side(a, b, c), tieSeg);
  let sp = sign_or(side(a, b, p), tieSeg);
  return select(i32(sp), 0, sc == sp);
}

fn closest_t(q: vec2f, a: vec2f, b: vec2f) -> f32 {
  let e = b - a;
  let ee = dot(e, e);
  return select(0.0, clamp(dot(q - a, e) / ee, 0.0, 1.0), ee > 0.0);
}

struct Hit { d: f32, n: vec2f }

struct Cell { c: u32, centre: vec2f, lp: vec2f }

// The cell of p (clamped) and p relative to bounds.min.
fn cell_of(g: Grid, p: vec2f) -> Cell {
  var o: Cell;
  o.lp = p - g.minv;
  let i = u32(clamp(floor(o.lp.x / g.cell), 0.0, f32(g.cols - 1u)));
  let j = u32(clamp(floor(o.lp.y / g.cell), 0.0, f32(g.rows - 1u)));
  o.c = j * g.cols + i;
  o.centre = (vec2f(f32(i), f32(j)) + 0.5) * g.cell;
  return o;
}

// Part k at p: winding = the cell-centre winding + the crossings of [centre, p] with the cell's
// part-k segments; d_k = +/- min(the cell's min distance, margin); n from the closest point.
fn part_hit(g: Grid, cl: Cell, k: u32) -> Hit {
  var w = windings[g.windOff + cl.c * g.nParts + k];
  var best = 3.0e38;
  var found = false;
  var q = vec2f(0.0);
  let end = cells[g.startOff + cl.c + 1u];
  for (var e = cells[g.startOff + cl.c]; e < end; e = e + 1u) {
    let s = cells[e];
    if (cells[g.partOff + s - g.segOff] != k) { continue; }
    let a = vec2f(segs[4u * s], segs[4u * s + 1u]);
    let b = vec2f(segs[4u * s + 2u], segs[4u * s + 3u]);
    w = w + crossing(cl.centre, cl.lp, a, b);
    let qq = a + (b - a) * closest_t(cl.lp, a, b);
    let dist = length(cl.lp - qq);
    if (dist < best) { best = dist; q = qq; found = true; }
  }
  let ins = select((w & 1) != 0, w != 0, cells[g.ruleOff + k] == 1u);
  let dist = min(best, g.margin);
  var h: Hit;
  h.d = select(dist, -dist, ins);
  let v = cl.lp - q;
  let len = length(v);
  h.n = vec2f(0.0, 1.0);
  if (found && len > 0.0) { h.n = select(v / len, -v / len, ins); }
  return h;
}

// d = min over the parts (margin without parts), n of the closest part.
fn shape_hit(g: Grid, p: vec2f) -> Hit {
  let cl = cell_of(g, p);
  var h: Hit;
  h.d = g.margin;
  h.n = vec2f(0.0, 1.0);
  var d = 3.0e38;
  for (var k = 0u; k < g.nParts; k = k + 1u) {
    let hk = part_hit(g, cl, k);
    if (hk.d < d) { d = hk.d; h = hk; }
  }
  return h;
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

// ---- S5 effects (effectAlphaCpu) ----

// cov(x) = clamp(0.5 - x / tau, 0, 1)
fn cov(x: f32, tau: f32) -> f32 {
  return clamp(0.5 - x / tau, 0.0, 1.0);
}

// ss = the standard cubic smoothstep; ss(a, a, x) = step(a, x).
fn ss(a: f32, b: f32, x: f32) -> f32 {
  if (a == b) { return select(1.0, 0.0, x < a); }
  let t = clamp((x - a) / (b - a), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

// B(x, b) = cov(x) when b <= tau, else 1 - ss(-b/2, b/2, x)
fn blur_cov(x: f32, b: f32, tau: f32) -> f32 {
  if (b <= tau) { return cov(x, tau); }
  return 1.0 - ss(-b / 2.0, b / 2.0, x);
}

// The effect colour at effects[o..o+3] (linear r, g, b, opacity) with alpha, premultiplied.
fn fx_color(o: u32, alpha: f32) -> vec4f {
  let a = effects[o + 3u] * alpha;
  return vec4f(vec3f(effects[o], effects[o + 1u], effects[o + 2u]) * a, a);
}

// Source-over, premultiplied: src above dst.
fn over(dst: vec4f, src: vec4f) -> vec4f {
  return src + dst * (1.0 - src.a);
}

@fragment
fn fs_item(i: VsOut) -> @location(0) vec4f {
  let inst = instances[i.inst];
  // Device px -> css px -> the inverse command transform -> art metres (per-axis inverse).
  let cs = i.pos.xy / u.pixelRatio;
  let lc = vec2f(inst.inv.x * cs.x + inst.inv.z * cs.y + inst.invT.x,
    inst.inv.y * cs.x + inst.inv.w * cs.y + inst.invT.y);
  let tx = lc.x - inst.x0.x;
  let ty = lc.y - inst.y0.x;
  let p = vec2f(inst.art.x + inst.art.z * axis_inv(inst.x0, inst.x1, tx),
    inst.art.y + inst.art.w * axis_inv(inst.y0, inst.y1, ty));
  // tau = 1 / (scaleAt * pixelRatio * sqrt|det T|); sqrt|det T| = 1 / sqrt|det T^-1|.
  let slope = min(axis_slope(inst.x0, inst.x1, tx), axis_slope(inst.y0, inst.y1, ty));
  let detInv = abs(inst.inv.x * inst.inv.w - inst.inv.y * inst.inv.z);
  let tau = sqrt(detInv) / max(slope * u.pixelRatio, 1e-20);

  let g = load_grid(inst.grid);
  let cl = cell_of(g, p);
  let h = shape_hit(g, p);
  let d = h.d;
  let fx = inst.effect * 48u;
  var acc = vec4f(0.0);

  // dropShadow: alpha = opacity * B(d(p - offset) - spread, blur)
  if (effects[fx] != 0.0) {
    let ds = shape_hit(g, p - vec2f(effects[fx + 1u], effects[fx + 2u])).d;
    acc = over(acc, fx_color(fx + 5u, blur_cov(ds - effects[fx + 4u], effects[fx + 3u], tau)));
  }
  // glow: alpha = opacity * (1 when d <= 0, else 1 - ss(0, radius, d))
  if (effects[fx + 9u] != 0.0) {
    acc = over(acc, fx_color(fx + 11u, select(1.0 - ss(0.0, effects[fx + 10u], d), 1.0, d <= 0.0)));
  }
  // outline: alpha = opacity * cov(d - width)
  if (effects[fx + 15u] != 0.0) {
    acc = over(acc, fx_color(fx + 17u, cov(d - effects[fx + 16u], tau)));
  }
  // The parts in order (fill, then stroke), each by cov(d_k).
  for (var k = 0u; k < inst.parts; k = k + 1u) {
    var dk = g.margin;
    if (k < g.nParts) { dk = part_hit(g, cl, k).d; }
    acc = over(acc, paint_at((inst.paint + k) * 96u, p) * cov(dk, tau));
  }
  // bevel: k = n . L, e = cov(d) * (1 - ss(0, width, -d));
  // highlight = highlight.opacity * max(k, 0) * e, then shadow = shadow.opacity * max(-k, 0) * e
  if (effects[fx + 21u] != 0.0) {
    let kl = dot(h.n, vec2f(effects[fx + 23u], effects[fx + 24u]));
    let edge = cov(d, tau) * (1.0 - ss(0.0, effects[fx + 22u], -d));
    acc = over(acc, fx_color(fx + 25u, max(kl, 0.0) * edge));
    acc = over(acc, fx_color(fx + 29u, max(-kl, 0.0) * edge));
  }
  // gloss: yc = y1 - extent * (y1 - y0); alpha = opacity * cov(d + inset) * ss(yc, y1 - inset, p.y)
  if (effects[fx + 33u] != 0.0) {
    let y0 = effects[fx + 40u];
    let y1 = effects[fx + 41u];
    let inset = effects[fx + 34u];
    let yc = y1 - effects[fx + 35u] * (y1 - y0);
    acc = over(acc, fx_color(fx + 36u, cov(d + inset, tau) * ss(yc, y1 - inset, p.y)));
  }
  // The item opacity multiplies every alpha; the command opacity multiplies the item.
  return acc * (effects[fx + 42u] * inst.invT.z);
}
