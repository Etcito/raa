//! Runtime multi-channel signed distance field of one glyph outline (uaa `src/text/msdf.ts`).

use crate::common::{GlyphOutline, GlyphSeg};

/// uaa `MsdfOptions`: bitmap em size and distance range, both in px.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MsdfOptions {
    /// Em size of the bitmap in px (48 in the atlas).
    pub em_px: f64,
    /// Distance range in px (8 in the atlas); also the padding on each side.
    pub range_px: f64,
}

impl Default for MsdfOptions {
    fn default() -> Self {
        Self {
            em_px: 48.0,
            range_px: 8.0,
        }
    }
}

/// uaa `MsdfGlyph`: RGB8 rows top to bottom plus the bitmap metrics.
#[derive(Debug, Clone, PartialEq)]
pub struct MsdfGlyph {
    pub width: usize,
    pub height: usize,
    /// RGB8, row 0 = top. `round(clamp(0.5 + d / rangePx, 0, 1) * 255)`, d > 0 inside.
    pub data: Vec<u8>,
    /// px position of the glyph origin inside the bitmap (x right, y down).
    pub origin_x: f64,
    pub origin_y: f64,
    /// Bitmap px per font unit (emPx / unitsPerEm).
    pub px_per_unit: f64,
}

const RED: u8 = 1;
const GREEN: u8 = 2;
const BLUE: u8 = 4;
const CYAN: u8 = GREEN | BLUE;
const WHITE: u8 = RED | GREEN | BLUE;
/// msdfgen's corner angle threshold in rad: a corner when dot <= 0 or |cross| > sin(3).
const CORNER_ANGLE: f64 = 3.0;
const CUBIC_STARTS: usize = 8;
const CUBIC_STEPS: usize = 4;
/// Flattening tolerance (px) of the winding test and the bounds.
const FLAT_TOL: f64 = 0.02;
/// Edges shorter than this (px) are dropped.
const EPS: f64 = 1e-7;

/// An edge in px, y up: a line `[x0, y0, x1, y1]` or a cubic
/// `[x0, y0, c1x, c1y, c2x, c2y, x1, y1]`.
#[derive(Debug, Clone)]
struct Edge {
    p: Vec<f64>,
    color: u8,
}

/// One edge query: d = signed distance px (> 0 right of the edge), dot = |cos| for ties, t = parameter.
#[derive(Debug, Clone, Copy)]
struct Hit {
    d: f64,
    dot: f64,
    t: f64,
}

impl Hit {
    fn new() -> Self {
        Self {
            d: 0.0,
            dot: 0.0,
            t: 0.0,
        }
    }
}

/// `Math.hypot` for two finite arguments, in V8's operation order (scale by the largest magnitude).
fn hypot2(a: f64, b: f64) -> f64 {
    let aa = a.abs();
    let bb = b.abs();
    if aa.is_infinite() || bb.is_infinite() {
        return f64::INFINITY;
    }
    if aa.is_nan() || bb.is_nan() {
        return f64::NAN;
    }
    let m = if aa > bb { aa } else { bb };
    if m == 0.0 {
        return 0.0;
    }
    let x = a / m;
    let y = b / m;
    m * (x * x + y * y).sqrt()
}

/// Tangent at the start (0) or the end (1), skipping coincident control points.
fn direction(p: &[f64], end: u8) -> [f64; 2] {
    let n = p.len();
    if end == 0 {
        let mut i = 2;
        while i < n {
            let dx = p[i] - p[0];
            let dy = p[i + 1] - p[1];
            if dx != 0.0 || dy != 0.0 {
                return [dx, dy];
            }
            i += 2;
        }
    } else {
        let mut i = n as isize - 4;
        while i >= 0 {
            let ui = i as usize;
            let dx = p[n - 2] - p[ui];
            let dy = p[n - 1] - p[ui + 1];
            if dx != 0.0 || dy != 0.0 {
                return [dx, dy];
            }
            i -= 2;
        }
    }
    [0.0, 0.0]
}

fn unit(v: [f64; 2]) -> [f64; 2] {
    let l = hypot2(v[0], v[1]);
    if l > 0.0 {
        [v[0] / l, v[1] / l]
    } else {
        [0.0, 0.0]
    }
}

fn cubic_at(p: &[f64], t: f64) -> [f64; 2] {
    let s = 1.0 - t;
    let a = s * s * s;
    let b = 3.0 * s * s * t;
    let c = 3.0 * s * t * t;
    let d = t * t * t;
    [
        a * p[0] + b * p[2] + c * p[4] + d * p[6],
        a * p[1] + b * p[3] + c * p[5] + d * p[7],
    ]
}

/// de Casteljau split of a cubic at t.
fn split_cubic(p: &[f64], t: f64) -> (Vec<f64>, Vec<f64>) {
    let l = |a: f64, b: f64| a + (b - a) * t;
    let ax = l(p[0], p[2]);
    let ay = l(p[1], p[3]);
    let bx = l(p[2], p[4]);
    let by = l(p[3], p[5]);
    let cx = l(p[4], p[6]);
    let cy = l(p[5], p[7]);
    let dx = l(ax, bx);
    let dy = l(ay, by);
    let ex = l(bx, cx);
    let ey = l(by, cy);
    let mx = l(dx, ex);
    let my = l(dy, ey);
    (
        vec![p[0], p[1], ax, ay, dx, dy, mx, my],
        vec![mx, my, ex, ey, cx, cy, p[6], p[7]],
    )
}

fn split_thirds(p: &[f64]) -> Vec<Vec<f64>> {
    if p.len() == 4 {
        let at = |t: f64| [p[0] + (p[2] - p[0]) * t, p[1] + (p[3] - p[1]) * t];
        let [ax, ay] = at(1.0 / 3.0);
        let [bx, by] = at(2.0 / 3.0);
        vec![
            vec![p[0], p[1], ax, ay],
            vec![ax, ay, bx, by],
            vec![bx, by, p[2], p[3]],
        ]
    } else {
        let (a, rest) = split_cubic(p, 1.0 / 3.0);
        let mut out = vec![a];
        let (b, c) = split_cubic(&rest, 0.5);
        out.push(b);
        out.push(c);
        out
    }
}

fn push_edge(edges: &mut Vec<Edge>, p: Vec<f64>, x: &mut f64, y: &mut f64) {
    let mut len = 0.0f64;
    let mut i = 2;
    while i < p.len() {
        let h = hypot2(p[i] - p[0], p[i + 1] - p[1]);
        if h > len {
            len = h;
        }
        i += 2;
    }
    if len <= EPS {
        return;
    }
    *x = p[p.len() - 2];
    *y = p[p.len() - 1];
    edges.push(Edge { p, color: WHITE });
}

/// Closed contours of edges in px (y up), without degenerate edges. Reuses the inner edge
/// vectors of `scratch` so repeated glyphs do not allocate per contour.
fn build_contours(scratch: &mut Vec<Vec<Edge>>, g: &GlyphOutline, k: f64) {
    let mut used = 0usize;
    for c in &g.contours {
        let sx = c.start[0] * k;
        let sy = c.start[1] * k;
        let mut x = sx;
        let mut y = sy;
        let mut edges: Vec<Edge> = if used < scratch.len() {
            std::mem::take(&mut scratch[used])
        } else {
            Vec::new()
        };
        edges.clear();
        for s in &c.segs {
            match *s {
                GlyphSeg::Line { p } => {
                    push_edge(&mut edges, vec![x, y, p[0] * k, p[1] * k], &mut x, &mut y);
                }
                GlyphSeg::Cubic { c1, c2, p } => {
                    push_edge(
                        &mut edges,
                        vec![
                            x,
                            y,
                            c1[0] * k,
                            c1[1] * k,
                            c2[0] * k,
                            c2[1] * k,
                            p[0] * k,
                            p[1] * k,
                        ],
                        &mut x,
                        &mut y,
                    );
                }
            }
        }
        if x != sx || y != sy {
            push_edge(&mut edges, vec![x, y, sx, sy], &mut x, &mut y);
        }
        if !edges.is_empty() {
            if used < scratch.len() {
                scratch[used] = edges;
            } else {
                scratch.push(edges);
            }
            used += 1;
        } else if used < scratch.len() {
            scratch[used] = edges;
        }
    }
    scratch.truncate(used);
}

/// The contour as a closed polyline `[x0, y0, x1, y1, ...]` (Wang's bound for the cubic subdivisions).
fn flatten_into(edges: &[Edge], out: &mut Vec<f64>) {
    out.clear();
    for e in edges {
        let p = &e.p;
        out.push(p[0]);
        out.push(p[1]);
        if p.len() == 4 {
            continue;
        }
        let m1 = hypot2(p[0] - 2.0 * p[2] + p[4], p[1] - 2.0 * p[3] + p[5]);
        let m2 = hypot2(p[2] - 2.0 * p[4] + p[6], p[3] - 2.0 * p[5] + p[7]);
        let m = if m1 > m2 { m1 } else { m2 };
        let n = (256.0f64).min((1.0f64).max(((0.75 * m) / FLAT_TOL).sqrt().ceil())) as usize;
        let nf = n as f64;
        let mut s = 1usize;
        while s < n {
            let q = cubic_at(p, s as f64 / nf);
            out.push(q[0]);
            out.push(q[1]);
            s += 1;
        }
    }
}

/// msdfgen's switchColor with seed 0: CYAN -> MAGENTA -> YELLOW -> CYAN, avoiding a shared channel.
fn switch_color(color: u8, banned: u8) -> u8 {
    let both = color & banned;
    if both == RED || both == GREEN || both == BLUE {
        return both ^ WHITE;
    }
    if color == WHITE {
        return CYAN;
    }
    let s = color << 1;
    (s | (s >> 3)) & WHITE
}

/// -1, 0 or 1: the third of a teardrop contour that edge i of n belongs to (msdfgen).
fn trichotomy(i: usize, n: usize) -> i32 {
    let v = 3.0 + (2.875 * i as f64) / (n as f64 - 1.0) - 1.4375 + 0.5;
    v.trunc() as i32 - 3
}

/// Chlumsky edge colouring (msdfgen edgeColoringSimple), appending the coloured edges to `out`.
fn colour_edges(contours: &mut [Vec<Edge>], out: &mut Vec<Edge>) {
    let cross_limit = CORNER_ANGLE.sin();
    for edges in contours.iter_mut() {
        let m = edges.len();
        let mut corners: Vec<usize> = Vec::new();
        let mut prev = unit(direction(&edges[m - 1].p, 1));
        for (i, edge) in edges.iter().enumerate() {
            let cur = unit(direction(&edge.p, 0));
            let dot = prev[0] * cur[0] + prev[1] * cur[1];
            if dot <= 0.0 || (prev[0] * cur[1] - prev[1] * cur[0]).abs() > cross_limit {
                corners.push(i);
            }
            prev = unit(direction(&edge.p, 1));
        }
        if corners.is_empty() {
            for e in edges.iter_mut() {
                e.color = WHITE;
            }
            out.append(edges);
        } else if corners.len() == 1 {
            let first = switch_color(WHITE, 0);
            let colours = [first, WHITE, switch_color(first, 0)];
            let c = corners[0];
            if m >= 3 {
                for i in 0..m {
                    let index = (c + i) % m;
                    let t = trichotomy(i, m);
                    edges[index].color = colours[(1 + t) as usize];
                }
                out.append(edges);
            } else {
                let mut parts: Vec<Vec<f64>> = Vec::new();
                for i in 0..m {
                    parts.extend(split_thirds(&edges[(c + i) % m].p));
                }
                let plen = parts.len();
                for (i, p) in parts.into_iter().enumerate() {
                    let ci = (i * 3) / plen;
                    out.push(Edge {
                        p,
                        color: colours[ci],
                    });
                }
                edges.clear();
            }
        } else {
            let n = corners.len();
            let mut spline = 0usize;
            let mut color = switch_color(WHITE, 0);
            let initial = color;
            for i in 0..m {
                let index = (corners[0] + i) % m;
                if spline + 1 < n && corners[spline + 1] == index {
                    spline += 1;
                    color = switch_color(color, if spline == n - 1 { initial } else { 0 });
                }
                edges[index].color = color;
            }
            out.append(edges);
        }
    }
}

/// Exact signed distance to a line segment (msdfgen LinearSegment::signedDistance).
fn line_distance(p: &[f64], x: f64, y: f64, h: &mut Hit) {
    let ax = x - p[0];
    let ay = y - p[1];
    let bx = p[2] - p[0];
    let by = p[3] - p[1];
    let len = hypot2(bx, by);
    let t = (ax * bx + ay * by) / (len * len);
    let ex = (if t > 0.5 { p[2] } else { p[0] }) - x;
    let ey = (if t > 0.5 { p[3] } else { p[1] }) - y;
    let end = hypot2(ex, ey);
    let cross = ax * by - ay * bx;
    h.t = t;
    if t > 0.0 && t < 1.0 && (cross / len).abs() < end {
        h.d = cross / len;
        h.dot = 0.0;
        return;
    }
    h.d = (if cross > 0.0 { 1.0 } else { -1.0 }) * end;
    h.dot = if end > 0.0 {
        ((bx * ex + by * ey) / (len * end)).abs()
    } else {
        0.0
    };
}

/// Signed distance to a cubic: the end points, then Newton refinement from CUBIC_STARTS starts.
fn cubic_distance(p: &[f64], x: f64, y: f64, h: &mut Hit) {
    let qax = p[0] - x;
    let qay = p[1] - y;
    let abx = p[2] - p[0];
    let aby = p[3] - p[1];
    let brx = p[4] - p[2] - abx;
    let bry = p[5] - p[3] - aby;
    let asx = p[6] - p[4] - (p[4] - p[2]) - brx;
    let asy = p[7] - p[5] - (p[5] - p[3]) - bry;
    let d0 = direction(p, 0);
    let mut best = (if d0[0] * qay - d0[1] * qax > 0.0 {
        1.0
    } else {
        -1.0
    }) * hypot2(qax, qay);
    let mut bt = -(qax * d0[0] + qay * d0[1]) / (d0[0] * d0[0] + d0[1] * d0[1]);
    let d1 = direction(p, 1);
    let qbx = p[6] - x;
    let qby = p[7] - y;
    let end_b = hypot2(qbx, qby);
    if end_b < best.abs() {
        best = (if d1[0] * qby - d1[1] * qbx > 0.0 {
            1.0
        } else {
            -1.0
        }) * end_b;
        bt = 1.0 - (qbx * d1[0] + qby * d1[1]) / (d1[0] * d1[0] + d1[1] * d1[1]);
    }
    for i in 0..CUBIC_STARTS {
        let mut t = (i as f64 + 0.5) / CUBIC_STARTS as f64;
        let mut step = 0usize;
        loop {
            let qx = qax + 3.0 * t * abx + 3.0 * t * t * brx + t * t * t * asx;
            let qy = qay + 3.0 * t * aby + 3.0 * t * t * bry + t * t * t * asy;
            let tx = 3.0 * abx + 6.0 * t * brx + 3.0 * t * t * asx;
            let ty = 3.0 * aby + 6.0 * t * bry + 3.0 * t * t * asy;
            let dist = hypot2(qx, qy);
            if dist < best.abs() {
                best = (if tx * qy - ty * qx > 0.0 { 1.0 } else { -1.0 }) * dist;
                bt = t;
            }
            if step == CUBIC_STEPS {
                break;
            }
            let sx = 6.0 * brx + 6.0 * t * asx;
            let sy = 6.0 * bry + 6.0 * t * asy;
            t -= (qx * tx + qy * ty) / (tx * tx + ty * ty + qx * sx + qy * sy);
            if !(t > 0.0 && t < 1.0) {
                break;
            }
            step += 1;
        }
    }
    h.d = best;
    h.t = bt;
    if (0.0..=1.0).contains(&bt) {
        h.dot = 0.0;
    } else if bt < 0.5 {
        let den = hypot2(d0[0], d0[1]) * hypot2(qax, qay);
        let den = if den == 0.0 || den.is_nan() { 1.0 } else { den };
        h.dot = ((d0[0] * qax + d0[1] * qay) / den).abs();
    } else {
        let den = hypot2(d1[0], d1[1]) * end_b;
        let den = if den == 0.0 || den.is_nan() { 1.0 } else { den };
        h.dot = ((d1[0] * qbx + d1[1] * qby) / den).abs();
    }
}

/// Pseudo-distance: past an end of the edge, the distance to its end tangent extended (when not farther).
fn pseudo_distance(e: &Edge, x: f64, y: f64, t: f64, d: f64) -> f64 {
    if (0.0..=1.0).contains(&t) {
        return d;
    }
    let p = &e.p;
    let n = p.len();
    let at_end = t > 1.0;
    let dir = unit(direction(p, if at_end { 1 } else { 0 }));
    let qx = x - (if at_end { p[n - 2] } else { p[0] });
    let qy = y - (if at_end { p[n - 1] } else { p[1] });
    let along = qx * dir[0] + qy * dir[1];
    if if at_end { along <= 0.0 } else { along >= 0.0 } {
        return d;
    }
    let pd = qx * dir[1] - qy * dir[0];
    if pd.abs() <= d.abs() { pd } else { d }
}

/// Crossings of the row y with the polylines, as `[x, +1 upward | -1 downward]` pairs.
fn row_crossings(polys: &[Vec<f64>], y: f64, out: &mut Vec<f64>) {
    out.clear();
    for q in polys {
        let mut i = 0usize;
        while i < q.len() {
            let j = (i + 2) % q.len();
            let ax = q[i];
            let ay = q[i + 1];
            let bx = q[j];
            let by = q[j + 1];
            if (ay <= y) != (by <= y) {
                out.push(ax + ((y - ay) * (bx - ax)) / (by - ay));
                out.push(if by > ay { 1.0 } else { -1.0 });
            }
            i += 2;
        }
    }
}

fn to_byte(d: f64, range: f64) -> u8 {
    let v = (0.5 + d / range).clamp(0.0, 1.0) * 255.0;
    v.round() as u8
}

/// Scratch buffers reused across glyphs; the per-glyph bitmap itself is the only large allocation.
pub struct MsdfGenerator {
    contours: Vec<Vec<Edge>>,
    polys: Vec<Vec<f64>>,
    edges: Vec<Edge>,
    row_xs: Vec<f64>,
    near: [Option<usize>; 3],
    near_d: [f64; 3],
    near_dot: [f64; 3],
    near_t: [f64; 3],
    ch: [f64; 3],
}

impl Default for MsdfGenerator {
    fn default() -> Self {
        Self::new()
    }
}

impl MsdfGenerator {
    pub fn new() -> Self {
        Self {
            contours: Vec::new(),
            polys: Vec::new(),
            edges: Vec::new(),
            row_xs: Vec::new(),
            near: [None; 3],
            near_d: [0.0; 3],
            near_dot: [0.0; 3],
            near_t: [0.0; 3],
            ch: [0.0; 3],
        }
    }

    /// The MSDF of one glyph (font units, y up) at `o.em_px` per em, padded by `o.range_px` per side.
    pub fn generate(&mut self, g: &GlyphOutline, units_per_em: f64, o: MsdfOptions) -> MsdfGlyph {
        let k = o.em_px / units_per_em;
        let range = o.range_px;
        build_contours(&mut self.contours, g, k);
        let mut polys = std::mem::take(&mut self.polys);
        let mut used = 0usize;
        for contour in &self.contours {
            if used < polys.len() {
                let mut q = std::mem::take(&mut polys[used]);
                flatten_into(contour, &mut q);
                polys[used] = q;
            } else {
                let mut q = Vec::new();
                flatten_into(contour, &mut q);
                polys.push(q);
            }
            used += 1;
        }
        polys.truncate(used);
        self.polys = polys;
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut area = 0.0f64;
        for q in &self.polys {
            let mut i = 0usize;
            while i < q.len() {
                let j = (i + 2) % q.len();
                if q[i] < min_x {
                    min_x = q[i];
                }
                if q[i] > max_x {
                    max_x = q[i];
                }
                if q[i + 1] < min_y {
                    min_y = q[i + 1];
                }
                if q[i + 1] > max_y {
                    max_y = q[i + 1];
                }
                area += q[i] * q[j + 1] - q[j] * q[i + 1];
                i += 2;
            }
        }
        if self.polys.is_empty() {
            return MsdfGlyph {
                width: 0,
                height: 0,
                data: Vec::new(),
                origin_x: 0.0,
                origin_y: 0.0,
                px_per_unit: k,
            };
        }
        let inward = if area > 0.0 { -1.0 } else { 1.0 };
        let left = (min_x - range).floor();
        let right = (max_x + range).ceil();
        let bottom = (min_y - range).floor();
        let top = (max_y + range).ceil();
        let width = (right - left) as usize;
        let height = (top - bottom) as usize;
        self.edges.clear();
        colour_edges(&mut self.contours, &mut self.edges);
        let mut data = vec![0u8; width * height * 3];
        let mut h = Hit::new();
        for row in 0..height {
            let y = top - row as f64 - 0.5;
            row_crossings(&self.polys, y, &mut self.row_xs);
            for col in 0..width {
                let x = left + col as f64 + 0.5;
                let mut min_abs = f64::INFINITY;
                self.near_d.fill(f64::INFINITY);
                self.near = [None; 3];
                for (ei, e) in self.edges.iter().enumerate() {
                    if e.p.len() == 4 {
                        line_distance(&e.p, x, y, &mut h);
                    } else {
                        cubic_distance(&e.p, x, y, &mut h);
                    }
                    let a = h.d.abs();
                    if a < min_abs {
                        min_abs = a;
                    }
                    for c in 0..3 {
                        if (e.color & (1 << c)) == 0 {
                            continue;
                        }
                        let b = self.near_d[c].abs();
                        if a < b || (a == b && h.dot < self.near_dot[c]) {
                            self.near_d[c] = h.d;
                            self.near_dot[c] = h.dot;
                            self.near_t[c] = h.t;
                            self.near[c] = Some(ei);
                        }
                    }
                }
                for c in 0..3 {
                    self.ch[c] = match self.near[c] {
                        None => f64::NEG_INFINITY,
                        Some(ei) => {
                            inward
                                * pseudo_distance(
                                    &self.edges[ei],
                                    x,
                                    y,
                                    self.near_t[c],
                                    self.near_d[c],
                                )
                        }
                    };
                }
                let mut w = 0.0f64;
                let mut q = 0usize;
                while q < self.row_xs.len() {
                    if self.row_xs[q] > x {
                        w += self.row_xs[q + 1];
                    }
                    q += 2;
                }
                let inside = w != 0.0;
                let med = self.ch[0]
                    .min(self.ch[1])
                    .max(self.ch[0].max(self.ch[1]).min(self.ch[2]));
                if (med >= 0.0) != inside {
                    let v = if inside { min_abs } else { -min_abs };
                    self.ch = [v; 3];
                }
                let at = (row * width + col) * 3;
                data[at] = to_byte(self.ch[0], range);
                data[at + 1] = to_byte(self.ch[1], range);
                data[at + 2] = to_byte(self.ch[2], range);
            }
        }
        MsdfGlyph {
            width,
            height,
            data,
            origin_x: -left,
            origin_y: top,
            px_per_unit: k,
        }
    }
}

/// The MSDF of one glyph; convenience wrapper around [`MsdfGenerator`].
pub fn generate_msdf(g: &GlyphOutline, units_per_em: f64, o: MsdfOptions) -> MsdfGlyph {
    MsdfGenerator::new().generate(g, units_per_em, o)
}
