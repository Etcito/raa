//! Port of uaa `src/render/geometry/shape-grid.ts`: the CPU preparation of the GPU shape grid and
//! the CPU reference of the exact algorithm the WGSL mirrors.
//!
//! Segments are stored relative to `bounds.min`; a cell lists every segment within margin + its
//! half-diagonal of its centre, so every boundary crossing of `[cell centre, p]` and every segment
//! within margin of `p` is in the cell of `p`.
#![allow(clippy::too_many_arguments)]

use crate::asset_types::{Effect, RenderItem};
use crate::common::Box2;

#[derive(Debug, Clone, PartialEq)]
pub struct ShapeGrid {
    /// Artwork metres: the item bounds grown by margin on every side.
    pub bounds: Box2,
    /// The margin the grid was built with: distances are clamped to it.
    pub margin: f64,
    pub cell: f64,
    pub cols: usize,
    pub rows: usize,
    /// x0, y0, x1, y1 per segment, artwork metres relative to `bounds.min`.
    pub segs: Vec<f32>,
    pub seg_part: Vec<u16>,
    /// Per part: 0 evenodd, 1 nonzero.
    pub part_rule: Vec<u8>,
    /// `cols * rows + 1` offsets into `cell_segs` (CSR).
    pub cell_start: Vec<u32>,
    pub cell_segs: Vec<u32>,
    /// `cell_winding[cell * nParts + k]`: the winding number of part `k` at the cell centre.
    pub cell_winding: Vec<i32>,
}

const MAX_CELLS: usize = 65536;

/// V8's two-argument `Math.hypot`: max-scaled sqrt, in the same operation order.
fn hypot(a: f64, b: f64) -> f64 {
    let a = a.abs();
    let b = b.abs();
    if a.is_infinite() || b.is_infinite() {
        return f64::INFINITY;
    }
    let m = if a > b { a } else { b };
    if m.is_nan() {
        return f64::NAN;
    }
    if m == 0.0 {
        return 0.0;
    }
    let ia = a / m;
    let ib = b / m;
    (ia * ia + ib * ib).sqrt() * m
}

/// The centre coordinate of column or row `i`, relative to `bounds.min`.
fn centre(i: usize, cell: f64) -> f64 {
    (i as f64 + 0.5) * cell
}

fn clamp_index(i: f64, n: usize) -> usize {
    let v = i.min((n - 1) as f64).max(0.0);
    v as usize
}

fn cell_count(size: f64, cell: f64) -> usize {
    let c = (size / cell).ceil();
    if c < 1.0 { 1 } else { c as usize }
}

/// `cross(b - a, q - a)`: > 0 when `q` is left of the directed segment `a -> b`.
fn side(ax: f64, ay: f64, bx: f64, by: f64, qx: f64, qy: f64) -> f64 {
    (bx - ax) * (qy - ay) - (by - ay) * (qx - ax)
}

/// The parameter of the point of segment `a -> b` closest to `q`.
fn closest_t(qx: f64, qy: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let ex = bx - ax;
    let ey = by - ay;
    let ee = ex * ex + ey * ey;
    if ee > 0.0 {
        (((qx - ax) * ex + (qy - ay) * ey) / ee).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn seg_distance(qx: f64, qy: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let t = closest_t(qx, qy, ax, ay, bx, by);
    hypot(qx - (ax + (bx - ax) * t), qy - (ay + (by - ay) * t))
}

/// JavaScript `Math.sign`: `+0`/`-0` for a zero argument (so `||` treats it as falsy).
fn js_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

/// The signed crossing of the path `c -> p` with segment `a -> b`, both shifted by `(eps, eps^2)`
/// as in the ray cast: +1 when `p` ends on the left of `a -> b`, -1 on its right, 0 without one.
fn crossing(cx: f64, cy: f64, px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> i32 {
    let dx = px - cx;
    let dy = py - cy;
    let ex = bx - ax;
    let ey = by - ay;
    if (dx == 0.0 && dy == 0.0) || (ex == 0.0 && ey == 0.0) {
        return 0;
    }
    let tie_path = if dy != 0.0 { js_sign(dy) } else { -js_sign(dx) };
    let sa = {
        let v = js_sign(dx * (ay - cy) - dy * (ax - cx));
        if v == 0.0 { tie_path } else { v }
    };
    let sb = {
        let v = js_sign(dx * (by - cy) - dy * (bx - cx));
        if v == 0.0 { tie_path } else { v }
    };
    if sa == sb {
        return 0;
    }
    let tie_seg = if ey != 0.0 { -js_sign(ey) } else { js_sign(ex) };
    let sc = {
        let v = js_sign(side(ax, ay, bx, by, cx, cy));
        if v == 0.0 { tie_seg } else { v }
    };
    let sp = {
        let v = js_sign(side(ax, ay, bx, by, px, py));
        if v == 0.0 { tie_seg } else { v }
    };
    if sc == sp { 0 } else { sp as i32 }
}

/// Margin + half-diagonal, with a relative slack for rounding (an extra segment is harmless).
fn reach_of(margin: f64, cell: f64) -> f64 {
    (margin + cell * std::f64::consts::FRAC_1_SQRT_2) * (1.0 + 1e-9)
}

/// Calls `visit(cell, seg)` for every cell whose centre is within reach of a segment, segments in
/// increasing order; stops when visit returns false.
fn for_each_hit<F: FnMut(usize, usize) -> bool>(
    segs: &[f32],
    cell: f64,
    cols: usize,
    rows: usize,
    reach: f64,
    mut visit: F,
) {
    let slab = reach * (1.0 + 1e-6);
    for s in 0..segs.len() / 4 {
        let ax = segs[4 * s] as f64;
        let ay = segs[4 * s + 1] as f64;
        let bx = segs[4 * s + 2] as f64;
        let by = segs[4 * s + 3] as f64;
        let ey = by - ay;
        let j0 = clamp_index(((ay.min(by) - slab) / cell - 0.5).ceil() - 1.0, rows);
        let j1 = clamp_index(((ay.max(by) + slab) / cell - 0.5).floor() + 1.0, rows);
        for j in j0..=j1 {
            let cy = centre(j, cell);
            let mut t0 = 0.0;
            let mut t1 = 1.0;
            if ey == 0.0 {
                if (ay - cy).abs() > slab {
                    continue;
                }
            } else {
                let ta = (cy - slab - ay) / ey;
                let tb = (cy + slab - ay) / ey;
                t0 = ta.min(tb).max(0.0);
                t1 = ta.max(tb).min(1.0);
                if t0 > t1 {
                    continue;
                }
            }
            let xa = ax + (bx - ax) * t0;
            let xb = ax + (bx - ax) * t1;
            let i0 = clamp_index(((xa.min(xb) - slab) / cell - 0.5).ceil() - 1.0, cols);
            let i1 = clamp_index(((xa.max(xb) + slab) / cell - 0.5).floor() + 1.0, cols);
            for i in i0..=i1 {
                if seg_distance(centre(i, cell), cy, ax, ay, bx, by) <= reach
                    && !visit(j * cols + i, s)
                {
                    return;
                }
            }
        }
    }
}

/// The average number of segments per non-empty cell; Infinity once it is surely > 2 * target.
fn average_load(segs: &[f32], w: f64, h: f64, cell: f64, margin: f64, target: f64) -> f64 {
    let cols = cell_count(w, cell);
    let rows = cell_count(h, cell);
    let mut counts = vec![0u32; cols * rows];
    let limit = 2.0 * target * cols as f64 * rows as f64;
    let mut entries: f64 = 0.0;
    let mut non_empty: f64 = 0.0;
    for_each_hit(segs, cell, cols, rows, reach_of(margin, cell), |c, _| {
        if counts[c] == 0 {
            non_empty += 1.0;
        }
        counts[c] = counts[c].wrapping_add(1);
        entries += 1.0;
        entries <= limit
    });
    if entries > limit {
        f64::INFINITY
    } else {
        entries / non_empty.max(1.0)
    }
}

/// The smallest cell size with `cols * rows <= MAX_CELLS`.
fn min_cell(w: f64, h: f64, max_cells: usize) -> f64 {
    let mut cell = ((w * h) / max_cells as f64)
        .sqrt()
        .max(w / max_cells as f64)
        .max(h / max_cells as f64);
    while cell_count(w, cell) * cell_count(h, cell) > max_cells {
        cell *= 1.001;
    }
    cell
}

/// The cell size whose average load per non-empty cell is closest to target (log bisection).
fn choose_cell(segs: &[f32], w: f64, h: f64, margin: f64, target: f64, policy: GridPolicy) -> f64 {
    let big = w.max(h);
    if !(big > 0.0) || segs.is_empty() {
        return if big > 0.0 { big } else { 1.0 };
    }
    let mut lo = min_cell(w, h, policy.max_cells).max(policy.min_cell);
    let mut hi = big;
    let mut best = hi;
    let mut best_err = f64::INFINITY;
    let mut consider = |cell: f64| -> f64 {
        let a = average_load(segs, w, h, cell, margin, target);
        let err = (a / target).ln().abs();
        if err < best_err {
            best = cell;
            best_err = err;
        }
        a
    };
    if lo >= hi || consider(lo) >= target {
        return lo;
    }
    if consider(hi) <= target {
        return best;
    }
    for _ in 0..20 {
        let mid = (lo * hi).sqrt();
        if consider(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

/// Smallest row `j` in `[0, rows]` whose centre y is >= `y`.
fn first_row(y: f64, cell: f64, rows: usize) -> usize {
    let mut j = (y / cell - 0.5).ceil().min(rows as f64).max(0.0) as usize;
    while j > 0 && centre(j - 1, cell) >= y {
        j -= 1;
    }
    while j < rows && centre(j, cell) < y {
        j += 1;
    }
    j
}

/// The ray-cast winding of every part at every cell centre, over every segment of the part: per
/// row, each segment whose half-open y band holds the centre adds its sign to the columns on its
/// x-left (a binary search on the same `side()` test `shape_distance_cpu` uses).
fn centre_winding(
    segs: &[f32],
    seg_part: &[u16],
    n_parts: usize,
    cell: f64,
    cols: usize,
    rows: usize,
) -> Vec<i32> {
    let mut diff = vec![0i32; n_parts * rows * (cols + 1)];
    for s in 0..seg_part.len() {
        let ax = segs[4 * s] as f64;
        let ay = segs[4 * s + 1] as f64;
        let bx = segs[4 * s + 2] as f64;
        let by = segs[4 * s + 3] as f64;
        if ay == by {
            continue;
        }
        let up = ay < by;
        let sign: i32 = if up { 1 } else { -1 };
        let start = first_row(if up { ay } else { by }, cell, rows);
        let end = first_row(if up { by } else { ay }, cell, rows);
        for j in start..end {
            let cy = centre(j, cell);
            let mut lo = 0usize;
            let mut hi = cols;
            while lo < hi {
                let m = (lo + hi) >> 1;
                let sd = side(ax, ay, bx, by, centre(m, cell), cy);
                if if up { sd > 0.0 } else { sd < 0.0 } {
                    lo = m + 1;
                } else {
                    hi = m;
                }
            }
            let row = (seg_part[s] as usize * rows + j) * (cols + 1);
            diff[row] = diff[row].wrapping_add(sign);
            diff[row + lo] = diff[row + lo].wrapping_sub(sign);
        }
    }
    let mut out = vec![0i32; cols * rows * n_parts];
    for k in 0..n_parts {
        for j in 0..rows {
            let row = (k * rows + j) * (cols + 1);
            let mut acc: i32 = 0;
            for i in 0..cols {
                acc = acc.wrapping_add(diff[row + i]);
                out[(j * cols + i) * n_parts + k] = acc;
            }
        }
    }
    out
}

/// The shape grid of an item: every loop edge (closing edge included) of every part.
pub fn build_shape_grid(item: &RenderItem, margin: f64, target_segs_per_cell: f64) -> ShapeGrid {
    build_shape_grid_with(item, margin, target_segs_per_cell, GridPolicy::EXACT_PARITY)
}

/// How finely a grid may be cut. The distance a grid answers is exact for any cell size (a cell lists every
/// segment within `margin` plus its half-diagonal), so the policy only trades GPU memory against segments per cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridPolicy {
    /// Upper bound of `cols * rows`.
    pub max_cells: usize,
    /// Lower bound of the cell size, in art units. Below about the margin a finer grid cannot shrink the cell lists any
    /// more (every segment within the margin is in every nearby cell), it only multiplies them.
    pub min_cell: f64,
}

impl GridPolicy {
    /// uaa's TypeScript behaviour (65536 cells, no floor): kept for the parity tests.
    pub const EXACT_PARITY: GridPolicy = GridPolicy {
        max_cells: MAX_CELLS,
        min_cell: 0.0,
    };

    /// The bounded policy of the game path: at most 4096 cells and cells no finer than the item's margin.
    pub fn bounded(margin: f64) -> GridPolicy {
        GridPolicy {
            max_cells: 4096,
            min_cell: margin,
        }
    }
}

/// [`build_shape_grid`] with an explicit [`GridPolicy`].
pub fn build_shape_grid_with(
    item: &RenderItem,
    margin: f64,
    target_segs_per_cell: f64,
    policy: GridPolicy,
) -> ShapeGrid {
    let bounds = Box2 {
        min: [item.bounds.min[0] - margin, item.bounds.min[1] - margin],
        max: [item.bounds.max[0] + margin, item.bounds.max[1] + margin],
    };
    let n_parts = item.parts.len();
    let mut n_seg = 0usize;
    for part in &item.parts {
        for l in &part.loops {
            if l.len() >= 4 {
                n_seg += l.len() >> 1;
            }
        }
    }
    let mut segs = vec![0f32; n_seg * 4];
    let mut seg_part = vec![0u16; n_seg];
    let mut part_rule = vec![0u8; n_parts];
    let mut s = 0usize;
    for (k, part) in item.parts.iter().enumerate() {
        part_rule[k] = u8::from(part.rule == crate::asset_types::FillRule::NonZero);
        for l in &part.loops {
            let n = l.len() >> 1;
            if n < 2 {
                continue;
            }
            for i in 0..n {
                let e = (i + 1) % n;
                segs[4 * s] = (l[2 * i] - bounds.min[0]) as f32;
                segs[4 * s + 1] = (l[2 * i + 1] - bounds.min[1]) as f32;
                segs[4 * s + 2] = (l[2 * e] - bounds.min[0]) as f32;
                segs[4 * s + 3] = (l[2 * e + 1] - bounds.min[1]) as f32;
                seg_part[s] = k as u16;
                s += 1;
            }
        }
    }
    let w = bounds.max[0] - bounds.min[0];
    let h = bounds.max[1] - bounds.min[1];
    let cell = choose_cell(&segs, w, h, margin, target_segs_per_cell, policy);
    let cols = cell_count(w, cell);
    let rows = cell_count(h, cell);
    let reach = reach_of(margin, cell);
    let mut cell_start = vec![0u32; cols * rows + 1];
    for_each_hit(&segs, cell, cols, rows, reach, |c, _| {
        cell_start[c + 1] = cell_start[c + 1].wrapping_add(1);
        true
    });
    for c in 0..cols * rows {
        cell_start[c + 1] = cell_start[c + 1].wrapping_add(cell_start[c]);
    }
    let mut cell_segs = vec![0u32; cell_start[cols * rows] as usize];
    let mut fill = cell_start[..cols * rows].to_vec();
    for_each_hit(&segs, cell, cols, rows, reach, |c, seg| {
        cell_segs[fill[c] as usize] = seg as u32;
        fill[c] = fill[c].wrapping_add(1);
        true
    });
    let cell_winding = centre_winding(&segs, &seg_part, n_parts, cell, cols, rows);
    ShapeGrid {
        bounds,
        margin,
        cell,
        cols,
        rows,
        segs,
        seg_part,
        part_rule,
        cell_start,
        cell_segs,
        cell_winding,
    }
}

/// Result of [`shape_distance_cpu`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapeDistance {
    pub d: f64,
    pub n: [f64; 2],
    pub inside: bool,
}

/// Signed distance (metres, < 0 inside, clamped to +/- margin) at `p` (artwork metres), the
/// outward unit normal from the closest point (`[0, 1]` when undefined) and the inside flag, from
/// the cell of `p` alone: the algorithm the WGSL implements.
pub fn shape_distance_cpu(g: &ShapeGrid, p: [f64; 2]) -> ShapeDistance {
    let px = p[0] - g.bounds.min[0];
    let py = p[1] - g.bounds.min[1];
    let i = clamp_index((px / g.cell).floor(), g.cols);
    let j = clamp_index((py / g.cell).floor(), g.rows);
    let c = j * g.cols + i;
    let cx = centre(i, g.cell);
    let cy = centre(j, g.cell);
    let n_parts = g.part_rule.len();
    let mut wind = vec![0i32; n_parts];
    let mut best = vec![f64::INFINITY; n_parts];
    let mut qs = vec![0f64; 2 * n_parts];
    for e in g.cell_start[c] as usize..g.cell_start[c + 1] as usize {
        let s = g.cell_segs[e] as usize;
        let k = g.seg_part[s] as usize;
        let ax = g.segs[4 * s] as f64;
        let ay = g.segs[4 * s + 1] as f64;
        let bx = g.segs[4 * s + 2] as f64;
        let by = g.segs[4 * s + 3] as f64;
        wind[k] = wind[k].wrapping_add(crossing(cx, cy, px, py, ax, ay, bx, by));
        let t = closest_t(px, py, ax, ay, bx, by);
        let qx = ax + (bx - ax) * t;
        let qy = ay + (by - ay) * t;
        let dist = hypot(px - qx, py - qy);
        if dist < best[k] {
            best[k] = dist;
            qs[2 * k] = qx;
            qs[2 * k + 1] = qy;
        }
    }
    let mut d = f64::INFINITY;
    let mut n = [0.0f64, 1.0];
    let mut inside = false;
    for k in 0..n_parts {
        let w = g.cell_winding[c * n_parts + k] as i64 + wind[k] as i64;
        let ins = if g.part_rule[k] == 1 {
            w != 0
        } else {
            (w & 1) != 0
        };
        let dist = best[k].min(g.margin);
        let dk = if ins { -dist } else { dist };
        inside |= ins;
        if dk < d {
            d = dk;
            let vx = px - qs[2 * k];
            let vy = py - qs[2 * k + 1];
            let len = hypot(vx, vy);
            n = if best[k] < f64::INFINITY && len > 0.0 {
                if ins {
                    [-vx / len, -vy / len]
                } else {
                    [vx / len, vy / len]
                }
            } else {
                [0.0, 1.0]
            };
        }
    }
    ShapeDistance {
        d: if n_parts == 0 { g.margin } else { d },
        n,
        inside,
    }
}

/// S5 reach (culling and bounds), in drawing metres.
pub fn effect_reach(e: &Effect) -> f64 {
    match e {
        Effect::DropShadow {
            offset,
            blur,
            spread,
            color: _,
            opacity: _,
        } => hypot(offset[0], offset[1]) + spread.max(0.0) + blur / 2.0,
        Effect::Glow {
            radius,
            color: _,
            opacity: _,
        } => *radius,
        Effect::Outline {
            width,
            color: _,
            opacity: _,
        } => *width,
        _ => 0.0,
    }
}
