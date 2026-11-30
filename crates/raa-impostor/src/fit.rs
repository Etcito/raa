//! Conservative two-triangle fits: a convex quad that contains a convex polygon.

pub type Point = [f32; 2];
/// Counter-clockwise convex corners; the two triangles are (0, 1, 2) and (0, 2, 3).
pub type Quad = [Point; 4];

fn cross2(o: Point, a: Point, b: Point) -> f64 {
    let (ax, ay) = (f64::from(a[0] - o[0]), f64::from(a[1] - o[1]));
    let (bx, by) = (f64::from(b[0] - o[0]), f64::from(b[1] - o[1]));
    ax * by - ay * bx
}

/// Monotone chain hull, counter-clockwise, without collinear points.
pub fn convex_hull(points: &mut Vec<Point>) -> Vec<Point> {
    points.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
    points.dedup();
    if points.len() < 3 {
        return points.clone();
    }
    let mut hull: Vec<Point> = Vec::with_capacity(points.len() + 1);
    for pass in 0..2 {
        let start = hull.len();
        let mut push = |p: Point| {
            while hull.len() >= start + 2
                && cross2(hull[hull.len() - 2], hull[hull.len() - 1], p) <= 0.0
            {
                hull.pop();
            }
            hull.push(p);
        };
        if pass == 0 {
            points.iter().copied().for_each(&mut push);
        } else {
            points.iter().rev().copied().for_each(&mut push);
        }
        hull.pop();
    }
    hull
}

pub fn area(polygon: &[Point]) -> f64 {
    let mut twice = 0.0;
    for i in 0..polygon.len() {
        let (a, b) = (polygon[i], polygon[(i + 1) % polygon.len()]);
        twice += f64::from(a[0]) * f64::from(b[1]) - f64::from(b[0]) * f64::from(a[1]);
    }
    twice * 0.5
}

fn bounds_quad(points: &[Point]) -> Quad {
    let mut lo = [f32::INFINITY; 2];
    let mut hi = [f32::NEG_INFINITY; 2];
    for p in points {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    [lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]]
}

/// A convex quad containing the counter-clockwise convex `hull`: edges are removed greedily
/// (extending their neighbours) by least added area; the bounding box wins when smaller.
/// A triangle gets the midpoint of its longest edge as fourth corner.
pub fn enclosing_quad(hull: &[Point]) -> Quad {
    if hull.len() < 3 {
        return if hull.is_empty() {
            [[0.0; 2]; 4]
        } else {
            bounds_quad(hull)
        };
    }
    let fallback = bounds_quad(hull);
    let mut poly = hull.to_vec();
    while poly.len() > 4 {
        let n = poly.len();
        let mut best: Option<(f64, usize, Point)> = None;
        for i in 0..n {
            let (a, b) = (poly[(i + n - 1) % n], poly[i]);
            let (c, d) = (poly[(i + 1) % n], poly[(i + 2) % n]);
            let r = [f64::from(b[0] - a[0]), f64::from(b[1] - a[1])];
            let s = [f64::from(c[0] - d[0]), f64::from(c[1] - d[1])];
            let denom = r[0] * s[1] - r[1] * s[0];
            if denom.abs() < 1e-9 {
                continue;
            }
            let q = [f64::from(d[0] - a[0]), f64::from(d[1] - a[1])];
            let t = (q[0] * s[1] - q[1] * s[0]) / denom;
            let u = (q[0] * r[1] - q[1] * r[0]) / denom;
            // The extensions must meet beyond b (from a) and beyond c (from d).
            if t < 1.0 || u < 1.0 {
                continue;
            }
            let x = [
                (f64::from(a[0]) + t * r[0]) as f32,
                (f64::from(a[1]) + t * r[1]) as f32,
            ];
            let added = cross2(b, x, c).abs() * 0.5;
            if best.is_none_or(|(area, ..)| added < area) {
                best = Some((added, i, x));
            }
        }
        let Some((_, i, x)) = best else {
            return fallback;
        };
        poly[i] = x;
        poly.remove((i + 1) % n);
    }
    if poly.len() == 3 {
        let length = |i: usize| {
            let (a, b) = (poly[i], poly[(i + 1) % 3]);
            (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
        };
        let longest = (0..3).fold(0, |best, i| if length(i) > length(best) { i } else { best });
        let (a, b) = (poly[longest], poly[(longest + 1) % 3]);
        poly.insert(longest + 1, [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5]);
    }
    if area(&poly) <= area(&fallback) {
        [poly[0], poly[1], poly[2], poly[3]]
    } else {
        fallback
    }
}

/// The inward-test lines of a counter-clockwise quad: `p` is inside when
/// `n . p <= d` for all four `[nx, ny, d]` (unit `n`). Degenerate quads reject every point.
pub fn half_planes(quad: &Quad) -> [[f32; 3]; 4] {
    if area(quad) <= 0.0 {
        return [[0.0, 0.0, -1.0]; 4];
    }
    std::array::from_fn(|i| {
        let (a, b) = (quad[i], quad[(i + 1) % 4]);
        let e = [b[0] - a[0], b[1] - a[1]];
        let l = (e[0] * e[0] + e[1] * e[1]).sqrt();
        if l <= 1e-6 {
            return [0.0, 0.0, 1.0];
        }
        let n = [e[1] / l, -e[0] / l];
        [n[0], n[1], n[0] * a[0] + n[1] * a[1]]
    })
}

/// Whether `p` is inside `quad` with `slack` units of tolerance.
pub fn contains(quad: &Quad, p: Point, slack: f32) -> bool {
    half_planes(quad)
        .iter()
        .all(|h| h[0] * p[0] + h[1] * p[1] <= h[2] + slack)
}
