//! Full-sphere octahedral view grid (+Y is the pole at the centre of the square, -Y the four
//! corners). `grid` points per side including the border; border points that fold onto the
//! same direction share one view, so both sides of every fold sample identical data.
//!
//! The lookup is the CPU twin of `raa_imp_lookup` in `pass_impostor.wgsl`.

/// Smallest and largest number of grid points per side.
pub const GRID_MIN: u32 = 4;
pub const GRID_MAX: u32 = 16;

fn sign(v: f32) -> f32 {
    if v < 0.0 { -1.0 } else { 1.0 }
}

pub(crate) fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = dot(v, v).sqrt();
    if l > 0.0 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

pub(crate) fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The unit direction of `p` in `[-1, 1]^2`.
pub fn oct_decode(p: [f32; 2]) -> [f32; 3] {
    let (u, v) = (p[0], p[1]);
    let y = 1.0 - u.abs() - v.abs();
    if y < 0.0 {
        normalize([(1.0 - v.abs()) * sign(u), y, (1.0 - u.abs()) * sign(v)])
    } else {
        normalize([u, y, v])
    }
}

/// The `[-1, 1]^2` point of the non-zero direction `d`.
pub fn oct_encode(d: [f32; 3]) -> [f32; 2] {
    let s = (d[0].abs() + d[1].abs() + d[2].abs()).max(1e-20);
    let p = [d[0] / s, d[1] / s, d[2] / s];
    if p[1] < 0.0 {
        [
            (1.0 - p[2].abs()) * sign(p[0]),
            (1.0 - p[0].abs()) * sign(p[2]),
        ]
    } else {
        [p[0], p[2]]
    }
}

/// The canonical grid vertex of `(i, j)`: itself, or the representative of its fold twin.
pub fn canonical_vertex(grid: u32, i: u32, j: u32) -> (u32, u32) {
    let last = grid - 1;
    let edge_i = i == 0 || i == last;
    let edge_j = j == 0 || j == last;
    match (edge_i, edge_j) {
        (true, true) => (0, 0),
        (true, false) => (i, j.min(last - j)),
        (false, true) => (i.min(last - i), j),
        (false, false) => (i, j),
    }
}

/// The deterministic view set of a grid.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewGrid {
    pub grid: u32,
    /// `grid * grid` entries (row `j`, column `i`): the unique view of each grid vertex.
    pub map: Vec<u32>,
    /// Direction (centre towards camera) of each unique view, in row-major first use.
    pub directions: Vec<[f32; 3]>,
}

impl ViewGrid {
    /// `None` outside `GRID_MIN..=GRID_MAX`.
    pub fn new(grid: u32) -> Option<ViewGrid> {
        if !(GRID_MIN..=GRID_MAX).contains(&grid) {
            return None;
        }
        let mut ids = vec![u32::MAX; (grid * grid) as usize];
        let mut map = Vec::with_capacity(ids.len());
        let mut directions = Vec::new();
        for j in 0..grid {
            for i in 0..grid {
                let (ci, cj) = canonical_vertex(grid, i, j);
                let key = (cj * grid + ci) as usize;
                if ids[key] == u32::MAX {
                    ids[key] = directions.len() as u32;
                    directions.push(oct_decode(vertex_point(grid, ci, cj)));
                }
                map.push(ids[key]);
            }
        }
        Some(ViewGrid {
            grid,
            map,
            directions,
        })
    }

    pub fn triangle_count(&self) -> u32 {
        triangle_count(self.grid)
    }

    /// The grid vertices of triangle `t`.
    pub fn triangle_vertices(&self, t: u32) -> [(u32, u32); 3] {
        let cells = self.grid - 1;
        let (ci, cj, half) = ((t / 2) % cells, (t / 2) / cells, t % 2);
        let (a, b, c, d) = ((ci, cj), (ci + 1, cj), (ci, cj + 1), (ci + 1, cj + 1));
        match (anti_diagonal(self.grid, ci, cj), half) {
            (true, 0) => [a, b, c],
            (true, _) => [d, c, b],
            (false, 0) => [a, b, d],
            (false, _) => [a, d, c],
        }
    }

    pub fn triangle_views(&self, t: u32) -> [u32; 3] {
        self.triangle_vertices(t)
            .map(|(i, j)| self.map[(j * self.grid + i) as usize])
    }

    /// The triangle, its three unique views and their barycentric weights for `d`.
    pub fn lookup(&self, d: [f32; 3]) -> ViewBlend {
        let cells = self.grid - 1;
        let p = oct_encode(d);
        let g = p.map(|v| ((v * 0.5 + 0.5) * cells as f32).clamp(0.0, cells as f32));
        let c = g.map(|v| (v.floor() as u32).min(cells - 1));
        let f = [g[0] - c[0] as f32, g[1] - c[1] as f32];
        let (half, w) = if anti_diagonal(self.grid, c[0], c[1]) {
            if f[0] + f[1] <= 1.0 {
                (0, [1.0 - f[0] - f[1], f[0], f[1]])
            } else {
                (1, [f[0] + f[1] - 1.0, 1.0 - f[0], 1.0 - f[1]])
            }
        } else if f[0] >= f[1] {
            (0, [1.0 - f[0], f[0] - f[1], f[1]])
        } else {
            (1, [1.0 - f[1], f[0], f[1] - f[0]])
        };
        let triangle = (c[1] * cells + c[0]) * 2 + half;
        let weights = w.map(|v| v.max(0.0));
        let sum = weights[0] + weights[1] + weights[2];
        ViewBlend {
            triangle,
            views: self.triangle_views(triangle),
            weights: weights.map(|v| v / sum),
        }
    }
}

/// The result of [`ViewGrid::lookup`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ViewBlend {
    pub triangle: u32,
    pub views: [u32; 3],
    pub weights: [f32; 3],
}

pub fn triangle_count(grid: u32) -> u32 {
    (grid - 1) * (grid - 1) * 2
}

pub(crate) fn vertex_point(grid: u32, i: u32, j: u32) -> [f32; 2] {
    let last = (grid - 1) as f32;
    [i as f32 / last * 2.0 - 1.0, j as f32 / last * 2.0 - 1.0]
}

/// Cells in the quadrants with `u * v > 0` split along the anti-diagonal, parallel to the
/// octahedron edge `|u| + |v| = 1`, the others along the main diagonal.
fn anti_diagonal(grid: u32, ci: u32, cj: u32) -> bool {
    let centre = |c: u32| i64::from(2 * c + 1) - i64::from(grid - 1);
    centre(ci) * centre(cj) > 0
}

/// The right and up axes of the view looking along `-v` (`v` unit, centre towards camera).
pub fn view_basis(v: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let reference = if v[1].abs() > 0.999 {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    plane_basis(reference, v)
}

/// `right = reference x d`, `up = d x right`.
pub(crate) fn plane_basis(reference: [f32; 3], d: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let right = normalize(cross(reference, d));
    (right, cross(d, right))
}
