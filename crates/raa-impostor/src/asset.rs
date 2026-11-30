//! The CPU representation of a completed bake: silhouette fits, cropped view texels, mips,
//! the persisted byte form and the GPU table records.

use crate::fit::{self, Point, Quad};
use crate::grid::{self, ViewGrid};
use crate::pack::{self, ATLAS_BLOCK, Placement, Shape};
use crate::{Error, bake_failed, invalid};

/// Atlas channels, in order: sRGB albedo + coverage; object normal + roughness; depth
/// (high, low byte), metallic, AO; emissive / `emissive_scale`.
pub const CHANNELS: usize = 4;
/// Depth slack of the triangle fits per radius (quantisation and between-texel surface).
const FIT_DEPTH_SLACK: f32 = 0.02;
/// Resident bytes of one atlas block over all channels and mips.
pub const BLOCK_BYTES: u64 = (16 + 4 + 1) * 4 * CHANNELS as u64;
/// Directions of the k-DOP behind each triangle fit.
const SUPPORT_AXES: usize = 16;
/// Subdivisions of each grid triangle sampled by its fit.
const FIT_STEPS: u32 = 8;
const MAGIC: &[u8; 8] = b"RAAOIMP1";
/// `vec4<f32>` records per view and per triangle in the GPU table.
pub const VIEW_RECORDS: usize = 6;
pub const TRIANGLE_RECORDS: usize = 3;

/// The orthographic capture of view direction `v` around the bounding sphere: eye, up,
/// near, far and the side of the square frame. Target is `center`. Depth 0..1 over
/// `near..far` is linear: a point `h` above the centre plane has depth `(1 - h / radius) / 2`.
#[derive(Copy, Clone, Debug)]
pub struct Capture {
    pub eye: [f32; 3],
    pub up: [f32; 3],
    pub near: f32,
    pub far: f32,
    pub side: f32,
}

pub fn capture(center: [f32; 3], radius: f32, v: [f32; 3]) -> Capture {
    Capture {
        eye: std::array::from_fn(|i| center[i] + v[i] * 2.0 * radius),
        up: grid::view_basis(v).1,
        near: radius,
        far: 3.0 * radius,
        side: 2.0 * radius,
    }
}

/// One read-back view, `resolution^2` texels, rows top first.
#[derive(Copy, Clone)]
pub struct RawView<'a> {
    /// sRGB-encoded base colour, coverage.
    pub albedo: &'a [u8],
    /// Object normal `n * 0.5 + 0.5`, roughness.
    pub normal: &'a [u8],
    /// Depth high byte, depth low byte, metallic, AO.
    pub surface: &'a [u8],
    /// Linear emissive RGB per texel.
    pub emissive: &'a [[f32; 3]],
}

/// One view cropped to its footprint's block rectangle.
#[derive(Clone, Debug, PartialEq)]
pub struct ViewData {
    /// The two-triangle silhouette fit in tile texels.
    pub quad: Quad,
    /// Block position of the crop in tile block coordinates.
    pub origin: [i32; 2],
    /// The reserved blocks of the crop; empty (no rows) for an invisible view.
    pub shape: Shape,
    /// `width * 4` x `height * 4` RGBA8 texels per channel.
    pub texels: [Vec<u8>; CHANNELS],
    /// Covered source texels.
    pub covered: u32,
}

impl ViewData {
    fn size(&self) -> [usize; 2] {
        [
            (self.shape.width * ATLAS_BLOCK) as usize,
            (self.shape.height() * ATLAS_BLOCK) as usize,
        ]
    }
}

/// The conservative screen profile of one grid triangle.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TriangleData {
    /// Reference up axis of the billboard basis inside this triangle.
    pub up: [f32; 3],
    /// Corners in object units on the plane through the centre.
    pub quad: Quad,
}

/// A completed bake.
#[derive(Clone, Debug, PartialEq)]
pub struct ImpostorData {
    pub grid: u32,
    pub resolution: u32,
    /// Bounding sphere in the object frame; every view spans `[-radius, radius]^2`.
    pub center: [f32; 3],
    pub radius: f32,
    pub emissive_scale: f32,
    pub views: Vec<ViewData>,
    pub triangles: Vec<TriangleData>,
}

/// A box `[min, max]` in a view's (right, up, towards-camera) frame.
#[derive(Copy, Clone)]
struct Surfels {
    min: [f32; 3],
    max: [f32; 3],
}

impl Surfels {
    /// The largest `p . a` over the box, `a` given in the view frame.
    fn support(&self, a: [f32; 3]) -> f32 {
        (0..3)
            .map(|k| (a[k] * self.min[k]).max(a[k] * self.max[k]))
            .sum()
    }
}

struct Pending {
    view: ViewData,
    emissive: Vec<[f32; 3]>,
    surfels: Vec<Surfels>,
}

/// Collects read-back views one at a time and finishes the asset.
pub struct BakeBuilder {
    grid: ViewGrid,
    resolution: u32,
    radius: f32,
    views: Vec<Option<Pending>>,
}

impl BakeBuilder {
    pub fn new(grid: ViewGrid, resolution: u32, radius: f32) -> Self {
        let views = grid.directions.iter().map(|_| None).collect();
        BakeBuilder {
            grid,
            resolution,
            radius,
            views,
        }
    }

    pub fn add_view(&mut self, index: usize, raw: RawView<'_>) -> Result<(), Error> {
        let res = self.resolution as usize;
        let want = res * res;
        if index >= self.views.len()
            || raw.albedo.len() != want * 4
            || raw.normal.len() != want * 4
            || raw.surface.len() != want * 4
            || raw.emissive.len() != want
        {
            return Err(bake_failed("a read-back view has the wrong size"));
        }
        let covered_at = |x: usize, y: usize| raw.albedo[(y * res + x) * 4 + 3] != 0;
        let mut corners: Vec<Point> = Vec::new();
        let mut covered = 0u32;
        for y in 0..res {
            let mut run: Option<(usize, usize)> = None;
            for x in 0..res {
                if covered_at(x, y) {
                    covered += 1;
                    run = Some(run.map_or((x, x + 1), |(a, _)| (a, x + 1)));
                }
            }
            if let Some((a, b)) = run {
                for x in [a, b] {
                    for edge in [y, y + 1] {
                        corners.push([x as f32, edge as f32]);
                    }
                }
            }
        }
        let quad = fit::enclosing_quad(&fit::convex_hull(&mut corners));
        let (origin, shape) = pack::footprint(&quad, self.resolution).unwrap_or((
            [0, 0],
            Shape {
                width: 0,
                rows: Vec::new(),
            },
        ));
        let mut view = ViewData {
            quad,
            origin,
            shape,
            texels: Default::default(),
            covered,
        };
        let [w, h] = view.size();
        view.texels = std::array::from_fn(|_| vec![0; w * h * 4]);
        let mut emissive = vec![[0.0f32; 3]; w * h];
        let base = origin.map(|o| i64::from(o) * i64::from(ATLAS_BLOCK));
        let mut filled = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = (x as i64 + base[0], y as i64 + base[1]);
                if sx < 0 || sy < 0 || sx >= res as i64 || sy >= res as i64 {
                    continue;
                }
                let s = sy as usize * res + sx as usize;
                if raw.albedo[s * 4 + 3] == 0 {
                    continue;
                }
                let d = y * w + x;
                filled[d] = true;
                for (channel, source) in [raw.albedo, raw.normal, raw.surface].iter().enumerate() {
                    view.texels[channel][d * 4..d * 4 + 4]
                        .copy_from_slice(&source[s * 4..s * 4 + 4]);
                }
                emissive[d] = raw.emissive[s].map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
            }
        }
        // Edge padding: uncovered texels take their nearest covered texel (coverage stays 0).
        let nearest = nearest_filled(&filled, w, h);
        for (d, source) in nearest.iter().enumerate() {
            let Some(s) = *source else { continue };
            if s == d {
                continue;
            }
            for channel in 0..3 {
                let value: [u8; 4] = view.texels[channel][s * 4..s * 4 + 4]
                    .try_into()
                    .expect("four bytes");
                view.texels[channel][d * 4..d * 4 + 4].copy_from_slice(&value);
            }
            view.texels[0][d * 4 + 3] = 0;
            emissive[d] = emissive[s];
        }
        let surfels = surfels(&raw, res, self.radius);
        self.views[index] = Some(Pending {
            view,
            emissive,
            surfels,
        });
        Ok(())
    }

    pub fn finish(self, center: [f32; 3]) -> Result<ImpostorData, Error> {
        let mut pending = Vec::with_capacity(self.views.len());
        for view in self.views {
            pending.push(view.ok_or_else(|| bake_failed("a view was not read back"))?);
        }
        if pending.iter().all(|p| p.view.covered == 0) {
            return Err(bake_failed(
                "no view covers any texel: the source draws nothing opaque",
            ));
        }
        let triangles = (0..self.grid.triangle_count())
            .map(|t| fit_triangle(&self.grid, t, &pending, self.radius))
            .collect();
        let emissive_scale = pending
            .iter()
            .flat_map(|p| p.emissive.iter().flatten())
            .fold(0.0f32, |a, &b| a.max(b));
        let views = pending
            .into_iter()
            .map(|mut p| {
                for (d, e) in p.emissive.iter().enumerate() {
                    let q = e.map(|v| {
                        if emissive_scale > 0.0 {
                            (v / emissive_scale * 255.0).round() as u8
                        } else {
                            0
                        }
                    });
                    p.view.texels[3][d * 4..d * 4 + 4].copy_from_slice(&[q[0], q[1], q[2], 255]);
                }
                p.view
            })
            .collect();
        Ok(ImpostorData {
            grid: self.grid.grid,
            resolution: self.resolution,
            center,
            radius: self.radius,
            emissive_scale,
            views,
            triangles,
        })
    }
}

/// For every texel, the index of a nearest (4-connected) filled texel.
fn nearest_filled(filled: &[bool], w: usize, h: usize) -> Vec<Option<usize>> {
    let mut nearest: Vec<Option<usize>> = filled
        .iter()
        .enumerate()
        .map(|(i, &f)| f.then_some(i))
        .collect();
    let mut queue: Vec<usize> = (0..filled.len()).filter(|&i| filled[i]).collect();
    let mut head = 0;
    while head < queue.len() {
        let i = queue[head];
        head += 1;
        let (x, y) = (i % w, i / w);
        let neighbours = [
            (x > 0).then(|| i - 1),
            (x + 1 < w).then(|| i + 1),
            (y > 0).then(|| i - w),
            (y + 1 < h).then(|| i + w),
        ];
        for n in neighbours.into_iter().flatten() {
            if nearest[n].is_none() {
                nearest[n] = nearest[i];
                queue.push(n);
            }
        }
    }
    nearest
}

/// Boxes around the captured surface of one view. They bound the true silhouette, not
/// parallax approximation error or coarse-mip blur, which the two triangles clip.
fn surfels(raw: &RawView<'_>, res: usize, radius: f32) -> Vec<Surfels> {
    let cell = (res / 48).max(1);
    // The surface between texel centres: bilinear reach around the covered texels.
    let pad = 1.0;
    let tolerance = radius * FIT_DEPTH_SLACK;
    let unit = |texel: f32| (texel / res as f32 * 2.0 - 1.0) * radius;
    let mut out = Vec::new();
    for cy in 0..res.div_ceil(cell) {
        for cx in 0..res.div_ceil(cell) {
            let mut lo = [usize::MAX; 2];
            let mut hi = [0usize; 2];
            let mut depth = [u32::MAX, 0u32];
            for y in cy * cell..((cy + 1) * cell).min(res) {
                for x in cx * cell..((cx + 1) * cell).min(res) {
                    let i = (y * res + x) * 4;
                    if raw.albedo[i + 3] == 0 {
                        continue;
                    }
                    lo = [lo[0].min(x), lo[1].min(y)];
                    hi = [hi[0].max(x + 1), hi[1].max(y + 1)];
                    let z = u32::from(raw.surface[i]) * 256 + u32::from(raw.surface[i + 1]);
                    depth = [depth[0].min(z), depth[1].max(z)];
                }
            }
            if lo[0] == usize::MAX {
                continue;
            }
            let height = |z: u32| radius * (1.0 - 2.0 * z as f32 / 65535.0);
            out.push(Surfels {
                min: [
                    unit(lo[0] as f32 - pad),
                    -unit(hi[1] as f32 + pad),
                    height(depth[1]) - tolerance,
                ],
                max: [
                    unit(hi[0] as f32 + pad),
                    -unit(lo[1] as f32 - pad),
                    height(depth[0]) + tolerance,
                ],
            });
        }
    }
    out
}

/// The union silhouette of the triangle's three views, seen from every direction of the
/// triangle, as one quad on the billboard plane. Contains the projected centre.
fn fit_triangle(grid: &ViewGrid, t: u32, views: &[Pending], radius: f32) -> TriangleData {
    let corners = grid
        .triangle_vertices(t)
        .map(|(i, j)| grid::vertex_point(grid.grid, i, j));
    let ids = grid.triangle_views(t);
    let bases = ids.map(|id| {
        let v = grid.directions[id as usize];
        let (right, up) = grid::view_basis(v);
        [right, up, v]
    });
    let direction = |a: u32, b: u32| {
        let (wa, wb) = (a as f32 / FIT_STEPS as f32, b as f32 / FIT_STEPS as f32);
        let p = std::array::from_fn(|k| {
            corners[0][k] * (1.0 - wa - wb) + corners[1][k] * wa + corners[2][k] * wb
        });
        grid::oct_decode(p)
    };
    let centre = grid::oct_decode(std::array::from_fn(|k| {
        (corners[0][k] + corners[1][k] + corners[2][k]) / 3.0
    }));
    let up = grid::view_basis(centre).1;
    let angle: [(f32, f32); SUPPORT_AXES] = std::array::from_fn(|k| {
        let a = k as f32 / SUPPORT_AXES as f32 * std::f32::consts::TAU;
        (a.cos(), a.sin())
    });
    let mut support = [0.0f32; SUPPORT_AXES];
    let mut axes = std::collections::HashMap::new();
    for a in 0..=FIT_STEPS {
        for b in 0..=FIT_STEPS - a {
            let (right, over) = grid::plane_basis(up, direction(a, b));
            let sample: [[f32; 3]; SUPPORT_AXES] = std::array::from_fn(|k| {
                let (c, s) = angle[k];
                std::array::from_fn(|i| right[i] * c + over[i] * s)
            });
            for (k, axis) in sample.iter().enumerate() {
                for (view, basis) in ids.iter().zip(&bases) {
                    let local = basis.map(|e| grid::dot(*axis, e));
                    for s in &views[*view as usize].surfels {
                        support[k] = support[k].max(s.support(local));
                    }
                }
            }
            axes.insert((a, b), sample);
        }
    }
    // Directions between samples: the support moves by at most |p| per unit of axis change.
    let mut spread = 0.0f32;
    for (&(a, b), sample) in &axes {
        for (na, nb) in [
            (a + 1, Some(b)),
            (a, Some(b + 1)),
            (a + 1, b.checked_sub(1)),
        ]
        .into_iter()
        .filter_map(|(a, b)| b.map(|b| (a, b)))
        {
            if let Some(other) = axes.get(&(na, nb)) {
                for (x, y) in sample.iter().zip(other) {
                    let d: [f32; 3] = std::array::from_fn(|i| x[i] - y[i]);
                    spread = spread.max(grid::dot(d, d).sqrt());
                }
            }
        }
    }
    if ids.iter().all(|&id| views[id as usize].surfels.is_empty()) {
        return TriangleData {
            up,
            quad: [[0.0; 2]; 4],
        };
    }
    let margin = spread * radius * 0.6;
    let support = support.map(|h| h + margin);
    let mut polygon: Vec<Point> = (0..SUPPORT_AXES)
        .map(|k| {
            let n = (k + 1) % SUPPORT_AXES;
            let ((a, b), (c, d)) = (angle[k], angle[n]);
            let det = a * d - b * c;
            [
                (support[k] * d - b * support[n]) / det,
                (a * support[n] - support[k] * c) / det,
            ]
        })
        .collect();
    TriangleData {
        up,
        quad: fit::enclosing_quad(&fit::convex_hull(&mut polygon)),
    }
}

/// Mip `level` of one view: all channels, colour weighted by coverage, coverage scaled so
/// the alpha-tested share does not shrink. Returns `(width, height, channels)`.
pub fn view_mip(view: &ViewData, level: u32) -> (usize, usize, [Vec<u8>; CHANNELS]) {
    let [w, h] = view.size();
    let step = 1usize << level;
    if level == 0 {
        return (w, h, view.texels.clone());
    }
    let (mw, mh) = (w / step, h / step);
    let mut out: [Vec<u8>; CHANNELS] = std::array::from_fn(|_| vec![0; mw * mh * 4]);
    // sRGB albedo is averaged in linear light.
    let linear: [f32; 256] = std::array::from_fn(|v| srgb_to_linear(v as f32 / 255.0));
    let encode = |v: f32| {
        let s = if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        };
        (s.clamp(0.0, 1.0) * 255.0).round() as u8
    };
    let mut coverage = vec![0.0f32; mw * mh];
    for y in 0..mh {
        for x in 0..mw {
            let mut sum = [[0.0f32; 4]; CHANNELS];
            let mut weight = 0.0f32;
            let mut alpha = 0.0f32;
            let covered_any = (0..step * step).any(|k| {
                view.texels[0][((y * step + k / step) * w + x * step + k % step) * 4 + 3] != 0
            });
            for k in 0..step * step {
                let i = ((y * step + k / step) * w + x * step + k % step) * 4;
                let a = f32::from(view.texels[0][i + 3]) / 255.0;
                alpha += a;
                let wk = if covered_any { a } else { 1.0 };
                weight += wk;
                for (channel, total) in sum.iter_mut().enumerate() {
                    for (c, t) in total.iter_mut().enumerate() {
                        let byte = view.texels[channel][i + c];
                        *t += wk
                            * if channel == 0 && c < 3 {
                                linear[usize::from(byte)]
                            } else {
                                f32::from(byte)
                            };
                    }
                }
            }
            let d = (y * mw + x) * 4;
            for channel in 0..CHANNELS {
                for c in 0..4 {
                    let v = sum[channel][c] / weight.max(1e-6);
                    out[channel][d + c] = if channel == 0 && c < 3 {
                        encode(v)
                    } else {
                        v.round().clamp(0.0, 255.0) as u8
                    };
                }
            }
            coverage[y * mw + x] = alpha / (step * step) as f32;
        }
    }
    let target = (view.covered as usize / (step * step)).max(usize::from(view.covered > 0));
    let mut sorted = coverage.clone();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let scale = sorted
        .get(target.wrapping_sub(1))
        .filter(|&&a| a > 0.0)
        .map_or(1.0, |&a| (0.5 / a).clamp(1.0, 4.0));
    for (i, a) in coverage.iter().enumerate() {
        out[0][i * 4 + 3] = (a * scale * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    (mw, mh, out)
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// `image` (`w` x `h` RGBA8) under atlas orientation `o`: `(width, height, texels)`.
pub fn orient_image(image: &[u8], w: usize, h: usize, o: u8) -> (usize, usize, Vec<u8>) {
    let (nw, nh) = if o < 4 { (w, h) } else { (h, w) };
    let mut out = vec![0; image.len()];
    for y in 0..h {
        for x in 0..w {
            let (nx, ny) = pack::orient_cell(o, x as u32, y as u32, w as u32, h as u32);
            let d = (ny as usize * nw + nx as usize) * 4;
            out[d..d + 4].copy_from_slice(&image[(y * w + x) * 4..(y * w + x) * 4 + 4]);
        }
    }
    (nw, nh, out)
}

/// `(m00, m10, m01, m11)` and the offset with `atlas = M * tile + offset`, in level-0
/// texels of the placement's page.
pub fn tile_to_atlas(view: &ViewData, placement: &Placement) -> ([f32; 4], [f32; 2]) {
    let [w, h] = view.size().map(|v| v as f32);
    let base = view.origin.map(|o| o as f32 * ATLAS_BLOCK as f32);
    let at = |p: [f32; 2]| {
        let q = pack::orient_point(
            placement.orientation,
            [p[0] - base[0], p[1] - base[1]],
            w,
            h,
        );
        [
            q[0] + (placement.x * ATLAS_BLOCK) as f32,
            q[1] + (placement.y * ATLAS_BLOCK) as f32,
        ]
    };
    let offset = at([0.0, 0.0]);
    let (x, y) = (at([1.0, 0.0]), at([0.0, 1.0]));
    (
        [
            x[0] - offset[0],
            x[1] - offset[1],
            y[0] - offset[0],
            y[1] - offset[1],
        ],
        offset,
    )
}

/// Occupancy of one asset's placement.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Occupancy {
    /// Blocks the two-triangle footprints reserve.
    pub reserved_blocks: u64,
    /// Blocks their bounding rectangles (same gutters) would reserve.
    pub rectangle_blocks: u64,
    /// Covered source texels.
    pub covered_texels: u64,
}

impl ImpostorData {
    pub fn occupancy(&self) -> Occupancy {
        self.views.iter().fold(Occupancy::default(), |mut o, v| {
            o.reserved_blocks += u64::from(v.shape.blocks());
            o.rectangle_blocks += u64::from(v.shape.width * v.shape.height());
            o.covered_texels += u64::from(v.covered);
            o
        })
    }

    /// Resident atlas bytes of this asset.
    pub fn resident_bytes(&self) -> u64 {
        self.occupancy().reserved_blocks * BLOCK_BYTES
    }

    /// The footprints of the visible views, with their view indices.
    pub fn shapes(&self) -> (Vec<usize>, Vec<Shape>) {
        self.views
            .iter()
            .enumerate()
            .filter(|(_, v)| v.shape.blocks() > 0)
            .map(|(i, v)| (i, v.shape.clone()))
            .unzip()
    }

    /// The `vec4<f32>` records of this asset in the GPU table (see `pass_impostor.wgsl`):
    /// header (2), grid map, views, triangles. `placements` holds one entry per view.
    pub fn table(&self, grid: &ViewGrid, placements: &[Option<Placement>]) -> Vec<[f32; 4]> {
        let map_records = grid.map.len().div_ceil(4);
        let views_at = 2 + map_records;
        let triangles_at = views_at + self.views.len() * VIEW_RECORDS;
        let mut out = Vec::with_capacity(triangles_at + self.triangles.len() * TRIANGLE_RECORDS);
        let [cx, cy, cz] = self.center;
        out.push([cx, cy, cz, self.radius]);
        out.push([
            self.grid as f32,
            views_at as f32,
            triangles_at as f32,
            self.emissive_scale,
        ]);
        for chunk in grid.map.chunks(4) {
            out.push(std::array::from_fn(|i| {
                chunk.get(i).map_or(0.0, |&v| v as f32)
            }));
        }
        for ((view, placement), direction) in
            self.views.iter().zip(placements).zip(&grid.directions)
        {
            let (matrix, offset, page, planes) = match placement {
                Some(p) => {
                    let (m, o) = tile_to_atlas(view, p);
                    (m, o, p.page, fit::half_planes(&view.quad))
                }
                None => ([0.0; 4], [0.0; 2], 0, [[0.0, 0.0, -1.0]; 4]),
            };
            out.push(matrix);
            out.push([offset[0], offset[1], page as f32, self.resolution as f32]);
            // The view direction travels in the spare lane of the first three planes.
            out.extend(std::array::from_fn::<[f32; 4], 4, _>(|i| {
                let [x, y, d] = planes[i];
                [x, y, d, direction.get(i).copied().unwrap_or(0.0)]
            }));
        }
        for t in &self.triangles {
            let [a, b, c, d] = t.quad;
            out.push([t.up[0], t.up[1], t.up[2], 0.0]);
            out.push([a[0], a[1], b[0], b[1]]);
            out.push([c[0], c[1], d[0], d[1]]);
        }
        out
    }

    /// The versioned persisted form.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        let put_u32 = |out: &mut Vec<u8>, v: u32| out.extend_from_slice(&v.to_le_bytes());
        let put_f32 = |out: &mut Vec<u8>, v: f32| out.extend_from_slice(&v.to_le_bytes());
        put_u32(&mut out, self.grid);
        put_u32(&mut out, self.resolution);
        for v in [
            self.center[0],
            self.center[1],
            self.center[2],
            self.radius,
            self.emissive_scale,
        ] {
            put_f32(&mut out, v);
        }
        for t in &self.triangles {
            for v in t.up.into_iter().chain(t.quad.into_iter().flatten()) {
                put_f32(&mut out, v);
            }
        }
        for view in &self.views {
            for v in view.quad.into_iter().flatten() {
                put_f32(&mut out, v);
            }
            for v in view.origin {
                put_u32(&mut out, v as u32);
            }
            put_u32(&mut out, view.shape.width);
            put_u32(&mut out, view.shape.height());
            put_u32(&mut out, view.covered);
            for &(start, len) in &view.shape.rows {
                put_u32(&mut out, start);
                put_u32(&mut out, len);
            }
            for channel in &view.texels {
                out.extend_from_slice(channel);
            }
        }
        out
    }

    /// Parses [`ImpostorData::encode`]; every structural field is validated before use.
    pub fn decode(bytes: &[u8]) -> Result<ImpostorData, Error> {
        let mut r = Reader(bytes);
        if r.take(8)? != MAGIC {
            return Err(invalid("data is not a version 1 octahedral impostor"));
        }
        let (grid, resolution) = (r.u32()?, r.u32()?);
        let layout = ViewGrid::new(grid).ok_or_else(|| invalid("data has a bad grid"))?;
        crate::check_resolution(resolution)?;
        let center = [r.f32()?, r.f32()?, r.f32()?];
        let radius = r.f32()?;
        let emissive_scale = r.f32()?;
        if radius <= 0.0 || emissive_scale < 0.0 {
            return Err(invalid("data has a bad radius or emissive scale"));
        }
        let mut triangles = Vec::new();
        for _ in 0..layout.triangle_count() {
            let up = [r.f32()?, r.f32()?, r.f32()?];
            let quad = r.quad()?;
            triangles.push(TriangleData { up, quad });
        }
        let max_blocks = resolution / ATLAS_BLOCK + 2;
        let mut views = Vec::new();
        for _ in 0..layout.directions.len() {
            let quad = r.quad()?;
            let origin = [r.u32()? as i32, r.u32()? as i32];
            let (width, height, covered) = (r.u32()?, r.u32()?, r.u32()?);
            if width > max_blocks
                || height > max_blocks
                || (width == 0) != (height == 0)
                || origin.iter().any(|&o| o < -1 || o > max_blocks as i32)
                || covered > resolution * resolution
            {
                return Err(invalid("data has a bad view crop"));
            }
            let mut rows = Vec::with_capacity(height as usize);
            for _ in 0..height {
                let (start, len) = (r.u32()?, r.u32()?);
                if start > width || len > width - start {
                    return Err(invalid("data has a bad footprint row"));
                }
                rows.push((start, len));
            }
            // The shape is what the stored quad covers; anything else could overlap views.
            let shape = Shape { width, rows };
            let expected = pack::footprint(&quad, resolution);
            match &expected {
                Some((o, s)) if *o == origin && *s == shape => {}
                None if width == 0 => {}
                _ => return Err(invalid("data footprint does not match its triangles")),
            }
            let bytes = (width * height * ATLAS_BLOCK * ATLAS_BLOCK * 4) as usize;
            let mut texels: [Vec<u8>; CHANNELS] = Default::default();
            for channel in &mut texels {
                *channel = r.take(bytes)?.to_vec();
            }
            views.push(ViewData {
                quad,
                origin,
                shape,
                texels,
                covered,
            });
        }
        if !r.0.is_empty() {
            return Err(invalid("data has trailing bytes"));
        }
        Ok(ImpostorData {
            grid,
            resolution,
            center,
            radius,
            emissive_scale,
            views,
            triangles,
        })
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if n > self.0.len() {
            return Err(invalid("data is truncated"));
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four bytes"),
        ))
    }

    fn f32(&mut self) -> Result<f32, Error> {
        let v = f32::from_bits(self.u32()?);
        if v.is_finite() {
            Ok(v)
        } else {
            Err(invalid("data holds a non-finite number"))
        }
    }

    fn quad(&mut self) -> Result<Quad, Error> {
        let mut quad = [[0.0; 2]; 4];
        for v in quad.iter_mut().flatten() {
            *v = self.f32()?;
        }
        Ok(quad)
    }
}
