//! CPU tests of the octahedral impostor core: grid continuity and seams, shaped packing,
//! conservative two-triangle fits on a ray-traced synthetic bake, persistence and refusals.

use raa_impostor::asset::{
    BLOCK_BYTES, BakeBuilder, ImpostorData, RawView, orient_image, tile_to_atlas,
};
use raa_impostor::fit::{area, contains, convex_hull, enclosing_quad};
use raa_impostor::grid::{ViewGrid, canonical_vertex, oct_decode, oct_encode, view_basis};
use raa_impostor::pack::{
    ATLAS_BLOCK, ATLAS_GUTTER, PAGE_BLOCKS, Packer, Placement, Shape, footprint, orient_cell,
    packed_height, place_asset,
};
use raa_impostor::{check_bake, check_resolution};

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn normalize(a: [f32; 3]) -> [f32; 3] {
    let l = dot(a, a).sqrt();
    a.map(|v| v / l)
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    fn direction(&mut self) -> [f32; 3] {
        loop {
            let v = std::array::from_fn(|_| self.unit() * 2.0 - 1.0);
            let l = dot(v, v);
            if l > 1e-3 && l <= 1.0 {
                return normalize(v);
            }
        }
    }
}

/// Dense weights over all unique views.
fn dense(grid: &ViewGrid, d: [f32; 3]) -> Vec<f32> {
    let blend = grid.lookup(d);
    let mut out = vec![0.0; grid.directions.len()];
    for (view, weight) in blend.views.iter().zip(blend.weights) {
        out[*view as usize] += weight;
    }
    out
}

#[test]
fn octahedral_mapping_round_trips_over_the_full_sphere() {
    let mut rng = Rng(1);
    for _ in 0..4000 {
        let d = rng.direction();
        let back = oct_decode(oct_encode(d));
        assert!(dot(d, back) > 0.999_99, "{d:?} {back:?}");
    }
    assert_eq!(oct_decode([0.0, 0.0]), [0.0, 1.0, 0.0], "+Y centre");
    for corner in [[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]] {
        assert!(oct_decode(corner)[1] < -0.999_99, "corners are -Y");
    }
}

#[test]
fn grid_is_deterministic_full_sphere_with_shared_fold_views() {
    for n in 4..=16 {
        let grid = ViewGrid::new(n).unwrap();
        assert_eq!(grid, ViewGrid::new(n).unwrap());
        let folded = 4 * ((n - 2) / 2) + 3;
        assert_eq!(grid.directions.len() as u32, n * n - folded, "grid {n}");
        // No two unique views share a direction.
        for (i, a) in grid.directions.iter().enumerate() {
            for b in &grid.directions[i + 1..] {
                assert!(dot(*a, *b) < 0.999_9, "grid {n}: duplicate view");
            }
        }
        // Every grid vertex, folded or not, shows the direction of its own point.
        for j in 0..n {
            for i in 0..n {
                let point = [i, j].map(|c| c as f32 / (n - 1) as f32 * 2.0 - 1.0);
                let view = grid.directions[grid.map[(j * n + i) as usize] as usize];
                assert!(dot(view, oct_decode(point)) > 0.999_99);
                let (ci, cj) = canonical_vertex(n, i, j);
                assert_eq!(
                    grid.map[(j * n + i) as usize],
                    grid.map[(cj * n + ci) as usize]
                );
            }
        }
        // A view's own direction selects it alone.
        for (view, d) in grid.directions.iter().enumerate() {
            let w = dense(&grid, *d);
            assert!(w[view] > 0.999, "grid {n} view {view}: {}", w[view]);
        }
    }
    assert!(ViewGrid::new(3).is_none() && ViewGrid::new(17).is_none());
}

#[test]
fn barycentric_weights_are_normalized_and_continuous_across_poles_folds_and_seams() {
    let mut rng = Rng(2);
    let mut special: Vec<[f32; 3]> = vec![
        [0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ];
    // Points on the fold seams (x = 0 or z = 0 below the equator) and on the equator.
    for k in 0..200 {
        let a = k as f32 / 200.0 * std::f32::consts::TAU;
        special.push(normalize([a.cos(), -a.sin().abs(), 0.0]));
        special.push(normalize([0.0, -a.sin().abs(), a.cos()]));
        special.push([a.cos(), 0.0, a.sin()]);
    }
    for n in [4, 5, 8, 11, 12] {
        let grid = ViewGrid::new(n).unwrap();
        let randoms: Vec<[f32; 3]> = (0..3000).map(|_| rng.direction()).collect();
        for &d in special.iter().chain(&randoms) {
            let blend = grid.lookup(d);
            assert!(blend.weights.iter().all(|&w| w >= 0.0));
            assert!((blend.weights.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            let base = dense(&grid, d);
            for _ in 0..6 {
                let nudge = rng.direction();
                let e = normalize(std::array::from_fn(|i| d[i] + nudge[i] * 2e-5));
                let near = dense(&grid, e);
                let jump = base
                    .iter()
                    .zip(&near)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f32::max);
                assert!(jump < 5e-3, "grid {n} at {d:?}: weight jump {jump}");
            }
        }
    }
}

#[test]
fn quad_fits_contain_their_hull_with_two_triangles() {
    let mut rng = Rng(3);
    for _ in 0..400 {
        let mut points: Vec<[f32; 2]> = (0..3 + (rng.unit() * 40.0) as usize)
            .map(|_| [rng.unit() * 100.0, rng.unit() * 60.0])
            .collect();
        let hull = convex_hull(&mut points);
        let quad = enclosing_quad(&hull);
        for p in &points {
            assert!(contains(&quad, *p, 1e-2), "{p:?} outside {quad:?}");
        }
    }
    // A triangle stays exact, far below its bounding box.
    let quad = enclosing_quad(&[[0.0, 0.0], [100.0, 0.0], [50.0, 80.0]]);
    assert!((area(&quad) - 4000.0).abs() < 1.0);
}

#[test]
fn footprints_keep_the_gutter_around_the_silhouette() {
    let mut corners = vec![[10.0, 100.0], [118.0, 100.0], [70.0, 12.0], [58.0, 12.0]];
    let quad = enclosing_quad(&convex_hull(&mut corners));
    let (origin, shape) = footprint(&quad, 128).unwrap();
    let reserved = |x: f32, y: f32| {
        let bx = (x / 4.0).floor() as i32 - origin[0];
        let by = (y / 4.0).floor() as i32 - origin[1];
        by >= 0
            && (by as usize) < shape.rows.len()
            && bx >= shape.rows[by as usize].0 as i32
            && bx < (shape.rows[by as usize].0 + shape.rows[by as usize].1) as i32
    };
    let mut rng = Rng(4);
    let mut inside = 0;
    while inside < 4000 {
        let p = [rng.unit() * 128.0, rng.unit() * 128.0];
        if !contains(&quad, p, 0.0) {
            continue;
        }
        inside += 1;
        let g = ATLAS_GUTTER as f32 - 0.01;
        for (dx, dy) in [(0.0, 0.0), (g, g), (-g, g), (g, -g), (-g, -g)] {
            assert!(reserved(p[0] + dx, p[1] + dy), "{p:?} + ({dx}, {dy})");
        }
    }
    assert!(shape.blocks() < shape.width * shape.height());
}

fn assert_disjoint(placements: &[Placement]) {
    let mut seen = std::collections::HashSet::new();
    for p in placements {
        for (row, &(start, len)) in p.shape.rows.iter().enumerate() {
            for x in p.x + start..p.x + start + len {
                assert!(x < PAGE_BLOCKS && p.y + (row as u32) < PAGE_BLOCKS);
                assert!(seen.insert((p.page, x, p.y + row as u32)), "overlap");
            }
        }
    }
}

#[test]
fn shaped_packing_interlocks_and_beats_same_size_rectangles() {
    // Tree-like trapezoids, diamonds and slanted slivers on 128-texel views.
    let quads: [[[f32; 2]; 4]; 3] = [
        [[4.0, 124.0], [124.0, 124.0], [72.0, 4.0], [56.0, 4.0]],
        [[64.0, 4.0], [124.0, 64.0], [64.0, 124.0], [4.0, 64.0]],
        [[4.0, 24.0], [24.0, 4.0], [124.0, 104.0], [104.0, 124.0]],
    ];
    let shapes: Vec<Shape> = (0..150)
        .map(|i| {
            let quad = enclosing_quad(&convex_hull(&mut quads[i % 3].to_vec()));
            footprint(&quad, 128).unwrap().1
        })
        .collect();
    let rectangles: Vec<Shape> = shapes
        .iter()
        .map(|s| Shape::rectangle(s.width, s.height()))
        .collect();
    let mut shaped = Packer::default();
    let a = shaped.place(&shapes, 16, true).unwrap();
    let mut plain = Packer::default();
    let b = plain.place(&rectangles, 16, true).unwrap();
    assert_disjoint(&a);
    assert_disjoint(&b);
    let reserved: u32 = shapes.iter().map(Shape::blocks).sum();
    let rectangle: u32 = rectangles.iter().map(Shape::blocks).sum();
    assert_eq!(shaped.used_blocks(), reserved);
    let (shaped_rows, plain_rows) = (packed_height(&a), packed_height(&b));
    println!(
        "reserved blocks {reserved} vs rectangles {rectangle}; \
         packed block rows {shaped_rows} vs {plain_rows}"
    );
    assert!(
        f64::from(reserved) < 0.75 * f64::from(rectangle),
        "{reserved} vs {rectangle}"
    );
    assert!(
        f64::from(shaped_rows) < 0.85 * f64::from(plain_rows),
        "{shaped_rows} vs {plain_rows}"
    );
    // Deterministic, and release returns every block.
    assert_eq!(Packer::default().place(&shapes, 16, true).unwrap(), a);
    shaped.free(&a);
    assert_eq!((shaped.used_blocks(), shaped.pages_in_use()), (0, 0));
}

#[test]
fn packing_is_all_or_nothing_under_a_page_budget() {
    let full = Shape::rectangle(PAGE_BLOCKS, PAGE_BLOCKS);
    let mut packer = Packer::default();
    packer.place(std::slice::from_ref(&full), 1, true).unwrap();
    let one = [Shape::rectangle(1, 1)];
    assert!(packer.place(&one, 1, true).is_none());
    assert!(place_asset(&packer, &one, 1).is_none());
    assert_eq!(packer.used_blocks(), full.blocks());
    assert_eq!(packer.place(&one, 2, true).unwrap()[0].page, 1);
}

#[test]
fn oriented_texels_and_the_gpu_transform_agree() {
    let data = synthetic(4, 64);
    let view = data.views.iter().find(|v| v.shape.blocks() > 0).unwrap();
    let (w, h) = (
        (view.shape.width * ATLAS_BLOCK) as usize,
        (view.shape.height() * ATLAS_BLOCK) as usize,
    );
    for orientation in 0..8 {
        let placement = Placement {
            page: 0,
            x: 11,
            y: 7,
            orientation,
            shape: view.shape.oriented(orientation),
        };
        assert_eq!(placement.shape.blocks(), view.shape.blocks());
        let (ow, _, image) = orient_image(&view.texels[1], w, h, orientation);
        let (m, offset) = tile_to_atlas(view, &placement);
        for y in 0..h {
            for x in 0..w {
                let tile = [
                    (view.origin[0] * 4) as f32 + x as f32 + 0.5,
                    (view.origin[1] * 4) as f32 + y as f32 + 0.5,
                ];
                let atlas = [
                    m[0] * tile[0] + m[2] * tile[1] + offset[0],
                    m[1] * tile[0] + m[3] * tile[1] + offset[1],
                ];
                let (ax, ay) = (atlas[0] as usize - 44, atlas[1] as usize - 28);
                assert_eq!(
                    image[(ay * ow + ax) * 4..(ay * ow + ax) * 4 + 4],
                    view.texels[1][(y * w + x) * 4..(y * w + x) * 4 + 4]
                );
                let (nx, ny) = orient_cell(orientation, x as u32, y as u32, w as u32, h as u32);
                assert_eq!((nx as usize, ny as usize), (ax, ay));
            }
        }
    }
}

/// Solid ellipsoids `(centre, radii)`: a lopsided, concave union, tall and off-centre.
const BLOBS: [([f32; 3], [f32; 3]); 4] = [
    ([0.0, -0.35, 0.0], [0.08, 0.55, 0.08]),
    ([0.0, 0.25, 0.0], [0.5, 0.2, 0.3]),
    ([0.15, 0.6, -0.05], [0.18, 0.2, 0.18]),
    ([-0.45, 0.05, 0.25], [0.15, 0.1, 0.2]),
];
const RADIUS: f32 = 1.0;

/// The nearest hit of the ray `o + t w` with the blobs.
fn trace(o: [f32; 3], w: [f32; 3]) -> Option<f32> {
    BLOBS
        .iter()
        .filter_map(|(c, r)| {
            let p: [f32; 3] = std::array::from_fn(|i| (o[i] - c[i]) / r[i]);
            let d: [f32; 3] = std::array::from_fn(|i| w[i] / r[i]);
            let (a, b, k) = (dot(d, d), dot(p, d), dot(p, p) - 1.0);
            let disc = b * b - a * k;
            (disc >= 0.0).then(|| (-b - disc.sqrt()) / a)
        })
        .min_by(f32::total_cmp)
}

/// The bake of the blobs, ray traced with the capture camera's conventions.
fn synthetic(n: u32, resolution: u32) -> ImpostorData {
    let grid = ViewGrid::new(n).unwrap();
    let mut builder = BakeBuilder::new(grid.clone(), resolution, RADIUS);
    let res = resolution as usize;
    for (index, v) in grid.directions.iter().enumerate() {
        let (right, up) = view_basis(*v);
        let mut albedo = vec![0u8; res * res * 4];
        let mut normal = vec![0u8; res * res * 4];
        let mut surface = vec![0u8; res * res * 4];
        let mut emissive = vec![[0.0f32; 3]; res * res];
        for y in 0..res {
            for x in 0..res {
                let u = ((x as f32 + 0.5) / res as f32 * 2.0 - 1.0) * RADIUS;
                let t = (1.0 - (y as f32 + 0.5) / res as f32 * 2.0) * RADIUS;
                let o = std::array::from_fn(|i| right[i] * u + up[i] * t + v[i] * 2.0);
                let Some(hit) = trace(o, v.map(|c| -c)) else {
                    continue;
                };
                let height = 2.0 - hit;
                let depth = (((RADIUS - height) / (2.0 * RADIUS)) * 65535.0).round() as u32;
                let i = (y * res + x) * 4;
                albedo[i..i + 4].copy_from_slice(&[200, 100, 50, 255]);
                normal[i..i + 4].copy_from_slice(&[128, 255, 128, 100]);
                surface[i..i + 4].copy_from_slice(&[
                    (depth / 256) as u8,
                    (depth % 256) as u8,
                    0,
                    255,
                ]);
                emissive[y * res + x] = [0.0, 3.0, 0.0];
            }
        }
        let raw = RawView {
            albedo: &albedo,
            normal: &normal,
            surface: &surface,
            emissive: &emissive,
        };
        builder.add_view(index, raw).unwrap();
    }
    builder.finish([0.0; 3]).unwrap()
}

#[test]
fn view_footprints_never_crop_a_covered_texel() {
    let data = synthetic(8, 128);
    for view in &data.views {
        let w = (view.shape.width * 4) as usize;
        let covered = view.texels[0]
            .chunks_exact(4)
            .enumerate()
            .filter(|(_, t)| t[3] != 0);
        let mut count = 0;
        for (i, _) in covered {
            count += 1;
            let x = (view.origin[0] * 4) as f32 + (i % w) as f32;
            let y = (view.origin[1] * 4) as f32 + (i / w) as f32;
            for corner in [[x, y], [x + 1.0, y], [x, y + 1.0], [x + 1.0, y + 1.0]] {
                assert!(contains(&view.quad, corner, 1e-2));
            }
        }
        assert_eq!(count, view.covered, "the crop holds every covered texel");
    }
    let o = data.occupancy();
    println!("synthetic: {o:?}");
    assert!(o.reserved_blocks < o.rectangle_blocks);
    let (_, shapes) = data.shapes();
    let rectangles: Vec<Shape> = shapes
        .iter()
        .map(|s| Shape::rectangle(s.width, s.height()))
        .collect();
    let shaped = Packer::default().place(&shapes, 8, true).unwrap();
    let plain = Packer::default().place(&rectangles, 8, true).unwrap();
    println!(
        "synthetic packed block rows {} vs rectangles {}",
        packed_height(&shaped),
        packed_height(&plain)
    );
    assert!(packed_height(&shaped) <= packed_height(&plain));
}

#[test]
fn triangle_fits_cover_the_true_silhouette_from_every_direction_and_stay_tight() {
    for n in [6, 8, 12] {
        let data = synthetic(n, 64);
        let grid = ViewGrid::new(n).unwrap();
        let mut rng = Rng(7);
        let mut surface = Vec::new();
        for (c, r) in BLOBS {
            for _ in 0..500 {
                let d = rng.direction();
                surface.push(std::array::from_fn::<f32, 3, _>(|i| c[i] + d[i] * r[i]));
            }
        }
        let (mut quads, mut squares) = (0.0f64, 0.0f64);
        for _ in 0..500 {
            let d = rng.direction();
            let triangle = &data.triangles[grid.lookup(d).triangle as usize];
            let right = normalize(cross(triangle.up, d));
            let over = cross(d, right);
            for p in &surface {
                let q = [dot(*p, right), dot(*p, over)];
                assert!(contains(&triangle.quad, q, 1e-4), "grid {n} {d:?}: {q:?}");
            }
            assert!(
                contains(&triangle.quad, [0.0, 0.0], 1e-4),
                "holds the centre"
            );
            quads += area(&triangle.quad);
            squares += f64::from(4.0 * RADIUS * RADIUS);
        }
        println!(
            "grid {n}: mean quad area / bounding square = {:.3}",
            quads / squares
        );
        assert!(quads < 0.8 * squares, "grid {n}: {}", quads / squares);
    }
}

#[test]
fn persisted_data_round_trips_and_rejects_damage() {
    let data = synthetic(4, 64);
    assert!((data.emissive_scale - 3.0).abs() < 1e-6);
    let bytes = data.encode();
    assert_eq!(ImpostorData::decode(&bytes).unwrap(), data);
    let code = |b: &[u8]| ImpostorData::decode(b).unwrap_err().code();
    assert_eq!(code(&bytes[..bytes.len() - 1]), "impostor.invalid");
    assert_eq!(code(&[bytes.clone(), vec![0]].concat()), "impostor.invalid");
    assert_eq!(code(b"RAAOIMP2"), "impostor.invalid");
    let mut grid = bytes.clone();
    grid[8] = 200;
    assert_eq!(code(&grid), "impostor.invalid");
    // Footprint rows that do not follow from the stored triangles are refused: magic, two
    // u32, five f32, the triangles, then the first view's quad, origin and sizes.
    let first_row = 36 + data.triangles.len() * 44 + 32 + 8 + 12;
    let mut row = bytes.clone();
    row[first_row] ^= 1;
    assert_eq!(code(&row), "impostor.invalid");
}

#[test]
fn gpu_table_layout_and_resident_bytes() {
    let data = synthetic(5, 64);
    let grid = ViewGrid::new(5).unwrap();
    let (indices, shapes) = data.shapes();
    let placed = Packer::default().place(&shapes, 4, true).unwrap();
    let mut per_view = vec![None; data.views.len()];
    for (i, p) in indices.into_iter().zip(placed) {
        per_view[i] = Some(p);
    }
    let table = data.table(&grid, &per_view);
    let views_at = 2 + 25usize.div_ceil(4);
    assert_eq!(table[1][1] as usize, views_at);
    assert_eq!(table[1][2] as usize, views_at + data.views.len() * 6);
    assert_eq!(table.len(), views_at + data.views.len() * 6 + 32 * 3);
    // The view direction travels in the spare lane of the first three edge planes.
    for (i, d) in grid.directions.iter().enumerate() {
        let at = views_at + i * 6;
        assert_eq!([table[at + 2][3], table[at + 3][3], table[at + 4][3]], *d);
    }
    assert_eq!(
        data.resident_bytes(),
        data.occupancy().reserved_blocks * BLOCK_BYTES
    );
    // 1024 x 1024 texels, mips 0..=2, four RGBA8 channels.
    assert_eq!(
        BLOCK_BYTES * u64::from(PAGE_BLOCKS * PAGE_BLOCKS),
        22_020_096
    );
}

#[test]
fn bake_requests_are_refused_before_any_gpu_work() {
    let code = |g, r| check_bake(g, r).unwrap_err().code();
    assert_eq!(code(3, 128), "impostor.invalid");
    assert_eq!(code(17, 128), "impostor.invalid");
    assert_eq!(code(8, 100), "impostor.invalid");
    assert_eq!(code(16, 512), "impostor.budget", "read-back staging bound");
    assert!(check_bake(16, 256).is_ok() && check_bake(8, 512).is_ok());
    assert!(check_resolution(32).is_err());
}

#[test]
fn capture_camera_matches_the_texel_and_depth_convention_of_the_shader() {
    let (center, radius) = ([3.0, -2.0, 5.0], 4.0);
    let mut rng = Rng(11);
    for v in ViewGrid::new(8).unwrap().directions {
        let c = raa_impostor::asset::capture(center, radius, v);
        let vec = raa_math::Vec3::from_array;
        let camera = raa_scene::Camera {
            eye: vec(c.eye),
            target: vec(center),
            up: vec(c.up),
            fov_y_rad: 1.0,
            near: c.near,
            far: c.far,
            aspect: 1.0,
            ortho_height: Some(c.side),
        };
        let view_proj = camera.projection() * camera.view();
        let (right, up) = view_basis(v);
        for _ in 0..20 {
            // A point of the sphere's inner cube, relative to the centre.
            let q: [f32; 3] = std::array::from_fn(|_| (rng.unit() - 0.5) * radius);
            let ndc = view_proj.transform_point(vec(std::array::from_fn(|i| center[i] + q[i])));
            // pass_impostor.wgsl: texel / resolution, and h = radius * (1 - 2 z).
            let texel = [
                dot(q, right) / radius * 0.5 + 0.5,
                0.5 - dot(q, up) / radius * 0.5,
            ];
            assert!((ndc.x * 0.5 + 0.5 - texel[0]).abs() < 1e-4, "{v:?}");
            assert!((0.5 - ndc.y * 0.5 - texel[1]).abs() < 1e-4, "{v:?}");
            assert!(
                (radius * (1.0 - 2.0 * ndc.z) - dot(q, v)).abs() < 1e-3,
                "{v:?}"
            );
        }
    }
}

/// CPU twin of `raa_imp_view_hit` over a view's mip-0 crop: the coverage and the object
/// point of the accepted hit of the ray `o + t w`.
fn view_hit(
    data: &ImpostorData,
    grid: &ViewGrid,
    index: usize,
    o: [f32; 3],
    w: [f32; 3],
) -> Option<(f32, [f32; 3])> {
    let view = &data.views[index];
    let v = grid.directions[index];
    let facing = dot(w, v);
    if facing > -0.05 || view.shape.blocks() == 0 {
        return None;
    }
    let (right, up) = view_basis(v);
    let res = data.resolution as f32;
    let planes = raa_impostor::fit::half_planes(&view.quad);
    let size = [view.shape.width * 4, view.shape.height() * 4];
    let bilinear = |channel: usize, p: [f32; 2]| -> [f32; 4] {
        let local: [f32; 2] = std::array::from_fn(|k| p[k] - (view.origin[k] * 4) as f32 - 0.5);
        let base = local.map(f32::floor);
        let mut out = [0.0; 4];
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            let at = [base[0] as i64 + dx, base[1] as i64 + dy];
            let weight =
                (1.0 - (local[0] - at[0] as f32).abs()) * (1.0 - (local[1] - at[1] as f32).abs());
            let x = at[0].clamp(0, i64::from(size[0]) - 1) as usize;
            let y = at[1].clamp(0, i64::from(size[1]) - 1) as usize;
            let i = (y * size[0] as usize + x) * 4;
            for (c, value) in out.iter_mut().enumerate() {
                *value += weight * f32::from(view.texels[channel][i + c]) / 255.0;
            }
        }
        out
    };
    let (mut height, mut stored) = (0.0, 0.0);
    let (mut texel, mut q, mut inside) = ([0.0; 2], [0.0; 3], false);
    for step in 0..4 {
        if step > 0 {
            height = stored;
        }
        let t = (height - dot(o, v)) / facing;
        q = std::array::from_fn(|i| o[i] + w[i] * t);
        texel = [
            (dot(q, right) / data.radius * 0.5 + 0.5) * res,
            (0.5 - dot(q, up) / data.radius * 0.5) * res,
        ];
        inside = planes
            .iter()
            .all(|p| p[0] * texel[0] + p[1] * texel[1] - p[2] <= 0.01)
            && texel.iter().all(|&c| (0.0..=res).contains(&c));
        let mut guide = texel;
        for p in planes {
            let excess = (p[0] * guide[0] + p[1] * guide[1] - p[2]).max(0.0);
            guide = [guide[0] - p[0] * excess, guide[1] - p[1] * excess];
        }
        let guide = guide.map(|c| c.clamp(0.5, res - 0.5));
        let s = bilinear(2, guide);
        let z = (s[0] * 65280.0 + s[1] * 255.0) / 65535.0;
        stored = data.radius * (1.0 - 2.0 * z);
    }
    if !inside || (stored - height).abs() > data.radius * 0.125 {
        return None;
    }
    let alpha = bilinear(0, texel)[3];
    (alpha > 0.0).then_some((alpha, q))
}

#[test]
fn simulated_runtime_matches_the_ray_traced_silhouette_and_depth() {
    let data = synthetic(8, 128);
    let grid = ViewGrid::new(8).unwrap();
    let mut rng = Rng(13);
    let (mut both, mut either, mut truth_pixels, mut cropped) = (0u32, 0u32, 0u32, 0u32);
    let mut depth_error = Vec::new();
    for _ in 0..80 {
        let d = rng.direction();
        let blend = grid.lookup(d);
        let triangle = &data.triangles[blend.triangle as usize];
        let right = normalize(cross(triangle.up, d));
        let over = cross(d, right);
        let w = d.map(|c| -c);
        for y in 0..48 {
            for x in 0..48 {
                let p = [x, y].map(|c| (c as f32 + 0.5) / 24.0 - 1.0);
                let o: [f32; 3] =
                    std::array::from_fn(|i| right[i] * p[0] + over[i] * p[1] + d[i] * 2.0);
                let truth = trace(o, w);
                let in_quad = contains(&triangle.quad, p, 0.0);
                truth_pixels += u32::from(truth.is_some());
                cropped += u32::from(truth.is_some() && !in_quad);
                let mut coverage = 0.0;
                let mut hits = Vec::new();
                if in_quad {
                    for (&view, weight) in blend.views.iter().zip(blend.weights) {
                        if let Some((alpha, q)) = view_hit(&data, &grid, view as usize, o, w) {
                            coverage += weight * alpha;
                            let t = dot(std::array::from_fn(|i| q[i] - o[i]), w);
                            hits.push((weight * alpha, t));
                        }
                    }
                }
                let drawn = coverage >= 0.5;
                both += u32::from(drawn && truth.is_some());
                either += u32::from(drawn || truth.is_some());
                if let (true, Some(t)) = (drawn, truth) {
                    let nearest = hits.iter().map(|h| h.1).fold(f32::INFINITY, f32::min);
                    let (sum, total) = hits.iter().fold((0.0, 0.0), |(s, n), &(k, at)| {
                        let k = k * (-12.0 * (at - nearest) / data.radius).exp();
                        (s + at * k, n + k)
                    });
                    depth_error.push((sum / total - t).abs() / data.radius);
                }
            }
        }
    }
    depth_error.sort_by(f32::total_cmp);
    let iou = f64::from(both) / f64::from(either);
    let median = depth_error[depth_error.len() / 2];
    println!(
        "simulated runtime: silhouette IoU {iou:.3}, median depth error {median:.4} radius, \
         true pixels outside the two triangles {cropped} of {truth_pixels}"
    );
    assert_eq!(
        cropped, 0,
        "the two triangles never crop the true silhouette"
    );
    assert!(iou > 0.75, "{iou}");
    assert!(median < 0.05, "{median}");
}
