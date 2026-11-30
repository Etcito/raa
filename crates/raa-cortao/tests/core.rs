//! The deterministic core of the port: the occluder table against the shipped upstream bytes
//! and its defining rule, the packing and mip rules, the transforms between depth, view space
//! and texture coordinates, and the refusals.

use raa_cortao::lut::{self, occluder_table, occluder_table_bytes, ray_direction};
use raa_cortao::params::{
    CortaoConfig, CortaoFrame, CortaoProjection, PARAMS_SIZE, frame_seed, mip_count, pack_params,
    sample_table,
};
use raa_cortao::rules;
use raa_cortao::{MAX_SAMPLES, RAY_COUNT};
use raa_math::{Mat4, Vec3, Vec4};

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn the_generated_table_is_the_upstream_table_byte_for_byte() {
    // FNV-1a 64 of tables/occluder/24x24x16x16_R16_UINT.bin at upstream commit 420b168.
    let bytes = occluder_table_bytes();
    assert_eq!(bytes.len(), 18_432);
    assert_eq!(fnv1a(&bytes), 0xf9fe_6a26_70e5_b2a6);
    let ones: u32 = occluder_table().iter().map(|v| v.count_ones()).sum();
    assert_eq!(ones, 19_284);
}

/// Every bit of the table is the cone test of its direction and radius, except the one entry
/// per ray and slice that is forced on (the closest direction).
#[test]
fn table_bits_are_cone_tests_plus_one_closest_entry_per_ray() {
    let table = occluder_table();
    let side = lut::DIRECTION_RESOLUTION as usize;
    for slice in 0..lut::RADIUS_RESOLUTION as usize {
        let radius = lut::slice_radius(slice as u32);
        let cos_angle = 1.0 - radius * radius * 0.5;
        let entries = &table[slice * side * side..(slice + 1) * side * side];
        for ray in 0..RAY_COUNT {
            let r = ray_direction(ray);
            let cos_of = |index: usize| {
                let d = lut::decode_sphere_map(
                    ((index % side) as f64 + 0.5) / side as f64,
                    ((index / side) as f64 + 0.5) / side as f64,
                );
                (d[2] != -1.0).then(|| d[0] * r[0] + d[1] * r[1] + d[2] * r[2])
            };
            let best = (0..side * side).filter_map(cos_of).fold(f64::MIN, f64::max);
            let mut forced = 0;
            for (index, bits) in entries.iter().enumerate() {
                let set = bits & (1 << ray) != 0;
                let cone = cos_of(index).is_some_and(|c| c > cos_angle);
                if set != cone {
                    assert!(set, "a cone hit is missing");
                    assert_eq!(cos_of(index), Some(best));
                    forced += 1;
                }
            }
            assert!(forced <= 1);
            assert!(entries.iter().any(|b| b & (1 << ray) != 0));
        }
    }
}

#[test]
fn rays_are_unit_upper_hemisphere_and_cosine_distributed() {
    let mut mean_z = 0.0;
    for i in 0..RAY_COUNT {
        let [x, y, z] = ray_direction(i);
        assert!((x * x + y * y + z * z - 1.0).abs() < 1e-12);
        assert!(z > 0.0);
        // Equal disk area per ray (Malley): the projected radius squared is stratified.
        assert!((x * x + y * y - (f64::from(i) + 0.5) / 16.0).abs() < 1e-12);
        mean_z += z / 16.0;
    }
    // The cosine-weighted mean of cos(theta) is 2/3.
    assert!((mean_z - 2.0 / 3.0).abs() < 0.01, "{mean_z}");
}

#[test]
fn visibility_is_one_minus_the_blocked_share() {
    assert_eq!(rules::visibility(0), 1.0);
    assert_eq!(rules::visibility(0xFFFF), 0.0);
    assert_eq!(rules::visibility(0x00FF), 0.5);
    // Overlapping occluders do not occlude twice: the masks are OR-ed.
    assert_eq!(rules::visibility(0x000F | 0x000F), 0.75);
}

/// A disk straight along the normal: more rays as it grows, all of them at radius sqrt(2)
/// (a cap of cosine 0, the whole hemisphere), and none for a direction below the horizon.
#[test]
fn table_lookups_follow_the_occluder_size_and_direction() {
    let table = occluder_table();
    let at = |d: [f32; 3], r: f32| table[rules::table_index(d, r).unwrap()];
    let mut previous = 0;
    for radius in [0.1, 0.4, 0.7, 1.0, 1.2, 1.5, 9.0] {
        let blocked = u32::from(at([0.0, 0.0, 1.0], radius)).count_ones();
        assert!(blocked >= previous, "{radius}: {blocked} < {previous}");
        previous = blocked;
    }
    assert_eq!(previous, 16);
    assert!(u32::from(at([0.0, 0.6, -0.8], 0.1)).count_ones() <= 1);
    assert_eq!(rules::table_index([0.0, 0.0, -1.0], 0.5), None);
}

#[test]
fn normals_survive_the_ten_bit_code_and_leave_depth_precision() {
    let mut worst: f32 = 1.0;
    for i in 0..400 {
        let a = i as f32 * 0.37;
        let z = 1.0 - 1.2 * (i as f32 + 0.5) / 400.0;
        let s = (1.0 - z * z).sqrt();
        let n = [s * a.cos(), s * a.sin(), z];
        let d = rules::decode_normal(rules::encode_normal(n, [0.5, 0.5]));
        let dot = n[0] * d[0] + n[1] * d[1] + n[2] * d[2];
        worst = worst.min(dot);
        assert!((d.iter().map(|v| v * v).sum::<f32>() - 1.0).abs() < 1e-4);
    }
    assert!(worst > 0.97, "worst cosine {worst}");
    assert_eq!(rules::decode_normal(0), [0.0, 0.0, 1.0]);
    for depth in [0.1f32, 1.0, 7.3, 199.0, 1.0e5] {
        let packed = rules::pack_texel(depth, rules::NORMAL_MASK);
        let read = rules::unpack_depth(packed);
        // 13 mantissa bits remain.
        assert!(((read - depth) / depth).abs() < 1.0 / 8192.0);
    }
}

/// Each 2x2 block sends exactly one texel to the next mip, for every level and seed.
#[test]
fn each_block_moves_exactly_one_texel_to_the_next_mip() {
    for seed in [0, 1, 0xFFFF_FFFF, frame_seed(7), frame_seed(8)] {
        for level in 1..8 {
            for block in [[0u32, 0u32], [1, 0], [0, 1], [5, 9]] {
                let moved = (0..4)
                    .filter(|i| {
                        let p = [block[0] * 2 + (i & 1), block[1] * 2 + (i >> 1)];
                        rules::moves_to_mip(p, level, seed)
                    })
                    .count();
                assert_eq!(moved, 1, "seed {seed} level {level} {block:?}");
            }
        }
    }
}

#[test]
fn mip_count_is_the_full_chain_capped_at_eight() {
    for (size, mips) in [
        ((1, 1), 1),
        ((2, 1), 2),
        ((7, 3), 3),
        ((8, 8), 4),
        ((16, 4), 5),
        ((128, 72), 8),
        ((3840, 2160), 8),
    ] {
        assert_eq!(mip_count(size.0, size.1), mips, "{size:?}");
    }
}

#[test]
fn the_frame_seed_is_reproducible_and_wraps_with_the_noise() {
    assert_eq!(frame_seed(3), frame_seed(3 + 1024));
    assert_ne!(frame_seed(3), frame_seed(4));
}

fn perspective() -> Mat4 {
    Mat4::perspective_rh_zo(1.1, 16.0 / 9.0, 0.1, 200.0)
}

fn off_center() -> Mat4 {
    let mut m = perspective();
    m.cols[2][0] = 0.17;
    m.cols[2][1] = -0.09;
    m
}

fn orthographic() -> Mat4 {
    let (near, far) = (0.5f32, 60.0f32);
    Mat4 {
        cols: [
            [2.0 / 12.0, 0.0, 0.0, 0.0],
            [0.0, 2.0 / 7.0, 0.0, 0.0],
            [0.0, 0.0, 1.0 / (near - far), 0.0],
            [0.2, -0.1, near / (near - far), 1.0],
        ],
    }
}

/// Projects a view point with the matrix itself: (uv with a top-left origin, depth).
fn hardware(proj: &Mat4, view: Vec3) -> ([f32; 2], f32) {
    let c = proj.mul_vec4(Vec4::new(view.x, view.y, view.z, 1.0));
    ([c.x / c.w * 0.5 + 0.5, 0.5 - c.y / c.w * 0.5], c.z / c.w)
}

/// Depth linearisation, unprojection and the main pass's truncated sample projection invert
/// what the camera matrix does, for centred, off-centre and orthographic cameras.
#[test]
fn depth_unprojection_and_sample_projection_match_the_camera_matrix() {
    let config = CortaoConfig::default();
    for (name, proj) in [
        ("perspective", perspective()),
        ("off-centre", off_center()),
        ("orthographic", orthographic()),
    ] {
        let inv = proj.inverse().unwrap();
        let camera = CortaoProjection::new(&proj, &inv, 1280, 720, &config).unwrap();
        assert_eq!(camera.orthographic, name == "orthographic");
        for view in [
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(1.3, -0.7, -4.0),
            Vec3::new(-2.0, 1.5, -9.0),
        ] {
            let (uv, depth) = hardware(&proj, view);
            let linear = camera.linear_depth(depth);
            assert!((linear + view.z).abs() < 2e-3, "{name}: {linear} {view:?}");
            let p = camera.unproject(uv, -view.z);
            for (got, want) in p.into_iter().zip([view.x, view.y, view.z]) {
                assert!((got - want).abs() < 1e-3, "{name}: {p:?} {view:?}");
            }
            let k = camera.project;
            let back = if camera.orthographic {
                // The shader adds `uv` of the shaded pixel to `radius * k.xy * offset`.
                let origin = hardware(&proj, Vec3::new(0.0, 0.0, view.z)).0;
                [origin[0] + k[0] * view.x, origin[1] + k[1] * view.y]
            } else {
                [
                    (k[0] * view.x + k[2] * view.z) / -view.z,
                    (k[1] * view.y + k[3] * view.z) / -view.z,
                ]
            };
            for (got, want) in back.into_iter().zip(uv) {
                assert!((got - want).abs() < 1e-5, "{name}: {back:?} {uv:?}");
            }
        }
    }
}

/// `populateMainPassParameters` on a 90 degree square camera.
#[test]
fn camera_constants_follow_the_upstream_derivation() {
    let proj = Mat4::perspective_rh_zo(std::f32::consts::FRAC_PI_2, 1.0, 0.1, 100.0);
    let inv = proj.inverse().unwrap();
    let c = CortaoProjection::new(&proj, &inv, 1000, 1000, &CortaoConfig::default()).unwrap();
    // invY 1, ratio 0.2: m = 0.4, coefficient m / sqrt(m^2 + 1).
    assert!((c.max_apparent_radius_coefficient - 0.4 / 1.16f32.sqrt()).abs() < 1e-5);
    assert!((c.mip_bias - (500.0f32.log2() - 4.0)).abs() < 1e-4);
    assert!((c.normal_bias - std::f32::consts::SQRT_2 / 1000.0).abs() < 1e-8);
}

#[test]
fn samples_partition_the_disk() {
    for count in [1, 4, 16, MAX_SAMPLES] {
        let table = sample_table(count).unwrap();
        let used = &table[..count as usize];
        let area: f32 = used.iter().map(|s| s.weight * s.weight).sum();
        assert!((area - 1.0).abs() < 1e-5, "{count}: {area}");
        assert_eq!(used.last().unwrap().mip, 0.0);
        assert!(used.windows(2).all(|w| w[0].mip < w[1].mip));
        assert!(table[count as usize..].iter().all(|s| s.weight == 0.0));
    }
    for count in [0, MAX_SAMPLES + 1] {
        assert!(sample_table(count).unwrap_err().0.contains("cortaoSamples"));
    }
}

fn frame() -> CortaoFrame {
    CortaoFrame {
        size: (1279, 721),
        factor: 2,
        block_offset: [1, 1],
        samples: 16,
        frame: 5,
        intensity: 0.6,
        power: 1.0,
    }
}

#[test]
fn packed_params_hold_the_frame_grid_and_samples() {
    let proj = perspective();
    let inv = proj.inverse().unwrap();
    let mut out = [0u8; PARAMS_SIZE];
    pack_params(&mut out, &proj, &inv, &frame(), &CortaoConfig::default()).unwrap();
    let u = |at: usize| u32::from_le_bytes(out[at..at + 4].try_into().unwrap());
    let f = |at: usize| f32::from_bits(u(at));
    assert_eq!([u(0), u(4), u(8), u(12)], [1279, 721, 8, frame_seed(5)]);
    assert_eq!([u(16), u(20), u(24), u(28)], [640, 361, 2, 16]);
    assert_eq!([u(32), u(36), u(40), u(44)], [1, 1, 0, 0]);
    assert_eq!(f(60), 0.8);
    assert_eq!([f(116), f(120)], [0.6, 1.0]);
    assert_eq!([f(128), f(132)], [512.0, 128.0]);
    let table = sample_table(16).unwrap();
    assert_eq!(f(144 + 3 * 32 + 16), table[3].weight);
    assert_eq!(f(144 + 3 * 32 + 20), table[3].mip);
}

#[test]
fn invalid_inputs_are_refused_by_name_and_leave_the_buffer_alone() {
    let proj = perspective();
    let inv = proj.inverse().unwrap();
    let refused = |proj: &Mat4, inv: &Mat4, frame: CortaoFrame, config: CortaoConfig| {
        let mut out = [7u8; PARAMS_SIZE];
        let error = pack_params(&mut out, proj, inv, &frame, &config).unwrap_err();
        assert!(out.iter().all(|&b| b == 7), "{error}");
        error.0
    };
    type Edit = fn(&mut CortaoFrame);
    let edits: [(&str, Edit); 9] = [
        ("resolution", |f| f.size = (0, 720)),
        ("resolution", |f| f.size = (65536, 720)),
        ("cortaoSamples", |f| f.samples = 0),
        ("cortaoSamples", |f| f.samples = 33),
        ("scale", |f| f.factor = 9),
        ("block offset", |f| f.block_offset = [2, 0]),
        ("intensity", |f| f.intensity = f32::NAN),
        ("intensity", |f| f.intensity = 1.5),
        ("power", |f| f.power = 0.0),
    ];
    for (name, edit) in edits {
        let mut bad = frame();
        edit(&mut bad);
        let message = refused(&proj, &inv, bad, CortaoConfig::default());
        assert!(message.contains(name), "{name}: {message}");
    }
    for radius in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let config = CortaoConfig {
            max_radius: radius,
            ..CortaoConfig::default()
        };
        assert!(refused(&proj, &inv, frame(), config).contains("max_radius"));
    }
    let mut nan = proj;
    nan.cols[0][0] = f32::NAN;
    assert!(refused(&nan, &inv, frame(), CortaoConfig::default()).contains("finite"));
    let mut sheared = proj;
    sheared.cols[1][0] = 0.1;
    assert!(refused(&sheared, &inv, frame(), CortaoConfig::default()).contains("unsupported"));
    let wrong_inverse = Mat4::perspective_rh_zo(0.5, 1.0, 0.1, 200.0)
        .inverse()
        .unwrap();
    assert!(refused(&proj, &wrong_inverse, frame(), CortaoConfig::default()).contains("inverse"));
}
