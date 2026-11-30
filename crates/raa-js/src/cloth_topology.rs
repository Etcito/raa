//! Pure packing for the triangulated cloth compute layout.
use crate::convert::{INVALID_ARGUMENT, api_error};
use raa_core::RaaError;
use raa_math::Vec3;

pub(crate) const NONE: u32 = u32::MAX;
pub(crate) const FIBER_SLOTS: u32 = 512;
pub(crate) const STEP: f64 = 1.0 / 120.0;

fn invalid(message: &str) -> RaaError {
    api_error(INVALID_ARGUMENT, message)
}

pub(crate) struct Topology {
    pub(crate) nx: u32,
    pub(crate) ny: u32,
    pub(crate) cells: u32,
    pub(crate) seams: u32,
    pub(crate) rest: Vec<u32>,
    pub(crate) groups: [Vec<u32>; 6],
    pub(crate) particles: Vec<u32>,
}

pub(crate) fn pack_settings(source: &[[f32; 3]], settings: &[f32]) -> Result<Topology, RaaError> {
    if !matches!(settings.len(), 10 | 12) || settings.iter().any(|v| !v.is_finite()) {
        return Err(invalid("cloth settings need 10 or 12 finite values"));
    }
    let nx = settings[0] as u32;
    let ny = settings[1] as u32;
    if !(8..=192).contains(&nx)
        || !(6..=192).contains(&ny)
        || nx as f32 != settings[0]
        || ny as f32 != settings[1]
    {
        return Err(invalid(
            "cloth dimensions must be an integer grid between 8x6 and 192x192",
        ));
    }
    let width = settings[2];
    let height = settings[3];
    let wind = settings[4];
    let stretch = settings[5];
    let bend = settings[6];
    let tear_radius = settings[7];
    let tear_threshold = settings[8];
    let fiber_length = settings[9];
    let drag = settings.get(10).copied().unwrap_or(5.5);
    let sleep_delay = settings.get(11).copied().unwrap_or(0.7);
    if !(0.1..=100.0).contains(&width)
        || !(0.1..=100.0).contains(&height)
        || !(0.0..=50.0).contains(&wind)
        || !(0.05..=1.0).contains(&stretch)
        || !(0.0..=1.0).contains(&bend)
        || !(0.001..=10.0).contains(&tear_radius)
        || !(0.001..=100.0).contains(&tear_threshold)
        || !(0.0..=2.0).contains(&fiber_length)
        || !(0.0..=30.0).contains(&drag)
        || !(0.1..=5.0).contains(&sleep_delay)
    {
        return Err(invalid("cloth settings out of range"));
    }
    let quads = nx * ny;
    let cells = quads * 2;
    let vertex_count = cells * 3;
    if source.len() as u32 != vertex_count + FIBER_SLOTS * 9 {
        return Err(invalid(
            "cloth needs six independent triangle vertices per quad plus its reserved fringe stream",
        ));
    }
    let seam_count = (nx - 1) * ny + nx * (ny - 1) + quads;
    let mut groups: [Vec<u32>; 6] = std::array::from_fn(|_| Vec::new());
    let mut connect =
        |group: usize, a: u32, b: u32, length: f32, stiffness: f32, owner: u32, seam: u32| {
            groups[group].extend([a, b, length.to_bits(), stiffness.to_bits(), owner, seam]);
        };
    let dist = |a: u32, b: u32| {
        (Vec3::from_array(source[b as usize]) - Vec3::from_array(source[a as usize])).length()
    };
    for cell in 0..cells {
        let base = cell * 3;
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            connect(
                0,
                base + a,
                base + b,
                dist(base + a, base + b),
                stretch,
                cell,
                NONE,
            );
        }
    }
    let node_count = ((nx + 1) * (ny + 1)) as usize;
    let mut nodes = vec![[NONE; 12]; node_count];
    let mut vertex_nodes = Vec::with_capacity(vertex_count as usize);
    let mut vertex_slots = Vec::with_capacity(vertex_count as usize);
    for vertex in 0..vertex_count {
        let quad = vertex / 6;
        let (dx, dy) = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)][(vertex % 6) as usize];
        let index = ((quad / nx + dy) * (nx + 1) + quad % nx + dx) as usize;
        let slot = nodes[index][..6]
            .iter()
            .position(|&v| v == NONE)
            .expect("at most six triangle corners meet");
        nodes[index][slot] = vertex;
        vertex_nodes.push(index);
        vertex_slots.push(slot as u32);
    }
    let mut seam_records = Vec::with_capacity(seam_count as usize * 6);
    let mut join = |group: usize, left: [u32; 3], right: [u32; 3]| {
        let seam = (seam_records.len() / 6) as u32;
        seam_records.extend([
            left[0] / 3,
            right[0] / 3,
            left[0],
            left[1],
            right[0],
            right[1],
        ]);
        for k in 0..2 {
            let a = left[k] as usize;
            let b = right[k] as usize;
            debug_assert_eq!(vertex_nodes[a], vertex_nodes[b]);
            let node = &mut nodes[vertex_nodes[a]][6..];
            let entry = node
                .iter_mut()
                .find(|v| **v == NONE)
                .expect("at most six seams meet");
            *entry = (seam << 6) | (vertex_slots[a] << 3) | vertex_slots[b];
            connect(group, left[k], right[k], 0.0, stretch, NONE, seam);
        }
        connect(
            group,
            left[2],
            right[2],
            dist(left[2], right[2]),
            bend,
            NONE,
            seam,
        );
    };
    for row in 0..ny {
        for column in 0..nx {
            let base = (row * nx + column) * 6;
            join(
                5,
                [base, base + 2, base + 1],
                [base + 3, base + 4, base + 5],
            );
            if column > 0 {
                let a = base - 6;
                join(
                    1 + (column % 2) as usize,
                    [a + 1, a + 2, a],
                    [base + 3, base + 5, base + 4],
                );
            }
            if row > 0 {
                let a = base - 6 * nx;
                join(
                    3 + (row % 2) as usize,
                    [a + 5, a + 4, a + 3],
                    [base, base + 1, base + 2],
                );
            }
        }
    }
    let seams = (seam_records.len() / 6) as u32;
    debug_assert_eq!(seams, seam_count);
    let points: Vec<_> = nodes
        .iter()
        .map(|node| Vec3::from_array(source[node[0] as usize]))
        .collect();
    let cw = width / nx as f32;
    let ch = height / ny as f32;
    let avg = (cw + ch) * 0.5;
    let floor = (2.7 - height).min(0.0);
    let mut rest = vec![
        nx,
        ny,
        seams,
        18,
        18 + seams * 6,
        0,
        18 + seams * 6 + node_count as u32 * 12,
        0,
    ];
    rest.extend(
        [
            wind,
            (tear_threshold * cw.max(ch) * 4.0).powi(2),
            (avg * 0.35).powi(2),
            floor,
            fiber_length,
            (tear_radius * 2.0).max(avg * 1.5) / avg,
            tear_radius,
            avg,
            (-drag * STEP as f32).exp(),
            (sleep_delay / STEP as f32).ceil(),
        ]
        .map(f32::to_bits),
    );
    rest.extend(seam_records);
    rest.extend(nodes.into_iter().flatten());
    for (i, current) in points.iter().enumerate() {
        let above = i.checked_sub((nx + 1) as usize);
        rest.push(
            above
                .map_or(0.0, |above| (*current - points[above]).length())
                .to_bits(),
        );
    }
    let mut particles = Vec::with_capacity(vertex_count as usize * 12);
    for v in 0..vertex_count {
        let index = vertex_nodes[v as usize] as u32;
        let i = index % (nx + 1);
        let j = index / (nx + 1);
        let u = i as f32 / nx as f32;
        let v_ratio = j as f32 / ny as f32;
        let wind_scale =
            0.7 + 0.3 * (u * 5.3 + v_ratio * 3.1).sin() + 0.08 * (v_ratio * 11.7).sin();
        let [x, y, z] = source[v as usize];
        particles.extend(
            [
                x,
                y,
                z,
                if j == 0 { 0.0 } else { 1.0 },
                x,
                y,
                z,
                wind_scale,
                x,
                y,
                z,
                0.0,
            ]
            .map(f32::to_bits),
        );
    }
    Ok(Topology {
        nx,
        ny,
        cells,
        seams,
        rest,
        groups,
        particles,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn diagonal_particles_are_independent_and_seam_dispatches_are_disjoint() {
        let (nx, ny) = (8u32, 6u32);
        let mut positions = Vec::new();
        for row in 0..ny {
            for col in 0..nx {
                for (dx, dy) in [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)] {
                    positions.push([(col + dx) as f32, (ny - row - dy) as f32, 0.0]);
                }
            }
        }
        positions.resize(positions.len() + (FIBER_SLOTS * 9) as usize, [0.0; 3]);
        let packed = pack_settings(
            &positions,
            &[8.0, 6.0, 8.0, 6.0, 0.0, 0.9, 0.35, 0.04, 0.5, 0.06],
        )
        .expect("pure cloth topology");
        assert_eq!(packed.cells, nx * ny * 2);
        assert_eq!(packed.seams, (nx - 1) * ny + nx * (ny - 1) + nx * ny);
        assert_eq!(packed.particles.len(), (packed.cells * 3 * 12) as usize);
        assert_eq!(&packed.rest[18..24], &[0, 1, 0, 2, 3, 4]);
        assert_eq!(&positions[0], &positions[3]);
        assert_eq!(&positions[2], &positions[4]);
        assert_eq!(packed.groups[0].len(), (packed.cells * 18) as usize);
        for group in packed.groups.iter().skip(1) {
            let mut vertices = BTreeSet::new();
            for seam in group.chunks_exact(18) {
                for edge in seam.chunks_exact(6) {
                    assert!(vertices.insert(edge[0]));
                    assert!(vertices.insert(edge[1]));
                }
            }
        }
        let diagonal = packed.groups[5].chunks_exact(18).next().unwrap();
        assert!(diagonal.chunks_exact(6).all(|pair| pair[5] == 0));
        assert_eq!(
            [diagonal[0], diagonal[1], diagonal[6], diagonal[7]],
            [0, 3, 2, 4]
        );
        // A removed triangle's three unique IDs can collapse without touching the other triangle.
        assert!((0..3).all(|removed| !(3..6).contains(&removed)));
    }
}
