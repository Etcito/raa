//! Rigid mesh debris on the CPU (the baseline path's `startMeshDebris` / `activateMeshDebris` / `stepMeshDebris`).
//!
//! A line-for-line port of the full engine's compute solver (`raa-js/src/api/mesh_debris.wgsl`, `integrate` and
//! `rewrite_vertices`): the same Jacobi update (every chip reads only the immutable prior pose of every other chip), the
//! same constants, sub-steps of at most 1/120 s, the same start pose of a selected cell and the same exposure rule for the
//! internal faces of resident local debris. Neighbour candidates come from a uniform grid and are visited in ascending
//! chip order, the order of the shader's loop, so the sums are formed in the same order. The only intended difference: a
//! chip whose pose moved less than `REST_EPSILON` since its last rewrite keeps its written vertices (no upload once the
//! pieces have settled).
//!
//! Debris is presentation: the host keeps gameplay (colliders, break decisions) on its side; both backends draw the same
//! pieces from the same inputs.

use raa_core::RaaError;

/// Chips one debris mesh may hold (the full engine's limit).
pub const MAX_CHIPS: usize = 1024;
/// Below this pose change (metres / quaternion units) a chip's vertices are not rewritten.
const REST_EPSILON: f32 = 1e-5;
/// Sub-steps (1 s) a chip must stay within `SLEEP_MOVE` / `SLEEP_TURN` per sub-step before it sleeps.
const SLEEP_SUBSTEPS: u16 = 120;
/// Sub-steps per `step` at most: 2 keeps 60 Hz exact (two 1/120 s sub-steps) and bounds the cost of the step after a
/// slow frame (4 doubled it, feeding the next slow frame on WebGL2 and phones).
const MAX_SUBSTEPS: u32 = 2;
const SLEEP_MOVE: f32 = 5e-5;
const SLEEP_TURN: f32 = 2e-4;
/// A moving chip wakes a sleeping one it closes on faster than this (m/s) or overlaps deeper than `WAKE_DEPTH` (m).
const WAKE_SPEED: f32 = 0.1;
const WAKE_DEPTH: f32 = 0.004;
/// Active chips up to which the pair search is a plain loop.
const BRUTE_FORCE_CHIPS: usize = 48;

fn invalid(message: &str) -> RaaError {
    RaaError::FrameGraph {
        code: "api.invalid_argument",
        message: message.to_string(),
    }
}

type V3 = [f32; 3];

fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn mul(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
fn dot(a: V3, b: V3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: V3, b: V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn length(a: V3) -> f32 {
    dot(a, a).sqrt()
}
fn clamp3(a: V3, lo: f32, hi: f32) -> V3 {
    a.map(|x| x.clamp(lo, hi))
}
fn rotate(q: [f32; 4], v: V3) -> V3 {
    let twice_cross = mul(cross([q[0], q[1], q[2]], v), 2.0);
    add(
        add(v, mul(twice_cross, q[3])),
        cross([q[0], q[1], q[2]], twice_cross),
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Pose {
    center: V3,
    radius: f32,
    rotation: [f32; 4],
    velocity: V3,
    /// 0 = dormant (resident local debris not yet released), 1 = moving.
    active: f32,
    spin: V3,
}

/// The pose of one chip, read by tests and diagnostics.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChipPose {
    pub center: [f32; 3],
    pub rotation: [f32; 4],
    pub velocity: [f32; 3],
    pub active: bool,
}

/// Buffers of the full engine's compute solver (mesh_debris.wgsl) for one state, in its layouts.
#[doc(hidden)]
pub struct ShaderInputs {
    /// 16 floats per chip: centre and radius, rotation, velocity and active flag, spin.
    pub poses: Vec<f32>,
    /// Chip vertex offsets, grouped vertex indices, initial centres (f32 bits).
    pub table: Vec<u32>,
    /// limits (4), motion (dt, floor, friction, ceiling), counts (chips, vertices, localized, refresh).
    pub params: [u32; 12],
    /// Position and normal of every vertex.
    pub rest: Vec<f32>,
    pub owners: Vec<u32>,
    pub neighbors: Vec<u32>,
    pub selection: Vec<u32>,
}

/// Rigid debris of one mesh: rest geometry, chip table, poses and the current vertex positions and normals.
pub struct CpuDebris {
    chips: usize,
    /// Rest position and normal of every vertex (the mesh at start).
    rest: Vec<[f32; 6]>,
    owners: Vec<u32>,
    /// The distinct rest vertices of each chip relative to its initial centre (`hull[hull_offsets[c]..hull_offsets[c+1]]`):
    /// the floor support of a rotated chip is their lowest point.
    hull_offsets: Vec<u32>,
    hull: Vec<V3>,
    initial: Vec<V3>,
    /// Resident local debris: the chip across each vertex's face (u32::MAX = an outer face).
    neighbors: Option<Vec<u32>>,
    poses: [Vec<Pose>; 2],
    /// Index of the latest poses in `poses`.
    current: usize,
    /// The shader's selection buffer: impact point, direction, strength and radius (8 words), then one flag per chip.
    selection: Vec<u32>,
    limits: [f32; 4],
    floor: f32,
    friction: f32,
    ceiling: f32,
    rewrite_rest: bool,
    /// Pair-search cell side: twice `small_radius` times the contact factor. Chips larger than `small_radius` (the
    /// largest tenth) are not in the grid: they are tested against every moving chip.
    cell: f32,
    small_radius: f32,
    written: Vec<Option<(V3, [f32; 4])>>,
    /// Consecutive sub-steps each chip barely moved; from `SLEEP_SUBSTEPS` on it sleeps (not integrated, velocity zero)
    /// until a moving chip presses into it.
    quiet: Vec<u16>,
    bounds: (V3, V3),
}

impl CpuDebris {
    /// Validates and starts debris for a mesh of `positions` / `normals` (one entry per vertex), with the full engine's
    /// arguments: `owners` (the chip of each vertex), `centers` (x, y, z, radius per chip), `impact` (point, direction,
    /// strength, radius, floor, friction) and, for resident local debris, `neighbors` (the chip across each vertex's face).
    pub fn new(
        positions: &[[f32; 3]],
        normals: &[[f32; 3]],
        owners: &[u32],
        centers: &[f32],
        impact: &[f32],
        neighbors: Option<&[u32]>,
    ) -> Result<Self, RaaError> {
        let vertices = positions.len();
        let chips = centers.len() / 4;
        if owners.len() != vertices
            || !(1..=MAX_CHIPS).contains(&chips)
            || centers.len() != chips * 4
            || impact.len() != 10
        {
            return Err(invalid("invalid debris owner, center or impact array length"));
        }
        let localized = neighbors.is_some();
        if let Some(n) = neighbors {
            if n.len() != vertices || n.iter().any(|&id| id != u32::MAX && id as usize >= chips) {
                return Err(invalid("invalid local debris face neighbors"));
            }
        }
        let mut centers = centers.to_vec();
        let direction: V3 = [impact[3], impact[4], impact[5]];
        let direction_len = length(direction);
        if !centers.iter().chain(impact).all(|x| x.is_finite())
            || centers.chunks_exact(4).any(|c| c[3] <= 0.0)
            || !(0.999..=1.001).contains(&direction_len)
            || impact[6] < 0.0
            || impact[7] <= 0.0
            || !(0.0..=1.0).contains(&impact[9])
        {
            return Err(invalid("invalid debris centers, radii or impact values"));
        }
        let mut groups = vec![Vec::new(); chips];
        for (vertex, (&chip, position)) in owners.iter().zip(positions).enumerate() {
            let group = groups
                .get_mut(chip as usize)
                .ok_or_else(|| invalid("unknown debris owner"))?;
            group.push(vertex as u32);
            let center = &mut centers[chip as usize * 4..][..4];
            let radius = length(sub(*position, [center[0], center[1], center[2]]));
            center[3] = center[3].max(radius);
        }
        if groups.iter().any(Vec::is_empty) {
            return Err(invalid("every debris center must own vertices"));
        }
        let initial: Vec<V3> = centers.chunks_exact(4).map(|c| [c[0], c[1], c[2]]).collect();
        let mut hull_offsets = Vec::with_capacity(chips + 1);
        let mut hull: Vec<V3> = Vec::new();
        hull_offsets.push(0u32);
        for (chip, group) in groups.iter().enumerate() {
            let mut points: Vec<[u32; 3]> = group.iter().map(|&v| positions[v as usize].map(f32::to_bits)).collect();
            points.sort_unstable();
            points.dedup();
            hull.extend(points.into_iter().map(|p| sub(p.map(f32::from_bits), initial[chip])));
            hull_offsets.push(hull.len() as u32);
        }

        // The travel box of the full engine: mesh bounds and centres, padded 8 m, above the floor.
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for p in positions.iter().chain(initial.iter()) {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let mesh_min_y = positions.iter().map(|p| p[1]).fold(f32::MAX, f32::min);
        let max_radius = centers.chunks_exact(4).map(|c| c[3]).fold(0.0, f32::max);
        let floor = impact[8];
        let travel_min = sub(lo, [8.0; 3]);
        let mut travel_max = add(hi, [8.0; 3]);
        travel_max[1] = travel_max[1].max(floor + max_radius);
        let bounds_min = sub([travel_min[0], floor.min(mesh_min_y), travel_min[2]], [max_radius; 3]);
        let bounds_max = add(travel_max, [max_radius; 3]);
        if !bounds_min.iter().chain(&bounds_max).all(|x| x.is_finite()) {
            return Err(invalid("nonfinite bounds for mesh debris"));
        }

        let mut radii: Vec<f32> = centers.chunks_exact(4).map(|c| c[3]).collect();
        radii.sort_unstable_by(f32::total_cmp);
        let small_radius = radii[(radii.len() * 9 / 10).min(radii.len() - 1)];
        let direction = mul(direction, 1.0 / direction_len);
        let point: V3 = [impact[0], impact[1], impact[2]];
        let poses: Vec<Pose> = centers
            .chunks_exact(4)
            .enumerate()
            .map(|(chip, c)| {
                let center = [c[0], c[1], c[2]];
                let offset = sub(center, point);
                let distance = length(offset);
                let radial = mul(offset, 1.0 / distance.max(0.001));
                let falloff = (1.0 - distance / impact[7]).clamp(0.0, 1.0);
                let speed = impact[6].min(45.0) * falloff.powi(2);
                let velocity = mul(
                    add(add(mul(direction, 0.68), mul(radial, 0.52)), [0.0, 0.22, 0.0]),
                    speed,
                );
                let turn = (chip as f32 * 2.399_963).sin();
                let spin = mul(
                    [radial[2] + turn, radial[0] * 0.7 - turn, -radial[0]],
                    speed.min(8.0),
                );
                Pose {
                    center,
                    radius: c[3],
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    velocity,
                    active: if localized { 0.0 } else { 1.0 },
                    spin,
                }
            })
            .collect();
        let rest: Vec<[f32; 6]> = positions
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let n = normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]);
                [p[0], p[1], p[2], n[0], n[1], n[2]]
            })
            .collect();
        Ok(Self {
            chips,
            rest,
            owners: owners.to_vec(),
            hull_offsets,
            hull,
            initial,
            neighbors: neighbors.map(<[u32]>::to_vec),
            poses: [poses.clone(), poses],
            current: 0,
            selection: vec![0; chips + 8],
            limits: [travel_min[0], travel_min[2], travel_max[0], travel_max[2]],
            floor,
            friction: impact[9],
            ceiling: travel_max[1],
            rewrite_rest: localized,
            cell: 0.67 * 2.0 * small_radius,
            small_radius,
            written: vec![None; chips],
            quiet: vec![0; chips],
            bounds: (bounds_min, bounds_max),
        })
    }

    pub fn chips(&self) -> usize {
        self.chips
    }

    pub fn localized(&self) -> bool {
        self.neighbors.is_some()
    }

    /// The box the pieces stay inside (for culling).
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        self.bounds
    }

    pub fn pose(&self, chip: usize) -> Option<ChipPose> {
        self.poses[self.current].get(chip).map(|p| ChipPose {
            center: p.center,
            rotation: p.rotation,
            velocity: p.velocity,
            active: p.active != 0.0,
        })
    }

    /// The full engine's compute inputs for the current state (the parity test runs the WGSL solver on them).
    #[doc(hidden)]
    pub fn shader_inputs(&self) -> ShaderInputs {
        let poses = self.poses[self.current]
            .iter()
            .flat_map(|p| {
                [
                    p.center[0], p.center[1], p.center[2], p.radius, p.rotation[0], p.rotation[1], p.rotation[2],
                    p.rotation[3], p.velocity[0], p.velocity[1], p.velocity[2], p.active, p.spin[0], p.spin[1],
                    p.spin[2], 0.0,
                ]
            })
            .collect();
        let mut groups = vec![Vec::new(); self.chips];
        for (vertex, &chip) in self.owners.iter().enumerate() {
            groups[chip as usize].push(vertex as u32);
        }
        let mut table = vec![0u32];
        for g in &groups {
            table.push(table.last().unwrap() + g.len() as u32);
        }
        table.extend(groups.into_iter().flatten());
        table.extend(self.initial.iter().flat_map(|c| c.map(f32::to_bits)));
        let f = f32::to_bits;
        ShaderInputs {
            poses,
            table,
            params: [
                f(self.limits[0]), f(self.limits[1]), f(self.limits[2]), f(self.limits[3]), 0, f(self.floor),
                f(self.friction), f(self.ceiling), self.chips as u32, self.rest.len() as u32,
                u32::from(self.localized()), 0,
            ],
            rest: self.rest.iter().flatten().copied().collect(),
            owners: self.owners.clone(),
            neighbors: self.neighbors.clone().unwrap_or_else(|| vec![u32::MAX]),
            selection: self.selection.clone(),
        }
    }

    /// Chips released so far.
    pub fn active_chips(&self) -> usize {
        self.poses[self.current].iter().filter(|p| p.active != 0.0).count()
    }

    /// Queues `cells` of resident local debris for release at the next step, with the full engine's impact (10 floats).
    pub fn activate(&mut self, cells: &[u32], impact: &[f32]) -> Result<(), RaaError> {
        if !self.localized() {
            return Err(invalid("mesh has no resident local debris"));
        }
        if impact.len() != 10
            || !impact.iter().all(|value| value.is_finite())
            || impact[6] < 0.0
            || impact[7] <= 0.0
            || cells.is_empty()
            || cells.iter().any(|&cell| cell as usize >= self.chips)
            || !(0.999..=1.001).contains(&length([impact[3], impact[4], impact[5]]))
        {
            return Err(invalid("invalid local debris selection or impact"));
        }
        self.selection.iter_mut().for_each(|w| *w = 0);
        for &cell in cells {
            self.selection[cell as usize + 8] = 1;
        }
        for (word, value) in self.selection.iter_mut().zip(&impact[..8]) {
            *word = value.to_bits();
        }
        self.rewrite_rest = true;
        Ok(())
    }

    /// Advances the debris by `dt_seconds` (in [0, 0.1]). Returns the chips whose pose changed (all of them after a
    /// release of resident cells; empty when nothing moved).
    pub fn step(&mut self, dt_seconds: f32) -> Result<Vec<u32>, RaaError> {
        if !dt_seconds.is_finite() || !(0.0..=0.1).contains(&dt_seconds) {
            return Err(invalid("debris timestep must be finite and in [0, 0.1] seconds"));
        }
        if dt_seconds == 0.0 {
            return Ok(Vec::new());
        }
        // 120 Hz like the shader, at most MAX_SUBSTEPS per call: a slow frame (a phone) takes longer sub-steps instead of
        // more of them, so the solver's cost per frame stays bounded (debris motion is visual only; 1/60 s is exact).
        let substeps = ((dt_seconds * 120.0).ceil() as u32).min(MAX_SUBSTEPS);
        let dt = dt_seconds / substeps as f32;
        let refresh = self.localized() && self.rewrite_rest;
        self.rewrite_rest = false;
        for _ in 0..substeps {
            self.integrate(dt);
        }
        Ok(self.changed(refresh))
    }

    fn start_pose(s: &[u32], pose: Pose, chip: usize) -> Pose {
        let f = |i: usize| f32::from_bits(s[i]);
        let point = [f(0), f(1), f(2)];
        let direction = [f(3), f(4), f(5)];
        let strength = f(6);
        let radius = f(7);
        let offset = sub(pose.center, point);
        let distance = length(offset);
        let radial = mul(offset, 1.0 / distance.max(0.001));
        let falloff = (1.0 - distance / radius).clamp(0.0, 1.0);
        let speed = strength.min(45.0) * falloff * falloff;
        let velocity = mul(
            add(add(mul(direction, 0.68), mul(radial, 0.52)), [0.0, 0.22, 0.0]),
            speed,
        );
        let turn = (chip as f32 * 2.399_963).sin();
        let spin = mul(
            [radial[2] + turn, radial[0] * 0.7 - turn, -radial[0]],
            speed.min(8.0),
        );
        Pose {
            velocity,
            active: 1.0,
            spin,
            ..pose
        }
    }

    fn integrate(&mut self, dt: f32) {
        let mut next = std::mem::take(&mut self.poses[1 - self.current]);
        let previous: &[Pose] = &self.poses[self.current];
        let moving: Vec<u32> = (0..self.chips as u32)
            .filter(|&i| previous[i as usize].active != 0.0)
            .collect();
        // Neighbour positions the shader compares against: the prior centre advanced by the prior velocity.
        let predicted = |o: usize| add(previous[o].center, mul(previous[o].velocity, dt));
        let small = self.small_radius;
        let grid = (moving.len() > BRUTE_FORCE_CHIPS && self.cell > 0.0).then(|| {
            let mut cells: Vec<(u64, u32)> = moving
                .iter()
                .filter(|&&o| previous[o as usize].radius <= small)
                .map(|&o| (cell_key(predicted(o as usize), self.cell, [0, 0, 0]), o))
                .collect();
            cells.sort_unstable();
            let big: Vec<u32> = moving.iter().copied().filter(|&o| previous[o as usize].radius > small).collect();
            (cells, big)
        });
        let mut candidates: Vec<u32> = Vec::new();
        let mut mask = vec![0u64; self.chips.div_ceil(64)];
        let mut wake: Vec<usize> = Vec::new();
        for chip in 0..self.chips {
            let mut pose = previous[chip];
            if pose.active == 0.0 {
                if self.selection[chip + 8] == 0 {
                    next[chip] = pose;
                    continue;
                }
                pose = Self::start_pose(&self.selection, pose, chip);
            }
            if self.quiet[chip] >= SLEEP_SUBSTEPS {
                next[chip] = Pose { velocity: [0.0; 3], spin: [0.0; 3], ..pose };
                continue;
            }
            let mut velocity = mul(add(pose.velocity, [0.0, -9.81 * dt, 0.0]), (-0.45 * dt).exp());
            let mut spin = mul(pose.spin, (-0.6 * dt).exp());
            let mut center = add(pose.center, mul(velocity, dt));
            let mut correction = [0.0f32; 3];
            let mut impulse = [0.0f32; 3];
            let radius = pose.radius;

            let others: &[u32] = match &grid {
                None => &moving,
                // A large chip can touch chips beyond the neighbouring cells: it is tested against every moving chip.
                Some(_) if radius > small => &moving,
                Some((cells, big)) => {
                    // Candidates as bits of a chip mask, read back in ascending chip order (the shader's loop order).
                    let (mut lo, mut hi) = (usize::MAX, 0usize);
                    let mut mark = |o: u32| {
                        let w = o as usize >> 6;
                        mask[w] |= 1u64 << (o & 63);
                        lo = lo.min(w);
                        hi = hi.max(w);
                    };
                    big.iter().for_each(|&o| mark(o));
                    for dz in -1..=1 {
                        for dy in -1..=1 {
                            for dx in -1..=1 {
                                let key = cell_key(center, self.cell, [dx, dy, dz]);
                                let start = cells.partition_point(|&(k, _)| k < key);
                                cells[start..].iter().take_while(|&&(k, _)| k == key).for_each(|&(_, o)| mark(o));
                            }
                        }
                    }
                    candidates.clear();
                    if lo <= hi {
                        for (w, word) in mask[lo..=hi].iter_mut().enumerate() {
                            let mut bits = std::mem::take(word);
                            while bits != 0 {
                                candidates.push(((lo + w) << 6) as u32 + bits.trailing_zeros());
                                bits &= bits - 1;
                            }
                        }
                    }
                    &candidates
                }
            };
            for &other in others {
                let other = other as usize;
                if other == chip {
                    continue;
                }
                let neighbor = previous[other];
                let sum_radius = 0.67 * (radius + neighbor.radius);
                let separation = sub(center, add(neighbor.center, mul(neighbor.velocity, dt)));
                let distance2 = dot(separation, separation);
                if distance2 < sum_radius * sum_radius {
                    let distance = distance2.sqrt();
                    let fallback = if chip > other { 1.0 } else { -1.0 };
                    let direction = if distance > 1e-6 {
                        mul(separation, 1.0 / distance.max(1e-6))
                    } else {
                        [fallback, 0.0, 0.0]
                    };
                    correction = add(correction, mul(direction, (sum_radius - distance - 0.002).max(0.0) * 0.22));
                    let closing = dot(sub(velocity, neighbor.velocity), direction);
                    impulse = sub(impulse, mul(direction, closing.min(0.0) * 0.42));
                    if self.quiet[other] >= SLEEP_SUBSTEPS && (closing < -WAKE_SPEED || sum_radius - distance - 0.002 > WAKE_DEPTH) {
                        wake.push(other);
                    }
                }
            }
            center = add(center, clamp3(correction, -0.15, 0.15));
            velocity = add(velocity, clamp3(impulse, -7.0, 7.0));

            let q = pose.rotation;
            let qv = [q[0], q[1], q[2]];
            let d = add(mul(spin, q[3]), cross(spin, qv));
            let derivative = [d[0], d[1], d[2], -dot(spin, qv)];
            let mut rotation = [0.0f32; 4];
            for k in 0..4 {
                rotation[k] = q[k] + derivative[k] * (0.5 * dt);
            }
            let norm = (rotation.iter().map(|x| x * x).sum::<f32>()).sqrt();
            rotation = rotation.map(|x| x / norm);

            // The lowest rotated hull vertex settles on the floor (narrow slices included).
            let mut support = 0.0f32;
            for &point in &self.hull[self.hull_offsets[chip] as usize..self.hull_offsets[chip + 1] as usize] {
                support = support.min(rotate(rotation, point)[1]);
            }
            if center[1] + support < self.floor {
                center[1] = self.floor - support;
                let bounce = if velocity[1] < -0.8 { 0.21 } else { 0.0 };
                velocity[1] = velocity[1].max(-velocity[1] * bounce);
                let drag = (-(2.0 + (18.0 - 2.0) * self.friction) * dt).exp();
                velocity[0] *= drag;
                velocity[2] *= drag;
                spin = mul(spin, drag);
            }
            let cx = center[0].clamp(self.limits[0], self.limits[2]);
            let cz = center[2].clamp(self.limits[1], self.limits[3]);
            if center[0] != cx {
                velocity[0] = 0.0;
            }
            if center[2] != cz {
                velocity[2] = 0.0;
            }
            if center[1] > self.ceiling {
                velocity[1] = velocity[1].min(0.0);
            }
            center = [cx, center[1].min(self.ceiling), cz];
            let still = length(sub(center, pose.center)) < SLEEP_MOVE
                && rotation.iter().zip(&q).all(|(a, b)| (a - b).abs() < SLEEP_TURN);
            self.quiet[chip] = if still { self.quiet[chip] + 1 } else { 0 };
            if self.quiet[chip] >= SLEEP_SUBSTEPS {
                velocity = [0.0; 3];
                spin = [0.0; 3];
            }
            next[chip] = Pose {
                center,
                radius,
                rotation,
                velocity,
                active: 1.0,
                spin,
            };
        }
        for chip in wake {
            self.quiet[chip] = 0;
        }
        self.poses[1 - self.current] = next;
        self.current = 1 - self.current;
    }

    /// Chips whose pose moved more than `REST_EPSILON` since they were last reported (all of them on `refresh`).
    fn changed(&mut self, refresh: bool) -> Vec<u32> {
        let poses = &self.poses[self.current];
        let mut out = Vec::new();
        for (chip, pose) in poses.iter().enumerate() {
            let dirty = refresh
                || (pose.active != 0.0
                    && match self.written[chip] {
                        None => true,
                        Some((c, q)) => {
                            length(sub(c, pose.center)) > REST_EPSILON
                                || q.iter().zip(&pose.rotation).any(|(a, b)| (a - b).abs() > REST_EPSILON)
                        }
                    });
            if dirty {
                self.written[chip] = Some((pose.center, pose.rotation));
                out.push(chip as u32);
            }
        }
        out
    }

    /// The rigid transform of a chip (column-major 4x4): rest vertex `v` is drawn at `center + rotate(q, v - initial)`.
    pub fn chip_matrix(&self, chip: usize) -> [f32; 16] {
        let p = &self.poses[self.current][chip];
        let [x, y, z, w] = p.rotation;
        let r = [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)],
            [2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)],
            [2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)],
        ];
        let t = sub(p.center, rotate(p.rotation, self.initial[chip]));
        [
            r[0][0], r[0][1], r[0][2], 0.0, r[1][0], r[1][1], r[1][2], 0.0, r[2][0], r[2][1], r[2][2], 0.0, t[0], t[1],
            t[2], 1.0,
        ]
    }

    /// Position and normal of every vertex for the current poses, as the full engine's `rewrite_vertices` leaves its
    /// vertex stream (internal faces of unbroken resident cells collapsed to the cell centre).
    pub fn surface(&self) -> Vec<[f32; 6]> {
        let poses = &self.poses[self.current];
        (0..self.rest.len())
            .map(|index| {
                let chip = self.owners[index] as usize;
                let pose = poses[chip];
                let initial = self.initial[chip];
                let r = self.rest[index];
                let mut position = add(pose.center, rotate(pose.rotation, sub([r[0], r[1], r[2]], initial)));
                if let Some(neighbors) = &self.neighbors {
                    let neighbor = neighbors[index];
                    if pose.active == 0.0 && neighbor != u32::MAX && poses[neighbor as usize].active == 0.0 {
                        position = initial;
                    }
                }
                let normal = rotate(pose.rotation, [r[3], r[4], r[5]]);
                [position[0], position[1], position[2], normal[0], normal[1], normal[2]]
            })
            .collect()
    }
}

fn cell_key(p: V3, side: f32, offset: [i32; 3]) -> u64 {
    const BIAS: i64 = 1 << 20;
    let mut key = 0u64;
    for k in 0..3 {
        let c = ((p[k] / side).floor() as i64 + i64::from(offset[k])).clamp(-BIAS + 1, BIAS - 1) + BIAS;
        key = (key << 21) | c as u64;
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `n`×`n` unit cubes of side `s` in a row along x, each a chip of 36 vertices (non-indexed), resting at height `y`.
    fn cubes(n: usize, s: f32, y: f32) -> (Vec<V3>, Vec<V3>, Vec<u32>, Vec<f32>) {
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut owners = Vec::new();
        let mut centers = Vec::new();
        let faces: [(V3, V3, V3); 6] = [
            ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            ([0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]),
        ];
        for chip in 0..n {
            let c = [chip as f32 * s, y, 0.0];
            for (nrm, u, v) in faces {
                let corner = |a: f32, b: f32| add(c, mul(add(add(nrm, mul(u, a)), mul(v, b)), s * 0.5));
                for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                    positions.push(corner(a, b));
                    normals.push(nrm);
                    owners.push(chip as u32);
                }
            }
            centers.extend([c[0], c[1], c[2], 0.01]);
        }
        (positions, normals, owners, centers)
    }

    #[test]
    fn a_burst_falls_and_settles_on_the_floor() {
        let (p, n, o, c) = cubes(4, 0.2, 1.0);
        let impact = [0.3, 1.0, -0.2, 0.0, 0.0, 1.0, 6.0, 1.5, 0.0, 0.5];
        let mut d = CpuDebris::new(&p, &n, &o, &c, &impact, None).unwrap();
        assert_eq!(d.active_chips(), 4);
        for _ in 0..240 {
            d.step(1.0 / 30.0).unwrap();
        }
        for chip in 0..4 {
            let pose = d.pose(chip).unwrap();
            // Resting on the floor: the centre is at least half a side (rotated: between 0.1 and 0.18) above it.
            assert!(pose.center[1] > 0.09 && pose.center[1] < 0.2, "chip {chip} at {:?}", pose.center);
            assert!(length(pose.velocity) < 0.05, "chip {chip} still moving {:?}", pose.velocity);
        }
        // Settled: a further step rewrites nothing.
        assert!(d.step(1.0 / 30.0).unwrap().is_empty());
        let lowest = d.surface().iter().map(|v| v[1]).fold(f32::MAX, f32::min);
        assert!(lowest > -0.01, "a vertex sank below the floor: {lowest}");
    }

    #[test]
    fn resident_local_debris_releases_only_selected_cells_and_hides_internal_faces() {
        let (p, n, o, c) = cubes(3, 0.2, 1.0);
        // Cube faces at +x of chip 0 / -x of chip 1 and +x of chip 1 / -x of chip 2 are internal.
        let mut neighbors = vec![u32::MAX; p.len()];
        for (i, &chip) in o.iter().enumerate() {
            let face = (i % 36) / 6;
            if face == 0 && chip < 2 {
                neighbors[i] = chip + 1;
            }
            if face == 1 && chip > 0 {
                neighbors[i] = chip - 1;
            }
        }
        let rest = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.5];
        let mut d = CpuDebris::new(&p, &n, &o, &c, &rest, Some(&neighbors)).unwrap();
        assert_eq!(d.active_chips(), 0);
        let changed = d.step(1.0 / 120.0).unwrap();
        assert_eq!(changed, vec![0, 1, 2], "the first step reports every dormant chip");
        // Chip 1's -x face (vertices 36+6..36+12) collapses to its centre.
        assert_eq!(&d.surface()[42][..3], &[0.2, 1.0, 0.0]);
        let impact = [0.2, 1.0, -0.1, 0.0, 0.0, 1.0, 5.0, 1.0, 0.0, 0.5];
        d.activate(&[2], &impact).unwrap();
        d.step(1.0 / 30.0).unwrap();
        assert_eq!(d.active_chips(), 1);
        assert!(d.pose(2).unwrap().active && !d.pose(1).unwrap().active);
        // Chip 1's +x face is exposed now: back at rest geometry, not collapsed.
        let v = d.surface()[36];
        assert!((v[0] - 0.3).abs() < 1e-6, "{v:?}");
        // Unselected chips never move.
        for _ in 0..60 {
            d.step(1.0 / 30.0).unwrap();
        }
        assert_eq!(d.pose(0).unwrap().center, [0.0, 1.0, 0.0]);
        assert!(d.pose(2).unwrap().center[1] < 0.2);
    }

    #[test]
    fn chip_matrices_place_the_rest_vertices_like_the_surface() {
        let (p, n, o, c) = cubes(5, 0.2, 1.0);
        let impact = [0.3, 1.0, -0.2, 0.0, 0.0, 1.0, 6.0, 1.5, 0.0, 0.5];
        let mut d = CpuDebris::new(&p, &n, &o, &c, &impact, None).unwrap();
        for _ in 0..20 {
            d.step(1.0 / 30.0).unwrap();
        }
        let surface = d.surface();
        for (i, v) in p.iter().enumerate() {
            let m = d.chip_matrix(o[i] as usize);
            for k in 0..3 {
                let x = m[k] * v[0] + m[4 + k] * v[1] + m[8 + k] * v[2] + m[12 + k];
                assert!((x - surface[i][k]).abs() < 1e-5, "vertex {i} axis {k}: {x} vs {}", surface[i][k]);
            }
        }
    }

    #[test]
    fn the_grid_search_matches_the_plain_loop() {
        // 120 chips (above the plain-loop threshold) in a dense cluster.
        let (p, n, o, c) = cubes(120, 0.05, 0.5);
        let impact = [3.0, 0.5, 0.0, 0.0, 1.0, 0.0, 4.0, 8.0, 0.0, 0.5];
        let mut grid = CpuDebris::new(&p, &n, &o, &c, &impact, None).unwrap();
        let mut plain = CpuDebris::new(&p, &n, &o, &c, &impact, None).unwrap();
        plain.cell = 0.0; // disables the grid
        for _ in 0..90 {
            grid.step(1.0 / 60.0).unwrap();
            plain.step(1.0 / 60.0).unwrap();
        }
        for chip in 0..120 {
            assert_eq!(grid.pose(chip), plain.pose(chip), "chip {chip}");
        }
    }

    /// A collapsing pier like the game's (720 chips, a tenth of them large): mean and worst step times.
    /// `cargo test --release -p raa-baseline --lib heap_timing -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn heap_timing() {
        let (mut p, mut n, mut o, mut c) = (vec![], vec![], vec![], vec![]);
        let mut chip = 0u32;
        for y in 0..20 {
            for x in 0..6 {
                for z in 0..6 {
                    let (cp, cn, _, cc) = cubes(1, 0.1, 0.05 + y as f32 * 0.1);
                    let off = [x as f32 * 0.1, 0.0, z as f32 * 0.1];
                    p.extend(cp.iter().map(|v| add(*v, off)));
                    n.extend(cn);
                    o.extend(std::iter::repeat_n(chip, 36));
                    c.extend([cc[0] + off[0], cc[1], cc[2] + off[2], if chip % 10 == 0 { 0.25 } else { 0.01 }]);
                    chip += 1;
                }
            }
        }
        let impact = [0.3, 1.2, -0.3, 0.0, 0.0, 1.0, 9.0, 1.6, 0.0, 0.6];
        let mut d = CpuDebris::new(&p, &n, &o, &c, &impact, None).unwrap();
        let (mut total, mut worst, mut integrate) = (0.0f64, 0.0f64, 0.0f64);
        for _ in 0..150 {
            let t = std::time::Instant::now();
            for _ in 0..4 {
                d.integrate(1.0 / 120.0);
            }
            integrate += t.elapsed().as_secs_f64() * 1000.0;
            d.changed(false);
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            total += ms;
            worst = worst.max(ms);
        }
        eprintln!(
            "720 chips: mean {:.3} ms (integrate {:.3}), worst {:.3} ms per 1/30 s step",
            total / 150.0,
            integrate / 150.0,
            worst
        );
    }

    #[test]
    fn invalid_arguments_are_refused_like_the_full_engine() {
        let (p, n, o, c) = cubes(2, 0.2, 1.0);
        let bad_dir = [0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 0.5];
        assert!(CpuDebris::new(&p, &n, &o, &c, &bad_dir, None).is_err());
        let ok = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.5];
        assert!(CpuDebris::new(&p, &n, &o[1..], &c, &ok, None).is_err());
        let mut d = CpuDebris::new(&p, &n, &o, &c, &ok, None).unwrap();
        assert!(d.activate(&[0], &ok).is_err(), "a burst has no resident cells");
        assert!(d.step(0.2).is_err());
        assert!(d.step(0.0).unwrap().is_empty());
    }
}
