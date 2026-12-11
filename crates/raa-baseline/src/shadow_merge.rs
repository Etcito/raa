//! Merged static shadow casters (ARCHITECTURE.md S52.4). The shadow passes draw one call per (mesh, sub-mesh) of the
//! casters they see; a level built of many distinct static meshes pays one GL draw (and its vertex attribute setup)
//! per mesh in every shadow map. Unskinned opaque casters whose world transform, mesh and casting sub-meshes have not
//! changed for `STABLE_FRAMES` frames are copied, transformed to world space, into position-only vertex and index
//! buffers grouped by world cells of `CELL_M` metres; a shadow map then draws a cell's members in one call per run of
//! members still valid (the cell's bounding sphere culls it against the map's volume, as an instance's sphere does).
//!
//! A member that moves, is hidden or removed, changes mesh or stops casting is no longer drawn from its cell from the
//! very frame it changes (the cell is drawn around it) and falls back to the per-instance path; a cell with such gaps
//! for `STABLE_FRAMES` frames, and the cell of an instance that has become stable, is rebuilt. Rebuilds are budgeted
//! (`end_frame`'s vertex budget, at least one cell per frame) so neither the level's first frames nor a door opening
//! cause a hitch; the first frames draw every caster per instance until its cell is built. A built cell larger than
//! the budget is rebuilt only once a quarter of its members are gone or `JOIN_REBUILD` casters wait to join it: a
//! broken door or a remeshed pier in a big hall stays a gap (and a per-instance draw) instead of a whole-cell rebuild.
//!
//! The shadow pipelines have no fragment stage and no culling (no alpha test, no face culling: every opaque caster
//! uses the same state), so merging changes no shadow map texel beyond float rounding of the CPU world transform.
//! The GPU payload `G` is generic so this bookkeeping is tested without a device.

use std::sync::Arc;

/// Side of a merge cell (m).
pub(crate) const CELL_M: f32 = 16.0;
/// Frames an instance keeps its transform, mesh and casting sub-meshes before it joins a cell, and frames a cell keeps
/// a gap (a changed member) before it is rebuilt.
pub(crate) const STABLE_FRAMES: u32 = 30;
/// Meshes with more vertices stay on the per-instance path (one draw each anyway: merging them saves little).
pub(crate) const MAX_MEMBER_VERTICES: usize = 65_536;
/// Vertices one cell holds at most (further candidates of the cell stay per instance).
pub(crate) const MAX_CELL_VERTICES: usize = 262_144;
/// World vertices transformed per frame by cell rebuilds (at least one cell is rebuilt per frame).
pub(crate) const BUILD_VERTICES_PER_FRAME: usize = 65_536;
/// Stable casters waiting to join a built cell larger than the frame's budget that make it rebuild (fewer stay per
/// instance).
pub(crate) const JOIN_REBUILD: usize = 16;
/// Bytes of all merged cells (positions and indices).
pub(crate) const MERGED_BYTES_CAP: usize = 48 << 20;
/// Bytes of the CPU copies of mesh positions and indices the cells are built from.
pub(crate) const SOURCE_BYTES_CAP: usize = 48 << 20;

/// The CPU copy of an unskinned mesh a cell is built from: positions, indices and each sub-mesh's index range.
pub(crate) struct ShadowSource {
    positions: Vec<[f32; 3]>,
    indices: Vec<u32>,
    subs: Vec<(u32, u32)>,
}

impl ShadowSource {
    /// None when the mesh is too large, has more than 64 sub-meshes or an index or range out of bounds.
    pub(crate) fn new(positions: &[[f32; 3]], indices: &[u32], subs: Vec<(u32, u32)>) -> Option<Self> {
        let n = positions.len();
        if n == 0 || n > MAX_MEMBER_VERTICES || subs.len() > 64 || indices.iter().any(|&i| i as usize >= n) {
            return None;
        }
        if subs.iter().any(|&(f, c)| u64::from(f) + u64::from(c) > indices.len() as u64) {
            return None;
        }
        Some(Self {
            positions: positions.to_vec(),
            indices: indices.to_vec(),
            subs,
        })
    }

    pub(crate) fn bytes(&self) -> usize {
        self.positions.len() * 12 + self.indices.len() * 4 + self.subs.len() * 8
    }
}

/// What a member was merged with: its world transform (bits), mesh generation and casting sub-meshes (bit per sub).
#[derive(Clone, PartialEq, Eq, Debug)]
pub(crate) struct MemberState {
    pub world: [u32; 16],
    pub mesh: u64,
    pub mask: u64,
}

impl MemberState {
    pub(crate) fn new(world_cols: &[[f32; 4]; 4], mesh: u64, mask: u64) -> Self {
        let mut w = [0u32; 16];
        for (k, x) in world_cols.iter().flatten().enumerate() {
            w[k] = x.to_bits();
        }
        Self { world: w, mesh, mask }
    }

    fn col(&self, c: usize) -> [f32; 3] {
        [0, 1, 2].map(|r| f32::from_bits(self.world[c * 4 + r]))
    }
}

#[derive(Default, Clone)]
struct Track {
    state: Option<MemberState>,
    stable: u32,
    /// The cap refused this state (no rebuild request until the state changes).
    refused: bool,
    /// The cell (key) and state this instance is merged with.
    merged: Option<([i32; 3], MemberState)>,
    /// The frame `visit` found it merged and unchanged (drawn from its cell this frame).
    seen: u64,
}

struct Member {
    instance: u32,
    state: MemberState,
    source: Arc<ShadowSource>,
    first: u32,
    count: u32,
}

/// One built cell: its GPU buffers, bounding sphere and members (contiguous index ranges in member order).
pub(crate) struct Cell<G> {
    pub key: [i32; 3],
    pub gpu: G,
    pub center: [f32; 3],
    pub radius: f32,
    members: Vec<Member>,
    bytes: usize,
    /// Consecutive frames with a gap.
    bad: u32,
}

/// One merged shadow draw: indices `first..first + count` of cell `cell`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MergedDraw {
    pub cell: u32,
    pub first: u32,
    pub count: u32,
}

/// The CPU data of one cell build, handed to the upload callback with the cell's previous payload (reusable buffers).
pub(crate) struct CellData<'a> {
    /// World positions, 3 floats per vertex.
    pub positions: &'a [f32],
    pub indices: &'a [u32],
}

pub(crate) struct ShadowMerge<G> {
    tracks: Vec<Track>,
    cells: Vec<Cell<G>>,
    frame: u64,
    candidates: Vec<([i32; 3], u32, MemberState, Arc<ShadowSource>)>,
    bytes: usize,
    scratch_pos: Vec<f32>,
    scratch_idx: Vec<u32>,
    /// Cells built so far, and members not drawn from their cell in the last frame (gaps).
    rebuilds: u32,
    gaps: u32,
}

impl<G> Default for ShadowMerge<G> {
    fn default() -> Self {
        Self {
            tracks: Vec::new(),
            cells: Vec::new(),
            frame: 0,
            candidates: Vec::new(),
            bytes: 0,
            scratch_pos: Vec::new(),
            scratch_idx: Vec::new(),
            rebuilds: 0,
            gaps: 0,
        }
    }
}

pub(crate) fn cell_key(center: [f32; 3]) -> [i32; 3] {
    center.map(|x| {
        let k = (x / CELL_M).floor();
        if k.is_finite() { k.clamp(-1e6, 1e6) as i32 } else { 0 }
    })
}

impl<G> ShadowMerge<G> {
    pub(crate) fn begin_frame(&mut self) {
        self.frame += 1;
        self.candidates.clear();
    }

    /// One visible unskinned caster this frame (`instance` its 0-based index, `center` its world bounding centre).
    /// Returns true when it is drawn from its cell this frame (the caller skips its per-instance shadow draws).
    pub(crate) fn visit(
        &mut self,
        instance: usize,
        state: MemberState,
        center: [f32; 3],
        source: &Arc<ShadowSource>,
    ) -> bool {
        if self.tracks.len() <= instance {
            self.tracks.resize_with(instance + 1, Track::default);
        }
        let t = &mut self.tracks[instance];
        if t.state.as_ref() == Some(&state) {
            t.stable = t.stable.saturating_add(1);
        } else {
            t.state = Some(state.clone());
            t.stable = 0;
            t.refused = false;
        }
        if t.merged.as_ref().is_some_and(|(_, s)| *s == state) {
            t.seen = self.frame;
            return true;
        }
        if t.stable >= STABLE_FRAMES && !t.refused {
            self.candidates
                .push((cell_key(center), instance as u32, state, source.clone()));
        }
        false
    }

    fn member_valid(tracks: &[Track], frame: u64, key: [i32; 3], m: &Member) -> bool {
        tracks.get(m.instance as usize).is_some_and(|t| {
            t.seen == frame && t.merged.as_ref().is_some_and(|(k, s)| *k == key && *s == m.state)
        })
    }

    /// Rebuilds the cells that need it within `budget` world vertices (at least one cell), uploading each through
    /// `upload(data, previous payload)`. Returns the cells rebuilt.
    pub(crate) fn end_frame(
        &mut self,
        budget: usize,
        mut upload: impl FnMut(CellData<'_>, Option<G>) -> G,
    ) -> u32 {
        let frame = self.frame;
        // This frame's candidates by cell: (count, vertices).
        let mut joining: Vec<([i32; 3], usize, usize)> = Vec::new();
        for (key, _, _, source) in &self.candidates {
            match joining.iter_mut().find(|j| j.0 == *key) {
                Some(j) => {
                    j.1 += 1;
                    j.2 += source.positions.len();
                }
                None => joining.push((*key, 1, source.positions.len())),
            }
        }
        let mut dirty: Vec<[i32; 3]> = Vec::new();
        self.gaps = 0;
        for cell in &mut self.cells {
            let tracks = &self.tracks;
            let gaps = cell
                .members
                .iter()
                .filter(|m| !Self::member_valid(tracks, frame, cell.key, m))
                .count();
            self.gaps += gaps as u32;
            if gaps == 0 {
                cell.bad = 0;
            } else {
                cell.bad = cell.bad.saturating_add(1);
            }
            let vertices: usize = cell.members.iter().map(|m| m.source.positions.len()).sum();
            let (joins, join_vertices) = joining
                .iter()
                .find(|j| j.0 == cell.key)
                .map_or((0, 0), |j| (j.1, j.2));
            let gapped = cell.bad >= STABLE_FRAMES;
            if !gapped && joins == 0 {
                continue;
            }
            // A rebuild that fits one frame's budget is done at once. A larger cell (a level's big hall) is rebuilt
            // only when it has degraded enough to matter: a quarter of its members gone, or JOIN_REBUILD casters
            // waiting to join; a hidden door or a remeshed pier stays a gap or a per-instance draw meanwhile (a
            // whole-cell rebuild cost a phone 15-20 ms in one frame).
            let cheap = vertices + join_vertices <= budget;
            let heavy = (gapped && gaps * 4 >= cell.members.len()) || joins >= JOIN_REBUILD;
            if cheap || heavy {
                dirty.push(cell.key);
            }
        }
        // Candidates of a cell not built yet build it.
        for (key, _, _) in &joining {
            if !self.cells.iter().any(|c| c.key == *key) {
                dirty.push(*key);
            }
        }
        if dirty.is_empty() {
            return 0;
        }
        dirty.sort_unstable();
        dirty.dedup();
        let mut spent = 0usize;
        let mut built = 0u32;
        for key in dirty {
            if built > 0 && spent >= budget {
                break;
            }
            spent += self.rebuild(key, &mut upload);
            built += 1;
        }
        self.rebuilds = self.rebuilds.wrapping_add(built);
        built
    }

    /// Rebuilds cell `key` from its valid members and this frame's candidates; returns the vertices transformed.
    fn rebuild(&mut self, key: [i32; 3], upload: &mut impl FnMut(CellData<'_>, Option<G>) -> G) -> usize {
        let frame = self.frame;
        let at = self.cells.iter().position(|c| c.key == key);
        let mut chosen: Vec<(u32, MemberState, Arc<ShadowSource>)> = Vec::new();
        let mut vertices = 0usize;
        let mut bytes = 0usize;
        if let Some(i) = at {
            let cell = &self.cells[i];
            for m in &cell.members {
                if Self::member_valid(&self.tracks, frame, key, m) {
                    vertices += m.source.positions.len();
                    bytes += Self::member_bytes(&m.source, m.state.mask);
                    chosen.push((m.instance, m.state.clone(), m.source.clone()));
                }
            }
        }
        let old_bytes = at.map_or(0, |i| self.cells[i].bytes);
        let others = self.bytes - old_bytes;
        let mut candidates: Vec<usize> = (0..self.candidates.len())
            .filter(|&c| self.candidates[c].0 == key)
            .collect();
        candidates.sort_by_key(|&c| self.candidates[c].1);
        for c in candidates {
            let (_, inst, state, source) = &self.candidates[c];
            let b = Self::member_bytes(source, state.mask);
            if vertices + source.positions.len() > MAX_CELL_VERTICES || others + bytes + b > MERGED_BYTES_CAP {
                if let Some(t) = self.tracks.get_mut(*inst as usize) {
                    t.refused = true;
                }
                continue;
            }
            vertices += source.positions.len();
            bytes += b;
            chosen.push((*inst, state.clone(), source.clone()));
        }
        // Old members no longer merged here (a member merged since with another cell keeps that cell).
        if let Some(i) = at {
            for m in &self.cells[i].members {
                if let Some(t) = self.tracks.get_mut(m.instance as usize) {
                    if t.merged.as_ref().is_some_and(|(k, _)| *k == key) {
                        t.merged = None;
                    }
                }
            }
        }
        if chosen.is_empty() {
            if let Some(i) = at {
                let cell = self.cells.swap_remove(i);
                self.bytes -= cell.bytes;
            }
            return 0;
        }
        let mut pos = std::mem::take(&mut self.scratch_pos);
        let mut idx = std::mem::take(&mut self.scratch_idx);
        pos.clear();
        idx.clear();
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        let mut members = Vec::with_capacity(chosen.len());
        for (inst, state, source) in chosen {
            let base = (pos.len() / 3) as u32;
            let (c0, c1, c2, c3) = (state.col(0), state.col(1), state.col(2), state.col(3));
            for p in &source.positions {
                let w = [0, 1, 2].map(|k| c0[k] * p[0] + c1[k] * p[1] + c2[k] * p[2] + c3[k]);
                for k in 0..3 {
                    lo[k] = lo[k].min(w[k]);
                    hi[k] = hi[k].max(w[k]);
                }
                pos.extend_from_slice(&w);
            }
            let first = idx.len() as u32;
            for (s, &(f, c)) in source.subs.iter().enumerate() {
                if state.mask & (1u64 << s) != 0 {
                    idx.extend(source.indices[f as usize..(f + c) as usize].iter().map(|i| i + base));
                }
            }
            let count = idx.len() as u32 - first;
            if let Some(t) = self.tracks.get_mut(inst as usize) {
                t.merged = Some((key, state.clone()));
            }
            members.push(Member {
                instance: inst,
                state,
                source,
                first,
                count,
            });
        }
        let center = [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k]));
        let radius = 0.5 * ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
        let bytes = pos.len() * 4 + idx.len() * 4;
        let prev = at.map(|i| self.cells.swap_remove(i));
        let prev_gpu = prev.map(|c| {
            self.bytes -= c.bytes;
            c.gpu
        });
        let gpu = upload(
            CellData {
                positions: &pos,
                indices: &idx,
            },
            prev_gpu,
        );
        self.bytes += bytes;
        self.cells.push(Cell {
            key,
            gpu,
            center,
            radius,
            members,
            bytes,
            bad: 0,
        });
        let n = pos.len() / 3;
        self.scratch_pos = pos;
        self.scratch_idx = idx;
        n
    }

    fn member_bytes(source: &ShadowSource, mask: u64) -> usize {
        let indices: u32 = source
            .subs
            .iter()
            .enumerate()
            .filter(|(s, _)| mask & (1u64 << s) != 0)
            .map(|(_, &(_, c))| c)
            .sum();
        source.positions.len() * 12 + indices as usize * 4
    }

    /// The merged draws of one shadow map: every cell `test(center, radius)` accepts, as runs of members drawn from it
    /// this frame.
    pub(crate) fn draws(&self, test: impl Fn([f32; 3], f32) -> bool, out: &mut Vec<MergedDraw>) {
        out.clear();
        for (ci, cell) in self.cells.iter().enumerate() {
            if !test(cell.center, cell.radius) {
                continue;
            }
            let mut run: Option<MergedDraw> = None;
            for m in &cell.members {
                if !Self::member_valid(&self.tracks, self.frame, cell.key, m) {
                    out.extend(run.take());
                    continue;
                }
                match &mut run {
                    Some(r) if r.first + r.count == m.first => r.count += m.count,
                    _ => {
                        out.extend(run.take());
                        run = Some(MergedDraw {
                            cell: ci as u32,
                            first: m.first,
                            count: m.count,
                        });
                    }
                }
            }
            out.extend(run.take().filter(|r| r.count > 0));
        }
        out.retain(|d| d.count > 0);
    }

    pub(crate) fn cell(&self, i: u32) -> Option<&Cell<G>> {
        self.cells.get(i as usize)
    }

    /// Built cells, their members, cells built so far and members not drawn from their cell last frame.
    pub(crate) fn counts(&self) -> (u32, u32, u32, u32) {
        (
            self.cells.len() as u32,
            self.cells.iter().map(|c| c.members.len() as u32).sum(),
            self.rebuilds,
            self.gaps,
        )
    }

    /// Drops every cell (shadows turned off): the instances keep their stability counts.
    pub(crate) fn clear(&mut self) {
        self.cells.clear();
        self.bytes = 0;
        for t in &mut self.tracks {
            t.merged = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unit cube's 8 corners and 12 triangles.
    fn cube() -> Arc<ShadowSource> {
        let p: Vec<[f32; 3]> = (0..8)
            .map(|i| [(i & 1) as f32, ((i >> 1) & 1) as f32, ((i >> 2) & 1) as f32])
            .collect();
        let idx: Vec<u32> = (0..36).map(|i| (i * 5 % 8) as u32).collect();
        Arc::new(ShadowSource::new(&p, &idx, vec![(0, 36)]).unwrap())
    }

    fn at(x: f32, z: f32) -> [[f32; 4]; 4] {
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [x, 0.0, z, 1.0]]
    }

    /// Per-instance shadow draws of one frame: every unmerged caster is its own draw (distinct meshes).
    struct Scene {
        merge: ShadowMerge<usize>,
        sources: Vec<Arc<ShadowSource>>,
        worlds: Vec<[[f32; 4]; 4]>,
        visible: Vec<bool>,
        uploads: usize,
        budget: usize,
    }

    impl Scene {
        fn new(n: usize) -> Self {
            Self {
                merge: ShadowMerge::default(),
                sources: (0..n).map(|_| cube()).collect(),
                // A 10 x 10 grid 4 m apart: 40 m x 40 m, a few cells.
                worlds: (0..n).map(|i| at((i % 10) as f32 * 4.0, (i / 10) as f32 * 4.0)).collect(),
                visible: vec![true; n],
                uploads: 0,
                budget: BUILD_VERTICES_PER_FRAME,
            }
        }

        /// One frame; returns (per-instance draws, merged draws).
        fn frame(&mut self) -> (usize, usize) {
            self.merge.begin_frame();
            let mut single = 0;
            for i in 0..self.sources.len() {
                if !self.visible[i] {
                    continue;
                }
                let w = self.worlds[i];
                let state = MemberState::new(&w, i as u64 + 1, 1);
                let centre = [w[3][0] + 0.5, 0.5, w[3][2] + 0.5];
                if !self.merge.visit(i, state, centre, &self.sources[i]) {
                    single += 1;
                }
            }
            let uploads = &mut self.uploads;
            self.merge.end_frame(self.budget, |data, prev| {
                assert_eq!(data.positions.len() % 3, 0);
                assert!(data.indices.iter().all(|&i| (i as usize) < data.positions.len() / 3));
                *uploads += 1;
                prev.unwrap_or(0) + 1
            });
            let mut out = Vec::new();
            self.merge.draws(|_, _| true, &mut out);
            (single, out.len())
        }
    }

    #[test]
    fn many_static_meshes_merge_into_a_few_cell_draws() {
        let mut s = Scene::new(100);
        let (before, merged) = s.frame();
        assert_eq!((before, merged), (100, 0), "every caster is drawn alone at first");
        for _ in 0..STABLE_FRAMES {
            s.frame();
        }
        let (single, merged) = s.frame();
        let (cells, members, _, _) = s.merge.counts();
        assert_eq!(single, 0, "every stable caster is drawn from its cell");
        assert_eq!(members, 100);
        // 40 m x 40 m over 16 m cells: 3 x 3 cells, one draw each.
        assert_eq!(cells, 9);
        assert_eq!(merged, 9, "100 shadow draws become {merged}");
        // Steady state: nothing rebuilt.
        let uploads = s.uploads;
        for _ in 0..3 * STABLE_FRAMES {
            assert_eq!(s.frame(), (0, 9));
        }
        assert_eq!(s.uploads, uploads);
    }

    #[test]
    fn a_moved_member_falls_back_at_once_and_its_cell_is_rebuilt_later() {
        let mut s = Scene::new(100);
        for _ in 0..=STABLE_FRAMES + 1 {
            s.frame();
        }
        assert_eq!(s.frame(), (0, 9));
        // Instance 11 (cell (0, 0, 0), not its first nor last member) moves: drawn per instance from the same frame,
        // its old geometry never drawn again (its cell splits into two runs around the gap).
        s.worlds[11] = at(4.0, 5.0);
        assert_eq!(s.frame(), (1, 10));
        // Keeps moving: stays per instance, the gap stays.
        for k in 0..STABLE_FRAMES as usize - 2 {
            s.worlds[11] = at(4.0, 5.0 + k as f32 * 0.01);
            assert_eq!(s.frame(), (1, 10));
        }
        // At rest: the gapped cell is rebuilt without it, then the instance joins a cell again once stable.
        for _ in 0..3 * STABLE_FRAMES {
            s.frame();
        }
        assert_eq!(s.frame(), (0, 9));
        assert_eq!(s.merge.counts().0, 9);
        assert_eq!(s.merge.counts().1, 100);
        // A hidden member is never drawn from its cell either.
        s.visible[55] = false;
        assert_eq!(s.frame(), (0, 10));
        for _ in 0..STABLE_FRAMES + 1 {
            s.frame();
        }
        assert_eq!(s.frame(), (0, 9));
        assert_eq!(s.merge.counts().0, 9);
        assert_eq!(s.merge.counts().1, 99);
    }

    #[test]
    fn a_cell_over_the_budget_keeps_small_gaps_and_rebuilds_when_degraded() {
        let mut s = Scene::new(100);
        for _ in 0..=STABLE_FRAMES + 1 {
            s.frame();
        }
        assert_eq!(s.frame(), (0, 9));
        // Every built cell is now larger than one frame's budget (a big hall on a phone).
        s.budget = 1;
        let uploads = s.uploads;
        // A hidden member (a broken door) and a moved one (a remeshed pier) in cell (0, 0, 0): gaps and one
        // per-instance draw, never a whole-cell rebuild.
        s.visible[1] = false;
        s.worlds[11] = at(4.0, 5.0);
        for _ in 0..3 * STABLE_FRAMES {
            assert_eq!(s.frame(), (1, 11));
        }
        assert_eq!(s.uploads, uploads, "no rebuild for two of the cell's 16 members");
        // A quarter of the cell's members gone: rebuilt once, the moved member joins with it.
        for i in [2, 3, 12] {
            s.visible[i] = false;
        }
        for _ in 0..STABLE_FRAMES + 1 {
            s.frame();
        }
        assert_eq!(s.uploads, uploads + 1);
        assert_eq!(s.frame(), (0, 9));
        assert_eq!(s.merge.counts().1, 96);
    }

    #[test]
    fn rebuilds_are_budgeted() {
        let mut s = Scene::new(100);
        for _ in 0..STABLE_FRAMES {
            s.frame();
        }
        assert_eq!(s.merge.counts().0, 0);
        // A budget of one vertex: one cell per frame.
        s.merge.begin_frame();
        for i in 0..100 {
            let w = s.worlds[i];
            s.merge.visit(i, MemberState::new(&w, i as u64 + 1, 1), [w[3][0] + 0.5, 0.5, w[3][2] + 0.5], &s.sources[i]);
        }
        assert_eq!(s.merge.end_frame(1, |_, _| 0), 1);
        assert_eq!(s.merge.counts().0, 1);
    }

    #[test]
    fn world_positions_and_runs() {
        let src = cube();
        let mut m: ShadowMerge<(Vec<f32>, Vec<u32>)> = ShadowMerge::default();
        let w = at(2.0, 3.0);
        for _ in 0..=STABLE_FRAMES {
            m.begin_frame();
            m.visit(0, MemberState::new(&w, 1, 1), [2.5, 0.5, 3.5], &src);
            m.end_frame(usize::MAX, |d, _| (d.positions.to_vec(), d.indices.to_vec()));
        }
        let cell = m.cell(0).expect("built");
        assert_eq!(&cell.gpu.0[21..24], &[3.0, 1.0, 4.0], "corner 7 in world space");
        assert_eq!(cell.gpu.1.len(), 36);
        assert!((cell.radius - 3f32.sqrt() / 2.0).abs() < 1e-5);
    }
}
