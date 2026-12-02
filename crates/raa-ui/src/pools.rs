//! CPU mirrors of the packed GPU pools. An asset block holds asset-local offsets; appending it
//! to the pools rebases them (the same result as uaa's `packGrids` over all assets at once).
use raa_ui_stream::{AssetBases, AssetView, StreamError, layout as l};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Resident {
    pub bases: AssetBases,
    /// The block as received, kept so a release can compact by re-appending the survivors.
    block: Vec<u32>,
}

#[derive(Debug, Default)]
pub struct Pools {
    pub segs: Vec<u32>,
    pub cells: Vec<u32>,
    pub windings: Vec<u32>,
    pub grid_headers: Vec<u32>,
    pub paints: Vec<u32>,
    pub effects: Vec<u32>,
    assets: HashMap<u32, Resident>,
    /// Bumped by a compaction: the GPU copies must be re-uploaded in full.
    pub epoch: u32,
}

impl Pools {
    pub fn bases(&self, handle: u32) -> Option<AssetBases> {
        self.assets.get(&handle).map(|r| r.bases)
    }

    pub fn paint_records(&self) -> u32 {
        (self.paints.len() / l::PAINT_F32) as u32
    }

    pub fn len(&self) -> usize {
        self.assets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.assets.is_empty()
    }

    /// Appends (or replaces, when the handle is resident) a validated block.
    pub fn insert(&mut self, block: &[u32]) -> Result<AssetBases, StreamError> {
        let view = AssetView::parse(block)?;
        let handle = view.handle;
        if self.assets.contains_key(&handle) {
            self.assets.remove(&handle);
            self.compact();
        }
        let bases = self.append(&view);
        self.assets.insert(
            handle,
            Resident {
                bases,
                block: block.to_vec(),
            },
        );
        Ok(bases)
    }

    /// Drops an asset and compacts the pools.
    pub fn release(&mut self, handle: u32) -> bool {
        let had = self.assets.remove(&handle).is_some();
        if had {
            self.compact();
        }
        had
    }

    fn compact(&mut self) {
        let mut keep: Vec<(u32, Vec<u32>)> =
            self.assets.drain().map(|(h, r)| (h, r.block)).collect();
        keep.sort_by_key(|(h, _)| *h);
        self.segs.clear();
        self.cells.clear();
        self.windings.clear();
        self.grid_headers.clear();
        self.paints.clear();
        self.effects.clear();
        for (h, block) in keep {
            let view = AssetView::parse(&block).expect("a resident block was validated");
            let bases = self.append(&view);
            self.assets.insert(h, Resident { bases, block });
        }
        self.epoch = self.epoch.wrapping_add(1);
    }

    fn append(&mut self, v: &AssetView) -> AssetBases {
        let seg_base = (self.segs.len() / 4) as u32;
        let cells_base = self.cells.len() as u32;
        let wind_base = self.windings.len() as u32;
        let bases = AssetBases {
            grid: (self.grid_headers.len() / l::GRID_HEADER_U32) as u32,
            paint: self.paint_records(),
            effect: (self.effects.len() / l::EFFECT_F32) as u32,
        };
        self.segs.extend_from_slice(v.segs);
        self.windings.extend_from_slice(v.windings);
        self.paints.extend_from_slice(v.paints);
        self.effects.extend_from_slice(v.effects);
        let cells_at = self.cells.len();
        self.cells.extend_from_slice(v.cells);
        let first_header = self.grid_headers.len();
        self.grid_headers.extend_from_slice(v.grid_headers);
        for h in self.grid_headers[first_header..].chunks_exact_mut(l::GRID_HEADER_U32) {
            // Ranges of the asset-local block, before rebasing the header itself.
            let cs = h[l::GRID_CELL_START_OFF] as usize;
            let cg = h[l::GRID_CELL_SEGS_OFF] as usize;
            let sp = h[l::GRID_SEG_PART_OFF] as usize;
            let n_start = h[l::GRID_COLS] as usize * h[l::GRID_ROWS] as usize + 1;
            for w in &mut self.cells[cells_at + cs..cells_at + cs + n_start] {
                *w += cells_base;
            }
            for w in &mut self.cells[cells_at + cg..cells_at + sp] {
                *w += seg_base;
            }
            h[l::GRID_SEG_OFF] += seg_base;
            h[l::GRID_CELL_START_OFF] += cells_base;
            h[l::GRID_CELL_SEGS_OFF] += cells_base;
            h[l::GRID_SEG_PART_OFF] += cells_base;
            h[l::GRID_PART_RULE_OFF] += cells_base;
            h[l::GRID_WIND_OFF] += wind_base;
        }
        bases
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use raa_ui_stream::asset_header;

    /// One grid of 1x1 cells: cellStart [0, 1] (abs in cells), cellSegs [0], segPart [0], rule [1].
    pub(crate) fn block(handle: u32) -> Vec<u32> {
        let segs = vec![0, 0, 0x3f80_0000, 0x3f80_0000];
        let cells = vec![0, 1, 0, 0, 1];
        let windings = vec![0];
        let mut gh = vec![0u32; l::GRID_HEADER_U32];
        gh[l::GRID_SEG_COUNT] = 1;
        gh[l::GRID_CELL_SEGS_OFF] = 2;
        gh[l::GRID_SEG_PART_OFF] = 3;
        gh[l::GRID_PART_RULE_OFF] = 4;
        gh[l::GRID_COLS] = 1;
        gh[l::GRID_ROWS] = 1;
        gh[l::GRID_NPARTS] = 1;
        let ih = vec![0, 0, 1, 0];
        let mut paint = vec![0u32; l::PAINT_F32];
        paint[l::PAINT_STOP_COUNT] = 1.0f32.to_bits();
        let effect = vec![0u32; l::EFFECT_F32];
        let lens = [
            segs.len(),
            cells.len(),
            windings.len(),
            gh.len(),
            ih.len(),
            paint.len(),
            effect.len(),
        ];
        let mut out = asset_header(handle, u64::from(handle), lens).to_vec();
        for s in [segs, cells, windings, gh, ih, paint, effect] {
            out.extend(s);
        }
        out
    }

    #[test]
    fn second_asset_is_rebased() {
        let mut p = Pools::default();
        let a = p.insert(&block(1)).unwrap();
        let b = p.insert(&block(2)).unwrap();
        assert_eq!(
            a,
            AssetBases {
                grid: 0,
                paint: 0,
                effect: 0
            }
        );
        assert_eq!(
            b,
            AssetBases {
                grid: 1,
                paint: 1,
                effect: 1
            }
        );
        let h = &p.grid_headers[l::GRID_HEADER_U32..];
        assert_eq!(h[l::GRID_SEG_OFF], 1);
        assert_eq!(h[l::GRID_CELL_START_OFF], 5);
        assert_eq!(h[l::GRID_CELL_SEGS_OFF], 7);
        assert_eq!(h[l::GRID_PART_RULE_OFF], 9);
        // cellStart values are absolute positions in the pooled cells, cellSegs absolute segments.
        assert_eq!(p.cells[5..7], [5, 6]);
        assert_eq!(p.cells[7], 1);
    }

    #[test]
    fn release_compacts_and_reinsert_replaces() {
        let mut p = Pools::default();
        p.insert(&block(1)).unwrap();
        p.insert(&block(2)).unwrap();
        p.insert(&block(3)).unwrap();
        assert!(p.release(2));
        assert!(!p.release(2));
        assert_eq!(p.bases(1).unwrap().grid, 0);
        assert_eq!(p.bases(3).unwrap().grid, 1);
        assert_eq!(p.grid_headers.len(), 2 * l::GRID_HEADER_U32);
        assert_eq!(p.epoch, 1);
        let again = p.insert(&block(3)).unwrap();
        assert_eq!(again.grid, 1);
        assert_eq!(p.len(), 2);
    }

    #[test]
    fn invalid_block_is_refused_and_leaves_pools_untouched() {
        let mut p = Pools::default();
        let mut bad = block(1);
        bad.truncate(bad.len() - 3);
        assert!(p.insert(&bad).is_err());
        assert!(p.is_empty() && p.segs.is_empty());
    }
}
