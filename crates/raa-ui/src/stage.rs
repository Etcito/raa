//! The CPU staging of a submitted frame: validation, rebasing of the instances onto the pools and the copy of the records into
//! reused vectors. No GPU is involved, so it is testable (and its allocation behaviour is probed) without a device.
use crate::pools::Pools;
use raa_ui_stream::{
    FRAME_PAINT_BIT, FrameView, NO_PAINT, StreamError, layout as l, rebase_instance,
};

#[derive(Default)]
pub struct FrameStage {
    pub inst: Vec<u32>,
    pub glyph: Vec<u32>,
    pub paint: Vec<u32>,
    pub batches: Vec<u32>,
    pub pixel_ratio: f32,
    /// Item instances whose asset handle is not resident.
    pub missing: u32,
}

impl FrameStage {
    /// Stages a frame command buffer. Nothing is allocated once the vectors have grown to the frame's size. On error the
    /// previously staged frame is kept.
    pub fn stage(&mut self, pools: &Pools, words: &[u32]) -> Result<(), StreamError> {
        let v = FrameView::parse(words)?;
        self.inst.clear();
        self.inst.extend_from_slice(v.instances);
        let mut missing = 0;
        for inst in self.inst.chunks_exact_mut(l::INSTANCE_U32) {
            match pools.bases(inst[l::I_ASSET]) {
                Some(b) => rebase_instance(inst, b),
                None => {
                    // An empty quad draws nothing; the item loop is skipped with zero parts.
                    inst[l::I_PARTS] = 0;
                    inst[l::I_QUAD..l::I_QUAD + 4].fill(0);
                    missing += 1;
                }
            }
        }
        let paint_base = pools.paint_records();
        self.glyph.clear();
        self.glyph.extend_from_slice(v.glyphs);
        for g in self.glyph.chunks_exact_mut(l::GLYPH_U32) {
            let p = g[l::G_PAINT];
            if p != NO_PAINT && p & FRAME_PAINT_BIT != 0 {
                g[l::G_PAINT] = paint_base + (p & !FRAME_PAINT_BIT);
            }
        }
        self.paint.clear();
        self.paint.extend_from_slice(v.paints);
        self.batches.clear();
        self.batches.extend_from_slice(v.batches);
        self.pixel_ratio = v.pixel_ratio;
        self.missing = missing;
        Ok(())
    }
}
