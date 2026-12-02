//! The CPU side of `uiSubmitFrame` (`FrameStage`) allocates nothing once its vectors have grown: probed with a counting allocator,
//! no GPU involved.
use raa_ui::{Pools, stage::FrameStage};
use raa_ui_stream::{FrameLayout, FrameWriter, layout as l};
use std::alloc::{Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct Counting;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
unsafe impl std::alloc::GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static A: Counting = Counting;

#[test]
fn staging_a_frame_does_not_allocate_after_the_first() {
    let layout = FrameLayout {
        max_batches: 8,
        max_instances: 64,
        max_glyphs: 64,
        max_paints: 4,
    };
    let mut words = vec![0u32; layout.words()];
    let mut w = FrameWriter::begin(&mut words, layout, [800.0, 600.0], 2.0).unwrap();
    for i in 0..40 {
        let (_, r) = w.instance().unwrap();
        r[l::I_ASSET] = 9; // not resident: counted as missing, still staged
        r[l::I_GRID] = i;
    }
    for _ in 0..30 {
        w.glyph().unwrap();
    }
    w.batch(l::BATCH_ITEMS, 0, 0, 40, [0, 0, 800, 600]).unwrap();
    w.batch(l::BATCH_TEXT, 0, 0, 30, [0, 0, 800, 600]).unwrap();
    w.finish();
    let pools = Pools::default();
    let mut stage = FrameStage::default();
    stage.stage(&pools, &words).unwrap();
    let before = ALLOCS.load(Ordering::Relaxed);
    for _ in 0..1000 {
        stage.stage(&pools, &words).unwrap();
    }
    assert_eq!(
        ALLOCS.load(Ordering::Relaxed) - before,
        0,
        "staging allocated"
    );
    assert_eq!(stage.missing, 40);
}
