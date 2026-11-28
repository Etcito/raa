//! Per-view camera transforms and Halton jitter for the last submitted scene frame.
use raa_math::Mat4;

pub(crate) const MAX_VIEWS: usize = 4;
#[derive(Copy, Clone, Debug, PartialEq)]
pub(crate) struct CameraHistory {
    pub previous_view_proj: Mat4,
    pub unjittered_view_proj: Mat4,
    pub current_jitter: [f32; 2],
    pub previous_jitter: [f32; 2],
    pub history_valid: bool,
    pub jitter_mode_changed: bool,
    pub frame_index: u64,
}

#[derive(Copy, Clone, Debug)]
struct Pending(Mat4, [f32; 2], (u32, u32), bool);

#[derive(Copy, Clone, Debug, Default)]
struct ViewSlot {
    committed: Option<Pending>,
    pending: Option<Pending>,
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct FrameHistory {
    slots: [ViewSlot; MAX_VIEWS],
    frame_index: u64,
    /// Length of the Halton jitter cycle (`JITTER_PHASES` at 1:1, longer when upscaling).
    pub(crate) jitter_phases: u32,
}

/// Jitter cycle length of a 1:1 temporal resolve.
pub(crate) const JITTER_PHASES: u32 = 8;

/// The jitter cycle for a scene rendered at `render` and resolved to `display`: 8 samples per
/// display pixel, so 8 x (display / render area) phases when upscaling (18 at 0.67), at most 64.
pub(crate) fn jitter_phases(render: (u32, u32), display: (u32, u32)) -> u32 {
    jitter_phases_for(jitter_period(), render, display)
}

/// [`jitter_phases`] for an explicit 1:1 base: `base` x (display / render area), at most 64; an odd
/// base (the interlaced lighting's coprime period) keeps an odd upscaled cycle.
pub(crate) fn jitter_phases_for(base: u32, render: (u32, u32), display: (u32, u32)) -> u32 {
    let base = base.clamp(1, 64);
    if render.0 == 0 || render.1 == 0 || (display.0 <= render.0 && display.1 <= render.1) {
        return base;
    }
    let area = (display.0 as f64 / render.0 as f64) * (display.1 as f64 / render.1 as f64);
    let n = ((base as f64 * area).ceil() as u32).clamp(base, 64);
    if !base.is_multiple_of(2) && n.is_multiple_of(2) {
        if n < 64 { n + 1 } else { 63 }
    } else {
        n
    }
}

impl FrameHistory {
    #[allow(clippy::new_without_default)]
    pub(crate) fn new() -> Self {
        FrameHistory {
            slots: [ViewSlot::default(); MAX_VIEWS],
            frame_index: 0,
            jitter_phases: JITTER_PHASES,
        }
    }

    /// Opens scene invocation `frame_index`; prior pending state is discarded.
    pub(crate) fn begin(&mut self, frame_index: u64) {
        self.frame_index = frame_index;
        for slot in &mut self.slots {
            slot.pending = None;
        }
    }

    /// Returns this view's history and records pending state; committed state is untouched.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &mut self,
        view: usize,
        view_proj: Mat4,
        unjittered_view_proj: Mat4,
        size: (u32, u32),
        jitter_consumer: bool,
        discontinuity: bool,
    ) -> CameraHistory {
        let jitter = frame_jitter(self.frame_index, size, jitter_consumer, self.jitter_phases);
        let slot = &mut self.slots[view];
        let valid = !discontinuity
            && slot
                .committed
                .is_some_and(|c| c.2 == size && c.3 == jitter_consumer);
        let mut history = CameraHistory {
            previous_view_proj: view_proj,
            unjittered_view_proj,
            current_jitter: jitter,
            previous_jitter: jitter,
            history_valid: false,
            jitter_mode_changed: slot.committed.is_some_and(|c| c.3 != jitter_consumer),
            frame_index: self.frame_index,
        };
        if let Some(Pending(proj, previous_jitter, _, _)) = slot.committed.filter(|_| valid) {
            history.previous_view_proj = proj;
            history.previous_jitter = previous_jitter;
            history.history_valid = true;
        }
        slot.pending = Some(Pending(view_proj, jitter, size, jitter_consumer));
        history
    }

    /// Commits only `view`; other views keep their last submitted history.
    pub(crate) fn submitted(&mut self, view: usize) {
        let slot = &mut self.slots[view];
        if let Some(pending) = slot.pending.take() {
            slot.committed = Some(pending);
        }
    }

    pub(crate) fn finish(&mut self) {
        for slot in &mut self.slots {
            slot.pending = None;
        }
    }

    pub(crate) fn suspend(&mut self, view: usize) {
        self.slots[view] = ViewSlot::default();
    }
}

fn halton(mut index: u32, base: u32) -> f32 {
    let (mut fraction, mut result) = (1.0f32, 0.0f32);
    while index > 0 {
        fraction /= base as f32;
        result += fraction * (index % base) as f32;
        index /= base;
    }
    result
}

/// Pixel offsets are Y down and NDC is Y up, so the vertical component is negated.
fn pixel_offset_to_ndc(offset: [f32; 2], size: (u32, u32)) -> [f32; 2] {
    [
        2.0 * offset[0] / size.0.max(1) as f32,
        -2.0 * offset[1] / size.1.max(1) as f32,
    ]
}

/// Base length of the Halton jitter sequence at 1:1 (default `JITTER_PHASES` = 8). The interlaced
/// lighting visits a pixel every 8 frames (4 phases x 2): with a period of 8 every visit of a pixel
/// has the SAME sub-pixel offset, so its lighting samples can never be supersampled in time. An odd
/// period (15 while `pass.lighting.reconstruct` is installed) gives every pixel all the offsets of
/// the sequence. The upscaled cycle of [`jitter_phases`] scales this base.
static JITTER_PERIOD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(JITTER_PHASES);

/// Sets the base length of the jitter sequence (clamped to 1..=64).
pub fn set_jitter_period(period: u32) {
    JITTER_PERIOD.store(period.clamp(1, 64), std::sync::atomic::Ordering::Relaxed);
}

/// The base length of the jitter sequence.
pub fn jitter_period() -> u32 {
    JITTER_PERIOD.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn frame_jitter(frame_index: u64, size: (u32, u32), jitter_consumer: bool, phases: u32) -> [f32; 2] {
    if !jitter_consumer {
        return [0.0; 2];
    }
    let sample = (frame_index % phases.max(1) as u64) as u32 + 1;
    let offset = [halton(sample, 2) - 0.5, halton(sample, 3) - 0.5];
    pixel_offset_to_ndc(offset, size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use raa_math::Vec3;

    const F: &str = include_str!("../tests/fixtures/frame-history.txt");
    const S: (u32, u32) = (1280, 720);

    #[test]
    fn jitter_cycle_grows_with_the_upscale_area() {
        assert_eq!(jitter_phases((1920, 1080), (1920, 1080)), JITTER_PHASES);
        assert_eq!(jitter_phases((1286, 724), (1920, 1080)), 18);
        assert_eq!(jitter_phases((960, 540), (1920, 1080)), 32);
        assert_eq!(jitter_phases((100, 100), (1920, 1080)), 64);
        assert_eq!(frame_jitter(18, S, true, 18), frame_jitter(0, S, true, 18));
        assert_ne!(frame_jitter(8, S, true, 18), frame_jitter(0, S, true, 18));
        // The reconstruct node's odd base period stays odd (coprime with the 8-frame visit).
        assert_eq!(jitter_phases_for(15, (1920, 1080), (1920, 1080)), 15);
        assert_eq!(jitter_phases_for(15, (1286, 724), (1920, 1080)), 35);
        assert_eq!(jitter_phases_for(15, (100, 100), (1920, 1080)), 63);
    }

    fn close(a: [f32; 2], b: [f32; 2]) -> bool {
        (a[0] - b[0]).abs() <= 1e-7 && (a[1] - b[1]).abs() <= 1e-7
    }

    fn shift(x: f32) -> Mat4 {
        Mat4::from_translation(Vec3::new(x, 0.0, 0.0))
    }

    fn jit(m: Mat4, j: [f32; 2]) -> Mat4 {
        let mut s = Mat4::IDENTITY;
        s.cols[3] = [j[0], j[1], 0.0, 1.0];
        s * m
    }

    fn cycle(
        h: &mut FrameHistory,
        i: u64,
        p: (usize, Mat4, (u32, u32), bool, bool),
        ok: bool,
    ) -> CameraHistory {
        let (v, m, sz, c, d) = p;
        h.begin(i);
        let r = h.prepare(v, m, m, sz, c, d);
        if ok {
            h.submitted(v);
        }
        h.finish();
        r
    }

    #[test]
    fn halton_samples_match_fixture() {
        let (mut hs, mut nd) = ([[0.0; 2]; 8], [[0.0; 2]; 8]);
        let mut seen = 0u16;
        for l in F.lines() {
            let f: Vec<_> = l.split_whitespace().collect();
            if f.len() < 4 || f[0] == "#" {
                continue;
            }
            let i = f[1].parse::<usize>().unwrap() - 1;
            let v = [f[2].parse::<f32>().unwrap(), f[3].parse::<f32>().unwrap()];
            if f[0] == "halton" {
                hs[i] = v;
                seen |= 1 << i;
            } else {
                nd[i] = v;
                seen |= 1 << (i + 8);
            }
        }
        assert_eq!(seen, u16::MAX);
        for i in 0..8 {
            let s = [halton(i as u32 + 1, 2), halton(i as u32 + 1, 3)];
            assert!(close(hs[i], s));
            assert!(close(nd[i], frame_jitter(i as u64, S, true, JITTER_PHASES)));
        }
        assert!(close(
            pixel_offset_to_ndc([1.0, 1.0], (100, 50)),
            [0.02, -0.04]
        ));
        assert!(close(
            pixel_offset_to_ndc([-1.0, -1.0], (100, 50)),
            [-0.02, 0.04]
        ));
    }

    #[test]
    fn history_invalidates_on_initial_resize_jitter_change_cut_and_suspension() {
        let mut h = FrameHistory::new();
        let m = Mat4::IDENTITY;
        let mut f = |i, sz, c, d| cycle(&mut h, i, (0, m, sz, c, d), true).history_valid;
        assert!(!f(0, S, false, false));
        assert!(f(1, S, false, false));
        assert!(!f(2, (1024, 768), false, false));
        assert!(f(3, (1024, 768), false, false));
        assert!(!f(4, (1024, 768), true, false));
        assert!(f(5, (1024, 768), true, false));
        assert!(!f(6, (1024, 768), true, true));
        assert!(f(7, (1024, 768), true, false));
        h.suspend(0);
        assert!(!cycle(&mut h, 9, (0, m, (1024, 768), true, false), true).history_valid);
    }

    #[test]
    fn aborted_retry_reads_last_submitted_transform_and_reuses_jitter() {
        let mut history = FrameHistory::new();
        let submitted = shift(1.0);
        let aborted = shift(2.0);
        let retry = shift(3.0);
        cycle(&mut history, 0, (0, submitted, S, true, false), true);
        history.submitted(0);
        let pending = cycle(&mut history, 1, (0, aborted, S, true, false), false);
        let accepted = cycle(&mut history, 1, (0, retry, S, true, false), true);
        assert_eq!(pending.current_jitter, accepted.current_jitter);
        assert_eq!(accepted.previous_view_proj, submitted);
        let next = history.prepare(0, submitted, submitted, S, true, false);
        assert_eq!(next.previous_view_proj, retry);
    }

    #[test]
    fn history_removes_jitter() {
        let mut h = FrameHistory::new();
        let (u0, u1) = (shift(1.0), shift(2.0));
        h.begin(0);
        let a = h.prepare(0, jit(u0, frame_jitter(0, S, true, JITTER_PHASES)), u0, S, true, false);
        assert!(!a.history_valid && a.unjittered_view_proj == u0);
        assert_eq!(a.previous_view_proj, jit(u0, a.current_jitter));
        assert_eq!(a.previous_jitter, a.current_jitter);
        h.submitted(0);
        h.finish();
        h.begin(1);
        let b = h.prepare(0, jit(u1, frame_jitter(1, S, true, JITTER_PHASES)), u1, S, true, false);
        assert!(b.history_valid && b.unjittered_view_proj == u1);
        assert_eq!(b.previous_view_proj, jit(u0, a.current_jitter));
        assert_eq!(b.previous_jitter, a.current_jitter);
        assert_ne!(b.current_jitter, b.previous_jitter);
    }

    #[test]
    fn pending_and_viewports_commit_only_submitted_views() {
        let mut h = FrameHistory::new();
        let (a0, b0, a1, b1) = (shift(1.0), shift(2.0), shift(3.0), shift(4.0));
        let (a2, b2) = (shift(5.0), shift(6.0));
        let t = (640, 360);
        h.begin(0);
        assert!(!h.prepare(0, a0, a0, S, false, false).history_valid);
        assert!(!h.prepare(1, b0, b0, t, false, false).history_valid);
        h.submitted(0);
        h.submitted(1);
        h.finish();
        h.begin(1);
        h.prepare(0, a1, a1, S, false, false);
        h.prepare(1, b1, b1, t, false, false);
        h.submitted(0);
        h.finish();
        h.begin(2);
        assert_eq!(h.prepare(0, a2, a2, S, false, false).previous_view_proj, a1);
        assert_eq!(h.prepare(1, b2, b2, t, false, false).previous_view_proj, b0);
    }

    #[test]
    fn jitter_is_zero_without_a_consumer() {
        let mut h = FrameHistory::new();
        let p = (0, Mat4::IDENTITY, S, false, false);
        let a = cycle(&mut h, 0, p, true);
        assert_eq!([a.current_jitter, a.previous_jitter], [[0.0; 2]; 2]);
    }
}
