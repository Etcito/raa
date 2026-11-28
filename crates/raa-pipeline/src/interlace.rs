//! The 30 Hz half-resolution lighting cadence of forward lightingOutput "layers-interlaced".
//!
//! raa-lit writes one [`LightingInterlace`] per scene frame into the
//! [`LightingResources`](crate::LightingResources) (`set_interlace`) before the pipeline
//! prepares, and the passes that only feed the lighting signals read it in their record
//! (`LightingResources::interlace`): on a G frame they record nothing and leave their (bound,
//! published) outputs as they were.

/// Phase (px, py) of lighting frame `i = n / 2`, indexed by `i % 4`: the pixel of each 2x2
/// block whose signals an R frame evaluates.
pub const INTERLACE_PHASES: [[u32; 2]; 4] = [[0, 0], [1, 1], [1, 0], [0, 1]];

/// Where and how often the forward evaluates the sun visibility s in "layers-interlaced".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShadowRate {
    /// At the phase pixel of an R frame, like AO and irradiance (1/2 resolution, 30 Hz).
    #[default]
    Phase,
    /// At every pixel of an R frame (full resolution, 30 Hz). Word bit 6.
    Real,
    /// At every pixel of every frame (full resolution, 60 Hz). A G frame samples the cascade
    /// maps its R frame rendered (raa-shadow keeps their matrices) and the contact shadow of the
    /// frame (`shadow.contact` runs on G frames). Word bits 6 and 7.
    Every,
}

/// Where and how often the forward evaluates the probe irradiance E (with its weight w).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IrradianceRate {
    /// At the phase pixel of an R frame (1/2 resolution, 30 Hz).
    #[default]
    Phase30,
    /// At the phase pixel of every frame (1/2 resolution, 60 Hz interlaced): a G frame samples
    /// [`LightingInterlace::phase`], the R phase two lighting frames ahead, so any four
    /// consecutive frames starting on an R frame visit the four pixels of a block. The DDGI
    /// screen resolve runs on G frames. Word bit 8.
    Phase60,
    /// At every pixel of every frame (full resolution, 60 Hz): the DDGI screen resolve runs at
    /// scale 1 on every frame. Word bit 9.
    Full,
}

/// The signal rates of forward "layers-interlaced", set on the lit renderer by
/// pass.lighting.reconstruct (`LitRenderer::set_interlace_signals`). AO stays at the phase
/// pixel of R frames in every combination.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterlaceSignals {
    pub shadow: ShadowRate,
    pub irradiance: IrradianceRate,
}

/// When one pass records: on frames `n % period == phase` (period 1 = every frame). On the other
/// frames the pass records nothing and its published output is held (its consumers read the
/// last recorded one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassSchedule {
    /// 1, 2 or 4.
    pub period: u32,
    /// 0..period.
    pub phase: u32,
}

impl Default for PassSchedule {
    fn default() -> PassSchedule {
        PassSchedule { period: 1, phase: 0 }
    }
}

impl PassSchedule {
    /// The schedule with `period` clamped to 1..=4 and `phase` wrapped into it.
    pub fn new(period: u32, phase: u32) -> PassSchedule {
        let period = period.clamp(1, 4);
        PassSchedule { period, phase: phase % period }
    }
    /// Whether the pass records on real frame `frame`.
    pub fn runs(&self, frame: u64) -> bool {
        self.period <= 1 || frame % u64::from(self.period) == u64::from(self.phase)
    }
}

/// The per-pass temporal schedules of a recipe (graph node `pass.schedule`, set on the lit
/// renderer by `LitRenderer::set_pass_schedules`). They apply in every forward lighting output:
/// a frame off a pass's schedule sets the matching `skip_*` flag of [`LightingInterlace`],
/// whatever reads the pass (the recipe author's choice), on top of the G-frame skips of
/// "layers-interlaced". Different phases stagger the passes over the frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassSchedules {
    /// `shadow.csm` cascades (the hero layers always render; matrices frozen while held).
    pub cascades: PassSchedule,
    /// `shadow.csm` renders one cascade per frame in turn (each cascade every N frames, the
    /// same work every frame) instead of all of them on the frames of `cascades`.
    pub cascades_round_robin: bool,
    /// Primary `ao.gtao`.
    pub ao: PassSchedule,
    /// Primary `shadow.contact`.
    pub contact: PassSchedule,
    /// `gi.ddgi` screen resolve (the probe update is time-sliced by its own `budgetMs`).
    pub gi_resolve: PassSchedule,
    /// `gi.ddgi` probe update: its time-sliced batches (budgetMs) only start on frames of this
    /// schedule, so the update bursts land on the frames the recipe leaves light.
    pub gi_update: PassSchedule,
    /// The camera `forward` pass in lightingOutput "combined" (with its contributors, the sky
    /// background among them). Off its schedule the scene colour is not rendered: the prepass
    /// still gives the frame's depth and motion and `taa` outputs its history reprojected by
    /// them ([`LightingInterlace::skip_forward`]), so the graph needs a `pass.taa`.
    pub forward: PassSchedule,
}

impl PassSchedules {
    /// Every pass on every frame.
    pub fn is_default(&self) -> bool {
        *self == PassSchedules::default()
    }
}

/// The interlace state of one frame. `Default` is the mode off (nothing skipped).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightingInterlace {
    /// The forward pass is in lightingOutput "layers-interlaced" (msaa 1).
    pub enabled: bool,
    /// The real-frame counter n of the frame (the lit scene frame index, which advances only
    /// on submitted frames).
    pub frame: u64,
    /// G frame: `shadow.csm` renders its hero layers only (no cascade).
    pub skip_cascades: bool,
    /// G frame: the primary `shadow.contact` records nothing.
    pub skip_contact: bool,
    /// G frame: the primary `ao.gtao` records nothing.
    pub skip_ao: bool,
    /// G frame: `gi.ddgi` skips its screen resolve (the probe update still runs).
    pub skip_gi_resolve: bool,
    /// The signal rates of the mode (default with the mode off).
    pub signals: InterlaceSignals,
    /// The period of the forward's pass schedule (1 without one): `taa` weights a rendered
    /// scene colour by it, since its history is reprojected that many times per new sample.
    pub forward_period: u32,
    /// `shadow.csm` renders only cascade `frame % cascade count` this frame.
    pub cascade_round_robin: bool,
    /// A pass schedule keeps the DDGI probe update batch off this frame.
    pub hold_gi_update: bool,
    /// A pass schedule skips the camera forward: `taa` reprojects its history instead of
    /// resolving a new scene colour.
    pub skip_forward: bool,
    /// A pass schedule holds the AO of the previous frame (rendered one frame ago): lookups
    /// reproject the fragment into that frame ([`held_word`](Self::held_word) bit 0).
    pub reproject_ao: bool,
    /// Same for the contact shadow (bit 1).
    pub reproject_contact: bool,
    /// Same for the DDGI screen resolve (bit 2).
    pub reproject_gi: bool,
}

impl LightingInterlace {
    /// The state of frame `n` in the given mode, nothing skipped yet (raa-lit sets the
    /// `skip_*` flags of a G frame from the enabled consumers).
    pub fn new(enabled: bool, frame: u64) -> LightingInterlace {
        LightingInterlace {
            enabled,
            frame,
            ..LightingInterlace::default()
        }
    }

    /// [`new`](Self::new) with the given signal rates (ignored with the mode off).
    pub fn with_signals(enabled: bool, frame: u64, signals: InterlaceSignals) -> LightingInterlace {
        LightingInterlace {
            signals: if enabled { signals } else { InterlaceSignals::default() },
            ..LightingInterlace::new(enabled, frame)
        }
    }

    /// Adds the skips of the per-pass `schedules` on this frame (they hold with the mode off).
    pub fn with_schedules(mut self, schedules: PassSchedules) -> LightingInterlace {
        self.skip_cascades |= !schedules.cascades.runs(self.frame);
        self.skip_ao |= !schedules.ao.runs(self.frame);
        self.skip_contact |= !schedules.contact.runs(self.frame);
        self.skip_gi_resolve |= !schedules.gi_resolve.runs(self.frame);
        self.skip_forward = !self.enabled && !schedules.forward.runs(self.frame);
        self.forward_period = if self.enabled { 1 } else { schedules.forward.period.max(1) };
        self.hold_gi_update = !schedules.gi_update.runs(self.frame);
        self.cascade_round_robin = !self.enabled && schedules.cascades_round_robin;
        // Reconstruction of a held screen-space signal: when it was rendered on the previous
        // frame, the lookup goes through `previous_view_proj` (exact for static geometry).
        // "layers-interlaced" keeps its own reconstruction (pass.lighting.reconstruct).
        let previous = self.frame.checked_sub(1);
        let fresh = |s: PassSchedule| previous.is_some_and(|n| s.runs(n));
        self.reproject_ao = !self.enabled && self.skip_ao && fresh(schedules.ao);
        self.reproject_contact = !self.enabled && self.skip_contact && fresh(schedules.contact);
        self.reproject_gi = !self.enabled && self.skip_gi_resolve && fresh(schedules.gi_resolve);
        self
    }
    /// `FrameGpu.reserved2[0].y` (u32 bits): bit 0 the AO texture, bit 1 the contact shadow
    /// texture, bit 2 the DDGI screen resolve is the previous frame's and is read at the fragment's previous pixel.
    pub fn held_word(&self) -> u32 {
        u32::from(self.reproject_ao)
            | (u32::from(self.reproject_contact) << 1)
            | (u32::from(self.reproject_gi) << 2)
    }
    /// R frame (n even): the forward evaluates the signals at the phase pixels.
    pub fn real(&self) -> bool {
        self.frame & 1 == 0
    }

    /// G frame of the mode: no signal is evaluated.
    pub fn generated(&self) -> bool {
        self.enabled && !self.real()
    }

    /// The phase (px, py) the frame samples: lighting frame i = n / 2 uses phase i % 4; a G
    /// frame with [`IrradianceRate::Phase60`] samples E at phase (i + 2) % 4, so the sequence
    /// over n is (0,0), (1,0), (1,1), (0,1), (1,0), (0,0), (0,1), (1,1).
    pub fn phase(&self) -> [u32; 2] {
        let i = self.frame / 2 + if self.irradiance_sampled_on_g() { 2 } else { 0 };
        INTERLACE_PHASES[(i % 4) as usize]
    }

    /// A G frame of the mode evaluates E at its phase pixels ([`IrradianceRate::Phase60`]).
    fn irradiance_sampled_on_g(&self) -> bool {
        self.generated() && self.signals.irradiance == IrradianceRate::Phase60
    }

    /// The frame evaluates s at every pixel.
    pub fn shadow_everywhere(&self) -> bool {
        self.enabled
            && match self.signals.shadow {
                ShadowRate::Phase => false,
                ShadowRate::Real => self.real(),
                ShadowRate::Every => true,
            }
    }

    /// The frame evaluates E: on R frames always, on G frames with Phase60 / Full.
    pub fn irradiance_sampled(&self) -> bool {
        self.enabled && (self.real() || self.signals.irradiance != IrradianceRate::Phase30)
    }

    /// The `FrameGpu.temporal.w` word (`RgFrame.interlace` in compute nodes): 0 with the mode
    /// off, else bit 0 = 1, bit 1 = R frame, bit 2 = px, bit 3 = py, bits 4..5 = (n / 2) % 4,
    /// bit 6 = s at every pixel of an R frame, bit 7 = s at every pixel of a G frame too, bit 8 =
    /// E at the phase pixel of a G frame too, bit 9 = E at every pixel of every frame.
    pub fn word(&self) -> u32 {
        if !self.enabled {
            return 0;
        }
        let [px, py] = self.phase();
        1 | (u32::from(self.real()) << 1)
            | (px << 2)
            | (py << 3)
            | ((((self.frame / 2) % 4) as u32) << 4)
            | (u32::from(self.signals.shadow != ShadowRate::Phase) << 6)
            | (u32::from(self.signals.shadow == ShadowRate::Every) << 7)
            | (u32::from(self.signals.irradiance == IrradianceRate::Phase60) << 8)
            | (u32::from(self.signals.irradiance == IrradianceRate::Full) << 9)
    }

    /// The pipeline entries this state skips, in pipeline order.
    pub fn skipped(&self) -> impl Iterator<Item = &'static str> {
        [
            (self.skip_cascades, "shadow.csm"),
            (self.skip_ao, "ao.gtao"),
            (self.skip_contact, "shadow.contact"),
            (self.skip_gi_resolve, "gi.ddgi"),
            (self.skip_forward, "forward"),
        ]
        .into_iter()
        .filter_map(|(skip, name)| skip.then_some(name))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_schedules_skip_off_phase_frames_with_the_mode_off() {
        let schedules = PassSchedules {
            cascades: PassSchedule::new(2, 0),
            ao: PassSchedule::new(2, 1),
            gi_resolve: PassSchedule::new(4, 6),
            ..PassSchedules::default()
        };
        assert_eq!(schedules.gi_resolve.phase, 2);
        let skipped = |n| {
            LightingInterlace::new(false, n)
                .with_schedules(schedules)
                .skipped()
                .collect::<Vec<_>>()
        };
        assert_eq!(skipped(0), ["ao.gtao", "gi.ddgi"]);
        assert_eq!(skipped(1), ["shadow.csm", "gi.ddgi"]);
        assert_eq!(skipped(2), ["ao.gtao"]);
        let held = |n| LightingInterlace::new(false, n).with_schedules(schedules).held_word();
        // AO runs on odd frames: held and one frame old on even frames after the first.
        // The DDGI resolve runs on frame 2 of 4: held and one frame old on frame 3 (bit 2).
        assert_eq!([held(0), held(1), held(2), held(3)], [0, 0, 1, 4]);
        assert!(PassSchedules::default().is_default());
        assert!(LightingInterlace::new(false, 3).with_schedules(PassSchedules::default()).skipped().next().is_none());
    }

    #[test]
    fn phases_cycle_over_eight_frames() {
        let phases: Vec<_> = (0..10)
            .map(|n| LightingInterlace::new(true, n).phase())
            .collect();
        assert_eq!(
            phases,
            [
                [0, 0],
                [0, 0],
                [1, 1],
                [1, 1],
                [1, 0],
                [1, 0],
                [0, 1],
                [0, 1],
                [0, 0],
                [0, 0]
            ]
        );
        assert!(LightingInterlace::new(true, 4).real());
        assert!(LightingInterlace::new(true, 5).generated());
        assert!(!LightingInterlace::new(false, 5).generated());
    }

    #[test]
    fn word_packs_mode_class_and_phase() {
        assert_eq!(LightingInterlace::new(false, 3).word(), 0);
        assert_eq!(LightingInterlace::new(true, 0).word(), 0b11);
        // n = 2: R, i = 1, phase (1, 1).
        assert_eq!(
            LightingInterlace::new(true, 2).word(),
            1 | 2 | 4 | 8 | (1 << 4)
        );
        // n = 5: G, i = 2, phase (1, 0).
        assert_eq!(LightingInterlace::new(true, 5).word(), 1 | 4 | (2 << 4));
    }

    #[test]
    fn signal_rates_set_word_bits_and_g_phase() {
        let rank1 = InterlaceSignals {
            shadow: ShadowRate::Every,
            irradiance: IrradianceRate::Phase60,
        };
        let phases: Vec<_> = (0..8)
            .map(|n| LightingInterlace::with_signals(true, n, rank1).phase())
            .collect();
        assert_eq!(
            phases,
            [[0, 0], [1, 0], [1, 1], [0, 1], [1, 0], [0, 0], [0, 1], [1, 1]]
        );
        // Four consecutive frames from an R frame visit each pixel of a block once.
        for start in [0usize, 2, 4, 6] {
            let mut seen: Vec<_> = (start..start + 4).map(|n| phases[n % 8]).collect();
            seen.sort();
            assert_eq!(seen, [[0, 0], [0, 1], [1, 0], [1, 1]]);
        }
        // n = 5 (G, i = 2): E phase (i + 2) % 4 = 0 -> (0, 0); bits 6, 7, 8.
        assert_eq!(
            LightingInterlace::with_signals(true, 5, rank1).word(),
            1 | (2 << 4) | (1 << 6) | (1 << 7) | (1 << 8)
        );
        let g = LightingInterlace::with_signals(true, 5, rank1);
        assert!(g.shadow_everywhere() && g.irradiance_sampled());
        let rank2 = InterlaceSignals {
            irradiance: IrradianceRate::Full,
            ..rank1
        };
        let g2 = LightingInterlace::with_signals(true, 5, rank2);
        assert_eq!(g2.phase(), [1, 0]);
        assert_eq!(g2.word() >> 6, 0b1011);
        let real = InterlaceSignals {
            shadow: ShadowRate::Real,
            irradiance: IrradianceRate::Phase30,
        };
        assert!(!LightingInterlace::with_signals(true, 5, real).shadow_everywhere());
        assert!(LightingInterlace::with_signals(true, 4, real).shadow_everywhere());
        assert!(!LightingInterlace::with_signals(true, 5, real).irradiance_sampled());
        // Mode off: no signal bits.
        assert_eq!(LightingInterlace::with_signals(false, 5, rank1).word(), 0);
    }
}
