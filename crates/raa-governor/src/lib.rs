//! Frame-time quality governor (docs: sdfm docs/games.md "Settings", raa docs/API.md "QualityGovernor").
//!
//! A game preset promises a frame rate ("best quality within 60 FPS", "maximum quality at 30 FPS"). The host measures
//! the GPU-bound time of every frame and pushes it here; the governor answers, at most once per window of frames, to
//! step ONE level of a quality ladder down or up. What a level means (render scale first, then the cheap and the
//! expensive option steps the preset allows) is the host's: this crate only sees level numbers `0..levels`, 0 the
//! cheapest.
//!
//! Rules (all integer math, so a simulated frame-time series replays bit for bit):
//! - Statistic: the 90th percentile of the window's frame times (one slow frame does not move it, a steady excess does).
//! - Down: p90 above `down_permille` of the budget steps down one level (immediately, one step per window).
//! - Up: p90 below `up_permille` of the budget for `up_windows` windows in a row steps up one level. The band between
//!   the two thresholds is the hysteresis: a level that fits stays.
//! - Settle: the `settle_windows` windows after any change are not judged (the new level's first frames carry the
//!   change itself: texture reallocation, history reset).
//! - No oscillation: when a level fails (a step down comes within `probe_windows` windows of the step up that reached
//!   it), the governor records the p90 the level below had when that step up was taken. It steps up to the failed level
//!   again only when the level below now runs at least `retry_gain_permille` faster than then, i.e. the scene got
//!   lighter. A stationary load therefore probes a failing level at most once.
//! - Fast descent: `emergency_frames` consecutive frames above `emergency_us` step down at once, without waiting for
//!   the window (the owner's rule: no frame above 33.3 ms in game). Slow climb: the up rule above, after settling.
//! - Bounds: never below `min` or above `max` (the preset's part of the ladder); stuck at `min` and over budget is
//!   reported by `over_budget`, never acted on.
//! Pure: no allocation after `new`, no clock, no float.

/// Most frames a window may hold.
pub const MAX_WINDOW: usize = 240;
/// Most ladder levels.
pub const MAX_LEVELS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GovernorConfig {
    /// The frame-time budget in microseconds (16_667 for 60 FPS, 33_333 for 30 FPS).
    pub target_us: u32,
    /// Frames per decision window (1..=MAX_WINDOW).
    pub window: u16,
    /// Step down when the window's p90 exceeds this fraction of the budget (permille, 1..=2000).
    pub down_permille: u16,
    /// Step up only while the p90 stays below this fraction of the budget (permille, < down_permille).
    pub up_permille: u16,
    /// Consecutive windows under `up_permille` before a step up (>= 1).
    pub up_windows: u8,
    /// Windows ignored after any change.
    pub settle_windows: u8,
    /// A step down within this many judged windows after a step up marks the reached level as failed.
    pub probe_windows: u8,
    /// How much faster (permille) the level below must run than when a failed level was tried, to try it again.
    pub retry_gain_permille: u16,
    /// Ladder length (1..=MAX_LEVELS); levels are 0..levels.
    pub levels: u8,
    /// Lowest and highest level the governor may choose (the preset's span), min <= max < levels.
    pub min: u8,
    pub max: u8,
    /// The level to start at (clamped into min..=max).
    pub start: u8,
    /// A frame above this (us) is a hitch; 0 disables the fast descent.
    pub emergency_us: u32,
    /// Consecutive hitches that step down at once (>= 1).
    pub emergency_frames: u8,
}

impl GovernorConfig {
    /// Defaults for a frame budget: window 30, down at 95 %, up below 72 % for 3 windows, settle 1, probe 6, retry at
    /// 15 % faster; the whole ladder, starting at the top; fast descent after 2 frames above max(1.5 x budget, 33.3 ms).
    pub fn for_target(target_us: u32, levels: u8) -> Self {
        let top = levels.saturating_sub(1);
        Self {
            target_us,
            window: 30,
            down_permille: 950,
            up_permille: 720,
            up_windows: 3,
            settle_windows: 1,
            probe_windows: 6,
            retry_gain_permille: 150,
            levels,
            min: 0,
            max: top,
            start: top,
            emergency_us: (target_us.saturating_mul(3) / 2).max(33_333),
            emergency_frames: 2,
        }
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if self.target_us == 0 {
            return Err("target_us must be > 0");
        }
        if self.window == 0 || self.window as usize > MAX_WINDOW {
            return Err("window must be 1..=240 frames");
        }
        if self.down_permille == 0 || self.down_permille > 2000 {
            return Err("down_permille must be 1..=2000");
        }
        if self.up_permille >= self.down_permille {
            return Err("up_permille must be below down_permille (the hysteresis band)");
        }
        if self.up_windows == 0 {
            return Err("up_windows must be >= 1");
        }
        if self.retry_gain_permille >= 1000 {
            return Err("retry_gain_permille must be < 1000");
        }
        if self.levels == 0 || self.levels as usize > MAX_LEVELS {
            return Err("levels must be 1..=32");
        }
        if self.min > self.max || self.max >= self.levels {
            return Err("need min <= max < levels");
        }
        if self.emergency_frames == 0 {
            return Err("emergency_frames must be >= 1");
        }
        Ok(())
    }
}

/// The answer to one pushed frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    Hold,
    /// Step down to this level.
    Down(u8),
    /// Step up to this level.
    Up(u8),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GovernorStats {
    /// The last judged window's p90 (us), 0 before the first.
    pub p90_us: u32,
    pub windows: u32,
    pub steps_down: u32,
    pub steps_up: u32,
    /// Levels marked failed so far (a level can fail again after the scene got lighter).
    pub failures: u32,
    /// At `min` and the last window was over the down threshold.
    pub over_budget: bool,
    /// Steps taken by the fast descent (also counted in `steps_down`).
    pub emergencies: u32,
}

pub struct Governor {
    cfg: GovernorConfig,
    level: u8,
    frames: [u32; MAX_WINDOW],
    scratch: [u32; MAX_WINDOW],
    filled: u16,
    settle: u8,
    hitches: u8,
    calm: u8,
    /// Judged windows since the last step up (None: no step up being probed).
    since_up: Option<u8>,
    /// The p90 of the level below at the moment of the last step up.
    up_base: u32,
    /// Per level: the p90 the level below had when this level was reached and then failed (0: never failed).
    fail_base: [u32; MAX_LEVELS],
    stats: GovernorStats,
}

impl Governor {
    pub fn new(cfg: GovernorConfig) -> Result<Self, &'static str> {
        cfg.validate()?;
        let level = cfg.start.clamp(cfg.min, cfg.max);
        Ok(Self {
            cfg,
            level,
            frames: [0; MAX_WINDOW],
            scratch: [0; MAX_WINDOW],
            filled: 0,
            settle: 0,
            hitches: 0,
            calm: 0,
            since_up: None,
            up_base: 0,
            fail_base: [0; MAX_LEVELS],
            stats: GovernorStats::default(),
        })
    }

    pub fn config(&self) -> &GovernorConfig {
        &self.cfg
    }
    pub fn level(&self) -> u8 {
        self.level
    }
    pub fn stats(&self) -> GovernorStats {
        self.stats
    }

    /// The host changed the level itself (a preset change, a level load): the window and the probe restart; the
    /// recorded failures stay (they describe the scene, not the request).
    pub fn set_level(&mut self, level: u8) {
        self.level = level.clamp(self.cfg.min, self.cfg.max);
        self.restart_window(self.cfg.settle_windows);
    }

    /// A new scene (level load): forget the failures too.
    pub fn reset(&mut self, level: u8) {
        self.fail_base = [0; MAX_LEVELS];
        self.stats = GovernorStats::default();
        self.set_level(level);
    }

    fn restart_window(&mut self, settle: u8) {
        self.filled = 0;
        self.settle = settle;
        self.calm = 0;
        self.hitches = 0;
        self.since_up = None;
    }

    /// One frame's GPU-bound time in microseconds.
    pub fn push(&mut self, frame_us: u32) -> Decision {
        if self.cfg.emergency_us > 0 && frame_us > self.cfg.emergency_us {
            self.hitches = self.hitches.saturating_add(1);
            if self.hitches >= self.cfg.emergency_frames && self.level > self.cfg.min {
                // a hitch series does not wait for the window; it is not a probe failure unless a step up is probed
                if self.since_up.is_some() {
                    self.fail_base[self.level as usize] = self.up_base.max(1);
                    self.stats.failures += 1;
                }
                self.level -= 1;
                self.stats.steps_down += 1;
                self.stats.emergencies += 1;
                self.restart_window(self.cfg.settle_windows);
                return Decision::Down(self.level);
            }
        } else {
            self.hitches = 0;
        }
        self.frames[self.filled as usize] = frame_us;
        self.filled += 1;
        if self.filled < self.cfg.window {
            return Decision::Hold;
        }
        self.filled = 0;
        if self.settle > 0 {
            self.settle -= 1;
            return Decision::Hold;
        }
        let p90 = self.p90();
        self.stats.p90_us = p90;
        self.stats.windows += 1;
        let budget = self.cfg.target_us as u64;
        let over = p90 as u64 * 1000 > budget * self.cfg.down_permille as u64;
        let under = (p90 as u64) * 1000 < budget * self.cfg.up_permille as u64;
        self.stats.over_budget = over && self.level == self.cfg.min;
        let probing = self.since_up.map(|n| n.saturating_add(1));
        self.since_up = probing.filter(|n| *n <= self.cfg.probe_windows);
        if over {
            self.calm = 0;
            if self.level > self.cfg.min {
                if self.since_up.is_some() {
                    // the step up that reached this level did not hold: remember how fast the level below ran then
                    self.fail_base[self.level as usize] = self.up_base.max(1);
                    self.stats.failures += 1;
                }
                self.level -= 1;
                self.stats.steps_down += 1;
                self.restart_window(self.cfg.settle_windows);
                return Decision::Down(self.level);
            }
            return Decision::Hold;
        }
        if !under {
            self.calm = 0;
            return Decision::Hold;
        }
        self.calm = self.calm.saturating_add(1);
        if self.calm < self.cfg.up_windows || self.level >= self.cfg.max {
            return Decision::Hold;
        }
        let next = self.level + 1;
        let failed = self.fail_base[next as usize];
        if failed != 0 {
            // try a failed level again only when this level runs retry_gain faster than when it failed
            let need = failed as u64 * (1000 - self.cfg.retry_gain_permille as u64);
            if p90 as u64 * 1000 > need {
                return Decision::Hold;
            }
            self.fail_base[next as usize] = 0;
        }
        self.up_base = p90;
        self.level = next;
        self.stats.steps_up += 1;
        self.restart_window(self.cfg.settle_windows);
        self.since_up = Some(0);
        Decision::Up(self.level)
    }

    /// 90th percentile (nearest rank) of the full window, without allocating.
    fn p90(&mut self) -> u32 {
        let n = self.cfg.window as usize;
        self.scratch[..n].copy_from_slice(&self.frames[..n]);
        self.scratch[..n].sort_unstable();
        let rank = (n * 9).div_ceil(10).max(1);
        self.scratch[rank - 1]
    }
}
