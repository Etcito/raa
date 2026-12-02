//! Deterministic simulated frame times: a ladder of per-level costs times a scene load, plus LCG noise.
use raa_governor::{Decision, Governor, GovernorConfig};

/// Microseconds of one frame at `level` for a scene `load` (permille), with +-`noise` permille of jitter.
struct Sim {
    costs: Vec<u32>,
    seed: u32,
    noise: u32,
}

impl Sim {
    fn new(costs: &[u32], noise: u32) -> Self {
        Self { costs: costs.to_vec(), seed: 12345, noise }
    }
    fn frame(&mut self, level: u8, load: u32) -> u32 {
        self.seed = self.seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let r = (self.seed >> 8) % (2 * self.noise + 1);
        let base = self.costs[level as usize] as u64 * load as u64 / 1000;
        (base * (1000 + r as u64 - self.noise as u64) / 1000) as u32
    }
}

/// Runs `frames` frames, returning every decision that was not Hold, with its frame index.
fn run(g: &mut Governor, sim: &mut Sim, frames: usize, load: impl Fn(usize) -> u32) -> Vec<(usize, Decision)> {
    let mut out = Vec::new();
    for i in 0..frames {
        let d = g.push(sim.frame(g.level(), load(i)));
        if d != Decision::Hold {
            out.push((i, d));
        }
    }
    out
}

// level costs (us): render scale steps first, then option steps; each ~12-20 % dearer than the one below
const LADDER: [u32; 8] = [7_000, 8_200, 9_500, 11_000, 12_800, 14_800, 17_200, 20_000];

#[test]
fn converges_down_from_the_top() {
    let mut g = Governor::new(GovernorConfig::for_target(16_667, 8)).unwrap();
    let mut sim = Sim::new(&LADDER, 30);
    let changes = run(&mut g, &mut sim, 60 * 30, |_| 1000);
    // 20.0 and 17.2 ms are over 95 % of 16.67 (15.83 ms); 14.8 ms fits
    assert_eq!(g.level(), 5, "changes {changes:?}");
    assert!(changes.iter().all(|(_, d)| matches!(d, Decision::Down(_))), "{changes:?}");
    assert_eq!(changes.len(), 2);
}

#[test]
fn climbs_when_there_is_headroom_and_stays_in_the_band() {
    let mut cfg = GovernorConfig::for_target(16_667, 8);
    cfg.start = 0;
    let mut g = Governor::new(cfg).unwrap();
    let mut sim = Sim::new(&LADDER, 30);
    run(&mut g, &mut sim, 60 * 60, |_| 1000);
    // 12.8 ms < 72 % (12.0 ms)? no: the climb stops at the first level whose p90 is not under 12.0 ms
    assert_eq!(g.level(), 4);
    let s = g.stats();
    assert_eq!(s.steps_down, 0, "{s:?}");
}

#[test]
fn a_failing_level_is_probed_at_most_once_under_a_stationary_load() {
    // level 5 fits with headroom under the up threshold, level 6 is just over budget: the classic oscillation trap
    let costs = [6_000, 7_000, 8_000, 9_000, 10_000, 11_500, 16_200, 19_000];
    let mut cfg = GovernorConfig::for_target(16_667, 8);
    cfg.start = 0;
    let mut g = Governor::new(cfg).unwrap();
    let mut sim = Sim::new(&costs, 20);
    let changes = run(&mut g, &mut sim, 60 * 600, |_| 1000); // ten minutes
    assert_eq!(g.level(), 5);
    let ups_to_6 = changes.iter().filter(|(_, d)| *d == Decision::Up(6)).count();
    assert_eq!(ups_to_6, 1, "{changes:?}");
    assert_eq!(g.stats().failures, 1);
    // nothing changes after the first minute
    assert!(changes.iter().all(|(i, _)| *i < 60 * 60), "{changes:?}");
}

#[test]
fn a_lighter_scene_retries_the_failed_level() {
    let costs = [6_000, 7_000, 8_000, 9_000, 10_000, 11_500, 16_200, 19_000];
    let mut cfg = GovernorConfig::for_target(16_667, 8);
    cfg.start = 5;
    let mut g = Governor::new(cfg).unwrap();
    let mut sim = Sim::new(&costs, 20);
    run(&mut g, &mut sim, 60 * 60, |_| 1000);
    assert_eq!(g.level(), 5);
    assert_eq!(g.stats().failures, 1);
    // the scene gets 30 % lighter: level 6 now costs 11.3 ms and holds
    run(&mut g, &mut sim, 60 * 60, |_| 700);
    assert_eq!(g.level(), 7, "{:?}", g.stats());
}

#[test]
fn a_heavier_scene_steps_down_one_level_per_window_and_respects_min() {
    let mut cfg = GovernorConfig::for_target(16_667, 8);
    cfg.min = 2;
    cfg.max = 6;
    cfg.start = 6;
    // the window-paced rule alone (these frames are above 33 ms: the fast descent is tested below)
    cfg.emergency_us = 0;
    let mut g = Governor::new(cfg).unwrap();
    let mut sim = Sim::new(&LADDER, 10);
    let changes = run(&mut g, &mut sim, 60 * 30, |_| 3000);
    assert_eq!(g.level(), 2);
    assert!(g.stats().over_budget);
    // one step per decision, never below min, never two changes in consecutive windows (settle)
    let mut last = 6u8;
    let mut last_i = 0usize;
    for (i, d) in &changes {
        let Decision::Down(l) = d else { panic!("{changes:?}") };
        assert_eq!(*l, last - 1);
        assert!(*i - last_i >= 60 || last == 6, "{changes:?}");
        last = *l;
        last_i = *i;
    }
}

#[test]
fn never_above_max_and_thirty_fps_target() {
    let mut cfg = GovernorConfig::for_target(33_333, 8);
    cfg.max = 5;
    cfg.start = 0;
    let mut g = Governor::new(cfg).unwrap();
    let mut sim = Sim::new(&LADDER, 30);
    let changes = run(&mut g, &mut sim, 60 * 120, |_| 1000);
    assert_eq!(g.level(), 5);
    assert!(changes.iter().all(|(_, d)| !matches!(d, Decision::Up(6) | Decision::Up(7))));
}

#[test]
fn one_slow_frame_per_window_does_not_step_down() {
    let mut g = Governor::new(GovernorConfig::for_target(16_667, 8)).unwrap();
    g.set_level(4);
    let mut n = 0;
    let mut changes = 0;
    for _ in 0..(60 * 60) {
        n += 1;
        let t = if n % 30 == 0 { 40_000 } else { 13_000 };
        if g.push(t) != Decision::Hold {
            changes += 1;
        }
    }
    assert_eq!(changes, 0);
    assert_eq!(g.level(), 4);
}

#[test]
fn replays_bit_for_bit() {
    let go = || {
        let mut g = Governor::new(GovernorConfig::for_target(16_667, 8)).unwrap();
        let mut sim = Sim::new(&LADDER, 60);
        run(&mut g, &mut sim, 60 * 120, |i| 800 + (i as u32 / 600) * 100)
    };
    assert_eq!(go(), go());
}

#[test]
fn config_is_validated() {
    let mut c = GovernorConfig::for_target(16_667, 8);
    c.up_permille = c.down_permille;
    assert!(Governor::new(c).is_err());
    let mut c = GovernorConfig::for_target(16_667, 8);
    c.max = 8;
    assert!(Governor::new(c).is_err());
    assert!(Governor::new(GovernorConfig::for_target(0, 8)).is_err());
}

#[test]
fn a_hitch_series_steps_down_at_once_and_one_hitch_does_not() {
    let mut g = Governor::new(GovernorConfig::for_target(16_667, 8)).unwrap();
    // one hitch among fast frames: no step
    for i in 0..60 {
        assert_eq!(g.push(if i == 10 { 40_000 } else { 8_000 }), Decision::Hold);
    }
    // two consecutive frames above 33.3 ms: down on the second, without waiting for the window
    assert_eq!(g.push(40_000), Decision::Hold);
    assert_eq!(g.push(40_000), Decision::Down(6));
    assert_eq!(g.stats().emergencies, 1);
    // a 30 FPS budget's hitch line is 50 ms: 40 ms frames are not hitches there
    let mut h = Governor::new(GovernorConfig::for_target(33_333, 8)).unwrap();
    assert_eq!(h.push(40_000), Decision::Hold);
    assert_eq!(h.push(40_000), Decision::Hold);
    assert_eq!(h.stats().emergencies, 0);
}
