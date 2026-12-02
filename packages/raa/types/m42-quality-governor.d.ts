// Frame-time quality governor (crate raa-governor, api/m42_quality_governor.rs). Needs a resolved loadRaa().

/** Options of {@link createQualityGovernor}. Permille values are fractions of the frame budget x 1000. */
export interface QualityGovernorOptions {
  /** The frame budget in ms (16.67 for 60 FPS, 33.33 for 30 FPS). */
  targetMs: number;
  /** Ladder length (1..32); level 0 is the cheapest. */
  levels: number;
  /** Lowest / highest level the governor may choose (default the whole ladder). */
  min?: number;
  max?: number;
  /** Start level (default max). */
  start?: number;
  /** Frames per decision window (default 30). */
  window?: number;
  /** Step down when the window's p90 exceeds this (default 950 = 95 % of the budget). */
  downPermille?: number;
  /** Step up only below this for `upWindows` windows (default 720 and 3). */
  upPermille?: number;
  upWindows?: number;
  /** Windows ignored after a change (default 1). */
  settleWindows?: number;
  /** A step down within this many windows after a step up marks the level failed (default 6). */
  probeWindows?: number;
  /** A failed level is tried again only when the level below runs this much faster (default 150 = 15 %). */
  retryGainPermille?: number;
}

export interface QualityGovernorStats {
  p90Ms: number;
  windows: number;
  stepsDown: number;
  stepsUp: number;
  failures: number;
  overBudget: boolean;
  level: number;
}

/** Steps a quality ladder to hold a frame budget: hysteresis, one step per window, a failing level probed at most once per scene load. */
export interface QualityGovernor {
  /** One frame's GPU-bound time in ms: the new level when it changes, else -1. */
  push(frameMs: number): number;
  readonly level: number;
  /** The host sets the level (a preset change); recorded failures stay. */
  setLevel(level: number): void;
  /** A new scene: sets the level and forgets the failures. */
  reset(level: number): void;
  stats(): QualityGovernorStats;
  free(): void;
}

export function createQualityGovernor(options: QualityGovernorOptions): QualityGovernor;
