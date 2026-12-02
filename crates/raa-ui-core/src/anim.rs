//! Port of uaa `src/anim/anim.ts`: pop, bounce, slide and fade animations sampled at an elapsed time.
pub use crate::doc_types::AnimSpec;
use crate::doc_types::{AnimFrom, AnimKind};
use crate::layout::Rect;

/// A transform sample: a scale about the pivot, an offset in CSS px and an opacity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnimSample {
    pub scale: f64,
    pub dx: f64,
    pub dy: f64,
    pub opacity: f64,
}

pub const IDENTITY_SAMPLE: AnimSample = AnimSample {
    scale: 1.0,
    dx: 0.0,
    dy: 0.0,
    opacity: 1.0,
};

/// Default durations per kind, in ms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnimDefaults {
    pub pop: f64,
    pub bounce: f64,
    pub slide: f64,
    pub fade: f64,
}
pub const ANIM_DEFAULTS: AnimDefaults = AnimDefaults {
    pop: 240.0,
    bounce: 300.0,
    slide: 320.0,
    fade: 200.0,
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnimContext {
    pub rect: Rect,
    pub viewport: ViewportSize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewportSize {
    pub width: f64,
    pub height: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimDirection {
    In,
    Out,
}

const BOUNCE_KEYS: [(f64, f64); 4] = [(0.0, 1.0), (0.3, 0.92), (0.65, 1.05), (1.0, 1.0)];

fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

fn ease_out_back(t: f64) -> f64 {
    let c1 = 1.70158;
    let c3 = c1 + 1.0;
    let u = t - 1.0;
    1.0 + c3 * u.powf(3.0) + c1 * u.powf(2.0)
}

fn ease_out_cubic(t: f64) -> f64 {
    let u = 1.0 - t;
    1.0 - u.powf(3.0)
}

fn smoothstep(u: f64) -> f64 {
    u * u * (3.0 - 2.0 * u)
}

fn bounce_scale(t: f64) -> f64 {
    for i in 1..BOUNCE_KEYS.len() {
        let (t1, v1) = BOUNCE_KEYS[i];
        if t <= t1 {
            let (t0, v0) = BOUNCE_KEYS[i - 1];
            return v0 + (v1 - v0) * smoothstep((t - t0) / (t1 - t0));
        }
    }
    1.0
}

fn duration_of(spec: &AnimSpec) -> f64 {
    spec.duration.unwrap_or(match spec.kind {
        AnimKind::Pop => ANIM_DEFAULTS.pop,
        AnimKind::Bounce => ANIM_DEFAULTS.bounce,
        AnimKind::Slide => ANIM_DEFAULTS.slide,
        AnimKind::Fade => ANIM_DEFAULTS.fade,
    })
}

/// Samples `spec` at `elapsed_ms`; 'out' plays the 'in' curve backwards (t' = 1 - t).
pub fn sample_anim(
    spec: &AnimSpec,
    elapsed_ms: f64,
    ctx: &AnimContext,
    direction: AnimDirection,
) -> AnimSample {
    let duration = duration_of(spec);
    let delay = spec.delay.unwrap_or(0.0);
    let raw = if duration > 0.0 {
        clamp01((elapsed_ms - delay) / duration)
    } else if elapsed_ms >= delay {
        1.0
    } else {
        0.0
    };
    let t = if direction == AnimDirection::Out {
        1.0 - raw
    } else {
        raw
    };
    match spec.kind {
        AnimKind::Pop => AnimSample {
            scale: ease_out_back(t),
            dx: 0.0,
            dy: 0.0,
            opacity: 1.0f64.min(3.0 * t),
        },
        AnimKind::Bounce => AnimSample {
            scale: bounce_scale(t),
            dx: 0.0,
            dy: 0.0,
            opacity: 1.0,
        },
        AnimKind::Fade => AnimSample {
            scale: 1.0,
            dx: 0.0,
            dy: 0.0,
            opacity: t,
        },
        AnimKind::Slide => {
            let AnimContext { rect, viewport } = ctx;
            let k = 1.0 - ease_out_cubic(t);
            match spec.from.unwrap_or(AnimFrom::Bottom) {
                AnimFrom::Left => AnimSample {
                    scale: 1.0,
                    dx: -(rect.x + rect.w) * k,
                    dy: 0.0,
                    opacity: 1.0,
                },
                AnimFrom::Right => AnimSample {
                    scale: 1.0,
                    dx: (viewport.width - rect.x) * k,
                    dy: 0.0,
                    opacity: 1.0,
                },
                AnimFrom::Top => AnimSample {
                    scale: 1.0,
                    dx: 0.0,
                    dy: -(rect.y + rect.h) * k,
                    opacity: 1.0,
                },
                AnimFrom::Bottom => AnimSample {
                    scale: 1.0,
                    dx: 0.0,
                    dy: (viewport.height - rect.y) * k,
                    opacity: 1.0,
                },
            }
        }
    }
}

/// Scales multiply, offsets add, opacities multiply.
pub fn combine_samples(a: AnimSample, b: AnimSample) -> AnimSample {
    AnimSample {
        scale: a.scale * b.scale,
        dx: a.dx + b.dx,
        dy: a.dy + b.dy,
        opacity: a.opacity * b.opacity,
    }
}

/// True once elapsed reaches delay + duration.
pub fn anim_done(spec: &AnimSpec, elapsed_ms: f64) -> bool {
    elapsed_ms >= spec.delay.unwrap_or(0.0) + duration_of(spec)
}
