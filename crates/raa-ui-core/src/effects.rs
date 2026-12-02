//! Port of uaa `src/render/geometry/effects.ts`: the S5 effect formulas on the CPU, the reference
//! the WGSL mirrors.
use crate::asset_types::Effect;
use crate::common::{Box2, UaaError, UaaErrorCode, Vec2};

/// The alpha of one effect at a point. `a2` is bevel-only (the shadow alpha).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectAlpha {
    pub a: f64,
    pub a2: Option<f64>,
}

fn clamp01(x: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else if x > 1.0 {
        1.0
    } else {
        x
    }
}

/// `cov(x) = clamp(0.5 - x / tau, 0, 1)`.
fn cov(x: f64, tau: f64) -> f64 {
    clamp01(0.5 - x / tau)
}

/// The standard cubic smoothstep; `ss(a, a, x) = step(a, x)`.
fn ss(a: f64, b: f64, x: f64) -> f64 {
    if a == b {
        return if x < a { 0.0 } else { 1.0 };
    }
    let t = clamp01((x - a) / (b - a));
    t * t * (3.0 - 2.0 * t)
}

/// `B(x, b) = cov(x)` when `b <= tau`, else `1 - ss(-b/2, b/2, x)`.
fn blur_cov(x: f64, b: f64, tau: f64) -> f64 {
    if b <= tau {
        cov(x, tau)
    } else {
        1.0 - ss(-b / 2.0, b / 2.0, x)
    }
}

/// Alpha of one effect at `p` (S5). `d` and `n` are the signed distance and outward normal at `p`;
/// `d_shifted = d(p - offset)` is required for `dropShadow`. `tau` = metres per output pixel.
pub fn effect_alpha_cpu(
    e: &Effect,
    d: f64,
    n: Vec2,
    p: Vec2,
    item_bounds: Box2,
    tau: f64,
    d_shifted: Option<f64>,
) -> Result<EffectAlpha, UaaError> {
    let one = |a: f64| EffectAlpha { a, a2: None };
    Ok(match e {
        // dropShadow: alpha = opacity * B(d(p - offset) - spread, blur)
        Effect::DropShadow {
            offset: _,
            blur,
            spread,
            color: _,
            opacity,
        } => {
            let d_shifted = d_shifted.ok_or_else(|| {
                UaaError::new(
                    UaaErrorCode::RendererState,
                    "",
                    "dropShadow needs dShifted = d(p - offset)",
                )
            })?;
            one(opacity * blur_cov(d_shifted - spread, *blur, tau))
        }
        // glow: alpha = opacity * (1 when d <= 0, else 1 - ss(0, radius, d))
        Effect::Glow {
            radius,
            color: _,
            opacity,
        } => one(opacity
            * if d <= 0.0 {
                1.0
            } else {
                1.0 - ss(0.0, *radius, d)
            }),
        // outline: alpha = opacity * cov(d - width)
        Effect::Outline {
            width,
            color: _,
            opacity,
        } => one(opacity * cov(d - width, tau)),
        // bevel: L = (cos, sin angle), k = n . L, e = cov(d) * (1 - ss(0, width, -d));
        // highlight = highlight.opacity * max(k, 0) * e, shadow = shadow.opacity * max(-k, 0) * e
        Effect::Bevel {
            width,
            angle_deg,
            highlight,
            shadow,
        } => {
            let ang = (angle_deg * std::f64::consts::PI) / 180.0;
            let k = n[0] * ang.cos() + n[1] * ang.sin();
            let edge = cov(d, tau) * (1.0 - ss(0.0, *width, -d));
            EffectAlpha {
                a: highlight.opacity * k.max(0.0) * edge,
                a2: Some(shadow.opacity * (-k).max(0.0) * edge),
            }
        }
        // gloss: yc = y1 - extent * (y1 - y0); alpha = opacity * cov(d + inset) * ss(yc, y1 - inset, p.y)
        Effect::Gloss {
            inset,
            extent,
            color: _,
            opacity,
        } => {
            let y0 = item_bounds.min[1];
            let y1 = item_bounds.max[1];
            let yc = y1 - extent * (y1 - y0);
            one(opacity * cov(d + inset, tau) * ss(yc, y1 - inset, p[1]))
        }
    })
}
