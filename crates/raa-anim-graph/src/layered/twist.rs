//! Procedural twist distribution (`etcito.anim-rig` chain kind `twist`), after the layers and the IK passes.
//!
//! Driver rotation `d` (a local rotation minus its rest), twist axis `a` (unit, in the source's local frame):
//! * swing-twist decomposition `d = swing * twist`, `twist = normalize([a * dot(d.xyz, a), d.w])` (identity when that
//!   projection vanishes: a pure 180 degree swing has no defined twist);
//! * twist bone `i`: `local.r = R(a, k * weight_i * theta) * rest_i.r`, `k = +1` for the `end` driver, `-1` for the
//!   `source` driver, `theta` the twist angle in (-pi, pi].
//!
//! No trig: the twist is a unit complex number `z = (cos(theta/2), sin(theta/2))` (sign chosen so cos >= 0) and
//! `z^w` is built from its binary square roots, `sqrt(z) = normalize(1 + z)`, multiplied for every set bit of the
//! weight (24 bits, the f32 mantissa). Only `+ - * /` and `sqrt` in a fixed order: the layered determinism rule holds.

use super::Trs;
use super::doc::{TwistBone, TwistChain, TwistDriver};
use super::qm::*;

/// Unit complex number (cos, sin) of half the twist angle of `q` about the unit `axis`, cos >= 0.
pub(crate) fn twist_half(q: Q, axis: V3) -> (f32, f32) {
    let p = q[0] * axis[0] + q[1] * axis[1] + q[2] * axis[2];
    let (mut c, mut s) = (q[3], p);
    if c < 0.0 {
        c = -c;
        s = -s;
    }
    let l = (c * c + s * s).sqrt();
    if l > 1e-9 { (c / l, s / l) } else { (1.0, 0.0) }
}

/// `z^w` for a unit complex `z` with non-negative real part and `w` clamped to 0..1 (the angle scales by `w`).
pub(crate) fn half_pow(z: (f32, f32), w: f32) -> (f32, f32) {
    if w >= 1.0 {
        return z;
    }
    if w.is_nan() || w <= 0.0 {
        return (1.0, 0.0);
    }
    let (mut ac, mut as_) = (1.0f32, 0.0f32);
    let (mut rc, mut rs) = z;
    let mut f = w;
    for _ in 0..24 {
        // Square root of a unit complex with re >= 0: normalize(1 + r); 1 + re >= 1, never degenerate.
        let (c1, s1) = (1.0 + rc, rs);
        let l = (c1 * c1 + s1 * s1).sqrt();
        rc = c1 / l;
        rs = s1 / l;
        f = f + f;
        if f >= 1.0 {
            let c = ac * rc - as_ * rs;
            let s = ac * rs + as_ * rc;
            ac = c;
            as_ = s;
            f -= 1.0;
            if f <= 0.0 {
                break;
            }
        }
    }
    (ac, as_)
}

/// The rotation about `axis` by the fraction `w` (signed: a negative `w` turns back) of the twist `z`.
pub(crate) fn twist_fraction(z: (f32, f32), axis: V3, w: f32) -> Q {
    let (c, s) = half_pow(z, if w < 0.0 { -w } else { w });
    let s = if w < 0.0 { -s } else { s };
    [axis[0] * s, axis[1] * s, axis[2] * s, c]
}

/// The half-angle twist (unit complex, cos >= 0) of the driver of `t`, from the current local rotation of the
/// driver bone (`local_r` of the end or the source bone) and the rest pose.
pub(crate) fn driver(t: &TwistChain, rest: &[Trs], local_r: Q) -> (f32, f32) {
    let d = match t.driver {
        TwistDriver::End => qmul(local_r, qconj(rest[t.end].r)),
        TwistDriver::Source => qmul(qconj(rest[t.source].r), local_r),
    };
    twist_half(d, t.axis)
}

/// The new local rotation of the twist bone `b` of `t` for the driver twist `z`.
pub(crate) fn bone_rotation(t: &TwistChain, z: (f32, f32), b: &TwistBone, rest: &[Trs]) -> Q {
    let w = match t.driver {
        TwistDriver::End => b.weight,
        TwistDriver::Source => -b.weight,
    };
    qnorm(qmul(twist_fraction(z, t.axis, w), rest[b.bone].r))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_pow_scales_the_angle() {
        // 90 degrees about z: half angle 45 degrees; w scales the half angle to 15, 30 and 22.5 degrees.
        let h = core::f32::consts::FRAC_1_SQRT_2;
        let z = twist_half([0.0, 0.0, h, h], [0.0, 0.0, 1.0]);
        let cases = [
            (1.0 / 3.0, (0.965_925_8, 0.258_819_04)),
            (2.0 / 3.0, (0.866_025_4, 0.5)),
            (0.5, (0.923_879_5, 0.382_683_43)),
            (1.0, (h, h)),
            (0.0, (1.0, 0.0)),
        ];
        for (w, (c, s)) in cases {
            let got = half_pow(z, w);
            assert!(
                (got.0 - c).abs() < 2e-6 && (got.1 - s).abs() < 2e-6,
                "w {w}: {got:?}"
            );
        }
    }

    #[test]
    fn twist_half_ignores_swing() {
        let h = core::f32::consts::FRAC_1_SQRT_2;
        // 90 degrees about x is pure swing for the axis z.
        assert_eq!(twist_half([h, 0.0, 0.0, h], [0.0, 0.0, 1.0]), (1.0, 0.0));
        // 180 degrees about x: no defined twist, identity.
        assert_eq!(
            twist_half([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
            (1.0, 0.0)
        );
    }
}
