//! Aim chain: turns the model-space direction `axis` of an aim bone towards a goal by spreading the rotation over a
//! chain of its ancestors, each with a share (`weight`) and a hard angle limit. A point goal aims at the point, a
//! direction goal along the direction.
//!
//! Bones are processed root to tip; bone k takes the fraction `weight_k / sum(weights k..)` of the remaining
//! rotation, clamped to its limit, then the remaining error is recomputed, [`AIM_ITERATIONS`] times. Rotation a
//! clamped bone cannot give is taken by the next ones; what no bone can give stays as error.

use crate::{IK_CHAIN, IkError, PoseAccess, shortest_arc};
use raa_math::{Quat, Vec3};

/// Most bones of one aim chain.
pub const MAX_AIM_BONES: usize = 8;
/// Refinement passes over the chain.
pub const AIM_ITERATIONS: usize = 2;

/// One bone of an aim chain.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AimBone {
    pub bone: usize,
    /// Share of the correction (positive).
    pub weight: f32,
    /// Largest rotation, radians, the pass may add to this bone's local rotation.
    pub limit: f32,
}

/// The rotation `q` scaled to the fraction `t` of its angle (same axis, shortest path).
fn fraction(q: Quat, t: f32) -> Quat {
    let q = if q.w < 0.0 {
        Quat::from_xyzw(-q.x, -q.y, -q.z, -q.w)
    } else {
        q
    };
    let s = (q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
    if s < 1e-7 {
        return Quat::IDENTITY;
    }
    let angle = 2.0 * s.atan2(q.w);
    Quat::from_axis_angle(Vec3::new(q.x, q.y, q.z), angle * t)
}

/// Rotation angle of `q` in radians, in [0, pi].
fn angle(q: Quat) -> f32 {
    2.0 * q.w.abs().clamp(0.0, 1.0).acos()
}

/// Aims `axis` (a unit vector in the local frame of `aim_bone`, at rest) at `target` through `chain` (root first,
/// each an ancestor of the next, the last an ancestor of or equal to `aim_bone`). `direction` makes `target` a
/// direction instead of a point. `weight` (0..=1) blends the result from the input pose. The caller checks the goal
/// is finite and the chain is valid (the loader of the layered documents does); a chain of 1 to
/// [`MAX_AIM_BONES`] bones is required here.
pub fn aim_chain<P: PoseAccess>(
    ik: &mut P,
    aim_bone: usize,
    axis: [f32; 3],
    chain: &[AimBone],
    target: [f32; 3],
    direction: bool,
    weight: f32,
) -> Result<(), IkError> {
    if chain.is_empty() || chain.len() > MAX_AIM_BONES {
        return Err(IkError::new(IK_CHAIN, "", "an aim chain has 1 to 8 bones"));
    }
    let (axis, target) = (Vec3::from_array(axis), Vec3::from_array(target));
    let mut orig = [Quat::IDENTITY; MAX_AIM_BONES];
    for (k, ab) in chain.iter().enumerate() {
        orig[k] = ik.local_rotation(ab.bone);
    }
    for _ in 0..AIM_ITERATIONS {
        for (k, ab) in chain.iter().enumerate() {
            let pos = ik.world_position(aim_bone)?;
            let current = ik
                .model_rotation(aim_bone)?
                .rotate(axis)
                .normalize_or_zero();
            let want = if direction {
                target.normalize_or_zero()
            } else {
                (target - pos).normalize_or_zero()
            };
            let rest_weight: f32 = chain[k..].iter().map(|c| c.weight).sum();
            let delta = fraction(shortest_arc(current, want), ab.weight / rest_weight);
            let next = delta * ik.model_rotation(ab.bone)?;
            ik.set_model_rotation(ab.bone, next)?;
            let relative = orig[k].conjugate() * ik.local_rotation(ab.bone);
            let turned = angle(relative);
            if turned > ab.limit {
                let limited = (orig[k] * fraction(relative, ab.limit / turned)).normalize();
                ik.set_local_rotation(ab.bone, limited)?;
            }
        }
    }
    if weight < 1.0 {
        for (k, ab) in chain.iter().enumerate() {
            let blended = Quat::slerp(orig[k], ik.local_rotation(ab.bone), weight);
            ik.set_local_rotation(ab.bone, blended)?;
        }
    }
    Ok(())
}
