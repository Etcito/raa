//! The evaluator: layered pose blend with masks (override and additive), then IK passes, then twist chains, then skin
//! matrices. All buffers are sized once by `Instance::new`; `evaluate` allocates nothing.

use super::clip::BakedClip;
use super::doc::{Graph, IkKind, Source, Timing, TwistDriver};
use super::qm::*;
use super::twist;
use super::{Armature, Trs};
use raa_anim::{AnimError, Mat4};
use raa_ik::{FkBuf, TwoBone, aim_chain, solve_two_bone};
use raa_math::Vec3;

/// Goal flag: `pos` is a direction (an aim along it) instead of a point.
pub const GOAL_DIRECTION: u32 = 1;
/// Goal flag: `pole` is valid (a two-bone pass bends the mid joint towards it).
pub const GOAL_HAS_POLE: u32 = 2;

/// An IK goal, in the model space of the visual (metres, scale 1, before the visual's own transform).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Goal {
    pub weight: f32,
    pub flags: u32,
    pub pos: V3,
    pub pole: V3,
}

impl Goal {
    pub const OFF: Goal = Goal {
        weight: 0.0,
        flags: 0,
        pos: [0.0; 3],
        pole: [0.0; 3],
    };
}

/// The state of one animated character: the pose scratch, the layer clocks and the output.
#[derive(Debug, Clone)]
pub struct Instance {
    buf: FkBuf,
    a: Vec<Trs>,
    b: Vec<Trs>,
    refp: Vec<Trs>,
    phase: Vec<f32>,
}

fn blend_pair(points: &[(f32, usize)], p: f32) -> (usize, usize, f32) {
    let n = points.len();
    if p <= points[0].0 {
        return (points[0].1, points[0].1, 0.0);
    }
    if p >= points[n - 1].0 {
        return (points[n - 1].1, points[n - 1].1, 0.0);
    }
    let mut i = 0;
    while points[i + 1].0 < p {
        i += 1;
    }
    let span = points[i + 1].0 - points[i].0;
    let u = if span > 1e-9 {
        (p - points[i].0) / span
    } else {
        0.0
    };
    (points[i].1, points[i + 1].1, u)
}

fn lerp_pose(a: &mut [Trs], b: &[Trs], u: f32) {
    for (x, y) in a.iter_mut().zip(b) {
        x.t = lerp3(x.t, y.t, u);
        x.r = qnlerp(x.r, y.r, u);
        x.s = lerp3(x.s, y.s, u);
    }
}

impl Instance {
    pub fn new(arm: &Armature, graph: &Graph) -> Instance {
        let n = arm.len();
        let mut buf = FkBuf::new(n);
        buf.local.copy_from_slice(&arm.rest);
        Instance {
            buf,
            a: arm.rest.clone(),
            b: arm.rest.clone(),
            refp: arm.rest.clone(),
            phase: vec![0.0; graph.layers.len()],
        }
    }

    /// Model matrices of the last evaluation (16 column-major floats per bone).
    pub fn model(&self) -> &[Mat4] {
        &self.buf.model
    }

    /// Skin matrices of the last evaluation (`model * inverse bind`, 16 column-major floats per bone).
    pub fn skin(&self) -> &[Mat4] {
        &self.buf.skin
    }

    /// Local transforms of the last evaluation.
    pub fn local(&self) -> &[Trs] {
        &self.buf.local
    }

    pub fn set_phase(&mut self, layer: usize, phase: f32) {
        if let Some(p) = self.phase.get_mut(layer) {
            *p = phase;
        }
    }

    /// Evaluates the graph for `params` (slot order of the graph) and `goals` over `dt` seconds. `Err` only when a
    /// pose matrix is not finite (a non-finite parameter or clip value); the pose is then not usable.
    pub fn evaluate(
        &mut self,
        graph: &Graph,
        arm: &Armature,
        clips: &[BakedClip],
        params: &[f32],
        goals: &[Goal],
        dt: f32,
    ) -> Result<(), AnimError> {
        let n = arm.len();
        self.buf.local[..n].copy_from_slice(&arm.rest);
        let dt = if dt.is_finite() && dt > 0.0 { dt } else { 0.0 };
        for (li, layer) in graph.layers.iter().enumerate() {
            let w = clamp(layer.weight.get(params), 0.0, 1.0);
            let secs = source_seconds(&layer.source, params, clips);
            let phase = match (&layer.source, layer.timing) {
                (Source::Pose { phase, .. }, _) => phase.get(params),
                (_, Timing::Clock { rate }) => {
                    if secs > 1e-6 {
                        self.phase[li] += dt * rate / secs;
                    }
                    self.phase[li]
                }
                (_, Timing::Param { slot, seconds }) => {
                    let v = params.get(slot).copied().unwrap_or(0.0);
                    if seconds && secs > 1e-6 { v / secs } else { v }
                }
            };
            if layer.looping {
                self.phase[li] -= self.phase[li].floor();
            }
            if w < 0.0005 {
                continue;
            }
            let looping = layer.looping && !matches!(layer.source, Source::Pose { .. });
            sample_source(
                &layer.source,
                phase,
                looping,
                params,
                clips,
                &arm.rest,
                &mut self.a,
                &mut self.b,
                false,
            );
            if layer.additive {
                sample_source(
                    &layer.source,
                    phase,
                    looping,
                    params,
                    clips,
                    &arm.rest,
                    &mut self.refp,
                    &mut self.b,
                    true,
                );
            }
            let mask = layer.mask.map(|m| &graph.masks[m]);
            for i in 0..n {
                let e = w * mask.map_or(1.0, |m| m[i]);
                if e <= 0.0 {
                    continue;
                }
                let (s, l) = (&self.a[i], &mut self.buf.local[i]);
                if layer.additive {
                    let r = &self.refp[i];
                    l.t = add(l.t, scale(sub(s.t, r.t), e));
                    l.s = add(l.s, scale(sub(s.s, r.s), e));
                    let delta = qnlerp(QID, qmul(s.r, qconj(r.r)), e);
                    l.r = qnorm(qmul(delta, l.r));
                } else {
                    l.t = lerp3(l.t, s.t, e);
                    l.s = lerp3(l.s, s.s, e);
                    l.r = qnlerp(l.r, s.r, e);
                }
            }
        }
        self.buf.invalidate_all();
        let mut view = self.buf.view(&arm.rig);
        for pass in &graph.ik {
            let Some(goal) = goals.get(pass.goal) else {
                continue;
            };
            let w = clamp(pass.weight.get(params), 0.0, 1.0) * clamp(goal.weight, 0.0, 1.0);
            if w <= 0.0005 || !goal.pos.iter().all(|v| v.is_finite()) {
                continue;
            }
            // A pass that cannot be solved (a degenerate limb) leaves the pose as the layers made it.
            let _ = match &pass.kind {
                IkKind::TwoBone { root, mid, tip } => {
                    two_bone(&mut view, *root, *mid, *tip, goal, w)
                }
                IkKind::Aim { bone, axis, chain } => aim_chain(
                    &mut view,
                    *bone,
                    *axis,
                    chain,
                    goal.pos,
                    goal.flags & GOAL_DIRECTION != 0,
                    w,
                ),
            };
        }
        // Twist chains: on the final pose of the layers and IK, before the skin matrices; only their bones change.
        for t in &graph.twists {
            use raa_ik::PoseAccess;
            let drv = match t.driver {
                TwistDriver::End => t.end,
                TwistDriver::Source => t.source,
            };
            let z = twist::driver(t, &arm.rest, view.local_rotation(drv).to_array());
            for b in &t.bones {
                let r = twist::bone_rotation(t, z, b, &arm.rest);
                let _ = view.set_local_rotation(b.bone, raa_math::Quat::from_array(r));
            }
        }
        self.buf.flush(&arm.rig)
    }
}

fn two_bone(
    view: &mut raa_ik::FkView<'_>,
    root: usize,
    mid: usize,
    tip: usize,
    goal: &Goal,
    w: f32,
) -> Result<(), raa_ik::IkError> {
    use raa_ik::PoseAccess;
    let a = view.world_position(root)?;
    let target = Vec3::from_array(goal.pos);
    if (target - a).length() < 1e-6 {
        return Ok(());
    }
    let hint = (goal.flags & GOAL_HAS_POLE != 0).then(|| Vec3::from_array(goal.pole) - a);
    solve_two_bone(
        view,
        TwoBone { root, mid, tip },
        target,
        hint,
        w,
        |_, _, r| r,
    )
}

fn source_seconds(src: &Source, params: &[f32], clips: &[BakedClip]) -> f32 {
    match src {
        Source::Rest => 1.0,
        Source::Clip { clip } | Source::Pose { clip, .. } => clips[*clip].seconds(),
        Source::Blend1D { param, points } => {
            let (a, b, u) = blend_pair(points, params.get(*param).copied().unwrap_or(0.0));
            let (la, lb) = (clips[a].seconds(), clips[b].seconds());
            la + (lb - la) * u
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_source(
    src: &Source,
    phase: f32,
    looping: bool,
    params: &[f32],
    clips: &[BakedClip],
    rest: &[Trs],
    out: &mut [Trs],
    tmp: &mut [Trs],
    reference: bool,
) {
    let get = |c: &BakedClip, ph: f32, o: &mut [Trs]| {
        if reference {
            c.first_frame(o);
        } else {
            c.sample_phase(ph, looping, o);
        }
    };
    match src {
        Source::Rest => out.copy_from_slice(rest),
        Source::Clip { clip } | Source::Pose { clip, .. } => get(&clips[*clip], phase, out),
        Source::Blend1D { param, points } => {
            let (a, b, u) = blend_pair(points, params.get(*param).copied().unwrap_or(0.0));
            get(&clips[a], phase, out);
            if a != b && u > 0.0 {
                get(&clips[b], phase, tmp);
                lerp_pose(out, tmp, u);
            }
        }
    }
}
