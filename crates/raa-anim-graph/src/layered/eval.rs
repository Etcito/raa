//! The evaluator: layered pose blend with masks (override and additive), then IK passes, then twist chains, then skin
//! matrices. All buffers are sized once by `Instance::new`; `evaluate` allocates nothing.

use super::clip::BakedClip;
use super::doc::{Blend2D, Graph, IkKind, Machine, Source, Timing, TwistDriver};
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
/// Goal flag: with a goal space ([`Instance::set_goal_space`]) the pole stays in model space (the bend side is the body's).
pub const GOAL_POLE_MODEL: u32 = 4;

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

/// The layout tag of [`Instance::save_state`] (its first float).
pub const STATE_LAYOUT: f32 = 1.0;
/// Floats per layer in [`Instance::save_state`]: phase, fade weight, current state, previous state, current phase,
/// previous phase, fade elapsed, fade duration (the state fields are -1 / 0 for a layer that is not a state machine).
pub const STATE_FLOATS_PER_LAYER: usize = 8;

/// The state of one `states` layer: plain numbers, so it is saved, restored and rolled back with the instance.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MachineState {
    /// The active state (index into `Machine::states`).
    pub current: usize,
    /// The state fading out (a transition with a duration), if any.
    pub previous: Option<usize>,
    /// The stored phase of the active state (the layer clock of that state).
    pub phase: f32,
    /// The stored phase of the state fading out.
    pub previous_phase: f32,
    /// Seconds since the transition fired, and its duration: the active state's weight is `elapsed / duration`.
    pub elapsed: f32,
    pub duration: f32,
}

/// The state of one animated character: the pose scratch, the layer clocks and the output.
#[derive(Debug, Clone)]
pub struct Instance {
    buf: FkBuf,
    a: Vec<Trs>,
    b: Vec<Trs>,
    c: Vec<Trs>,
    refp: Vec<Trs>,
    phase: Vec<f32>,
    /// Per layer: the state machine state (`states` layers only; `states[li] == 0` for the others).
    machines: Vec<MachineState>,
    states: Vec<usize>,
    /// Per layer (`Layer::fade` > 0 only): the cross-fade state.
    fades: Vec<Fade>,
    /// The root bones (no parent): a blend point's `yaw` turns them.
    roots: Vec<usize>,
    /// Goal rotations (model space, x y z w) by goal slot: a two-bone pass on that goal also turns its tip bone to it.
    goal_rot: [Option<[f32; 4]>; super::doc::MAX_GOALS],
    /// Goal spaces by goal slot: a bone whose posed frame the goal (position, pole, rotation) is given in.
    goal_space: [Option<usize>; super::doc::MAX_GOALS],
    /// Aim axes by goal slot: an aim pass on that goal points this axis (local frame of its aim bone) instead of its own.
    goal_axis: [Option<V3>; super::doc::MAX_GOALS],
}

/// The cross-fade state of one layer with a `fade`: its smoothed weight, the clips it sampled last, its last pose and
/// the frozen pose a change of clips fades from (sized once, empty for layers without a fade).
#[derive(Debug, Clone, Default)]
struct Fade {
    weight: f32,
    keys: [usize; 3],
    last: Vec<Trs>,
    from: Vec<Trs>,
    from_w: f32,
}

/// Turns the root bones of `pose` by `turns` quarter turns about +Y (exact: no trig).
fn turn_roots(pose: &mut [Trs], roots: &[usize], turns: u8) {
    if turns == 0 {
        return;
    }
    const H: f32 = core::f32::consts::FRAC_1_SQRT_2;
    let q: Q = match turns {
        1 => [0.0, H, 0.0, H],
        2 => [0.0, 1.0, 0.0, 0.0],
        _ => [0.0, -H, 0.0, H],
    };
    for &i in roots {
        let x = &mut pose[i];
        let [tx, ty, tz] = x.t;
        x.t = match turns {
            1 => [tz, ty, -tx],
            2 => [-tx, ty, -tz],
            _ => [-tz, ty, tx],
        };
        x.r = qnorm(qmul(q, x.r));
    }
}

/// `blend_pair` by point index: the two points around `p` and the weight of the second.
fn blend_index(points: &[(f32, usize)], p: f32) -> (usize, usize, f32) {
    let n = points.len();
    if p <= points[0].0 {
        return (0, 0, 0.0);
    }
    if p >= points[n - 1].0 {
        return (n - 1, n - 1, 0.0);
    }
    let mut i = 0;
    while points[i + 1].0 < p {
        i += 1;
    }
    let span = points[i + 1].0 - points[i].0;
    (i, i + 1, if span > 1e-9 { (p - points[i].0) / span } else { 0.0 })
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
            c: arm.rest.clone(),
            refp: arm.rest.clone(),
            phase: vec![0.0; graph.layers.len()],
            machines: graph
                .layers
                .iter()
                .map(|l| match &l.source {
                    Source::States(m) => MachineState { current: m.initial, ..MachineState::default() },
                    _ => MachineState::default(),
                })
                .collect(),
            states: graph
                .layers
                .iter()
                .map(|l| match &l.source {
                    Source::States(m) => m.states.len(),
                    _ => 0,
                })
                .collect(),
            fades: graph
                .layers
                .iter()
                .map(|l| {
                    if l.fade > 0.0 {
                        Fade { last: arm.rest.clone(), from: arm.rest.clone(), keys: [usize::MAX; 3], ..Fade::default() }
                    } else {
                        Fade::default()
                    }
                })
                .collect(),
            roots: (0..n).filter(|&i| arm.rig.bones[i].parent.is_none()).collect(),
            goal_rot: [None; super::doc::MAX_GOALS],
            goal_space: [None; super::doc::MAX_GOALS],
            goal_axis: [None; super::doc::MAX_GOALS],
        }
    }

    /// Sets (or clears with `None`) the bone goal `slot` is expressed in: its position, pole and rotation are then local to
    /// that bone's frame as posed when the pass runs (after the layers and the earlier IK passes), so a goal can follow a
    /// held prop in the same evaluation (the support hand on a weapon carried by the other hand). Kept until changed; a bone
    /// out of range clears it.
    pub fn set_goal_space(&mut self, slot: usize, bone: Option<usize>) {
        let n = self.buf.local.len();
        if let Some(s) = self.goal_space.get_mut(slot) {
            *s = bone.filter(|&b| b < n);
        }
    }

    /// The bone goal `slot` is expressed in ([`Instance::set_goal_space`]).
    pub fn goal_space(&self, slot: usize) -> Option<usize> {
        self.goal_space.get(slot).copied().flatten()
    }

    /// Sets (or clears with `None`) the aim axis of goal `slot`: an aim pass on that goal points this axis (in the local frame
    /// of its aim bone, normalized) at the goal instead of the chain's own axis (a weapon's barrel in the hand's frame).
    /// Kept until changed; a zero or non-finite axis clears it.
    pub fn set_goal_axis(&mut self, slot: usize, axis: Option<V3>) {
        if let Some(a) = self.goal_axis.get_mut(slot) {
            *a = axis.and_then(|v| {
                let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                (l.is_finite() && l > 1e-6).then(|| [v[0] / l, v[1] / l, v[2] / l])
            });
        }
    }

    /// The aim axis of goal `slot` ([`Instance::set_goal_axis`]).
    pub fn goal_axis(&self, slot: usize) -> Option<V3> {
        self.goal_axis.get(slot).copied().flatten()
    }

    /// Sets (or clears with `None`) the model-space rotation of goal `slot`: every two-bone pass on that goal then
    /// turns its tip bone (the hand) to this rotation after placing it, blended by the pass weight. Kept until changed.
    pub fn set_goal_rotation(&mut self, slot: usize, rot: Option<[f32; 4]>) {
        if let Some(r) = self.goal_rot.get_mut(slot) {
            *r = rot.filter(|q| q.iter().all(|v| v.is_finite()) && q.iter().map(|v| v * v).sum::<f32>() > 1e-12);
        }
    }

    /// The rotation of goal `slot` set by [`Instance::set_goal_rotation`].
    pub fn goal_rotation(&self, slot: usize) -> Option<[f32; 4]> {
        self.goal_rot.get(slot).copied().flatten()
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

    /// The state machine state of `layer` (`None` when that layer is not a `states` source).
    pub fn machine_state(&self, layer: usize) -> Option<MachineState> {
        (self.states.get(layer).copied().unwrap_or(0) > 0).then(|| self.machines[layer])
    }

    /// The float count of [`Instance::save_state`]: 2 + [`STATE_FLOATS_PER_LAYER`] per layer.
    pub fn state_len(&self) -> usize {
        2 + STATE_FLOATS_PER_LAYER * self.phase.len()
    }

    /// Writes the evaluator state of this instance (everything that carries from one evaluation to the next and that
    /// a game must restore to replay: the layer clocks, the layer fade weights and the state machines) into `out` as
    /// plain floats; returns the count, or 0 when `out` is shorter than [`Instance::state_len`]. Not saved: the pose
    /// buffers, and the frozen pose of an in-progress clip-change cross-fade of a `fade` layer (a restored instance
    /// resumes with that cross-fade settled). Goal spaces, axes and rotations are host inputs, set again by the host.
    pub fn save_state(&self, out: &mut [f32]) -> usize {
        let n = self.state_len();
        if out.len() < n {
            return 0;
        }
        out[0] = STATE_LAYOUT;
        out[1] = self.phase.len() as f32;
        for li in 0..self.phase.len() {
            let o = &mut out[2 + li * STATE_FLOATS_PER_LAYER..2 + (li + 1) * STATE_FLOATS_PER_LAYER];
            let m = &self.machines[li];
            let machine = self.states[li] > 0;
            o[0] = self.phase[li];
            o[1] = self.fades[li].weight;
            o[2] = if machine { m.current as f32 } else { -1.0 };
            o[3] = match m.previous {
                Some(p) if machine => p as f32,
                _ => -1.0,
            };
            o[4] = m.phase;
            o[5] = m.previous_phase;
            o[6] = m.elapsed;
            o[7] = m.duration;
        }
        n
    }

    /// Restores a state written by [`Instance::save_state`] of an instance of the same graph; nothing changes on `Err`.
    pub fn load_state(&mut self, data: &[f32]) -> Result<(), String> {
        let layers = self.phase.len();
        if data.len() != self.state_len() {
            return Err(format!("state: {} floats, expected {} for {layers} layers", data.len(), self.state_len()));
        }
        if data[0] != STATE_LAYOUT || data[1] != layers as f32 {
            return Err("state: another layout or another graph".into());
        }
        let index = |v: f32, n: usize| -> Option<usize> {
            (v >= 0.0 && v.fract() == 0.0 && (v as usize) < n).then_some(v as usize)
        };
        for li in 0..layers {
            let o = &data[2 + li * STATE_FLOATS_PER_LAYER..2 + (li + 1) * STATE_FLOATS_PER_LAYER];
            if !o.iter().all(|v| v.is_finite()) {
                return Err(format!("state: layer {li} has a non-finite value"));
            }
            let n = self.states[li];
            if n == 0 {
                if o[2] != -1.0 || o[3] != -1.0 {
                    return Err(format!("state: layer {li} is not a state machine"));
                }
                continue;
            }
            let Some(cur) = index(o[2], n) else {
                return Err(format!("state: layer {li} current state {} out of range", o[2]));
            };
            if o[3] != -1.0 && index(o[3], n).is_none_or(|p| p == cur) {
                return Err(format!("state: layer {li} previous state {} invalid", o[3]));
            }
            if o[6] < 0.0 || o[7] < 0.0 {
                return Err(format!("state: layer {li} negative fade time"));
            }
        }
        for li in 0..layers {
            let o = &data[2 + li * STATE_FLOATS_PER_LAYER..2 + (li + 1) * STATE_FLOATS_PER_LAYER];
            self.phase[li] = o[0];
            let f = &mut self.fades[li];
            f.weight = clamp(o[1], 0.0, 1.0);
            f.keys = [usize::MAX; 3];
            f.from_w = 0.0;
            if self.states[li] > 0 {
                self.machines[li] = MachineState {
                    current: o[2] as usize,
                    previous: (o[3] >= 0.0).then_some(o[3] as usize),
                    phase: o[4],
                    previous_phase: o[5],
                    elapsed: o[6],
                    duration: o[7],
                };
            }
        }
        Ok(())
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
            let target = clamp(layer.weight.get(params), 0.0, 1.0);
            // A state machine steps (clocks, fade, transitions) every frame, whatever the layer weight.
            let (phase, mph) = if let Source::States(m) = &layer.source {
                let ph = step_machine(m, layer.timing, &mut self.machines[li], dt, params, clips);
                (ph.0, ph)
            } else {
                let ph = advance(&layer.source, layer.timing, &mut self.phase[li], 1.0, layer.looping, dt, params, clips);
                (ph, (0.0, 0.0))
            };
            let ms = (&self.machines[li], mph.0, mph.1);
            let looping = layer.looping && !matches!(layer.source, Source::Pose { .. });
            // Cross-fades (`fade` > 0): the weight eases toward the written one; fading out holds the last pose.
            let w = if layer.fade > 0.0 {
                let f = &mut self.fades[li];
                let step = dt / layer.fade;
                let on = target >= 0.0005;
                if !on {
                    f.weight = (f.weight - step).max(0.0);
                    f.from_w = 0.0;
                    if f.weight < 0.0005 || layer.additive {
                        f.keys = [usize::MAX; 3];
                        if f.weight < 0.0005 {
                            continue;
                        }
                    } else {
                        self.a.copy_from_slice(&f.last);
                    }
                } else {
                    f.weight = if f.weight < target { (f.weight + step).min(target) } else { (f.weight - step).max(target) };
                }
                if on || layer.additive {
                    sample_source(&layer.source, phase, looping, ms, params, clips, &arm.rest, &self.roots, &mut self.a, &mut self.b, &mut self.c, false);
                    if on && !layer.additive {
                        let keys = source_keys(&layer.source, params);
                        let shared = keys.iter().any(|k| f.keys.contains(k));
                        if !shared && f.keys[0] != usize::MAX && f.weight > 0.0005 {
                            f.from.copy_from_slice(&f.last);
                            f.from_w = 1.0;
                        }
                        f.keys = keys;
                        if f.from_w > 0.0 {
                            f.from_w = (f.from_w - step).max(0.0);
                            lerp_pose(&mut self.a, &f.from, f.from_w);
                        }
                        f.last.copy_from_slice(&self.a);
                    }
                }
                f.weight
            } else {
                if target < 0.0005 {
                    continue;
                }
                sample_source(&layer.source, phase, looping, ms, params, clips, &arm.rest, &self.roots, &mut self.a, &mut self.b, &mut self.c, false);
                target
            };
            if w < 0.0005 {
                continue;
            }
            if layer.additive {
                sample_source(
                    &layer.source,
                    phase,
                    looping,
                    ms,
                    params,
                    clips,
                    &arm.rest,
                    &self.roots,
                    &mut self.refp,
                    &mut self.b,
                    &mut self.c,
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
            let Some(given) = goals.get(pass.goal) else {
                continue;
            };
            let w = clamp(pass.weight.get(params), 0.0, 1.0) * clamp(given.weight, 0.0, 1.0);
            if w <= 0.0005 || !given.pos.iter().all(|v| v.is_finite()) {
                continue;
            }
            let mut goal = *given;
            let mut rot = self.goal_rot.get(pass.goal).copied().flatten();
            if let Some(space) = self.goal_space.get(pass.goal).copied().flatten() {
                use raa_ik::PoseAccess;
                let Ok(m) = view.model(space) else { continue };
                let Ok(q) = view.model_rotation(space) else { continue };
                let point = |p: V3| m.transform_point(Vec3::from_array(p)).to_array();
                if goal.flags & GOAL_DIRECTION != 0 {
                    goal.pos = q.rotate(Vec3::from_array(goal.pos)).to_array();
                } else {
                    goal.pos = point(goal.pos);
                }
                if goal.flags & GOAL_HAS_POLE != 0 && goal.flags & GOAL_POLE_MODEL == 0 {
                    goal.pole = point(goal.pole);
                }
                rot = rot.map(|r| (q * raa_math::Quat::from_array(r)).normalize().to_array());
            }
            // A pass that cannot be solved (a degenerate limb) leaves the pose as the layers made it.
            let _ = match &pass.kind {
                IkKind::TwoBone { root, mid, tip } => {
                    two_bone(&mut view, *root, *mid, *tip, &goal, w).and_then(|()| match rot {
                        Some(q) => tip_rotation(&mut view, *tip, q, w),
                        None => Ok(()),
                    })
                }
                IkKind::Aim { bone, axis, chain } => aim_chain(
                    &mut view,
                    *bone,
                    self.goal_axis.get(pass.goal).copied().flatten().unwrap_or(*axis),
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

/// Turns `tip` toward the model-space rotation `q` (x y z w), blended by `w`.
fn tip_rotation(view: &mut raa_ik::FkView<'_>, tip: usize, q: [f32; 4], w: f32) -> Result<(), raa_ik::IkError> {
    use raa_ik::PoseAccess;
    let target = raa_math::Quat::from_array(q).normalize();
    let current = view.model_rotation(tip)?;
    view.set_model_rotation(tip, raa_math::Quat::slerp(current, target, w))
}

/// The layer phase of `src` after `dt` (the sampled phase; `stored` is the clock it advances, wrapped when looping).
#[allow(clippy::too_many_arguments)]
fn advance(
    src: &Source,
    timing: Timing,
    stored: &mut f32,
    rate_mul: f32,
    looping: bool,
    dt: f32,
    params: &[f32],
    clips: &[BakedClip],
) -> f32 {
    let secs = source_seconds(src, params, clips);
    let phase = match (src, timing) {
        (Source::Pose { phase, .. }, _) => phase.get(params),
        (_, Timing::Clock { rate }) => {
            if secs > 1e-6 {
                *stored += dt * (rate * rate_mul) / secs;
            }
            *stored
        }
        (_, Timing::Param { slot, seconds }) => {
            let v = params.get(slot).copied().unwrap_or(0.0);
            if seconds && secs > 1e-6 { v / secs } else { v }
        }
        (_, Timing::Stride { slot }) => {
            let v = params.get(slot).copied().unwrap_or(0.0);
            let stride = source_stride(src, params, clips);
            if stride > 1e-6 {
                *stored += dt * (v.abs() * rate_mul) / stride;
            } else if secs > 1e-6 {
                *stored += dt * rate_mul / secs;
            }
            *stored
        }
    };
    if looping {
        *stored -= stored.floor();
    }
    phase
}

/// One frame of a state machine: the clocks of the active and fading-out states advance, a finished fade drops the
/// fading-out state, then the transitions are tested in document order and the first that holds fires (at most one per
/// frame). Returns the sampled phases of the active and the fading-out state. Deterministic: plain comparisons and
/// `+ - * /` in a fixed order, no allocation.
fn step_machine(
    m: &Machine,
    timing: Timing,
    st: &mut MachineState,
    dt: f32,
    params: &[f32],
    clips: &[BakedClip],
) -> (f32, f32) {
    let cur = &m.states[st.current];
    let mut pc = advance(&cur.source, timing, &mut st.phase, cur.rate, cur.looping, dt, params, clips);
    let mut pp = 0.0;
    if let Some(p) = st.previous {
        let ps = &m.states[p];
        pp = advance(&ps.source, timing, &mut st.previous_phase, ps.rate, ps.looping, dt, params, clips);
        st.elapsed += dt;
        if st.elapsed >= st.duration {
            st.previous = None;
            st.elapsed = 0.0;
            st.duration = 0.0;
        }
    }
    let at = if cur.looping { pc - pc.floor() } else { pc };
    for t in &m.transitions {
        if t.to == st.current || t.from.is_some_and(|f| f != st.current) || at < t.exit {
            continue;
        }
        if !t.when.iter().all(|c| c.op.holds(params.get(c.param).copied().unwrap_or(0.0), c.value)) {
            continue;
        }
        if t.duration > 0.0 {
            st.previous = Some(st.current);
            st.previous_phase = st.phase;
            st.elapsed = 0.0;
            st.duration = t.duration;
            pp = pc;
        } else {
            st.previous = None;
            st.elapsed = 0.0;
            st.duration = 0.0;
        }
        st.current = t.to;
        st.phase = if t.sync { at } else { 0.0 };
        let next = &m.states[t.to];
        pc = advance(&next.source, timing, &mut st.phase, next.rate, next.looping, 0.0, params, clips);
        break;
    }
    (pc, pp)
}

fn orient2(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// The weights of a `blend2d` at `(x, y)`: up to three `(point index, weight)` (unused entries weigh 0), summing to 1.
/// Barycentric in the first (document-ordered, load-time Delaunay) triangle that contains the query, else the
/// projection onto the nearest hull edge (ties: the smaller sorted endpoint pair); a point itself weighs 1.
fn blend2d_weights(b: &Blend2D, params: &[f32]) -> [(usize, f32); 3] {
    let q = [params.get(b.x).copied().unwrap_or(0.0), params.get(b.y).copied().unwrap_or(0.0)];
    let single = |i: usize| [(i, 1.0), (i, 0.0), (i, 0.0)];
    if !(q[0].is_finite() && q[1].is_finite()) {
        return single(0);
    }
    let at = |i: usize| b.points[i].0;
    if let Some(i) = (0..b.points.len()).find(|&i| at(i) == q) {
        return single(i);
    }
    for t in &b.triangles {
        let v = [at(t[0]), at(t[1]), at(t[2])];
        let total = orient2(v[0], v[1], v[2]);
        if total <= 0.0 || !total.is_finite() {
            continue;
        }
        let e = [orient2(v[1], v[2], q), orient2(v[2], v[0], q), orient2(v[0], v[1], q)];
        if e.iter().any(|&x| x < 0.0 || x.is_nan()) {
            continue;
        }
        let w = e.map(|x| clamp(x / total, 0.0, 1.0));
        let sum = w[0] + w[1] + w[2];
        if sum > 0.0 {
            return [(t[0], w[0] / sum), (t[1], w[1] / sum), (t[2], w[2] / sum)];
        }
    }
    let mut best: Option<(f32, [usize; 2], [usize; 2], f32)> = None;
    for &edge in &b.hull {
        let (a, c) = (at(edge[0]), at(edge[1]));
        let d = [c[0] - a[0], c[1] - a[1]];
        let l2 = d[0] * d[0] + d[1] * d[1];
        let t = if l2.is_finite() && l2 > 0.0 {
            clamp(((q[0] - a[0]) * d[0] + (q[1] - a[1]) * d[1]) / l2, 0.0, 1.0)
        } else {
            0.0
        };
        let p = [a[0] + d[0] * t, a[1] + d[1] * t];
        let dist = (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]);
        if !dist.is_finite() {
            continue;
        }
        let key = if edge[0] < edge[1] { edge } else { [edge[1], edge[0]] };
        if best.is_none_or(|(bd, bk, _, _)| dist < bd || (dist == bd && key < bk)) {
            best = Some((dist, key, edge, t));
        }
    }
    match best {
        None => single(0),
        Some((_, _, e, t)) if t <= 0.0 => single(e[0]),
        Some((_, _, e, t)) if t >= 1.0 => single(e[1]),
        Some((_, _, e, t)) => [(e[0], 1.0 - t), (e[1], t), (e[1], 0.0)],
    }
}

/// The stride (metres per cycle) of the clips `src` samples now, blended like them; 0 when one has none.
fn source_stride(src: &Source, params: &[f32], clips: &[BakedClip]) -> f32 {
    match src {
        Source::Rest | Source::States(_) => 0.0,
        Source::Clip { clip } | Source::Pose { clip, .. } => clips[*clip].stride,
        Source::Blend1D { param, points, .. } => {
            let (a, b, u) = blend_pair(points, params.get(*param).copied().unwrap_or(0.0));
            let (sa, sb) = (clips[a].stride, clips[b].stride);
            if sa <= 0.0 || sb <= 0.0 {
                return 0.0;
            }
            sa + (sb - sa) * u
        }
        Source::Blend2D(b) => {
            let mut s = 0.0;
            for (i, w) in blend2d_weights(b, params) {
                if w > 0.0 {
                    let st = clips[b.points[i].1].stride;
                    if st <= 0.0 {
                        return 0.0;
                    }
                    s += st * w;
                }
            }
            s
        }
    }
}

/// The clips `src` samples now with a non-zero weight (`usize::MAX` = none): a layer's cross-fade starts when two
/// successive frames share none of them. A state machine cross-fades its own states, so it never starts one.
fn source_keys(src: &Source, params: &[f32]) -> [usize; 3] {
    match src {
        Source::Rest => [usize::MAX - 1; 3],
        Source::States(_) => [usize::MAX - 2; 3],
        Source::Clip { clip } | Source::Pose { clip, .. } => [*clip; 3],
        Source::Blend1D { param, points, .. } => {
            let (a, b, u) = blend_pair(points, params.get(*param).copied().unwrap_or(0.0));
            if a == b || u <= 0.0 {
                [a; 3]
            } else if u >= 1.0 {
                [b; 3]
            } else {
                [a, b, b]
            }
        }
        Source::Blend2D(b) => {
            let w = blend2d_weights(b, params);
            let first = w.iter().find(|x| x.1 > 0.0).map_or(w[0].0, |x| x.0);
            w.map(|(i, x)| b.points[if x > 0.0 { i } else { first }].1)
        }
    }
}

fn source_seconds(src: &Source, params: &[f32], clips: &[BakedClip]) -> f32 {
    match src {
        Source::Rest | Source::States(_) => 1.0,
        Source::Clip { clip } | Source::Pose { clip, .. } => clips[*clip].seconds(),
        Source::Blend1D { param, points, .. } => {
            let (a, b, u) = blend_pair(points, params.get(*param).copied().unwrap_or(0.0));
            let (la, lb) = (clips[a].seconds(), clips[b].seconds());
            la + (lb - la) * u
        }
        Source::Blend2D(b) => {
            let mut s = 0.0;
            for (i, w) in blend2d_weights(b, params) {
                if w > 0.0 {
                    s += clips[b.points[i].1].seconds() * w;
                }
            }
            s
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sample_source(
    src: &Source,
    phase: f32,
    looping: bool,
    machine: (&MachineState, f32, f32),
    params: &[f32],
    clips: &[BakedClip],
    rest: &[Trs],
    roots: &[usize],
    out: &mut [Trs],
    tmp: &mut [Trs],
    extra: &mut [Trs],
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
        Source::Blend1D { param, points, turns } => {
            let p = params.get(*param).copied().unwrap_or(0.0);
            let (ia, ib, u) = blend_index(points, p);
            let (ia, u) = if u >= 1.0 { (ib, 0.0) } else { (ia, u) };
            let (a, b) = (points[ia].1, points[ib].1);
            get(&clips[a], phase, out);
            turn_roots(out, roots, turns[ia]);
            if ia != ib && u > 0.0 {
                get(&clips[b], phase, tmp);
                turn_roots(tmp, roots, turns[ib]);
                lerp_pose(out, tmp, u);
            }
        }
        Source::Blend2D(b) => {
            // Incremental nlerp in weight order: the running pose of weight `total` meets the next point by `w / (total + w)`.
            let mut total = 0.0;
            for (i, w) in blend2d_weights(b, params) {
                if w <= 0.0 {
                    continue;
                }
                let clip = &clips[b.points[i].1];
                if total <= 0.0 {
                    get(clip, phase, out);
                    turn_roots(out, roots, b.turns[i]);
                    total = w;
                } else {
                    get(clip, phase, tmp);
                    turn_roots(tmp, roots, b.turns[i]);
                    total += w;
                    lerp_pose(out, tmp, w / total);
                }
            }
            if total <= 0.0 {
                out.copy_from_slice(rest);
            }
        }
        Source::States(m) => {
            let (st, pc, pp) = machine;
            let cur = &m.states[st.current];
            let none = (st, 0.0, 0.0);
            match st.previous {
                Some(p) if st.duration > 0.0 => {
                    let prev = &m.states[p];
                    let u = clamp(st.elapsed / st.duration, 0.0, 1.0);
                    sample_source(&prev.source, pp, prev.looping, none, params, clips, rest, roots, out, tmp, &mut [], reference);
                    sample_source(&cur.source, pc, cur.looping, none, params, clips, rest, roots, extra, tmp, &mut [], reference);
                    lerp_pose(out, extra, u);
                }
                _ => sample_source(&cur.source, pc, cur.looping, none, params, clips, rest, roots, out, tmp, &mut [], reference),
            }
        }
    }
}
