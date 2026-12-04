//! The layered documents and their loaders: `etcito.anim-rig` v1 ([`Profile`]) and `etcito.anim-graph` v1
//! ([`Graph`]). A document is data; everything is resolved to indices at load, the evaluator never looks at a name.
//! Every failure keeps a JSON pointer first: `/layers/0/source/clip: no clip 'nope' provided`.

use super::Armature;
use super::qm::*;
use raa_anim::{JsonValue, parse};
use raa_ik::AimBone;

pub const FORMAT: &str = "etcito.anim-graph";
pub const PROFILE_FORMAT: &str = "etcito.anim-rig";
/// The newest `etcito.anim-graph` version. Version 1 files load unchanged; version 2 adds the `blend2d` and `states`
/// layer sources (a version 1 file naming one is refused at its `kind`, so an older brick refuses a version 2 file at
/// `/version` instead of misreading it).
pub const VERSION: u64 = 2;
/// The `etcito.anim-rig` version.
pub const PROFILE_VERSION: u64 = 1;
/// Parameter slots of one graph (the host's per-instance block; a character graph declares locomotion, posture, action,
/// hold and hand parameters, so 16 was too few).
pub const MAX_PARAMS: usize = 64;
/// IK goal slots of one graph (a character graph uses look, aim, hand, support and use goals, so 4 was too few; the
/// engine's presentation record carries the same count).
pub const MAX_GOALS: usize = 8;
pub const MAX_LAYERS: usize = 16;
pub const MAX_IK: usize = 16;
/// Points of one `blend1d` (a soldier's cover blend has 10 postures, so 8 was too few).
pub const MAX_BLEND_POINTS: usize = 16;
/// States of one `states` source.
pub const MAX_STATES: usize = 16;
/// Transitions of one `states` source.
pub const MAX_TRANSITIONS: usize = 32;
/// Conditions of one transition (all must hold).
pub const MAX_CONDITIONS: usize = 4;
pub use raa_ik::MAX_AIM_BONES;

/// A number that is a constant or `bias + scale * param`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Val {
    Const(f32),
    Param { slot: usize, scale: f32, bias: f32 },
}

impl Val {
    pub fn get(&self, params: &[f32]) -> f32 {
        match *self {
            Val::Const(v) => v,
            Val::Param { slot, scale, bias } => {
                bias + scale * params.get(slot).copied().unwrap_or(0.0)
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Source {
    /// The rig rest pose.
    Rest,
    /// A clip played by the layer timing.
    Clip { clip: usize },
    /// A 1D blend of clips by a parameter; points sorted by `at`.
    Blend1D {
        param: usize,
        points: Vec<(f32, usize)>,
        /// Per point (same order as `points`): quarter turns 0..=3 about the up axis (+Y) applied to the root bones of
        /// that clip's sample (point field `yaw`, degrees, a multiple of 90): a clip authored facing another way.
        turns: Vec<u8>,
    },
    /// A clip frozen at a phase (0..1) given by a value (a lean amount, a vault progress).
    Pose { clip: usize, phase: Val },
    /// A 2D blend of clips by two parameters (version 2): barycentric weights in the triangle of a load-time Delaunay
    /// triangulation that contains `(x, y)`, else the projection onto the nearest hull edge. At most three clips are
    /// sampled per frame, all at the layer's one phase (durations and strides blended by the weights, like `blend1d`).
    Blend2D(Box<Blend2D>),
    /// A state machine (version 2): one state's motion plays, a transition whose conditions hold switches to another
    /// with a cross-fade. Its state (current and fading-out state, their phases, the fade progress) lives in the
    /// instance ([`super::Instance::save_state`]).
    States(Box<Machine>),
}

/// The points and geometry of a `blend2d` source.
#[derive(Debug, Clone, PartialEq)]
pub struct Blend2D {
    pub x: usize,
    pub y: usize,
    /// `(position, clip)` in document order.
    pub points: Vec<([f32; 2], usize)>,
    /// Quarter turns of each point's root bones (field `yaw`, as `blend1d`).
    pub turns: Vec<u8>,
    /// Counter-clockwise triangles of point indices (`crate::triangulate`, deterministic).
    pub triangles: Vec<[usize; 3]>,
    /// Counter-clockwise hull edges of point indices.
    pub hull: Vec<[usize; 2]>,
}

/// A comparison of a transition condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CmpOp {
    Gt,
    Ge,
    Lt,
    Le,
    Eq,
    Ne,
}

impl CmpOp {
    pub fn holds(self, a: f32, b: f32) -> bool {
        match self {
            CmpOp::Gt => a > b,
            CmpOp::Ge => a >= b,
            CmpOp::Lt => a < b,
            CmpOp::Le => a <= b,
            CmpOp::Eq => a == b,
            CmpOp::Ne => a != b,
        }
    }
}

/// `param op value`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Condition {
    pub param: usize,
    pub op: CmpOp,
    pub value: f32,
}

/// One state: a motion (any source but `states`), its clock rate factor and whether it loops.
#[derive(Debug, Clone, PartialEq)]
pub struct State {
    pub name: String,
    pub source: Source,
    pub rate: f32,
    pub looping: bool,
}

/// A transition, tested in document order once per evaluation; the first that holds fires.
#[derive(Debug, Clone, PartialEq)]
pub struct Transition {
    /// The state it leaves (`None` = any state but `to`).
    pub from: Option<usize>,
    pub to: usize,
    /// All must hold (none = always).
    pub when: Vec<Condition>,
    /// The phase of the current state at or beyond which it may fire (0 = any time; a one-shot state ends at 1).
    pub exit: f32,
    /// Cross-fade seconds (0 = a cut).
    pub duration: f32,
    /// The new state starts at the current state's phase instead of 0 (locomotion cycles that share a gait).
    pub sync: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Machine {
    pub states: Vec<State>,
    pub transitions: Vec<Transition>,
    pub initial: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Timing {
    /// The instance clock: the phase advances `rate / clip seconds` per second.
    Clock { rate: f32 },
    /// The phase (or seconds) is a parameter written by the game.
    Param { slot: usize, seconds: bool },
    /// The parameter is a ground speed (metres per second): the phase advances `speed / stride` per second, the stride
    /// being the clips' own (`BakedClip::stride`, blended like the clips); a clip without a stride runs on the clock.
    Stride { slot: usize },
}

#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub name: String,
    pub source: Source,
    pub mask: Option<usize>,
    pub additive: bool,
    pub weight: Val,
    pub timing: Timing,
    pub looping: bool,
    /// Seconds of the layer's cross-fades (0 = none): its weight moves toward the written weight at `1 / fade` per
    /// second, a change of the sampled clips with no clip in common fades from the layer's previous pose, and a layer
    /// whose weight drops to 0 fades out on its last pose.
    pub fade: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub enum IkKind {
    /// Root, mid and tip bones of a limb; the goal places the tip, its pole bends the mid joint.
    TwoBone { root: usize, mid: usize, tip: usize },
    /// A chain turned so that `axis` (in the local frame of `bone`) points at the goal.
    Aim {
        bone: usize,
        axis: V3,
        chain: Vec<AimBone>,
    },
}

/// Where the twist angle of a `twist` chain comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TwistDriver {
    /// The end bone's local rotation (relative to the source) minus its rest: forearm-type twist, the twist bones
    /// turn WITH the end bone by `weight * angle` (weights grow towards the end).
    End,
    /// The source bone's local rotation (relative to its parent) minus its rest: upper-arm-type twist, the twist
    /// bones turn BACK by `weight * angle`, cancelling that share of the source's twist (weights shrink towards the end).
    Source,
}

/// One twist bone of a `twist` chain: a child of the chain's source and its share of the twist (0..1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwistBone {
    pub bone: usize,
    pub weight: f32,
}

/// A procedural twist distribution (`etcito.anim-rig` chain kind `twist`), resolved at load: it runs after the
/// layers and the IK passes and rewrites only the local rotations of its `bones`.
#[derive(Debug, Clone, PartialEq)]
pub struct TwistChain {
    pub source: usize,
    pub end: usize,
    pub driver: TwistDriver,
    /// Unit twist axis in the source's local frame: the direction of the end bone's rest local translation.
    pub axis: V3,
    pub bones: Vec<TwistBone>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IkPass {
    pub name: String,
    pub kind: IkKind,
    pub goal: usize,
    pub weight: Val,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    pub name: String,
    pub params: Vec<String>,
    pub defaults: Vec<f32>,
    pub goals: Vec<String>,
    /// Per-bone weights of each mask (resolved), with the mask names.
    pub mask_names: Vec<String>,
    pub masks: Vec<Vec<f32>>,
    pub layers: Vec<Layer>,
    pub ik: Vec<IkPass>,
    /// The twist chains run after the IK passes, in order (field `twists`; empty without a profile).
    pub twists: Vec<TwistChain>,
}

fn err<T>(ptr: &str, msg: impl AsRef<str>) -> Result<T, String> {
    Err(format!("{}: {}", ptr, msg.as_ref()))
}

const NULL: JsonValue = JsonValue::Null;

fn get<'a>(v: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    match v {
        JsonValue::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn get_or_null<'a>(v: &'a JsonValue, key: &str) -> &'a JsonValue {
    get(v, key).unwrap_or(&NULL)
}

fn items(v: Option<&JsonValue>) -> &[JsonValue] {
    match v {
        Some(JsonValue::Array(a)) => a,
        _ => &[],
    }
}

fn as_str(v: &JsonValue) -> Option<&str> {
    match v {
        JsonValue::String(s) => Some(s),
        _ => None,
    }
}

fn as_bool(v: Option<&JsonValue>) -> Option<bool> {
    match v {
        Some(JsonValue::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn num(v: &JsonValue, ptr: &str) -> Result<f32, String> {
    match v {
        JsonValue::Number(x) if x.is_finite() => Ok(*x as f32),
        _ => err(ptr, "expected a finite number"),
    }
}

fn opt_num(v: Option<&JsonValue>, default: f32, ptr: &str) -> Result<f32, String> {
    v.map_or(Ok(default), |x| num(x, ptr))
}

fn str_of<'a>(v: &'a JsonValue, ptr: &str) -> Result<&'a str, String> {
    as_str(v).ok_or_else(|| format!("{ptr}: expected a string"))
}

fn find_name(list: &[String], name: &str) -> Option<usize> {
    list.iter().position(|n| n == name)
}

fn bone_of(arm: &Armature, v: &JsonValue, ptr: &str) -> Result<usize, String> {
    let name = str_of(v, ptr)?;
    arm.find(name)
        .map_or_else(|| err(ptr, format!("no bone '{name}' in the rig")), Ok)
}

/// Checks the format and returns the version (1 to `newest`).
fn header(root: &JsonValue, format: &str, newest: u64) -> Result<u64, String> {
    if !matches!(root, JsonValue::Object(_)) {
        return err("/", "expected an object");
    }
    if as_str(get_or_null(root, "format")) != Some(format) {
        return err("/format", format!("expected '{format}'"));
    }
    match get(root, "version") {
        Some(JsonValue::Number(v)) if *v >= 1.0 && *v <= newest as f64 && v.fract() == 0.0 => Ok(*v as u64),
        _ if newest == 1 => err("/version", "expected 1"),
        _ => err("/version", format!("expected 1 to {newest}")),
    }
}

fn parse_text(text: &str) -> Result<JsonValue, String> {
    parse(text).map_err(|e| format!("/: {e}"))
}

fn val(v: &JsonValue, params: &[String], ptr: &str) -> Result<Val, String> {
    if matches!(v, JsonValue::Object(_)) {
        let name = str_of(
            get(v, "param").ok_or_else(|| format!("{ptr}: expected a number or {{param}}"))?,
            &format!("{ptr}/param"),
        )?;
        let slot = find_name(params, name)
            .ok_or_else(|| format!("{ptr}/param: unknown parameter '{name}'"))?;
        Ok(Val::Param {
            slot,
            scale: opt_num(get(v, "scale"), 1.0, &format!("{ptr}/scale"))?,
            bias: opt_num(get(v, "bias"), 0.0, &format!("{ptr}/bias"))?,
        })
    } else {
        Ok(Val::Const(num(v, ptr)?))
    }
}

fn param_of(v: &JsonValue, params: &[String], ptr: &str) -> Result<usize, String> {
    let n = str_of(v, ptr)?;
    find_name(params, n).ok_or_else(|| format!("{ptr}: unknown parameter '{n}'"))
}

/// The quarter turns of a blend point's `yaw` (degrees, a multiple of 90).
fn point_turns(p: &JsonValue, pp: &str) -> Result<u8, String> {
    let yaw = opt_num(get(p, "yaw"), 0.0, &format!("{pp}/yaw"))?;
    let q = yaw / 90.0;
    if q != (q as i32) as f32 || !(-3.0..=3.0).contains(&q) {
        return err(&format!("{pp}/yaw"), "expected a multiple of 90 degrees (-270 to 270)");
    }
    Ok(((q as i32).rem_euclid(4)) as u8)
}

fn points_count(n: usize, min: usize, ptr: &str) -> Result<(), String> {
    if n < min || n > MAX_BLEND_POINTS {
        return err(
            ptr,
            format!("{n} points: {min} to {MAX_BLEND_POINTS} (the anim graph blend point limit)"),
        );
    }
    Ok(())
}

type ClipOf<'a> = &'a dyn Fn(&JsonValue, &str) -> Result<usize, String>;

/// One layer source (or one state's motion: `machine` false refuses a nested `states`).
fn parse_source(
    s: &JsonValue,
    sp: &str,
    version: u64,
    machine: bool,
    params: &[String],
    clip_of: ClipOf<'_>,
) -> Result<Source, String> {
    let kind = as_str(get_or_null(s, "kind"));
    if version < 2 && matches!(kind, Some("blend2d" | "states")) {
        return err(&format!("{sp}/kind"), format!("'{}' needs version 2 (the file says 1)", kind.unwrap_or("")));
    }
    Ok(match kind {
        Some("rest") => Source::Rest,
        Some("clip") => Source::Clip {
            clip: clip_of(get_or_null(s, "clip"), &format!("{sp}/clip"))?,
        },
        Some("pose") => Source::Pose {
            clip: clip_of(get_or_null(s, "clip"), &format!("{sp}/clip"))?,
            phase: val(get_or_null(s, "phase"), params, &format!("{sp}/phase"))?,
        },
        Some("blend1d") => {
            let param = param_of(get_or_null(s, "param"), params, &format!("{sp}/param"))?;
            let mut points = Vec::new();
            let mut point_turn = Vec::new();
            for (j, p) in items(get(s, "points")).iter().enumerate() {
                let pp = format!("{sp}/points/{j}");
                let at = num(get_or_null(p, "at"), &format!("{pp}/at"))?;
                points.push((at, clip_of(get_or_null(p, "clip"), &format!("{pp}/clip"))?));
                point_turn.push(point_turns(p, &pp)?);
            }
            points_count(points.len(), 1, &format!("{sp}/points"))?;
            let mut order: Vec<usize> = (0..points.len()).collect();
            order.sort_by(|&a, &b| {
                points[a].0.partial_cmp(&points[b].0).unwrap_or(core::cmp::Ordering::Equal)
            });
            let turns = order.iter().map(|&i| point_turn[i]).collect();
            let points = order.iter().map(|&i| points[i]).collect();
            Source::Blend1D { param, points, turns }
        }
        Some("blend2d") => {
            let x = param_of(get_or_null(s, "x"), params, &format!("{sp}/x"))?;
            let y = param_of(get_or_null(s, "y"), params, &format!("{sp}/y"))?;
            let mut points = Vec::new();
            let mut turns = Vec::new();
            for (j, p) in items(get(s, "points")).iter().enumerate() {
                let pp = format!("{sp}/points/{j}");
                let at = items(get(p, "at"));
                if at.len() != 2 {
                    return err(&format!("{pp}/at"), "expected [x, y]");
                }
                let at = [num(&at[0], &format!("{pp}/at/0"))?, num(&at[1], &format!("{pp}/at/1"))?];
                points.push((at, clip_of(get_or_null(p, "clip"), &format!("{pp}/clip"))?));
                turns.push(point_turns(p, &pp)?);
            }
            points_count(points.len(), 3, &format!("{sp}/points"))?;
            let at: Vec<[f32; 2]> = points.iter().map(|p| p.0).collect();
            let geometry = crate::triangulation::triangulate(&at, &format!("{sp}/points"))
                .map_err(|e| format!("{}: {} (three or more distinct points that span an area)", e.path, e.message))?;
            Source::Blend2D(Box::new(Blend2D {
                x,
                y,
                points,
                turns,
                triangles: geometry.triangles,
                hull: geometry.hull,
            }))
        }
        Some("states") if machine => parse_machine(s, sp, version, params, clip_of)?,
        Some("states") => return err(&format!("{sp}/kind"), "a state's motion cannot be another state machine"),
        _ => {
            return err(
                &format!("{sp}/kind"),
                if version < 2 { "expected rest, clip, pose or blend1d" } else { "expected rest, clip, pose, blend1d, blend2d or states" },
            );
        }
    })
}

fn parse_machine(
    s: &JsonValue,
    sp: &str,
    version: u64,
    params: &[String],
    clip_of: ClipOf<'_>,
) -> Result<Source, String> {
    let mut states: Vec<State> = Vec::new();
    for (j, st) in items(get(s, "states")).iter().enumerate() {
        let pp = format!("{sp}/states/{j}");
        let name = str_of(get_or_null(st, "name"), &format!("{pp}/name"))?;
        if name.is_empty() || states.iter().any(|x| x.name == name) {
            return err(&format!("{pp}/name"), format!("duplicate or empty state name '{name}'"));
        }
        let motion = get(st, "motion").ok_or_else(|| format!("{pp}/motion: missing"))?;
        let rate = opt_num(get(st, "rate"), 1.0, &format!("{pp}/rate"))?;
        states.push(State {
            name: name.to_string(),
            source: parse_source(motion, &format!("{pp}/motion"), version, false, params, clip_of)?,
            rate,
            looping: as_bool(get(st, "loop")).unwrap_or(true),
        });
    }
    if states.is_empty() || states.len() > MAX_STATES {
        return err(&format!("{sp}/states"), format!("{} states: 1 to {MAX_STATES} (the anim graph state limit)", states.len()));
    }
    let state_of = |v: &JsonValue, ptr: &str| -> Result<usize, String> {
        let n = str_of(v, ptr)?;
        states.iter().position(|x| x.name == n).ok_or_else(|| format!("{ptr}: no state '{n}'"))
    };
    let initial = match get(s, "initial") {
        None | Some(JsonValue::Null) => 0,
        Some(v) => state_of(v, &format!("{sp}/initial"))?,
    };
    let mut transitions = Vec::new();
    for (j, t) in items(get(s, "transitions")).iter().enumerate() {
        let pp = format!("{sp}/transitions/{j}");
        let from = match get(t, "from") {
            None | Some(JsonValue::Null) => None,
            Some(JsonValue::String(n)) if n == "*" => None,
            Some(v) => Some(state_of(v, &format!("{pp}/from"))?),
        };
        let to = state_of(get_or_null(t, "to"), &format!("{pp}/to"))?;
        if from == Some(to) {
            return err(&format!("{pp}/to"), "a transition to the state it leaves");
        }
        let mut when = Vec::new();
        for (k, c) in items(get(t, "when")).iter().enumerate() {
            let cp = format!("{pp}/when/{k}");
            let op = match as_str(get_or_null(c, "op")) {
                Some(">") => CmpOp::Gt,
                Some(">=") => CmpOp::Ge,
                Some("<") => CmpOp::Lt,
                Some("<=") => CmpOp::Le,
                Some("==") => CmpOp::Eq,
                Some("!=") => CmpOp::Ne,
                _ => return err(&format!("{cp}/op"), "expected >, >=, <, <=, == or !="),
            };
            when.push(Condition {
                param: param_of(get_or_null(c, "param"), params, &format!("{cp}/param"))?,
                op,
                value: num(get_or_null(c, "value"), &format!("{cp}/value"))?,
            });
        }
        if when.len() > MAX_CONDITIONS {
            return err(&format!("{pp}/when"), format!("at most {MAX_CONDITIONS} conditions"));
        }
        let exit = opt_num(get(t, "exit"), 0.0, &format!("{pp}/exit"))?;
        if !(0.0..=1.0).contains(&exit) {
            return err(&format!("{pp}/exit"), "expected a phase from 0 to 1");
        }
        let duration = opt_num(get(t, "duration"), 0.2, &format!("{pp}/duration"))?;
        if !(0.0..=10.0).contains(&duration) {
            return err(&format!("{pp}/duration"), "expected 0 to 10 seconds");
        }
        transitions.push(Transition { from, to, when, exit, duration, sync: as_bool(get(t, "sync")).unwrap_or(false) });
    }
    if transitions.len() > MAX_TRANSITIONS {
        return err(&format!("{sp}/transitions"), format!("at most {MAX_TRANSITIONS} transitions"));
    }
    Ok(Source::States(Box::new(Machine { states, transitions, initial })))
}

fn unit_axis(v: &JsonValue, ptr: &str) -> Result<V3, String> {
    let a = match v {
        JsonValue::Array(a) if a.len() == 3 => a,
        _ => return err(ptr, "expected [x, y, z]"),
    };
    let x = [num(&a[0], ptr)?, num(&a[1], ptr)?, num(&a[2], ptr)?];
    let l = (x[0] * x[0] + x[1] * x[1] + x[2] * x[2]).sqrt();
    if l < 1e-6 {
        return err(ptr, "axis must not be zero");
    }
    Ok(scale(x, 1.0 / l))
}

/// Per-bone weights of the masks of `v`: weights start at `base`; entries apply in order and set the weight of the
/// bone they cover (and its descendants when `subtree`, default true), ramping up over `feather` bone levels.
fn parse_masks(
    v: Option<&JsonValue>,
    arm: &Armature,
    base: &str,
) -> Result<Vec<(String, Vec<f32>)>, String> {
    let mut out = Vec::new();
    for (i, m) in items(v).iter().enumerate() {
        let ptr = format!("{base}/{i}");
        let n = str_of(get_or_null(m, "name"), &format!("{ptr}/name"))?;
        let b0 = opt_num(get(m, "base"), 0.0, &format!("{ptr}/base"))?;
        let mut w = vec![clamp(b0, 0.0, 1.0); arm.len()];
        for (j, e) in items(get(m, "entries")).iter().enumerate() {
            let ep = format!("{ptr}/entries/{j}");
            let bone = bone_of(arm, get_or_null(e, "bone"), &format!("{ep}/bone"))?;
            let subtree = as_bool(get(e, "subtree")).unwrap_or(true);
            let weight = clamp(
                opt_num(get(e, "weight"), 1.0, &format!("{ep}/weight"))?,
                0.0,
                1.0,
            );
            let feather = match get(e, "feather") {
                Some(JsonValue::Number(f)) if *f >= 0.0 => *f as f32,
                _ => 0.0,
            };
            for (b, wb) in w.iter_mut().enumerate() {
                if let Some(d) = arm.depth_below(b, bone)
                    && (d == 0 || subtree)
                {
                    let ramp = if feather > 0.0 {
                        ((d as f32 + 1.0) / (feather + 1.0)).min(1.0)
                    } else {
                        1.0
                    };
                    *wb = weight * ramp;
                }
            }
        }
        out.push((n.to_string(), w));
    }
    Ok(out)
}

/// A limb or aim chain declared as data: `{kind: "twoBone", bones: [root, mid, tip]}` or
/// `{kind: "aim", aimBone, axis, bones: [{bone, weight, limitDeg}]}` (a two-bone pass may also use `chain: [..]`).
fn parse_chain(k: &JsonValue, arm: &Armature, ptr: &str) -> Result<IkKind, String> {
    match as_str(get_or_null(k, "kind")) {
        Some("twoBone") => {
            let key = if get(k, "bones").is_some() {
                "bones"
            } else {
                "chain"
            };
            let c = match get(k, key) {
                Some(JsonValue::Array(c)) if c.len() == 3 => c,
                _ => return err(&format!("{ptr}/{key}"), "expected [root, mid, tip]"),
            };
            let (root, mid, tip) = (
                bone_of(arm, &c[0], &format!("{ptr}/{key}/0"))?,
                bone_of(arm, &c[1], &format!("{ptr}/{key}/1"))?,
                bone_of(arm, &c[2], &format!("{ptr}/{key}/2"))?,
            );
            if arm.rig.bones[mid].parent != Some(root) || arm.rig.bones[tip].parent != Some(mid) {
                return err(
                    &format!("{ptr}/{key}"),
                    "each bone must be the child of the previous one",
                );
            }
            Ok(IkKind::TwoBone { root, mid, tip })
        }
        Some("aim") => {
            let bone = bone_of(arm, get_or_null(k, "aimBone"), &format!("{ptr}/aimBone"))?;
            let axis = unit_axis(get_or_null(k, "axis"), &format!("{ptr}/axis"))?;
            let mut chain: Vec<AimBone> = Vec::new();
            for (j, b) in items(get(k, "bones")).iter().enumerate() {
                let bp = format!("{ptr}/bones/{j}");
                let bi = bone_of(arm, get_or_null(b, "bone"), &format!("{bp}/bone"))?;
                if arm.depth_below(bone, bi).is_none() {
                    return err(
                        &format!("{bp}/bone"),
                        "an aim chain bone must be an ancestor of (or be) the aim bone",
                    );
                }
                if let Some(prev) = chain.last().map(|c| c.bone)
                    && arm.depth_below(bi, prev).is_none()
                {
                    return err(
                        &format!("{bp}/bone"),
                        "aim chain bones must go from the root towards the aim bone",
                    );
                }
                let weight = num(get_or_null(b, "weight"), &format!("{bp}/weight"))?;
                if weight <= 0.0 {
                    return err(&format!("{bp}/weight"), "must be positive");
                }
                let limit_deg = opt_num(get(b, "limitDeg"), 180.0, &format!("{bp}/limitDeg"))?;
                chain.push(AimBone {
                    bone: bi,
                    weight,
                    limit: limit_deg * core::f32::consts::PI / 180.0,
                });
            }
            if chain.is_empty() || chain.len() > MAX_AIM_BONES {
                return err(
                    &format!("{ptr}/bones"),
                    format!("1 to {MAX_AIM_BONES} bones"),
                );
            }
            Ok(IkKind::Aim { bone, axis, chain })
        }
        _ => err(&format!("{ptr}/kind"), "expected twoBone or aim"),
    }
}

/// A twist chain declared as data: `{kind: "twist", source, end, driver?: "end" | "source", bones: [{bone, weight}]}`.
/// `end` must be a child of `source`, every twist bone a child of `source` (not `end`, listed once), every weight in
/// 0..1; the axis is the end bone's rest local translation, so the rest segment must not be degenerate.
fn parse_twist(k: &JsonValue, arm: &Armature, ptr: &str) -> Result<TwistChain, String> {
    let source = bone_of(arm, get_or_null(k, "source"), &format!("{ptr}/source"))?;
    let end = bone_of(arm, get_or_null(k, "end"), &format!("{ptr}/end"))?;
    if arm.rig.bones[end].parent != Some(source) {
        return err(
            &format!("{ptr}/end"),
            "the end bone must be a child of the source bone",
        );
    }
    let driver = match get(k, "driver") {
        None | Some(JsonValue::Null) => TwistDriver::End,
        Some(v) => match as_str(v) {
            Some("end") => TwistDriver::End,
            Some("source") => TwistDriver::Source,
            _ => return err(&format!("{ptr}/driver"), "expected end or source"),
        },
    };
    let t = arm.rest[end].t;
    let l = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    if l <= 1e-6 {
        return err(
            &format!("{ptr}/end"),
            "the end bone's rest translation is zero: no twist axis",
        );
    }
    let axis = scale(t, 1.0 / l);
    let list = match get(k, "bones") {
        Some(JsonValue::Array(a)) => a,
        _ => return err(&format!("{ptr}/bones"), "expected [{bone, weight}]"),
    };
    let mut bones: Vec<TwistBone> = Vec::new();
    for (j, b) in list.iter().enumerate() {
        let bp = format!("{ptr}/bones/{j}");
        let bone = bone_of(arm, get_or_null(b, "bone"), &format!("{bp}/bone"))?;
        if bone == source || bone == end {
            return err(
                &format!("{bp}/bone"),
                "a twist bone must not be the source or the end bone",
            );
        }
        if arm.rig.bones[bone].parent != Some(source) {
            return err(
                &format!("{bp}/bone"),
                "a twist bone must be a child of the source bone",
            );
        }
        if bones.iter().any(|x| x.bone == bone) {
            return err(&format!("{bp}/bone"), "listed twice");
        }
        let weight = num(get_or_null(b, "weight"), &format!("{bp}/weight"))?;
        if !(0.0..=1.0).contains(&weight) {
            return err(&format!("{bp}/weight"), "expected 0..1");
        }
        bones.push(TwistBone { bone, weight });
    }
    if bones.is_empty() || bones.len() > MAX_AIM_BONES {
        return err(
            &format!("{ptr}/bones"),
            format!("1 to {MAX_AIM_BONES} bones"),
        );
    }
    Ok(TwistChain {
        source,
        end,
        driver,
        axis,
        bones,
    })
}

/// The rig-specific half of the data (`etcito.anim-rig` v1): named bone masks and named chains. A graph refers to
/// these names, so switching the rig is switching this file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Profile {
    pub rig: String,
    pub mask_names: Vec<String>,
    pub masks: Vec<Vec<f32>>,
    pub chain_names: Vec<String>,
    pub chains: Vec<IkKind>,
    /// The `twist` chains, apart from the IK chains (a graph runs them after its IK passes, field `twists`).
    pub twist_names: Vec<String>,
    pub twists: Vec<TwistChain>,
}

impl Profile {
    pub fn from_json(text: &str, arm: &Armature) -> Result<Profile, String> {
        let root = parse_text(text)?;
        header(&root, PROFILE_FORMAT, PROFILE_VERSION)?;
        let mut p = Profile {
            rig: as_str(get_or_null(&root, "rig")).unwrap_or("").to_string(),
            ..Profile::default()
        };
        for (n, w) in parse_masks(get(&root, "masks"), arm, "/masks")? {
            p.mask_names.push(n);
            p.masks.push(w);
        }
        for (i, c) in items(get(&root, "chains")).iter().enumerate() {
            let ptr = format!("/chains/{i}");
            let n = str_of(get_or_null(c, "name"), &format!("{ptr}/name"))?;
            match as_str(get_or_null(c, "kind")) {
                Some("twist") => {
                    if p.twist_names.iter().chain(&p.chain_names).any(|x| x == n) {
                        return err(&format!("{ptr}/name"), format!("duplicate chain '{n}'"));
                    }
                    p.twists.push(parse_twist(c, arm, &ptr)?);
                    p.twist_names.push(n.to_string());
                }
                Some("twoBone" | "aim") => {
                    if p.twist_names.iter().any(|x| x == n) {
                        return err(&format!("{ptr}/name"), format!("duplicate chain '{n}'"));
                    }
                    p.chains.push(parse_chain(c, arm, &ptr)?);
                    p.chain_names.push(n.to_string());
                }
                _ => return err(&format!("{ptr}/kind"), "expected twoBone, aim or twist"),
            }
        }
        if p.twists.len() > MAX_IK {
            return err("/chains", format!("at most {MAX_IK} twist chains"));
        }
        Ok(p)
    }
}

impl Graph {
    /// Parses and resolves a graph against `arm` and the clip names the host provides.
    pub fn from_json(text: &str, arm: &Armature, clips: &[String]) -> Result<Graph, String> {
        Graph::from_json_with(text, None, arm, clips)
    }

    /// Like `from_json`, resolving mask and chain names through the rig `profile`.
    pub fn from_json_with(
        text: &str,
        profile: Option<&Profile>,
        arm: &Armature,
        clips: &[String],
    ) -> Result<Graph, String> {
        let o = parse_text(text)?;
        let version = header(&o, FORMAT, VERSION)?;
        let name = as_str(get_or_null(&o, "name")).unwrap_or("").to_string();
        let mut params = Vec::new();
        let mut defaults = Vec::new();
        for (i, p) in items(get(&o, "params")).iter().enumerate() {
            let ptr = format!("/params/{i}");
            let n = str_of(get_or_null(p, "name"), &format!("{ptr}/name"))?;
            if params.iter().any(|x| x == n) {
                return err(&ptr, format!("duplicate parameter '{n}'"));
            }
            params.push(n.to_string());
            defaults.push(opt_num(get(p, "default"), 0.0, &format!("{ptr}/default"))?);
        }
        if params.len() > MAX_PARAMS {
            return err("/params", format!("{} parameters: at most {MAX_PARAMS} (the anim graph parameter limit)", params.len()));
        }
        let mut goals = Vec::new();
        for (i, g) in items(get(&o, "goals")).iter().enumerate() {
            goals.push(str_of(g, &format!("/goals/{i}"))?.to_string());
        }
        if goals.len() > MAX_GOALS {
            return err("/goals", format!("{} goals: at most {MAX_GOALS} (the anim graph goal limit)", goals.len()));
        }
        // Masks: the rig profile's, then the graph's own (a graph mask replaces a profile mask of the same name).
        let mut mask_names: Vec<String> = Vec::new();
        let mut masks: Vec<Vec<f32>> = Vec::new();
        if let Some(p) = profile {
            mask_names.extend(p.mask_names.iter().cloned());
            masks.extend(p.masks.iter().cloned());
        }
        for (n, w) in parse_masks(get(&o, "masks"), arm, "/masks")? {
            match find_name(&mask_names, &n) {
                Some(i) => masks[i] = w,
                None => {
                    mask_names.push(n);
                    masks.push(w);
                }
            }
        }
        let clip_of = |v: &JsonValue, ptr: &str| -> Result<usize, String> {
            let n = str_of(v, ptr)?;
            find_name(clips, n).map_or_else(|| err(ptr, format!("no clip '{n}' provided")), Ok)
        };
        let mut layers = Vec::new();
        for (i, l) in items(get(&o, "layers")).iter().enumerate() {
            let ptr = format!("/layers/{i}");
            let s = get(l, "source").ok_or_else(|| format!("{ptr}/source: missing"))?;
            let sp = format!("{ptr}/source");
            let source = parse_source(s, &sp, version, true, &params, &clip_of)?;
            let mask = match get(l, "mask") {
                None | Some(JsonValue::Null) => None,
                Some(m) => {
                    let n = str_of(m, &format!("{ptr}/mask"))?;
                    Some(
                        find_name(&mask_names, n)
                            .ok_or_else(|| format!("{ptr}/mask: unknown mask '{n}'"))?,
                    )
                }
            };
            let additive = match as_str(get_or_null(l, "mode")).unwrap_or("override") {
                "override" => false,
                "additive" => true,
                _ => return err(&format!("{ptr}/mode"), "expected override or additive"),
            };
            let weight = get(l, "weight").map_or(Ok(Val::Const(1.0)), |w| {
                val(w, &params, &format!("{ptr}/weight"))
            })?;
            let timing = match get(l, "timing") {
                None | Some(JsonValue::Null) => Timing::Clock { rate: 1.0 },
                Some(t) => {
                    let tp = format!("{ptr}/timing");
                    if let Some(pn) = get(t, "param") {
                        let n = str_of(pn, &format!("{tp}/param"))?;
                        let slot = find_name(&params, n)
                            .ok_or_else(|| format!("{tp}/param: unknown parameter '{n}'"))?;
                        match as_str(get_or_null(t, "unit")).unwrap_or("phase") {
                            "phase" => Timing::Param { slot, seconds: false },
                            "seconds" => Timing::Param { slot, seconds: true },
                            "stride" => Timing::Stride { slot },
                            _ => return err(&format!("{tp}/unit"), "expected phase, seconds or stride"),
                        }
                    } else {
                        Timing::Clock {
                            rate: opt_num(get(t, "rate"), 1.0, &format!("{tp}/rate"))?,
                        }
                    }
                }
            };
            layers.push(Layer {
                name: as_str(get_or_null(l, "name")).unwrap_or("").to_string(),
                source,
                mask,
                additive,
                weight,
                timing,
                looping: as_bool(get(l, "loop")).unwrap_or(true),
                fade: {
                    let f = opt_num(get(l, "fade"), 0.0, &format!("{ptr}/fade"))?;
                    if !(0.0..=10.0).contains(&f) {
                        return err(&format!("{ptr}/fade"), "expected 0 to 10 seconds");
                    }
                    f
                },
            });
        }
        if layers.len() > MAX_LAYERS {
            return err("/layers", format!("at most {MAX_LAYERS} layers"));
        }
        let mut ik = Vec::new();
        for (i, k) in items(get(&o, "ik")).iter().enumerate() {
            let ptr = format!("/ik/{i}");
            let gn = str_of(get_or_null(k, "goal"), &format!("{ptr}/goal"))?;
            let goal =
                find_name(&goals, gn).ok_or_else(|| format!("{ptr}/goal: unknown goal '{gn}'"))?;
            let weight = get(k, "weight").map_or(Ok(Val::Const(1.0)), |w| {
                val(w, &params, &format!("{ptr}/weight"))
            })?;
            let kind = match get(k, "chain") {
                Some(JsonValue::String(cn)) => {
                    let p = profile.ok_or_else(|| {
                        format!("{ptr}/chain: names a rig chain but no rig profile was given")
                    })?;
                    if find_name(&p.twist_names, cn).is_some() {
                        return err(
                            &format!("{ptr}/chain"),
                            format!(
                                "'{cn}' is a twist chain: it runs from the graph's twists, not as an IK pass"
                            ),
                        );
                    }
                    let i = find_name(&p.chain_names, cn).ok_or_else(|| {
                        format!("{ptr}/chain: no chain '{cn}' in the rig profile")
                    })?;
                    p.chains[i].clone()
                }
                _ => parse_chain(k, arm, &ptr)?,
            };
            ik.push(IkPass {
                name: as_str(get_or_null(k, "name")).unwrap_or("").to_string(),
                kind,
                goal,
                weight,
            });
        }
        if ik.len() > MAX_IK {
            return err("/ik", format!("at most {MAX_IK} passes"));
        }
        // Twist chains: absent, null or `true` = every twist chain of the profile in profile order (none without a
        // profile, so a graph without the field behaves as before twist chains existed), `false` = none, a list =
        // those twist chains of the profile, in list order.
        let twists = match get(&o, "twists") {
            None | Some(JsonValue::Null) | Some(JsonValue::Bool(true)) => {
                profile.map_or_else(Vec::new, |p| p.twists.clone())
            }
            Some(JsonValue::Bool(false)) => Vec::new(),
            Some(JsonValue::Array(list)) => {
                let mut out = Vec::new();
                let mut seen: Vec<usize> = Vec::new();
                for (i, v) in list.iter().enumerate() {
                    let ptr = format!("/twists/{i}");
                    let cn = str_of(v, &ptr)?;
                    let p = profile.ok_or_else(|| {
                        format!("{ptr}: names a rig twist chain but no rig profile was given")
                    })?;
                    let ti = find_name(&p.twist_names, cn).ok_or_else(|| {
                        if find_name(&p.chain_names, cn).is_some() {
                            format!("{ptr}: '{cn}' is an IK chain, not a twist chain")
                        } else {
                            format!("{ptr}: no twist chain '{cn}' in the rig profile")
                        }
                    })?;
                    if seen.contains(&ti) {
                        return err(&ptr, format!("twist chain '{cn}' listed twice"));
                    }
                    seen.push(ti);
                    out.push(p.twists[ti].clone());
                }
                if out.len() > MAX_IK {
                    return err("/twists", format!("at most {MAX_IK} twist chains"));
                }
                out
            }
            Some(_) => {
                return err(
                    "/twists",
                    "expected true, false or a list of twist chain names",
                );
            }
        };
        Ok(Graph {
            name,
            params,
            defaults,
            goals,
            mask_names,
            masks,
            layers,
            ik,
            twists,
        })
    }
}
