//! Dense clip tables the evaluator samples, and the native documents:
//!
//! * `etcito.anim-skeleton` v1: `{ bones: [{ name, parent: name | null, t: [3], r: [x, y, z, w], s: [3] }] }`, a parent
//!   precedes its child (at most [`raa_anim::MAX_BONES`] bones, bone names of any text).
//! * `etcito.anim-clip` v1: `{ name, lengthTicks, hz?, loop?, tracks: [{ bone, channel: translation | rotation | scale,
//!   keys: [{ tick, v: [..], interp?: LINEAR | CONSTANT }] }] }`. A bone or channel without a track keeps the rest value.
//!
//! A clip is baked to every integer tick `0..=lengthTicks` at load (the only allocation of a clip); playback blends two
//! ticks. Memory of a baked clip: 40 bytes x bones x (ticks + 1) (342 bones, 60 ticks: 834 KiB).

use super::qm::*;
use super::{Armature, Trs};
use raa_anim::{JsonValue, parse};

pub const SKELETON_FORMAT: &str = "etcito.anim-skeleton";
pub const CLIP_FORMAT: &str = "etcito.anim-clip";
/// The tick rate clips are baked at.
pub const TICK_HZ: f32 = 30.0;

/// A clip baked to local transforms at integer ticks `0..=length_ticks` (bone-major inside a tick).
#[derive(Debug, Clone)]
pub struct BakedClip {
    pub name: String,
    pub hz: f32,
    pub length_ticks: u32,
    pub bones: usize,
    pub frames: Vec<Trs>,
    /// The clip's own `loop` flag (the layers decide how they play it).
    pub looping: bool,
    /// The load-time retarget scale of a shared `raa.clip` v3 (`H_rig / refPelvisHeight`, raa_anim::retarget);
    /// 1 for every other clip. A character's stride and speed are the clip's `meta` values times this scale.
    pub scale: f32,
    /// The character's stride, metres per locomotion cycle (`meta.stride * scale` of a shared clip); 0 when unknown.
    /// A layer timed by `unit: "stride"` advances its phase by the distance over this stride.
    pub stride: f32,
}

impl BakedClip {
    pub fn new(
        name: &str,
        hz: f32,
        length_ticks: u32,
        bones: usize,
        frames: Vec<Trs>,
    ) -> Result<BakedClip, String> {
        if length_ticks == 0 || hz <= 0.0 {
            return Err(format!("clip '{name}': length and rate must be positive"));
        }
        if frames.len() != (length_ticks as usize + 1) * bones {
            return Err(format!(
                "clip '{name}': {} transforms, expected {}",
                frames.len(),
                (length_ticks as usize + 1) * bones
            ));
        }
        Ok(BakedClip {
            name: name.to_string(),
            hz,
            length_ticks,
            bones,
            frames,
            looping: false,
            scale: 1.0,
            stride: 0.0,
        })
    }

    /// Bakes a `raa.clip` document clip at every tick against `arm` (the armature of its rig). A shared v3 clip was
    /// already retargeted to that rig by `raa_anim::Clip::load` (skeleton mode, raa_anim::retarget).
    pub fn bake(arm: &Armature, name: &str, clip: &raa_anim::Clip) -> Result<BakedClip, String> {
        let n = arm.len();
        let track_bones = clip.track_bones(&arm.rig).map_err(|e| e.to_string())?;
        let mut frames = vec![arm.rest[0]; (clip.length_ticks as usize + 1) * n];
        for tick in 0..=clip.length_ticks {
            let at = tick as usize * n;
            clip.local_pose_at_into(
                &arm.rig,
                &arm.rest,
                &track_bones,
                tick,
                &mut frames[at..at + n],
            )
            .map_err(|e| e.to_string())?;
        }
        let mut baked = BakedClip::new(name, TICK_HZ, clip.length_ticks, n, frames)?;
        baked.looping = clip.looping;
        baked.scale = clip.retarget_scale;
        baked.stride = clip.stride().filter(|v| v.is_finite() && *v > 0.0).unwrap_or(0.0);
        Ok(baked)
    }

    pub fn seconds(&self) -> f32 {
        self.length_ticks as f32 / self.hz
    }

    fn frame(&self, tick: u32) -> &[Trs] {
        let a = tick as usize * self.bones;
        &self.frames[a..a + self.bones]
    }

    /// The pose at normalised phase `phase`: looping wraps into [0, 1), otherwise it clamps. Two baked ticks are
    /// blended (nlerp for rotations). Writes `out` (one entry per bone).
    pub fn sample_phase(&self, phase: f32, looping: bool, out: &mut [Trs]) {
        let l = self.length_ticks;
        let lf = l as f32;
        let (a, b, u) = if looping {
            let p = phase - phase.floor();
            let t = p * lf;
            let a = (t.floor() as u32).min(l - 1);
            (a, (a + 1) % l, t - a as f32)
        } else {
            let t = clamp(phase, 0.0, 1.0) * lf;
            let a = (t.floor() as u32).min(l - 1);
            (a, a + 1, t - a as f32)
        };
        let (fa, fb) = (self.frame(a), self.frame(b));
        for i in 0..self.bones {
            out[i] = Trs {
                t: lerp3(fa[i].t, fb[i].t, u),
                r: qnlerp(fa[i].r, fb[i].r, u),
                s: lerp3(fa[i].s, fb[i].s, u),
            };
        }
    }

    /// The first baked tick (the reference of an additive layer).
    pub fn first_frame(&self, out: &mut [Trs]) {
        out[..self.bones].copy_from_slice(self.frame(0));
    }
}

fn get<'a>(v: &'a JsonValue, key: &str) -> Option<&'a JsonValue> {
    match v {
        JsonValue::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

fn str_at<'a>(v: &'a JsonValue, key: &str, ptr: &str) -> Result<&'a str, String> {
    match get(v, key) {
        Some(JsonValue::String(s)) => Ok(s),
        _ => Err(format!("{ptr}/{key}: expected a string")),
    }
}

fn items<'a>(v: &'a JsonValue, key: &str) -> &'a [JsonValue] {
    match get(v, key) {
        Some(JsonValue::Array(a)) => a,
        _ => &[],
    }
}

fn floats<const N: usize>(v: Option<&JsonValue>, ptr: &str) -> Result<[f32; N], String> {
    let a = match v {
        Some(JsonValue::Array(a)) if a.len() == N => a,
        _ => return Err(format!("{ptr}: expected {N} numbers")),
    };
    let mut o = [0.0f32; N];
    for (i, x) in a.iter().enumerate() {
        o[i] = match x {
            JsonValue::Number(x) if x.is_finite() => *x as f32,
            _ => return Err(format!("{ptr}/{i}: expected a finite number")),
        };
    }
    Ok(o)
}

fn header(v: &JsonValue, format: &str) -> Result<(), String> {
    let ok = matches!(get(v, "format"), Some(JsonValue::String(f)) if f == format)
        && get(v, "version") == Some(&JsonValue::Number(1.0));
    if ok {
        Ok(())
    } else {
        Err(format!("/format: expected '{format}' version 1"))
    }
}

/// Parses an `etcito.anim-skeleton` document.
pub fn native_skeleton(text: &str) -> Result<Armature, String> {
    let v = parse(text).map_err(|e| format!("/: {e}"))?;
    header(&v, SKELETON_FORMAT)?;
    let bones = match get(&v, "bones") {
        Some(JsonValue::Array(a)) => a,
        _ => return Err("/bones: expected an array".into()),
    };
    let (mut names, mut parent, mut rest): (Vec<String>, Vec<Option<usize>>, Vec<Trs>) =
        (Vec::new(), Vec::new(), Vec::new());
    for (i, b) in bones.iter().enumerate() {
        let p = format!("/bones/{i}");
        let name = str_at(b, "name", &p)?;
        if names.iter().any(|n| n == name) {
            return Err(format!("{p}/name: duplicate bone '{name}'"));
        }
        parent.push(match get(b, "parent") {
            Some(JsonValue::Null) | None => None,
            Some(JsonValue::String(s)) => Some(
                names
                    .iter()
                    .position(|n| n == s)
                    .ok_or_else(|| format!("{p}/parent: '{s}' is not an earlier bone"))?,
            ),
            _ => return Err(format!("{p}/parent: expected a bone name or null")),
        });
        rest.push(Trs {
            t: floats(get(b, "t"), &format!("{p}/t"))?,
            r: qnorm(floats::<4>(get(b, "r"), &format!("{p}/r"))?),
            s: floats(get(b, "s"), &format!("{p}/s"))?,
        });
        names.push(name.to_string());
    }
    Armature::new(names, parent, rest)
}

struct Key {
    tick: u32,
    v: [f32; 4],
    linear: bool,
}

fn eval_track(keys: &[Key], tick: u32, rot: bool) -> [f32; 4] {
    let first = &keys[0];
    let last = &keys[keys.len() - 1];
    if tick <= first.tick {
        return first.v;
    }
    if tick >= last.tick {
        return last.v;
    }
    let mut i = 0;
    while keys[i + 1].tick <= tick {
        i += 1;
    }
    let (a, b) = (&keys[i], &keys[i + 1]);
    if !a.linear {
        return a.v;
    }
    let u = (tick - a.tick) as f32 / (b.tick - a.tick) as f32;
    if rot {
        qnlerp(a.v, b.v, u)
    } else {
        [
            a.v[0] + (b.v[0] - a.v[0]) * u,
            a.v[1] + (b.v[1] - a.v[1]) * u,
            a.v[2] + (b.v[2] - a.v[2]) * u,
            0.0,
        ]
    }
}

/// Parses and bakes an `etcito.anim-clip` document for `arm`; the clip carries its `loop` flag.
pub fn native_clip(text: &str, arm: &Armature) -> Result<BakedClip, String> {
    let v = parse(text).map_err(|e| format!("/: {e}"))?;
    header(&v, CLIP_FORMAT)?;
    let name = match get(&v, "name") {
        Some(JsonValue::String(s)) => s.as_str(),
        _ => "",
    };
    let length = match get(&v, "lengthTicks") {
        Some(JsonValue::Number(l)) if *l >= 1.0 && *l <= 1_000_000.0 && l.fract() == 0.0 => {
            *l as u32
        }
        _ => return Err("/lengthTicks: expected an integer >= 1".into()),
    };
    let hz = match get(&v, "hz") {
        Some(JsonValue::Number(h)) => *h as f32,
        _ => TICK_HZ,
    };
    let looping = matches!(get(&v, "loop"), Some(JsonValue::Bool(true)));
    let n = arm.len();
    let mut tracks: Vec<[Option<Vec<Key>>; 3]> = (0..n).map(|_| [None, None, None]).collect();
    for (i, t) in items(&v, "tracks").iter().enumerate() {
        let p = format!("/tracks/{i}");
        let bn = str_at(t, "bone", &p)?;
        let b = arm
            .find(bn)
            .ok_or_else(|| format!("{p}/bone: no bone '{bn}'"))?;
        let ch = match get(t, "channel") {
            Some(JsonValue::String(c)) if c == "translation" => 0,
            Some(JsonValue::String(c)) if c == "rotation" => 1,
            Some(JsonValue::String(c)) if c == "scale" => 2,
            _ => {
                return Err(format!(
                    "{p}/channel: expected translation, rotation or scale"
                ));
            }
        };
        if tracks[b][ch].is_some() {
            return Err(format!("{p}: duplicate track for bone '{bn}'"));
        }
        let mut keys: Vec<Key> = Vec::new();
        for (j, k) in items(t, "keys").iter().enumerate() {
            let kp = format!("{p}/keys/{j}");
            let tick = match get(k, "tick") {
                Some(JsonValue::Number(t)) if *t >= 0.0 && t.fract() == 0.0 => *t as u32,
                _ => return Err(format!("{kp}/tick: expected an integer")),
            };
            if keys.last().is_some_and(|l| l.tick >= tick) {
                return Err(format!("{kp}/tick: keys must ascend"));
            }
            let mut val = [0.0f32; 4];
            if ch == 1 {
                val = qnorm(floats::<4>(get(k, "v"), &format!("{kp}/v"))?);
            } else {
                let a = floats::<3>(get(k, "v"), &format!("{kp}/v"))?;
                val[..3].copy_from_slice(&a);
            }
            let linear = match get(k, "interp") {
                None => true,
                Some(JsonValue::String(s)) if s == "LINEAR" => true,
                Some(JsonValue::String(s)) if s == "CONSTANT" => false,
                Some(JsonValue::String(other)) => {
                    return Err(format!(
                        "{kp}/interp: '{other}' is not supported (LINEAR or CONSTANT)"
                    ));
                }
                _ => return Err(format!("{kp}/interp: expected a string")),
            };
            keys.push(Key {
                tick,
                v: val,
                linear,
            });
        }
        if keys.is_empty() {
            return Err(format!("{p}/keys: at least one key"));
        }
        tracks[b][ch] = Some(keys);
    }
    let mut frames = Vec::with_capacity((length as usize + 1) * n);
    for tick in 0..=length {
        for (b, tr) in tracks.iter().enumerate() {
            let mut x = arm.rest[b];
            if let Some(k) = &tr[0] {
                let a = eval_track(k, tick, false);
                x.t = [a[0], a[1], a[2]];
            }
            if let Some(k) = &tr[1] {
                x.r = eval_track(k, tick, true);
            }
            if let Some(k) = &tr[2] {
                let a = eval_track(k, tick, false);
                x.s = [a[0], a[1], a[2]];
            }
            frames.push(x);
        }
    }
    let mut clip = BakedClip::new(name, hz, length, n, frames)?;
    clip.looping = looping;
    Ok(clip)
}
