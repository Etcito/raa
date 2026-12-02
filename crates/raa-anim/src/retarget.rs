//! Shared clips (`raa.clip` v3): the skeleton-normalised `retarget` block, the `meta` block and the load-time
//! retarget of a clip to the rig it is bound to.
//!
//! A shared clip is authored once for a skeleton (a rig name such as `humanoid`) and bound to every character on
//! it. The characters share bone names and local rest rotations and differ only in joint positions (bone lengths).
//! The clip stores rotations plus the translation of the root-motion bones; [`retarget_tracks`] adapts the prepared
//! runtime keys to the target rig when the clip is loaded (never the stored source keys, so canonical writing is
//! unchanged), following Unreal's `skeleton` translation retargeting:
//!
//! * `s = H_rig / refPelvisHeight`, with `H_rig` the model-space height (Y) of the `pelvis` bone in the rig's rest
//!   pose;
//! * translation track of a bone listed in `refBones`: scaled by `|rest_rig(bone).t| / |refBones[bone]|` (`s` when
//!   either length is below 1e-6);
//! * translation track of the pelvis bone: with `refPelvisRest` (the reference rest LOCAL translation of the pelvis,
//!   in the frame of the track values) `t = rest_rig(pelvis).t + s * (v - refPelvisRest)`, so the character keeps its
//!   own rest pelvis offset and only the motion is scaled; without it `t = s * v`. BEZIER handle offsets times `s`;
//! * translation track of the rig root: scaled by `s` (handles too);
//! * translation track of any other bone: ignored, the bone keeps the rig's rest translation (its bone length);
//! * rotation and scale tracks: untouched.
//!
//! `meta.stride` (metres per cycle) and `meta.speed` (metres per second) are measured at the reference scale; the
//! character's values are `meta * s` ([`crate::Clip::stride`], [`crate::Clip::speed`]).

use crate::{
    AnimError, Channel, JsonValue, Rig, clip::ClipTrack, json::pointer_child, pose::LocalPose,
};

/// The only retarget mode: rotations from the clip, bone lengths from the rig, root-motion translation scaled.
pub const RETARGET_SKELETON: &str = "skeleton";
/// The pelvis bone name when `retarget.pelvis` is absent.
pub const DEFAULT_PELVIS: &str = "pelvis";
const MIN_LENGTH: f32 = 1e-6;

/// The `retarget` block of a v3 clip. Numbers keep their source values for canonical writing.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipRetarget {
    /// Informational name of the character or rig source the clip was authored on.
    pub ref_rig: Option<String>,
    /// The pelvis bone (absent = `pelvis`).
    pub pelvis: Option<String>,
    /// Model-space rest height of the pelvis of the reference character, metres (> 0).
    pub ref_pelvis_height: JsonValue,
    /// Reference rest local translation of the pelvis bone (same frame as its track values): the pelvis motion is
    /// applied as an offset from it, keeping the character's own rest pelvis offset.
    pub ref_pelvis_rest: Option<JsonValue>,
    /// Reference rest local translations of the bones whose translation the clip animates, sorted by name.
    pub ref_bones: Option<Vec<(String, JsonValue)>>,
}

impl ClipRetarget {
    pub fn pelvis_bone(&self) -> &str {
        self.pelvis.as_deref().unwrap_or(DEFAULT_PELVIS)
    }

    pub(crate) fn to_json(&self) -> JsonValue {
        let mut fields = vec![(
            "mode".to_owned(),
            JsonValue::String(RETARGET_SKELETON.into()),
        )];
        if let Some(name) = &self.ref_rig {
            fields.push(("refRig".into(), JsonValue::String(name.clone())));
        }
        if let Some(name) = &self.pelvis {
            fields.push(("pelvis".into(), JsonValue::String(name.clone())));
        }
        fields.push(("refPelvisHeight".into(), self.ref_pelvis_height.clone()));
        if let Some(v) = &self.ref_pelvis_rest {
            fields.push(("refPelvisRest".into(), v.clone()));
        }
        if let Some(bones) = &self.ref_bones {
            fields.push(("refBones".into(), JsonValue::Object(bones.clone())));
        }
        JsonValue::Object(fields)
    }
}

/// The `meta` block of a v3 clip: locomotion numbers at the reference scale.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipMeta {
    /// Metres per cycle at the reference scale.
    pub stride: Option<JsonValue>,
    /// Metres per second at the reference scale.
    pub speed: Option<JsonValue>,
}

impl ClipMeta {
    pub(crate) fn to_json(&self) -> JsonValue {
        let mut fields = Vec::new();
        if let Some(v) = &self.stride {
            fields.push(("stride".to_owned(), v.clone()));
        }
        if let Some(v) = &self.speed {
            fields.push(("speed".to_owned(), v.clone()));
        }
        JsonValue::Object(fields)
    }
}

fn error(path: &str, message: impl Into<String>) -> AnimError {
    AnimError::new("clip.retarget", path, message)
}

fn fields<'a>(
    value: &'a JsonValue,
    path: &str,
    allowed: &[&str],
) -> Result<&'a [(String, JsonValue)], AnimError> {
    let JsonValue::Object(fields) = value else {
        return Err(AnimError::new("clip.schema", path, "expected object"));
    };
    for (key, _) in fields {
        if !allowed.contains(&key.as_str()) {
            return Err(AnimError::new(
                "clip.schema",
                pointer_child(path, key),
                "unknown field",
            ));
        }
    }
    Ok(fields)
}

fn get<'a>(fields: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    fields.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// A finite f32 number, optionally required positive (> 0) or non-negative.
fn number(value: &JsonValue, path: &str, positive: bool) -> Result<f32, AnimError> {
    let JsonValue::Number(n) = value else {
        return Err(AnimError::new("clip.schema", path, "expected number"));
    };
    let x = *n as f32;
    if !x.is_finite() {
        return Err(AnimError::new(
            "clip.not_finite",
            path,
            "value is not finite in f32",
        ));
    }
    if positive && x <= 0.0 {
        return Err(error(path, "expected a positive number"));
    }
    if !positive && x < 0.0 {
        return Err(error(path, "expected a non-negative number"));
    }
    Ok(x)
}

fn vec3(value: &JsonValue, path: &str) -> Result<[f32; 3], AnimError> {
    let JsonValue::Array(items) = value else {
        return Err(AnimError::new("clip.schema", path, "expected array"));
    };
    if items.len() != 3 {
        return Err(error(path, "expected 3 numbers"));
    }
    let mut out = [0.0f32; 3];
    for (i, item) in items.iter().enumerate() {
        let p = pointer_child(path, &i.to_string());
        let JsonValue::Number(n) = item else {
            return Err(AnimError::new("clip.schema", p, "expected number"));
        };
        out[i] = *n as f32;
        if !out[i].is_finite() {
            return Err(AnimError::new(
                "clip.not_finite",
                p,
                "value is not finite in f32",
            ));
        }
    }
    Ok(out)
}

/// Parse and check the `retarget` block against the clip's rig (bone names only; heights at retarget time).
pub(crate) fn parse_retarget(value: &JsonValue, rig: &Rig) -> Result<ClipRetarget, AnimError> {
    let path = "/retarget";
    let obj = fields(
        value,
        path,
        &[
            "mode",
            "refRig",
            "pelvis",
            "refPelvisHeight",
            "refPelvisRest",
            "refBones",
        ],
    )?;
    match get(obj, "mode") {
        Some(JsonValue::String(mode)) if mode == RETARGET_SKELETON => {}
        Some(JsonValue::String(_)) => return Err(error("/retarget/mode", "expected `skeleton`")),
        Some(_) => {
            return Err(AnimError::new(
                "clip.schema",
                "/retarget/mode",
                "expected string",
            ));
        }
        None => {
            return Err(AnimError::new(
                "clip.schema",
                "/retarget/mode",
                "missing field",
            ));
        }
    }
    let string = |key: &str| -> Result<Option<String>, AnimError> {
        match get(obj, key) {
            None => Ok(None),
            Some(JsonValue::String(s)) if !s.is_empty() => Ok(Some(s.clone())),
            Some(_) => Err(AnimError::new(
                "clip.schema",
                pointer_child(path, key),
                "expected a non-empty string",
            )),
        }
    };
    let ref_rig = string("refRig")?;
    let pelvis = string("pelvis")?;
    let pelvis_name = pelvis.as_deref().unwrap_or(DEFAULT_PELVIS);
    if !rig.bones.iter().any(|b| b.name == pelvis_name) {
        return Err(error(
            "/retarget/pelvis",
            format!("pelvis bone `{pelvis_name}` is not in the rig"),
        ));
    }
    let height = get(obj, "refPelvisHeight").ok_or_else(|| {
        AnimError::new("clip.schema", "/retarget/refPelvisHeight", "missing field")
    })?;
    number(height, "/retarget/refPelvisHeight", true)?;
    let ref_pelvis_rest = match get(obj, "refPelvisRest") {
        None => None,
        Some(v) => {
            vec3(v, "/retarget/refPelvisRest")?;
            Some(v.clone())
        }
    };
    let ref_bones = match get(obj, "refBones") {
        None => None,
        Some(JsonValue::Object(members)) => {
            let mut bones = members.clone();
            for (name, v) in &bones {
                let p = pointer_child("/retarget/refBones", name);
                if !rig.bones.iter().any(|b| &b.name == name) {
                    return Err(AnimError::new(
                        "clip.bone_unknown",
                        p,
                        "bone is not in the rig",
                    ));
                }
                vec3(v, &p)?;
            }
            crate::canon::sort_keys(&mut bones);
            Some(bones)
        }
        Some(_) => {
            return Err(AnimError::new(
                "clip.schema",
                "/retarget/refBones",
                "expected object",
            ));
        }
    };
    Ok(ClipRetarget {
        ref_rig,
        pelvis,
        ref_pelvis_height: height.clone(),
        ref_pelvis_rest,
        ref_bones,
    })
}

pub(crate) fn parse_meta(value: &JsonValue) -> Result<ClipMeta, AnimError> {
    let obj = fields(value, "/meta", &["stride", "speed"])?;
    let mut meta = ClipMeta {
        stride: None,
        speed: None,
    };
    for (key, slot) in [("stride", &mut meta.stride), ("speed", &mut meta.speed)] {
        if let Some(v) = get(obj, key) {
            number(v, &pointer_child("/meta", key), false)?;
            *slot = Some(v.clone());
        }
    }
    Ok(meta)
}

fn length(t: [f32; 3]) -> f32 {
    (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt()
}

/// Model-space rest height (Y) of `bone` in `rig`'s rest pose, metres.
pub fn rest_height(rig: &Rig, bone: &str) -> Result<f32, AnimError> {
    let index = rig
        .bones
        .iter()
        .position(|b| b.name == bone)
        .ok_or_else(|| {
            error(
                "/retarget/pelvis",
                format!("bone `{bone}` is not in the rig"),
            )
        })?;
    let pose = rig.rest_pose()?;
    Ok(pose.model[index][13])
}

/// The skeleton-mode scale `H_rig / refPelvisHeight` of `retarget` on `rig`.
pub fn retarget_scale(retarget: &ClipRetarget, rig: &Rig) -> Result<f32, AnimError> {
    let reference = number(
        &retarget.ref_pelvis_height,
        "/retarget/refPelvisHeight",
        true,
    )?;
    let height = rest_height(rig, retarget.pelvis_bone())?;
    if height.is_nan() || height <= MIN_LENGTH {
        return Err(error(
            "/retarget/pelvis",
            format!(
                "the rest pelvis height of rig `{}` must be positive (got {height})",
                rig.name
            ),
        ));
    }
    Ok(height / reference)
}

/// Retarget the prepared runtime keys of `tracks` to `rig` (rules in the module docs); returns `s`.
pub(crate) fn retarget_tracks(
    tracks: &mut [ClipTrack],
    retarget: &ClipRetarget,
    rig: &Rig,
) -> Result<f32, AnimError> {
    let s = retarget_scale(retarget, rig)?;
    let rest: Vec<LocalPose> = rig.local_rest_pose()?;
    let pelvis = retarget.pelvis_bone();
    let pelvis_rest = match &retarget.ref_pelvis_rest {
        Some(v) => Some(vec3(v, "/retarget/refPelvisRest")?),
        None => None,
    };
    for track in tracks.iter_mut() {
        if track.channel == Channel::Rotation {
            // A bone whose rest differs from the shared skeleton's (retargetRest): the key's rotation relative to the shared rest
            // is applied to this rig's own rest, v' = rest.r * inverse(retargetRest) * v. A constant left factor keeps the
            // interpolation (slerp and component-space handles are linear in it) and the key-to-key sign alignment.
            let Some(bone) = rig.bones.iter().position(|b| b.name == track.bone) else {
                continue;
            };
            if let Some(Some(shared)) = rig.retarget_rest.get(bone) {
                let own = rig.bones[bone].rest.r;
                let inv = [-shared[0], -shared[1], -shared[2], shared[3]];
                let c = quat_mul(own, inv);
                let left = [c[0] as f32, c[1] as f32, c[2] as f32, c[3] as f32];
                for key in track.runtime.iter_mut() {
                    key.v = quat_mul_f32(left, key.v);
                    key.hl = quat_mul_f32(left, key.hl);
                    key.hr = quat_mul_f32(left, key.hr);
                }
            }
            continue;
        }
        if track.channel != Channel::Translation {
            continue;
        }
        let Some(bone) = rig.bones.iter().position(|b| b.name == track.bone) else {
            continue;
        };
        if track.bone == pelvis
            && let Some(reference) = pelvis_rest
        {
            // Offset from the reference rest, scaled, added to the character's own rest (its offset is kept).
            let own = rest[bone].t;
            for key in track.runtime.iter_mut() {
                for c in 0..3 {
                    key.v[c] = own[c] + s * (key.v[c] - reference[c]);
                    key.hl[c] *= s;
                    key.hr[c] *= s;
                }
            }
            continue;
        }
        let listed = retarget
            .ref_bones
            .as_ref()
            .and_then(|bones| bones.iter().find(|(name, _)| name == &track.bone));
        let factor = if let Some((name, value)) = listed {
            let reference = length(vec3(value, &pointer_child("/retarget/refBones", name))?);
            let own = length(rest[bone].t);
            if reference > MIN_LENGTH && own > MIN_LENGTH {
                own / reference
            } else {
                s
            }
        } else if track.bone == pelvis || rig.bones[bone].parent.is_none() {
            s
        } else {
            // Skeleton mode: the bone length comes from the rig's own rest pose.
            track.runtime.clear();
            continue;
        };
        for key in track.runtime.iter_mut() {
            for c in 0..3 {
                key.v[c] *= factor;
                key.hl[c] *= factor;
                key.hr[c] *= factor;
            }
        }
    }
    Ok(s)
}

fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

fn quat_mul_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}
