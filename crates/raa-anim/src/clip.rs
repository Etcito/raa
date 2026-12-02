//! S17 clip documents: validation, track identity and S4 canonical writing.

use crate::retarget::{ClipMeta, ClipRetarget, parse_meta, parse_retarget, retarget_tracks};
use crate::{
    AnimError, JsonValue, Rig,
    json::{parse_clip, pointer_child},
};
use raa_det::sign_align;

/// S17 count limits. All are inclusive: a document exactly at a limit is
/// accepted and a document one above it fails with `clip.cap`, never truncated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClipCaps {
    pub max_tracks: usize,
    pub max_keys_per_track: usize,
    pub max_events: usize,
}

/// S17 `CLIP_CAPS` exported for clip and animation-graph consumers.
/// `lengthTicks` has no additional cap beyond its S17 integer/range rules.
pub const CLIP_CAPS: ClipCaps = ClipCaps {
    max_tracks: 3 * crate::MAX_BONES,
    max_keys_per_track: 4096,
    max_events: 1024,
};

/// S17 key channel; the value width is 3, or 4 for rotation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    Translation,
    Rotation,
    Scale,
}

impl Channel {
    pub fn width(self) -> usize {
        match self {
            Self::Rotation => 4,
            _ => 3,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Translation => "translation",
            Self::Rotation => "rotation",
            Self::Scale => "scale",
        }
    }
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "translation" => Self::Translation,
            "rotation" => Self::Rotation,
            "scale" => Self::Scale,
            _ => return None,
        })
    }
}

/// S17 key interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interp {
    Constant,
    Linear,
    Bezier,
}

impl Interp {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Constant => "CONSTANT",
            Self::Linear => "LINEAR",
            Self::Bezier => "BEZIER",
        }
    }
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "CONSTANT" => Self::Constant,
            "LINEAR" => Self::Linear,
            "BEZIER" => Self::Bezier,
            _ => return None,
        })
    }
}

/// S17 root-motion extraction mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootMotion {
    None,
    Xz,
    Xyz,
}

impl RootMotion {
    fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Xz => "xz",
            Self::Xyz => "xyz",
        }
    }
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "none" => Self::None,
            "xz" => Self::Xz,
            "xyz" => Self::Xyz,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClipEvent {
    pub tick: u32,
    pub name: String,
}

/// One key. `v` and the handles keep their parsed source values so canonical
/// writing never reserializes them through runtime precision. Handle element 0
/// is the document dt offset (fractional and signed); sampling ignores it.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipKey {
    pub tick: u32,
    pub interp: Interp,
    pub v: JsonValue,
    pub hl: Option<JsonValue>,
    pub hr: Option<JsonValue>,
}

/// Prepared runtime key: f32 values plus handle value offsets (dt dropped),
/// sign-aligned along rotation tracks. Source `ClipKey` data is never mutated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RuntimeKey {
    pub tick: u32,
    pub interp: Interp,
    pub v: [f32; 4],
    pub hl: [f32; 4],
    pub hr: [f32; 4],
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClipTrack {
    pub bone: String,
    pub channel: Channel,
    pub keys: Vec<ClipKey>,
    pub(crate) runtime: Vec<RuntimeKey>,
}

/// An S17 clip bound to the rig it names. Version 3 adds the optional shared-clip blocks `retarget` and `meta`
/// (crate::retarget); a v2 document refuses them as unknown fields.
#[derive(Debug, Clone, PartialEq)]
pub struct Clip {
    /// 2 or 3, as loaded (canonical writing keeps it).
    pub version: u32,
    pub name: String,
    pub rig: String,
    pub length_ticks: u32,
    pub looping: bool,
    pub root_motion: RootMotion,
    pub tracks: Vec<ClipTrack>,
    pub events: Vec<ClipEvent>,
    /// v3: the skeleton-normalised retarget block; the runtime keys are retargeted to the load rig.
    pub retarget: Option<ClipRetarget>,
    /// v3: locomotion numbers at the reference scale.
    pub meta: Option<ClipMeta>,
    /// The load-time retarget scale `H_rig / refPelvisHeight` (1 without a retarget block).
    pub retarget_scale: f32,
}

const TOP: [&str; 11] = [
    "format",
    "version",
    "name",
    "rig",
    "lengthTicks",
    "loop",
    "rootMotion",
    "retarget",
    "meta",
    "tracks",
    "events",
];

impl Clip {
    /// Parse S17, requiring the document rig to be `rig`.
    pub fn load(text: &str, rig: &Rig) -> Result<Self, AnimError> {
        let value = parse_clip(text)?;
        let obj = object(&value, "", &TOP)?;
        if required(obj, "format", "")? != &JsonValue::String("raa.clip".into()) {
            return Err(error("clip.format", "/format", "expected raa.clip"));
        }
        let version = match required(obj, "version", "")? {
            JsonValue::Number(n) if *n == 2.0 => 2,
            JsonValue::Number(n) if *n == 3.0 => 3,
            _ => return Err(error("clip.version", "/version", "expected version 2 or 3")),
        };
        if version == 2 {
            for key in ["retarget", "meta"] {
                if optional(obj, key).is_some() {
                    return Err(error(
                        "clip.schema",
                        &pointer_child("", key),
                        "unknown field (requires version 3)",
                    ));
                }
            }
        }
        let name = string(required(obj, "name", "")?, "/name")?.to_owned();
        let rig_name = string(required(obj, "rig", "")?, "/rig")?;
        let length_ticks = integer(required(obj, "lengthTicks", "")?, "/lengthTicks")?;
        if length_ticks == 0 {
            return Err(error(
                "clip.schema",
                "/lengthTicks",
                "lengthTicks must be positive",
            ));
        }
        let JsonValue::Array(track_values) = required(obj, "tracks", "")? else {
            return Err(error("clip.schema", "/tracks", "expected array"));
        };
        if track_values.len() > CLIP_CAPS.max_tracks {
            return Err(error("clip.cap", "/tracks", "too many tracks"));
        }
        let looping = match required(obj, "loop", "")? {
            JsonValue::Bool(looping) => *looping,
            _ => return Err(error("clip.schema", "/loop", "expected bool")),
        };
        let root_motion =
            RootMotion::parse(string(required(obj, "rootMotion", "")?, "/rootMotion")?)
                .ok_or_else(|| error("clip.schema", "/rootMotion", "unknown mode"))?;
        if rig_name != rig.name {
            return Err(error(
                "clip.rig_mismatch",
                "/rig",
                format!("clip rig `{rig_name}` does not match `{}`", rig.name),
            ));
        }
        let mut tracks = tracks(track_values, rig)?;
        let events = events(optional(obj, "events"))?;
        let retarget = optional(obj, "retarget")
            .map(|v| parse_retarget(v, rig))
            .transpose()?;
        let meta = optional(obj, "meta").map(parse_meta).transpose()?;
        let retarget_scale = match &retarget {
            Some(r) => retarget_tracks(&mut tracks, r, rig)?,
            None => 1.0,
        };
        Ok(Self {
            version,
            retarget,
            meta,
            retarget_scale,
            name,
            rig: rig_name.to_owned(),
            length_ticks,
            looping,
            root_motion,
            tracks,
            events,
        })
    }

    /// Canonical S17 value in schema field order with the stored source values.
    pub fn to_json(&self) -> JsonValue {
        let tracks = self
            .tracks
            .iter()
            .map(|track| {
                let keys = track.keys.iter().map(crate::canon::clip_key).collect();
                JsonValue::Object(vec![
                    key("bone", JsonValue::String(track.bone.clone())),
                    key("channel", JsonValue::String(track.channel.name().into())),
                    key("keys", JsonValue::Array(keys)),
                ])
            })
            .collect();
        let events = self
            .events
            .iter()
            .map(|event| {
                JsonValue::Object(vec![
                    key("tick", JsonValue::Number(event.tick.into())),
                    key("name", JsonValue::String(event.name.clone())),
                ])
            })
            .collect();
        let mut fields = vec![
            key("format", JsonValue::String("raa.clip".into())),
            key("version", JsonValue::Number(self.version.into())),
            key("name", JsonValue::String(self.name.clone())),
            key("rig", JsonValue::String(self.rig.clone())),
            key("lengthTicks", JsonValue::Number(self.length_ticks.into())),
            key("loop", JsonValue::Bool(self.looping)),
            key(
                "rootMotion",
                JsonValue::String(self.root_motion.name().into()),
            ),
        ];
        if let Some(retarget) = &self.retarget {
            fields.push(key("retarget", retarget.to_json()));
        }
        if let Some(meta) = &self.meta {
            fields.push(key("meta", meta.to_json()));
        }
        fields.push(key("tracks", JsonValue::Array(tracks)));
        fields.push(key("events", JsonValue::Array(events)));
        JsonValue::Object(fields)
    }

    /// The character's stride, metres per cycle: `meta.stride * retarget_scale` (None without `meta.stride`).
    pub fn stride(&self) -> Option<f32> {
        self.meta_value(|m| m.stride.as_ref())
    }

    /// The character's speed, metres per second: `meta.speed * retarget_scale` (None without `meta.speed`).
    pub fn speed(&self) -> Option<f32> {
        self.meta_value(|m| m.speed.as_ref())
    }

    fn meta_value(&self, pick: impl Fn(&ClipMeta) -> Option<&JsonValue>) -> Option<f32> {
        match self.meta.as_ref().and_then(pick) {
            Some(JsonValue::Number(n)) => Some(*n as f32 * self.retarget_scale),
            _ => None,
        }
    }

    /// S4 canonical text, including the final LF.
    pub fn to_canonical_json(&self) -> String {
        crate::canon::to_canonical_json(&self.to_json())
    }
}

fn tracks(values: &[JsonValue], rig: &Rig) -> Result<Vec<ClipTrack>, AnimError> {
    let mut tracks: Vec<ClipTrack> = Vec::with_capacity(values.len());
    for (i, value) in values.iter().enumerate() {
        let path = format!("/tracks/{i}");
        let obj = object(value, &path, &["bone", "channel", "keys"])?;
        let bone_path = pointer_child(&path, "bone");
        let bone = string(required(obj, "bone", &path)?, &bone_path)?;
        if !rig.bones.iter().any(|entry| entry.name == bone) {
            return Err(error(
                "clip.bone_unknown",
                &bone_path,
                "bone is not in the rig",
            ));
        }
        let channel_path = pointer_child(&path, "channel");
        let channel = Channel::parse(string(required(obj, "channel", &path)?, &channel_path)?)
            .ok_or_else(|| error("clip.channel", &channel_path, "unknown channel"))?;
        if tracks
            .iter()
            .any(|track| track.bone == bone && track.channel == channel)
        {
            return Err(error(
                "clip.duplicate_track",
                &path,
                "duplicate bone and channel",
            ));
        }
        let keys_path = pointer_child(&path, "keys");
        let JsonValue::Array(values) = required(obj, "keys", &path)? else {
            return Err(error("clip.schema", &keys_path, "expected array"));
        };
        if values.len() > CLIP_CAPS.max_keys_per_track {
            return Err(error("clip.cap", &keys_path, "too many keys"));
        }
        let mut keys: Vec<ClipKey> = Vec::with_capacity(values.len());
        for (j, value) in values.iter().enumerate() {
            let key_path = format!("{keys_path}/{j}");
            let parsed = parse_key(value, channel, &key_path)?;
            if let Some(previous) = keys.last()
                && parsed.tick <= previous.tick
            {
                return Err(error(
                    "clip.key_order",
                    &pointer_child(&key_path, "tick"),
                    "key ticks must strictly increase",
                ));
            }
            keys.push(parsed);
        }
        let runtime = runtime_keys(channel, &keys, &keys_path)?;
        tracks.push(ClipTrack {
            bone: bone.to_owned(),
            channel,
            keys,
            runtime,
        });
    }
    Ok(tracks)
}

fn parse_key(value: &JsonValue, channel: Channel, path: &str) -> Result<ClipKey, AnimError> {
    let obj = object(value, path, &["tick", "v", "interp", "hl", "hr"])?;
    let tick = integer(required(obj, "tick", path)?, &pointer_child(path, "tick"))?;
    let v_path = pointer_child(path, "v");
    let v = required(obj, "v", path)?.clone();
    vector(&v, channel.width(), &v_path, "clip.channel")?;
    let interp_path = pointer_child(path, "interp");
    let interp = Interp::parse(string(required(obj, "interp", path)?, &interp_path)?)
        .ok_or_else(|| error("clip.interp", &interp_path, "unknown interpolation"))?;
    let hl = handle(obj, "hl", channel, &pointer_child(path, "hl"))?;
    let hr = handle(obj, "hr", channel, &pointer_child(path, "hr"))?;
    if interp != Interp::Bezier && (hl.is_some() || hr.is_some()) {
        return Err(error("clip.handles", path, "handles require BEZIER"));
    }
    Ok(ClipKey {
        tick,
        interp,
        v,
        hl,
        hr,
    })
}

fn handle(
    fields: &[(String, JsonValue)],
    name: &str,
    channel: Channel,
    path: &str,
) -> Result<Option<JsonValue>, AnimError> {
    let Some(value) = optional(fields, name) else {
        return Ok(None);
    };
    vector(value, channel.width() + 1, path, "clip.handles").map_err(|mut error| {
        error.code = "clip.handles";
        error
    })?;
    Ok(Some(value.clone()))
}

fn events(value: Option<&JsonValue>) -> Result<Vec<ClipEvent>, AnimError> {
    let values = match value {
        None => return Ok(Vec::new()),
        Some(JsonValue::Array(values)) => values,
        Some(_) => return Err(error("clip.schema", "/events", "expected array")),
    };
    if values.len() > CLIP_CAPS.max_events {
        return Err(error("clip.cap", "/events", "too many events"));
    }
    values
        .iter()
        .enumerate()
        .map(|(i, value)| {
            let path = format!("/events/{i}");
            let obj = object(value, &path, &["tick", "name"])?;
            Ok(ClipEvent {
                tick: integer(required(obj, "tick", &path)?, &pointer_child(&path, "tick"))?,
                name: string(required(obj, "name", &path)?, &pointer_child(&path, "name"))?
                    .to_owned(),
            })
        })
        .collect()
}

/// Convert one track to runtime precision. Rotation keys are sign-aligned to
/// the previous key; a flipped key also flips its handle value offsets so the
/// curve keeps its shape. Handle dt is stored and never used by sampling.
fn runtime_keys(
    channel: Channel,
    keys: &[ClipKey],
    path: &str,
) -> Result<Vec<RuntimeKey>, AnimError> {
    let width = channel.width();
    let mut runtime = Vec::with_capacity(keys.len());
    let mut previous: Option<[f32; 4]> = None;
    for (i, key) in keys.iter().enumerate() {
        let key_path = format!("{path}/{i}");
        let v_path = pointer_child(&key_path, "v");
        let mut v = runtime_numbers(&key.v, width, 0, &v_path)?;
        let mut hl = runtime_handle(key.hl.as_ref(), width, &pointer_child(&key_path, "hl"))?;
        let mut hr = runtime_handle(key.hr.as_ref(), width, &pointer_child(&key_path, "hr"))?;
        if channel == Channel::Rotation {
            if let Some(previous) = previous {
                let aligned = sign_align(previous, v)
                    .map_err(|e| error("clip.not_finite", &v_path, e.to_string()))?;
                if aligned != v {
                    v = v.map(|x| -x);
                    hl = hl.map(|x| -x);
                    hr = hr.map(|x| -x);
                }
            }
            previous = Some(v);
        }
        runtime.push(RuntimeKey {
            tick: key.tick,
            interp: key.interp,
            v,
            hl,
            hr,
        });
    }
    Ok(runtime)
}

/// Convert already-validated numbers to runtime f32, skipping `skip` leading
/// elements (the handle dt offset).
fn runtime_numbers(
    value: &JsonValue,
    width: usize,
    skip: usize,
    path: &str,
) -> Result<[f32; 4], AnimError> {
    let JsonValue::Array(items) = value else {
        unreachable!("clip keys are validated before runtime preparation")
    };
    let mut out = [0.0f32; 4];
    for (i, item) in items.iter().enumerate().skip(skip).take(width) {
        let JsonValue::Number(n) = item else {
            unreachable!("clip keys are validated before runtime preparation")
        };
        out[i - skip] = *n as f32;
        if !out[i - skip].is_finite() {
            return Err(error(
                "clip.not_finite",
                &pointer_child(path, &i.to_string()),
                "value is not finite in f32",
            ));
        }
    }
    Ok(out)
}

fn runtime_handle(
    value: Option<&JsonValue>,
    width: usize,
    path: &str,
) -> Result<[f32; 4], AnimError> {
    match value {
        Some(value) => runtime_numbers(value, width, 1, path),
        None => Ok([0.0; 4]),
    }
}

fn key(name: &str, value: JsonValue) -> (String, JsonValue) {
    (name.to_owned(), value)
}

fn error(code: &'static str, path: &str, message: impl Into<String>) -> AnimError {
    AnimError::new(code, path, message)
}

fn object<'a>(
    value: &'a JsonValue,
    path: &str,
    allowed: &[&str],
) -> Result<&'a [(String, JsonValue)], AnimError> {
    let JsonValue::Object(fields) = value else {
        return Err(error("clip.schema", path, "expected object"));
    };
    for (key, _) in fields {
        if !allowed.contains(&key.as_str()) {
            return Err(error(
                "clip.schema",
                &pointer_child(path, key),
                "unknown field",
            ));
        }
    }
    Ok(fields)
}

fn optional<'a>(fields: &'a [(String, JsonValue)], key: &str) -> Option<&'a JsonValue> {
    fields
        .iter()
        .find(|(field, _)| field == key)
        .map(|(_, value)| value)
}

fn required<'a>(
    fields: &'a [(String, JsonValue)],
    key: &str,
    path: &str,
) -> Result<&'a JsonValue, AnimError> {
    optional(fields, key)
        .ok_or_else(|| error("clip.schema", &pointer_child(path, key), "missing field"))
}

fn string<'a>(value: &'a JsonValue, path: &str) -> Result<&'a str, AnimError> {
    match value {
        JsonValue::String(value) => Ok(value),
        _ => Err(error("clip.schema", path, "expected string")),
    }
}

fn integer(value: &JsonValue, path: &str) -> Result<u32, AnimError> {
    match value {
        JsonValue::Number(n) if n.fract() == 0.0 && *n >= 0.0 && *n < 4_294_967_296.0 => {
            Ok(*n as u32)
        }
        _ => Err(error(
            "clip.schema",
            path,
            "expected a non-negative integer",
        )),
    }
}

fn vector(
    value: &JsonValue,
    width: usize,
    path: &str,
    code: &'static str,
) -> Result<(), AnimError> {
    let JsonValue::Array(values) = value else {
        return Err(error("clip.schema", path, "expected array"));
    };
    if values.len() != width {
        return Err(error(code, path, "wrong channel width"));
    }
    for (i, value) in values.iter().enumerate() {
        if !matches!(value, JsonValue::Number(_)) {
            return Err(error(
                "clip.schema",
                &pointer_child(path, &i.to_string()),
                "expected number",
            ));
        }
    }
    Ok(())
}
