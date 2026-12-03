//! m09 shadows and ambient occlusion API: cascaded soft sun shadows (`setShadows`), GTAO
//! (`setAo`) and screen-space contact shadows (`setContactShadows`).
//!
//! `install` adds the shadow, GTAO and contact features in that order; `frame` pushes the
//! scene camera and sun to their handles every frame (the passes have no scene access).
//! Enabling and disabling stays `setPassEnabled('shadow.csm' | 'ao.gtao' |
//! 'shadow.contact', on)`. Refusals (`shadow.invalid` / `ao.invalid`, naming the field) are
//! thrown with their own code; malformed JS arguments throw `api.invalid_argument`.

use js_sys::Reflect;
use raa_contact::{ContactFeature, ContactHandle};
use raa_core::{GpuContext, RaaError};
use raa_gtao::{AoAlgorithm, GtaoFeature, GtaoHandle};
use raa_shader::RAA_INDIRECT_DIFFUSE_AO_FEATURE;
use raa_shadow::{ShadowFeature, ShadowHandle};
use raa_web::FrameInput;
use wasm_bindgen::prelude::*;

use crate::convert::{INVALID_ARGUMENT, api_error};
use crate::engine::{Engine, InstallCtx};
use crate::state::EngineState;

pub(crate) fn install(ctx: &mut InstallCtx<'_>) -> Result<(), RaaError> {
    let shadow = ShadowFeature::install(ctx.gpu, ctx.pipeline, ctx.lit)?;
    let gtao = GtaoFeature::install(ctx.gpu, ctx.pipeline, ctx.lit)?;
    let contact = ContactFeature::install(ctx.gpu, ctx.pipeline, ctx.lit)?;
    ctx.features.insert(shadow);
    ctx.features.insert(gtao);
    ctx.features.insert(contact);
    Ok(())
}

/// Pushes the scene camera and sun to the three handles; skipped when the projection has
/// no inverse. No allocation.
pub(crate) fn frame(
    st: &mut EngineState,
    _gpu: &GpuContext,
    _input: &FrameInput,
) -> Result<(), RaaError> {
    let cam = &st.scene.camera;
    let view = cam.view();
    let proj = cam.projection();
    let Some(inv_proj) = proj.inverse() else {
        return Ok(());
    };
    let sun_dir = st.scene.light.direction;
    if let Some(shadow) = st.features.get::<ShadowHandle>() {
        shadow.set_view(&view, cam.fov_y_rad, cam.aspect, cam.near, cam.far, sun_dir);
        shadow.set_projection(&proj);
    }
    if let Some(gtao) = st.features.get::<GtaoHandle>() {
        gtao.set_camera(&proj, &inv_proj);
    }
    if let Some(contact) = st.features.get::<ContactHandle>() {
        contact.set_camera(&view, &proj, &inv_proj, sun_dir);
    }
    Ok(())
}

fn invalid(message: String) -> RaaError {
    api_error(INVALID_ARGUMENT, message)
}

/// The value at `key`, or None when it is missing, undefined or null.
fn get(obj: &JsValue, key: &str) -> Result<Option<JsValue>, RaaError> {
    if !obj.is_object() {
        return Err(invalid(format!(
            "expected an object holding '{key}', got a non-object"
        )));
    }
    let v = Reflect::get(obj, &JsValue::from_str(key))
        .map_err(|_| invalid(format!("cannot read '{key}'")))?;
    Ok(if v.is_undefined() || v.is_null() {
        None
    } else {
        Some(v)
    })
}

/// The number at `key`, if present (`api.invalid_argument` for a non-number). Range and
/// finiteness are left to the feature's own validation, so it refuses with its code.
fn optional_f64(obj: &JsValue, key: &str) -> Result<Option<f64>, RaaError> {
    match get(obj, key)? {
        None => Ok(None),
        Some(v) => v
            .as_f64()
            .map(Some)
            .ok_or_else(|| invalid(format!("'{key}' must be a number"))),
    }
}

/// Overwrites `*slot` with the number at `key` when present.
fn read_f32(obj: &JsValue, key: &str, slot: &mut f32) -> Result<(), RaaError> {
    if let Some(x) = optional_f64(obj, key)? {
        *slot = x as f32;
    }
    Ok(())
}

/// Overwrites `*slot` with the whole number at `key` when present (`ao.invalid` for a
/// fraction or a negative number; the range is the desc's).
fn read_count(obj: &JsValue, key: &str, slot: &mut u32) -> Result<(), RaaError> {
    if let Some(x) = optional_f64(obj, key)? {
        if !(x.is_finite() && x.fract() == 0.0 && x >= 0.0 && x <= f64::from(u32::MAX)) {
            return Err(RaaError::FrameGraph {
                code: "ao.invalid",
                message: format!("`{key}` must be a whole number, got {x}"),
            });
        }
        *slot = x as u32;
    }
    Ok(())
}

/// Checks that `settings` is an object (`api.invalid_argument` otherwise).
fn require_object(settings: &JsValue, method: &str) -> Result<(), RaaError> {
    if settings.is_object() {
        Ok(())
    } else {
        Err(invalid(format!("{method} expects an object")))
    }
}

#[wasm_bindgen(js_class = Engine)]
impl Engine {
    /// Sets the sun shadows: `{softness?, distance?, cover?, filter?, split?, spread?,
    /// resolution?: 512|1024|2048|4096, mode?: 'csm'|'vsm', vsmPages?: 1024|2048|4096,
    /// vsmBudget?: 16..768, vsmBias?: -2..2, mask?: boolean, maskScale?: 1|2,
    /// maskPeriod?: 1|2|4}`
    /// merged over the current settings. Out-of-range values throw `shadow.invalid` naming
    /// the field; nothing changes on a refusal.
    #[wasm_bindgen(js_name = setShadows)]
    pub fn set_shadows(&mut self, settings: JsValue) -> Result<(), JsValue> {
        self.with_state(|_, st| {
            require_object(&settings, "setShadows")?;
            let shadow = st.features.require_mut::<ShadowHandle>("shadows")?;
            let mut d = shadow.get();
            read_f32(&settings, "softness", &mut d.softness)?;
            read_f32(&settings, "distance", &mut d.distance_m)?;
            read_f32(&settings, "filter", &mut d.filter_m)?;
            read_f32(&settings, "split", &mut d.split_lambda)?;
            if let Some(v) = get(&settings, "spread")? {
                d.spread = v
                    .as_bool()
                    .ok_or_else(|| api_error("shadow.invalid", "spread must be a boolean"))?;
            }
            if let Some(v) = get(&settings, "cover")? {
                d.cover = v
                    .as_bool()
                    .ok_or_else(|| api_error("shadow.invalid", "cover must be a boolean"))?;
            }
            if let Some(v) = get(&settings, "mode")? {
                d.mode = v
                    .as_string()
                    .as_deref()
                    .and_then(raa_shadow::ShadowMode::parse)
                    .ok_or_else(|| api_error("shadow.invalid", "mode must be 'csm' or 'vsm'"))?;
            }
            read_f32(&settings, "vsmBias", &mut d.vsm_bias)?;
            for (key, slot) in [("vsmPages", &mut d.vsm_pages), ("vsmBudget", &mut d.vsm_budget)] {
                if let Some(r) = optional_f64(&settings, key)? {
                    if !(r.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&r)) {
                        return Err(api_error(
                            "shadow.invalid",
                            format!("{key} must be a whole number, got {r}"),
                        ));
                    }
                    *slot = r as u32;
                }
            }
            if let Some(v) = get(&settings, "mask")? {
                d.mask = v
                    .as_bool()
                    .ok_or_else(|| api_error("shadow.invalid", "mask must be a boolean"))?;
            }
            for (key, slot) in [("maskScale", &mut d.mask_scale), ("maskPeriod", &mut d.mask_period), ("vsmMarkPeriod", &mut d.vsm_mark_period)] {
                if let Some(r) = optional_f64(&settings, key)? {
                    if !(r.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&r)) {
                        return Err(api_error(
                            "shadow.invalid",
                            format!("{key} must be a whole number, got {r}"),
                        ));
                    }
                    *slot = r as u32;
                }
            }
            if let Some(r) = optional_f64(&settings, "resolution")? {
                if !(r.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&r)) {
                    return Err(api_error(
                        "shadow.invalid",
                        format!("resolution must be 512, 1024, 2048 or 4096, got {r}"),
                    ));
                }
                d.resolution = r as u32;
            }
            shadow.set(d)
        })
    }

    /// The cascades of the last `shadow.csm` prepare: `{cover, splits, fits, texels,
    /// coverDistance, scene, mode, allocatedBytes, vsm}` (diagnostics; `vsm` is null in CSM
    /// mode, else the page counts of the frame: resident, requested, pending, rendered, windows,
    /// invalidated, starved, capacity, latency (frames), tables, coarse).
    #[wasm_bindgen(js_name = shadowStats)]
    pub fn shadow_stats(&mut self) -> Result<JsValue, JsValue> {
        let stats = self.with_state(|_, st| {
            Ok(st.features.require_mut::<ShadowHandle>("shadows")?.stats())
        })?;
        let numbers = |v: &[f32]| {
            let a = js_sys::Array::new();
            for x in v {
                a.push(&JsValue::from_f64(f64::from(*x)));
            }
            JsValue::from(a)
        };
        let out = js_sys::Object::new();
        let put = |k: &str, v: JsValue| {
            let _ = Reflect::set(&out, &JsValue::from_str(k), &v);
        };
        put("cover", JsValue::from_bool(stats.cover));
        put("splits", numbers(&stats.splits));
        let fits = js_sys::Array::new();
        for f in stats.fits {
            fits.push(&JsValue::from_str(match f {
                raa_shadow::CascadeFit::Slice => "slice",
                raa_shadow::CascadeFit::Scene => "scene",
            }));
        }
        put("fits", fits.into());
        put("texels", numbers(&stats.texels_m));
        put(
            "coverDistance",
            stats
                .cover_m
                .map_or(JsValue::NULL, |c| JsValue::from_f64(f64::from(c))),
        );
        put(
            "scene",
            stats.scene.map_or(JsValue::NULL, |b| {
                numbers(&[b.min.x, b.min.y, b.min.z, b.max.x, b.max.y, b.max.z])
            }),
        );
        put("mode", JsValue::from_str(stats.mode.name()));
        put("allocatedBytes", JsValue::from_f64(stats.allocated_bytes as f64));
        put(
            "vsm",
            stats.vsm.map_or(JsValue::NULL, |v| {
                let o = js_sys::Object::new();
                for (k, x) in [
                    ("resident", v.resident),
                    ("requested", v.requested),
                    ("pending", v.pending),
                    ("rendered", v.rendered),
                    ("windows", v.windows),
                    ("invalidated", v.invalidated),
                    ("starved", v.starved),
                    ("capacity", v.capacity),
                    ("latency", v.latency),
                    ("tables", v.tables),
                ] {
                    let _ = Reflect::set(&o, &JsValue::from_str(k), &JsValue::from_f64(f64::from(x)));
                }
                let _ = Reflect::set(&o, &JsValue::from_str("coarse"), &JsValue::from_bool(v.coarse));
                o.into()
            }),
        );
        Ok(out.into())
    }

    /// Sets ambient occlusion, merging the supplied fields over the current settings.
    /// `indirectDiffuse` opts into attenuating diffuse GI and model-assisted diffuse bounce. `slices` (1..8 directions per pixel) and `steps` (1..16
    /// horizon samples per side) are the sampling effort, 4 x 8 by default; fewer is cheaper
    /// and noisier. `algorithm` selects 'gtao' (default) or 'cortao'; `cortaoSamples` (1..32,
    /// default 16) is CORTAO's occluder samples per pixel, which ignores `slices` and `steps`.
    /// Out-of-range values throw `ao.invalid` naming the field; nothing changes on a refusal.
    #[wasm_bindgen(js_name = setAo)]
    pub fn set_ao(&mut self, settings: JsValue) -> Result<(), JsValue> {
        self.with_state(|_, st| {
            require_object(&settings, "setAo")?;
            let indirect_diffuse = get(&settings, "indirectDiffuse")?
                .map(|v| {
                    v.as_bool()
                        .ok_or_else(|| invalid("'indirectDiffuse' must be a boolean".into()))
                })
                .transpose()?;
            let algorithm = get(&settings, "algorithm")?
                .map(|v| {
                    let name = v
                        .as_string()
                        .ok_or_else(|| invalid("'algorithm' must be a string".into()))?;
                    AoAlgorithm::parse(&name)
                })
                .transpose()?;
            let cortao_samples = optional_f64(&settings, "cortaoSamples")?;
            let ao = st.features.require_mut::<GtaoHandle>("ao")?;
            let mut d = ao.get();
            read_f32(&settings, "radius", &mut d.radius_m)?;
            read_f32(&settings, "intensity", &mut d.intensity)?;
            read_f32(&settings, "power", &mut d.power)?;
            let mut q = ao.quality();
            read_count(&settings, "slices", &mut q.slices)?;
            read_count(&settings, "steps", &mut q.steps)?;
            d.validate()?;
            q.validate()?;
            if let Some(samples) = cortao_samples {
                // Refused here, before anything is stored.
                raa_pipeline::validate_tunable(raa_gtao::tunables(), "cortaoSamples", samples)
                    .map_err(|message| RaaError::FrameGraph {
                        code: "ao.invalid",
                        message,
                    })?;
                ao.set_tunable("cortaoSamples", samples)?;
            }
            if let Some(algorithm) = algorithm {
                ao.set_algorithm(algorithm)?;
            }
            ao.set(d)?;
            ao.set_quality(q)?;
            if let Some(enabled) = indirect_diffuse {
                st.lit.set_frame_feature(RAA_INDIRECT_DIFFUSE_AO_FEATURE, enabled);
            }
            Ok(())
        })
    }

    /// Sets the contact shadows: `{distance?, thickness?, intensity?}` merged over the
    /// current settings. Out-of-range values throw `shadow.invalid` naming the field;
    /// nothing changes on a refusal.
    #[wasm_bindgen(js_name = setContactShadows)]
    pub fn set_contact_shadows(&mut self, settings: JsValue) -> Result<(), JsValue> {
        self.with_state(|_, st| {
            require_object(&settings, "setContactShadows")?;
            let contact = st
                .features
                .require_mut::<ContactHandle>("contact shadows")?;
            let mut d = contact.get();
            read_f32(&settings, "distance", &mut d.distance_m)?;
            read_f32(&settings, "thickness", &mut d.thickness_m)?;
            read_f32(&settings, "intensity", &mut d.intensity)?;
            contact.set(d)
        })
    }
}
