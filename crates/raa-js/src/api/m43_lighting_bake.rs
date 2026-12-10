//! m43 static lighting bake for the WebGL2 baseline path (S52, "Baked lighting"): the full WebGPU
//! engine bakes, per world-space point (a vertex, or one face of a probe's ambient cube), the
//! indirect light it computes itself (the DDGI probe field, near-field AO traced against the mesh
//! BVH, a sky / bounce estimate where the field has no confidence) and optionally the direct
//! light (sun and local lights with traced visibility). The host encodes the result for
//! `BaselineEngine.setBakedLighting` / `setBakedProbes`.
//!
//! `bakeLightingPoints(points, options)` -> Promise<Float32Array> (8 floats per point: indirect
//! rgb, AO, direct rgb, back-face share; units of L: diffuse = base x L x (1 - metallic)).
//! `bakeLightingInfo()` -> the scene facts a bake reads (sun, ambient, lights, DDGI, triangles).
//! `releaseBakeGeometry()` frees the trace geometry again when no pass of the graph needs it.
use crate::engine::InstallCtx;
use crate::state::EngineState;
use raa_core::{GpuContext, RaaError};
use raa_web::FrameInput;

pub(crate) fn install(_: &mut InstallCtx<'_>) -> Result<(), RaaError> {
    Ok(())
}
pub(crate) fn frame(_: &mut EngineState, _: &GpuContext, _: &FrameInput) -> Result<(), RaaError> {
    Ok(())
}

mod web {
    use js_sys::{Float32Array, Object, Promise, Reflect};
    use raa_core::RaaError;
    use raa_lit::LocalLightKind;
    use raa_sdf_trace::mesh::{
        DdgiHandle, LIGHT_BAKE_FLOATS, LightBakeLight, LightBakeSettings, MeshTraceHandle,
    };
    use wasm_bindgen::prelude::*;
    use wasm_bindgen_futures::{JsFuture, future_to_promise};

    use crate::convert::{api_error, js};
    use crate::engine::{Engine, js_err};
    use crate::state::EngineState;

    fn invalid(message: impl Into<String>) -> RaaError {
        api_error("bake.invalid", message)
    }

    fn vec3(options: &JsValue, key: &str, default: [f32; 3]) -> Result<[f32; 3], RaaError> {
        let v = Reflect::get(options, &JsValue::from_str(key)).unwrap_or(JsValue::UNDEFINED);
        if v.is_undefined() || v.is_null() {
            return Ok(default);
        }
        js::floats::<3>(key, &v)
    }

    fn put(object: &Object, key: &str, value: JsValue) {
        Reflect::set(object, &key.into(), &value).expect("fresh object");
    }

    fn array(values: &[f32]) -> JsValue {
        let out = js_sys::Array::new();
        for v in values {
            out.push(&JsValue::from_f64(f64::from(*v)));
        }
        out.into()
    }

    /// The local lights as the bake evaluates them: point, spot and area (directional skipped),
    /// lights that are off left out.
    fn bake_lights(st: &EngineState) -> Vec<LightBakeLight> {
        st.lit
            .local_lights()
            .world_lights()
            .filter_map(|(_, _, l)| {
                let kind = match l.kind {
                    LocalLightKind::Point => 0,
                    LocalLightKind::Spot => 1,
                    LocalLightKind::Area => 3,
                    LocalLightKind::Directional => return None,
                };
                let radiance = l.color.map(|c| c * l.intensity);
                if radiance.iter().all(|c| *c <= 0.0) || l.range <= 0.0 {
                    return None;
                }
                let outer = (l.angle_deg.to_radians() * 0.5).cos();
                let inner = (l.effective_inner_angle_deg().to_radians() * 0.5).cos();
                Some(LightBakeLight {
                    kind,
                    position: l.position,
                    range: l.range,
                    radiance,
                    direction: l.direction,
                    cos_outer: outer,
                    cos_inner: inner,
                    radius: l.radius,
                })
            })
            .collect()
    }

    fn ambient(st: &EngineState) -> [f32; 3] {
        let a = st.scene.ambient;
        a.color.map(|c| c * a.intensity)
    }

    fn sun(st: &EngineState) -> ([f32; 3], [f32; 3]) {
        let s = st.scene.light;
        let d = s.direction.to_array();
        ([-d[0], -d[1], -d[2]], s.color.map(|c| c * s.intensity))
    }

    fn ddgi_active(st: &EngineState) -> Option<wgpu::Buffer> {
        let handle = st.features.get::<DdgiHandle>()?;
        let state = handle.borrow();
        if !state.active() {
            return None;
        }
        state.probe_buffer()
    }

    fn settings(st: &EngineState, options: &JsValue) -> Result<LightBakeSettings, RaaError> {
        let options = if options.is_undefined() || options.is_null() {
            JsValue::from(Object::new())
        } else if options.is_object() {
            options.clone()
        } else {
            return Err(invalid("options must be an object"));
        };
        let o = &options;
        let defaults = LightBakeSettings::default();
        let (sun_direction, sun_radiance) = sun(st);
        let sky = ambient(st);
        let samples = js::optional_f64(o, "samples")?.unwrap_or(f64::from(defaults.samples));
        if samples.fract() != 0.0 || !(1.0..=1024.0).contains(&samples) {
            return Err(invalid("samples must be a whole number in 1..=1024"));
        }
        let lights = js::optional_bool(o, "lights")?.unwrap_or(false);
        let bounce_default = [
            0.3 * (sky[0] + 0.15 * sun_radiance[0]),
            0.3 * (sky[1] + 0.15 * sun_radiance[1]),
            0.3 * (sky[2] + 0.15 * sun_radiance[2]),
        ];
        Ok(LightBakeSettings {
            samples: samples as u32,
            ao_radius: js::optional_f64(o, "aoRadius")?.unwrap_or(f64::from(defaults.ao_radius))
                as f32,
            normal_bias: js::optional_f64(o, "normalBias")?
                .unwrap_or(f64::from(defaults.normal_bias)) as f32,
            sun: js::optional_bool(o, "sun")?.unwrap_or(false),
            sun_direction: vec3(o, "sunDirection", sun_direction)?,
            sun_radiance: vec3(o, "sunRadiance", sun_radiance)?,
            sun_angle: (js::optional_f64(o, "sunAngleDeg")?.unwrap_or(1.0) as f32).to_radians(),
            lights: if lights { bake_lights(st) } else { Vec::new() },
            local_lights: lights,
            ddgi: js::optional_bool(o, "ddgi")?.unwrap_or(true),
            sky_fill: js::optional_bool(o, "skyFill")?.unwrap_or(true),
            sky_zenith: vec3(o, "skyZenith", sky)?,
            sky_horizon: vec3(o, "skyHorizon", sky)?,
            bounce: vec3(o, "bounce", bounce_default)?,
            far: js::optional_f64(o, "far")?.unwrap_or(f64::from(defaults.far)) as f32,
            seed: js::optional_f64(o, "seed")?.unwrap_or(0.0) as u32,
        })
    }

    /// Resolves once `buffer` is mapped for reading.
    async fn mapped(buffer: &wgpu::Buffer) -> Result<(), JsValue> {
        let mut resolve_slot = None;
        let promise = Promise::new(&mut |resolve, _| resolve_slot = Some(resolve));
        let resolve = resolve_slot.expect("promise executor runs at once");
        buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let value = match result {
                    Ok(()) => JsValue::TRUE,
                    Err(e) => JsValue::from_str(&e.to_string()),
                };
                let _ = resolve.call1(&JsValue::NULL, &value);
            });
        let value = JsFuture::from(promise).await?;
        if value == JsValue::TRUE {
            Ok(())
        } else {
            Err(js_err(&api_error(
                "bake.failed",
                format!("the bake result could not be read back: {value:?}"),
            )))
        }
    }

    #[wasm_bindgen(js_class = Engine)]
    impl Engine {
        /// Bakes the lighting at `points` (6 floats per point: world position, world normal; at
        /// most 262144 points per call) against the scene as the last frame drew it. Resolves to
        /// a Float32Array of 8 floats per point: indirect rgb, AO, direct rgb, back-face share.
        /// Options (all optional): samples 64 (1..1024 hemisphere rays), aoRadius 1.5 m,
        /// normalBias 0.01 m, sun false / lights false (bake the direct light of the sun / the
        /// local lights), sunAngleDeg 1 (soft cone), ddgi true (read the DDGI field when the
        /// graph runs it), skyFill true, skyZenith / skyHorizon / bounce (rgb; default the
        /// scene ambient), far 500 m, seed 0, sunDirection / sunRadiance overrides.
        #[wasm_bindgen(js_name = bakeLightingPoints)]
        pub fn bake_lighting_points(&self, points: Float32Array, options: JsValue) -> Promise {
            let submission = (|| {
                let (gpu, rc) = self.bake_context()?;
                let mut guard = rc.borrow_mut();
                let st = guard.as_mut().ok_or_else(|| {
                    js_err(&api_error("api.disposed", "the engine was disposed"))
                })?;
                let settings = settings(st, &options).map_err(|e| js_err(&e))?;
                st.scene.update_world();
                if st.features.get::<MeshTraceHandle>().is_none() {
                    st.features.insert(MeshTraceHandle::default());
                }
                let handle = st
                    .features
                    .get::<MeshTraceHandle>()
                    .cloned()
                    .expect("inserted above");
                crate::mesh_trace::sync_geometry(&gpu, st, &handle).map_err(|e| js_err(&e))?;
                let field = ddgi_active(st);
                let data = points.to_vec();
                let submission = handle
                    .borrow_mut()
                    .bake_lighting(&gpu, &data, &settings, field.as_ref())
                    .map_err(|e| js_err(&e))?;
                drop(guard);
                Ok::<_, JsValue>(submission)
            })();
            future_to_promise(async move {
                let submission = submission?;
                mapped(&submission.readback).await?;
                let out = {
                    let view = submission.readback.slice(..).get_mapped_range().map_err(|e| {
                        js_err(&api_error("bake.failed", format!("mapped range: {e}")))
                    })?;
                    let floats = submission.points as usize * LIGHT_BAKE_FLOATS;
                    let out = Float32Array::new_with_length(floats as u32);
                    let values: Vec<f32> = view
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    out.copy_from(&values);
                    out
                };
                submission.readback.unmap();
                submission.readback.destroy();
                Ok(out.into())
            })
        }

        /// The scene facts a lighting bake reads: `{ ddgi, triangles, instances, sun: {direction
        /// (toward the sun), radiance}, ambient, lights }`. `triangles` is the trace geometry of
        /// the last frame or bake (0 before either).
        #[wasm_bindgen(js_name = bakeLightingInfo)]
        pub fn bake_lighting_info(&self) -> Result<JsValue, JsValue> {
            self.with_state(|_, st| {
                let out = Object::new();
                put(&out, "ddgi", JsValue::from_bool(ddgi_active(st).is_some()));
                let (triangles, instances) =
                    st.features.get::<MeshTraceHandle>().map_or((0, 0), |h| {
                        let (_, instances, triangles, _) = h.borrow().geometry_counts();
                        (triangles, instances)
                    });
                put(&out, "triangles", JsValue::from_f64(f64::from(triangles)));
                put(&out, "instances", JsValue::from_f64(instances as f64));
                let (direction, radiance) = sun(st);
                let s = Object::new();
                put(&s, "direction", array(&direction));
                put(&s, "radiance", array(&radiance));
                put(&out, "sun", s.into());
                put(&out, "ambient", array(&ambient(st)));
                put(&out, "lights", JsValue::from_f64(bake_lights(st).len() as f64));
                Ok(out.into())
            })
        }

        /// Frees the trace geometry's GPU buffers when no pass of the graph needs them.
        #[wasm_bindgen(js_name = releaseBakeGeometry)]
        pub fn release_bake_geometry(&self) -> Result<(), JsValue> {
            self.with_state(|_, st| {
                if let Some(h) = st.features.get::<MeshTraceHandle>() {
                    h.borrow_mut().release_idle_geometry();
                }
                Ok(())
            })
        }
    }
}
