//! `BaselineEngine` (ARCHITECTURE.md S52): the baseline render path exported to JS. It runs on
//! WebGL2 (wgpu's GL backend, the canvas gets a `webgl2` context) or on WebGPU as the lightest
//! tier, with the subset of the `Engine` API a game uses: meshes, surface materials and material
//! functions, material data and textures, nodes and instances, skin poses, local lights, sun,
//! ambient, fog, tone mapping, camera, particles and the UI. `packages/raa/index.js` wraps it so
//! every other `Engine` method answers a neutral default. Method names, arguments and refusal
//! codes follow `Engine`; material and instance handles are this engine's own.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use js_sys::{Array, Float32Array, Object, Reflect, Uint32Array};
use raa_baseline::config::{
    AmbientMode, BakedMode, BaselineConfig, FxaaQuality, LookSource, Pcf, SkyMode,
};
use raa_baseline::graph::{self, GlGraph};
use raa_baseline::{
    BakedProbes, Baseline, BaselineApp, BaselineOptions, Camera, Fog, SharedBaseline, Tone,
};
use raa_graph::error::{Issue, Severity, Stage};
use raa_loader::json::JsonValue;
use raa_core::{DeviceRequest, GpuBackend, GpuOptions, RaaError};
use raa_matfn::ExtraBuiltins;
use raa_mesh::{SubMesh, from_js_arrays};
use raa_tonemap::{Look, ToneMapper, ToneMapping};
use raa_web::{RuntimeOptions, WebRuntime, stats_to_js};
use wasm_bindgen::JsCast;
use wasm_bindgen::prelude::*;

use crate::api::shared::{lights, materials, meshes};
use crate::convert::{INVALID_ARGUMENT, api_error, geom_error, js, quality};
use crate::engine::js_err;

fn invalid(message: impl Into<String>) -> RaaError {
    api_error(INVALID_ARGUMENT, message)
}

fn disposed() -> JsValue {
    js_err(&RaaError::FrameGraph {
        code: "api.disposed",
        message: "the engine was disposed".into(),
    })
}

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn set(o: &Object, k: &str, v: impl Into<JsValue>) {
    let _ = Reflect::set(o, &JsValue::from_str(k), &v.into());
}

/// Numbers of an Array or a typed array (`None` for anything else).
fn numbers(v: &JsValue) -> Option<Vec<f64>> {
    if let Some(a) = v.dyn_ref::<Float32Array>() {
        return Some(a.to_vec().into_iter().map(f64::from).collect());
    }
    if Array::is_array(v) || v.is_instance_of::<js_sys::Float64Array>() {
        let a = Array::from(v);
        return (0..a.length()).map(|i| a.get(i).as_f64()).collect();
    }
    None
}

fn floats<const N: usize>(
    v: Option<Vec<f32>>,
    default: [f32; N],
    key: &str,
) -> Result<[f32; N], RaaError> {
    match v {
        None => Ok(default),
        Some(v) if v.len() == N && v.iter().all(|x| x.is_finite()) => {
            let mut out = [0.0; N];
            out.copy_from_slice(&v);
            Ok(out)
        }
        Some(v) => Err(invalid(format!(
            "'{key}' must hold {N} finite numbers, got {}",
            v.len()
        ))),
    }
}

thread_local! {
    static WORK_DONE: RefCell<(u32, HashMap<u32, js_sys::Function>)> = RefCell::new((0, HashMap::new()));
}

/// The baseline engine.
#[wasm_bindgen]
pub struct BaselineEngine {
    runtime: Option<WebRuntime>,
    shared: SharedBaseline,
    backend: GpuBackend,
    viewport: (u32, u32),
    tonemap: ToneMapping,
    cutoff: Option<(f32, f32)>,
    /// The sun as `setLight` gave it (the daylight baseline when the time of day drives the sun).
    manual_sun: raa_scene::DirectionalLight,
    /// `setTimeOfDay` settings and the playback cursor (raa-sky's automatic sun and moon).
    time_of_day: raa_sky::TimeOfDaySettings,
    clock: raa_sky::TimeOfDay,
    last_now_ms: Option<f64>,
    /// The UI brick (api/m40_ui.rs, shared with Engine).
    pub(crate) ui: Option<Rc<RefCell<raa_ui::UiBrick>>>,
    /// The UI runtime (api/m41_ui_core.rs, shared with Engine).
    pub(crate) ui_core: Option<raa_ui_core::ui::UiCore>,
    /// The WebGL2 render graph in force (`setRenderGraph`), and the issues of the last call.
    graph: Option<GlGraph>,
    graph_issues: Vec<Issue>,
}

// ---------------------------------------------------------------- WebGL2 render graphs (S52)

fn json_to_js(v: &JsonValue) -> JsValue {
    let mut text = String::new();
    raa_loader::json::write_pretty(v, &mut text);
    js_sys::JSON::parse(&text).unwrap_or(JsValue::NULL)
}

fn issues_js(issues: &[Issue]) -> JsValue {
    json_to_js(&JsonValue::Array(issues.iter().map(Issue::to_json).collect()))
}

/// A render graph argument as a JSON value: JSON text (a syntax error is a `graph.json` issue) or an object.
fn graph_json(graph: &JsValue) -> Result<Result<JsonValue, Vec<Issue>>, RaaError> {
    if let Some(text) = graph.as_string() {
        return Ok(raa_loader::json::parse(&text).map_err(|e| {
            vec![Issue {
                code: "graph.json",
                severity: Severity::Error,
                stage: Stage::Parse,
                node: None,
                port: None,
                param: None,
                link: None,
                message: format!("{e}"),
                fix: "Write the document as valid JSON.".to_string(),
            }]
        }));
    }
    if graph.is_object() {
        let text = js_sys::JSON::stringify(graph)
            .ok()
            .and_then(|s| s.as_string())
            .ok_or_else(|| invalid("the render graph is not JSON-serialisable"))?;
        return raa_loader::json::parse(&text)
            .map(Ok)
            .map_err(|e| invalid(format!("invalid JSON value: {e}")));
    }
    Err(invalid(
        "a WebGL2 render graph is an object or its JSON text",
    ))
}

/// Parse + validate + config of a WebGL2 render graph argument.
fn load_graph(graph: &JsValue) -> Result<Result<GlGraph, Vec<Issue>>, RaaError> {
    Ok(graph_json(graph)?.and_then(|v| graph::load(&v)))
}

fn graph_error(issues: &[Issue]) -> RaaError {
    RaaError::FrameGraph {
        code: "graph.invalid",
        message: issues
            .iter()
            .map(|i| format!("{}: {}", i.code, i.message))
            .collect::<Vec<_>>()
            .join("; "),
    }
}

/// The creation options of a configuration as the `BaselineEngine.create` option names.
fn options_js(o: &BaselineOptions) -> JsValue {
    let out = Object::new();
    set(&out, "atlasSize", o.atlas_size);
    set(&out, "textureMaxSide", o.texture_max_side);
    set(&out, "msaa", o.msaa);
    set(&out, "lightsPerCluster", o.lights_per_cluster);
    set(&out, "maxParticles", o.max_particles);
    set(&out, "autoScale", o.auto_scale);
    set(&out, "frameBudgetMs", o.frame_budget_ms);
    set(&out, "minScale", o.min_scale);
    set(&out, "shadowSize", o.shadow_size);
    set(&out, "shadowDistance", o.shadow_distance);
    out.into()
}

fn rgb_js(c: [f32; 3]) -> JsValue {
    Array::of3(&c[0].into(), &c[1].into(), &c[2].into()).into()
}

fn look_source(s: LookSource) -> &'static str {
    match s {
        LookSource::Level => "level",
        LookSource::Graph => "graph",
    }
}

/// The configuration in force, for diagnostics (node-like groups, camelCase fields).
fn config_js(c: &BaselineConfig) -> JsValue {
    let o = Object::new();
    let group = |name: &str, fields: &[(&str, JsValue)]| {
        let g = Object::new();
        for (k, v) in fields {
            set(&g, k, v.clone());
        }
        set(&o, name, g);
    };
    group(
        "materials",
        &[
            ("atlasSize", c.materials.atlas_size.into()),
            ("textureMaxSide", c.materials.texture_max_side.into()),
            ("mipBias", c.materials.mip_bias.into()),
            ("normalMaps", c.materials.normal_maps.into()),
        ],
    );
    group(
        "forward",
        &[
            ("msaa", c.forward.msaa.into()),
            ("lightsPerCluster", c.forward.lights_per_cluster.into()),
            ("maxLights", c.forward.max_lights.into()),
            ("specular", c.forward.specular.into()),
        ],
    );
    let pcf = match c.sun_shadow.pcf {
        Pcf::Off => "off",
        Pcf::Low => "low",
        Pcf::Medium => "medium",
    };
    group(
        "sunShadow",
        &[
            ("enabled", c.sun_shadow.enabled.into()),
            ("size", c.sun_shadow.size.into()),
            ("distance", c.sun_shadow.distance.into()),
            ("cascades", c.sun_shadow.cascades.into()),
            ("pcf", pcf.into()),
            ("normalOffset", c.sun_shadow.normal_offset.into()),
        ],
    );
    group(
        "spotShadow",
        &[
            ("enabled", c.spot_shadow.enabled.into()),
            ("size", c.spot_shadow.size.into()),
            ("maxDistance", c.spot_shadow.max_distance.into()),
        ],
    );
    let mode = match c.ambient.mode {
        AmbientMode::Flat => "flat",
        AmbientMode::Hemisphere => "hemisphere",
        AmbientMode::Sky => "sky",
    };
    group(
        "ambient",
        &[
            ("mode", mode.into()),
            ("intensity", c.ambient.intensity.into()),
            ("skyShare", c.ambient.sky_share.into()),
            ("skySaturation", c.ambient.sky_saturation.into()),
            ("groundBounce", c.ambient.ground_bounce.into()),
            ("shadowedShare", c.ambient.shadowed_share.into()),
            ("specular", c.ambient.specular.into()),
        ],
    );
    let baked = match c.baked.mode {
        BakedMode::Off => "off",
        BakedMode::Indirect => "indirect",
        BakedMode::All => "all",
    };
    group(
        "baked",
        &[
            ("mode", baked.into()),
            ("intensity", c.baked.intensity.into()),
            ("probes", c.baked.probes.into()),
        ],
    );
    let sky = match c.sky.mode {
        SkyMode::Level => "level",
        SkyMode::Gradient => "gradient",
        SkyMode::Flat => "flat",
    };
    group(
        "sky",
        &[("mode", sky.into()), ("intensity", c.sky.intensity.into())],
    );
    let f = c.fog.fog;
    group(
        "fog",
        &[
            ("enabled", c.fog.enabled.into()),
            ("source", look_source(c.fog.source).into()),
            ("density", f.density.into()),
            ("heightFalloff", f.height_falloff.into()),
            ("baseHeight", f.base_height.into()),
            ("start", f.start.into()),
            ("color", rgb_js(f.color)),
            ("inscatter", f.inscatter.into()),
        ],
    );
    let t = c.tone.tone;
    group(
        "tonemap",
        &[
            ("source", look_source(c.tone.source).into()),
            ("mapper", ["agx", "aces", "linear"][t.mapper.min(2) as usize].into()),
            ("exposureEv", t.exposure_ev.into()),
            ("look", ["none", "punchy", "golden"][t.look.min(2) as usize].into()),
            ("dither", t.dither.into()),
        ],
    );
    match c.bloom {
        Some(b) => group(
            "bloom",
            &[
                ("threshold", b.threshold.into()),
                ("intensity", b.intensity.into()),
                ("levels", b.levels.into()),
                ("radius", b.radius.into()),
            ],
        ),
        None => set(&o, "bloom", JsValue::NULL),
    }
    match c.grade {
        Some(g) => group(
            "grade",
            &[
                ("saturation", g.saturation.into()),
                ("contrast", g.contrast.into()),
                ("gain", rgb_js(g.gain)),
                ("lift", g.lift.into()),
                ("vignette", g.vignette.into()),
                ("vignetteRadius", g.vignette_radius.into()),
            ],
        ),
        None => set(&o, "grade", JsValue::NULL),
    }
    match c.fxaa {
        Some(x) => group(
            "fxaa",
            &[
                (
                    "quality",
                    match x.quality {
                        FxaaQuality::Low => "low",
                        FxaaQuality::High => "high",
                    }
                    .into(),
                ),
                ("subpixel", x.subpixel.into()),
            ],
        ),
        None => set(&o, "fxaa", JsValue::NULL),
    }
    group(
        "governor",
        &[
            ("renderScale", c.governor.render_scale.into()),
            ("auto", c.governor.auto.into()),
            ("frameBudgetMs", c.governor.frame_budget_ms.into()),
            ("minScale", c.governor.min_scale.into()),
            ("lightCapFloor", c.governor.light_cap_floor.into()),
        ],
    );
    group(
        "particles",
        &[
            ("enabled", c.particles.enabled.into()),
            ("maxParticles", c.particles.max_particles.into()),
            ("density", c.particles.density.into()),
        ],
    );
    o.into()
}

/// The `raa.render-graph-catalog` of the WebGL2 family (`gl.*` nodes, stock tier graphs as starters).
#[wasm_bindgen(js_name = webgl2RenderGraphCatalog)]
pub fn webgl2_render_graph_catalog() -> JsValue {
    json_to_js(&graph::catalog_json())
}

/// Validates a WebGL2 render graph (object or JSON text) without an engine: its issues (errors and warnings; empty =
/// valid and clean).
#[wasm_bindgen(js_name = validateWebgl2RenderGraph)]
pub fn validate_webgl2_render_graph(doc: JsValue) -> Result<JsValue, JsValue> {
    match load_graph(&doc).map_err(|e| js_err(&e))? {
        Ok(g) => Ok(issues_js(&g.warnings)),
        Err(issues) => Ok(issues_js(&issues)),
    }
}

/// The `BaselineEngine.create` options a valid WebGL2 render graph sets (atlas, texture cap, MSAA, light and particle
/// caps, sun shadow, governor). Throws `graph.invalid` (the issues in the message) for an invalid graph.
#[wasm_bindgen(js_name = webgl2GraphOptions)]
pub fn webgl2_graph_options(doc: JsValue) -> Result<JsValue, JsValue> {
    match load_graph(&doc).map_err(|e| js_err(&e))? {
        Ok(g) => Ok(options_js(&BaselineOptions::from_config(&g.config))),
        Err(issues) => Err(js_err(&graph_error(&issues))),
    }
}

impl BaselineEngine {
    pub(crate) fn live_runtime(&mut self) -> Result<&mut WebRuntime, JsValue> {
        let runtime = self.runtime.as_mut().ok_or_else(disposed)?;
        runtime.gpu().ensure_live().map_err(|e| js_err(&e))?;
        Ok(runtime)
    }

    fn with<R>(
        &self,
        f: impl FnOnce(&raa_core::GpuContext, &mut Baseline) -> Result<R, RaaError>,
    ) -> Result<R, JsValue> {
        let runtime = self.runtime.as_ref().ok_or_else(disposed)?;
        runtime.gpu().ensure_live().map_err(|e| js_err(&e))?;
        let mut guard = self.shared.borrow_mut();
        let b = guard.as_mut().ok_or_else(disposed)?;
        f(runtime.gpu(), b).map_err(|e| js_err(&e))
    }

    fn apply_sun(&self) -> Result<(), JsValue> {
        let l = if self.time_of_day.enabled {
            raa_sky::automatic_light(&self.clock.sky(&self.time_of_day.place), &self.manual_sun).1
        } else {
            self.manual_sun
        };
        self.with(|_, b| {
            b.set_sun(
                [l.direction.x, l.direction.y, l.direction.z],
                l.color,
                l.intensity,
            );
            Ok(())
        })
    }

    fn sync_cutoff(&self) -> Result<(), JsValue> {
        if let Some((threshold, forward)) = self.cutoff {
            let cutoff = lights::light_cutoff_for(&self.tonemap, threshold, forward);
            self.with(|_, b| {
                b.lights_mut().set_cutoff(cutoff);
                Ok(())
            })?;
        }
        Ok(())
    }
}

fn opt_u32(o: &JsValue, k: &str, d: u32) -> Result<u32, RaaError> {
    Ok(js::optional_f64(o, k)?.map_or(d, |v| v.max(0.0) as u32))
}

fn opt_f32(o: &JsValue, k: &str, d: f32) -> Result<f32, RaaError> {
    Ok(js::optional_f64(o, k)?.map_or(d, |v| v as f32))
}

fn submeshes(b: &Baseline, desc: &JsValue) -> Result<Vec<SubMesh>, RaaError> {
    let Some(v) = meshes::field(desc, "subMeshes")? else {
        return Ok(Vec::new());
    };
    if !Array::is_array(&v) {
        return Err(invalid("'subMeshes' must be an Array"));
    }
    let a: &Array = v.unchecked_ref();
    let mut out = Vec::with_capacity(a.length() as usize);
    for i in 0..a.length() {
        let sub = a.get(i);
        if !sub.is_object() {
            return Err(invalid(format!("'subMeshes[{i}]' must be an object")));
        }
        let material = match meshes::field(&sub, "material")? {
            None => None,
            Some(m) => {
                let h = m.as_f64().unwrap_or(-1.0);
                if h.fract() != 0.0 || h < 1.0 || !b.has_material(h as u32) {
                    return Err(api_error(
                        "api.unknown_handle",
                        format!("subMeshes[{i}].material: unknown material handle {h}"),
                    ));
                }
                Some(raa_core::MaterialId(h as u32))
            }
        };
        out.push(SubMesh {
            first_index: meshes::submesh_u32(&sub, i, "first")?,
            index_count: meshes::submesh_u32(&sub, i, "count")?,
            material,
        });
    }
    Ok(out)
}

type SkinArrays = Option<(Vec<u16>, Vec<f32>)>;

fn mesh_desc(
    b: &Baseline,
    desc: &JsValue,
) -> Result<(raa_mesh::AttributedMesh, SkinArrays), RaaError> {
    let positions = meshes::required_f32s(desc, "positions")?;
    let normals = meshes::required_f32s(desc, "normals")?;
    let uvs = meshes::optional_f32s(desc, "uvs")?;
    let tangents = meshes::optional_f32s(desc, "tangents")?;
    let colors = meshes::colors(desc)?;
    let indices = meshes::indices(desc)?;
    let subs = submeshes(b, desc)?;
    let mesh = from_js_arrays(
        &positions,
        &normals,
        uvs.as_deref(),
        tangents.as_deref(),
        colors.as_ref().map(meshes::OwnedColors::as_colors),
        &indices,
        &subs,
    )
    .map_err(|e| api_error(e.code(), e.message.clone()))?;
    let skin = js::skin_desc(desc)?;
    let skin = match (skin.joints, skin.weights) {
        (Some(j), Some(w)) => Some((j, w)),
        (None, None) => None,
        _ => {
            return Err(api_error(
                "skin.length_mismatch",
                "joints and weights come both or neither",
            ));
        }
    };
    Ok((mesh, skin))
}

type Trs = ([f32; 3], [f32; 4], [f32; 3]);

fn trs(t: Option<Vec<f32>>, r: Option<Vec<f32>>, s: Option<Vec<f32>>) -> Result<Trs, RaaError> {
    Ok((
        floats(t, [0.0; 3], "t")?,
        floats(r, [0.0, 0.0, 0.0, 1.0], "r")?,
        floats(s, [1.0; 3], "s")?,
    ))
}

fn surface(b: &Baseline, desc: &JsValue) -> Result<raa_lit::SurfaceMaterial, RaaError> {
    let d = materials::surface_desc(desc)?;
    // The baseline's own built-ins (raa.liquid.water's PS3-style stand-in) map their params like the full engine's.
    let mut extras = ExtraBuiltins::default();
    extras.push(raa_baseline::BASELINE_BUILTINS);
    let mut m = raa_matfn::map_desc_with(&d, b.functions(), &extras, |_| true)?;
    m.data = materials::surface_data(desc)?;
    materials::diffuse_transmission(desc, &mut m)?;
    if materials::optional_bool(desc, "unlit", false)? {
        m.flags |= raa_lit::FLAG_UNLIT;
    }
    Ok(m)
}

#[wasm_bindgen]
impl BaselineEngine {
    /// Creates the baseline engine on `canvas`. `options`: `backend` ('webgl2' (default) or
    /// 'webgpu'), `msaa` (1 or 4, default 4), `powerPreference`, `allowSoftware`, `atlasSize`
    /// (4096), `lightsPerCluster` (12), `maxParticles` (4096), `autoScale` (true: the render
    /// scale and the light cap follow the frame interval), `frameBudgetMs` (30), `minScale` (0.5),
    /// `shadowSize` (the sun's map, 2048; 0 = no sun shadow), `shadowDistance` (45 m), `textureMaxSide`
    /// (0 = no cap: material textures are halved to at most this side).
    pub async fn create(
        canvas: web_sys::HtmlCanvasElement,
        options: JsValue,
    ) -> Result<BaselineEngine, JsValue> {
        let parse = || -> Result<(GpuBackend, BaselineOptions, GpuOptions), RaaError> {
            let d = BaselineOptions::default();
            let o = &options;
            let has = !(o.is_null() || o.is_undefined());
            let backend = match if has {
                js::optional_string(o, "backend")?
            } else {
                None
            }
            .as_deref()
            {
                None | Some("webgl2") | Some("webgl") => GpuBackend::WebGl2,
                Some("webgpu") => GpuBackend::WebGpu,
                Some(other) => {
                    return Err(invalid(format!(
                        "'backend' must be 'webgl2' or 'webgpu', got '{other}'"
                    )));
                }
            };
            if !has {
                return Ok((backend, d, GpuOptions::default()));
            }
            let power = match js::optional_string(o, "powerPreference")?.as_deref() {
                Some("low-power") => wgpu::PowerPreference::LowPower,
                _ => wgpu::PowerPreference::HighPerformance,
            };
            Ok((
                backend,
                BaselineOptions {
                    msaa: opt_u32(o, "msaa", d.msaa)?,
                    atlas_size: opt_u32(o, "atlasSize", d.atlas_size)?,
                    lights_per_cluster: opt_u32(o, "lightsPerCluster", d.lights_per_cluster)?,
                    max_particles: opt_u32(o, "maxParticles", d.max_particles)?,
                    auto_scale: js::optional_bool(o, "autoScale")?.unwrap_or(d.auto_scale),
                    frame_budget_ms: opt_f32(o, "frameBudgetMs", d.frame_budget_ms)?,
                    min_scale: opt_f32(o, "minScale", d.min_scale)?.clamp(0.25, 1.0),
                    shadow_size: opt_u32(o, "shadowSize", d.shadow_size)?,
                    shadow_distance: opt_f32(o, "shadowDistance", d.shadow_distance)?.max(1.0),
                    texture_max_side: opt_u32(o, "textureMaxSide", d.texture_max_side)?,
                },
                GpuOptions {
                    power_preference: power,
                    allow_software: js::optional_bool(o, "allowSoftware")?.unwrap_or(true),
                },
            ))
        };
        let (backend, opts, gpu) = parse().map_err(|e| js_err(&e))?;
        let shared: SharedBaseline = Rc::new(RefCell::new(None));
        let app = BaselineApp::new(shared.clone(), opts);
        let ropts = RuntimeOptions {
            width: canvas.width(),
            height: canvas.height(),
            gpu,
            ..RuntimeOptions::default()
        };
        let req = DeviceRequest {
            backend,
            ..DeviceRequest::default()
        };
        let viewport = (ropts.width.max(1), ropts.height.max(1));
        let runtime = WebRuntime::new_with(canvas, Box::new(app), ropts, &req)
            .await
            .map_err(|e| js_err(&e))?;
        Ok(BaselineEngine {
            runtime: Some(runtime),
            shared,
            backend,
            viewport,
            tonemap: ToneMapping::default(),
            cutoff: None,
            manual_sun: raa_scene::DirectionalLight::default(),
            time_of_day: raa_sky::TimeOfDaySettings::default(),
            clock: raa_sky::TimeOfDay::default(),
            last_now_ms: None,
            ui: None,
            ui_core: None,
            graph: None,
            graph_issues: Vec::new(),
        })
    }

    /// 'webgl2' or 'webgpu'.
    #[wasm_bindgen(getter, js_name = gpuBackend)]
    pub fn gpu_backend(&self) -> String {
        self.backend.name().to_string()
    }

    /// Renders one frame at `nowMs`.
    pub fn render(&mut self, now_ms: f64) -> Result<(), JsValue> {
        let dt_s = self
            .last_now_ms
            .map_or(0.0, |t| ((now_ms - t) / 1000.0).clamp(0.0, 0.25));
        self.last_now_ms = Some(now_ms);
        let t = self.time_of_day;
        if t.enabled && t.playing && dt_s > 0.0 && t.speed > 0.0 {
            let _ = self.clock.advance(dt_s * t.speed / 3600.0);
            self.apply_sun()?;
        }
        self.live_runtime()?.frame(now_ms).map_err(|e| js_err(&e))
    }

    /// Merges a time-of-day patch (`{day, hours, latitude, north, enabled, playing, speed}`, the S24 fields): while
    /// enabled the sun (then the moon) follows raa-sky's celestial model with `setLight` as the daylight baseline.
    #[wasm_bindgen(js_name = setTimeOfDay)]
    pub fn set_time_of_day(&mut self, desc: JsValue) -> Result<(), JsValue> {
        if !desc.is_object() || Array::is_array(&desc) {
            return Err(js_err(&invalid(
                "setTimeOfDay expects a time-of-day description object",
            )));
        }
        let next = crate::api::shared::parse_time_of_day(&self.time_of_day, &desc)
            .map_err(|e| js_err(&e))?;
        if next.time != self.time_of_day.time {
            self.clock = next.time;
        }
        self.time_of_day = next;
        self.apply_sun()
    }

    /// Resizes the canvas backing store to round(css * min(dpr, 2)); `dpr` omitted is 1.
    pub fn resize(
        &mut self,
        css_width: f64,
        css_height: f64,
        dpr: Option<f64>,
    ) -> Result<(), JsValue> {
        let k = dpr.unwrap_or(1.0).clamp(0.25, 2.0);
        let size = (
            ((css_width * k).round().max(1.0)) as u32,
            ((css_height * k).round().max(1.0)) as u32,
        );
        if size != self.viewport {
            self.live_runtime()?.resize(size.0, size.1);
            self.viewport = size;
        }
        Ok(())
    }

    /// The `Engine.stats()` fields plus `backend`, `renderPath` and `baseline` (scale, lights,
    /// particles, MSAA, governor frame interval, failed material functions, first error).
    pub fn stats(&self) -> Result<JsValue, JsValue> {
        let runtime = self.runtime.as_ref().ok_or_else(disposed)?;
        let out = stats_to_js(&runtime.stats(), runtime.adapter());
        let o: &Object = out.unchecked_ref();
        set(o, "backend", self.backend.name());
        set(o, "renderPath", "baseline");
        if let Some(b) = self.shared.borrow().as_ref() {
            let s = b.stats();
            let d = Object::new();
            set(&d, "renderScale", s.render_scale);
            set(&d, "scaleCeiling", s.scale_ceiling);
            set(&d, "width", s.internal_size.0);
            set(&d, "height", s.internal_size.1);
            set(&d, "msaa", s.msaa);
            set(&d, "instances", s.instances);
            set(&d, "instancesTotal", s.instances_total);
            set(&d, "lights", s.lights);
            set(&d, "lightRefs", s.light_refs);
            set(&d, "lightsPerCluster", s.lights_per_cluster);
            set(&d, "particles", s.particles);
            set(&d, "debrisMeshes", s.debris_meshes);
            set(&d, "debrisChips", s.debris_chips);
            set(&d, "primedDraws", s.primed_draws);
            set(&d, "frameMs", s.frame_ms);
            set(&d, "pipelines", s.pipelines);
            set(&d, "failedFunctions", s.failed_functions);
            set(&d, "gpuErrors", s.gpu_errors);
            set(&d, "atlasBytes", s.atlas_bytes as f64);
            set(&d, "texturesHalved", s.textures_halved);
            set(&d, "shadowDraws", s.shadow_draws);
            set(&d, "shadowCascades", s.shadow_cascades);
            set(&d, "spotShadow", s.spot_shadow);
            set(&d, "spotShadowDraws", s.spot_shadow_draws);
            set(&d, "shadowMergedCells", s.shadow_merged_cells);
            set(&d, "shadowMergedMembers", s.shadow_merged_members);
            set(&d, "shadowMergedRebuilds", s.shadow_merged_rebuilds);
            set(&d, "shadowMergedGaps", s.shadow_merged_gaps);
            set(&d, "postPasses", s.post_passes);
            set(&d, "bloomLevels", s.bloom_levels);
            set(&d, "fxaa", s.fxaa);
            set(&d, "grade", s.grade);
            set(&d, "bakedInstances", s.baked_instances);
            set(&d, "probeInstances", s.probe_instances);
            set(
                &d,
                "renderGraph",
                self.graph
                    .as_ref()
                    .map_or(JsValue::NULL, |g| JsValue::from_str(&g.doc.name)),
            );
            if let Some(e) = b.first_error() {
                set(&d, "firstError", e);
            }
            set(o, "baseline", d);
            set(o, "drawCalls", s.draw_calls);
            set(o, "triangles", s.triangles as f64);
        }
        Ok(out)
    }

    /// Resolves when the GPU work submitted so far is done (on WebGL2: at the next fence poll).
    #[wasm_bindgen(js_name = submittedWorkDone)]
    pub fn submitted_work_done(&mut self) -> Result<js_sys::Promise, JsValue> {
        let runtime = self.live_runtime()?;
        if let Some(queue) = runtime.gpu().queue().as_webgpu() {
            return Ok(queue.on_submitted_work_done().unchecked_into());
        }
        let id = WORK_DONE.with(|w| {
            let mut w = w.borrow_mut();
            w.0 = w.0.wrapping_add(1);
            w.0
        });
        let promise = js_sys::Promise::new(&mut |resolve, _| {
            WORK_DONE.with(|w| w.borrow_mut().1.insert(id, resolve));
        });
        runtime.gpu().queue().on_submitted_work_done(move || {
            if let Some(f) = WORK_DONE.with(|w| w.borrow_mut().1.remove(&id)) {
                let _ = f.call0(&JsValue::UNDEFINED);
            }
        });
        Ok(promise)
    }

    /// Frees the GPU resources; every later call throws `api.disposed`.
    pub fn dispose(&mut self) {
        self.ui_core = None;
        self.ui = None;
        self.shared.borrow_mut().take();
        self.runtime = None;
    }

    /// The highest render scale in [0.25, 1]; the governor (option `autoScale`) works below it.
    #[wasm_bindgen(js_name = setRenderScale)]
    pub fn set_render_scale(&mut self, scale: f64) -> Result<(), JsValue> {
        if !(scale.is_finite() && scale > 0.0 && scale <= 2.0) {
            return Err(js_err(&invalid(format!(
                "render scale must be in (0, 2], got {scale}"
            ))));
        }
        self.with(|_, b| {
            b.set_render_scale(scale as f32);
            Ok(())
        })
    }

    #[wasm_bindgen(js_name = renderScale)]
    pub fn render_scale(&self) -> Result<f64, JsValue> {
        self.with(|_, b| Ok(f64::from(b.stats().scale_ceiling)))
    }

    /// Turns the frame-interval governor on or off.
    #[wasm_bindgen(js_name = setAutoScale)]
    pub fn set_auto_scale(&mut self, on: bool) -> Result<(), JsValue> {
        self.with(|_, b| {
            b.set_auto_scale(on);
            Ok(())
        })
    }

    // ---------------------------------------------------------------- WebGL2 render graphs (S52)

    /// Sets the WebGL2 render graph (`target: "webgl2"`, object or JSON text) the baseline renderer runs; null returns
    /// to the creation options' configuration. An invalid graph changes nothing (`ok` false). Resolves
    /// `{ ok, issues, rebuilt, needsNewEngine }`: `needsNewEngine` names fields only a new engine applies
    /// (`materials.atlas_size`, `materials.texture_max_side`), which keep their creation values here.
    #[wasm_bindgen(js_name = setRenderGraph)]
    pub fn set_render_graph(&mut self, graph: JsValue) -> Result<JsValue, JsValue> {
        let loaded = if graph.is_null() || graph.is_undefined() {
            None
        } else {
            Some(load_graph(&graph).map_err(|e| js_err(&e))?)
        };
        let out = Object::new();
        let g = match loaded {
            Some(Err(issues)) => {
                set(&out, "ok", false);
                set(&out, "issues", issues_js(&issues));
                set(&out, "rebuilt", 0);
                set(&out, "needsNewEngine", Array::new());
                self.graph_issues = issues;
                return Ok(out.into());
            }
            Some(Ok(g)) => Some(g),
            None => None,
        };
        let applied = self.with(|gpu, b| {
            let cfg = g.as_ref().map_or_else(|| b.creation_config(), |g| g.config);
            Ok(b.set_config(gpu, &cfg))
        })?;
        self.graph_issues = g.as_ref().map_or_else(Vec::new, |g| g.warnings.clone());
        set(&out, "ok", true);
        set(&out, "issues", issues_js(&self.graph_issues));
        set(&out, "rebuilt", applied.rebuilt);
        let needs = Array::new();
        for f in &applied.needs_new_engine {
            needs.push(&JsValue::from_str(f));
        }
        set(&out, "needsNewEngine", needs);
        self.graph = g;
        Ok(out.into())
    }

    /// The canonical document of the WebGL2 render graph in force, or null.
    #[wasm_bindgen(js_name = renderGraph)]
    pub fn render_graph(&self) -> JsValue {
        self.graph
            .as_ref()
            .map_or(JsValue::NULL, |g| json_to_js(&graph::doc_to_json(&g.doc)))
    }

    /// Whether a WebGL2 render graph is in force.
    #[wasm_bindgen(js_name = renderGraphActive)]
    pub fn render_graph_active(&self) -> bool {
        self.graph.is_some()
    }

    /// The issues of the last `setRenderGraph` (warnings of a valid graph, errors of a refused one).
    #[wasm_bindgen(js_name = renderGraphIssues)]
    pub fn render_graph_issues(&self) -> JsValue {
        issues_js(&self.graph_issues)
    }

    /// The `raa.render-graph-catalog` of the WebGL2 family.
    #[wasm_bindgen(js_name = renderGraphCatalog)]
    pub fn render_graph_catalog(&self) -> JsValue {
        json_to_js(&graph::catalog_json())
    }

    /// The baseline configuration in force (for diagnostics).
    #[wasm_bindgen(js_name = baselineConfig)]
    pub fn baseline_config(&self) -> Result<JsValue, JsValue> {
        let cfg = self.with(|_, b| Ok(b.config()))?;
        Ok(config_js(&cfg))
    }

    /// Per-vertex baked light of `instance` (gl.baked): RGBM8 (`vertexCount * 4` bytes, L = rgb / 255 * a / 255 * 8,
    /// linear). `indirect` replaces the ambient, `direct` (mode all) the sun and local lights; both null clears it.
    /// @throws `api.invalid_argument` (a length that is not the mesh's vertex count x 4), `api.unknown_handle`.
    #[wasm_bindgen(js_name = setBakedLighting)]
    pub fn set_baked_lighting(
        &mut self,
        instance: u32,
        indirect: JsValue,
        direct: JsValue,
    ) -> Result<(), JsValue> {
        let bytes = |v: &JsValue, name: &str| -> Result<Option<Vec<u8>>, JsValue> {
            if v.is_null() || v.is_undefined() {
                return Ok(None);
            }
            v.dyn_ref::<js_sys::Uint8Array>()
                .map(|a| Some(a.to_vec()))
                .ok_or_else(|| js_err(&invalid(format!("'{name}' must be a Uint8Array or null"))))
        };
        let indirect = bytes(&indirect, "indirect")?;
        let direct = bytes(&direct, "direct")?;
        self.with(|_, b| b.set_baked_lighting(instance, indirect.as_deref(), direct.as_deref()))
    }

    /// The baked probe grid (null clears it): `{ origin: [3], spacing: [3], dims: [3], cubes: Float32Array }`, 18 floats
    /// per probe (+X, -X, +Y, -Y, +Z, -Z rgb), probe x + nx * (y + ny * z). With gl.baked probes on, the instances
    /// that are not baked take their ambient from it.
    #[wasm_bindgen(js_name = setBakedProbes)]
    pub fn set_baked_probes(&mut self, desc: JsValue) -> Result<(), JsValue> {
        let grid = if desc.is_null() || desc.is_undefined() {
            None
        } else {
            let field = |k: &str| -> Result<Vec<f64>, JsValue> {
                let v = Reflect::get(&desc, &JsValue::from_str(k)).unwrap_or(JsValue::UNDEFINED);
                numbers(&v).ok_or_else(|| js_err(&invalid(format!("'{k}' must be an array of numbers"))))
            };
            let three = |k: &str| -> Result<[f64; 3], JsValue> {
                let v = field(k)?;
                <[f64; 3]>::try_from(v.as_slice())
                    .map_err(|_| js_err(&invalid(format!("'{k}' must hold 3 numbers"))))
            };
            let dims = three("dims")?;
            if !dims.iter().all(|d| d.fract() == 0.0 && *d >= 1.0 && *d <= 4096.0) {
                return Err(js_err(&invalid("'dims' must hold 3 whole numbers in 1..4096")));
            }
            Some(BakedProbes {
                origin: three("origin")?.map(|x| x as f32),
                spacing: three("spacing")?.map(|x| x as f32),
                dims: dims.map(|x| x as u32),
                cubes: field("cubes")?.into_iter().map(|x| x as f32).collect(),
            })
        };
        self.with(|_, b| b.set_baked_probes(grid))
    }

    /// Vertices of `mesh` (a baked light buffer of an instance of it holds `meshVertexCount * 4` bytes).
    #[wasm_bindgen(js_name = meshVertexCount)]
    pub fn mesh_vertex_count(&self, mesh: u32) -> Result<u32, JsValue> {
        self.with(|_, b| {
            b.mesh_vertex_count(mesh).ok_or_else(|| {
                api_error("api.unknown_handle", format!("unknown mesh handle {mesh}"))
            })
        })
    }

    // ---------------------------------------------------------------- meshes

    #[wasm_bindgen(js_name = addMesh)]
    pub fn add_mesh(&mut self, desc: JsValue) -> Result<u32, JsValue> {
        self.with(|gpu, b| {
            let (mesh, skin) = mesh_desc(b, &desc)?;
            b.add_mesh(
                gpu,
                &mesh,
                skin.as_ref().map(|(j, w)| (j.as_slice(), w.as_slice())),
            )
        })
    }

    /// Generates a primitive of `kind` (S3 names and params) at `segments` with the same geometry crate as the full
    /// engine (same shapes), uploads it and returns its mesh handle (one sub-mesh, no material: the instance's applies).
    #[wasm_bindgen(js_name = primitiveMesh)]
    pub fn primitive_mesh(
        &mut self,
        kind: String,
        params: JsValue,
        segments: Option<f64>,
    ) -> Result<u32, JsValue> {
        self.with(|gpu, b| {
            let p = js::prim_params(&kind, &params)?;
            let q = quality(segments)?;
            let mut registry = raa_geom::GeometryRegistry::new();
            raa_prims::register_all(&mut registry).map_err(|e| geom_error(&e))?;
            let mut data = raa_geom::MeshData::new();
            registry
                .generate(&kind, &p, q, &mut data)
                .map_err(|e| geom_error(&e))?;
            b.add_mesh(gpu, &raa_mesh::AttributedMesh::from_mesh(data), None)
        })
    }

    #[wasm_bindgen(js_name = updateMesh)]
    pub fn update_mesh(&mut self, id: u32, desc: JsValue) -> Result<(), JsValue> {
        self.with(|gpu, b| {
            let (mesh, skin) = mesh_desc(b, &desc)?;
            b.update_mesh(
                gpu,
                id,
                &mesh,
                skin.as_ref().map(|(j, w)| (j.as_slice(), w.as_slice())),
            )
        })
    }

    #[wasm_bindgen(js_name = removeMesh)]
    pub fn remove_mesh(&mut self, id: u32) -> Result<(), JsValue> {
        self.with(|_, b| b.remove_mesh(id))
    }

    /// Starts rigid debris for an unskinned mesh created via addMesh (right before: its rest vertices are read from the
    /// CPU copy the baseline keeps of its latest meshes). The pieces move on the CPU (raa-baseline debris.rs, a port of
    /// the full engine's compute solver) and are drawn rigidly skinned (one palette joint per chip): same arguments,
    /// refusals and motion as `Engine.startMeshDebris`.
    #[wasm_bindgen(js_name = startMeshDebris)]
    pub fn start_mesh_debris(
        &mut self,
        mesh: u32,
        owners: Uint32Array,
        centers: Float32Array,
        impact: Float32Array,
        neighbors: Option<Uint32Array>,
    ) -> Result<(), JsValue> {
        let (owners, centers, impact) = (owners.to_vec(), centers.to_vec(), impact.to_vec());
        let neighbors = neighbors.map(|n| n.to_vec());
        self.with(|gpu, b| b.start_mesh_debris(gpu, mesh, &owners, &centers, &impact, neighbors.as_deref()))
    }

    /// Queues selected cells of resident local debris for release at the next step.
    #[wasm_bindgen(js_name = activateMeshDebris)]
    pub fn activate_mesh_debris(
        &mut self,
        mesh: u32,
        cells: Uint32Array,
        impact: Float32Array,
    ) -> Result<(), JsValue> {
        let (cells, impact) = (cells.to_vec(), impact.to_vec());
        self.with(|_, b| b.activate_mesh_debris(mesh, &cells, &impact))
    }

    /// Advances the debris and writes the chips' poses into the joint palette. Call before render.
    #[wasm_bindgen(js_name = stepMeshDebris)]
    pub fn step_mesh_debris(&mut self, mesh: u32, dt_seconds: f32) -> Result<(), JsValue> {
        self.with(|_, b| b.step_mesh_debris(mesh, dt_seconds))
    }

    /// Accepted and ignored: the colour stream feeds the GI voxelizer, which the baseline lacks.
    #[wasm_bindgen(js_name = setMeshVertexColors)]
    pub fn set_mesh_vertex_colors(
        &mut self,
        mesh: u32,
        _colors: JsValue,
        _components: Option<u32>,
    ) -> Result<(), JsValue> {
        self.with(|_, b| {
            if b.has_mesh(mesh) {
                Ok(())
            } else {
                Err(api_error(
                    "api.unknown_handle",
                    format!("unknown mesh handle {mesh}"),
                ))
            }
        })
    }

    // ---------------------------------------------------------------- materials

    #[wasm_bindgen(js_name = addMaterialFunction)]
    pub fn add_material_function(&mut self, name: &str, wgsl: &str) -> Result<(), JsValue> {
        self.with(|gpu, b| b.add_material_function(gpu, name, wgsl))
    }

    #[wasm_bindgen(js_name = addSurfaceMaterial)]
    pub fn add_surface_material(&mut self, desc: JsValue) -> Result<u32, JsValue> {
        self.with(|gpu, b| {
            let m = surface(b, &desc)?;
            Ok(b.add_material(gpu, &m))
        })
    }

    #[wasm_bindgen(js_name = setSurfaceMaterial)]
    pub fn set_surface_material(&mut self, id: u32, desc: JsValue) -> Result<(), JsValue> {
        self.with(|gpu, b| {
            let m = surface(b, &desc)?;
            b.set_material(gpu, id, &m)
        })
    }

    #[wasm_bindgen(js_name = setMaterialTintMode)]
    pub fn set_material_tint_mode(&mut self, material: u32, mode: &str) -> Result<(), JsValue> {
        let graph = match mode {
            "graph" => true,
            "multiply" => false,
            other => {
                return Err(js_err(&api_error(
                    "tint.mode_unknown",
                    format!("tint mode must be 'multiply' or 'graph', got '{other}'"),
                )));
            }
        };
        self.with(|_, b| b.set_material_tint_mode(material, graph))
    }

    #[wasm_bindgen(js_name = addMaterialData)]
    pub fn add_material_data(&mut self, words: JsValue) -> Result<u32, JsValue> {
        let w = words_of(&words).map_err(|e| js_err(&e))?;
        self.with(|_, b| Ok(b.add_material_data(&w)))
    }

    #[wasm_bindgen(js_name = setMaterialData)]
    pub fn set_material_data(&mut self, base: f64, words: JsValue) -> Result<(), JsValue> {
        let w = words_of(&words).map_err(|e| js_err(&e))?;
        self.with(|_, b| b.set_material_data(base as u32, &w))
    }

    #[wasm_bindgen(js_name = removeMaterialData)]
    pub fn remove_material_data(&mut self, base: f64) -> Result<(), JsValue> {
        self.with(|_, b| {
            b.remove_material_data(base as u32);
            Ok(())
        })
    }

    #[wasm_bindgen(js_name = addTexture)]
    pub fn add_texture(&mut self, desc: JsValue) -> Result<u32, JsValue> {
        self.with(|gpu, b| {
            let w = js::required_f64(&desc, "width")? as u32;
            let h = js::required_f64(&desc, "height")? as u32;
            let data =
                Reflect::get(&desc, &"data".into()).map_err(|_| invalid("cannot read 'data'"))?;
            let bytes: Vec<u8> = if let Some(a) = data.dyn_ref::<js_sys::Uint8Array>() {
                a.to_vec()
            } else if let Some(a) = data.dyn_ref::<js_sys::Uint8ClampedArray>() {
                a.to_vec()
            } else if let Some(a) = data.dyn_ref::<Float32Array>() {
                a.to_vec().into_iter().map(raa_lit::quantize).collect()
            } else {
                return Err(invalid(
                    "'data' must be a Uint8Array, Uint8ClampedArray or Float32Array",
                ));
            };
            let mips = js::optional_bool(&desc, "mips")?.unwrap_or(true);
            let srgb = js::optional_bool(&desc, "srgb")?.unwrap_or(false);
            b.add_texture(gpu, w, h, &bytes, mips, srgb)
        })
    }

    #[wasm_bindgen(js_name = removeTexture)]
    pub fn remove_texture(&mut self, id: u32) -> Result<bool, JsValue> {
        self.with(|gpu, b| Ok(b.remove_texture(gpu, id)))
    }

    // ---------------------------------------------------------------- nodes and instances

    #[wasm_bindgen(js_name = addNode)]
    pub fn add_node(
        &mut self,
        parent: Option<u32>,
        t: Option<Vec<f32>>,
        r: Option<Vec<f32>>,
        s: Option<Vec<f32>>,
    ) -> Result<u32, JsValue> {
        self.with(|_, b| {
            let (t, r, s) = trs(t, r, s)?;
            b.add_node(parent, t, r, s)
        })
    }

    #[wasm_bindgen(js_name = setTransform)]
    pub fn set_transform(
        &mut self,
        node: u32,
        t: &[f32],
        r: &[f32],
        s: &[f32],
    ) -> Result<(), JsValue> {
        self.with(|_, b| {
            let (t, r, s) = trs(Some(t.to_vec()), Some(r.to_vec()), Some(s.to_vec()))?;
            b.set_node_local(node, t, r, s)
        })
    }

    /// 10 floats per node (t3, r4, s3).
    #[wasm_bindgen(js_name = setTransforms)]
    pub fn set_transforms(
        &mut self,
        nodes: &Uint32Array,
        trs_values: &Float32Array,
    ) -> Result<(), JsValue> {
        let nodes = nodes.to_vec();
        let v = trs_values.to_vec();
        if v.len() != nodes.len() * 10 {
            return Err(js_err(&api_error(
                "api.length_mismatch",
                format!("'trs' needs {} floats, got {}", nodes.len() * 10, v.len()),
            )));
        }
        self.with(|_, b| {
            for (i, &n) in nodes.iter().enumerate() {
                let x = &v[i * 10..i * 10 + 10];
                if !x.iter().all(|c| c.is_finite()) {
                    return Err(invalid(format!(
                        "'trs' of node {i} must hold finite numbers"
                    )));
                }
                b.set_node_local(
                    n,
                    [x[0], x[1], x[2]],
                    [x[3], x[4], x[5], x[6]],
                    [x[7], x[8], x[9]],
                )?;
            }
            Ok(())
        })
    }

    #[wasm_bindgen(js_name = removeNode)]
    pub fn remove_node(&mut self, node: u32) -> Result<(), JsValue> {
        self.with(|_, b| b.remove_node(node))
    }

    /// Accepted (validated) and ignored: the baseline has no trace geometry.
    #[wasm_bindgen(js_name = setNodeDynamic)]
    pub fn set_node_dynamic(&mut self, node: u32, _dynamic: bool) -> Result<(), JsValue> {
        self.with(|_, b| {
            if b.has_node(node) {
                Ok(())
            } else {
                Err(api_error(
                    "api.unknown_handle",
                    format!("unknown node handle {node}"),
                ))
            }
        })
    }

    #[wasm_bindgen(js_name = addMeshInstance)]
    pub fn add_mesh_instance(&mut self, node: u32, mesh: u32) -> Result<u32, JsValue> {
        self.with(|_, b| b.add_instance(node, mesh, None))
    }

    #[wasm_bindgen(js_name = addInstance)]
    pub fn add_instance(&mut self, node: u32, mesh: u32, material: u32) -> Result<u32, JsValue> {
        self.with(|_, b| b.add_instance(node, mesh, Some(material)))
    }

    #[wasm_bindgen(js_name = removeInstance)]
    pub fn remove_instance(&mut self, id: u32) -> Result<(), JsValue> {
        self.with(|_, b| b.remove_instance(id))
    }

    #[wasm_bindgen(js_name = setVisible)]
    pub fn set_visible(&mut self, id: u32, visible: bool) -> Result<(), JsValue> {
        self.with(|_, b| b.set_visible(id, visible))
    }

    /// sRGB rgb + alpha.
    #[wasm_bindgen(js_name = setInstanceTint)]
    pub fn set_instance_tint(&mut self, instance: u32, rgba: JsValue) -> Result<(), JsValue> {
        let v =
            numbers(&rgba).filter(|v| v.len() == 4 && v.iter().all(|x| x.is_finite() && *x >= 0.0));
        let Some(v) = v else {
            return Err(js_err(&invalid(
                "tint must contain four finite, nonnegative numbers",
            )));
        };
        let tint = [
            srgb_to_linear(v[0] as f32),
            srgb_to_linear(v[1] as f32),
            srgb_to_linear(v[2] as f32),
            v[3] as f32,
        ];
        self.with(|_, b| b.set_tint(instance, tint, true))
    }

    #[wasm_bindgen(js_name = clearInstanceTint)]
    pub fn clear_instance_tint(&mut self, instance: u32) -> Result<(), JsValue> {
        self.with(|_, b| b.set_tint(instance, [1.0; 4], false))
    }

    /// Four vec4 rows (16 numbers, or fewer: the rest stays zero).
    #[wasm_bindgen(js_name = setInstanceParams)]
    pub fn set_instance_params(&mut self, instance: u32, params: JsValue) -> Result<(), JsValue> {
        let v = numbers(&params)
            .ok_or_else(|| js_err(&invalid("params must be an array of numbers")))?;
        let mut p = [[0.0f32; 4]; 4];
        for (i, x) in v.iter().take(16).enumerate() {
            p[i / 4][i % 4] = *x as f32;
        }
        self.with(|_, b| b.set_instance_params(instance, p))
    }

    #[wasm_bindgen(js_name = setInstanceMaterial)]
    pub fn set_instance_material(
        &mut self,
        instance: u32,
        material: Option<u32>,
    ) -> Result<(), JsValue> {
        self.with(|_, b| b.set_instance_material(instance, material))
    }

    #[wasm_bindgen(js_name = setSingleMaterial)]
    pub fn set_single_material(
        &mut self,
        enabled: Option<bool>,
        instance: Option<u32>,
    ) -> Result<(), JsValue> {
        self.with(|_, b| match (instance, enabled) {
            (Some(h), on) => b.set_instance_single_material(h, on),
            (None, Some(on)) => {
                b.set_single_material(on);
                Ok(())
            }
            (None, None) => Err(invalid(
                "setSingleMaterial(null) needs an instance: the global setting is a boolean",
            )),
        })
    }

    #[wasm_bindgen(js_name = setSkinPose)]
    pub fn set_skin_pose(&mut self, instance: u32, matrices: Float32Array) -> Result<(), JsValue> {
        let m = matrices.to_vec();
        self.with(|_, b| b.set_skin_pose(instance, &m))
    }

    #[wasm_bindgen(js_name = setSkinPoses)]
    pub fn set_skin_poses(
        &mut self,
        instances: Uint32Array,
        matrices: Float32Array,
    ) -> Result<(), JsValue> {
        let (i, m) = (instances.to_vec(), matrices.to_vec());
        self.with(|_, b| b.set_skin_poses(&i, &m))
    }

    // ---------------------------------------------------------------- lights

    #[wasm_bindgen(js_name = addLight)]
    pub fn add_light(&mut self, desc: JsValue) -> Result<f64, JsValue> {
        let patch = lights::read_patch(&desc).map_err(|e| js_err(&e))?;
        self.with(|_, b| lights::add(b.lights_mut(), &patch).map(|h| h as f64))
    }

    #[wasm_bindgen(js_name = updateLight)]
    pub fn update_light(&mut self, handle: f64, changes: JsValue) -> Result<(), JsValue> {
        let patch = lights::read_patch(&changes).map_err(|e| js_err(&e))?;
        self.with(|_, b| {
            let h = lights::handle_arg("handle", handle)?;
            lights::update(b.lights_mut(), h, &patch)
        })
    }

    #[wasm_bindgen(js_name = removeLight)]
    pub fn remove_light(&mut self, handle: f64) -> Result<(), JsValue> {
        self.with(|_, b| {
            let h = lights::handle_arg("handle", handle)?;
            lights::remove(b.lights_mut(), h)
        })
    }

    #[wasm_bindgen(js_name = attachLight)]
    pub fn attach_light(
        &mut self,
        handle: f64,
        instance: u32,
        local_offset: JsValue,
    ) -> Result<(), JsValue> {
        self.with(|_, b| {
            let h = lights::handle_arg("handle", handle)?;
            let offset = lights::attachment_offset(&local_offset)?;
            b.attach_light(h, instance, offset)
        })
    }

    #[wasm_bindgen(js_name = detachLight)]
    pub fn detach_light(&mut self, handle: f64) -> Result<(), JsValue> {
        self.with(|_, b| {
            let h = lights::handle_arg("handle", handle)?;
            lights::detach(b.lights_mut(), h)
        })
    }

    #[wasm_bindgen(js_name = setLightCutoff)]
    pub fn set_light_cutoff(
        &mut self,
        threshold: f64,
        forward_threshold: Option<f64>,
        _forward_budget: Option<u32>,
    ) -> Result<(), JsValue> {
        if !(threshold.is_finite() && (0.0..=1.0).contains(&threshold)) {
            return Err(js_err(&api_error(
                "light.invalid_cutoff",
                format!("threshold must be in [0, 1], got {threshold}"),
            )));
        }
        let forward = forward_threshold.unwrap_or(f64::from(raa_lit::DEFAULT_FORWARD_THRESHOLD));
        self.cutoff = Some((threshold as f32, forward as f32));
        self.sync_cutoff()
    }

    /// The sun: `{direction, color (linear), intensity}`. No shadow on the baseline path.
    #[wasm_bindgen(js_name = setLight)]
    pub fn set_light(&mut self, desc: JsValue) -> Result<(), JsValue> {
        self.manual_sun = js::light_desc(&desc).map_err(|e| js_err(&e))?;
        self.apply_sun()
    }

    #[wasm_bindgen(js_name = setAmbient)]
    pub fn set_ambient(&mut self, desc: JsValue) -> Result<(), JsValue> {
        self.with(|_, b| {
            let a = js::ambient_desc(&desc)?;
            b.set_ambient(a.color, a.intensity);
            Ok(())
        })
    }

    /// `{diffuse?, specular?}`: the sky gradient's share of the ambient and the specular ambient.
    #[wasm_bindgen(js_name = setEnvironmentLighting)]
    pub fn set_environment_lighting(&mut self, settings: JsValue) -> Result<(), JsValue> {
        self.with(|_, b| {
            let (d, s) = b.environment();
            let d = js::optional_f64(&settings, "diffuse")?.map_or(d, |v| v as f32);
            let s = js::optional_f64(&settings, "specular")?.map_or(s, |v| v as f32);
            b.set_environment(d.max(0.0), s.max(0.0));
            Ok(())
        })
    }

    #[wasm_bindgen(js_name = setFog)]
    pub fn set_fog(&mut self, settings: JsValue) -> Result<(), JsValue> {
        self.with(|_, b| {
            let mut f: Fog = b.fog();
            let o = &settings;
            f.density = opt_f32(o, "density", f.density)?.max(0.0);
            f.height_falloff = opt_f32(o, "heightFalloff", f.height_falloff)?;
            f.base_height = opt_f32(o, "baseHeight", f.base_height)?;
            f.start = opt_f32(o, "start", f.start)?.max(0.0);
            f.inscatter = opt_f32(o, "inscatter", f.inscatter)?;
            if meshes::field(o, "color")?.is_some() {
                f.color = js::vec3(o, "color")?;
            }
            b.set_fog(f);
            Ok(())
        })
    }

    #[wasm_bindgen(js_name = setToneMapping)]
    pub fn set_tone_mapping(&mut self, settings: JsValue) -> Result<(), JsValue> {
        let mut t = self.tonemap;
        let parse = |t: &mut ToneMapping| -> Result<(), RaaError> {
            if let Some(name) = js::optional_string(&settings, "mapper")? {
                t.mapper = match name.as_str() {
                    "agx" => ToneMapper::Agx,
                    "aces" => ToneMapper::Aces,
                    "linear" => ToneMapper::Linear,
                    _ => {
                        return Err(invalid(format!(
                            "'mapper' must be 'agx', 'aces' or 'linear', got '{name}'"
                        )));
                    }
                };
            }
            if let Some(ev) = js::optional_f64(&settings, "exposureEv")? {
                if !ev.is_finite() {
                    return Err(invalid("'exposureEv' must be finite"));
                }
                t.exposure_ev = ev as f32;
            }
            if let Some(name) = js::optional_string(&settings, "look")? {
                t.look = match name.as_str() {
                    "none" => Look::None,
                    "punchy" => Look::Punchy,
                    "golden" => Look::Golden,
                    _ => {
                        return Err(invalid(format!(
                            "'look' must be 'none', 'punchy' or 'golden', got '{name}'"
                        )));
                    }
                };
            }
            if let Some(d) = js::optional_bool(&settings, "dither")? {
                t.dither = d;
            }
            Ok(())
        };
        parse(&mut t).map_err(|e| js_err(&e))?;
        self.tonemap = t;
        self.with(|_, b| {
            b.set_tone(Tone {
                mapper: match t.mapper {
                    ToneMapper::Agx => 0,
                    ToneMapper::Aces => 1,
                    ToneMapper::Linear => 2,
                },
                exposure_ev: t.exposure_ev,
                look: match t.look {
                    Look::None => 0,
                    Look::Punchy => 1,
                    Look::Golden => 2,
                },
                dither: t.dither,
            });
            Ok(())
        })?;
        self.sync_cutoff()
    }

    #[wasm_bindgen(js_name = setBackground)]
    pub fn set_background(&mut self, color: &[f32]) -> Result<(), JsValue> {
        let rgb: [f32; 3] = color.try_into().map_err(|_| {
            js_err(&invalid(format!(
                "'color' must have 3 components, got {}",
                color.len()
            )))
        })?;
        self.with(|_, b| {
            b.set_background(rgb);
            Ok(())
        })
    }

    /// Only `sky.background` changes anything (the sky gradient on, else the flat background).
    #[wasm_bindgen(js_name = setPassEnabled)]
    pub fn set_pass_enabled(&mut self, name: &str, enabled: bool) -> Result<(), JsValue> {
        self.with(|_, b| {
            if name == "sky.background" {
                b.set_sky(enabled);
            }
            Ok(())
        })
    }

    #[wasm_bindgen(js_name = setCamera)]
    pub fn set_camera(&mut self, desc: JsValue) -> Result<(), JsValue> {
        self.with(|_, b| {
            let d = js::camera_desc(&desc)?;
            let valid = d.fov_y_deg > 0.0 && d.fov_y_deg < 180.0 && d.far > d.near;
            if !valid {
                return Err(invalid("'fovYDeg' must be in (0, 180) and 'far' > 'near'"));
            }
            b.set_camera(Camera {
                eye: d.eye,
                target: d.target,
                up: d.up,
                fov_y_deg: d.fov_y_deg,
                near: d.near.max(1e-3),
                far: d.far,
                ortho_height: d.ortho_height,
            });
            Ok(())
        })
    }

    // ---------------------------------------------------------------- particles

    #[wasm_bindgen(js_name = addEmitter)]
    pub fn add_emitter(&mut self, desc: JsValue) -> Result<u32, JsValue> {
        let d = crate::api::shared::emitter_desc(&desc).map_err(|e| js_err(&e))?;
        self.with(|_, b| Ok(b.add_emitter(d)))
    }

    #[wasm_bindgen(js_name = setEmitter)]
    pub fn set_emitter(&mut self, id: u32, desc: JsValue) -> Result<(), JsValue> {
        let d = crate::api::shared::emitter_desc(&desc).map_err(|e| js_err(&e))?;
        self.with(|_, b| b.set_emitter(id, d))
    }

    #[wasm_bindgen(js_name = removeEmitter)]
    pub fn remove_emitter(&mut self, id: u32) -> Result<(), JsValue> {
        self.with(|_, b| b.remove_emitter(id))
    }

    pub fn burst(&mut self, id: u32, count: u32) -> Result<(), JsValue> {
        self.with(|_, b| b.burst(id, count))
    }

    /// `[origin xyz, strength, direction xyz, length, half width, seed]`, drawn as CPU flames.
    #[wasm_bindgen(js_name = setFlameJet)]
    pub fn set_flame_jet(&mut self, values: &[f32]) -> Result<(), JsValue> {
        self.with(|_, b| {
            b.set_flame_jet(values);
            Ok(())
        })
    }
}

fn words_of(v: &JsValue) -> Result<Vec<u32>, RaaError> {
    if let Some(w) = v.dyn_ref::<Uint32Array>() {
        return Ok(w.to_vec());
    }
    if let Some(f) = v.dyn_ref::<Float32Array>() {
        return Ok(f.to_vec().into_iter().map(f32::to_bits).collect());
    }
    if let Some(i) = v.dyn_ref::<js_sys::Int32Array>() {
        return Ok(i.to_vec().into_iter().map(|x| x as u32).collect());
    }
    Err(invalid(
        "'words' must be a Uint32Array, Float32Array or Int32Array",
    ))
}
