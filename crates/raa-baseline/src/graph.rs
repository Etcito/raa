//! The WebGL2 render graph family (ARCHITECTURE.md S52): the `gl.*` node catalog, validation of a `target: "webgl2"`
//! `raa.render-graph` document, the stock tier graphs and the `BaselineConfig` a valid graph sets.
//!
//! The document format is the WebGPU one (`raa_graph::format`), plus the top-level `"target": "webgl2"`. The node
//! catalog is separate and small: nothing here needs compute shaders or storage buffers. The post chain runs
//! `gl.forward -> [gl.fog] -> gl.tonemap -> [gl.bloom] -> [gl.grade] -> [gl.fxaa] -> gl.output`; shadow, ambient,
//! baked and sky nodes feed `gl.forward`; `gl.materials`, `gl.governor` and `gl.particles` are settings nodes with no
//! ports (present = applied, absent = defaults).

use std::collections::HashSet;
use std::sync::OnceLock;

use raa_graph::catalog::{
    Catalog, Category, NodeTypeSpec, ParamBinding, ParamKind, ParamSpec, ParamValue, PortSpec, PortType,
    Rebuild, SizeSpec, Starter,
};
use raa_graph::error::{Issue, Severity, Stage, sort_issues};
use raa_graph::format::{GraphDoc, NodeDoc, graph_from_json_value, graph_to_json_value};
use raa_loader::json::JsonValue;

use crate::config::*;
use crate::renderer::{Fog, Tone};

/// The document `target` of the family.
pub const TARGET: &str = "webgl2";

/// A parsed, validated WebGL2 graph and the configuration it sets.
#[derive(Clone, Debug)]
pub struct GlGraph {
    pub doc: GraphDoc,
    pub config: BaselineConfig,
    /// Warnings of a valid graph (errors make `load` fail).
    pub warnings: Vec<Issue>,
}

const FORWARD: &str = "gl.forward";
const SUN: &str = "gl.shadow.sun";
const SPOT: &str = "gl.shadow.spot";
const AMBIENT: &str = "gl.ambient";
const BAKED: &str = "gl.baked";
const SKY: &str = "gl.sky";
const FOG: &str = "gl.fog";
const TONEMAP: &str = "gl.tonemap";
const BLOOM: &str = "gl.bloom";
const GRADE: &str = "gl.grade";
const FXAA: &str = "gl.fxaa";
const OUTPUT: &str = "gl.output";
const MATERIALS: &str = "gl.materials";
const GOVERNOR: &str = "gl.governor";
const PARTICLES: &str = "gl.particles";

/// The post chain in its required order (output last).
const CHAIN: [&str; 7] = [FORWARD, FOG, TONEMAP, BLOOM, GRADE, FXAA, OUTPUT];
/// Nodes that only carry settings and have no ports.
const SETTINGS: [&str; 3] = [MATERIALS, GOVERNOR, PARTICLES];
/// The forward input each feeding node type belongs to.
const FEEDS: [(&str, &str); 5] =
    [("sunShadow", SUN), ("spotShadow", SPOT), ("ambient", AMBIENT), ("baked", BAKED), ("sky", SKY)];

// ---------------------------------------------------------------------------------------------------------------
// The catalog

fn no_upgrade(_from: u32, _params: &mut Vec<(String, ParamValue)>) -> Result<(), String> {
    Ok(())
}

/// A parameter under construction.
struct P(ParamSpec);

fn param(key: &'static str, label: &'static str, group: &'static str, default: ParamValue) -> P {
    let kind = match default {
        ParamValue::Number(_) => ParamKind::Number,
        ParamValue::Int(_) => ParamKind::Int,
        ParamValue::Bool(_) => ParamKind::Bool,
        ParamValue::Enum(_) => ParamKind::Enum,
        ParamValue::Vec2(_) => ParamKind::Vec2,
        ParamValue::Vec3(_) => ParamKind::Vec3,
        ParamValue::Vec4(_) => ParamKind::Vec4,
        ParamValue::String(_) => ParamKind::String,
    };
    P(ParamSpec {
        key,
        label,
        group,
        kind,
        default,
        min: None,
        max: None,
        step: None,
        options: &[],
        unit: "",
        rebuild: Rebuild::None,
        primary: false,
        unstated_range: false,
        binding: ParamBinding::Node,
        source: "",
    })
}

fn num(key: &'static str, label: &'static str, group: &'static str, default: f64) -> P {
    param(key, label, group, ParamValue::Number(default))
}

fn int(key: &'static str, label: &'static str, group: &'static str, default: i64) -> P {
    param(key, label, group, ParamValue::Int(default))
}

fn flag(key: &'static str, label: &'static str, group: &'static str, default: bool) -> P {
    param(key, label, group, ParamValue::Bool(default))
}

fn choice(
    key: &'static str,
    label: &'static str,
    group: &'static str,
    default: &str,
    options: &'static [&'static str],
) -> P {
    let mut p = param(key, label, group, ParamValue::Enum(default.to_string()));
    p.0.options = options;
    p
}

fn vec3(key: &'static str, label: &'static str, group: &'static str, default: [f64; 3]) -> P {
    param(key, label, group, ParamValue::Vec3(default))
}

impl P {
    fn range(mut self, min: f64, max: f64, step: f64) -> P {
        self.0.min = Some(min);
        self.0.max = Some(max);
        self.0.step = Some(step);
        self
    }
    fn unit(mut self, unit: &'static str) -> P {
        self.0.unit = unit;
        self
    }
    fn primary(mut self) -> P {
        self.0.primary = true;
        self
    }
    fn rebuild(mut self, rebuild: Rebuild) -> P {
        self.0.rebuild = rebuild;
        self
    }
}

fn port(key: &'static str, label: &'static str, ty: PortType) -> PortSpec {
    PortSpec {
        key,
        label,
        ty,
        format: None,
        size: SizeSpec::Scale(1.0),
        mips: 1,
        layers: 1,
        required: false,
        default_source: &[],
        absent_ok: true,
        generic: false,
        history: false,
        slot: None,
    }
}

fn required(mut p: PortSpec) -> PortSpec {
    p.required = true;
    p.absent_ok = false;
    p
}

fn color_in() -> Vec<PortSpec> {
    vec![required(port("color", "Colour", PortType::Image2d))]
}

fn color_out() -> Vec<PortSpec> {
    vec![port("color", "HDR colour", PortType::Image2d)]
}

#[allow(clippy::too_many_arguments)]
fn node(
    id: &'static str,
    category: Category,
    label: &'static str,
    description: &'static str,
    order: u32,
    inputs: Vec<PortSpec>,
    outputs: Vec<PortSpec>,
    params: Vec<P>,
) -> NodeTypeSpec {
    NodeTypeSpec {
        id,
        version: 1,
        category,
        label,
        description,
        pass: None,
        contributor: false,
        default_order: order,
        multi_instance: false,
        side_effect: false,
        required_in_graph: false,
        inputs,
        outputs,
        params: params.into_iter().map(|p| p.0).collect(),
        budgets: Vec::new(),
        upgrade: no_upgrade,
        family: "webgl2",
    }
}

fn catalog_nodes() -> Vec<NodeTypeSpec> {
    let gq = "Quality";
    let mut forward = node(
        FORWARD,
        Category::Lighting,
        "Forward lighting",
        "The one lit pass that draws the scene; 4x MSAA and many lights per pixel are the biggest costs on integrated GPUs and phones, so turn them down there.",
        0,
        vec![
            port("sunShadow", "Sun shadow", PortType::Depth2d),
            port("spotShadow", "Spot shadow", PortType::Depth2d),
            port("ambient", "Ambient", PortType::Image2d),
            port("baked", "Baked lighting", PortType::Image2d),
            port("sky", "Sky", PortType::ImageCube),
        ],
        color_out(),
        vec![
            choice("msaa", "Anti-aliasing samples", gq, "4", &["1", "4"]).rebuild(Rebuild::Pipeline).primary(),
            int("lightsPerCluster", "Lights per pixel", gq, 12).range(1.0, 32.0, 1.0).primary(),
            int("maxLights", "Lights per frame", gq, 256).range(1.0, 256.0, 1.0),
            flag("specular", "Specular highlights", gq, true).primary(),
        ],
    );
    forward.required_in_graph = true;

    let sun = node(
        SUN,
        Category::Shadows,
        "Sun shadow",
        "A shadow map for the sun; its size and the PCF filter cost fill rate, so phones and old laptops should use 512 to 1024 and hard edges.",
        0,
        vec![],
        vec![port("shadowMap", "Shadow map", PortType::Depth2d)],
        vec![
            flag("enabled", "Enabled", "Shadow", true),
            choice("size", "Map size", "Shadow", "2048", &["512", "1024", "2048", "4096"]).unit("px").primary(),
            num("distance", "Distance", "Shadow", 45.0).range(5.0, 500.0, 1.0).unit("m").primary(),
            int("cascades", "Cascades", "Shadow", 1).range(1.0, 2.0, 1.0),
            choice("pcf", "Edge softness", "Shadow", "medium", &["off", "low", "medium"]),
            num("normalOffset", "Normal offset", "Shadow", 1.5).range(0.0, 4.0, 0.1).unit("texels"),
        ],
    );
    let spot = node(
        SPOT,
        Category::Shadows,
        "Spot shadow",
        "One extra shadow map for the most important spot light near the camera; it adds a full depth pass, so weak GPUs should leave it out.",
        1,
        vec![],
        vec![port("shadowMap", "Shadow map", PortType::Depth2d)],
        vec![
            flag("enabled", "Enabled", "Shadow", false),
            choice("size", "Map size", "Shadow", "512", &["256", "512", "1024"]).unit("px").primary(),
            num("maxDistance", "Max distance", "Shadow", 20.0).range(1.0, 200.0, 1.0).unit("m").primary(),
        ],
    );
    let ambient = node(
        AMBIENT,
        Category::Lighting,
        "Ambient light",
        "The light that fills shadows: flat, a two-colour hemisphere, or the sky; all three are cheap, the sky mode reads one more texture per pixel.",
        1,
        vec![],
        vec![port("ambient", "Ambient", PortType::Image2d)],
        vec![
            choice("mode", "Mode", "Ambient", "hemisphere", &["flat", "hemisphere", "sky"]).primary(),
            num("intensity", "Intensity", "Ambient", 1.0).range(0.0, 4.0, 0.05).primary(),
            num("skyShare", "Sky share", "Ambient", 0.32).range(0.0, 1.0, 0.01),
            num("skySaturation", "Sky saturation", "Ambient", 0.35).range(0.0, 1.0, 0.01),
            num("groundBounce", "Ground bounce", "Ambient", 0.035).range(0.0, 0.5, 0.005),
            num("shadowedShare", "Kept in shadow", "Ambient", 0.3).range(0.0, 1.0, 0.01),
            num("specular", "Ambient specular", "Ambient", 1.0).range(0.0, 2.0, 0.05),
        ],
    );
    let baked = node(
        BAKED,
        Category::Gi,
        "Baked lighting",
        "Uses lighting baked into the level: it is the cheapest good-looking light on weak GPUs, and \"all\" also bakes the direct light so the sun and lamps cost nothing there.",
        0,
        vec![],
        vec![port("lighting", "Baked lighting", PortType::Image2d)],
        vec![
            choice("mode", "Baked lighting", "Baked", "indirect", &["off", "indirect", "all"]).primary(),
            num("intensity", "Intensity", "Baked", 1.0).range(0.0, 4.0, 0.05).primary(),
            flag("probes", "Probes for moving objects", "Baked", true),
        ],
    );
    let sky = node(
        SKY,
        Category::Lighting,
        "Sky",
        "The background behind the level: the level's own sky, a sun-driven gradient, or one flat colour; all are nearly free.",
        2,
        vec![],
        vec![port("sky", "Sky", PortType::ImageCube)],
        vec![
            choice("mode", "Mode", "Sky", "level", &["level", "gradient", "flat"]).primary(),
            num("intensity", "Intensity", "Sky", 1.0).range(0.0, 4.0, 0.05).primary(),
        ],
    );
    let look = "Look";
    let fog = node(
        FOG,
        Category::Post,
        "Fog",
        "Height fog applied inside the forward pass; it costs a few maths per pixel and no extra pass.",
        0,
        color_in(),
        color_out(),
        vec![
            flag("enabled", "Enabled", look, true),
            choice("source", "Values from", look, "level", &["level", "graph"]).primary(),
            num("density", "Density", look, 0.02).range(0.0, 1.0, 0.001).primary(),
            num("heightFalloff", "Height falloff", look, 0.1).range(0.0, 2.0, 0.01),
            num("baseHeight", "Base height", look, 0.0).range(-100.0, 1000.0, 1.0).unit("m"),
            num("start", "Start distance", look, 0.0).range(0.0, 1000.0, 1.0).unit("m"),
            vec3("color", "Colour", look, [0.6, 0.7, 0.8]).range(0.0, 1.0, 0.01),
            num("inscatter", "Sun inscatter", look, 0.0).range(0.0, 1.0, 0.01),
        ],
    );
    let mut tonemap = node(
        TONEMAP,
        Category::Post,
        "Tone mapping",
        "Turns the HDR image into what the screen shows, in the same shader as the lighting; free on every GPU.",
        1,
        color_in(),
        color_out(),
        vec![
            choice("source", "Values from", look, "level", &["level", "graph"]).primary(),
            choice("mapper", "Mapper", look, "agx", &["agx", "aces", "linear"]).primary(),
            num("exposureEv", "Exposure", look, 0.0).range(-6.0, 6.0, 0.1).unit("EV").primary(),
            choice("look", "Look", look, "none", &["none", "punchy", "golden"]),
            flag("dither", "Dither", look, true),
        ],
    );
    tonemap.required_in_graph = true;
    let bloom = node(
        BLOOM,
        Category::Post,
        "Bloom",
        "A soft glow around bright areas; it renders the screen a few times at smaller sizes, which is noticeable on phones and integrated GPUs.",
        2,
        color_in(),
        color_out(),
        vec![
            num("threshold", "Threshold", look, 0.8).range(0.0, 1.0, 0.01).primary(),
            num("intensity", "Intensity", look, 0.15).range(0.0, 2.0, 0.01).primary(),
            int("levels", "Blur levels", look, 4).range(2.0, 5.0, 1.0),
            num("radius", "Radius", look, 1.0).range(0.25, 3.0, 0.05),
        ],
    );
    let grade = node(
        GRADE,
        Category::Post,
        "Colour grade",
        "Saturation, contrast, tint and vignette in one extra full-screen pass; cheap on desktop GPUs, a small cost on phones.",
        3,
        color_in(),
        color_out(),
        vec![
            num("saturation", "Saturation", look, 1.0).range(0.0, 2.0, 0.01).primary(),
            num("contrast", "Contrast", look, 1.0).range(0.5, 1.5, 0.01),
            vec3("gain", "Gain", look, [1.0, 1.0, 1.0]).range(0.0, 2.0, 0.01),
            num("lift", "Lift", look, 0.0).range(-0.2, 0.2, 0.005),
            num("vignette", "Vignette", look, 0.0).range(0.0, 1.0, 0.01).primary(),
            num("vignetteRadius", "Vignette start", look, 0.75).range(0.0, 1.0, 0.01),
        ],
    );
    let fxaa = node(
        FXAA,
        Category::Post,
        "FXAA",
        "Smooths jagged edges in one extra full-screen pass; the low quality is the cheap way to get edges clean when MSAA is off on a phone.",
        4,
        color_in(),
        color_out(),
        vec![
            choice("quality", "Quality", look, "high", &["low", "high"]).primary(),
            num("subpixel", "Sub-pixel smoothing", look, 0.75).range(0.0, 1.0, 0.01),
        ],
    );
    let mut output = node(
        OUTPUT,
        Category::Output,
        "Output",
        "Shows the final image on the screen.",
        0,
        color_in(),
        vec![],
        vec![],
    );
    output.required_in_graph = true;
    output.side_effect = true;
    let q = "Quality";
    let materials = node(
        MATERIALS,
        Category::Geometry,
        "Materials",
        "Texture memory and detail: a smaller atlas and a texture size cap save a lot of memory on phones, at the price of blurrier surfaces; atlas and cap apply when the engine starts.",
        0,
        vec![],
        vec![],
        vec![
            choice("atlasSize", "Atlas size", q, "4096", &["512", "1024", "2048", "4096"])
                .unit("px")
                .rebuild(Rebuild::Engine)
                .primary(),
            choice("textureMaxSide", "Texture size cap", q, "0", &["0", "256", "512", "1024", "2048"])
                .unit("px")
                .rebuild(Rebuild::Engine)
                .primary(),
            num("mipBias", "Texture blur", q, 0.0).range(-1.0, 3.0, 0.1),
            flag("normalMaps", "Normal maps", q, true),
        ],
    );
    let governor = node(
        GOVERNOR,
        Category::View,
        "Performance governor",
        "Keeps the frame rate by lowering the render resolution and then the light count when frames run long; this is what keeps weak devices playable.",
        0,
        vec![],
        vec![],
        vec![
            num("renderScale", "Highest render scale", "Governor", 1.0).range(0.25, 1.0, 0.05).primary(),
            flag("auto", "Adapt automatically", "Governor", true).primary(),
            num("frameBudgetMs", "Frame budget", "Governor", 30.0).range(8.0, 100.0, 1.0).unit("ms").primary(),
            num("minScale", "Lowest render scale", "Governor", 0.5).range(0.25, 1.0, 0.05),
            int("lightCapFloor", "Lowest light count", "Governor", 4).range(1.0, 32.0, 1.0),
        ],
    );
    let particles = node(
        PARTICLES,
        Category::Geometry,
        "Particles",
        "Smoke, sparks and other effects simulated on the CPU; fewer and thinner bursts help phones.",
        1,
        vec![],
        vec![],
        vec![
            flag("enabled", "Enabled", "Particles", true),
            int("maxParticles", "Max particles", "Particles", 4096).range(0.0, 16384.0, 64.0).primary(),
            num("density", "Density", "Particles", 1.0).range(0.0, 1.0, 0.05).primary(),
        ],
    );
    let mut nodes = vec![
        forward, sun, spot, ambient, baked, sky, fog, tonemap, bloom, grade, fxaa, output, materials, governor,
        particles,
    ];
    nodes.sort_by(|a, b| {
        a.category
            .rank()
            .cmp(&b.category.rank())
            .then(a.default_order.cmp(&b.default_order))
            .then_with(|| a.id.as_bytes().cmp(b.id.as_bytes()))
    });
    nodes
}

fn gl_catalog() -> &'static Vec<NodeTypeSpec> {
    static CATALOG: OnceLock<Vec<NodeTypeSpec>> = OnceLock::new();
    CATALOG.get_or_init(catalog_nodes)
}

fn gpu_catalog() -> &'static Catalog {
    static CATALOG: OnceLock<Catalog> = OnceLock::new();
    CATALOG.get_or_init(Catalog::build)
}

fn spec_of(id: &str) -> Option<&'static NodeTypeSpec> {
    gl_catalog().iter().find(|spec| spec.id == id)
}

/// The `raa.render-graph-catalog` JSON of the family (with `"target": "webgl2"`; starters = the stock tier graphs).
pub fn catalog_json() -> JsonValue {
    let files = ["webgl2-laptop.json", "webgl2-phone.json", "webgl2-phone-low.json", "webgl2-desktop.json"];
    let starters = starters()
        .into_iter()
        .zip(files)
        .map(|((name, json), file)| Starter { name, file, json })
        .collect();
    let catalog = Catalog { nodes: gl_catalog().clone(), starters, presets: Vec::new(), frozen: Vec::new() };
    let mut json = catalog.to_json(&|_| true);
    if let JsonValue::Object(fields) = &mut json {
        let at = fields.iter().position(|(key, _)| key == "format").map_or(0, |i| i + 1);
        fields.insert(at, ("target".to_string(), JsonValue::String(TARGET.to_string())));
    }
    json
}

/// The stock tier graphs: (name, JSON text).
pub fn starters() -> Vec<(&'static str, &'static str)> {
    vec![
        ("WebGL2 Laptop", include_str!("../graphs/webgl2-laptop.json")),
        ("WebGL2 Phone", include_str!("../graphs/webgl2-phone.json")),
        ("WebGL2 Phone low", include_str!("../graphs/webgl2-phone-low.json")),
        ("WebGL2 Desktop", include_str!("../graphs/webgl2-desktop.json")),
    ]
}

// ---------------------------------------------------------------------------------------------------------------
// Parse

fn parse_issue(message: String, fix: &str) -> Issue {
    Issue {
        code: "graph.target",
        severity: Severity::Error,
        stage: Stage::Parse,
        node: None,
        port: None,
        param: None,
        link: None,
        message,
        fix: fix.to_string(),
    }
}

/// Parse stage: the document object, `target` must be "webgl2".
pub fn parse_value(value: &JsonValue) -> Result<GraphDoc, Vec<Issue>> {
    let JsonValue::Object(fields) = value else {
        // The format parser words the refusal of a non-object document.
        return graph_from_json_value(value);
    };
    match fields.iter().find(|(key, _)| key == "target") {
        Some((_, JsonValue::String(target))) if target == TARGET => {}
        Some((_, JsonValue::String(target))) if target == "webgpu" => {
            return Err(vec![parse_issue(
                "this graph targets WebGPU; the WebGL2 renderer (phones, Macs and weak GPUs) runs WebGL2 graphs only".to_string(),
                "Start from one of the WebGL2 starters, or choose this graph as the WebGPU pipeline of the level.",
            )]);
        }
        Some(_) => {
            return Err(vec![parse_issue(
                "the document's \"target\" is not \"webgl2\"; the WebGL2 renderer runs WebGL2 graphs only".to_string(),
                "Set \"target\": \"webgl2\" at the top level of the document.",
            )]);
        }
        None => {
            return Err(vec![parse_issue(
                "the document has no \"target\": \"webgl2\", so it is not a WebGL2 graph".to_string(),
                "Add \"target\": \"webgl2\" at the top level of the document, or start from a WebGL2 starter.",
            )]);
        }
    }
    let rest: Vec<(String, JsonValue)> = fields.iter().filter(|(key, _)| key != "target").cloned().collect();
    graph_from_json_value(&JsonValue::Object(rest))
}

/// The canonical JSON of a document, with `"target": "webgl2"`.
pub fn doc_to_json(doc: &GraphDoc) -> JsonValue {
    let mut json = graph_to_json_value(doc);
    if let JsonValue::Object(fields) = &mut json {
        let at = fields.iter().position(|(key, _)| key == "version").map_or(0, |i| i + 1);
        fields.insert(at, ("target".to_string(), JsonValue::String(TARGET.to_string())));
    }
    json
}

// ---------------------------------------------------------------------------------------------------------------
// Validation

fn issue(code: &'static str, severity: Severity, node: Option<&NodeDoc>, message: String, fix: String) -> Issue {
    Issue {
        code,
        severity,
        stage: Stage::Structure,
        node: node.map(|n| n.id.clone()),
        port: None,
        param: None,
        link: None,
        message,
        fix,
    }
}

fn gl_ids() -> String {
    gl_catalog().iter().map(|spec| spec.id).collect::<Vec<_>>().join(", ")
}

fn valid_node_id(id: &str) -> bool {
    let mut chars = id.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && id.len() <= 64
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn kind_name(kind: &ParamKind) -> &'static str {
    match kind {
        ParamKind::Number => "number",
        ParamKind::Int => "whole number",
        ParamKind::Bool => "true or false",
        ParamKind::Enum => "choice (text)",
        ParamKind::Vec2 => "list of 2 numbers",
        ParamKind::Vec3 => "list of 3 numbers",
        ParamKind::Vec4 => "list of 4 numbers",
        ParamKind::String => "text",
    }
}

fn allowed(param: &ParamSpec) -> String {
    if !param.options.is_empty() {
        format!("one of {}", param.options.join(", "))
    } else {
        format!(
            "a value between {} and {}",
            param.min.map_or("-inf".to_string(), |v| v.to_string()),
            param.max.map_or("inf".to_string(), |v| v.to_string())
        )
    }
}

fn range_problem(param: &ParamSpec, value: &ParamValue) -> Option<String> {
    let outside = |n: f64| param.min.is_some_and(|m| n < m) || param.max.is_some_and(|m| n > m);
    match value {
        ParamValue::Enum(choice) if !param.options.contains(&choice.as_str()) => {
            Some(format!("`{choice}` is not one of the options"))
        }
        ParamValue::Int(i) if outside(*i as f64) => Some(format!("{i} is out of range")),
        ParamValue::Number(n) if outside(*n) => Some(format!("{n} is out of range")),
        ParamValue::Vec3(v) if v.iter().any(|n| outside(*n)) => Some("a component is out of range".to_string()),
        _ => None,
    }
}

fn check_params(node: &NodeDoc, spec: &NodeTypeSpec, issues: &mut Vec<Issue>) {
    for (key, value) in &node.params {
        let Some(param) = spec.params.iter().find(|p| p.key == key.as_str()) else {
            let known = spec.params.iter().map(|p| p.key).collect::<Vec<_>>().join(", ");
            issues.push(Issue {
                param: Some(key.clone()),
                ..issue(
                    "graph.param_unknown",
                    Severity::Error,
                    Some(node),
                    format!("node `{}` sets `{key}`, which a `{}` node does not have", node.id, spec.id),
                    format!(
                        "Delete `{key}` from node `{}`{}",
                        node.id,
                        if known.is_empty() { ".".to_string() } else { format!("; its settings are: {known}.") }
                    ),
                )
            });
            continue;
        };
        match ParamValue::from_json(&param.kind, value) {
            Err(reason) => issues.push(Issue {
                param: Some(key.clone()),
                ..issue(
                    "graph.param_kind",
                    Severity::Error,
                    Some(node),
                    format!("node `{}` setting `{key}`: {reason}", node.id),
                    format!("Write `{key}` on node `{}` as a {}.", node.id, kind_name(&param.kind)),
                )
            }),
            Ok(parsed) => {
                if let Some(problem) = range_problem(param, &parsed) {
                    issues.push(Issue {
                        param: Some(key.clone()),
                        ..issue(
                            "graph.param_range",
                            Severity::Error,
                            Some(node),
                            format!("node `{}` setting `{key}`: {problem}", node.id),
                            format!("Set `{key}` on node `{}` to {}.", node.id, allowed(param)),
                        )
                    });
                }
            }
        }
    }
}

/// Node index feeding `to.port`, with the link index and the source port.
fn source_of<'a>(doc: &'a GraphDoc, node: &str, port: &str) -> Option<(usize, &'a str, usize)> {
    let (link_index, link) = doc.links.iter().enumerate().find(|(_, l)| l.to.node == node && l.to.port == port)?;
    let from = doc.nodes.iter().position(|n| n.id == link.from.node)?;
    Some((from, link.from.port.as_str(), link_index))
}

fn check_links(doc: &GraphDoc, issues: &mut Vec<Issue>) {
    for (index, link) in doc.links.iter().enumerate() {
        let at = u32::try_from(index).unwrap_or(u32::MAX);
        let mut end = |r: &raa_graph::format::PortRef, output: bool| -> Option<(&'static NodeTypeSpec, &PortSpec)> {
            let mk = |message: String, fix: String| Issue {
                node: Some(r.node.clone()),
                port: Some(r.port.clone()),
                link: Some(at),
                ..issue("graph.port_unknown", Severity::Error, None, message, fix)
            };
            let Some(node) = doc.nodes.iter().find(|n| n.id == r.node) else {
                issues.push(mk(
                    format!("link {at} names node `{}`, which the graph does not have", r.node),
                    format!("Point link {at} at a node of the graph, or delete the link."),
                ));
                return None;
            };
            let spec = spec_of(&node.type_id)?;
            let ports = if output { &spec.outputs } else { &spec.inputs };
            let found = ports.iter().find(|p| p.key == r.port);
            if found.is_none() {
                let side = if output { "output" } else { "input" };
                let keys = ports.iter().map(|p| p.key).collect::<Vec<_>>().join(", ");
                issues.push(mk(
                    format!("link {at} uses `{}` on node `{}`, which has no {side} of that name", r.port, r.node),
                    if keys.is_empty() {
                        format!("Delete link {at}: a `{}` node has no {side}s.", spec.id)
                    } else {
                        format!("Use one of the {side}s of `{}` in link {at}: {keys}.", spec.id)
                    },
                ));
            }
            found.map(|p| (spec, p))
        };
        let from = end(&link.from, true);
        let to = end(&link.to, false);
        if let (Some((from_spec, from_port)), Some((to_spec, to_port))) = (from, to) {
            let mut problem = None;
            if from_port.ty != to_port.ty {
                problem = Some(format!(
                    "link {at} joins `{}.{}` to `{}.{}`, but they carry different kinds of image",
                    link.from.node, link.from.port, link.to.node, link.to.port
                ));
            } else if to_spec.id == FORWARD
                && let Some((_, feeder)) = FEEDS.iter().find(|(port, _)| *port == to_port.key)
                && from_spec.id != *feeder
            {
                problem = Some(format!(
                    "link {at} feeds the `{}` input of the forward node from a `{}` node; that input takes a `{feeder}` node",
                    to_port.key, from_spec.id
                ));
            }
            if let Some(message) = problem {
                issues.push(Issue {
                    node: Some(link.to.node.clone()),
                    port: Some(link.to.port.clone()),
                    link: Some(at),
                    ..issue(
                        "graph.link_type",
                        Severity::Error,
                        None,
                        message,
                        format!("Delete link {at} and link `{}` from the matching node.", link.to.port),
                    )
                });
            }
        }
        if let Some(first) = doc.links[..index].iter().position(|l| l.to == link.to) {
            issues.push(Issue {
                node: Some(link.to.node.clone()),
                port: Some(link.to.port.clone()),
                link: Some(at),
                ..issue(
                    "graph.input_taken",
                    Severity::Error,
                    None,
                    format!(
                        "input `{}.{}` already has link {first}, so link {at} is a second link into it",
                        link.to.node, link.to.port
                    ),
                    format!("Delete link {at}, or link it into a different input."),
                )
            });
        }
    }
}

/// The node indexes on a cycle (empty when the graph is acyclic).
fn cycle_nodes(doc: &GraphDoc) -> Vec<usize> {
    let n = doc.nodes.len();
    let mut edges = vec![Vec::new(); n];
    let mut indegree = vec![0usize; n];
    for link in &doc.links {
        let from = doc.nodes.iter().position(|x| x.id == link.from.node);
        let to = doc.nodes.iter().position(|x| x.id == link.to.node);
        if let (Some(f), Some(t)) = (from, to) {
            edges[f].push(t);
            indegree[t] += 1;
        }
    }
    let mut ready: Vec<usize> = (0..n).filter(|i| indegree[*i] == 0).collect();
    let mut done = vec![false; n];
    while let Some(i) = ready.pop() {
        done[i] = true;
        for &t in &edges[i] {
            indegree[t] -= 1;
            if indegree[t] == 0 {
                ready.push(t);
            }
        }
    }
    (0..n).filter(|i| !done[*i]).collect()
}

fn rank_of(type_id: &str) -> Option<usize> {
    CHAIN.iter().position(|t| *t == type_id)
}

/// The nodes from the output back to the forward node (output first) and whether the chain reached `gl.forward`.
/// Stops at the first node that is not a chain node or has no `color` link.
fn walk_chain(doc: &GraphDoc, out: usize) -> (Vec<usize>, Option<usize>) {
    let mut chain = vec![out];
    let mut at = out;
    let mut seen = HashSet::new();
    seen.insert(out);
    loop {
        if doc.nodes[at].type_id == FORWARD {
            return (chain, None);
        }
        let Some((from, _, _)) = source_of(doc, &doc.nodes[at].id, "color") else {
            return (chain, Some(at));
        };
        if !seen.insert(from) {
            return (chain, Some(at));
        }
        chain.push(from);
        if rank_of(&doc.nodes[from].type_id).is_none() {
            return (chain, Some(from));
        }
        at = from;
    }
}

const ORDER_TEXT: &str = "gl.forward, gl.fog (optional), gl.tonemap, gl.bloom (optional), gl.grade (optional), gl.fxaa (optional), gl.output";

/// The nodes that take part in the picture: the post chain and what feeds the forward node, plus the settings nodes.
fn active_set(doc: &GraphDoc) -> HashSet<usize> {
    let mut active = HashSet::new();
    for (i, node) in doc.nodes.iter().enumerate() {
        if SETTINGS.contains(&node.type_id.as_str()) {
            active.insert(i);
        }
    }
    let Some(out) = doc.nodes.iter().position(|n| n.type_id == OUTPUT) else { return active };
    let (chain, _) = walk_chain(doc, out);
    for &i in &chain {
        if rank_of(&doc.nodes[i].type_id).is_some() {
            active.insert(i);
        }
        if doc.nodes[i].type_id == FORWARD {
            for (port, feeder) in FEEDS {
                if let Some((from, _, _)) = source_of(doc, &doc.nodes[i].id, port)
                    && doc.nodes[from].type_id == feeder
                {
                    active.insert(from);
                }
            }
        }
    }
    active
}

fn check_chain(doc: &GraphDoc, issues: &mut Vec<Issue>) {
    let outs: Vec<usize> = (0..doc.nodes.len()).filter(|i| doc.nodes[*i].type_id == OUTPUT).collect();
    let Some(&out) = outs.first() else { return };
    let (chain, broken) = walk_chain(doc, out);
    if let Some(at) = broken {
        let node = &doc.nodes[at];
        if rank_of(&node.type_id).is_some() && source_of(doc, &node.id, "color").is_none() {
            issues.push(Issue {
                port: Some("color".to_string()),
                ..issue(
                    "graph.input_missing",
                    Severity::Error,
                    Some(node),
                    format!(
                        "node `{}` (`{}`) has nothing linked into its `color` input, so the picture never reaches the screen",
                        node.id, node.type_id
                    ),
                    format!("Link the `color` output of the previous node of the chain into `{}.color`. The chain is: {ORDER_TEXT}.", node.id),
                )
            });
        } else {
            issues.push(issue(
                "graph.webgl2_order",
                Severity::Error,
                Some(node),
                format!("the picture chain of node `{}` does not lead back to `gl.forward`", node.id),
                format!("Link the chain in this order: {ORDER_TEXT}."),
            ));
        }
        return;
    }
    let ordered: Vec<usize> = chain.iter().rev().copied().collect();
    let mut last: Option<(usize, &str)> = None;
    for &i in &ordered {
        let node = &doc.nodes[i];
        let rank = rank_of(&node.type_id).unwrap_or(0);
        if let Some((prev_rank, prev_id)) = last
            && rank <= prev_rank
        {
            issues.push(issue(
                "graph.webgl2_order",
                Severity::Error,
                Some(node),
                format!(
                    "node `{}` (`{}`) is linked after `{prev_id}`, but a WebGL2 post chain runs in this order: {ORDER_TEXT}",
                    node.id, node.type_id
                ),
                format!("Re-link the chain so `{}` comes before `{prev_id}`, and each node appears once.", node.id),
            ));
        }
        last = Some((rank, node.type_id.as_str()));
    }
    if !ordered.iter().any(|i| doc.nodes[*i].type_id == TONEMAP) && doc.nodes.iter().any(|n| n.type_id == TONEMAP) {
        issues.push(issue(
            "graph.webgl2_order",
            Severity::Error,
            None,
            "the `gl.tonemap` node is not on the picture chain, so the image would not be tone mapped".to_string(),
            format!("Link the chain in this order: {ORDER_TEXT}."),
        ));
    }
}

/// Structure validation against the family catalog; issues sorted, errors and warnings.
pub fn validate(doc: &GraphDoc) -> Vec<Issue> {
    let mut issues = Vec::new();
    for (index, node) in doc.nodes.iter().enumerate() {
        if !valid_node_id(&node.id) {
            issues.push(issue(
                "graph.node_id",
                Severity::Error,
                Some(node),
                format!("node id `{}` is not a letter followed by letters, digits or `_` (64 characters at most)", node.id),
                "Rename the node to a short name like `tonemap` or `sunShadow`.".to_string(),
            ));
        } else if doc.nodes[..index].iter().any(|e| e.id == node.id) {
            issues.push(issue(
                "graph.node_id",
                Severity::Error,
                Some(node),
                format!("node id `{}` is already used by an earlier node", node.id),
                format!("Give this node an id no other node has, for example `{}2`.", node.id),
            ));
        }
        match spec_of(&node.type_id) {
            Some(spec) => {
                if node.version.is_some_and(|v| v > spec.version) {
                    issues.push(issue(
                        "graph.node_version",
                        Severity::Error,
                        Some(node),
                        format!("node `{}` was written for a newer `{}` than this engine knows", node.id, spec.id),
                        "Remove the `v` field of the node or update the engine.".to_string(),
                    ));
                }
                check_params(node, spec, &mut issues);
                if !spec.multi_instance && doc.nodes[..index].iter().any(|e| e.type_id == node.type_id) {
                    issues.push(issue(
                        "graph.single_instance",
                        Severity::Error,
                        Some(node),
                        format!("node `{}` is a second `{}` node; a graph has only one", node.id, spec.id),
                        format!("Delete node `{}`.", node.id),
                    ));
                }
            }
            None if gpu_catalog().node(&node.type_id).is_some() => issues.push(issue(
                "graph.webgl2_unsupported",
                Severity::Error,
                Some(node),
                format!(
                    "node `{}` has type `{}`, a WebGPU node: it needs compute shaders or storage buffers, which WebGL2 and weak GPUs do not have",
                    node.id, node.type_id
                ),
                format!("Delete the node; the WebGL2 family offers: {}.", gl_ids()),
            )),
            None => issues.push(issue(
                "graph.node_type",
                Severity::Error,
                Some(node),
                format!("node `{}` has type `{}`, which is not a WebGL2 node", node.id, node.type_id),
                format!("Use one of the WebGL2 node types: {}.", gl_ids()),
            )),
        }
    }
    let outputs = doc.nodes.iter().filter(|n| n.type_id == OUTPUT).count();
    if outputs != 1 {
        issues.push(issue(
            "graph.output",
            Severity::Error,
            None,
            format!("the graph has {outputs} `{OUTPUT}` nodes, and it needs exactly one"),
            if outputs == 0 {
                format!("Add one `{OUTPUT}` node and link the end of the picture chain into it.")
            } else {
                format!("Delete all but one `{OUTPUT}` node.")
            },
        ));
    }
    for needed in [FORWARD, TONEMAP] {
        if !doc.nodes.iter().any(|n| n.type_id == needed) {
            issues.push(issue(
                "graph.required_node",
                Severity::Error,
                None,
                format!("the graph has no `{needed}` node, and every WebGL2 graph needs one"),
                format!("Add one `{needed}` node to the picture chain: {ORDER_TEXT}."),
            ));
        }
    }
    check_links(doc, &mut issues);
    let cycle = cycle_nodes(doc);
    if !cycle.is_empty() {
        let names = cycle.iter().map(|i| format!("`{}`", doc.nodes[*i].id)).collect::<Vec<_>>().join(", ");
        issues.push(issue(
            "graph.cycle",
            Severity::Error,
            Some(&doc.nodes[cycle[0]]),
            format!("the nodes {names} are linked in a loop; a picture chain cannot feed itself"),
            "Delete one of the links that closes the loop.".to_string(),
        ));
    } else {
        check_chain(doc, &mut issues);
        let active = active_set(doc);
        for (i, node) in doc.nodes.iter().enumerate() {
            if active.contains(&i) || spec_of(&node.type_id).is_none() {
                continue;
            }
            if matches!(node.type_id.as_str(), FORWARD | TONEMAP | OUTPUT) {
                continue;
            }
            issues.push(issue(
                "graph.inactive",
                Severity::Warning,
                Some(node),
                format!("node `{}` (`{}`) is not linked into the picture, so it has no effect", node.id, node.type_id),
                format!("Link it into the graph, or delete node `{}`.", node.id),
            ));
        }
    }
    sort_issues(&mut issues, Some(doc));
    issues
}

// ---------------------------------------------------------------------------------------------------------------
// Configuration

/// The parameters of one node, a missing one read as the catalog default.
struct Params<'a> {
    node: Option<&'a NodeDoc>,
    spec: &'static NodeTypeSpec,
}

impl<'a> Params<'a> {
    fn new(doc: &'a GraphDoc, active: &HashSet<usize>, id: &str) -> Params<'a> {
        let spec = spec_of(id).expect("a gl node type");
        let node = doc.nodes.iter().enumerate().find(|(i, n)| n.type_id == id && active.contains(i)).map(|(_, n)| n);
        Params { node, spec }
    }
    fn present(&self) -> bool {
        self.node.is_some()
    }
    fn value(&self, key: &str) -> ParamValue {
        let param = self.spec.params.iter().find(|p| p.key == key).expect("a declared param");
        self.node
            .and_then(|n| n.params.iter().find(|(k, _)| k == key))
            .and_then(|(_, v)| ParamValue::from_json(&param.kind, v).ok())
            .unwrap_or_else(|| param.default.clone())
    }
    fn f(&self, key: &str) -> f32 {
        match self.value(key) {
            ParamValue::Number(n) => n as f32,
            ParamValue::Int(i) => i as f32,
            _ => 0.0,
        }
    }
    fn u(&self, key: &str) -> u32 {
        match self.value(key) {
            ParamValue::Int(i) => i.max(0) as u32,
            ParamValue::Number(n) => n.max(0.0) as u32,
            ParamValue::Enum(s) => s.parse().unwrap_or(0),
            _ => 0,
        }
    }
    fn b(&self, key: &str) -> bool {
        matches!(self.value(key), ParamValue::Bool(true))
    }
    fn e(&self, key: &str) -> String {
        match self.value(key) {
            ParamValue::Enum(s) => s,
            _ => String::new(),
        }
    }
    fn v3(&self, key: &str) -> [f32; 3] {
        match self.value(key) {
            ParamValue::Vec3(v) => [v[0] as f32, v[1] as f32, v[2] as f32],
            _ => [0.0; 3],
        }
    }
}

fn look_source(p: &Params) -> LookSource {
    if p.e("source") == "graph" { LookSource::Graph } else { LookSource::Level }
}

/// The configuration a valid graph sets (absent optional nodes = off, absent settings nodes = defaults).
pub fn config_of(doc: &GraphDoc) -> BaselineConfig {
    let active = if cycle_nodes(doc).is_empty() { active_set(doc) } else { HashSet::new() };
    let p = |id: &str| Params::new(doc, &active, id);
    let mut cfg = BaselineConfig::default();

    let m = p(MATERIALS);
    if m.present() {
        cfg.materials = MaterialsCfg {
            atlas_size: m.u("atlasSize"),
            texture_max_side: m.u("textureMaxSide"),
            mip_bias: m.f("mipBias"),
            normal_maps: m.b("normalMaps"),
        };
    }
    let f = p(FORWARD);
    if f.present() {
        cfg.forward = ForwardCfg {
            msaa: f.u("msaa"),
            lights_per_cluster: f.u("lightsPerCluster"),
            max_lights: f.u("maxLights"),
            specular: f.b("specular"),
        };
    }
    let s = p(SUN);
    cfg.sun_shadow = if s.present() {
        SunShadowCfg {
            enabled: s.b("enabled"),
            size: s.u("size"),
            distance: s.f("distance"),
            cascades: s.u("cascades"),
            pcf: match s.e("pcf").as_str() {
                "off" => Pcf::Off,
                "low" => Pcf::Low,
                _ => Pcf::Medium,
            },
            normal_offset: s.f("normalOffset"),
        }
    } else {
        SunShadowCfg { enabled: false, ..SunShadowCfg::default() }
    };
    let s = p(SPOT);
    cfg.spot_shadow = if s.present() {
        SpotShadowCfg { enabled: s.b("enabled"), size: s.u("size"), max_distance: s.f("maxDistance") }
    } else {
        SpotShadowCfg { enabled: false, ..SpotShadowCfg::default() }
    };
    let a = p(AMBIENT);
    cfg.ambient = if a.present() {
        AmbientCfg {
            mode: match a.e("mode").as_str() {
                "flat" => AmbientMode::Flat,
                "sky" => AmbientMode::Sky,
                _ => AmbientMode::Hemisphere,
            },
            intensity: a.f("intensity"),
            sky_share: a.f("skyShare"),
            sky_saturation: a.f("skySaturation"),
            ground_bounce: a.f("groundBounce"),
            shadowed_share: a.f("shadowedShare"),
            specular: a.f("specular"),
        }
    } else {
        AmbientCfg { mode: AmbientMode::Flat, ..AmbientCfg::default() }
    };
    let b = p(BAKED);
    cfg.baked = if b.present() {
        BakedCfg {
            mode: match b.e("mode").as_str() {
                "off" => BakedMode::Off,
                "all" => BakedMode::All,
                _ => BakedMode::Indirect,
            },
            intensity: b.f("intensity"),
            probes: b.b("probes"),
        }
    } else {
        BakedCfg { mode: BakedMode::Off, ..BakedCfg::default() }
    };
    let k = p(SKY);
    cfg.sky = if k.present() {
        SkyCfg {
            mode: match k.e("mode").as_str() {
                "gradient" => SkyMode::Gradient,
                "flat" => SkyMode::Flat,
                _ => SkyMode::Level,
            },
            intensity: k.f("intensity"),
        }
    } else {
        SkyCfg { mode: SkyMode::Flat, ..SkyCfg::default() }
    };
    let g = p(FOG);
    cfg.fog = if g.present() {
        let source = look_source(&g);
        FogCfg {
            enabled: g.b("enabled"),
            source,
            fog: if source == LookSource::Graph {
                Fog {
                    density: g.f("density"),
                    height_falloff: g.f("heightFalloff"),
                    base_height: g.f("baseHeight"),
                    start: g.f("start"),
                    color: g.v3("color"),
                    inscatter: g.f("inscatter"),
                }
            } else {
                Fog::default()
            },
        }
    } else {
        FogCfg { enabled: false, ..FogCfg::default() }
    };
    let t = p(TONEMAP);
    if t.present() {
        let source = look_source(&t);
        cfg.tone = ToneCfg {
            source,
            tone: if source == LookSource::Graph {
                Tone {
                    mapper: match t.e("mapper").as_str() {
                        "aces" => 1,
                        "linear" => 2,
                        _ => 0,
                    },
                    exposure_ev: t.f("exposureEv"),
                    look: match t.e("look").as_str() {
                        "punchy" => 1,
                        "golden" => 2,
                        _ => 0,
                    },
                    dither: t.b("dither"),
                }
            } else {
                Tone::default()
            },
        };
    }
    let o = p(BLOOM);
    cfg.bloom = o.present().then(|| BloomCfg {
        threshold: o.f("threshold"),
        intensity: o.f("intensity"),
        levels: o.u("levels"),
        radius: o.f("radius"),
    });
    let o = p(GRADE);
    cfg.grade = o.present().then(|| GradeCfg {
        saturation: o.f("saturation"),
        contrast: o.f("contrast"),
        gain: o.v3("gain"),
        lift: o.f("lift"),
        vignette: o.f("vignette"),
        vignette_radius: o.f("vignetteRadius"),
    });
    let o = p(FXAA);
    cfg.fxaa = o.present().then(|| FxaaCfg {
        quality: if o.e("quality") == "low" { FxaaQuality::Low } else { FxaaQuality::High },
        subpixel: o.f("subpixel"),
    });
    let o = p(GOVERNOR);
    if o.present() {
        cfg.governor = GovernorCfg {
            render_scale: o.f("renderScale"),
            auto: o.b("auto"),
            frame_budget_ms: o.f("frameBudgetMs"),
            min_scale: o.f("minScale"),
            light_cap_floor: o.u("lightCapFloor"),
        };
    }
    let o = p(PARTICLES);
    if o.present() {
        cfg.particles =
            ParticlesCfg { enabled: o.b("enabled"), max_particles: o.u("maxParticles"), density: o.f("density") };
    }
    cfg
}

/// Parse + validate + config. Any error-severity issue gives `Err(all issues)`.
pub fn load(value: &JsonValue) -> Result<GlGraph, Vec<Issue>> {
    let doc = parse_value(value)?;
    let issues = validate(&doc);
    if issues.iter().any(|i| i.severity == Severity::Error) {
        return Err(issues);
    }
    let config = config_of(&doc);
    Ok(GlGraph { doc, config, warnings: issues })
}
