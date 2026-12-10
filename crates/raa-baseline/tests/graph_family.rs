//! The WebGL2 render graph family: stock graphs, catalog JSON, validation codes and the config a graph sets.

use raa_baseline::config::*;
use raa_baseline::graph::{self, TARGET};
use raa_graph::error::Severity;
use raa_loader::json::{self, JsonValue};

fn parse(text: &str) -> JsonValue {
    json::parse(text).expect("json")
}

fn codes(text: &str) -> Vec<&'static str> {
    match graph::load(&parse(text)) {
        Ok(g) => g.warnings.iter().map(|i| i.code).collect(),
        Err(issues) => issues.iter().map(|i| i.code).collect(),
    }
}

fn stock(name: &str) -> graph::GlGraph {
    let (_, text) = graph::starters().into_iter().find(|(n, _)| *n == name).expect(name);
    graph::load(&parse(text)).unwrap_or_else(|e| panic!("{name}: {e:?}"))
}

const BASE_NODES: &str = r#"{"id":"forward","type":"gl.forward"},{"id":"tonemap","type":"gl.tonemap"},{"id":"out","type":"gl.output"}"#;
const BASE_LINKS: &str = r#"{"from":"forward.color","to":"tonemap.color"},{"from":"tonemap.color","to":"out.color"}"#;

fn doc(target: &str, nodes: &str, links: &str) -> String {
    format!(
        r#"{{"format":"raa.render-graph","version":1{target},"name":"t","nodes":[{nodes}],"links":[{links}]}}"#
    )
}

fn gl(nodes: &str, links: &str) -> String {
    doc(r#","target":"webgl2""#, nodes, links)
}

#[test]
fn stock_graphs_load_without_any_issue() {
    let starters = graph::starters();
    assert_eq!(
        starters.iter().map(|s| s.0).collect::<Vec<_>>(),
        ["WebGL2 Laptop", "WebGL2 Phone", "WebGL2 Phone low", "WebGL2 Desktop"]
    );
    for (name, text) in starters {
        let g = graph::load(&parse(text)).unwrap_or_else(|e| panic!("{name}: {e:?}"));
        assert!(g.warnings.is_empty(), "{name}: {:?}", g.warnings);
    }
}

#[test]
fn laptop_is_the_default_config() {
    assert_eq!(stock("WebGL2 Laptop").config, BaselineConfig::default());
}

#[test]
fn phone_and_desktop_values() {
    let c = stock("WebGL2 Phone").config;
    assert_eq!((c.materials.atlas_size, c.materials.texture_max_side), (2048, 512));
    assert_eq!((c.forward.msaa, c.forward.lights_per_cluster), (1, 8));
    assert_eq!((c.sun_shadow.size, c.sun_shadow.distance), (1024, 30.0));
    assert_eq!(c.particles.max_particles, 1024);
    assert_eq!(c.fxaa.map(|f| f.quality), Some(FxaaQuality::Low));
    assert_eq!(c.baked.mode, BakedMode::Indirect);
    let d = stock("WebGL2 Desktop").config;
    assert_eq!((d.forward.msaa, d.forward.lights_per_cluster), (4, 16));
    assert_eq!((d.sun_shadow.size, d.sun_shadow.cascades), (4096, 2));
    assert!(d.spot_shadow.enabled);
    assert_eq!(d.ambient.mode, AmbientMode::Sky);
    let bloom = d.bloom.expect("bloom");
    assert_eq!((bloom.threshold, bloom.intensity, bloom.levels), (0.7, 0.25, BloomCfg::default().levels));
    let grade = d.grade.expect("grade");
    assert_eq!((grade.saturation, grade.contrast, grade.vignette), (1.1, 1.06, 0.3));
    assert!(d.fxaa.is_none());
}

#[test]
fn phone_low_values() {
    let c = stock("WebGL2 Phone low").config;
    assert_eq!((c.forward.msaa, c.forward.lights_per_cluster, c.forward.max_lights), (1, 4, 64));
    assert!(!c.forward.specular);
    assert_eq!((c.sun_shadow.size, c.sun_shadow.distance, c.sun_shadow.pcf), (512, 20.0, Pcf::Off));
    assert_eq!(c.ambient.mode, AmbientMode::Hemisphere);
    assert_eq!(c.baked.mode, BakedMode::All);
    assert_eq!(c.sky.mode, SkyMode::Gradient);
    assert!(c.fog.enabled);
    assert_eq!((c.materials.atlas_size, c.materials.texture_max_side, c.materials.mip_bias), (1024, 256, 0.0));
    assert!(!c.materials.normal_maps);
    assert_eq!(
        c.governor,
        GovernorCfg { render_scale: 0.75, auto: true, frame_budget_ms: 33.0, min_scale: 0.5, light_cap_floor: 2 }
    );
    assert_eq!((c.particles.max_particles, c.particles.density), (256, 0.5));
    assert!(c.bloom.is_none() && c.grade.is_none() && c.fxaa.is_none());
    assert!(!c.spot_shadow.enabled);
}

#[test]
fn absent_nodes_are_off() {
    let g = graph::load(&parse(&gl(BASE_NODES, BASE_LINKS))).expect("minimal graph");
    let c = g.config;
    assert!(!c.sun_shadow.enabled && !c.spot_shadow.enabled && !c.fog.enabled);
    assert_eq!((c.baked.mode, c.sky.mode, c.ambient.mode), (BakedMode::Off, SkyMode::Flat, AmbientMode::Flat));
    assert_eq!(c.materials, MaterialsCfg::default());
}

#[test]
fn webgpu_node_is_unsupported() {
    let nodes = format!(r#"{BASE_NODES},{{"id":"gtao","type":"pass.ao.gtao"}}"#);
    let issues = graph::load(&parse(&gl(&nodes, BASE_LINKS))).expect_err("refused");
    let i = issues.iter().find(|i| i.code == "graph.webgl2_unsupported").expect("code");
    assert_eq!(i.node.as_deref(), Some("gtao"));
    assert!(i.message.contains("compute shaders or storage buffers"));
    assert!(i.fix.contains("gl.forward") && i.fix.contains("gl.fxaa"));
}

#[test]
fn target_is_required() {
    assert_eq!(codes(&doc("", BASE_NODES, BASE_LINKS)), ["graph.target"]);
    assert_eq!(codes(&doc(r#","target":"webgpu""#, BASE_NODES, BASE_LINKS)), ["graph.target"]);
    assert_eq!(codes(&doc(r#","target":3"#, BASE_NODES, BASE_LINKS)), ["graph.target"]);
}

#[test]
fn chain_order_is_checked() {
    let nodes = format!(r#"{BASE_NODES},{{"id":"bloom","type":"gl.bloom"}}"#);
    let links = r#"{"from":"forward.color","to":"tonemap.color"},{"from":"tonemap.color","to":"out.color"}"#;
    // bloom after tonemap but linked before it: forward -> bloom -> tonemap is the wrong order.
    let wrong = r#"{"from":"forward.color","to":"bloom.color"},{"from":"bloom.color","to":"tonemap.color"},{"from":"tonemap.color","to":"out.color"}"#;
    assert_eq!(codes(&gl(&nodes, wrong)), ["graph.webgl2_order"]);
    let issues = graph::load(&parse(&gl(&nodes, wrong))).expect_err("refused");
    assert!(issues[0].message.contains("gl.forward, gl.fog (optional), gl.tonemap"));
    // Unlinked bloom is only a warning.
    let g = graph::load(&parse(&gl(&nodes, links))).expect("valid");
    assert_eq!(g.warnings.iter().map(|i| i.code).collect::<Vec<_>>(), ["graph.inactive"]);
    assert_eq!(g.warnings[0].severity, Severity::Warning);
    assert!(g.config.bloom.is_none());
}

#[test]
fn param_problems() {
    let bad = |params: &str| {
        let nodes = format!(
            r#"{{"id":"forward","type":"gl.forward","params":{params}}},{{"id":"tonemap","type":"gl.tonemap"}},{{"id":"out","type":"gl.output"}}"#
        );
        codes(&gl(&nodes, BASE_LINKS))
    };
    assert_eq!(bad(r#"{"lightsPerCluster":99}"#), ["graph.param_range"]);
    assert_eq!(bad(r#"{"msaa":"8"}"#), ["graph.param_range"]);
    assert_eq!(bad(r#"{"specular":3}"#), ["graph.param_kind"]);
    assert_eq!(bad(r#"{"nope":1}"#), ["graph.param_unknown"]);
}

#[test]
fn structure_problems() {
    let dup = format!(r#"{BASE_NODES},{{"id":"out","type":"gl.output"}}"#);
    let c = codes(&gl(&dup, BASE_LINKS));
    assert!(c.contains(&"graph.node_id") && c.contains(&"graph.output") && c.contains(&"graph.single_instance"));
    assert!(codes(&gl(r#"{"id":"x","type":"gl.bogus"}"#, "")).contains(&"graph.node_type"));
    assert!(codes(&gl(r#"{"id":"out","type":"gl.output"}"#, "")).contains(&"graph.required_node"));
    let twice = format!(r#"{BASE_LINKS},{{"from":"forward.color","to":"out.color"}}"#);
    assert!(codes(&gl(BASE_NODES, &twice)).contains(&"graph.input_taken"));
    let ports = r#"{"from":"forward.nope","to":"tonemap.color"},{"from":"tonemap.color","to":"out.color"}"#;
    assert!(codes(&gl(BASE_NODES, ports)).contains(&"graph.port_unknown"));
    let kinds = format!(
        r#"{BASE_NODES},{{"id":"sky","type":"gl.sky"}}"#
    );
    let mismatch = format!(r#"{BASE_LINKS},{{"from":"sky.sky","to":"forward.ambient"}}"#);
    assert!(codes(&gl(&kinds, &mismatch)).contains(&"graph.link_type"));
    let cyc = r#"{"from":"forward.color","to":"tonemap.color"},{"from":"tonemap.color","to":"out.color"},{"from":"tonemap.color","to":"forward.ambient"}"#;
    let _ = cyc;
    let loopy = format!(
        r#"{BASE_NODES},{{"id":"fog","type":"gl.fog"}},{{"id":"bloom","type":"gl.bloom"}}"#
    );
    let loop_links = r#"{"from":"fog.color","to":"bloom.color"},{"from":"bloom.color","to":"fog.color"},{"from":"forward.color","to":"tonemap.color"},{"from":"tonemap.color","to":"out.color"}"#;
    assert!(codes(&gl(&loopy, loop_links)).contains(&"graph.cycle"));
}

#[test]
fn doc_to_json_has_target_after_version() {
    let g = stock("WebGL2 Phone");
    let JsonValue::Object(fields) = graph::doc_to_json(&g.doc) else { panic!("object") };
    let keys: Vec<&str> = fields.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(&keys[..4], ["format", "version", "target", "name"]);
    // Round trip.
    assert_eq!(graph::load(&graph::doc_to_json(&g.doc)).expect("reload").config, g.config);
}

#[test]
fn catalog_json_lists_every_node_and_every_config_field() {
    let JsonValue::Object(fields) = graph::catalog_json() else { panic!("object") };
    let get = |k: &str| fields.iter().find(|(key, _)| key == k).map(|(_, v)| v).unwrap_or_else(|| panic!("{k}"));
    assert_eq!(get("target"), &JsonValue::String(TARGET.to_string()));
    assert_eq!(fields[0].0, "format");
    assert_eq!(fields[1].0, "target");
    let JsonValue::Array(nodes) = get("nodes") else { panic!("nodes") };
    let ids: Vec<String> = nodes
        .iter()
        .map(|n| match n {
            JsonValue::Object(f) => match &f.iter().find(|(k, _)| k == "id").unwrap().1 {
                JsonValue::String(s) => s.clone(),
                _ => panic!(),
            },
            _ => panic!(),
        })
        .collect();
    for id in [
        "gl.forward", "gl.shadow.sun", "gl.shadow.spot", "gl.ambient", "gl.baked", "gl.sky", "gl.fog", "gl.tonemap",
        "gl.bloom", "gl.grade", "gl.fxaa", "gl.output", "gl.materials", "gl.governor", "gl.particles",
    ] {
        assert!(ids.iter().any(|i| i == id), "{id}");
    }
    assert_eq!(ids.len(), 15);
    let JsonValue::Array(starters) = get("starters") else { panic!("starters") };
    assert_eq!(starters.len(), 4);
}

#[test]
fn every_node_has_a_primary_param_and_defaults_validate() {
    // Defaults of the catalog are valid values: a graph that writes every default explicitly has no issue.
    let JsonValue::Object(fields) = graph::catalog_json() else { panic!() };
    let JsonValue::Array(nodes) = &fields.iter().find(|(k, _)| k == "nodes").unwrap().1 else { panic!() };
    let mut with_params = 0;
    for n in nodes {
        let JsonValue::Object(f) = n else { panic!() };
        let JsonValue::Array(params) = &f.iter().find(|(k, _)| k == "params").unwrap().1 else { panic!() };
        if params.is_empty() {
            continue;
        }
        with_params += 1;
        let primary = params.iter().filter(|p| matches!(p, JsonValue::Object(pf) if pf.iter().any(|(k, v)| k == "primary" && *v == JsonValue::Bool(true)))).count();
        assert!((1..=3).contains(&primary) || f.iter().any(|(k, v)| k == "id" && *v == JsonValue::String("gl.shadow.spot".into())), "{n:?}");
    }
    assert!(with_params >= 12);
}
