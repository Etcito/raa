//! The top-level `target` key of a `raa.render-graph` document: "webgpu" is accepted, "webgl2" is refused here.

use raa_graph::format::parse_graph;

fn doc(target: &str) -> String {
    format!(
        r#"{{"format":"raa.render-graph","version":1,"target":{target},"name":"t","nodes":[{{"id":"a","type":"pass.forward"}}],"links":[]}}"#
    )
}

#[test]
fn webgpu_target_is_accepted() {
    assert!(parse_graph(&doc("\"webgpu\"")).is_ok());
}

#[test]
fn webgl2_target_is_refused_with_graph_target() {
    let issues = parse_graph(&doc("\"webgl2\"")).expect_err("webgl2 graph refused");
    assert_eq!(issues.len(), 1);
    assert_eq!(issues[0].code, "graph.target");
    assert!(issues[0].message.contains("WebGL2"));
    assert!(issues[0].fix.contains("Level panel"));
}

#[test]
fn other_targets_are_schema_errors() {
    for bad in ["\"metal\"", "3"] {
        let issues = parse_graph(&doc(bad)).expect_err("bad target refused");
        assert_eq!(issues[0].code, "graph.schema");
    }
}
