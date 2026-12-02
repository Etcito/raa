use raa_ui_core::asset_json::build_ui_asset;
use raa_ui_core::asset_types::UiAsset;
use raa_ui_core::common::UaaIssue;
use raa_ui_core::validate_doc::{load_ui_doc_text, validate_ui_doc_text};
use serde_json::{Value, json};
use std::collections::HashMap;

fn golden() -> Value {
    serde_json::from_str(include_str!("golden/validate_doc.json")).unwrap()
}

fn asset_map() -> HashMap<String, UiAsset> {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
    let mut map = HashMap::new();
    let mut add = |path: std::path::PathBuf| {
        let text = std::fs::read_to_string(&path).unwrap();
        let v: Value = serde_json::from_str(&text).unwrap();
        let a = build_ui_asset(&v);
        map.insert(a.id.clone(), a);
    };
    for e in std::fs::read_dir(format!("{root}/ui-assets")).unwrap() {
        let p = e.unwrap().path();
        if p.to_string_lossy().ends_with(".ui.json") {
            add(p);
        }
    }
    for e in std::fs::read_dir(root).unwrap() {
        let p = e.unwrap().path();
        if p.to_string_lossy().ends_with(".ui.json") {
            add(p);
        }
    }
    map
}

fn issues_value(issues: &[UaaIssue]) -> Vec<Value> {
    issues
        .iter()
        .map(|i| json!({ "code": i.code.as_str(), "path": i.path, "message": i.message }))
        .collect()
}

fn assert_issues(actual: &[UaaIssue], want: &Value) {
    let got = issues_value(actual);
    let want = want.as_array().unwrap();
    assert_eq!(
        got.len(),
        want.len(),
        "issue count\n got: {got:#?}\nwant: {want:#?}"
    );
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g["code"], w["code"], "code at {i}");
        assert_eq!(g["path"], w["path"], "path at {i}");
        assert_eq!(g["message"], w["message"], "message at {i}");
    }
}

#[test]
fn validate_and_load_match_the_typescript_dump() {
    let g = golden();
    let texts = g["texts"].as_object().unwrap();
    let assets = asset_map();
    for case in g["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let text = texts[case["text"].as_str().unwrap()].as_str().unwrap();
        let with_assets = case["withAssets"].as_bool().unwrap();
        let map = if with_assets { Some(&assets) } else { None };
        let issues = validate_ui_doc_text(text, map).unwrap();
        assert_issues(&issues, &case["issues"]);
        if with_assets {
            let result = load_ui_doc_text(text, &assets);
            let want = &case["loadError"];
            if want.is_null() {
                result.unwrap_or_else(|e| panic!("{name}: unexpected load error {e}"));
            } else {
                match result {
                    Ok(_) => panic!("{name}: expected a load error"),
                    Err(e) => {
                        assert_eq!(
                            Value::String(e.code.as_str().to_string()),
                            want["code"],
                            "{name}"
                        );
                        assert_eq!(Value::String(e.path.clone()), want["path"], "{name}");
                        assert_eq!(Value::String(e.message.clone()), want["message"], "{name}");
                    }
                }
            }
        }
    }
}
