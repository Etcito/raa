use raa_ui_core::asset_types::{Paint, UiAsset, UiRole};
use raa_ui_core::common::{UaaError, UaaIssue};
use raa_ui_core::validate_asset::{load_ui_asset, parse_ui_asset_text, validate_ui_asset_text};
use serde_json::{Value, json};

fn golden() -> Value {
    serde_json::from_str(include_str!("golden/validate_asset.json")).unwrap()
}

fn normalize(v: &Value) -> Value {
    match v {
        Value::Number(n) => {
            Value::Number(serde_json::Number::from_f64(n.as_f64().unwrap()).unwrap())
        }
        Value::Array(a) => Value::Array(a.iter().map(normalize).collect()),
        Value::Object(o) => {
            Value::Object(o.iter().map(|(k, v)| (k.clone(), normalize(v))).collect())
        }
        _ => v.clone(),
    }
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

fn role(r: UiRole) -> &'static str {
    match r {
        UiRole::Button => "button",
        UiRole::Panel => "panel",
        UiRole::Badge => "badge",
        UiRole::Icon => "icon",
        UiRole::Logo => "logo",
        UiRole::Bar => "bar",
    }
}
fn vec2(v: [f64; 2]) -> Value {
    json!([v[0], v[1]])
}
fn bx(b: raa_ui_core::common::Box2) -> Value {
    json!({ "min": vec2(b.min), "max": vec2(b.max) })
}
fn paint(p: &Paint) -> Value {
    match p {
        Paint::Solid { color, opacity } => {
            json!({ "kind": "solid", "color": color, "opacity": opacity })
        }
        Paint::Linear {
            xf,
            from,
            to,
            stops,
        } => json!({
            "kind": "linear", "xf": xf, "from": from, "to": to,
            "stops": stops.iter().map(|s| json!({ "at": s.at, "color": s.color, "opacity": s.opacity })).collect::<Vec<_>>(),
        }),
        Paint::Radial {
            xf,
            center,
            radius,
            focal,
            stops,
        } => json!({
            "kind": "radial", "xf": xf, "center": center, "radius": radius, "focal": focal,
            "stops": stops.iter().map(|s| json!({ "at": s.at, "color": s.color, "opacity": s.opacity })).collect::<Vec<_>>(),
        }),
    }
}
fn summary(a: &UiAsset) -> Value {
    let normal = &a.states[0];
    let aliases: Vec<bool> = a
        .states
        .iter()
        .map(|s| std::sync::Arc::ptr_eq(s, normal))
        .collect();
    let states: Vec<Value> = a
        .states
        .iter()
        .map(|s| {
            json!({
                "items": s.items.len(),
                "textSlots": s.text_slots.iter().map(|t| json!({
                    "id": t.id, "fill": paint(&t.fill),
                })).collect::<Vec<_>>(),
                "bounds": bx(s.bounds),
            })
        })
        .collect();
    json!({
        "game": a.game,
        "id": a.id,
        "role": role(a.role),
        "nineSlice": a.nine_slice.map(|n| json!({ "l": n.l, "t": n.t, "r": n.r, "b": n.b })),
        "frame": bx(a.frame),
        "hash": a.hash,
        "aliases": aliases,
        "states": states,
    })
}

fn assert_error(e: &UaaError, want: &Value) {
    assert_eq!(Value::String(e.code.as_str().to_string()), want["code"]);
    assert_eq!(Value::String(e.path.clone()), want["path"]);
    let wm = want["message"].as_str().unwrap();
    if wm.contains("not valid JSON:") {
        // serde_json and V8 spell JSON syntax errors differently; code/path are identical.
        assert!(
            e.message.contains("not valid JSON:"),
            "message: {}",
            e.message
        );
    } else {
        assert_eq!(Value::String(e.message.clone()), want["message"]);
    }
}

#[test]
fn validate_and_load_match_the_typescript_dump() {
    let g = golden();
    let texts = g["texts"].as_object().unwrap();
    for case in g["validate"].as_array().unwrap() {
        let text = texts[case["text"].as_str().unwrap()].as_str().unwrap();
        let bl = case["byteLength"].as_u64().map(|n| n as usize);
        let issues = validate_ui_asset_text(text, bl).unwrap();
        assert_issues(&issues, &case["issues"]);
    }
    for case in g["load"].as_array().unwrap() {
        let text = texts[case["text"].as_str().unwrap()].as_str().unwrap();
        let via = case["via"].as_str().unwrap();
        let result = match via {
            "text" => parse_ui_asset_text(text),
            "value" => {
                let v: Value = serde_json::from_str(text).unwrap();
                load_ui_asset(&v, None)
            }
            "value-size" => {
                let v: Value = serde_json::from_str(text).unwrap();
                load_ui_asset(&v, Some(2 * 1024 * 1024 + 1))
            }
            _ => panic!("via {via}"),
        };
        let want_err = &case["error"];
        if want_err.is_null() {
            let a = result.unwrap_or_else(|e| panic!("{}: unexpected error {e}", case["name"]));
            assert_eq!(
                normalize(&summary(&a)),
                normalize(&case["summary"]),
                "{}",
                case["name"]
            );
        } else {
            match result {
                Ok(_) => panic!("{}: expected an error", case["name"]),
                Err(e) => assert_error(&e, want_err),
            }
        }
    }
}
