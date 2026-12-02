//! Parity with uaa's `createBinder`/`Binder.apply`, golden dumped by scripts/parity/bind.ts.
use raa_ui_core::bind::{BIND_FLAGS, BIND_RELAYOUT, BindSource, WidgetProps, create_binder};
use raa_ui_core::doc_types::from_json;
use serde_json::Value;
use std::collections::HashMap;

fn f(v: &Value) -> f64 {
    v.as_f64().expect("number")
}
fn values(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| match x {
            Value::Number(_) => x.as_f64().unwrap(),
            Value::String(s) => match s.as_str() {
                "NaN" => f64::NAN,
                "Infinity" => f64::INFINITY,
                "-Infinity" => f64::NEG_INFINITY,
                other => other.parse().unwrap(),
            },
            _ => panic!("value"),
        })
        .collect()
}
fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_str().unwrap().to_string())
        .collect()
}
fn rows(v: &Value) -> Option<HashMap<String, f64>> {
    if v.is_null() {
        return None;
    }
    Some(
        v.as_object()
            .unwrap()
            .iter()
            .map(|(k, x)| (k.clone(), f(x)))
            .collect(),
    )
}
fn expected_props(v: &Value) -> HashMap<String, WidgetProps> {
    let mut out = HashMap::new();
    for (id, p) in v.as_object().unwrap() {
        let mut w = WidgetProps::default();
        if let Some(t) = p.get("text") {
            w.text = Some(t.as_str().unwrap().to_string());
        }
        if let Some(x) = p.get("value") {
            w.value = Some(f(x));
        }
        if let Some(x) = p.get("disabled") {
            w.disabled = Some(x.as_bool().unwrap());
        }
        if let Some(x) = p.get("visible") {
            w.visible = Some(x.as_bool().unwrap());
        }
        if let Some(x) = p.get("opacity") {
            w.opacity = Some(f(x));
        }
        if let Some(x) = p.get("fill") {
            w.fill = Some(x.as_str().unwrap().to_string());
        }
        out.insert(id.clone(), w);
    }
    out
}

#[test]
fn bind_matches_uaa_on_the_golden_scenarios() {
    let golden: Value = serde_json::from_str(include_str!("golden/bind.json")).unwrap();
    assert_eq!(
        golden["bindRelayout"].as_u64().unwrap() as u32,
        BIND_RELAYOUT
    );
    assert_eq!(golden["bindFlags"].as_u64().unwrap() as u32, BIND_FLAGS);
    let docs: Vec<_> = golden["docs"]
        .as_array()
        .unwrap()
        .iter()
        .map(from_json)
        .collect();
    let mut scenarios = 0usize;
    for sc in golden["scenarios"].as_array().unwrap() {
        let doc = &docs[sc["doc"].as_u64().unwrap() as usize];
        let mut binder = create_binder(doc, HashMap::new());
        assert_eq!(binder.is_some(), sc["name"].as_str() != Some("no bindings"));
        let mut names_history: Vec<Vec<String>> = vec![strings(&sc["names"])];
        let mut names_idx = 0usize;
        let mut rows_history: Vec<HashMap<String, f64>> = Vec::new();
        let mut rows_idx: Option<usize> = None;
        if let Some(r) = rows(&sc["rows"]) {
            rows_history.push(r);
            rows_idx = Some(0);
        }
        for (push, want) in sc["pushes"]
            .as_array()
            .unwrap()
            .iter()
            .zip(sc["outputs"].as_array().unwrap())
        {
            if let Some(nn) = push.get("newNames") {
                let new = strings(nn);
                if new == names_history[names_idx] {
                    // Same array identity in the TS script: keep it.
                } else {
                    names_history.push(new);
                    names_idx = names_history.len() - 1;
                }
            }
            if let Some(nr) = push.get("newRows") {
                if nr.is_null() {
                    rows_idx = None;
                } else {
                    rows_history.push(rows(nr).unwrap());
                    rows_idx = Some(rows_history.len() - 1);
                }
            }
            let vals = values(&push["values"]);
            let src = BindSource {
                names: &names_history[names_idx],
                values: &vals,
                rows: rows_idx.map(|i| &rows_history[i]),
            };
            let now = f(&push["now"]);
            let mask = match binder.as_mut() {
                Some(b) => b.apply(&src, now),
                None => 0,
            };
            assert_eq!(
                mask,
                want["mask"].as_u64().unwrap() as u32,
                "{} mask",
                sc["name"]
            );
            let got_props: HashMap<String, WidgetProps> = match binder.as_ref() {
                Some(b) => b
                    .props()
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
                None => HashMap::new(),
            };
            let want_props = expected_props(&want["props"]);
            assert_eq!(
                got_props.len(),
                want_props.len(),
                "{} props len",
                sc["name"]
            );
            for (id, p) in &want_props {
                assert_eq!(got_props.get(id), Some(p), "{} props {id}", sc["name"]);
            }
            let got_names: Vec<String> = binder
                .as_ref()
                .map(|b| b.names().to_vec())
                .unwrap_or_default();
            assert_eq!(got_names, strings(&want["names"]), "{} names", sc["name"]);
            let got_missing: Vec<String> = binder
                .as_ref()
                .map(|b| b.missing().to_vec())
                .unwrap_or_default();
            assert_eq!(
                got_missing,
                strings(&want["missing"]),
                "{} missing",
                sc["name"]
            );
        }
        scenarios += 1;
    }
    assert!(scenarios >= 3);
}
