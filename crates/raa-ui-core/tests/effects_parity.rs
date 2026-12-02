//! Parity test for `effects::effect_alpha_cpu` against the golden dumped from uaa's TypeScript
//! (`uaa/scripts/parity/effects.ts`).
use raa_ui_core::asset_types::{ColorOpacity, Effect};
use raa_ui_core::common::Box2;
use raa_ui_core::effects::effect_alpha_cpu;
use serde_json::Value;

fn v2(v: &Value) -> [f64; 2] {
    [v[0].as_f64().unwrap(), v[1].as_f64().unwrap()]
}

fn color_opacity(v: &Value) -> ColorOpacity {
    ColorOpacity {
        color: v["color"].as_str().unwrap().to_string(),
        opacity: v["opacity"].as_f64().unwrap(),
    }
}

fn effect(v: &Value) -> Effect {
    match v["kind"].as_str().unwrap() {
        "dropShadow" => Effect::DropShadow {
            offset: v2(&v["offset"]),
            blur: v["blur"].as_f64().unwrap(),
            spread: v["spread"].as_f64().unwrap(),
            color: v["color"].as_str().unwrap().to_string(),
            opacity: v["opacity"].as_f64().unwrap(),
        },
        "glow" => Effect::Glow {
            radius: v["radius"].as_f64().unwrap(),
            color: v["color"].as_str().unwrap().to_string(),
            opacity: v["opacity"].as_f64().unwrap(),
        },
        "outline" => Effect::Outline {
            width: v["width"].as_f64().unwrap(),
            color: v["color"].as_str().unwrap().to_string(),
            opacity: v["opacity"].as_f64().unwrap(),
        },
        "bevel" => Effect::Bevel {
            width: v["width"].as_f64().unwrap(),
            angle_deg: v["angleDeg"].as_f64().unwrap(),
            highlight: color_opacity(&v["highlight"]),
            shadow: color_opacity(&v["shadow"]),
        },
        "gloss" => Effect::Gloss {
            inset: v["inset"].as_f64().unwrap(),
            extent: v["extent"].as_f64().unwrap(),
            color: v["color"].as_str().unwrap().to_string(),
            opacity: v["opacity"].as_f64().unwrap(),
        },
        k => panic!("effect kind {k}"),
    }
}

#[test]
fn effect_alpha_matches_the_typescript_golden() {
    let golden: Value = serde_json::from_str(include_str!("golden/effects.json")).unwrap();
    let cases = golden["cases"].as_array().unwrap();
    assert!(cases.len() > 300);
    for c in cases {
        let label = c["label"].as_str().unwrap();
        let e = effect(&c["e"]);
        let bounds = Box2 {
            min: v2(&c["bounds"]["min"]),
            max: v2(&c["bounds"]["max"]),
        };
        let d_shifted = c["dShifted"].as_f64();
        let got = effect_alpha_cpu(
            &e,
            c["d"].as_f64().unwrap(),
            v2(&c["n"]),
            v2(&c["p"]),
            bounds,
            c["tau"].as_f64().unwrap(),
            d_shifted,
        );
        if let Some(want) = c["out"].get("error") {
            let err = got.expect_err(label);
            assert_eq!(err.code.as_str(), want["code"].as_str().unwrap(), "{label}");
            assert_eq!(err.path, want["path"].as_str().unwrap(), "{label}");
            assert_eq!(err.message, want["message"].as_str().unwrap(), "{label}");
        } else {
            let got = got.unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(got.a, c["out"]["a"].as_f64().unwrap(), "{label}: a");
            let want_a2 = c["out"]["a2"].as_f64();
            assert_eq!(got.a2, want_a2, "{label}: a2");
        }
    }
}
