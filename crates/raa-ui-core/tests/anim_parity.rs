//! Parity with uaa's `sampleAnim`/`combineSamples`/`animDone`, golden from scripts/parity/anim.ts.
use raa_ui_core::anim::{
    ANIM_DEFAULTS, AnimContext, AnimDirection, AnimSample, AnimSpec, IDENTITY_SAMPLE, ViewportSize,
    anim_done, combine_samples, sample_anim,
};
use raa_ui_core::doc_types::{AnimFrom, AnimKind};
use raa_ui_core::layout::Rect;
use serde_json::Value;

fn f(v: &Value) -> f64 {
    v.as_f64().expect("number")
}
fn spec(v: &Value) -> AnimSpec {
    AnimSpec {
        kind: match v["kind"].as_str().unwrap() {
            "pop" => AnimKind::Pop,
            "bounce" => AnimKind::Bounce,
            "slide" => AnimKind::Slide,
            _ => AnimKind::Fade,
        },
        duration: v.get("duration").map(f),
        delay: v.get("delay").map(f),
        from: v.get("from").map(|s| match s.as_str().unwrap() {
            "left" => AnimFrom::Left,
            "right" => AnimFrom::Right,
            "top" => AnimFrom::Top,
            _ => AnimFrom::Bottom,
        }),
    }
}
fn context(v: &Value) -> AnimContext {
    AnimContext {
        rect: Rect {
            x: f(&v["rect"]["x"]),
            y: f(&v["rect"]["y"]),
            w: f(&v["rect"]["w"]),
            h: f(&v["rect"]["h"]),
        },
        viewport: ViewportSize {
            width: f(&v["viewport"]["width"]),
            height: f(&v["viewport"]["height"]),
        },
    }
}
fn sample(v: &Value) -> AnimSample {
    AnimSample {
        scale: f(&v["scale"]),
        dx: f(&v["dx"]),
        dy: f(&v["dy"]),
        opacity: f(&v["opacity"]),
    }
}
fn same(label: &str, got: AnimSample, want: AnimSample) {
    assert_eq!(got.scale, want.scale, "{label} scale");
    assert_eq!(got.dx, want.dx, "{label} dx");
    assert_eq!(got.dy, want.dy, "{label} dy");
    assert_eq!(got.opacity, want.opacity, "{label} opacity");
}

#[test]
fn anim_matches_uaa_on_the_golden_cases() {
    let golden: Value = serde_json::from_str(include_str!("golden/anim.json")).unwrap();
    assert_eq!(f(&golden["defaults"]["pop"]), ANIM_DEFAULTS.pop);
    assert_eq!(f(&golden["defaults"]["bounce"]), ANIM_DEFAULTS.bounce);
    assert_eq!(f(&golden["defaults"]["slide"]), ANIM_DEFAULTS.slide);
    assert_eq!(f(&golden["defaults"]["fade"]), ANIM_DEFAULTS.fade);
    same("identity", IDENTITY_SAMPLE, sample(&golden["identity"]));
    let ctxs: Vec<AnimContext> = golden["ctxs"]
        .as_array()
        .unwrap()
        .iter()
        .map(context)
        .collect();
    let mut cases = 0usize;
    for c in golden["cases"].as_array().unwrap() {
        let s = spec(&c["spec"]);
        let ctx = &ctxs[c["ctx"].as_u64().unwrap() as usize];
        let dir = if c["direction"] == "out" {
            AnimDirection::Out
        } else {
            AnimDirection::In
        };
        let elapsed = f(&c["elapsed"]);
        let got = sample_anim(&s, elapsed, ctx, dir);
        same(&format!("case {cases}"), got, sample(&c["sample"]));
        assert_eq!(
            anim_done(&s, elapsed),
            c["done"].as_bool().unwrap(),
            "case {cases} done"
        );
        cases += 1;
    }
    for c in golden["combines"].as_array().unwrap() {
        same(
            "combine",
            combine_samples(sample(&c["a"]), sample(&c["b"])),
            sample(&c["out"]),
        );
    }
    assert!(cases > 500);
}
