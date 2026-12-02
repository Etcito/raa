//! Port of uaa `src/doc/validate.ts` (`validateUiDoc` / `loadUiDoc`).
//!
//! Shape errors are `UI_DOC_SCHEMA`; references to assets, slots and widgets are `UI_DOC_REF`.
//! The same order-preserving JSON tree as `validate_asset` is used so that every issue is emitted
//! in the same order as the TypeScript implementation.

use crate::asset_types::{UiAsset, UiRole};
use crate::common::{UaaError, UaaErrorCode, UaaIssue};
use crate::validate_asset::{
    J, at, fail, from_value, js_string_value, js_stringify, key, parse_json, to_value,
};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

const FORMAT: &str = "uaa.ui-doc";
const MAX_WIDGETS: usize = 512;
const MAX_DEPTH: usize = 16;
const TOP_KEYS: &[&str] = &[
    "format", "version", "id", "design", "assets", "start", "values", "screens",
];
const MAX_VERSION: f64 = 4.0;
const FITS: &[&str] = &["cover", "contain", "stretch"];
const MAX_VALUES: usize = 256;
const BIND_KEYS: &[&str] = &[
    "value",
    "max",
    "scope",
    "format",
    "hiddenWhenZero",
    "visibleWhen",
    "opacity",
    "lowBelow",
    "lowFill",
    "lit",
    "timed",
    "transform",
];
const COND_KEYS: &[&str] = &["value", "scope", "of", "equals", "min", "max"];
const TEXT_TYPES: &[&str] = &["label", "button", "badge", "panel"];
const SCREEN_KEYS: &[&str] = &["id", "initialFocus", "enter", "exit", "widgets"];
const RECT_KEYS: &[&str] = &["anchorMin", "anchorMax", "offsetMin", "offsetMax", "pivot"];
const RECT_REQUIRED: &[&str] = &["anchorMin", "anchorMax", "offsetMin", "offsetMax"];
const BASE_KEYS: &[&str] = &[
    "id",
    "type",
    "rect",
    "portrait",
    "landscape",
    "visible",
    "safeArea",
    "anim",
    "nav",
    "bind",
    "children",
];
const WIDGET_TYPES: &[&str] = &[
    "button", "panel", "badge", "icon", "label", "progress", "list", "group", "image", "toggle", "stepper", "slider",
    "keycapture",
];
/// The version 4 option widgets: focusable like a button, the value lives in the host.
const OPTION_TYPES: &[&str] = &["toggle", "stepper", "slider", "keycapture"];
/// Widgets whose `bind.value` is the value they show (no other bind key needed).
const VALUE_TYPES: &[&str] = &["progress", "toggle", "stepper", "slider"];
const ANIM_KEYS: &[&str] = &["kind", "duration", "delay", "from"];
const ANIM_KINDS: &[&str] = &["pop", "bounce", "slide", "fade"];
const ANIM_FROM: &[&str] = &["left", "right", "top", "bottom"];
const WIDGET_ANIMS: &[&str] = &["enter", "exit", "focus", "press"];
const NAV_DIRS: &[&str] = &["up", "down", "left", "right"];
const ALIGNS: &[&str] = &["left", "center", "right"];
const DIRECTIONS: &[&str] = &["vertical", "horizontal"];

fn type_keys(t: &str) -> &'static [&'static str] {
    match t {
        "button" => &["asset", "text", "action", "disabled", "uppercase"],
        "panel" => &["asset", "clip"],
        "badge" => &["asset", "text", "uppercase"],
        "icon" => &["asset"],
        "label" => &[
            "text", "font", "size", "color", "align", "outline", "shadow", "tracking", "uppercase",
        ],
        "progress" => &["track", "fill", "value"],
        "list" => &["direction", "spacing", "itemSize", "columns", "wrap", "clip"],
        "group" => &["clip"],
        "image" => &["file", "fit", "anchor", "tint", "opacity"],
        "toggle" => &["asset", "text", "onText", "offText", "action", "disabled", "uppercase"],
        "stepper" => &["asset", "options", "wrap", "action", "disabled", "uppercase"],
        "slider" => &["asset", "track", "fill", "min", "max", "step", "action", "disabled"],
        "keycapture" => &["asset", "text", "captureText", "action", "disabled", "uppercase"],
        _ => &[],
    }
}

fn role_str(r: UiRole) -> &'static str {
    match r {
        UiRole::Button => "button",
        UiRole::Panel => "panel",
        UiRole::Badge => "badge",
        UiRole::Icon => "icon",
        UiRole::Logo => "logo",
        UiRole::Bar => "bar",
    }
}

fn re_value_name(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || !b[0].is_ascii_lowercase() {
        return false;
    }
    b[1..].iter().all(|c| {
        c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_' || *c == b'.' || *c == b'-'
    })
}
fn re_scope(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || !b[0].is_ascii_lowercase() {
        return false;
    }
    b[1..]
        .iter()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_' || *c == b'-')
}
fn re_widget_id(s: &str) -> bool {
    re_scope(s)
}
fn re_format_token(s: &str) -> bool {
    if let Some(rest) = s.strip_prefix("value:") {
        return rest.len() == 1 && ((b'0'..=b'6').contains(&rest.as_bytes()[0]) || rest == "m");
    }
    if let Some(rest) = s.strip_prefix("max:") {
        return rest.len() == 1 && ((b'0'..=b'6').contains(&rest.as_bytes()[0]) || rest == "m");
    }
    false
}
fn format_tokens(s: &str) -> Vec<&str> {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'{'
            && let Some(end) = b[i + 1..].iter().position(|c| *c == b'}')
        {
            let start = i + 1;
            let e = start + end;
            out.push(&s[start..e]);
            i = e + 1;
            continue;
        }
        i += 1;
    }
    out
}

#[derive(Clone, Copy, Default)]
struct NumRange {
    min: Option<f64>,
    max: Option<f64>,
    gt: Option<f64>,
    int: bool,
}

struct AssetUse<'a> {
    id: String,
    path: String,
    roles: Option<Vec<&'static str>>,
    slots: Option<&'a J>,
    slots_path: String,
}

struct NameUse {
    name: String,
    path: String,
}

struct ScreenInfo<'a> {
    widgets: HashMap<String, &'a J>,
    navs: Vec<(String, String)>,
    count: usize,
}

struct Checker<'a> {
    issues: Vec<UaaIssue>,
    listed: HashSet<String>,
    uses: Vec<AssetUse<'a>>,
    names: Vec<NameUse>,
    version_is_2: bool,
    version: Option<f64>,
    assets: Option<&'a HashMap<String, UiAsset>>,
}

impl<'a> Checker<'a> {
    fn new(assets: Option<&'a HashMap<String, UiAsset>>) -> Self {
        Self {
            issues: Vec::new(),
            listed: HashSet::new(),
            uses: Vec::new(),
            names: Vec::new(),
            version_is_2: false,
            version: None,
            assets,
        }
    }
    fn add(&mut self, code: UaaErrorCode, path: impl Into<String>, message: impl Into<String>) {
        self.issues.push(UaaIssue {
            code,
            path: path.into(),
            message: message.into(),
        });
    }
    fn schema(&mut self, path: impl Into<String>, message: impl Into<String>) {
        self.add(UaaErrorCode::UiDocSchema, path, message);
    }
    fn reff(&mut self, path: impl Into<String>, message: impl Into<String>) {
        self.add(UaaErrorCode::UiDocRef, path, message);
    }

    fn fields<F>(&mut self, v: Option<&'a J>, path: &str, keys: &[&str], body: F) -> bool
    where
        F: FnOnce(&mut Self, &'a J),
    {
        match v {
            Some(o) if o.is_obj() => {
                body(self, o);
                self.unknown_keys(o, path, keys);
                true
            }
            _ => {
                let msg = if v.is_none() {
                    format!("{path} is missing")
                } else {
                    format!("{path} must be an object")
                };
                self.schema(path, msg);
                false
            }
        }
    }

    fn unknown_keys(&mut self, o: &J, path: &str, keys: &[&str]) {
        for k in o.keys() {
            if !keys.contains(&k) {
                let p = key(path, k);
                self.schema(&p, format!("{p} is not a known key"));
            }
        }
    }

    fn num(&mut self, v: Option<&J>, path: &str, r: NumRange) -> bool {
        let mut bad = String::new();
        match v {
            None => bad = "is missing".to_string(),
            Some(x) => match x.as_num() {
                None => bad = "must be a number".to_string(),
                Some(n) => {
                    if !n.is_finite() {
                        bad = "must be a finite number".to_string();
                    } else if r.int && n.trunc() != n {
                        bad = "must be an integer".to_string();
                    } else if r.gt.is_some() && !(n > r.gt.unwrap()) {
                        bad = format!(
                            "must be greater than {}",
                            crate::validate_asset::js_number_to_string(r.gt.unwrap())
                        );
                    } else if r.min.is_some() && n < r.min.unwrap() {
                        bad = format!(
                            "must be at least {}",
                            crate::validate_asset::js_number_to_string(r.min.unwrap())
                        );
                    } else if r.max.is_some() && n > r.max.unwrap() {
                        bad = format!(
                            "must be at most {}",
                            crate::validate_asset::js_number_to_string(r.max.unwrap())
                        );
                    }
                }
            },
        }
        if !bad.is_empty() {
            self.schema(path, format!("{path} {bad}"));
        }
        bad.is_empty()
    }

    fn strv(
        &mut self,
        v: Option<&J>,
        path: &str,
        re: Option<fn(&str) -> bool>,
        what: &str,
    ) -> bool {
        match v {
            None => {
                self.schema(path, format!("{path} is missing"));
                false
            }
            Some(x) => match x.as_str() {
                None => {
                    self.schema(path, format!("{path} must be a string"));
                    false
                }
                Some(s) => {
                    if let Some(re) = re
                        && !re(s)
                    {
                        self.schema(path, format!("{path} must be {what}"));
                        return false;
                    }
                    true
                }
            },
        }
    }
    fn strp(&mut self, v: Option<&J>, path: &str) -> bool {
        self.strv(v, path, None, "a valid value")
    }
    fn non_empty(&mut self, v: Option<&J>, path: &str) -> bool {
        if !self.strp(v, path) {
            return false;
        }
        if !v.unwrap().as_str().unwrap().is_empty() {
            return true;
        }
        self.schema(path, format!("{path} must not be empty"));
        false
    }
    fn one_of(&mut self, v: Option<&J>, path: &str, list: &[&str]) -> bool {
        if let Some(x) = v
            && let Some(s) = x.as_str()
            && list.contains(&s)
        {
            return true;
        }
        let msg = if v.is_none() {
            format!("{path} is missing")
        } else {
            format!("{path} must be one of {}", list.join(", "))
        };
        self.schema(path, msg);
        false
    }
    fn boolv(&mut self, v: Option<&J>, path: &str) -> bool {
        if matches!(v, Some(J::Bool(_))) {
            return true;
        }
        self.schema(path, format!("{path} must be true or false"));
        false
    }
    fn color(&mut self, v: Option<&J>, path: &str) -> bool {
        self.strv(
            v,
            path,
            Some(crate::validate_asset::re_color),
            "a colour like #rrggbb",
        )
    }

    fn vec2(&mut self, v: Option<&J>, path: &str, r: NumRange) -> bool {
        let Some(a) = v.and_then(J::arr) else {
            let msg = if v.is_none() {
                format!("{path} is missing")
            } else {
                format!("{path} must be a list of 2 numbers")
            };
            self.schema(path, msg);
            return false;
        };
        if a.len() != 2 {
            self.schema(path, format!("{path} must be a list of 2 numbers"));
            return false;
        }
        let mut ok = true;
        for (i, x) in a.iter().enumerate() {
            ok = self.num(Some(x), &at(path, i), r) && ok;
        }
        ok
    }
    fn array(&mut self, v: Option<&J>, path: &str) -> bool {
        if v.map(J::is_arr).unwrap_or(false) {
            return true;
        }
        let msg = if v.is_none() {
            format!("{path} is missing")
        } else {
            format!("{path} must be a list")
        };
        self.schema(path, msg);
        false
    }

    fn rect(&mut self, v: Option<&'a J>, path: &str) {
        self.fields(v, path, RECT_KEYS, |c, o| {
            for k in RECT_REQUIRED {
                c.vec2(o.get(k), &key(path, k), NumRange::default());
            }
            if o.get("pivot").is_some() {
                c.vec2(o.get("pivot"), &key(path, "pivot"), NumRange::default());
            }
        });
    }
    fn partial_rect(&mut self, v: Option<&'a J>, path: &str) {
        self.fields(v, path, RECT_KEYS, |c, o| {
            for k in RECT_KEYS {
                if o.get(k).is_some() {
                    c.vec2(o.get(k), &key(path, k), NumRange::default());
                }
            }
        });
    }
    fn anim(&mut self, v: Option<&'a J>, path: &str) {
        self.fields(v, path, ANIM_KEYS, |c, o| {
            c.one_of(o.get("kind"), &key(path, "kind"), ANIM_KINDS);
            if o.get("duration").is_some() {
                c.num(
                    o.get("duration"),
                    &key(path, "duration"),
                    NumRange {
                        min: Some(0.0),
                        ..NumRange::default()
                    },
                );
            }
            if o.get("delay").is_some() {
                c.num(
                    o.get("delay"),
                    &key(path, "delay"),
                    NumRange {
                        min: Some(0.0),
                        ..NumRange::default()
                    },
                );
            }
            if o.get("from").is_some() {
                c.one_of(o.get("from"), &key(path, "from"), ANIM_FROM);
            }
        });
    }

    fn asset(
        &mut self,
        v: Option<&'a J>,
        path: &str,
        roles: Option<Vec<&'static str>>,
        slots: Option<&'a J>,
        slots_path: &str,
    ) {
        if !self.strv(
            v,
            path,
            Some(crate::validate_asset::re_ui_id),
            "a UI id like button.inflatable",
        ) {
            return;
        }
        self.uses.push(AssetUse {
            id: v.unwrap().as_str().unwrap().to_string(),
            path: path.to_string(),
            roles,
            slots: slots.filter(|s| s.is_obj()),
            slots_path: slots_path.to_string(),
        });
    }

    fn slot_text(&mut self, v: Option<&'a J>, path: &str) {
        let Some(v) = v else { return };
        if !v.is_obj() {
            self.schema(path, format!("{path} must be an object of slot id to text"));
            return;
        }
        for (k, s) in v.entries() {
            self.strp(Some(s), &key(path, k));
        }
    }

    fn type_fields(&mut self, o: &'a J, t: &str, path: &str) {
        let k = |name: &str| key(path, name);
        if o.get("clip").is_some() && matches!(t, "group" | "list" | "panel") {
            self.boolv(o.get("clip"), &k("clip"));
        }
        if OPTION_TYPES.contains(&t) {
            self.option_fields(o, t, path);
            return;
        }
        match t {
            "button" => {
                self.slot_text(o.get("text"), &k("text"));
                self.asset(
                    o.get("asset"),
                    &k("asset"),
                    Some(vec!["button", "badge"]),
                    o.get("text"),
                    &k("text"),
                );
                self.non_empty(o.get("action"), &k("action"));
                if o.get("disabled").is_some() {
                    self.boolv(o.get("disabled"), &k("disabled"));
                }
                if o.get("uppercase").is_some() {
                    self.boolv(o.get("uppercase"), &k("uppercase"));
                }
            }
            "badge" => {
                self.slot_text(o.get("text"), &k("text"));
                self.asset(o.get("asset"), &k("asset"), None, o.get("text"), &k("text"));
                if o.get("uppercase").is_some() {
                    self.boolv(o.get("uppercase"), &k("uppercase"));
                }
            }
            "panel" | "icon" => {
                self.asset(o.get("asset"), &k("asset"), None, None, "");
            }
            "label" => {
                self.strp(o.get("text"), &k("text"));
                let fp = k("font");
                self.fields(o.get("font"), &fp, &["family", "weight"], |c, f| {
                    c.non_empty(f.get("family"), &key(&fp, "family"));
                    c.num(
                        f.get("weight"),
                        &key(&fp, "weight"),
                        NumRange {
                            int: true,
                            min: Some(100.0),
                            max: Some(900.0),
                            ..NumRange::default()
                        },
                    );
                });
                self.num(
                    o.get("size"),
                    &k("size"),
                    NumRange {
                        gt: Some(0.0),
                        ..NumRange::default()
                    },
                );
                self.color(o.get("color"), &k("color"));
                if o.get("tracking").is_some() {
                    self.num(o.get("tracking"), &k("tracking"), NumRange::default());
                }
                if o.get("uppercase").is_some() {
                    self.boolv(o.get("uppercase"), &k("uppercase"));
                }
                self.one_of(o.get("align"), &k("align"), ALIGNS);
                if o.get("outline").is_some() {
                    let op = k("outline");
                    self.fields(o.get("outline"), &op, &["width", "color"], |c, l| {
                        c.num(
                            l.get("width"),
                            &key(&op, "width"),
                            NumRange {
                                gt: Some(0.0),
                                ..NumRange::default()
                            },
                        );
                        c.color(l.get("color"), &key(&op, "color"));
                    });
                }
                if o.get("shadow").is_some() {
                    let p = k("shadow");
                    self.fields(
                        o.get("shadow"),
                        &p,
                        &["offset", "blur", "color", "opacity"],
                        |c, s| {
                            c.vec2(s.get("offset"), &key(&p, "offset"), NumRange::default());
                            c.num(
                                s.get("blur"),
                                &key(&p, "blur"),
                                NumRange {
                                    min: Some(0.0),
                                    ..NumRange::default()
                                },
                            );
                            c.color(s.get("color"), &key(&p, "color"));
                            c.num(
                                s.get("opacity"),
                                &key(&p, "opacity"),
                                NumRange {
                                    min: Some(0.0),
                                    max: Some(1.0),
                                    ..NumRange::default()
                                },
                            );
                        },
                    );
                }
            }
            "image" => {
                if !matches!(self.version, Some(n) if n == 3.0 || n == 4.0) {
                    self.schema(path, format!("{path}: an image widget needs \"version\": 3"));
                }
                self.non_empty(o.get("file"), &k("file"));
                if o.get("fit").is_some() {
                    self.one_of(o.get("fit"), &k("fit"), FITS);
                }
                if o.get("anchor").is_some() {
                    self.vec2(o.get("anchor"), &k("anchor"), NumRange { min: Some(0.0), max: Some(1.0), ..NumRange::default() });
                }
                if o.get("tint").is_some() {
                    self.color(o.get("tint"), &k("tint"));
                }
                if o.get("opacity").is_some() {
                    self.num(o.get("opacity"), &k("opacity"), NumRange { min: Some(0.0), max: Some(1.0), ..NumRange::default() });
                }
            }
            "progress" => {
                if o.get("track").is_some() {
                    self.asset(o.get("track"), &k("track"), None, None, "");
                }
                self.asset(o.get("fill"), &k("fill"), Some(vec!["bar"]), None, "");
                self.num(
                    o.get("value"),
                    &k("value"),
                    NumRange {
                        min: Some(0.0),
                        max: Some(1.0),
                        ..NumRange::default()
                    },
                );
            }
            "list" => {
                self.one_of(o.get("direction"), &k("direction"), DIRECTIONS);
                self.num(
                    o.get("spacing"),
                    &k("spacing"),
                    NumRange {
                        min: Some(0.0),
                        ..NumRange::default()
                    },
                );
                self.vec2(
                    o.get("itemSize"),
                    &k("itemSize"),
                    NumRange {
                        min: Some(0.0),
                        ..NumRange::default()
                    },
                );
                if o.get("columns").is_some() {
                    self.num(
                        o.get("columns"),
                        &k("columns"),
                        NumRange {
                            int: true,
                            min: Some(1.0),
                            ..NumRange::default()
                        },
                    );
                }
                if o.get("wrap").is_some() {
                    self.boolv(o.get("wrap"), &k("wrap"));
                }
            }
            _ => {}
        }
    }

    /// The fields of a version 4 option widget (toggle, stepper, slider, keycapture), in the uaa order.
    fn option_fields(&mut self, o: &'a J, t: &str, path: &str) {
        let k = |name: &str| key(path, name);
        if !matches!(self.version, Some(n) if n == 4.0) {
            self.schema(path, format!("{path}: a {t} widget needs \"version\": 4"));
        }
        match t {
            "toggle" => {
                self.slot_text(o.get("text"), &k("text"));
                self.asset(o.get("asset"), &k("asset"), Some(vec!["button", "badge"]), o.get("text"), &k("text"));
                self.strp(o.get("onText"), &k("onText"));
                self.strp(o.get("offText"), &k("offText"));
            }
            "stepper" => {
                self.asset(o.get("asset"), &k("asset"), Some(vec!["button", "badge"]), None, "");
                let op = k("options");
                if self.array(o.get("options"), &op) {
                    let list = o.get("options").unwrap().arr().unwrap();
                    if list.is_empty() {
                        self.schema(&op, format!("{op} must hold at least one option"));
                    }
                    for (i, opt) in list.iter().enumerate() {
                        let p = at(&op, i);
                        self.fields(Some(opt), &p, &["label", "value"], |c, x| {
                            c.strp(x.get("label"), &key(&p, "label"));
                            if x.get("value").is_some() {
                                c.num(x.get("value"), &key(&p, "value"), NumRange::default());
                            }
                        });
                    }
                }
                if o.get("wrap").is_some() {
                    self.boolv(o.get("wrap"), &k("wrap"));
                }
            }
            "slider" => {
                if o.get("asset").is_some() {
                    self.asset(o.get("asset"), &k("asset"), None, None, "");
                }
                if o.get("track").is_some() {
                    self.asset(o.get("track"), &k("track"), None, None, "");
                }
                self.asset(o.get("fill"), &k("fill"), Some(vec!["bar"]), None, "");
                let ok_min = self.num(o.get("min"), &k("min"), NumRange::default());
                let ok_max = self.num(o.get("max"), &k("max"), NumRange::default());
                if ok_min && ok_max {
                    let (lo, hi) = (o.get("min").and_then(J::as_num).unwrap(), o.get("max").and_then(J::as_num).unwrap());
                    if !(hi > lo) {
                        self.schema(k("max"), format!("{} must be greater than min", k("max")));
                    }
                }
                self.num(o.get("step"), &k("step"), NumRange { gt: Some(0.0), ..NumRange::default() });
            }
            _ => {
                self.slot_text(o.get("text"), &k("text"));
                self.asset(o.get("asset"), &k("asset"), Some(vec!["button", "badge"]), o.get("text"), &k("text"));
                self.strp(o.get("captureText"), &k("captureText"));
            }
        }
        self.non_empty(o.get("action"), &k("action"));
        if o.get("disabled").is_some() {
            self.boolv(o.get("disabled"), &k("disabled"));
        }
        if o.get("uppercase").is_some() && t != "slider" {
            self.boolv(o.get("uppercase"), &k("uppercase"));
        }
    }

    fn value_name(&mut self, v: Option<&J>, path: &str) {
        if self.strv(v, path, Some(re_value_name), "a value name like player.hp") {
            self.names.push(NameUse {
                name: v.unwrap().as_str().unwrap().to_string(),
                path: path.to_string(),
            });
        }
    }

    fn condition(&mut self, v: Option<&'a J>, path: &str) {
        self.fields(v, path, COND_KEYS, |c, o| {
            c.value_name(o.get("value"), &key(path, "value"));
            if o.get("of").is_some() {
                c.value_name(o.get("of"), &key(path, "of"));
            }
            if o.get("scope").is_some() {
                c.strv(
                    o.get("scope"),
                    &key(path, "scope"),
                    Some(re_scope),
                    "a scope name like player",
                );
            }
            let mut tests = 0;
            for k in ["equals", "min", "max"] {
                if o.get(k).is_some() {
                    tests += 1;
                    c.num(o.get(k), &key(path, k), NumRange::default());
                }
            }
            if tests == 0 {
                c.schema(
                    path,
                    format!("{path} needs at least one of equals, min or max"),
                );
            }
        });
    }

    fn only(&mut self, o: &J, k: &str, types: &[&str], typev: Option<&J>, p: &str) -> bool {
        if o.get(k).is_none() {
            return false;
        }
        if let Some(t) = typev.and_then(J::as_str)
            && !types.contains(&t)
        {
            let pp = key(p, k);
            self.schema(
                &pp,
                format!("{pp} applies only to {} widgets, not {t}", types.join(", ")),
            );
            return false;
        }
        true
    }

    fn bind(&mut self, w: &'a J, path: &str) {
        let p = key(path, "bind");
        if !self.version_is_2 {
            self.schema(&p, format!("{p} needs \"version\": 2"));
        }
        let typev = w.get("type");
        self.fields(w.get("bind"), &p, BIND_KEYS, |c, b| {
            if b.get("value").is_some() {
                c.value_name(b.get("value"), &key(&p, "value"));
            }
            if b.get("max").is_some() {
                c.value_name(b.get("max"), &key(&p, "max"));
                if b.get("value").is_none() {
                    c.schema(key(&p, "max"), format!("{} needs a value", key(&p, "max")));
                }
            }
            if b.get("scope").is_some() {
                c.strv(b.get("scope"), &key(&p, "scope"), Some(re_scope), "a scope name like player");
            }
            if c.only(b, "format", TEXT_TYPES, typev, &p) && c.strp(b.get("format"), &key(&p, "format")) {
                let fp = key(&p, "format");
                let s = b.get("format").unwrap().as_str().unwrap();
                for tok in format_tokens(s) {
                    if !re_format_token(tok) {
                        c.schema(
                            &fp,
                            format!("{fp}: \"{{{tok}}}\" is not {{value:N}} or {{max:N}} (N = 0 to 6)"),
                        );
                    } else if tok.starts_with("max") && b.get("max").is_none() {
                        c.schema(&fp, format!("{fp}: {{max:N}} needs bind.max"));
                    } else if tok.starts_with("value") && b.get("value").is_none() {
                        c.schema(&fp, format!("{fp}: {{value:N}} needs bind.value"));
                    }
                }
            }
            if b.get("hiddenWhenZero").is_some() {
                if !matches!(b.get("hiddenWhenZero"), Some(J::Bool(true))) {
                    c.schema(
                        key(&p, "hiddenWhenZero"),
                        format!("{} must be true when present", key(&p, "hiddenWhenZero")),
                    );
                }
                if b.get("value").is_none() {
                    c.schema(key(&p, "hiddenWhenZero"), format!("{} needs a value", key(&p, "hiddenWhenZero")));
                }
            }
            if b.get("visibleWhen").is_some() {
                c.condition(b.get("visibleWhen"), &key(&p, "visibleWhen"));
            }
            if b.get("opacity").is_some() {
                let op = key(&p, "opacity");
                c.fields(b.get("opacity"), &op, &["scale"], |c, o| {
                    c.num(o.get("scale"), &key(&op, "scale"), NumRange { min: Some(0.0), ..NumRange::default() });
                });
                if b.get("value").is_none() {
                    c.schema(&op, format!("{op} needs a value"));
                }
            }
            if c.only(b, "lowBelow", &["progress"], typev, &p) {
                c.num(
                    b.get("lowBelow"),
                    &key(&p, "lowBelow"),
                    NumRange { min: Some(0.0), max: Some(1.0), ..NumRange::default() },
                );
            }
            if c.only(b, "lowFill", &["progress"], typev, &p) {
                c.asset(b.get("lowFill"), &key(&p, "lowFill"), Some(vec!["bar"]), None, "");
            }
            if b.get("lowBelow").is_some() != b.get("lowFill").is_some() {
                let k = if b.get("lowBelow").is_none() { "lowBelow" } else { "lowFill" };
                c.schema(key(&p, k), format!("{p}: lowBelow and lowFill go together"));
            }
            if c.only(b, "lit", &["group", "list"], typev, &p) {
                if !matches!(b.get("lit"), Some(J::Bool(true))) {
                    c.schema(key(&p, "lit"), format!("{} must be true when present", key(&p, "lit")));
                }
                if b.get("value").is_none() {
                    c.schema(key(&p, "lit"), format!("{} needs a value", key(&p, "lit")));
                }
            }
            if b.get("timed").is_some() {
                let tp = key(&p, "timed");
                c.fields(b.get("timed"), &tp, &["holdMs", "fadeMs"], |c, t| {
                    c.num(t.get("holdMs"), &key(&tp, "holdMs"), NumRange { min: Some(0.0), ..NumRange::default() });
                    c.num(t.get("fadeMs"), &key(&tp, "fadeMs"), NumRange { min: Some(0.0), ..NumRange::default() });
                });
                if b.get("value").is_none() {
                    c.schema(&tp, format!("{tp} needs a value"));
                }
            }
            if b.get("transform").is_some() {
                let tp = key(&p, "transform");
                c.fields(b.get("transform"), &tp, &["scaleBase", "scalePer", "offset", "place"], |c, t| {
                    if t.get("scaleBase").is_some() {
                        c.num(t.get("scaleBase"), &key(&tp, "scaleBase"), NumRange { min: Some(0.0), ..NumRange::default() });
                    }
                    if t.get("scalePer").is_some() {
                        c.num(t.get("scalePer"), &key(&tp, "scalePer"), NumRange::default());
                    }
                    if t.get("offset").is_some() {
                        c.vec2(t.get("offset"), &key(&tp, "offset"), NumRange::default());
                    }
                    if t.get("place").is_some() {
                        if !matches!(t.get("place"), Some(J::Bool(true))) {
                            c.schema(key(&tp, "place"), format!("{} must be true when present", key(&tp, "place")));
                        }
                        if b.get("max").is_none() {
                            c.schema(key(&tp, "place"), format!("{} needs bind.max (the vertical fraction)", key(&tp, "place")));
                        }
                    }
                });
                if b.get("value").is_none() {
                    c.schema(&tp, format!("{tp} needs a value"));
                }
            }
            if b.get("value").is_none() && b.get("visibleWhen").is_none() {
                c.schema(&p, format!("{p} needs a value or a visibleWhen"));
            }
            let type_is_progress = typev.and_then(J::as_str).is_some_and(|t| VALUE_TYPES.contains(&t));
            if b.get("value").is_some()
                && b.get("format").is_none()
                && b.get("hiddenWhenZero").is_none()
                && b.get("visibleWhen").is_none()
                && b.get("opacity").is_none()
                && b.get("lit").is_none()
                && b.get("timed").is_none()
                && b.get("transform").is_none()
                && !type_is_progress
            {
                c.schema(
                    &p,
                    format!("{p} has a value but nothing it drives (format, hiddenWhenZero, opacity, lit or timed)"),
                );
            }
        });
    }

    fn widget(&mut self, v: Option<&'a J>, path: &str, depth: usize, info: &mut ScreenInfo<'a>) {
        let Some(v) = v else {
            self.schema(path, format!("{path} must be an object"));
            return;
        };
        if !v.is_obj() {
            self.schema(path, format!("{path} must be an object"));
            return;
        }
        info.count += 1;
        if depth > MAX_DEPTH {
            self.schema(
                path,
                format!("{path} is nested {depth} deep, more than the limit of {MAX_DEPTH}"),
            );
            return;
        }
        if self.strv(
            v.get("id"),
            &key(path, "id"),
            Some(re_widget_id),
            "a lowercase id like play_button",
        ) {
            let id = v.get("id").unwrap().as_str().unwrap();
            if info.widgets.contains_key(id) {
                let pp = key(path, "id");
                self.schema(
                    &pp,
                    format!("{pp}: the widget id \"{id}\" is used twice in this screen"),
                );
            } else {
                info.widgets.insert(id.to_string(), v);
            }
        }
        let known = self.one_of(v.get("type"), &key(path, "type"), WIDGET_TYPES);
        self.rect(v.get("rect"), &key(path, "rect"));
        if v.get("portrait").is_some() {
            self.partial_rect(v.get("portrait"), &key(path, "portrait"));
        }
        if v.get("landscape").is_some() {
            self.partial_rect(v.get("landscape"), &key(path, "landscape"));
        }
        if v.get("visible").is_some() {
            self.boolv(v.get("visible"), &key(path, "visible"));
        }
        if v.get("safeArea").is_some()
            && self.boolv(v.get("safeArea"), &key(path, "safeArea"))
            && depth > 1
        {
            self.schema(
                key(path, "safeArea"),
                format!(
                    "{} is only allowed on top-level widgets",
                    key(path, "safeArea")
                ),
            );
        }
        if v.get("anim").is_some() {
            let ap = key(path, "anim");
            self.fields(v.get("anim"), &ap, WIDGET_ANIMS, |c, a| {
                for k in WIDGET_ANIMS {
                    if a.get(k).is_some() {
                        c.anim(a.get(k), &key(&ap, k));
                    }
                }
            });
        }
        if v.get("nav").is_some() {
            let np = key(path, "nav");
            self.fields(v.get("nav"), &np, NAV_DIRS, |c, n| {
                for d in NAV_DIRS {
                    let p = key(&np, d);
                    if n.get(d).is_some() && c.strp(n.get(d), &p) {
                        info.navs
                            .push((n.get(d).unwrap().as_str().unwrap().to_string(), p));
                    }
                }
            });
        }
        if v.get("bind").is_some() {
            self.bind(v, path);
        }
        if known {
            self.type_fields(v, v.get("type").unwrap().as_str().unwrap(), path);
        }
        if v.get("children").is_some() {
            let cp = key(path, "children");
            if self.array(v.get("children"), &cp) {
                let children = v.get("children").unwrap().arr().unwrap();
                for (i, w) in children.iter().enumerate() {
                    self.widget(Some(w), &at(&cp, i), depth + 1, info);
                }
            }
        }
        if known {
            let t = v.get("type").unwrap().as_str().unwrap();
            let mut keys: Vec<&str> = BASE_KEYS.to_vec();
            keys.extend_from_slice(type_keys(t));
            self.unknown_keys(v, path, &keys);
        }
    }

    fn screen(&mut self, v: Option<&'a J>, path: &str) {
        self.fields(v, path, SCREEN_KEYS, |c, o| {
            c.non_empty(o.get("id"), &key(path, "id"));
            if o.get("initialFocus").is_some() {
                c.strp(o.get("initialFocus"), &key(path, "initialFocus"));
            }
            if o.get("enter").is_some() {
                c.anim(o.get("enter"), &key(path, "enter"));
            }
            if o.get("exit").is_some() {
                c.anim(o.get("exit"), &key(path, "exit"));
            }
            let mut info = ScreenInfo {
                widgets: HashMap::new(),
                navs: Vec::new(),
                count: 0,
            };
            let wp = key(path, "widgets");
            if c.array(o.get("widgets"), &wp) {
                let widgets = o.get("widgets").unwrap().arr().unwrap();
                for (i, w) in widgets.iter().enumerate() {
                    c.widget(Some(w), &at(&wp, i), 1, &mut info);
                }
            }
            if info.count > MAX_WIDGETS {
                c.schema(
                    &wp,
                    format!(
                        "{wp} holds {} widgets, more than the limit of {MAX_WIDGETS} per screen",
                        info.count
                    ),
                );
            }
            for (target, p) in &info.navs {
                if !info.widgets.contains_key(target) {
                    c.reff(p, format!("{p}: no widget \"{target}\" in this screen"));
                }
            }
            if let Some(id) = o.get("initialFocus").and_then(J::as_str) {
                c.initial_focus(id, &info, &key(path, "initialFocus"));
            }
        });
    }

    fn initial_focus(&mut self, id: &str, info: &ScreenInfo<'a>, path: &str) {
        let Some(w) = info.widgets.get(id) else {
            self.reff(path, format!("{path}: no widget \"{id}\" in this screen"));
            return;
        };
        let t = w.get("type");
        let ts = t.and_then(J::as_str);
        let is_button = ts == Some("button") || ts.is_some_and(|s| OPTION_TYPES.contains(&s));
        let disabled = matches!(w.get("disabled"), Some(J::Bool(true)));
        if is_button && disabled {
            self.reff(path, format!("{path}: the {} \"{id}\" is disabled", ts.unwrap_or("")));
        } else if ts != Some("button") && ts != Some("badge") && !ts.is_some_and(|s| OPTION_TYPES.contains(&s))
        {
            self.reff(
                path,
                format!(
                    "{path}: \"{id}\" is a {}, not a button or a badge",
                    js_string_value(t)
                ),
            );
        }
    }

    fn asset_refs(&mut self) {
        let uses = std::mem::take(&mut self.uses);
        for u in uses {
            if !self.listed.contains(&u.id) {
                self.reff(
                    &u.path,
                    format!("{}: the asset \"{}\" is not listed in assets", u.path, u.id),
                );
                continue;
            }
            let Some(assets) = self.assets else { continue };
            let Some(a) = assets.get(&u.id) else {
                self.reff(
                    &u.path,
                    format!("{}: the asset \"{}\" is not loaded", u.path, u.id),
                );
                continue;
            };
            if let Some(roles) = &u.roles {
                let role = role_str(a.role);
                if !roles.contains(&role) {
                    self.reff(
                        &u.path,
                        format!(
                            "{}: the asset \"{}\" has role {role}, not {}",
                            u.path,
                            u.id,
                            roles.join(" or ")
                        ),
                    );
                }
            }
            if let Some(slots) = u.slots {
                let ids: HashSet<&str> = a.states[0]
                    .text_slots
                    .iter()
                    .map(|s| s.id.as_str())
                    .collect();
                for k in slots.keys() {
                    if !ids.contains(k) {
                        let p = key(&u.slots_path, k);
                        self.reff(
                            &p,
                            format!("{p}: \"{k}\" is not a text slot of the asset \"{}\"", u.id),
                        );
                    }
                }
            }
        }
    }
}

pub(crate) fn validate_doc_ordered(
    json: &J,
    assets: Option<&HashMap<String, UiAsset>>,
) -> Vec<UaaIssue> {
    let mut c = Checker::new(assets);
    if !json.is_obj() {
        c.schema("", "The UI document must be a JSON object");
        return c.issues;
    }
    let v = json;
    c.version = v.get("version").and_then(J::as_num);
    c.version_is_2 = matches!(v.get("version").and_then(J::as_num), Some(n) if n == 2.0 || n == 3.0 || n == 4.0);
    if !matches!(v.get("format"), Some(J::Str(s)) if s == FORMAT) {
        c.schema("format", format!("format must be \"{FORMAT}\""));
    }
    let version = v.get("version").and_then(J::as_num);
    if !(version == Some(1.0) || version == Some(2.0) || version == Some(3.0) || version == Some(MAX_VERSION)) {
        c.schema(
            "version",
            format!(
                "version must be 1, 2, 3 or 4, not {}",
                js_stringify(v.get("version"))
            ),
        );
    }
    c.non_empty(v.get("id"), "id");
    c.fields(
        v.get("design"),
        "design",
        &["portrait", "landscape"],
        |c, d| {
            c.vec2(
                d.get("portrait"),
                "design.portrait",
                NumRange {
                    gt: Some(0.0),
                    ..NumRange::default()
                },
            );
            c.vec2(
                d.get("landscape"),
                "design.landscape",
                NumRange {
                    gt: Some(0.0),
                    ..NumRange::default()
                },
            );
        },
    );
    if c.array(v.get("assets"), "assets") {
        let list = v.get("assets").unwrap().arr().unwrap();
        for (i, a) in list.iter().enumerate() {
            let p = at("assets", i);
            if !c.strv(
                Some(a),
                &p,
                Some(crate::validate_asset::re_ui_id),
                "a UI id like button.inflatable",
            ) {
                continue;
            }
            let id = a.as_str().unwrap();
            if c.listed.contains(id) {
                c.schema(&p, format!("{p}: the asset \"{id}\" is listed twice"));
            }
            c.listed.insert(id.to_string());
            if let Some(map) = c.assets
                && !map.contains_key(id)
            {
                c.reff(&p, format!("{p}: the asset \"{id}\" is not loaded"));
            }
        }
    }
    let mut value_names: HashSet<String> = HashSet::new();
    if v.get("values").is_some() {
        if !c.version_is_2 {
            c.schema("values", "values needs \"version\": 2");
        }
        if c.array(v.get("values"), "values") {
            let list = v.get("values").unwrap().arr().unwrap();
            if list.len() > MAX_VALUES {
                c.schema(
                    "values",
                    format!(
                        "values holds {} names, more than the limit of {MAX_VALUES}",
                        list.len()
                    ),
                );
            }
            for (i, n) in list.iter().enumerate() {
                let p = at("values", i);
                if !c.strv(
                    Some(n),
                    &p,
                    Some(re_value_name),
                    "a value name like player.hp",
                ) {
                    continue;
                }
                let s = n.as_str().unwrap();
                if value_names.contains(s) {
                    c.schema(&p, format!("{p}: the value \"{s}\" is listed twice"));
                }
                value_names.insert(s.to_string());
            }
        }
    }
    let mut screen_ids: HashSet<String> = HashSet::new();
    c.strp(v.get("start"), "start");
    if c.array(v.get("screens"), "screens") {
        let list = v.get("screens").unwrap().arr().unwrap();
        for (i, s) in list.iter().enumerate() {
            let p = at("screens", i);
            c.screen(Some(s), &p);
            if !s.is_obj() {
                continue;
            }
            let Some(id) = s.get("id").and_then(J::as_str) else {
                continue;
            };
            if screen_ids.contains(id) {
                let pp = key(&p, "id");
                c.schema(&pp, format!("{pp}: the screen id \"{id}\" is used twice"));
            }
            screen_ids.insert(id.to_string());
        }
    }
    if let Some(start) = v.get("start").and_then(J::as_str)
        && v.get("screens").map(J::is_arr).unwrap_or(false)
        && !screen_ids.contains(start)
    {
        c.schema(
            "start",
            format!("start must name a screen, and there is no screen \"{start}\""),
        );
    }
    c.asset_refs();
    let names = std::mem::take(&mut c.names);
    for n in names {
        if !value_names.contains(&n.name) {
            c.reff(
                &n.path,
                format!(
                    "{}: the value \"{}\" is not listed in values",
                    n.path, n.name
                ),
            );
        }
    }
    c.unknown_keys(v, "", TOP_KEYS);
    c.issues
}

/// Every issue of a UI document (`validateUiDoc`); with `assets`, also checks asset references.
pub fn validate_ui_doc(json: &Value, assets: Option<&HashMap<String, UiAsset>>) -> Vec<UaaIssue> {
    let node = from_value(json);
    validate_doc_ordered(&node, assets)
}

/// Parses JSON text preserving object-key order and validates it as a UI document.
pub fn validate_ui_doc_text(
    text: &str,
    assets: Option<&HashMap<String, UiAsset>>,
) -> Result<Vec<UaaIssue>, String> {
    let node = parse_json(text)?;
    Ok(validate_doc_ordered(&node, assets))
}

/// Validates a UI document against the loaded assets and throws a `UaaError` with every issue.
pub fn load_ui_doc(json: &Value, assets: &HashMap<String, UiAsset>) -> Result<Value, UaaError> {
    let node = from_value(json);
    let issues = validate_doc_ordered(&node, Some(assets));
    if !issues.is_empty() {
        return Err(fail(&issues));
    }
    Ok(json.clone())
}

/// Text variant of [`load_ui_doc`] that keeps the original object-key order for the issue list.
pub fn load_ui_doc_text(text: &str, assets: &HashMap<String, UiAsset>) -> Result<Value, UaaError> {
    let node = match parse_json(text) {
        Ok(n) => n,
        Err(e) => {
            let issues = [UaaIssue {
                code: UaaErrorCode::UiDocSchema,
                path: String::new(),
                message: format!("not valid JSON: {e}"),
            }];
            return Err(fail(&issues));
        }
    };
    let issues = validate_doc_ordered(&node, Some(assets));
    if !issues.is_empty() {
        return Err(fail(&issues));
    }
    to_value(&node).map_err(|e| UaaError::new(UaaErrorCode::UiDocSchema, "", e))
}
