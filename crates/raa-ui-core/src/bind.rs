//! Port of uaa `src/runtime/bind.ts`: the data bindings of a UI document (`bind`, version 2).
use crate::doc_types::{BindCondition, BindSpec, UiDoc, Widget, WidgetType};
use crate::fast_hash::FastMap;
use std::collections::HashMap;

/// The value names; a name's slot is its position.
#[derive(Debug, Clone, Copy)]
pub struct BindSource<'a> {
    pub names: &'a [String],
    /// `values[row * names.len() + slot]` is the value `names[slot]` of that row.
    pub values: &'a [f64],
    /// Row of each scope name; a scope not listed (and the unscoped default, key `"default"`)
    /// reads row 0.
    pub rows: Option<&'a HashMap<String, f64>>,
}

/// What a push changed: the layout must be redone (visibility) and/or the widget flags (disabled).
pub const BIND_RELAYOUT: u32 = 1;
pub const BIND_FLAGS: u32 = 2;

/// The runtime overrides of a widget (uaa `WidgetProps`), the subset the binder writes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WidgetProps {
    pub text: Option<String>,
    /// Text by slot id (uaa's `text` given as a record); the string `text` applies to the first slot.
    pub slot_text: Vec<(String, String)>,
    pub value: Option<f64>,
    pub disabled: Option<bool>,
    pub visible: Option<bool>,
    pub opacity: Option<f64>,
    pub fill: Option<String>,
    /// bind.transform: uniform scale about the pivot, a translation in dp and a 0..1 viewport fraction.
    pub scale: Option<f64>,
    pub offset: Option<[f64; 2]>,
    pub place: Option<[f64; 2]>,
}

#[derive(Debug, Clone)]
enum FormatPart {
    Literal(String),
    Value(u8),
    Max(u8),
}

#[derive(Debug, Clone)]
struct Cond {
    spec: BindCondition,
    slot: i32,
    of_slot: i32,
    base: f64,
}

#[derive(Debug, Clone)]
struct Entry {
    id: String,
    spec: BindSpec,
    kind: WidgetType,
    children: Vec<String>,
    parts: Option<Vec<FormatPart>>,
    /// Resolved slots (-1 = unknown name, reads 0) and the row base of the scope.
    v_slot: i32,
    m_slot: i32,
    base: f64,
    cond: Option<Cond>,
    /// Last inputs and outputs, so an unchanged push writes nothing.
    seen: bool,
    out_v: f64,
    out_m: f64,
    last_v: f64,
    last_m: f64,
    timed_start: f64,
    timed_on: bool,
    last_lit: f64,
    text_buf: String,
}

/// The binder of a document.
pub struct Binder {
    entries: Vec<Entry>,
    /// The names the document binds to (doc.values, in order).
    names: Vec<String>,
    props: FastMap<String, WidgetProps>,
    missing: Vec<String>,
    resolved: bool,
    /// A prop changed since the last [`Binder::take_changed`].
    changed: bool,
    last_names_ptr: usize,
    last_names_len: usize,
    /// The scope rows of the last resolve, by content: the host builds a new map at every push (wasm `uiCoreBind`), and a
    /// fresh map often reuses the freed one's address, so an address check missed a changed row (a shared row read row 0).
    last_rows: Vec<(String, f64)>,
}

fn rows_key(rows: Option<&HashMap<String, f64>>) -> Vec<(String, f64)> {
    let mut v: Vec<(String, f64)> = rows
        .map(|r| r.iter().map(|(k, v)| (k.clone(), *v)).collect())
        .unwrap_or_default();
    v.sort_by(|a, b| a.0.cmp(&b.0));
    v
}

fn rows_same(last: &[(String, f64)], rows: Option<&HashMap<String, f64>>) -> bool {
    match rows {
        None => last.is_empty(),
        Some(r) => r.len() == last.len() && last.iter().all(|(k, v)| r.get(k) == Some(v)),
    }
}

fn parse_format(format: &str) -> Vec<FormatPart> {
    let mut parts = Vec::new();
    let bytes = format.as_bytes();
    let mut at = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let rest = &format[i + 1..];
            if let Some(close) = rest.find('}') {
                let token = &rest[..close];
                let (which, prefix) = if token.starts_with("value:") {
                    (Some(b'v'), 6usize)
                } else if token.starts_with("max:") {
                    (Some(b'm'), 4usize)
                } else {
                    (None, 0usize)
                };
                if let Some(which) = which {
                    let digit = token.as_bytes()[prefix];
                    if token.len() == prefix + 1 && (digit.is_ascii_digit() || digit == b'm') {
                        if i > at {
                            parts.push(FormatPart::Literal(format[at..i].to_string()));
                        }
                        // `m` is the minutes:seconds form (decimals code 255).
                        let decimals = if digit == b'm' { 255 } else { digit - b'0' };
                        parts.push(if which == b'v' {
                            FormatPart::Value(decimals)
                        } else {
                            FormatPart::Max(decimals)
                        });
                        i += token.len() + 2;
                        at = i;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    if at < format.len() {
        parts.push(FormatPart::Literal(format[at..].to_string()));
    }
    parts
}

fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

/// Appends the JavaScript `Number.prototype.toFixed(f)` digits for a finite number.
fn push_fixed(out: &mut String, x: f64, f: u32) {
    if !x.is_finite() {
        if x.is_nan() {
            out.push_str("NaN");
        } else if x > 0.0 {
            out.push_str("Infinity");
        } else {
            out.push_str("-Infinity");
        }
        return;
    }
    let abs = x.abs();
    if abs >= 1e21 {
        out.push_str(&js_number_string(x));
        return;
    }
    let bits = abs.to_bits();
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (mant, exp) = if exp_bits == 0 {
        (frac as u128, -1074i32)
    } else {
        (((1u64 << 52) | frac) as u128, exp_bits - 1023 - 52)
    };
    let a = mant * 5u128.pow(f);
    let shift = exp + f as i32;
    let n: u128 = if shift >= 0 {
        if shift >= 128 {
            out.push_str(&js_number_string(x));
            return;
        }
        a << shift
    } else {
        let s = (-shift) as u32;
        if s >= 128 {
            0
        } else {
            let half = 1u128 << (s - 1);
            (a + half) >> s
        }
    };
    // The decimal digits of n on the stack (u128 has at most 39).
    let mut buf = [0u8; 40];
    let mut at = buf.len();
    let mut v = n;
    loop {
        at -= 1;
        buf[at] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let digits = std::str::from_utf8(&buf[at..]).expect("ascii digits");
    if x < 0.0 {
        out.push('-');
    }
    let f = f as usize;
    if f == 0 {
        out.push_str(digits);
    } else if digits.len() <= f {
        out.push_str("0.");
        for _ in 0..(f - digits.len()) {
            out.push('0');
        }
        out.push_str(digits);
    } else {
        let split = digits.len() - f;
        out.push_str(&digits[..split]);
        out.push('.');
        out.push_str(&digits[split..]);
    }
}

/// JavaScript `Number::toString` for the |x| >= 1e21 fallback of `toFixed`.
fn js_number_string(x: f64) -> String {
    let s = format!("{x:e}");
    let Some(pos) = s.find('e') else {
        return s;
    };
    let (mant, exp) = s.split_at(pos);
    let exp: i32 = exp[1..].parse().unwrap_or(0);
    let mut mant = mant.to_string();
    if mant.contains('.') {
        while mant.ends_with('0') {
            mant.pop();
        }
        if mant.ends_with('.') {
            mant.pop();
        }
    }
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{mant}e{sign}{}", exp.abs())
}

/// A number with `d` decimals, or (d = 255) whole minutes, a colon and two-digit seconds (a negative or non-finite value reads 0:00).
fn push_number(out: &mut String, x: f64, d: u8) {
    if d != 255 {
        push_fixed(out, x, d as u32);
        return;
    }
    let total = if x.is_finite() && x > 0.0 {
        x.floor() as u64
    } else {
        0
    };
    push_fixed(out, (total / 60) as f64, 0);
    out.push(':');
    if total % 60 < 10 {
        out.push('0');
    }
    push_fixed(out, (total % 60) as f64, 0);
}

fn format_text(parts: &[FormatPart], v: f64, m: f64, out: &mut String) {
    out.clear();
    for p in parts {
        match p {
            FormatPart::Literal(s) => out.push_str(s),
            FormatPart::Value(d) => push_number(out, v, *d),
            FormatPart::Max(d) => push_number(out, m, *d),
        }
    }
}

fn read(values: &[f64], base: f64, slot: i32) -> f64 {
    if slot < 0 {
        return 0.0;
    }
    let idx = base + slot as f64;
    if !idx.is_finite() || idx < 0.0 || idx.fract() != 0.0 {
        return 0.0;
    }
    let i = idx as usize;
    match values.get(i) {
        Some(&x) if x.is_finite() => x,
        _ => 0.0,
    }
}

fn walk<'a>(ws: &'a [Widget], f: &mut impl FnMut(&'a Widget)) {
    for w in ws {
        f(w);
        walk(&w.children, f);
    }
}

/// Collects the bindings of every screen; `props` is the runtime props map the binder writes.
pub fn create_binder(doc: &UiDoc, props: HashMap<String, WidgetProps>) -> Option<Binder> {
    let mut entries = Vec::new();
    let mut props: FastMap<String, WidgetProps> = props.into_iter().collect();
    let props_of = |id: &str, props: &mut FastMap<String, WidgetProps>| {
        props.entry(id.to_string()).or_default();
    };
    for s in &doc.screens {
        let mut collect = |w: &Widget| {
            let Some(spec) = &w.bind else {
                return;
            };
            let children: Vec<String> = if spec.lit {
                w.children.iter().map(|c| c.id.clone()).collect()
            } else {
                Vec::new()
            };
            props_of(&w.id, &mut props);
            for c in &children {
                props_of(c, &mut props);
            }
            entries.push(Entry {
                id: w.id.clone(),
                spec: spec.clone(),
                kind: w.kind,
                children,
                parts: spec.format.as_deref().map(parse_format),
                v_slot: -1,
                m_slot: -1,
                base: 0.0,
                cond: spec.visible_when.clone().map(|c| Cond {
                    spec: c,
                    slot: -1,
                    of_slot: -1,
                    base: 0.0,
                }),
                seen: false,
                out_v: 0.0,
                out_m: 0.0,
                last_v: 0.0,
                last_m: 0.0,
                timed_start: -1.0,
                timed_on: false,
                last_lit: -1.0,
                text_buf: String::new(),
            });
        };
        walk(&s.widgets, &mut collect);
    }
    if entries.is_empty() {
        return None;
    }
    Some(Binder {
        entries,
        names: doc.values.clone(),
        props,
        missing: Vec::new(),
        resolved: false,
        changed: false,
        last_names_ptr: 0,
        last_names_len: 0,
        last_rows: Vec::new(),
    })
}

impl Binder {
    /// The names the document binds to (doc.values, in order).
    pub fn names(&self) -> &[String] {
        &self.names
    }
    /// Value names that were pushed without a slot in the last source (read as 0).
    pub fn missing(&self) -> &[String] {
        &self.missing
    }
    pub fn props(&self) -> &FastMap<String, WidgetProps> {
        &self.props
    }
    pub fn props_mut(&mut self) -> &mut FastMap<String, WidgetProps> {
        &mut self.props
    }
    pub fn prop(&self, id: &str) -> Option<&WidgetProps> {
        self.props.get(id)
    }
    pub fn entry_count(&self) -> usize {
        self.entries.len()
    }

    fn resolve(&mut self, src: &BindSource<'_>) {
        self.last_names_ptr = src.names.as_ptr() as usize;
        self.last_names_len = src.names.len();
        self.last_rows = rows_key(src.rows);
        let stride = src.names.len() as f64;
        let mut slot: FastMap<&str, i32> =
            FastMap::with_capacity_and_hasher(src.names.len(), Default::default());
        for (i, n) in src.names.iter().enumerate() {
            slot.insert(n.as_str(), i as i32);
        }
        self.missing.clear();
        let find = |name: Option<&String>, missing: &mut Vec<String>| -> i32 {
            let Some(name) = name else {
                return -1;
            };
            match slot.get(name.as_str()) {
                Some(&i) => i,
                None => {
                    if !missing.iter().any(|m| m == name) {
                        missing.push(name.clone());
                    }
                    -1
                }
            }
        };
        let row_base = |scope: Option<&str>| -> f64 {
            src.rows
                .and_then(|r| r.get(scope.unwrap_or("default")))
                .copied()
                .unwrap_or(0.0)
                * stride
        };
        let entries = &mut self.entries;
        let missing = &mut self.missing;
        for e in entries {
            e.v_slot = find(e.spec.value.as_ref(), missing);
            e.m_slot = find(e.spec.max.as_ref(), missing);
            e.base = row_base(e.spec.scope.as_deref());
            if let Some(cond) = &mut e.cond {
                cond.slot = find(cond.spec.value.as_ref(), missing);
                cond.of_slot = find(cond.spec.of.as_ref(), missing);
                cond.base = row_base(cond.spec.scope.as_deref().or(e.spec.scope.as_deref()));
            }
            e.seen = false;
        }
        self.resolved = true;
    }

    /// Whether a prop changed since the last call (the mask only reports layout and flag changes).
    pub fn take_changed(&mut self) -> bool {
        std::mem::take(&mut self.changed)
    }

    /// Applies a push; returns a mask of [`BIND_RELAYOUT`] and [`BIND_FLAGS`].
    pub fn apply(&mut self, src: &BindSource<'_>, now_ms: f64) -> u32 {
        let names_ptr = src.names.as_ptr() as usize;
        if !self.resolved
            || names_ptr != self.last_names_ptr
            || src.names.len() != self.last_names_len
            || !rows_same(&self.last_rows, src.rows)
        {
            self.resolve(src);
        }
        let values = src.values;
        let mut mask = 0u32;
        let Binder {
            entries,
            props,
            changed: changed_flag,
            ..
        } = self;
        for e in entries.iter_mut() {
            let spec = &e.spec;
            let v = read(values, e.base, e.v_slot);
            let m = if e.m_slot >= 0 {
                read(values, e.base, e.m_slot)
            } else {
                0.0
            };
            let timed = spec.timed;
            // Without a timer nothing changes when the inputs did not: skip the entry.
            if e.seen && v == e.last_v && m == e.last_m && e.cond.is_none() && timed.is_none() {
                continue;
            }
            let first = !e.seen;

            let mut visible = true;
            if spec.hidden_when_zero && v == 0.0 {
                visible = false;
            }
            if let Some(cond) = &e.cond {
                let c = &cond.spec;
                let mut cv = read(values, cond.base, cond.slot);
                if c.of.is_some() {
                    let of = read(values, cond.base, cond.of_slot);
                    cv = if of > 0.0 { cv / of } else { 0.0 };
                }
                if (c.equals.is_some() && cv != c.equals.unwrap())
                    || (c.min.is_some() && cv < c.min.unwrap())
                    || (c.max.is_some() && cv > c.max.unwrap())
                {
                    visible = false;
                }
            }
            let mut opacity = if let Some(o) = spec.opacity {
                clamp01(v * o.scale)
            } else {
                1.0
            };
            if let Some(timed) = timed {
                if v > 0.0 && (e.last_v == 0.0 || first) {
                    e.timed_start = now_ms;
                    e.timed_on = true;
                }
                if !e.timed_on {
                    visible = false;
                } else {
                    let t = now_ms - e.timed_start;
                    if t < timed.hold_ms {
                        // fully shown
                    } else if timed.fade_ms > 0.0 && t < timed.hold_ms + timed.fade_ms {
                        opacity *= 1.0 - (t - timed.hold_ms) / timed.fade_ms;
                    } else {
                        visible = false;
                        e.timed_on = false;
                    }
                }
            }
            let changed = first || v != e.out_v || m != e.out_m;
            e.seen = true;
            e.last_v = v;
            e.last_m = m;
            e.out_v = v;
            e.out_m = m;

            let p = props.get_mut(&e.id).expect("bound props");
            if p.visible != Some(visible) {
                p.visible = Some(visible);
                mask |= BIND_RELAYOUT;
                *changed_flag = true;
            }
            if (spec.opacity.is_some() || timed.is_some()) && p.opacity != Some(opacity) {
                p.opacity = Some(opacity);
                *changed_flag = true;
            }
            if let Some(tr) = spec.transform {
                let scale = tr.scale_base + v * tr.scale_per;
                if p.scale != Some(scale) {
                    p.scale = Some(scale);
                    *changed_flag = true;
                }
                if let Some(o) = tr.offset {
                    let off = [v * o[0], v * o[1]];
                    if p.offset != Some(off) {
                        p.offset = Some(off);
                        *changed_flag = true;
                    }
                }
                if tr.place {
                    let pl = [v, m];
                    if p.place != Some(pl) {
                        p.place = Some(pl);
                        *changed_flag = true;
                    }
                }
            }
            if changed && let Some(parts) = e.parts.as_ref() {
                format_text(parts, v, m, &mut e.text_buf);
                if p.text.as_deref() != Some(e.text_buf.as_str()) {
                    // Reuse the prop's string: a changed label allocates nothing once its capacity has grown.
                    match &mut p.text {
                        Some(t) => {
                            t.clear();
                            t.push_str(&e.text_buf);
                        }
                        None => p.text = Some(e.text_buf.clone()),
                    }
                    *changed_flag = true;
                }
            }
            if e.kind == WidgetType::Progress && changed {
                let frac = clamp01(if e.m_slot >= 0 {
                    if m > 0.0 { v / m } else { 0.0 }
                } else {
                    v
                });
                if p.value != Some(frac) {
                    p.value = Some(frac);
                    *changed_flag = true;
                }
                if let Some(low_fill) = &spec.low_fill {
                    let fill = if frac < spec.low_below.unwrap_or(0.0) {
                        Some(low_fill.clone())
                    } else {
                        None
                    };
                    if p.fill != fill {
                        p.fill = fill;
                        *changed_flag = true;
                    }
                }
            }
            // A toggle, stepper or slider shows the bound value itself (the host's setting).
            if matches!(
                e.kind,
                WidgetType::Toggle | WidgetType::Stepper | WidgetType::Slider
            ) && changed
                && p.value != Some(v)
            {
                p.value = Some(v);
                *changed_flag = true;
            }
            if !e.children.is_empty() {
                let lit = v.floor();
                if lit != e.last_lit {
                    e.last_lit = lit;
                    for (i, cid) in e.children.iter().enumerate() {
                        let off = i as f64 >= lit;
                        let cp = props.get_mut(cid).expect("lit child props");
                        if cp.disabled != Some(off) {
                            cp.disabled = Some(off);
                            mask |= BIND_FLAGS;
                        }
                    }
                }
            }
        }
        mask
    }
}
