//! Port of uaa `src/asset/validate.ts` and the validate+build half of `src/asset/load.ts`.
//!
//! The validator never throws: it returns every issue in the same stable order as TypeScript.
//! A small order-preserving JSON tree is used internally so that object-key iteration follows
//! JavaScript's `Object.keys` order (integer keys first, then insertion order) and so that a
//! numeric literal that overflows to Infinity is represented exactly like `JSON.parse` does.

use crate::asset_json::build_ui_asset;
use crate::asset_types::UiAsset;
use crate::common::{UaaError, UaaErrorCode, UaaIssue};
use serde_json::Value;
use std::collections::HashSet;

pub(crate) const FORMAT: &str = "sdfm.ui-asset";
pub(crate) const MAX_BYTES: usize = 2 * 1024 * 1024;
pub(crate) const MAX_STOPS: usize = 16;
pub(crate) const MAX_TEXT_SLOTS: usize = 16;
pub(crate) const TOP_KEYS: &[&str] = &[
    "format",
    "version",
    "game",
    "id",
    "role",
    "drawing",
    "states",
    "nineSlice",
    "textSlots",
    "render",
    "hash",
];
pub(crate) const OVERRIDE_STATES: &[&str] = &["hover", "pressed", "disabled", "focus"];
pub(crate) const RENDER_STATES: &[&str] = &["normal", "hover", "pressed", "disabled", "focus"];
pub(crate) const ROLES: &[&str] = &["button", "panel", "badge", "icon", "logo", "bar"];
pub(crate) const EFFECT_KINDS: &[&str] = &["dropShadow", "glow", "outline", "bevel", "gloss"];
pub(crate) const SLOT_EFFECT_KINDS: &[&str] = &["dropShadow", "glow"];

// ---------------------------------------------------------------------------
// Order-preserving JSON tree

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    pub(crate) fn is_obj(&self) -> bool {
        matches!(self, J::Obj(_))
    }
    pub(crate) fn is_arr(&self) -> bool {
        matches!(self, J::Arr(_))
    }
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }
    pub(crate) fn as_num(&self) -> Option<f64> {
        match self {
            J::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub(crate) fn get(&self, k: &str) -> Option<&J> {
        match self {
            J::Obj(e) => e.iter().find(|(key, _)| key == k).map(|(_, v)| v),
            _ => None,
        }
    }
    pub(crate) fn arr(&self) -> Option<&[J]> {
        match self {
            J::Arr(a) => Some(a),
            _ => None,
        }
    }
    /// JavaScript `Object.keys` order: array-index keys ascending, then the rest in insertion order.
    pub(crate) fn keys(&self) -> Vec<&str> {
        match self {
            J::Obj(e) => js_object_keys(e),
            _ => Vec::new(),
        }
    }
    pub(crate) fn entries(&self) -> Vec<(&str, &J)> {
        self.keys()
            .into_iter()
            .map(|k| (k, self.get(k).unwrap()))
            .collect()
    }
}

fn is_array_index(k: &str) -> bool {
    if k.is_empty() || k.len() > 10 {
        return false;
    }
    if k == "0" {
        return true;
    }
    let b = k.as_bytes();
    if b[0] < b'1' || b[0] > b'9' {
        return false;
    }
    if !b.iter().all(|c| c.is_ascii_digit()) {
        return false;
    }
    match k.parse::<u64>() {
        Ok(n) => n <= 4_294_967_294,
        Err(_) => false,
    }
}

fn js_object_keys(e: &[(String, J)]) -> Vec<&str> {
    let mut idx: Vec<(u64, &str)> = Vec::new();
    let mut rest: Vec<&str> = Vec::new();
    for (k, _) in e {
        if is_array_index(k) {
            idx.push((k.parse::<u64>().unwrap(), k.as_str()));
        } else {
            rest.push(k.as_str());
        }
    }
    idx.sort_by_key(|(n, _)| *n);
    let mut out: Vec<&str> = idx.into_iter().map(|(_, k)| k).collect();
    out.extend(rest);
    out
}

/// Converts a `serde_json::Value` into the order-preserving tree (losing the original key order,
/// which `serde_json` without `preserve_order` does not retain).
pub(crate) fn from_value(v: &Value) -> J {
    match v {
        Value::Null => J::Null,
        Value::Bool(b) => J::Bool(*b),
        Value::Number(n) => J::Num(n.as_f64().unwrap_or(f64::NAN)),
        Value::String(s) => J::Str(s.clone()),
        Value::Array(a) => J::Arr(a.iter().map(from_value).collect()),
        Value::Object(o) => {
            let mut entries: Vec<(String, J)> =
                o.iter().map(|(k, v)| (k.clone(), from_value(v))).collect();
            // `serde_json::Value` does not retain insertion order. The only order-sensitive
            // objects in the schema are the state maps; give them their canonical order so a
            // valid asset built from a `Value` still validates.
            if entries
                .iter()
                .any(|(k, _)| RENDER_STATES.contains(&k.as_str()))
            {
                entries.sort_by_key(|(k, _)| {
                    RENDER_STATES
                        .iter()
                        .position(|x| x == k)
                        .unwrap_or(RENDER_STATES.len())
                });
            }
            J::Obj(entries)
        }
    }
}

/// Converts the tree back to `serde_json` (only valid once every number is finite).
pub(crate) fn to_value(v: &J) -> Result<Value, String> {
    Ok(match v {
        J::Null => Value::Null,
        J::Bool(b) => Value::Bool(*b),
        J::Num(n) => {
            let num =
                serde_json::Number::from_f64(*n).ok_or_else(|| "non-finite number".to_string())?;
            Value::Number(num)
        }
        J::Str(s) => Value::String(s.clone()),
        J::Arr(a) => Value::Array(a.iter().map(to_value).collect::<Result<_, _>>()?),
        J::Obj(o) => {
            let mut m = serde_json::Map::new();
            for (k, v) in o {
                m.insert(k.clone(), to_value(v)?);
            }
            Value::Object(m)
        }
    })
}

// ---------------------------------------------------------------------------
// JSON parser with JSON.parse-compatible numbers

pub(crate) fn parse_json(text: &str) -> Result<J, String> {
    let mut p = Parser {
        b: text.as_bytes(),
        i: 0,
    };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i != p.b.len() {
        return Err("Unexpected non-whitespace character after JSON".to_string());
    }
    Ok(v)
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn value(&mut self) -> Result<J, String> {
        self.ws();
        match self.peek() {
            None => Err("Unexpected end of JSON input".to_string()),
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(J::Str(self.string()?)),
            Some(b't') => self.literal("true", J::Bool(true)),
            Some(b'f') => self.literal("false", J::Bool(false)),
            Some(b'n') => self.literal("null", J::Null),
            Some(b'-') | Some(b'0'..=b'9') => self.number(),
            Some(c) => Err(format!("Unexpected token '{}'", c as char)),
        }
    }
    fn literal(&mut self, word: &str, v: J) -> Result<J, String> {
        if self.b[self.i..].starts_with(word.as_bytes()) {
            self.i += word.len();
            Ok(v)
        } else {
            Err("Unexpected token in JSON".to_string())
        }
    }
    fn number(&mut self) -> Result<J, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        match self.peek() {
            Some(b'0') => self.i += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.i += 1;
                }
            }
            _ => return Err("Unexpected number in JSON".to_string()),
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("Unexpected number in JSON".to_string());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.i += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err("Unexpected number in JSON".to_string());
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(&self.b[start..self.i])
            .map_err(|_| "invalid number".to_string())?;
        let n = s.parse::<f64>().map_err(|_| "invalid number".to_string())?;
        Ok(J::Num(n))
    }
    fn string(&mut self) -> Result<String, String> {
        self.i += 1; // opening quote
        let mut out = String::new();
        loop {
            match self.peek() {
                None => return Err("Unterminated string in JSON".to_string()),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    let e = self
                        .peek()
                        .ok_or_else(|| "Unterminated string in JSON".to_string())?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&u) {
                                if self.peek() == Some(b'\\')
                                    && self.b.get(self.i + 1) == Some(&b'u')
                                {
                                    self.i += 2;
                                    let lo = self.hex4()?;
                                    if (0xDC00..=0xDFFF).contains(&lo) {
                                        let cp = 0x10000
                                            + (((u as u32 - 0xD800) << 10) | (lo as u32 - 0xDC00));
                                        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                    } else {
                                        out.push('\u{FFFD}');
                                        out.push(char::from_u32(lo as u32).unwrap_or('\u{FFFD}'));
                                    }
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else if (0xDC00..=0xDFFF).contains(&u) {
                                out.push('\u{FFFD}');
                            } else {
                                out.push(char::from_u32(u as u32).unwrap_or('\u{FFFD}'));
                            }
                        }
                        _ => return Err("Bad escaped character in JSON".to_string()),
                    }
                }
                Some(c) if c < 0x20 => {
                    return Err("Bad control character in string literal in JSON".to_string());
                }
                Some(c) if c < 0x80 => {
                    out.push(c as char);
                    self.i += 1;
                }
                Some(_) => {
                    let s = std::str::from_utf8(&self.b[self.i..])
                        .map_err(|_| "invalid utf-8".to_string())?;
                    let ch = s.chars().next().unwrap();
                    out.push(ch);
                    self.i += ch.len_utf8();
                }
            }
        }
    }
    fn hex4(&mut self) -> Result<u16, String> {
        let mut n = 0u16;
        for _ in 0..4 {
            let c = self
                .peek()
                .ok_or_else(|| "Unterminated string in JSON".to_string())?;
            self.i += 1;
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                b'A'..=b'F' => c - b'A' + 10,
                _ => return Err("Bad Unicode escape in JSON".to_string()),
            };
            n = (n << 4) | d as u16;
        }
        Ok(n)
    }
    fn array(&mut self) -> Result<J, String> {
        self.i += 1;
        let mut a = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(J::Arr(a));
        }
        loop {
            a.push(self.value()?);
            self.ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                    self.ws();
                }
                Some(b']') => {
                    self.i += 1;
                    return Ok(J::Arr(a));
                }
                _ => return Err("Expected ',' or ']' after array element in JSON".to_string()),
            }
        }
    }
    fn object(&mut self) -> Result<J, String> {
        self.i += 1;
        let mut e: Vec<(String, J)> = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(J::Obj(e));
        }
        loop {
            self.ws();
            if self.peek() != Some(b'"') {
                return Err("Expected double-quoted property name in JSON".to_string());
            }
            let k = self.string()?;
            self.ws();
            if self.peek() != Some(b':') {
                return Err("Expected ':' after property name in JSON".to_string());
            }
            self.i += 1;
            let v = self.value()?;
            if let Some(pos) = e.iter().position(|(key, _)| *key == k) {
                e[pos].1 = v;
            } else {
                e.push((k, v));
            }
            self.ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                    self.ws();
                }
                Some(b'}') => {
                    self.i += 1;
                    return Ok(J::Obj(e));
                }
                _ => return Err("Expected ',' or '}' after property value in JSON".to_string()),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// JavaScript string/number conversions used in messages

pub(crate) fn js_number_to_string(x: f64) -> String {
    if x.is_nan() {
        return "NaN".to_string();
    }
    if x == 0.0 {
        return "0".to_string();
    }
    if x.is_infinite() {
        return if x < 0.0 {
            "-Infinity".to_string()
        } else {
            "Infinity".to_string()
        };
    }
    let neg = x < 0.0;
    let ax = x.abs();
    let sci = format!("{:e}", ax);
    let (mant, exp) = sci.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let k = digits.len() as i32;
    let n = exp + 1;
    let mut out = String::new();
    if k <= n && n <= 21 {
        out.push_str(&digits);
        for _ in 0..(n - k) {
            out.push('0');
        }
    } else if 0 < n && n <= 21 {
        out.push_str(&digits[..n as usize]);
        out.push('.');
        out.push_str(&digits[n as usize..]);
    } else if -6 < n && n <= 0 {
        out.push_str("0.");
        for _ in 0..(-n) {
            out.push('0');
        }
        out.push_str(&digits);
    } else {
        out.push_str(&digits[..1]);
        if k > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        let e = n - 1;
        if e >= 0 {
            out.push('+');
        }
        out.push_str(&e.to_string());
    }
    if neg { format!("-{out}") } else { out }
}

fn quote_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json(v: &J, out: &mut String) {
    match v {
        J::Null => out.push_str("null"),
        J::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        J::Num(n) => {
            if n.is_finite() {
                out.push_str(&js_number_to_string(*n));
            } else {
                out.push_str("null");
            }
        }
        J::Str(s) => quote_json_string(s, out),
        J::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json(x, out);
            }
            out.push(']');
        }
        J::Obj(e) => {
            out.push('{');
            let keys = js_object_keys(e);
            for (i, k) in keys.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                quote_json_string(k, out);
                out.push(':');
                write_json(v.get(k).unwrap(), out);
            }
            out.push('}');
        }
    }
}

pub(crate) fn js_stringify(v: Option<&J>) -> String {
    match v {
        None => "undefined".to_string(),
        Some(v) => {
            let mut s = String::new();
            write_json(v, &mut s);
            s
        }
    }
}

/// JavaScript `String(value)` for the values that can appear in this validator.
pub(crate) fn js_string_value(v: Option<&J>) -> String {
    match v {
        None => "undefined".to_string(),
        Some(J::Null) => "null".to_string(),
        Some(J::Bool(b)) => (if *b { "true" } else { "false" }).to_string(),
        Some(J::Num(n)) => js_number_to_string(*n),
        Some(J::Str(s)) => s.clone(),
        Some(J::Arr(a)) => a
            .iter()
            .map(|x| match x {
                J::Null => String::new(),
                _ => js_string_value(Some(x)),
            })
            .collect::<Vec<_>>()
            .join(","),
        Some(J::Obj(_)) => "[object Object]".to_string(),
    }
}

// ---------------------------------------------------------------------------
// Path helpers and regular expressions

pub(crate) fn key(path: &str, k: &str) -> String {
    if path.is_empty() {
        k.to_string()
    } else {
        format!("{path}.{k}")
    }
}
pub(crate) fn at(path: &str, i: usize) -> String {
    format!("{path}[{i}]")
}

pub(crate) fn re_ui_id(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || !b[0].is_ascii_lowercase() {
        return false;
    }
    let mut i = 1;
    while i < b.len() && (b[i].is_ascii_lowercase() || b[i].is_ascii_digit()) {
        i += 1;
    }
    if i == b.len() {
        return false;
    }
    while i < b.len() {
        if b[i] != b'.' {
            return false;
        }
        i += 1;
        let start = i;
        while i < b.len() && (b[i].is_ascii_lowercase() || b[i].is_ascii_digit() || b[i] == b'-') {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    true
}
pub(crate) fn re_element_id(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 64 || !b[0].is_ascii_lowercase() {
        return false;
    }
    b[1..]
        .iter()
        .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_' || *c == b'-')
}
pub(crate) fn re_color(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 7 && b[0] == b'#' && b[1..].iter().all(|c| c.is_ascii_hexdigit())
}
pub(crate) fn re_hash(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 64 && b.iter().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

// ---------------------------------------------------------------------------
// Checker

struct Frame {
    w: f64,
    h: f64,
    min: [f64; 2],
    max: [f64; 2],
}

#[derive(Clone, Copy, Default)]
struct NumRange {
    min: Option<f64>,
    max: Option<f64>,
    gt: Option<f64>,
    int: bool,
}

struct Checker {
    issues: Vec<UaaIssue>,
}

impl Checker {
    fn new() -> Self {
        Self { issues: Vec::new() }
    }
    fn add(&mut self, code: UaaErrorCode, path: impl Into<String>, message: impl Into<String>) {
        self.issues.push(UaaIssue {
            code,
            path: path.into(),
            message: message.into(),
        });
    }
    fn schema(&mut self, path: impl Into<String>, message: impl Into<String>) {
        self.add(UaaErrorCode::UiAssetSchema, path, message);
    }

    fn fields<F>(&mut self, v: Option<&J>, path: &str, keys: &[&str], body: F) -> bool
    where
        F: FnOnce(&mut Self, &J),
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
                            js_number_to_string(r.gt.unwrap())
                        );
                    } else if r.min.is_some() && n < r.min.unwrap() {
                        bad = format!("must be at least {}", js_number_to_string(r.min.unwrap()));
                    } else if r.max.is_some() && n > r.max.unwrap() {
                        bad = format!("must be at most {}", js_number_to_string(r.max.unwrap()));
                    }
                }
            },
        }
        if !bad.is_empty() {
            self.schema(path, format!("{path} {bad}"));
        }
        bad.is_empty()
    }

    fn opacity(&mut self, v: Option<&J>, path: &str) -> bool {
        self.num(
            v,
            path,
            NumRange {
                min: Some(0.0),
                max: Some(1.0),
                ..NumRange::default()
            },
        )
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

    fn color(&mut self, v: Option<&J>, path: &str) -> bool {
        self.strv(v, path, Some(re_color), "a colour like #rrggbb")
    }

    fn tuple(&mut self, v: Option<&J>, path: &str, n: usize) -> bool {
        let Some(a) = v.and_then(J::arr) else {
            let msg = if v.is_none() {
                format!("{path} is missing")
            } else {
                format!("{path} must be a list of {n} numbers")
            };
            self.schema(path, msg);
            return false;
        };
        if a.len() != n {
            self.schema(path, format!("{path} must be a list of {n} numbers"));
            return false;
        }
        let mut ok = true;
        for (i, x) in a.iter().enumerate() {
            ok = self.num(Some(x), &at(path, i), NumRange::default()) && ok;
        }
        ok
    }

    fn boxv(&mut self, v: Option<&J>, path: &str, ordered: bool) -> Option<Frame> {
        let mut out = None;
        self.fields(v, path, &["min", "max"], |c, o| {
            let ok_min = c.tuple(o.get("min"), &key(path, "min"), 2);
            let ok_max = c.tuple(o.get("max"), &key(path, "max"), 2);
            if !ok_min || !ok_max {
                return;
            }
            let min = [
                o.get("min").unwrap().arr().unwrap()[0].as_num().unwrap(),
                o.get("min").unwrap().arr().unwrap()[1].as_num().unwrap(),
            ];
            let max = [
                o.get("max").unwrap().arr().unwrap()[0].as_num().unwrap(),
                o.get("max").unwrap().arr().unwrap()[1].as_num().unwrap(),
            ];
            if ordered && (max[0] < min[0] || max[1] < min[1]) {
                c.schema(path, format!("{path} must have max >= min on both axes"));
                return;
            }
            out = Some(Frame {
                w: max[0] - min[0],
                h: max[1] - min[1],
                min,
                max,
            });
        });
        out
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

    fn finite(&mut self, v: &J, path: &str) {
        match v {
            J::Num(n) => {
                if !n.is_finite() {
                    self.schema(path, format!("{path} must be a finite number"));
                }
            }
            J::Arr(a) => {
                for (i, x) in a.iter().enumerate() {
                    self.finite(x, &at(path, i));
                }
            }
            J::Obj(_) => {
                for (k, x) in v.entries() {
                    self.finite(x, &key(path, k));
                }
            }
            _ => {}
        }
    }

    fn stops(&mut self, v: Option<&J>, path: &str, baked: bool) {
        if !self.array(v, path) {
            return;
        }
        let a = v.unwrap().arr().unwrap();
        if a.len() > MAX_STOPS {
            self.add(
                UaaErrorCode::UiAssetLimit,
                path,
                format!("{path} has {} stops, more than {MAX_STOPS}", a.len()),
            );
        } else if a.len() < 2 {
            self.schema(path, format!("{path} must have at least 2 stops"));
        }
        let mut prev = 0.0f64;
        for (k, s) in a.iter().enumerate() {
            let p = at(path, k);
            self.fields(Some(s), &p, &["at", "color", "opacity"], |c, o| {
                if c.num(
                    o.get("at"),
                    &key(&p, "at"),
                    NumRange {
                        min: Some(0.0),
                        max: Some(1.0),
                        ..NumRange::default()
                    },
                ) {
                    let a = o.get("at").unwrap().as_num().unwrap();
                    if a < prev {
                        let pp = key(&p, "at");
                        c.schema(
                            &pp,
                            format!("{pp} must not be lower than the previous stop"),
                        );
                    } else {
                        prev = a;
                    }
                }
                c.color(o.get("color"), &key(&p, "color"));
                if baked || o.get("opacity").is_some() {
                    c.opacity(o.get("opacity"), &key(&p, "opacity"));
                }
            });
        }
    }

    fn gradient(&mut self, v: Option<&J>, path: &str) {
        let kind = v.filter(|x| x.is_obj()).and_then(|x| x.get("kind"));
        let kind_s = kind.and_then(J::as_str);
        let keys: &[&str] = if kind_s == Some("radial") {
            &["kind", "center", "radius", "focal", "stops"]
        } else {
            &["kind", "from", "to", "stops"]
        };
        self.fields(v, path, keys, |c, o| {
            if !c.one_of(o.get("kind"), &key(path, "kind"), &["linear", "radial"]) {
                return;
            }
            if kind_s == Some("linear") {
                c.tuple(o.get("from"), &key(path, "from"), 2);
                c.tuple(o.get("to"), &key(path, "to"), 2);
            } else {
                c.tuple(o.get("center"), &key(path, "center"), 2);
                c.num(
                    o.get("radius"),
                    &key(path, "radius"),
                    NumRange {
                        gt: Some(0.0),
                        ..NumRange::default()
                    },
                );
                if o.get("focal").is_some() {
                    c.tuple(o.get("focal"), &key(path, "focal"), 2);
                }
            }
            c.stops(o.get("stops"), &key(path, "stops"), false);
        });
    }

    fn drawing_paint(&mut self, v: Option<&J>, path: &str) {
        self.fields(v, path, &["color", "opacity", "gradient"], |c, o| {
            c.color(o.get("color"), &key(path, "color"));
            if o.get("opacity").is_some() {
                c.opacity(o.get("opacity"), &key(path, "opacity"));
            }
            if o.get("gradient").is_some() {
                c.gradient(o.get("gradient"), &key(path, "gradient"));
            }
        });
    }

    fn baked_paint(&mut self, v: Option<&J>, path: &str) {
        let kind = v.filter(|x| x.is_obj()).and_then(|x| x.get("kind"));
        let kind_s = kind.and_then(J::as_str);
        let keys: &[&str] = if kind_s == Some("solid") {
            &["kind", "color", "opacity"]
        } else if kind_s == Some("radial") {
            &["kind", "xf", "center", "radius", "focal", "stops"]
        } else {
            &["kind", "xf", "from", "to", "stops"]
        };
        self.fields(v, path, keys, |c, o| {
            if !c.one_of(
                o.get("kind"),
                &key(path, "kind"),
                &["solid", "linear", "radial"],
            ) {
                return;
            }
            if kind_s == Some("solid") {
                c.color(o.get("color"), &key(path, "color"));
                c.opacity(o.get("opacity"), &key(path, "opacity"));
                return;
            }
            c.tuple(o.get("xf"), &key(path, "xf"), 6);
            if kind_s == Some("linear") {
                c.tuple(o.get("from"), &key(path, "from"), 2);
                c.tuple(o.get("to"), &key(path, "to"), 2);
            } else {
                c.tuple(o.get("center"), &key(path, "center"), 2);
                c.num(
                    o.get("radius"),
                    &key(path, "radius"),
                    NumRange {
                        gt: Some(0.0),
                        ..NumRange::default()
                    },
                );
                c.tuple(o.get("focal"), &key(path, "focal"), 2);
            }
            c.stops(o.get("stops"), &key(path, "stops"), true);
        });
    }

    fn tint(&mut self, v: Option<&J>, path: &str) {
        self.fields(v, path, &["color", "opacity"], |c, o| {
            c.color(o.get("color"), &key(path, "color"));
            c.opacity(o.get("opacity"), &key(path, "opacity"));
        });
    }

    fn effects(&mut self, v: Option<&J>, path: &str, allowed: &[&str]) {
        if !self.array(v, path) {
            return;
        }
        let a = v.unwrap().arr().unwrap();
        let mut last: i32 = -1;
        for (i, e) in a.iter().enumerate() {
            let p = at(path, i);
            let kind = if e.is_obj() { e.get("kind") } else { None };
            let kind_s = kind.and_then(J::as_str);
            let keys: &[&str] = match kind_s {
                Some("dropShadow") => &["kind", "offset", "blur", "spread", "color", "opacity"],
                Some("glow") => &["kind", "radius", "color", "opacity"],
                Some("outline") => &["kind", "width", "color", "opacity"],
                Some("bevel") => &["kind", "width", "angleDeg", "highlight", "shadow"],
                _ => &["kind", "inset", "extent", "color", "opacity"],
            };
            self.fields(Some(e), &p, keys, |c, o| {
                if !c.one_of(o.get("kind"), &key(&p, "kind"), allowed) {
                    return;
                }
                let rank = kind_s
                    .and_then(|k| EFFECT_KINDS.iter().position(|x| *x == k))
                    .map(|x| x as i32)
                    .unwrap_or(-1);
                if rank <= last {
                    let pp = key(&p, "kind");
                    c.schema(
                        &pp,
                        format!(
                            "{pp}: each effect kind comes at most once, in the order {}",
                            allowed.join(", ")
                        ),
                    );
                }
                last = last.max(rank);
                match kind_s {
                    Some("dropShadow") => {
                        c.tuple(o.get("offset"), &key(&p, "offset"), 2);
                        c.num(
                            o.get("blur"),
                            &key(&p, "blur"),
                            NumRange {
                                min: Some(0.0),
                                ..NumRange::default()
                            },
                        );
                        c.num(o.get("spread"), &key(&p, "spread"), NumRange::default());
                    }
                    Some("glow") => {
                        c.num(
                            o.get("radius"),
                            &key(&p, "radius"),
                            NumRange {
                                gt: Some(0.0),
                                ..NumRange::default()
                            },
                        );
                    }
                    Some("outline") => {
                        c.num(
                            o.get("width"),
                            &key(&p, "width"),
                            NumRange {
                                gt: Some(0.0),
                                ..NumRange::default()
                            },
                        );
                    }
                    Some("bevel") => {
                        c.num(
                            o.get("width"),
                            &key(&p, "width"),
                            NumRange {
                                gt: Some(0.0),
                                ..NumRange::default()
                            },
                        );
                        c.num(o.get("angleDeg"), &key(&p, "angleDeg"), NumRange::default());
                        c.tint(o.get("highlight"), &key(&p, "highlight"));
                        c.tint(o.get("shadow"), &key(&p, "shadow"));
                        return;
                    }
                    _ => {
                        c.num(
                            o.get("inset"),
                            &key(&p, "inset"),
                            NumRange {
                                min: Some(0.0),
                                ..NumRange::default()
                            },
                        );
                        c.num(
                            o.get("extent"),
                            &key(&p, "extent"),
                            NumRange {
                                gt: Some(0.0),
                                max: Some(1.0),
                                ..NumRange::default()
                            },
                        );
                    }
                }
                c.color(o.get("color"), &key(&p, "color"));
                c.opacity(o.get("opacity"), &key(&p, "opacity"));
            });
        }
    }

    fn text_slots(&mut self, v: Option<&J>, path: &str, frame: Option<&Frame>) {
        if !self.array(v, path) {
            return;
        }
        let a = v.unwrap().arr().unwrap();
        if a.len() > MAX_TEXT_SLOTS {
            self.add(
                UaaErrorCode::UiAssetLimit,
                path,
                format!(
                    "{path} has {} text slots, more than {MAX_TEXT_SLOTS}",
                    a.len()
                ),
            );
        }
        let mut seen: HashSet<String> = HashSet::new();
        for (i, s) in a.iter().enumerate() {
            let p = at(path, i);
            self.fields(
                Some(s),
                &p,
                &[
                    "id", "box", "font", "size", "align", "fill", "outline", "effects",
                ],
                |c, o| {
                    if c.strv(
                        o.get("id"),
                        &key(&p, "id"),
                        Some(re_element_id),
                        "a lowercase id like label",
                    ) {
                        let id = o.get("id").unwrap().as_str().unwrap();
                        if seen.contains(id) {
                            let pp = key(&p, "id");
                            c.schema(
                                &pp,
                                format!("{pp}: the text slot id \"{id}\" is used twice"),
                            );
                        }
                        seen.insert(id.to_string());
                    }
                    let b = c.boxv(o.get("box"), &key(&p, "box"), true);
                    if let (Some(b), Some(f)) = (b.as_ref(), frame)
                        && (b.min[0] < f.min[0]
                            || b.min[1] < f.min[1]
                            || b.max[0] > f.max[0]
                            || b.max[1] > f.max[1])
                    {
                        let pp = key(&p, "box");
                        c.schema(&pp, format!("{pp} must lie inside the frame"));
                    }
                    let fp = key(&p, "font");
                    c.fields(o.get("font"), &fp, &["family", "weight"], |c, f| {
                        let fam = key(&fp, "family");
                        if c.strp(f.get("family"), &fam) {
                            let s = f.get("family").unwrap().as_str().unwrap();
                            if s.is_empty() || s.encode_utf16().count() > 64 {
                                c.schema(&fam, format!("{fam} must be 1 to 64 characters"));
                            }
                        }
                        let wp = key(&fp, "weight");
                        if c.num(
                            f.get("weight"),
                            &wp,
                            NumRange {
                                int: true,
                                min: Some(100.0),
                                max: Some(900.0),
                                ..NumRange::default()
                            },
                        ) {
                            let w = f.get("weight").unwrap().as_num().unwrap();
                            if w % 100.0 != 0.0 {
                                c.schema(&wp, format!("{wp} must be a multiple of 100"));
                            }
                        }
                    });
                    c.num(
                        o.get("size"),
                        &key(&p, "size"),
                        NumRange {
                            gt: Some(0.0),
                            ..NumRange::default()
                        },
                    );
                    c.one_of(
                        o.get("align"),
                        &key(&p, "align"),
                        &["left", "center", "right"],
                    );
                    c.drawing_paint(o.get("fill"), &key(&p, "fill"));
                    let outline = o.get("outline");
                    if !matches!(outline, Some(J::Null)) {
                        let op = key(&p, "outline");
                        c.fields(outline, &op, &["width", "color", "opacity"], |c, l| {
                            c.num(
                                l.get("width"),
                                &key(&op, "width"),
                                NumRange {
                                    gt: Some(0.0),
                                    ..NumRange::default()
                                },
                            );
                            c.color(l.get("color"), &key(&op, "color"));
                            c.opacity(l.get("opacity"), &key(&op, "opacity"));
                        });
                    }
                    c.effects(o.get("effects"), &key(&p, "effects"), SLOT_EFFECT_KINDS);
                },
            );
        }
    }

    fn part(&mut self, v: Option<&J>, path: &str) {
        self.fields(v, path, &["loops", "rule", "paint"], |c, o| {
            let lp = key(path, "loops");
            if c.array(o.get("loops"), &lp) {
                let loops = o.get("loops").unwrap().arr().unwrap();
                if loops.is_empty() {
                    c.schema(&lp, format!("{lp} must hold at least one loop"));
                }
                for (k, lp_v) in loops.iter().enumerate() {
                    let p = at(&lp, k);
                    match lp_v.arr() {
                        Some(a) if a.len() >= 6 && a.len() % 2 == 0 => {
                            if let Some(bad) = a.iter().position(|x| !matches!(x, J::Num(n) if n.is_finite())) {
                                let pp = at(&p, bad);
                                c.schema(&pp, format!("{pp} must be a finite number"));
                            }
                        }
                        _ => {
                            c.schema(&p, format!("{p} must be a flat list of at least 3 points (an even count of at least 6 numbers)"));
                        }
                    }
                }
            }
            c.one_of(o.get("rule"), &key(path, "rule"), &["evenodd", "nonzero"]);
            c.baked_paint(o.get("paint"), &key(path, "paint"));
        });
    }

    fn render_list(&mut self, v: Option<&J>, path: &str) {
        self.fields(v, path, &["items", "textSlots", "bounds"], |c, o| {
            let ip = key(path, "items");
            if c.array(o.get("items"), &ip) {
                let items = o.get("items").unwrap().arr().unwrap();
                for (i, item) in items.iter().enumerate() {
                    let p = at(&ip, i);
                    c.fields(
                        Some(item),
                        &p,
                        &["element", "opacity", "parts", "effects", "bounds"],
                        |c, it| {
                            c.strv(
                                it.get("element"),
                                &key(&p, "element"),
                                Some(re_element_id),
                                "an element id",
                            );
                            c.opacity(it.get("opacity"), &key(&p, "opacity"));
                            let pp = key(&p, "parts");
                            if c.array(it.get("parts"), &pp) {
                                let parts = it.get("parts").unwrap().arr().unwrap();
                                for (k, part) in parts.iter().enumerate() {
                                    c.part(Some(part), &at(&pp, k));
                                }
                            }
                            c.effects(it.get("effects"), &key(&p, "effects"), EFFECT_KINDS);
                            c.boxv(it.get("bounds"), &key(&p, "bounds"), false);
                        },
                    );
                }
            }
            c.text_slots(o.get("textSlots"), &key(path, "textSlots"), None);
            c.boxv(o.get("bounds"), &key(path, "bounds"), false);
        });
    }

    fn key_order(&mut self, o: &J, path: &str, order: &[&str], strict: bool) {
        let mut last: i32 = -1;
        for k in o.keys() {
            let rank = order.iter().position(|x| *x == k).map(|x| x as i32);
            match rank {
                None => {
                    if strict {
                        let p = key(path, k);
                        self.schema(
                            &p,
                            format!("{p} is not a known state: only {}", order.join(", ")),
                        );
                    }
                }
                Some(r) => {
                    if r < last {
                        let p = key(path, k);
                        self.schema(
                            &p,
                            format!(
                                "{p} is out of order: the states come in the order {}",
                                order.join(", ")
                            ),
                        );
                    } else {
                        last = r;
                    }
                }
            }
        }
    }

    fn render(&mut self, v: Option<&J>, path: &str) {
        self.fields(
            v,
            path,
            &["version", "frame", "tolerance", "states"],
            |c, o| {
                let vp = key(path, "version");
                let ok_version =
                    matches!(o.get("version").and_then(J::as_num), Some(n) if n == 1.0);
                if !ok_version {
                    c.schema(&vp, format!("{vp} must be 1"));
                }
                let frame = c.boxv(o.get("frame"), &key(path, "frame"), true);
                if let Some(f) = frame.as_ref()
                    && (f.w <= 0.0 || f.h <= 0.0)
                {
                    let pp = key(path, "frame");
                    c.schema(&pp, format!("{pp} must have a positive width and height"));
                }
                c.num(
                    o.get("tolerance"),
                    &key(path, "tolerance"),
                    NumRange {
                        gt: Some(0.0),
                        ..NumRange::default()
                    },
                );
                let sp = key(path, "states");
                c.fields(o.get("states"), &sp, RENDER_STATES, |c, s| {
                    c.key_order(s, &sp, RENDER_STATES, false);
                    c.render_list(s.get("normal"), &key(&sp, "normal"));
                    for name in OVERRIDE_STATES {
                        if !matches!(s.get(name), Some(J::Str(x)) if x == "normal") {
                            c.render_list(s.get(name), &key(&sp, name));
                        }
                    }
                });
            },
        );
    }

    fn drawing(&mut self, v: Option<&J>, path: &str) {
        let Some(v) = v else {
            self.schema(path, format!("{path} is missing"));
            return;
        };
        if !v.is_obj() {
            self.schema(path, format!("{path} must be an object"));
            return;
        }
        if let Some(layers) = v.get("layers").and_then(J::arr) {
            for (i, layer) in layers.iter().enumerate() {
                let Some(elements) = (if layer.is_obj() {
                    layer.get("elements")
                } else {
                    None
                })
                .and_then(J::arr) else {
                    continue;
                };
                for (j, el) in elements.iter().enumerate() {
                    if !el.is_obj() {
                        continue;
                    }
                    for side in ["fill", "stroke"] {
                        let paint = el.get(side);
                        let gradient = paint.filter(|p| p.is_obj()).and_then(|p| p.get("gradient"));
                        let Some(gradient) = gradient.filter(|g| g.is_obj()) else {
                            continue;
                        };
                        if gradient.get("stops").is_none() {
                            continue;
                        }
                        let base = at(&key(&at(&key(path, "layers"), i), "elements"), j);
                        let p = format!("{base}.{side}.gradient.stops");
                        self.drawing_stops(gradient.get("stops"), &p);
                    }
                }
            }
        }
        self.finite(v, path);
    }

    fn drawing_stops(&mut self, v: Option<&J>, path: &str) {
        if !self.array(v, path) {
            return;
        }
        let a = v.unwrap().arr().unwrap();
        if a.len() > MAX_STOPS {
            self.add(
                UaaErrorCode::UiAssetLimit,
                path,
                format!("{path} has {} stops, more than {MAX_STOPS}", a.len()),
            );
        }
        let mut prev = 0.0f64;
        for (k, s) in a.iter().enumerate() {
            let p = key(&at(path, k), "at");
            let atv = if s.is_obj() { s.get("at") } else { None };
            if !self.num(
                atv,
                &p,
                NumRange {
                    min: Some(0.0),
                    max: Some(1.0),
                    ..NumRange::default()
                },
            ) {
                continue;
            }
            let a = atv.unwrap().as_num().unwrap();
            if a < prev {
                self.schema(&p, format!("{p} must not be lower than the previous stop"));
            } else {
                prev = a;
            }
        }
    }

    fn states(&mut self, v: Option<&J>, path: &str) {
        let Some(v) = v else {
            self.schema(path, format!("{path} is missing"));
            return;
        };
        if !v.is_obj() {
            self.schema(path, format!("{path} must be an object"));
            return;
        }
        self.key_order(v, path, OVERRIDE_STATES, true);
        for (k, x) in v.entries() {
            if OVERRIDE_STATES.contains(&k) {
                self.finite(x, &key(path, k));
            }
        }
    }

    fn nine_slice(&mut self, v: Option<&J>, path: &str, frame: Option<&Frame>) {
        if matches!(v, Some(J::Null)) {
            return;
        }
        let ok = match v {
            Some(n) if n.is_obj() => {
                let keys = n.keys();
                let good_insets = keys.len() == 4
                    && ["l", "t", "r", "b"].iter().all(|k| {
                        matches!(n.get(k).and_then(J::as_num), Some(x) if x.is_finite() && x >= 0.0)
                    });
                good_insets
                    && match frame {
                        None => true,
                        Some(f) => {
                            let l = n.get("l").and_then(J::as_num).unwrap();
                            let t = n.get("t").and_then(J::as_num).unwrap();
                            let r = n.get("r").and_then(J::as_num).unwrap();
                            let b = n.get("b").and_then(J::as_num).unwrap();
                            l + r < f.w && t + b < f.h
                        }
                    }
            }
            _ => false,
        };
        if !ok {
            self.schema(
                path,
                format!("{path} must be null or {{ l, t, r, b }} with each inset >= 0, l + r below the frame width and t + b below the frame height"),
            );
        }
    }
}

fn read_frame(v: &J) -> Option<Frame> {
    let empty = J::Obj(Vec::new());
    let render = v.get("render").filter(|x| x.is_obj()).unwrap_or(&empty);
    let drawing = v.get("drawing").filter(|x| x.is_obj()).unwrap_or(&empty);
    for b in [drawing.get("domain"), render.get("frame")] {
        let mut c = Checker::new();
        let f = c.boxv(b, "", true);
        if let (Some(f), true) = (f, c.issues.is_empty())
            && f.w > 0.0
            && f.h > 0.0
        {
            return Some(f);
        }
    }
    None
}

pub(crate) fn validate_ordered(json: &J, byte_length: Option<usize>) -> Vec<UaaIssue> {
    let mut c = Checker::new();
    if let Some(n) = byte_length
        && n > MAX_BYTES
    {
        c.add(
            UaaErrorCode::UiAssetLimit,
            "",
            format!(
                "The UI asset file is {n} bytes, more than the limit of {MAX_BYTES} bytes (2 MB)"
            ),
        );
    }
    if !json.is_obj() {
        c.schema("", "The UI asset file must be a JSON object");
        return c.issues;
    }
    let v = json;
    let frame = read_frame(v);
    let format_ok = matches!(v.get("format"), Some(J::Str(s)) if s == FORMAT);
    if !format_ok {
        c.add(
            UaaErrorCode::UiAssetFormat,
            "format",
            format!("format must be \"{FORMAT}\""),
        );
    }
    let version_ok = matches!(v.get("version").and_then(J::as_num), Some(n) if n == 1.0);
    if !version_ok {
        c.add(
            UaaErrorCode::UiAssetVersion,
            "version",
            format!("version must be 1, not {}", js_stringify(v.get("version"))),
        );
    }
    if c.strp(v.get("game"), "game") && v.get("game").unwrap().as_str().unwrap().is_empty() {
        c.schema("game", "game must not be empty");
    }
    c.strv(
        v.get("id"),
        "id",
        Some(re_ui_id),
        "lowercase words joined by dots, like button.inflatable",
    );
    c.one_of(v.get("role"), "role", ROLES);
    c.drawing(v.get("drawing"), "drawing");
    c.states(v.get("states"), "states");
    c.nine_slice(v.get("nineSlice"), "nineSlice", frame.as_ref());
    c.text_slots(v.get("textSlots"), "textSlots", frame.as_ref());
    c.render(v.get("render"), "render");
    c.strv(
        v.get("hash"),
        "hash",
        Some(re_hash),
        "64 lowercase hex digits",
    );
    c.unknown_keys(v, "", TOP_KEYS);
    c.issues
}

/// Every issue of a parsed UI asset file (`validateUiAsset`).
pub fn validate_ui_asset(json: &Value, byte_length: Option<usize>) -> Vec<UaaIssue> {
    let node = from_value(json);
    validate_ordered(&node, byte_length)
}

/// Parses JSON text preserving object-key order and JSON.parse's number semantics.
pub fn validate_ui_asset_text(
    text: &str,
    byte_length: Option<usize>,
) -> Result<Vec<UaaIssue>, String> {
    let node = parse_json(text)?;
    Ok(validate_ordered(&node, byte_length))
}

pub(crate) fn fail(issues: &[UaaIssue]) -> UaaError {
    let first = &issues[0];
    let more = if issues.len() > 1 {
        format!(" (+{} more)", issues.len() - 1)
    } else {
        String::new()
    };
    let root = if first.path.is_empty() {
        "<root>"
    } else {
        &first.path
    };
    UaaError {
        code: first.code,
        path: first.path.clone(),
        message: format!("{root}: {}{more}", first.message),
        issues: issues.to_vec(),
    }
}

/// Validates and builds a UI asset (`loadUiAsset`).
pub fn load_ui_asset(json: &Value, byte_length: Option<usize>) -> Result<UiAsset, UaaError> {
    let issues = validate_ui_asset(json, byte_length);
    if !issues.is_empty() {
        return Err(fail(&issues));
    }
    Ok(build_ui_asset(json))
}

/// Parses and loads the text of a `.ui.json` file (`parseUiAssetText`).
pub fn parse_ui_asset_text(text: &str) -> Result<UiAsset, UaaError> {
    let node = match parse_json(text) {
        Ok(n) => n,
        Err(e) => {
            let issues = [UaaIssue {
                code: UaaErrorCode::UiAssetSchema,
                path: String::new(),
                message: format!("not valid JSON: {e}"),
            }];
            return Err(fail(&issues));
        }
    };
    let issues = validate_ordered(&node, Some(text.len()));
    if !issues.is_empty() {
        return Err(fail(&issues));
    }
    let value = to_value(&node).expect("validated asset has finite numbers");
    Ok(build_ui_asset(&value))
}
