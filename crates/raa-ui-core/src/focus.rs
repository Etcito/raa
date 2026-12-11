//! Port of uaa `src/focus/focus.ts`: keyboard focus traversal (rules 1 to 5).
use crate::doc_types::{ListDirection, NavDir, Screen, Widget, WidgetType};
use crate::fast_hash::FastMap;
use crate::layout::{LayoutResult, Rect};
use std::collections::HashMap;
use std::hash::BuildHasher;

/// The runtime flags of a widget, owned by the host state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WidgetFlags {
    pub visible: bool,
    pub disabled: bool,
}

/// The document's `disabled` of a button or a version 4 option widget (uaa `docDisabled`).
pub fn doc_disabled(w: &Widget) -> bool {
    (w.kind == WidgetType::Button || w.kind.is_option()) && w.disabled == Some(true)
}

/// Buttons, option widgets (toggle, stepper, slider, keycapture), and badges with an action, that are visible and not disabled.
pub fn is_focusable(w: &Widget, f: WidgetFlags) -> bool {
    if !f.visible || f.disabled {
        return false;
    }
    match w.kind {
        WidgetType::Button
        | WidgetType::Toggle
        | WidgetType::Stepper
        | WidgetType::Slider
        | WidgetType::KeyCapture => true,
        WidgetType::Badge => w.action.is_some(),
        _ => false,
    }
}

struct Entry<'a> {
    widget: &'a Widget,
    parent: Option<&'a Widget>,
}

struct Walk<'a> {
    entries: FastMap<&'a str, Entry<'a>>,
    order: Vec<&'a Widget>,
}

fn walk<'a>(screen: &'a Screen) -> Walk<'a> {
    fn visit<'a>(
        ws: &'a [Widget],
        parent: Option<&'a Widget>,
        entries: &mut FastMap<&'a str, Entry<'a>>,
        order: &mut Vec<&'a Widget>,
    ) {
        for w in ws {
            entries.insert(w.id.as_str(), Entry { widget: w, parent });
            order.push(w);
            if !w.children.is_empty() {
                visit(&w.children, Some(w), entries, order);
            }
        }
    }
    let mut entries = FastMap::default();
    let mut order = Vec::new();
    visit(&screen.widgets, None, &mut entries, &mut order);
    Walk { entries, order }
}

/// The host flags, or the document defaults when the host gave none.
fn flags_of<S: BuildHasher>(w: &Widget, flags: &HashMap<String, WidgetFlags, S>) -> WidgetFlags {
    flags.get(&w.id).copied().unwrap_or(WidgetFlags {
        visible: true,
        disabled: doc_disabled(w),
    })
}

/// screen.initialFocus when focusable, else the first focusable in document order.
pub fn initial_focus<S: BuildHasher>(
    screen: &Screen,
    flags: &HashMap<String, WidgetFlags, S>,
) -> Option<String> {
    let all = walk(screen);
    if let Some(initial) = &screen.initial_focus
        && let Some(e) = all.entries.get(initial.as_str())
        && is_focusable(e.widget, flags_of(e.widget, flags))
    {
        return Some(e.widget.id.clone());
    }
    for e in all.order {
        if is_focusable(e, flags_of(e, flags)) {
            return Some(e.id.clone());
        }
    }
    None
}

/// The indices of `group` visited from `at` when travelling by `step`.
fn travel(group: &[usize], at: usize, step: i32, wrap: bool) -> Vec<usize> {
    let k = group
        .iter()
        .position(|&x| x == at)
        .map(|i| i as i32)
        .unwrap_or(-1);
    let mut out = Vec::new();
    let len = group.len() as i32;
    for i in 1..len {
        let mut j = k + step * i;
        if j < 0 || j >= len {
            if !wrap {
                break;
            }
            j = (j + len) % len;
        }
        out.push(group[j as usize]);
    }
    out
}

fn range(start: i32, stride: i32, end: i32) -> Vec<usize> {
    let mut r = Vec::new();
    let mut i = start;
    while i < end {
        r.push(i as usize);
        i += stride;
    }
    r
}

/// Rule 3: the next focusable item of the list along dir, or null at an end.
fn in_list(
    list: &Widget,
    items: &[&Widget],
    from: &str,
    dir: NavDir,
    ok: &dyn Fn(&Widget) -> bool,
) -> Option<String> {
    let at = items.iter().position(|w| w.id == from)?;
    let n = items.len() as i32;
    let step: i32 = if dir == NavDir::Down || dir == NavDir::Right {
        1
    } else {
        -1
    };
    let horizontal = dir == NavDir::Left || dir == NavDir::Right;
    let group: Vec<usize>;
    if let Some(cols) = list.columns {
        let cols = cols as i32;
        if horizontal {
            let row0 = (at as i32 / cols) * cols;
            group = range(row0, 1, (row0 + cols).min(n));
        } else {
            group = range(at as i32 % cols, cols, n);
        }
    } else {
        if horizontal != (list.direction == Some(ListDirection::Horizontal)) {
            return None;
        }
        group = range(0, 1, n);
    }
    let list_wrap = list.wrap;
    for i in travel(&group, at, step, list_wrap) {
        if ok(items[i]) {
            return Some(items[i].id.clone());
        }
    }
    None
}

const UNIT: [(f64, f64); 4] = [(0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)];

/// Rule 4: the best-scoring focusable rect in direction dir (screen y down).
fn spatial(src: Rect, dir: NavDir, candidates: &[(&str, Rect)]) -> Option<String> {
    let (ux, uy) = UNIT[dir.index()];
    let cx = src.x + src.w / 2.0;
    let cy = src.y + src.h / 2.0;
    let mut best: Option<String> = None;
    let mut best_score = f64::INFINITY;
    for (id, c) in candidates {
        let dx = c.x + c.w / 2.0 - cx;
        let dy = c.y + c.h / 2.0 - cy;
        let along = dx * ux + dy * uy;
        if along.partial_cmp(&1.0) != Some(std::cmp::Ordering::Greater) {
            continue;
        }
        let overlap = if ux != 0.0 {
            c.y < src.y + src.h && src.y < c.y + c.h
        } else {
            c.x < src.x + src.w && src.x < c.x + c.w
        };
        let score = along
            + if overlap {
                0.0
            } else {
                2.0 * (dx * uy - dy * ux).abs()
            };
        // Strictly smaller: candidates come in document order, so ties keep the first.
        if score < best_score {
            best_score = score;
            best = Some((*id).to_string());
        }
    }
    best
}

/// The widget that gets the focus when moving from `from` in direction dir (rules 1 to 5).
pub fn next_focus<S: BuildHasher>(
    screen: &Screen,
    layout: &LayoutResult,
    flags: &HashMap<String, WidgetFlags, S>,
    from: Option<&str>,
    dir: NavDir,
) -> Option<String> {
    // Rule 1.
    let from = match from {
        None => return initial_focus(screen, flags),
        Some(f) => f,
    };
    let all = walk(screen);
    let ok =
        |w: &Widget| -> bool { layout.rects.has(&w.id) && is_focusable(w, flags_of(w, flags)) };
    let entry = all.entries.get(from)?;
    // Rule 2.
    if let Some(target) = &entry.widget.nav[dir.index()]
        && let Some(t) = all.entries.get(target.as_str())
        && ok(t.widget)
    {
        return Some(t.widget.id.clone());
    }
    // Rule 3.
    if let Some(parent) = entry.parent
        && parent.kind == WidgetType::List
    {
        let items: Vec<&Widget> = parent
            .children
            .iter()
            .filter(|w| layout.rects.has(&w.id))
            .collect();
        if let Some(hit) = in_list(parent, &items, from, dir, &ok) {
            return Some(hit);
        }
    }
    // Rule 4.
    if let Some(src) = layout.rects.get(from) {
        let mut candidates: Vec<(&str, Rect)> = Vec::new();
        for e in &all.order {
            let rect = layout.rects.get(&e.id);
            if e.id != from
                && let Some(rect) = rect
                && ok(e)
            {
                candidates.push((e.id.as_str(), *rect));
            }
        }
        if let Some(hit) = spatial(*src, dir, &candidates) {
            return Some(hit);
        }
    }
    // Rule 5: focus stays.
    None
}
