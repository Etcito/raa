//! Port of uaa `src/layout/mapping.ts`: artwork metres (y up) <-> CSS px (y down).
use crate::asset_types::NineSlice;
use crate::common::{Box2, Vec2};
use crate::layout::Rect;

/// dp per artwork metre (S1).
const DP_PER_METRE: f64 = 1000.0;

/// Artwork metres (y up) <-> CSS px (y down) for one widget rect.
#[derive(Debug, Clone, PartialEq)]
pub struct AssetMapping {
    uniform: bool,
    uniform_s: f64,
    fcx: f64,
    fcy: f64,
    cx: f64,
    cy: f64,
    fx0: f64,
    fy1: f64,
    rect: Rect,
    ax: Option<BandAxis>,
    ay: Option<BandAxis>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct BandAxis {
    size: f64,
    lead: f64,
    trail: f64,
    length: f64,
    s_edge: f64,
    l: f64,
    r: f64,
    s_mid: f64,
}

fn band_axis(size: f64, lead: f64, trail: f64, length: f64, k: f64) -> BandAxis {
    let span = length.max(0.0);
    let fixed = (lead + trail) * k;
    let f = if fixed > 0.0 {
        (span / fixed).min(1.0)
    } else {
        1.0
    };
    let s_edge = k * f;
    let l = lead * s_edge;
    let r = trail * s_edge;
    let mid_art = size - lead - trail;
    let mid_px = length - l - r;
    let s_mid = if mid_art > 0.0 { mid_px / mid_art } else { 0.0 };
    BandAxis {
        size,
        lead,
        trail,
        length,
        s_edge,
        l,
        r,
        s_mid,
    }
}

impl BandAxis {
    fn fwd(&self, u: f64) -> f64 {
        if u < self.lead {
            return u * self.s_edge;
        }
        if u > self.size - self.trail {
            return self.length - (self.size - u) * self.s_edge;
        }
        self.l + (u - self.lead) * self.s_mid
    }
    fn inv(&self, d: f64) -> f64 {
        if d < self.l {
            return d / self.s_edge;
        }
        if d > self.length - self.r {
            return self.size - (self.length - d) / self.s_edge;
        }
        if self.s_mid > 0.0 {
            self.lead + (d - self.l) / self.s_mid
        } else {
            self.lead
        }
    }
    fn slope(&self, u: f64) -> f64 {
        if u < self.lead || u > self.size - self.trail {
            self.s_edge
        } else {
            self.s_mid
        }
    }
}

impl AssetMapping {
    pub fn to_px(&self, p: Vec2) -> Vec2 {
        if self.uniform {
            [
                self.cx + (p[0] - self.fcx) * self.uniform_s,
                self.cy - (p[1] - self.fcy) * self.uniform_s,
            ]
        } else {
            let ax = self.ax.as_ref().expect("ax");
            let ay = self.ay.as_ref().expect("ay");
            [
                self.rect.x + ax.fwd(p[0] - self.fx0),
                self.rect.y + ay.fwd(self.fy1 - p[1]),
            ]
        }
    }
    pub fn to_art(&self, q: Vec2) -> Vec2 {
        if self.uniform {
            [
                self.fcx + (q[0] - self.cx) / self.uniform_s,
                self.fcy - (q[1] - self.cy) / self.uniform_s,
            ]
        } else {
            let ax = self.ax.as_ref().expect("ax");
            let ay = self.ay.as_ref().expect("ay");
            [
                self.fx0 + ax.inv(q[0] - self.rect.x),
                self.fy1 - ay.inv(q[1] - self.rect.y),
            ]
        }
    }
    /// px per metre: the smaller axis scale at p.
    pub fn scale_at(&self, p: Vec2) -> f64 {
        if self.uniform {
            self.uniform_s
        } else {
            let ax = self.ax.as_ref().expect("ax");
            let ay = self.ay.as_ref().expect("ay");
            ax.slope(p[0] - self.fx0).min(ay.slope(self.fy1 - p[1]))
        }
    }
    pub fn uniform(&self) -> bool {
        self.uniform
    }
}

/// The mapping from an asset frame (metres, y up) into a rect (CSS px, y down).
pub fn asset_mapping(
    frame: Box2,
    nine_slice: Option<NineSlice>,
    rect: Rect,
    dp_to_px: f64,
) -> AssetMapping {
    let [fx0, fy0] = frame.min;
    let [fx1, fy1] = frame.max;
    let fw = fx1 - fx0;
    let fh = fy1 - fy0;

    if nine_slice.is_none() {
        let s = (rect.w / fw).min(rect.h / fh);
        let fcx = (fx0 + fx1) / 2.0;
        let fcy = (fy0 + fy1) / 2.0;
        let cx = rect.x + rect.w / 2.0;
        let cy = rect.y + rect.h / 2.0;
        return AssetMapping {
            uniform: true,
            uniform_s: s,
            fcx,
            fcy,
            cx,
            cy,
            fx0,
            fy1,
            rect,
            ax: None,
            ay: None,
        };
    }

    let ns = nine_slice.expect("nine slice");
    let k = dp_to_px * DP_PER_METRE;
    let ax = band_axis(fw, ns.l, ns.r, rect.w, k);
    // y: artwork y up, rect y down, so the leading band is the top one.
    let ay = band_axis(fh, ns.t, ns.b, rect.h, k);
    AssetMapping {
        uniform: false,
        uniform_s: 0.0,
        fcx: 0.0,
        fcy: 0.0,
        cx: 0.0,
        cy: 0.0,
        fx0,
        fy1,
        rect,
        ax: Some(ax),
        ay: Some(ay),
    }
}

/// A box in artwork metres mapped to a normalised px rect.
pub fn slot_box_px(m: &AssetMapping, bx: &Box2) -> Rect {
    let a = m.to_px(bx.min);
    let b = m.to_px(bx.max);
    Rect {
        x: a[0].min(b[0]),
        y: a[1].min(b[1]),
        w: (b[0] - a[0]).abs(),
        h: (b[1] - a[1]).abs(),
    }
}
