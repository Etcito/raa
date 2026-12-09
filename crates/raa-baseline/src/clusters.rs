//! CPU light clusters of the baseline path: the view frustum is cut into `columns x rows` screen
//! tiles and `slices` exponential depth slices; each cluster lists at most `cap` light indices.
//! Lights are inserted in decreasing importance (radiance over squared camera distance), so a full
//! cluster keeps the lights that matter most. The table is an R32Uint texture: column
//! `x + y * columns`, row `slice * (cap + 1) + k`, k 0 = count.

/// Cluster grid and light cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClusterDims {
    pub columns: u32,
    pub rows: u32,
    pub slices: u32,
    pub cap: u32,
}

impl ClusterDims {
    pub fn width(&self) -> u32 {
        self.columns * self.rows
    }
    pub fn height(&self) -> u32 {
        self.slices * (self.cap + 1)
    }
}

/// The camera as the cluster builder sees it (view space looks down -z).
#[derive(Clone, Copy, Debug)]
pub struct ClusterView {
    /// Column-major world-to-view matrix.
    pub view: [[f32; 4]; 4],
    /// tan(fov_y / 2) x aspect and tan(fov_y / 2); for an orthographic camera the half extents.
    pub half: [f32; 2],
    pub ortho: bool,
    pub near: f32,
    pub far: f32,
}

/// One light to cluster: world position, range (infinite for a directional light) and importance.
#[derive(Clone, Copy, Debug)]
pub struct ClusterLight {
    pub index: u32,
    pub position: [f32; 3],
    pub range: f32,
    pub directional: bool,
    pub radiance: f32,
}

/// `ln(far / near)` slice scale written to the frame uniform (`clip.z`).
pub fn slice_scale(dims: &ClusterDims, near: f32, far: f32) -> f32 {
    dims.slices as f32 / (far / near).max(1.0001).ln()
}

fn transform(m: &[[f32; 4]; 4], p: [f32; 3]) -> [f32; 3] {
    let mut out = [0.0; 3];
    for (r, o) in out.iter_mut().enumerate() {
        *o = m[0][r] * p[0] + m[1][r] * p[1] + m[2][r] * p[2] + m[3][r];
    }
    out
}

/// Fills `out` (resized to `width * height`) and returns the number of light references stored.
pub fn build(
    dims: &ClusterDims,
    view: &ClusterView,
    lights: &mut [ClusterLight],
    out: &mut Vec<u32>,
) -> u32 {
    let (w, h) = (dims.width() as usize, dims.height() as usize);
    out.clear();
    out.resize(w * h, 0);
    let camera_to = |l: &ClusterLight| {
        let p = transform(&view.view, l.position);
        p[0] * p[0] + p[1] * p[1] + p[2] * p[2]
    };
    lights.sort_by(|a, b| {
        let ia = a.radiance / camera_to(a).max(1.0);
        let ib = b.radiance / camera_to(b).max(1.0);
        ib.total_cmp(&ia)
    });
    let near = view.near.max(1e-3);
    let scale = slice_scale(dims, near, view.far);
    let slice_of = |d: f32| -> i32 {
        ((d.max(near) / near).ln() * scale)
            .floor()
            .clamp(0.0, (dims.slices - 1) as f32) as i32
    };
    let mut refs = 0;
    let stride = dims.cap as usize + 1;
    for l in lights.iter() {
        let (x0, x1, y0, y1, s0, s1);
        if l.directional {
            (x0, x1, y0, y1) = (0, dims.columns as i32 - 1, 0, dims.rows as i32 - 1);
            (s0, s1) = (0, dims.slices as i32 - 1);
        } else {
            let c = transform(&view.view, l.position);
            let r = l.range;
            if !(r > 0.0) || c[2] - r >= -near || -c[2] - r > view.far {
                continue;
            }
            let (mut nx0, mut nx1, mut ny0, mut ny1) = (1.0f32, -1.0f32, 1.0f32, -1.0f32);
            if !view.ortho && c[2] + r > -near {
                (nx0, nx1, ny0, ny1) = (-1.0, 1.0, -1.0, 1.0);
            } else {
                for k in 0..8 {
                    let px = c[0] + if k & 1 == 0 { -r } else { r };
                    let py = c[1] + if k & 2 == 0 { -r } else { r };
                    let pz = (c[2] + if k & 4 == 0 { -r } else { r }).min(-near);
                    let (sx, sy) = if view.ortho {
                        (px / view.half[0], py / view.half[1])
                    } else {
                        (px / (-pz * view.half[0]), py / (-pz * view.half[1]))
                    };
                    nx0 = nx0.min(sx);
                    nx1 = nx1.max(sx);
                    ny0 = ny0.min(sy);
                    ny1 = ny1.max(sy);
                }
            }
            if nx1 < -1.0 || nx0 > 1.0 || ny1 < -1.0 || ny0 > 1.0 {
                continue;
            }
            let tile = |v: f32, n: u32| {
                ((v * 0.5 + 0.5) * n as f32)
                    .floor()
                    .clamp(0.0, (n - 1) as f32) as i32
            };
            x0 = tile(nx0, dims.columns);
            x1 = tile(nx1, dims.columns);
            // Rows count from the top of the screen (ndc y = +1).
            y0 = tile(-ny1, dims.rows);
            y1 = tile(-ny0, dims.rows);
            s0 = slice_of(-c[2] - r);
            s1 = slice_of(-c[2] + r);
        }
        for s in s0..=s1 {
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let column = x as usize + y as usize * dims.columns as usize;
                    let base = s as usize * stride;
                    let count = out[base * w + column] as usize;
                    if count < dims.cap as usize {
                        out[(base + 1 + count) * w + column] = l.index;
                        out[base * w + column] = count as u32 + 1;
                        refs += 1;
                    }
                }
            }
        }
    }
    refs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view() -> ClusterView {
        // Identity view: camera at the origin looking down -z, 90 degree fov, square.
        ClusterView {
            view: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            half: [1.0, 1.0],
            ortho: false,
            near: 0.1,
            far: 100.0,
        }
    }

    const DIMS: ClusterDims = ClusterDims {
        columns: 4,
        rows: 4,
        slices: 8,
        cap: 2,
    };

    fn light(index: u32, position: [f32; 3], range: f32, radiance: f32) -> ClusterLight {
        ClusterLight {
            index,
            position,
            range,
            directional: false,
            radiance,
        }
    }

    fn count(out: &[u32], x: usize, y: usize, s: usize) -> u32 {
        out[s * 3 * 16 + x + y * 4]
    }

    #[test]
    fn a_small_light_lands_only_in_its_clusters() {
        let mut out = Vec::new();
        // Up and to the right of the view axis, 10 m away, radius 1.
        let mut lights = [light(5, [4.0, 4.0, -10.0], 1.0, 1.0)];
        let refs = build(&DIMS, &view(), &mut lights, &mut out);
        assert!(refs > 0);
        let s = ((10.0f32 / 0.1).ln() * slice_scale(&DIMS, 0.1, 100.0)).floor() as usize;
        assert_eq!(count(&out, 2, 1, s), 1, "top right of centre");
        assert_eq!(out[(s * 3 + 1) * 16 + 2 + 4], 5);
        assert_eq!(count(&out, 0, 3, s), 0, "bottom left stays empty");
        assert_eq!(count(&out, 2, 1, 0), 0, "near slice stays empty");
    }

    #[test]
    fn lights_behind_the_camera_are_skipped_and_the_cap_keeps_the_brightest() {
        let mut out = Vec::new();
        let mut lights = [
            light(1, [0.0, 0.0, 5.0], 1.0, 100.0),
            light(2, [0.0, 0.0, -10.0], 50.0, 1.0),
            light(3, [0.0, 0.0, -10.0], 50.0, 3.0),
            light(4, [0.0, 0.0, -10.0], 50.0, 2.0),
        ];
        build(&DIMS, &view(), &mut lights, &mut out);
        let row = |k: usize| out[(4 * 3 + k) * 16 + 1 + 4];
        assert_eq!(row(0), 2);
        assert_eq!([row(1), row(2)], [3, 4]);
    }
}
