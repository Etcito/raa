//! Depth-of-field description, validation (`post.invalid`) and the thin-lens CoC.

use raa_core::RaaError;

/// Refusal code of invalid depth-of-field settings.
pub const POST_INVALID: &str = "post.invalid";

/// Sensor width in millimetres the thin-lens circle of confusion is mapped onto.
pub const SENSOR_WIDTH_MM: f32 = 36.0;

/// Viewport height the legacy pixel blur size (`maxCoc`, S12 24 px) is converted at when a
/// document that still carries it is migrated to `max_coc_pct` (`px / 1080 * 100`).
pub const REFERENCE_VIEWPORT_H: f32 = 1080.0;

/// Largest circle of confusion in pixels of a viewport `viewport_h` pixels high: the blur
/// size is a percentage of the height, so every resolution gets the same relative blur.
pub fn max_coc_px_at(pct: f32, viewport_h: f32) -> f32 {
    pct / 100.0 * viewport_h
}

/// Legacy `maxCoc` pixels to `max_coc_pct` (percent of the viewport height).
pub fn pct_from_legacy_px(px: f32) -> f32 {
    px / REFERENCE_VIEWPORT_H * 100.0
}

/// Where the focal plane comes from.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FocusMode {
    /// `focus_distance_m` as written.
    Manual,
    /// The scene depth under the screen centre (or the `autofocus` point), read from the
    /// depth buffer on the GPU and eased over a few frames.
    Center,
    /// The world point the host gave `DofHandle::set_focus_target` (centre while there is none).
    Target,
}

impl FocusMode {
    /// The catalog option names.
    pub const NAMES: [&'static str; 3] = ["center", "target", "manual"];

    pub fn name(self) -> &'static str {
        match self {
            FocusMode::Manual => "manual",
            FocusMode::Center => "center",
            FocusMode::Target => "target",
        }
    }

    pub fn from_name(name: &str) -> Option<FocusMode> {
        match name {
            "manual" => Some(FocusMode::Manual),
            "center" => Some(FocusMode::Center),
            "target" => Some(FocusMode::Target),
            _ => None,
        }
    }
}

/// Focal length in millimetres of a vertical field of view, on the 36 mm sensor height the
/// CoC maps onto the viewport height: `f = 18 / tan(fov / 2)`. From a projection matrix,
/// `proj[1][1] = 1 / tan(fov / 2)`, so `f = 18 * proj[1][1]`.
pub fn focal_length_from_proj_y(proj_y_scale: f32) -> f32 {
    SENSOR_WIDTH_MM * 0.5 * proj_y_scale
}

/// Depth-of-field parameters.
///
/// `Default` is DOF: focus on the screen centre (10 m while manual), f/2.8, at most 2.2 % of
/// the viewport height of CoC. The lens follows the camera: the pass derives the focal
/// length from the projection every frame, `focal_length_mm` is only the value used while
/// no camera is set.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct DofDesc {
    /// Focus distance in metres.
    pub focus_distance_m: f32,
    /// Aperture f-number `N` in `[0.7, 64]` (smaller = wider aperture = more blur).
    pub f_stop: f32,
    /// Focal length in millimetres, in `[8, 600]`.
    pub focal_length_mm: f32,
    /// Optional screen sample (UV, `x` right, `y` down, each in `[0, 1]`) of `Center` focus;
    /// `None` is the screen centre.
    pub autofocus: Option<[f32; 2]>,
    /// CoC clamp in percent of the viewport height, in `(0, 10]`.
    pub max_coc_pct: f32,
    /// Where the focal plane comes from.
    pub focus_mode: FocusMode,
}

impl Default for DofDesc {
    fn default() -> Self {
        DofDesc {
            focus_distance_m: 10.0,
            f_stop: 2.8,
            focal_length_mm: 50.0,
            autofocus: None,
            max_coc_pct: 2.2,
            focus_mode: FocusMode::Center,
        }
    }
}

impl DofDesc {
    /// Refuses with `post.invalid`, naming the offending field; every value must be finite
    /// and the focus distance must exceed the focal length in metres.
    pub fn validate(&self) -> Result<(), RaaError> {
        finite("focus_distance_m", self.focus_distance_m)?;
        finite("f_stop", self.f_stop)?;
        finite("focal_length_mm", self.focal_length_mm)?;
        finite("max_coc_pct", self.max_coc_pct)?;

        let focal_m = self.focal_length_mm / 1000.0;
        if self.focus_distance_m <= focal_m {
            return Err(invalid(format!(
                "`focus_distance_m` must be greater than the focal length ({focal_m} m), got {}",
                self.focus_distance_m
            )));
        }
        if !(0.7..=64.0).contains(&self.f_stop) {
            return Err(invalid(format!(
                "`f_stop` must be in [0.7, 64], got {}",
                self.f_stop
            )));
        }
        if !(8.0..=600.0).contains(&self.focal_length_mm) {
            return Err(invalid(format!(
                "`focal_length_mm` must be in [8, 600], got {}",
                self.focal_length_mm
            )));
        }
        if !(self.max_coc_pct > 0.0 && self.max_coc_pct <= 10.0) {
            return Err(invalid(format!(
                "`max_coc_pct` must be in (0, 10], got {}",
                self.max_coc_pct
            )));
        }
        if let Some(uv) = self.autofocus {
            for (axis, v) in ["x", "y"].into_iter().zip(uv) {
                if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                    return Err(invalid(format!(
                        "`autofocus[{axis}]` must be finite and in [0, 1], got {v}"
                    )));
                }
            }
        }
        Ok(())
    }
}

fn finite(field: &str, v: f32) -> Result<(), RaaError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(invalid(format!("`{field}` must be finite, got {v}")))
    }
}

fn invalid(message: String) -> RaaError {
    RaaError::FrameGraph {
        code: POST_INVALID,
        message,
    }
}

/// Signed circle of confusion in pixels at `viewport_h`.
///
/// Thin lens with a 36 mm sensor mapped onto the viewport height:
///
/// ```text
/// A      = f / N                              aperture diameter (m)
/// coc_mm = A * f * (z - s) / (z * (s - f))    signed CoC on the sensor (mm)
/// px     = coc_mm / 36 * viewport_h
/// ```
///
/// with `f` the focal length in metres, `N` the f-number, `s` the focus distance and `z`
/// the depth of the sample in metres. The result is negative in front of the focus plane
/// (the near layer) and positive behind it (the far layer), and is clamped to
/// `+-max_coc_pct / 100 * viewport_h`. A non-finite or non-positive `z`, or a description
/// the formula cannot use (focus not beyond the focal point), returns 0.
pub fn coc_px(z: f32, d: &DofDesc, viewport_h: f32) -> f32 {
    if !z.is_finite() || z <= 0.0 {
        return 0.0;
    }
    if !viewport_h.is_finite() || viewport_h <= 0.0 {
        return 0.0;
    }
    if !(d.focus_distance_m.is_finite()
        && d.f_stop.is_finite()
        && d.focal_length_mm.is_finite()
        && d.max_coc_pct.is_finite())
    {
        return 0.0;
    }

    let f_mm = f64::from(d.focal_length_mm);
    let f = f_mm / 1000.0;
    let n = f64::from(d.f_stop);
    let s = f64::from(d.focus_distance_m);
    let z = f64::from(z);
    if f <= 0.0 || n <= 0.0 || s <= f {
        return 0.0;
    }

    let aperture = f / n;
    let coc_mm = aperture * f * (z - s) / (z * (s - f)) * 1000.0;
    let px = coc_mm / f64::from(SENSOR_WIDTH_MM) * f64::from(viewport_h);
    let limit = f64::from(max_coc_px_at(d.max_coc_pct, viewport_h));
    px.clamp(-limit, limit) as f32
}
