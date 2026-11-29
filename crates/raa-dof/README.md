# raa-dof

Depth of field for the lit renderer (S12 `dof`, order 110; DOF values).

## Public items

- `DofDesc { focus_distance_m, f_stop, focal_length_mm, autofocus, max_coc_pct, focus_mode }` with
  `Default`: focus 10 m (manual only), f/2.8, `max_coc_pct: 2.2` (percent of the viewport
  height), `focus_mode: Center`. `focal_length_mm` (50) is used only until a camera is set: the
  pass derives the focal length from the camera projection every frame (`f = 18 mm * proj[1][1]`,
  the 36 mm sensor height). `autofocus` is an optional screen UV of `Center` focus (none is the
  screen centre).
- `FocusMode { Manual, Center, Target }`: the manual distance, the GPU depth under the centre, or
  the world point of `DofHandle::set_focus_target` (the centre while there is none).
- `DofDesc::validate` refuses with `RaaError::FrameGraph { code: "post.invalid" }`, and the
  message names the field: every value must be finite, `focus_distance_m` must exceed the
  focal length in metres, `f_stop` is in `[0.7, 64]`, `focal_length_mm` in `[8, 600]`,
  `autofocus` in `[0, 1]`, and `max_coc_pct` in `(0, 10]`.
- `coc_px(z, &DofDesc, viewport_h) -> f32`: the signed thin-lens circle of confusion in
  pixels. It is negative in front of the focus plane and positive behind it, and is clamped
  to `+-max_coc_pct / 100 * viewport_h`. A non-finite or non-positive `z` returns 0.
- `max_coc_px_at`, `pct_from_legacy_px` (`px / 1080 * 100`), `focal_length_from_proj_y`.
- `SENSOR_WIDTH_MM` (36) and `REFERENCE_VIEWPORT_H` (1080, the reference of the legacy pixel
  blur size), the constants the formulas use.
- `DofFeature` and `DofHandle` (including `set_camera`) arrive with the feature task; they
  install the `dof` pass (autofocus readback, tile max/min CoC dilation, half-res near/far
  prefilter, spiral gather, bilateral composite) and are not part of this skeleton.
- `POST_INVALID` is the `post.invalid` code.

## Circle of confusion

The 36 mm sensor is mapped onto the viewport height, so the same lens and f-stop give the
same relative blur at any resolution:

```text
A      = f / N                              aperture diameter (m)
coc_mm = A * f * (z - s) / (z * (s - f))    signed CoC on the sensor (mm)
px     = coc_mm / 36 * viewport_h
```

`f` is the focal length in metres, `N` the f-number, `s` the focus distance and `z` the
sample depth in metres. Reducing `f_stop` widens the aperture and grows `|coc|`. The clamp
is expressed at 720p: 1440 pixels of viewport height double the pixel limit.

## Test

`cargo test -p raa-dof`: `tests/coc.rs` checks the defaults and every refusal code, zero CoC
at the focus distance, the sign of the layers, growth with a wider aperture, the 36 mm
mapping, and the clamp scaling with viewport height.
