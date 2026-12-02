//! f32 vector and quaternion helpers of the layered evaluator: `+ - * /` and `sqrt` only, fixed order.
//! Quaternions are `[x, y, z, w]`.

pub type V3 = [f32; 3];
pub type Q = [f32; 4];

pub const QID: Q = [0.0, 0.0, 0.0, 1.0];

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn scale(a: V3, s: f32) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn lerp3(a: V3, b: V3, u: f32) -> V3 {
    [
        a[0] + (b[0] - a[0]) * u,
        a[1] + (b[1] - a[1]) * u,
        a[2] + (b[2] - a[2]) * u,
    ]
}
pub fn clamp(x: f32, lo: f32, hi: f32) -> f32 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}
pub fn qmul(a: Q, b: Q) -> Q {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}
pub fn qconj(q: Q) -> Q {
    [-q[0], -q[1], -q[2], q[3]]
}
/// Unit copy; identity for a (nearly) zero input.
pub fn qnorm(q: Q) -> Q {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 1e-9 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        QID
    }
}
/// Shortest-path normalised lerp: `a` towards `b` by `u`.
pub fn qnlerp(a: Q, b: Q, u: f32) -> Q {
    let d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
    let s = if d < 0.0 { -1.0 } else { 1.0 };
    qnorm([
        a[0] + (s * b[0] - a[0]) * u,
        a[1] + (s * b[1] - a[1]) * u,
        a[2] + (s * b[2] - a[2]) * u,
        a[3] + (s * b[3] - a[3]) * u,
    ])
}
