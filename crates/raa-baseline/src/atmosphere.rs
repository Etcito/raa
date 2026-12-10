//! The full engine's physical sky (raa-sky `atmosphere.wgsl` / `atmosphere_luts.wgsl`, after Hillaire 2020) reduced to the
//! three colours of the baseline sky gradient. The same atmosphere (radii, Rayleigh, Mie, ozone, ground albedo of the `day`
//! preset), the same transmittance and multiple-scattering tables and the same single + multiple scattering march along the
//! view ray are evaluated once on the CPU for a table of sun elevations; a frame interpolates the table. The result is the
//! sky radiance per unit of sun illuminance, as the full engine's sky-view table: the renderer multiplies it by the sun's
//! intensity like `raa_physical_sky_clear` multiplies by the daylight intensity, so both paths go through the same exposure
//! and tone curve. A gradient cannot hold the sun-side Mie glow: the horizon colour is the average over every azimuth.

use std::sync::OnceLock;

const PI: f32 = std::f32::consts::PI;
const GROUND_KM: f32 = 6360.0;
const TOP_KM: f32 = 6460.0;
const RAYLEIGH: [f32; 3] = [5.802e-3, 13.558e-3, 33.1e-3];
const RAYLEIGH_SCALE_KM: f32 = 8.0;
const MIE_SCATTERING: f32 = 14.0e-3;
const MIE_ABSORPTION: f32 = 4.40e-3;
const MIE_SCALE_KM: f32 = 1.6;
const MIE_G: f32 = 0.8;
const OZONE: [f32; 3] = [0.650e-3, 1.881e-3, 0.085e-3];
const GROUND_ALBEDO: f32 = 0.3;
/// The viewer: 2 m above the ground (raa-sky `atmospheric_radius_km` of a standing camera).
const VIEWER_KM: f32 = GROUND_KM + 0.002;

const TRANS_W: usize = 64;
const TRANS_H: usize = 32;
const MS_W: usize = 16;
const MS_H: usize = 8;
/// Sun elevations of the table: -12 to 90 degrees.
const TABLE_MIN_DEG: f32 = -12.0;
const TABLE_STEP_DEG: f32 = 2.0;
const TABLE_LEN: usize = 52;
/// Elevations (degrees) the gradient's exponent is fitted on.
const FIT_DEG: [f32; 5] = [4.0, 10.0, 20.0, 35.0, 55.0];
const AZIMUTHS: usize = 8;

type Rgb = [f32; 3];

fn add(a: Rgb, b: Rgb) -> Rgb {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn mul(a: Rgb, b: Rgb) -> Rgb {
    [a[0] * b[0], a[1] * b[1], a[2] * b[2]]
}
fn scale(a: Rgb, k: f32) -> Rgb {
    [a[0] * k, a[1] * k, a[2] * k]
}
fn exp3(a: Rgb) -> Rgb {
    [(-a[0]).exp(), (-a[1]).exp(), (-a[2]).exp()]
}
fn dot(a: Rgb, b: Rgb) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn len(a: Rgb) -> f32 {
    dot(a, a).sqrt()
}
fn luma(c: Rgb) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// (Rayleigh scattering, Mie scattering, extinction) at `h` km.
fn medium(h: f32) -> (Rgb, f32, Rgb) {
    let h = h.max(0.0);
    let rayleigh = scale(RAYLEIGH, (-h / RAYLEIGH_SCALE_KM).exp());
    let mie_density = (-h / MIE_SCALE_KM).exp();
    let mie = MIE_SCATTERING * mie_density;
    let ozone = scale(OZONE, (1.0 - (h - 25.0).abs() / 15.0).max(0.0));
    let e = mie + MIE_ABSORPTION * mie_density;
    (rayleigh, mie, add(add(rayleigh, [e; 3]), ozone))
}

fn ray_sphere(o: Rgb, d: Rgb, radius: f32) -> f32 {
    let b = dot(o, d);
    let c = dot(o, o) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return -1.0;
    }
    let root = disc.sqrt();
    if -b - root > 0.0 {
        -b - root
    } else if -b + root > 0.0 {
        -b + root
    } else {
        -1.0
    }
}

fn integrate(e: Rgb, dt: f32) -> Rgb {
    [0, 1, 2].map(|k| (1.0 - (-e[k] * dt).exp()) / e[k].max(1e-4))
}

fn rayleigh_phase(c: f32) -> f32 {
    3.0 * (1.0 + c * c) / (16.0 * PI)
}

fn mie_phase(c: f32) -> f32 {
    let g = MIE_G;
    let k = 3.0 / (8.0 * PI) * (1.0 - g * g) / (2.0 + g * g);
    let d = (1.0 + g * g - 2.0 * g * c).max(1e-4);
    k * (1.0 + c * c) / (d * d.sqrt())
}

/// Bruneton's (radius, mu) <-> uv mapping of the transmittance table (`raa_atmosphere_transmittance_uv`).
fn trans_uv(r: f32, mu: f32) -> (f32, f32) {
    let h = (TOP_KM * TOP_KM - GROUND_KM * GROUND_KM).sqrt();
    let r = r.clamp(GROUND_KM, TOP_KM);
    let mu = mu.clamp(-1.0, 1.0);
    let rho = (r * r - GROUND_KM * GROUND_KM).max(0.0).sqrt();
    let disc = r * r * (mu * mu - 1.0) + TOP_KM * TOP_KM;
    let d = (-r * mu + disc.max(0.0).sqrt()).max(0.0);
    let d_min = TOP_KM - r;
    let d_max = rho + h;
    ((d - d_min) / (d_max - d_min).max(1e-4), rho / h)
}

fn trans_params(u: f32, v: f32) -> (f32, f32) {
    let h = (TOP_KM * TOP_KM - GROUND_KM * GROUND_KM).sqrt();
    let rho = h * v;
    let r = (rho * rho + GROUND_KM * GROUND_KM).sqrt();
    let d_min = TOP_KM - r;
    let d_max = rho + h;
    let d = d_min + u * (d_max - d_min);
    let mu = if d > 1e-4 {
        ((h * h - rho * rho - d * d) / (2.0 * r * d).max(1e-4)).clamp(-1.0, 1.0)
    } else {
        1.0
    };
    (r, mu)
}

fn bilinear(table: &[Rgb], w: usize, h: usize, u: f32, v: f32) -> Rgb {
    let x = (u.clamp(0.0, 1.0) * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let y = (v.clamp(0.0, 1.0) * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let at = |i: usize, j: usize| table[j * w + i];
    let top = add(scale(at(x0, y0), 1.0 - fx), scale(at(x1, y0), fx));
    let bottom = add(scale(at(x0, y1), 1.0 - fx), scale(at(x1, y1), fx));
    add(scale(top, 1.0 - fy), scale(bottom, fy))
}

struct Tables {
    transmittance: Vec<Rgb>,
    multi: Vec<Rgb>,
}

impl Tables {
    fn new() -> Tables {
        // Transmittance: optical depth to the top in 40 steps; a ray into the planet is opaque.
        let mut transmittance = vec![[0.0; 3]; TRANS_W * TRANS_H];
        for j in 0..TRANS_H {
            for i in 0..TRANS_W {
                let (r, mu) = trans_params((i as f32 + 0.5) / TRANS_W as f32, (j as f32 + 0.5) / TRANS_H as f32);
                let o = [0.0, r, 0.0];
                let d = [(1.0 - mu * mu).max(0.0).sqrt(), mu, 0.0];
                transmittance[j * TRANS_W + i] = if ray_sphere(o, d, GROUND_KM) > 0.0 {
                    [0.0; 3]
                } else {
                    let span = ray_sphere(o, d, TOP_KM).max(0.0);
                    let dt = span / 40.0;
                    let mut depth = [0.0; 3];
                    for s in 0..40 {
                        let p = add(o, scale(d, (s as f32 + 0.5) * dt));
                        depth = add(depth, scale(medium(len(p) - GROUND_KM).2, dt));
                    }
                    exp3(depth)
                };
            }
        }
        let mut t = Tables { transmittance, multi: vec![[0.0; 3]; MS_W * MS_H] };
        // Multiple scattering (Hillaire eq. 10): second order over 8x8 sphere directions, 20 steps, geometric series.
        let mut multi = vec![[0.0; 3]; MS_W * MS_H];
        for j in 0..MS_H {
            for i in 0..MS_W {
                let cos_sun = ((i as f32 + 0.5) / MS_W as f32) * 2.0 - 1.0;
                let radius = GROUND_KM + 0.01 + (TOP_KM - GROUND_KM - 0.02) * ((j as f32 + 0.5) / MS_H as f32);
                let o = [0.0, radius, 0.0];
                let sun = [(1.0 - cos_sun * cos_sun).max(0.0).sqrt(), cos_sun, 0.0];
                let (mut second, mut transfer) = ([0.0; 3], [0.0; 3]);
                for a in 0..8 {
                    for b in 0..8 {
                        let ct = 1.0 - 2.0 * (a as f32 + 0.5) / 8.0;
                        let st = (1.0 - ct * ct).max(0.0).sqrt();
                        let phi = 2.0 * PI * (b as f32 + 0.5) / 8.0;
                        let d = [st * phi.cos(), ct, st * phi.sin()];
                        let ground_t = ray_sphere(o, d, GROUND_KM);
                        let hits = ground_t > 0.0;
                        let t_max = if hits { ground_t } else { ray_sphere(o, d, TOP_KM) };
                        if !(t_max > 0.0) {
                            continue;
                        }
                        let dt = t_max / 20.0;
                        let mut through = [1.0; 3];
                        for s in 0..20 {
                            let p = add(o, scale(d, (s as f32 + 0.5) * dt));
                            let (ray, mie, e) = medium(len(p) - GROUND_KM);
                            let sc = add(ray, [mie; 3]);
                            let step = integrate(e, dt);
                            let lit = t.sun_transmittance(p, sun);
                            second = add(second, mul(mul(through, mul(sc, lit)), scale(step, 1.0 / (4.0 * PI))));
                            transfer = add(transfer, mul(through, mul(sc, step)));
                            through = mul(through, exp3(scale(e, dt)));
                        }
                        if hits {
                            let gp = add(o, scale(d, t_max));
                            let n = scale(gp, 1.0 / len(gp));
                            let lit = t.sun_transmittance(gp, sun);
                            second = add(second, scale(mul(through, lit), dot(n, sun).max(0.0) * GROUND_ALBEDO / PI));
                        }
                    }
                }
                let second = scale(second, 1.0 / 64.0);
                let transfer = scale(transfer, 1.0 / 64.0);
                multi[j * MS_W + i] = [0, 1, 2].map(|k| second[k] / (1.0 - transfer[k]).max(1e-4));
            }
        }
        t.multi = multi;
        t
    }

    fn sun_transmittance(&self, p: Rgb, sun: Rgb) -> Rgb {
        let r = len(p).max(1e-3);
        let (u, v) = trans_uv(r, dot(scale(p, 1.0 / r), sun));
        bilinear(&self.transmittance, TRANS_W, TRANS_H, u, v)
    }

    fn multi_scatter(&self, p: Rgb, sun: Rgb) -> Rgb {
        let r = len(p).max(1e-3);
        let cos_sun = dot(scale(p, 1.0 / r), sun).clamp(-1.0, 1.0);
        let u = cos_sun * 0.5 + 0.5;
        let v = ((r - GROUND_KM) / (TOP_KM - GROUND_KM)).clamp(0.0, 1.0);
        bilinear(&self.multi, MS_W, MS_H, u, v)
    }

    /// Radiance along `d` per unit of sun illuminance (the sky-view march: 32 quadratic steps, ground below the horizon).
    fn radiance(&self, d: Rgb, sun: Rgb) -> Rgb {
        let o = [0.0, VIEWER_KM, 0.0];
        let ground_t = ray_sphere(o, d, GROUND_KM);
        let t_max = if ground_t > 0.0 { ground_t } else { ray_sphere(o, d, TOP_KM) };
        if !(t_max > 0.0) {
            return [0.0; 3];
        }
        let c = dot(d, sun).clamp(-1.0, 1.0);
        let (pr, pm) = (rayleigh_phase(c), mie_phase(c));
        let mut through = [1.0; 3];
        let mut radiance = [0.0; 3];
        let mut previous = 0.0;
        for s in 0..32 {
            let f = (s as f32 + 0.5) / 32.0;
            let t = f * f * t_max;
            let dt = t - previous;
            previous = t;
            let p = add(o, scale(d, t));
            let (ray, mie, e) = medium(len(p) - GROUND_KM);
            let lit = self.sun_transmittance(p, sun);
            let single = add(scale(ray, pr), [mie * pm; 3]);
            let ms = mul(self.multi_scatter(p, sun), add(ray, [mie; 3]));
            radiance = add(radiance, mul(mul(through, add(mul(single, lit), ms)), integrate(e, dt)));
            through = mul(through, exp3(scale(e, dt)));
        }
        if ground_t > 0.0 {
            let p = add(o, scale(d, t_max));
            let n = scale(p, 1.0 / len(p));
            let lit = self.sun_transmittance(p, sun);
            radiance = add(radiance, scale(mul(through, lit), dot(n, sun).max(0.0) * GROUND_ALBEDO / PI));
        }
        radiance
    }

    /// Average over the azimuths at elevation `deg` for a sun at elevation `sun_deg`.
    fn ring(&self, deg: f32, sun: Rgb) -> Rgb {
        let (s, c) = deg.to_radians().sin_cos();
        let mut sum = [0.0; 3];
        for a in 0..AZIMUTHS {
            let phi = 2.0 * PI * (a as f32 + 0.5) / AZIMUTHS as f32;
            sum = add(sum, self.radiance([c * phi.cos(), s, c * phi.sin()], sun));
        }
        scale(sum, 1.0 / AZIMUTHS as f32)
    }
}

/// The baseline sky gradient of the physical sky for one sun elevation, per unit of sun illuminance.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyGradient {
    pub zenith: Rgb,
    pub horizon: Rgb,
    pub ground: Rgb,
    /// Exponent of the blend `mix(horizon, zenith, pow(dir.y, k))` that follows the physical profile best.
    pub exponent: f32,
}

fn gradient_at(t: &Tables, sun_deg: f32) -> SkyGradient {
    let (s, c) = sun_deg.to_radians().sin_cos();
    let sun = [c, s, 0.0];
    let zenith = t.radiance([0.0, 1.0, 0.0], sun);
    let horizon = t.ring(0.5, sun);
    let ground = t.ring(-10.0, sun);
    // Least-squares exponent in log space on the luminance profile.
    let (lz, lh) = (luma(zenith), luma(horizon));
    let (mut num, mut den) = (0.0f32, 0.0f32);
    for deg in FIT_DEG {
        let y = deg.to_radians().sin();
        let f = (luma(t.ring(deg, sun)) - lh) / (lz - lh);
        if f > 1e-3 && f < 0.999 && (lz - lh).abs() > 1e-6 {
            let (ly, lf) = (y.ln(), f.ln());
            num += ly * lf;
            den += ly * ly;
        }
    }
    let exponent = if den > 0.0 { (num / den).clamp(0.15, 3.0) } else { 0.5 };
    SkyGradient { zenith, horizon, ground, exponent }
}

fn table() -> &'static [SkyGradient] {
    static TABLE: OnceLock<Vec<SkyGradient>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let t = Tables::new();
        (0..TABLE_LEN).map(|i| gradient_at(&t, TABLE_MIN_DEG + i as f32 * TABLE_STEP_DEG)).collect()
    })
}

/// The physical sky's gradient for a sun at `elevation` (sine of its angle above the horizon), per unit of sun
/// illuminance. The first call builds the table (about 10 ms native); later calls interpolate it.
pub fn physical_gradient(elevation: f32) -> SkyGradient {
    let deg = elevation.clamp(-1.0, 1.0).asin().to_degrees();
    let x = ((deg - TABLE_MIN_DEG) / TABLE_STEP_DEG).clamp(0.0, (TABLE_LEN - 1) as f32);
    let i = (x.floor() as usize).min(TABLE_LEN - 2);
    let f = x - i as f32;
    let (a, b) = (table()[i], table()[i + 1]);
    let mix = |p: Rgb, q: Rgb| [0, 1, 2].map(|k| p[k] + (q[k] - p[k]) * f);
    SkyGradient {
        zenith: mix(a.zenith, b.zenith),
        horizon: mix(a.horizon, b.horizon),
        ground: mix(a.ground, b.ground),
        exponent: a.exponent + (b.exponent - a.exponent) * f,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn day_sky_is_blue_at_the_zenith_and_paler_at_the_horizon() {
        let g = physical_gradient(0.79); // the standard rig's sun, 52.7 degrees
        assert!(g.zenith[2] > g.zenith[0] * 2.0, "{g:?}");
        let sat = |c: Rgb| c[2] / c[0].max(1e-6);
        assert!(sat(g.horizon) < sat(g.zenith), "{g:?}");
        assert!(g.exponent > 0.15 && g.exponent < 3.0);
        for deg in [-6.0f32, 0.0, 5.0, 15.0, 30.0, 52.7, 75.0] {
            let g = physical_gradient(deg.to_radians().sin());
            println!("sun {deg:5.1}: zenith {:?} horizon {:?} ground {:?} k {:.2}", g.zenith, g.horizon, g.ground, g.exponent);
        }
        let night = physical_gradient(-0.2);
        assert!(luma(night.zenith) < luma(g.zenith) * 0.05, "{night:?}");
    }
}
