//! CPU particles of the baseline path: raa-particles' emitter descriptions and deterministic spawn
//! samples, integrated on the CPU (gravity, drag, ground bounce) and drawn as camera-facing quads.
//! The weapon flame jet (`setFlameJet`) is an internal flame emitter that follows the nozzle.

use raa_particles::{EmitterDesc, ParticleKind, spawn_sample};

/// One particle instance as the particle pipeline reads it (4 x vec4, 64 bytes).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ParticleGpu {
    pub center: [f32; 4],
    pub color: [f32; 4],
    pub params: [f32; 4],
    pub velocity: [f32; 4],
}

impl ParticleGpu {
    pub(crate) fn write(&self, out: &mut Vec<u8>) {
        for v in [self.center, self.color, self.params, self.velocity] {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Particle {
    pos: [f32; 3],
    vel: [f32; 3],
    age: f32,
    life: f32,
    size: f32,
    rot: f32,
    color: u32,
}

struct Emitter {
    desc: EmitterDesc,
    particles: Vec<Particle>,
    carry: f32,
    serial: u32,
    burst: u32,
}

impl Emitter {
    fn new(desc: EmitterDesc) -> Self {
        Emitter {
            desc,
            particles: Vec::new(),
            carry: 0.0,
            serial: 0,
            burst: 0,
        }
    }

    fn additive(&self) -> bool {
        matches!(
            self.desc.kind,
            ParticleKind::Flame | ParticleKind::Spark | ParticleKind::Sparkles
        )
    }

    fn step(&mut self, dt: f32, cap: usize, density: f32) {
        let d = &self.desc;
        for p in &mut self.particles {
            p.age += dt;
            let damp = (-d.drag * dt).exp();
            for v in &mut p.vel {
                *v *= damp;
            }
            p.vel[1] -= d.gravity * dt;
            for k in 0..3 {
                p.pos[k] += p.vel[k] * dt;
            }
            if let Some(ground) = d.ground_y {
                if p.pos[1] < ground && p.vel[1] < 0.0 {
                    p.pos[1] = ground;
                    p.vel = [p.vel[0] * 0.7, -p.vel[1] * 0.4, p.vel[2] * 0.7];
                }
            }
        }
        self.particles.retain(|p| p.age < p.life);
        self.carry += d.rate_per_s * dt * density;
        let burst = std::mem::take(&mut self.burst);
        // A thinned burst keeps at least one particle.
        let burst = if density >= 1.0 || burst == 0 {
            burst
        } else {
            ((burst as f32 * density).ceil() as u32).max(1)
        };
        let mut spawn = self.carry.floor() as u32 + burst;
        self.carry -= self.carry.floor();
        let limit = (d.max_particles as usize).min(cap);
        while spawn > 0 && self.particles.len() < limit {
            let s = spawn_sample(d, self.serial);
            self.serial = self.serial.wrapping_add(1);
            self.particles.push(Particle {
                pos: s.position,
                vel: s.velocity,
                age: 0.0,
                life: s.life.max(1e-3),
                size: s.size,
                rot: s.rotation,
                color: s.color_index,
            });
            spawn -= 1;
        }
    }

    fn palette(&self, t: f32, index: u32) -> [f32; 3] {
        let c = &self.desc.colors;
        if c.is_empty() {
            return [1.0; 3];
        }
        match self.desc.kind {
            ParticleKind::Flame | ParticleKind::Spark => {
                let x = t.clamp(0.0, 1.0) * (c.len() - 1) as f32;
                let i = (x.floor() as usize).min(c.len() - 1);
                let j = (i + 1).min(c.len() - 1);
                let f = x - i as f32;
                [0, 1, 2].map(|k| c[i][k] + (c[j][k] - c[i][k]) * f)
            }
            _ => c[index as usize % c.len()],
        }
    }

    fn emit(&self, lit: [f32; 3], time: f32, out: &mut Vec<ParticleGpu>) {
        let d = &self.desc;
        for p in &self.particles {
            let t = p.age / p.life;
            let base = self.palette(t, p.color);
            let fade_in = (p.age / 0.06).min(1.0);
            let fade_out = ((1.0 - t) / 0.3).clamp(0.0, 1.0);
            let (radiance, alpha, size, shape) = match d.kind {
                ParticleKind::Flame => (
                    base.map(|c| c * d.emissive.max(1.0)),
                    fade_in * fade_out,
                    p.size * (0.6 + 0.8 * t),
                    0.0,
                ),
                ParticleKind::Spark => {
                    (base.map(|c| c * d.emissive.max(1.0)), fade_out, p.size, 1.0)
                }
                ParticleKind::Sparkles => {
                    let tw = 0.5 + 0.5 * (time * 17.0 + p.rot * 5.0).sin();
                    (
                        base.map(|c| c * d.emissive.max(1.0)),
                        fade_in * fade_out * tw,
                        p.size,
                        0.0,
                    )
                }
                ParticleKind::Smoke => (
                    [0, 1, 2].map(|k| base[k] * lit[k]),
                    d.opacity * fade_in.min(1.0) * (1.0 - t) * (1.0 - t).sqrt().max(0.0),
                    p.size * (1.0 + 2.0 * t),
                    0.0,
                ),
                ParticleKind::Splash => (
                    [0, 1, 2].map(|k| base[k] * lit[k]),
                    0.65 + 0.35 * d.opacity,
                    p.size,
                    1.0,
                ),
                ParticleKind::Snow | ParticleKind::Confetti => {
                    ([0, 1, 2].map(|k| base[k] * lit[k]), fade_out, p.size, 0.0)
                }
            };
            if alpha <= 0.002 {
                continue;
            }
            out.push(ParticleGpu {
                center: [p.pos[0], p.pos[1], p.pos[2], size],
                color: [radiance[0], radiance[1], radiance[2], alpha.min(1.0)],
                params: [p.rot, shape, 0.0, 0.0],
                velocity: [p.vel[0], p.vel[1], p.vel[2], 0.0],
            });
        }
    }
}

/// Every emitter, dense ids with the lowest free id reused (as the full engine).
#[derive(Default)]
pub(crate) struct Particles {
    emitters: Vec<Option<Emitter>>,
    jet: Option<Emitter>,
    jet_seed: u32,
    /// Instances of the last [`Particles::frame`]: alpha first, then additive.
    pub(crate) alpha: Vec<ParticleGpu>,
    pub(crate) additive: Vec<ParticleGpu>,
}

impl Particles {
    pub(crate) fn add(&mut self, desc: EmitterDesc) -> u32 {
        let e = Some(Emitter::new(desc));
        if let Some(i) = self.emitters.iter().position(Option::is_none) {
            self.emitters[i] = e;
            i as u32
        } else {
            self.emitters.push(e);
            (self.emitters.len() - 1) as u32
        }
    }

    pub(crate) fn set(&mut self, id: u32, desc: EmitterDesc) -> bool {
        match self.emitters.get_mut(id as usize).and_then(Option::as_mut) {
            Some(e) => {
                e.desc = desc;
                true
            }
            None => false,
        }
    }

    pub(crate) fn remove(&mut self, id: u32) -> bool {
        self.emitters
            .get_mut(id as usize)
            .and_then(Option::take)
            .is_some()
    }

    pub(crate) fn burst(&mut self, id: u32, count: u32) -> bool {
        match self.emitters.get_mut(id as usize).and_then(Option::as_mut) {
            Some(e) => {
                e.burst = e.burst.saturating_add(count);
                true
            }
            None => false,
        }
    }

    /// `[origin xyz, strength, direction xyz, length, half width, seed]`; empty or a strength
    /// <= 0 stops the jet (its live flames burn out).
    pub(crate) fn set_flame_jet(&mut self, v: &[f32]) {
        let strength = v.get(3).copied().unwrap_or(0.0);
        if v.len() < 9 || !(strength > 0.0) {
            if let Some(jet) = &mut self.jet {
                jet.desc.rate_per_s = 0.0;
            }
            return;
        }
        let len = v[7].max(0.1);
        let half = v[8].max(0.01);
        let seed = v.get(9).map_or(self.jet_seed, |s| s.to_bits());
        let mut d = EmitterDesc::for_kind(ParticleKind::Flame);
        d.position = [v[0], v[1], v[2]];
        let dir = [v[4], v[5], v[6]];
        let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
        d.direction = if n > 1e-6 {
            dir.map(|c| c / n)
        } else {
            [0.0, 0.0, 1.0]
        };
        d.spread_rad = (half / len).atan().clamp(0.02, 0.6);
        d.lifetime_s = [0.22, 0.4];
        d.speed = [len / 0.4, len / 0.3];
        d.size = [half * 0.6, half * 1.4];
        d.rate_per_s = 260.0 * strength.min(2.0);
        d.gravity = -1.5;
        d.drag = 0.6;
        d.seed = seed;
        d.max_particles = 512;
        match &mut self.jet {
            Some(jet) => jet.desc = d,
            None => self.jet = Some(Emitter::new(d)),
        }
        self.jet_seed = seed;
    }

    #[cfg(test)]
    pub(crate) fn live(&self) -> usize {
        self.emitters
            .iter()
            .flatten()
            .chain(self.jet.as_ref())
            .map(|e| e.particles.len())
            .sum()
    }

    /// Steps every emitter by `dt` seconds (clamped to 0.1) with at most `cap` live particles in
    /// all, then fills [`Particles::alpha`] and [`Particles::additive`]. `lit` is the radiance
    /// factor of unlit (non-emissive) particles; `density` (0..1) scales the spawn rates and bursts.
    pub(crate) fn frame(&mut self, dt: f32, time: f32, cap: usize, lit: [f32; 3], density: f32) {
        let dt = dt.clamp(0.0, 0.1);
        let count = self.emitters.iter().flatten().count() + usize::from(self.jet.is_some());
        let per = cap.checked_div(count).map_or(cap, |p| p.max(16));
        self.alpha.clear();
        self.additive.clear();
        for e in self.emitters.iter_mut().flatten().chain(self.jet.as_mut()) {
            e.step(dt, per, density);
            let out = if e.additive() {
                &mut self.additive
            } else {
                &mut self.alpha
            };
            e.emit(lit, time, out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flames_spawn_age_and_burn_out() {
        let mut p = Particles::default();
        let mut d = EmitterDesc::for_kind(ParticleKind::Flame);
        d.rate_per_s = 100.0;
        let id = p.add(d);
        for _ in 0..10 {
            p.frame(0.05, 0.0, 4096, [1.0; 3], 1.0);
        }
        assert!(p.live() > 20, "{}", p.live());
        assert!(!p.additive.is_empty());
        assert!(p.alpha.is_empty());
        assert!(p.remove(id));
        p.frame(0.05, 0.0, 4096, [1.0; 3], 1.0);
        assert_eq!(p.live(), 0);
    }

    #[test]
    fn the_cap_bounds_live_particles_and_ids_are_reused() {
        let mut p = Particles::default();
        let mut d = EmitterDesc::for_kind(ParticleKind::Smoke);
        d.rate_per_s = 10_000.0;
        let a = p.add(d.clone());
        let b = p.add(d.clone());
        p.frame(0.1, 0.0, 100, [1.0; 3], 1.0);
        assert!(p.live() <= 100);
        assert!(p.remove(a));
        assert_eq!(p.add(d), a);
        assert_ne!(a, b);
    }

    #[test]
    fn the_flame_jet_follows_its_values_and_stops() {
        let mut p = Particles::default();
        p.set_flame_jet(&[0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 3.0, 0.3, 7.0, 0.0]);
        for _ in 0..4 {
            p.frame(0.05, 0.0, 4096, [1.0; 3], 1.0);
        }
        assert!(p.live() > 0);
        p.set_flame_jet(&[]);
        for _ in 0..20 {
            p.frame(0.05, 0.0, 4096, [1.0; 3], 1.0);
        }
        assert_eq!(p.live(), 0);
    }
}
