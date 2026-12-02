//! Lazy forward kinematics for a pose that is evaluated every frame (the layered animation evaluator): the locals are
//! written for every bone, then the solvers read and rotate a few bones. A rotation marks the bone and its descendants
//! stale; a read re-poses only the ancestor path it needs, and [`FkBuf::flush`] poses what is left once. Every buffer
//! is sized by [`FkBuf::new`]; nothing allocates afterwards.

use crate::{IK_BONE_UNKNOWN, IkError, PoseAccess, to_math};
use raa_anim::{LocalPose, Mat4, Rig};
use raa_math::{Mat4 as MathMat4, Quat};

/// Locals, model and skin matrices of one posed character plus the stale flags.
#[derive(Debug, Clone)]
pub struct FkBuf {
    pub local: Vec<LocalPose>,
    pub model: Vec<Mat4>,
    pub skin: Vec<Mat4>,
    stale: Vec<bool>,
    /// A matrix could not be built (non-finite input): the model of that bone is left as it was.
    failed: bool,
}

/// `T R S` of a local transform (unit rotation), column-major. Plain `+ - *`, no finite checks: [`FkBuf::flush`]
/// checks the output once.
fn trs_matrix(l: &LocalPose) -> Mat4 {
    let [x, y, z, w] = l.r;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let (xy, xz, yz) = (x * y, x * z, y * z);
    let (wx, wy, wz) = (w * x, w * y, w * z);
    let s = l.s;
    [
        (1.0 - 2.0 * (yy + zz)) * s[0],
        2.0 * (xy + wz) * s[0],
        2.0 * (xz - wy) * s[0],
        0.0,
        2.0 * (xy - wz) * s[1],
        (1.0 - 2.0 * (xx + zz)) * s[1],
        2.0 * (yz + wx) * s[1],
        0.0,
        2.0 * (xz + wy) * s[2],
        2.0 * (yz - wx) * s[2],
        (1.0 - 2.0 * (xx + yy)) * s[2],
        0.0,
        l.t[0],
        l.t[1],
        l.t[2],
        1.0,
    ]
}

/// `a * b`, column-major, source-ordered sums.
fn mat_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut o = [0.0f32; 16];
    for c in 0..4 {
        for r in 0..4 {
            o[c * 4 + r] = ((a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1]) + a[8 + r] * b[c * 4 + 2])
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    o
}

const IDENTITY: Mat4 = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

impl FkBuf {
    pub fn new(bones: usize) -> Self {
        Self {
            local: vec![
                LocalPose {
                    t: [0.0; 3],
                    r: [0.0, 0.0, 0.0, 1.0],
                    s: [1.0; 3],
                };
                bones
            ],
            model: vec![IDENTITY; bones],
            skin: vec![IDENTITY; bones],
            stale: vec![true; bones],
            failed: false,
        }
    }

    pub fn len(&self) -> usize {
        self.local.len()
    }

    pub fn is_empty(&self) -> bool {
        self.local.is_empty()
    }

    /// Marks every model and skin matrix stale (after the locals were rewritten).
    pub fn invalidate_all(&mut self) {
        self.stale.fill(true);
        self.failed = false;
    }

    /// The solver view of this buffer over `rig`.
    pub fn view<'a>(&'a mut self, rig: &'a Rig) -> FkView<'a> {
        FkView { rig, buf: self }
    }

    fn ensure(&mut self, rig: &Rig, bone: usize) {
        if !self.stale[bone] {
            return;
        }
        let parent = rig.bones[bone].parent;
        if let Some(p) = parent {
            self.ensure(rig, p);
        }
        let m = trs_matrix(&self.local[bone]);
        self.model[bone] = match parent {
            Some(p) => mat_mul(&self.model[p], &m),
            None => m,
        };
        self.stale[bone] = false;
        // The skin of a re-posed bone is rebuilt by `flush`: it recomputes every skin matrix (one multiply per
        // bone), which is also the cheapest correct rule.
    }

    /// Poses every stale bone and rebuilds the skin matrices. `Err` when a matrix was not finite.
    pub fn flush(&mut self, rig: &Rig) -> Result<(), IkError> {
        for bone in 0..self.len() {
            self.ensure(rig, bone);
        }
        let own;
        let inverse = if rig.inverse_binds.len() == rig.bones.len() {
            &rig.inverse_binds
        } else {
            own = rig.inverse_bind_matrices()?;
            &own
        };
        let mut finite = true;
        for ((out, model), inv) in self.skin.iter_mut().zip(&self.model).zip(inverse) {
            let s = mat_mul(model, inv);
            finite &= s.iter().all(|v| v.is_finite());
            *out = s;
        }
        if self.failed || !finite {
            return Err(IkError::new(
                "rig.schema",
                "/pose",
                "a pose matrix is not finite",
            ));
        }
        Ok(())
    }
}

/// [`PoseAccess`] over an [`FkBuf`] and its rig.
pub struct FkView<'a> {
    rig: &'a Rig,
    buf: &'a mut FkBuf,
}

impl FkView<'_> {
    fn check(&self, bone: usize) -> Result<(), IkError> {
        if bone < self.buf.len() {
            Ok(())
        } else {
            Err(IkError::new(
                IK_BONE_UNKNOWN,
                format!("/{bone}"),
                "bone index out of range",
            ))
        }
    }
}

impl PoseAccess for FkView<'_> {
    fn rig(&self) -> &Rig {
        self.rig
    }

    fn local_rotation(&self, bone: usize) -> Quat {
        Quat::from_array(self.buf.local[bone].r)
    }

    fn model(&mut self, bone: usize) -> Result<MathMat4, IkError> {
        self.check(bone)?;
        self.buf.ensure(self.rig, bone);
        Ok(to_math(&self.buf.model[bone]))
    }

    fn parent_model(&mut self, bone: usize) -> Result<MathMat4, IkError> {
        self.check(bone)?;
        Ok(match self.rig.bones[bone].parent {
            Some(p) => {
                self.buf.ensure(self.rig, p);
                to_math(&self.buf.model[p])
            }
            None => MathMat4::IDENTITY,
        })
    }

    fn set_local_rotation(&mut self, bone: usize, r: Quat) -> Result<(), IkError> {
        self.check(bone)?;
        let r = r.normalize();
        if !(r.x.is_finite() && r.y.is_finite() && r.z.is_finite() && r.w.is_finite()) {
            return Ok(());
        }
        self.buf.local[bone].r = r.to_array();
        // Descendants follow: a bone after `bone` is stale when its parent is (parents precede children).
        self.buf.stale[bone] = true;
        for i in bone + 1..self.buf.len() {
            if let Some(p) = self.rig.bones[i].parent
                && self.buf.stale[p]
            {
                self.buf.stale[i] = true;
            }
        }
        Ok(())
    }
}
