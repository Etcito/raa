//! Pose-space conversions shared by the solvers. Only local rotations of the bones a
//! solver touches change; translations, scales and every other bone are preserved.
//! A rotation update re-poses only the bone and its descendants, in place: nothing is
//! allocated per update and the inverse binds come from the rig's load-time cache.

use crate::{IK_BONE_UNKNOWN, IK_CHAIN, IkError};
use raa_anim::{LocalPose, Pose, Rig, bone_model, bone_skin};
use raa_math::{Mat4, Quat, Vec3, Vec4};

/// raa-anim column-major `[f32; 16]` as a raa-math matrix.
pub fn to_math(m: &raa_anim::Mat4) -> Mat4 {
    let col = |c: usize| Vec4::new(m[c * 4], m[c * 4 + 1], m[c * 4 + 2], m[c * 4 + 3]);
    Mat4::from_cols(col(0), col(1), col(2), col(3))
}

/// Smallest rotation taking direction `a` to direction `b`; identity for zero input.
pub fn shortest_arc(a: Vec3, b: Vec3) -> Quat {
    let (a, b) = (a.normalize_or_zero(), b.normalize_or_zero());
    if a == Vec3::ZERO || b == Vec3::ZERO {
        return Quat::IDENTITY;
    }
    let d = a.dot(b);
    if d < -0.999_999 {
        let side = if a.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        return Quat::from_axis_angle(a.cross(side), core::f32::consts::PI);
    }
    let c = a.cross(b);
    Quat::from_xyzw(c.x, c.y, c.z, 1.0 + d).normalize()
}

/// What the solvers need of a pose: model-space reads and local rotation writes. [`IkPose`] (eager, whole
/// [`Pose`] always current) and [`crate::FkView`] (lazy, the evaluator's scratch) both implement it, so a solver
/// is written once.
pub trait PoseAccess {
    fn rig(&self) -> &Rig;
    /// The current local rotation of `bone`.
    fn local_rotation(&self, bone: usize) -> Quat;
    /// Model matrix of `bone` (current with every rotation set so far).
    fn model(&mut self, bone: usize) -> Result<Mat4, IkError>;
    /// Model matrix of the parent of `bone`, or identity for the root.
    fn parent_model(&mut self, bone: usize) -> Result<Mat4, IkError>;
    /// Replaces the local rotation of `bone` (normalised here); its descendants follow.
    fn set_local_rotation(&mut self, bone: usize, r: Quat) -> Result<(), IkError>;

    /// World position of the bone origin.
    fn world_position(&mut self, bone: usize) -> Result<Vec3, IkError> {
        Ok(self.model(bone)?.transform_point(Vec3::ZERO))
    }

    /// World direction expressed in the bone's parent space, where its local
    /// rotation acts. Exact under non-uniform parent scale.
    fn world_to_parent_vector(&mut self, bone: usize, v: Vec3) -> Result<Vec3, IkError> {
        let inverse = self.parent_model(bone)?.inverse().ok_or_else(|| {
            IkError::new(IK_CHAIN, format!("/{bone}"), "degenerate parent transform")
        })?;
        Ok(inverse.transform_vector(v))
    }

    /// Rotate `bone` about its origin so the world direction `from` turns toward
    /// `to`, blended by `weight` in [0, 1]. Both are directions, not points.
    fn rotate_toward(
        &mut self,
        bone: usize,
        from: Vec3,
        to: Vec3,
        weight: f32,
    ) -> Result<(), IkError> {
        let arc = shortest_arc(
            self.world_to_parent_vector(bone, from)?,
            self.world_to_parent_vector(bone, to)?,
        );
        let delta = Quat::slerp(Quat::IDENTITY, arc, weight);
        let current = self.local_rotation(bone);
        self.set_local_rotation(bone, delta * current)
    }

    /// Rotation of the model matrix of `bone` (its columns normalised: exact for uniform scale).
    fn model_rotation(&mut self, bone: usize) -> Result<Quat, IkError> {
        Ok(matrix_rotation(&self.model(bone)?))
    }

    /// Sets the local rotation of `bone` so that its model rotation becomes `q`.
    fn set_model_rotation(&mut self, bone: usize, q: Quat) -> Result<(), IkError> {
        let parent = match self.rig().bones[bone].parent {
            Some(p) => self.model_rotation(p)?,
            None => Quat::IDENTITY,
        };
        self.set_local_rotation(bone, parent.conjugate() * q)
    }
}

/// Rotation part of a matrix (columns normalised).
pub fn matrix_rotation(m: &Mat4) -> Quat {
    let col = |c: usize| Vec3::new(m.cols[c][0], m.cols[c][1], m.cols[c][2]).normalize_or_zero();
    let (c0, c1, c2) = (col(0), col(1), col(2));
    let (m00, m10, m20) = (c0.x, c0.y, c0.z);
    let (m01, m11, m21) = (c1.x, c1.y, c1.z);
    let (m02, m12, m22) = (c2.x, c2.y, c2.z);
    let tr = m00 + m11 + m22;
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        Quat::from_xyzw((m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s, 0.25 * s)
    } else if m00 > m11 && m00 > m22 {
        let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
        Quat::from_xyzw(0.25 * s, (m01 + m10) / s, (m02 + m20) / s, (m21 - m12) / s)
    } else if m11 > m22 {
        let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
        Quat::from_xyzw((m01 + m10) / s, 0.25 * s, (m12 + m21) / s, (m02 - m20) / s)
    } else {
        let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
        Quat::from_xyzw((m02 + m20) / s, (m12 + m21) / s, 0.25 * s, (m10 - m01) / s)
    };
    q.normalize()
}

/// A rig pose under IK correction.
#[derive(Debug, Clone)]
pub struct IkPose<'r> {
    rig: &'r Rig,
    pose: Pose,
    /// Inverse binds when the rig carries no cache (a hand-edited rig); empty otherwise.
    own_binds: Vec<raa_anim::Mat4>,
    /// Scratch of one rotation update: which bones follow the rotated one.
    follow: Vec<bool>,
}

impl<'r> IkPose<'r> {
    /// Start from S17 pose locals; model and skin are regenerated from them.
    pub fn new(rig: &'r Rig, local: &[LocalPose]) -> Result<Self, IkError> {
        let own_binds = if rig.inverse_binds.len() == rig.bones.len() {
            Vec::new()
        } else {
            rig.inverse_bind_matrices()?
        };
        Ok(Self {
            rig,
            pose: rig.pose(local)?,
            own_binds,
            follow: vec![false; rig.bones.len()],
        })
    }

    /// Restarts from `local` reusing every buffer (no allocation).
    pub fn reset(&mut self, local: &[LocalPose]) -> Result<(), IkError> {
        self.rig.pose_into(local, &mut self.pose)
    }

    pub fn rig(&self) -> &'r Rig {
        self.rig
    }

    pub fn pose(&self) -> &Pose {
        &self.pose
    }

    pub fn into_pose(self) -> Pose {
        self.pose
    }

    /// The local rotation of `bone`.
    pub fn local_rotation(&self, bone: usize) -> Quat {
        Quat::from_array(self.pose.local[bone].r)
    }

    fn check(&self, bone: usize) -> Result<(), IkError> {
        if bone < self.rig.bones.len() {
            Ok(())
        } else {
            Err(IkError::new(
                IK_BONE_UNKNOWN,
                format!("/{bone}"),
                "bone index out of range",
            ))
        }
    }

    pub fn model(&self, bone: usize) -> Result<Mat4, IkError> {
        self.check(bone)?;
        Ok(to_math(&self.pose.model[bone]))
    }

    /// Model matrix of the parent, or identity for the root.
    pub fn parent_model(&self, bone: usize) -> Result<Mat4, IkError> {
        self.check(bone)?;
        Ok(match self.rig.bones[bone].parent {
            Some(parent) => to_math(&self.pose.model[parent]),
            None => Mat4::IDENTITY,
        })
    }

    /// World position of the bone origin.
    pub fn world_position(&self, bone: usize) -> Result<Vec3, IkError> {
        Ok(self.model(bone)?.transform_point(Vec3::ZERO))
    }

    /// World direction expressed in the bone's parent space, where its local
    /// rotation acts. Exact under non-uniform parent scale.
    pub fn world_to_parent_vector(&self, bone: usize, v: Vec3) -> Result<Vec3, IkError> {
        let inverse = self.parent_model(bone)?.inverse().ok_or_else(|| {
            IkError::new(IK_CHAIN, format!("/{bone}"), "degenerate parent transform")
        })?;
        Ok(inverse.transform_vector(v))
    }

    /// Replace one local rotation and re-pose that bone and its descendants (model and skin), in place.
    pub fn set_local_rotation(&mut self, bone: usize, r: Quat) -> Result<(), IkError> {
        self.check(bone)?;
        let r = r.normalize();
        if !(r.x.is_finite() && r.y.is_finite() && r.z.is_finite() && r.w.is_finite()) {
            return Err(IkError::new(
                IK_CHAIN,
                format!("/{bone}"),
                "rotation is not finite",
            ));
        }
        self.pose.local[bone].r = r.to_array();
        let inverse = if self.own_binds.is_empty() {
            &self.rig.inverse_binds
        } else {
            &self.own_binds
        };
        #[allow(clippy::needless_range_loop)]
        for i in bone..self.rig.bones.len() {
            let parent = self.rig.bones[i].parent;
            let moves = i == bone || parent.is_some_and(|p| self.follow[p]);
            self.follow[i] = moves;
            if moves {
                let model = bone_model(parent.map(|p| &self.pose.model[p]), self.pose.local[i], i)?;
                self.pose.skin[i] = bone_skin(&model, &inverse[i], i)?;
                self.pose.model[i] = model;
            }
        }
        for flag in &mut self.follow[bone..] {
            *flag = false;
        }
        Ok(())
    }

    /// Rotate `bone` about its origin so the world direction `from` turns toward
    /// `to`, blended by `weight` in [0, 1]. Both are directions, not points.
    pub fn rotate_toward(
        &mut self,
        bone: usize,
        from: Vec3,
        to: Vec3,
        weight: f32,
    ) -> Result<(), IkError> {
        PoseAccess::rotate_toward(self, bone, from, to, weight)
    }
}

impl PoseAccess for IkPose<'_> {
    fn rig(&self) -> &Rig {
        self.rig
    }
    fn local_rotation(&self, bone: usize) -> Quat {
        IkPose::local_rotation(self, bone)
    }
    fn model(&mut self, bone: usize) -> Result<Mat4, IkError> {
        IkPose::model(self, bone)
    }
    fn parent_model(&mut self, bone: usize) -> Result<Mat4, IkError> {
        IkPose::parent_model(self, bone)
    }
    fn set_local_rotation(&mut self, bone: usize, r: Quat) -> Result<(), IkError> {
        IkPose::set_local_rotation(self, bone, r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::*;
    const RIG: &str = r#"{"format":"raa.rig","version":1,"name":"t","bones":[
 {"name":"root","parent":null,"rest":{"t":[0,1,0],"r":[0,0,0.6,0.8],"s":[2,1,0.5]}},
 {"name":"a","parent":"root","rest":{"t":[0,1,0],"r":[0,0,0.6,0.8],"s":[1,1.5,1]}},
 {"name":"b","parent":"a","rest":{"t":[0,1,0],"r":[0,0,0.6,0.8],"s":[1,1,1]}},
 {"name":"c","parent":"b","rest":{"t":[0,1,0],"r":[0,0,0.6,0.8],"s":[1,1,1]}},
 {"name":"side","parent":"root","rest":{"t":[0,1,0],"r":[0,0,0.6,0.8],"s":[1,1,1]}}],
 "roles":{},"ikChains":[{"name":"leg","solver":"twoBone","bones":["a","b","c"],
 "pole":null,"iterations":4}],"limits":[],"attach":{}}"#;
    fn rig() -> Rig {
        Rig::load(RIG).unwrap()
    }
    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-4
    }
    fn code<T: core::fmt::Debug>(r: Result<T, IkError>) -> &'static str {
        r.unwrap_err().code
    }

    #[test]
    fn validates_bones_chains_and_targets() {
        let (rig, ccd, two) = (rig(), ChainSolver::Ccd, ChainSolver::TwoBone);
        assert_eq!(bone_index(&rig, "c"), Ok(3));
        assert_eq!(code(bone_index(&rig, "nope")), IK_BONE_UNKNOWN);
        assert_eq!(chain(&rig, "leg").unwrap().bones, [1, 2, 3]);
        assert_eq!(code(chain(&rig, "arm")), IK_CHAIN);
        assert_eq!(code(validate_chain(&rig, &[1, 2], two)), IK_CHAIN);
        assert_eq!(code(validate_chain(&rig, &[1], ccd)), IK_CHAIN);
        assert_eq!(code(validate_chain(&rig, &[0, 4, 3], two)), IK_CHAIN);
        assert_eq!(code(validate_chain(&rig, &[1, 9], ccd)), IK_BONE_UNKNOWN);
        assert!(validate_chain(&rig, &[0, 1, 2, 3], ChainSolver::Fabrik).is_ok());
        assert_eq!(
            code(finite_target([0.0, f32::NAN, 0.0])),
            IK_TARGET_NOT_FINITE
        );
        assert_eq!(finite_target([1.0, 2.0, 3.0]), Ok(Vec3::new(1.0, 2.0, 3.0)));
        assert_eq!(code(finite_weight(f32::INFINITY)), IK_TARGET_NOT_FINITE);
        assert_eq!(finite_weight(2.0), Ok(1.0));
        let ik = IkPose::new(&rig, &rig.local_rest_pose().unwrap()).unwrap();
        assert_eq!(code(ik.world_position(7)), IK_BONE_UNKNOWN);
    }

    #[test]
    fn rotate_toward_aligns_under_scale_and_preserves_other_bones() {
        let rig = rig();
        let rest = rig.rest_pose().unwrap();
        let mut ik = IkPose::new(&rig, &rest.local).unwrap();
        assert_eq!(ik.pose(), &rest);
        let (a, c) = (ik.world_position(1).unwrap(), ik.world_position(3).unwrap());
        let to = Vec3::new(3.0, -1.0, 2.0) - a;
        ik.rotate_toward(1, c - a, to, 1.0).unwrap();
        let moved = ik.world_position(3).unwrap() - ik.world_position(1).unwrap();
        assert!(close(moved.normalize_or_zero(), to.normalize_or_zero()));
        assert!(close(ik.world_position(1).unwrap(), a));
        let pose = ik.into_pose();
        for i in [0, 2, 3, 4] {
            assert_eq!(pose.local[i], rest.local[i]);
        }
        let (l, r) = (pose.local[1], rest.local[1]);
        assert_eq!((l.t, l.s), (r.t, r.s));
        assert_eq!(pose, rig.pose(&pose.local).unwrap());
        assert_eq!(pose.model[4], rest.model[4]);
        assert!(close(
            shortest_arc(Vec3::Y, -Vec3::Y).rotate(Vec3::Y),
            -Vec3::Y
        ));
    }
}
