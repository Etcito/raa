//! Mesh-local triangle BVHs and a world-space BVH over transformed draw instances.
//! Buffers keep the same binding slots as the single-level format. The header's high bit selects
//! the two-level layout. Instance records follow local vertices; top-level nodes precede local BVHs.
use super::*;
use raa_math::Aabb;
use std::collections::BTreeMap;
use std::sync::Arc;

const INSTANCE_WORDS: usize = 37;
const SHARED_HEADER: u32 = 1 << 31;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Key {
    mesh: u32,
    version: u64,
    triangles: usize,
    vertices: usize,
    colored: bool,
    uv: bool,
}
impl Key {
    fn new(part: &Part, vertices: usize) -> Self {
        Self {
            mesh: part.id,
            version: part.key,
            triangles: part.count,
            vertices,
            colored: part.colored,
            uv: part.has_uv,
        }
    }
}

struct Local {
    geometry: Geometry,
    uv: Vec<u8>,
}
impl Local {
    fn new(input: &MeshInput, key: &Key) -> Self {
        let world = Mat4::IDENTITY;
        let input = MeshInput {
            world,
            material: 0,
            hidden: false,
            ..*input
        };
        let mut g = Geometry::default();
        g.triangles.resize(key.triangles, [0; 4]);
        g.bounds.resize(key.triangles, ([0.; 3], [0.; 3]));
        g.vertices.resize(key.vertices, [0.; VERTEX_WORDS]);
        g.write_part(&input, world.inverse().map(|m| m.transpose()), 0, 0);
        g.bvh = build_bounds(&g.bounds);
        let mut uv = Vec::new();
        if let Some(values) = input.uvs.filter(|_| key.uv) {
            uv.extend(values.iter().flatten().flat_map(|v| v.to_le_bytes()));
        }
        Self { geometry: g, uv }
    }
}

#[derive(Clone)]
struct Instance {
    local: Arc<Local>,
    root: u32,
    identity_offset: u32,
    world: Mat4,
    inverse: Option<Mat4>,
    material: u32,
    hidden: bool,
}
impl Instance {
    fn bounds(&self) -> Bounds {
        let bounds = self.local.geometry.world_bounds().expect("nonempty BLAS");
        let aabb = Aabb {
            min: Vec3::from_array(bounds.min),
            max: Vec3::from_array(bounds.max),
        }
        .transform(&self.world);
        Bounds {
            min: aabb.min.to_array(),
            max: aabb.max.to_array(),
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct Shared {
    locals: BTreeMap<Key, Arc<Local>>,
    instances: Vec<Instance>,
    pub(super) triangles: u32,
}

fn node_words(node: Node, child_base: u32, primitive_base: u32) -> impl Iterator<Item = u32> {
    let left = node.left
        + if node.count == 0 {
            child_base
        } else {
            primitive_base
        };
    node.min
        .map(f32::to_bits)
        .into_iter()
        .chain([left])
        .chain(node.max.map(f32::to_bits))
        .chain([node.count])
}
fn push_words(bytes: &mut Vec<u8>, words: impl IntoIterator<Item = u32>) {
    bytes.extend(words.into_iter().flat_map(u32::to_le_bytes));
}
fn tree_bound(n: u64) -> u64 {
    2 * n.div_ceil(LEAF as u64).next_power_of_two() - 1
}

impl Geometry {
    pub(crate) fn structure_counts(&self) -> (usize, usize, u64) {
        let physical = self
            .shared
            .as_ref()
            .map_or(usize::from(!self.triangles.is_empty()), |s| s.locals.len());
        (
            physical,
            self.parts
                .iter()
                .filter(|p| !p.hidden && p.count > 0)
                .count(),
            self.parts
                .iter()
                .filter(|p| !p.hidden)
                .map(|p| p.count as u64)
                .sum(),
        )
    }

    pub(super) fn update_instances(
        &mut self,
        inputs: &[MeshInput],
        parts: Vec<Part>,
        limit: u64,
        materials: u64,
    ) -> Result<(), RaaError> {
        let mut reps = BTreeMap::new();
        let indices: Vec<_> = parts
            .iter()
            .enumerate()
            .filter(|(_, p)| p.count != 0)
            .map(|(i, p)| {
                let key = Key::new(p, inputs[i].positions.len());
                reps.entry(key.clone()).or_insert(i);
                (i, key)
            })
            .collect();
        let draws = indices.len() as u64;
        let triangles = reps.keys().map(|k| k.triangles as u64).sum::<u64>();
        let vertices = reps.keys().map(|k| k.vertices as u64).sum::<u64>();
        let nodes = tree_bound(draws)
            + reps
                .keys()
                .map(|k| tree_bound(k.triangles as u64))
                .sum::<u64>();
        let stride = if reps.keys().any(|k| k.colored) {
            VERTEX_WORDS
        } else {
            POSITION_NORMAL_WORDS
        };
        let has_uv = reps.keys().any(|k| k.uv);
        let mesh =
            4 + geometry_size(triangles, vertices, stride) + draws * (INSTANCE_WORDS as u64) * 4;
        let attributes = ATTRIBUTE_HEADER_BYTES + uv_size(vertices, has_uv) + materials;
        let bvh = nodes * (NODE_WORDS * 4) as u64;
        if cfg!(target_arch = "wasm32") {
            check_wasm_build_budget(
                triangles,
                vertices,
                nodes,
                mesh,
                bvh,
                attributes + draws * 512 + uv_size(vertices, has_uv),
            )?;
        }
        if mesh.max(attributes).max(bvh) > limit {
            return Err(RaaError::FrameGraph {
                code: "trace.mesh_capacity",
                message: format!(
                    "Mesh tracing {triangles} unique triangles in {draws} instances requires {mesh} geometry bytes, {bvh} BVH bytes and {attributes} attribute bytes (storage binding limit {limit})."
                ),
            });
        }
        if self.shared.is_some() && self.parts == parts {
            return Ok(());
        }
        let mut previous = self.shared.take().unwrap_or_default();
        let old_instances = previous.instances.len();
        let geometry_changed = previous.locals.keys().ne(reps.keys());
        previous.instances.clear();
        previous.locals.retain(|key, _| reps.contains_key(key));
        // Release the former flat CPU soup before allocating mesh-local geometry.
        self.vertices = Vec::new();
        self.triangles = Vec::new();
        self.bounds = Vec::new();
        self.parents = Vec::new();
        self.triangle_node = Vec::new();
        self.triangle_position = Vec::new();
        self.refit_mark = Vec::new();
        let mut locals = BTreeMap::new();
        let mut roots = BTreeMap::new();
        let mut root = 0u32;
        let mut packed_triangle = 0u32;
        for (key, &i) in &reps {
            let local = previous
                .locals
                .get(key)
                .cloned()
                .unwrap_or_else(|| Arc::new(Local::new(&inputs[i], key)));
            roots.insert(key.clone(), (root, packed_triangle));
            packed_triangle += key.triangles as u32;
            root += local.geometry.bvh.nodes.len() as u32;
            locals.insert(key.clone(), local);
        }
        let mut logical_triangle = 0u32;
        let instances: Vec<_> = indices
            .iter()
            .map(|(i, key)| {
                let part = parts[*i];
                let world = part.world;
                let (root, packed) = roots[key];
                let identity_offset = logical_triangle.wrapping_sub(packed);
                logical_triangle = logical_triangle.wrapping_add(key.triangles as u32);
                Instance {
                    local: locals[key].clone(),
                    root,
                    identity_offset,
                    world,
                    inverse: world.inverse(),
                    material: part.material,
                    hidden: part.hidden,
                }
            })
            .collect();
        let bounds: Vec<_> = instances.iter().map(Instance::bounds).collect();
        let tree = build_bounds(&bounds.iter().map(|b| (b.min, b.max)).collect::<Vec<_>>());
        let tlas_nodes = tree.nodes.len() as u32;
        let relayout = geometry_changed || old_instances != instances.len();
        let mut part_bounds = vec![None; parts.len()];
        for ((i, _), bounds) in indices.iter().zip(&bounds) {
            if !parts[*i].hidden {
                part_bounds[*i] = Some(*bounds)
            }
        }
        self.dirty_bounds.clear();
        for i in 0..parts.len().max(self.parts.len()) {
            if parts.get(i) != self.parts.get(i) {
                record_dirty(
                    &mut self.dirty_bounds,
                    self.part_bounds.get(i).copied().flatten(),
                );
                record_dirty(
                    &mut self.dirty_bounds,
                    part_bounds.get(i).copied().flatten(),
                );
            }
        }
        for &b in &self.dirty_bounds {
            record_dirty(&mut self.dirty_log, Some(b));
        }

        let instance_base = (2 + triangles * 4 + vertices * stride as u64) as u32;
        if relayout {
            self.mesh_bytes.clear();
            self.node_bytes.clear();
            self.uv_bytes.clear();
            push_words(
                &mut self.mesh_bytes,
                [SHARED_HEADER | stride as u32, instance_base],
            );
            let (mut vertex, mut tri) = (0u32, 0u32);
            self.node_bytes.resize(tlas_nodes as usize * 32, 0);
            for (key, local) in &locals {
                let g = &local.geometry;
                for &j in &g.bvh.order {
                    let [a, b, c, flags] = g.triangles[j as usize];
                    push_words(
                        &mut self.mesh_bytes,
                        [a + vertex, b + vertex, c + vertex, flags],
                    );
                }
                for &node in &g.bvh.nodes {
                    push_words(
                        &mut self.node_bytes,
                        node_words(node, tlas_nodes + roots[key].0, tri),
                    );
                }
                vertex += key.vertices as u32;
                tri += key.triangles as u32;
                if has_uv {
                    if key.uv {
                        self.uv_bytes.extend_from_slice(&local.uv)
                    } else {
                        self.uv_bytes
                            .resize(self.uv_bytes.len() + key.vertices * 8, 0)
                    }
                }
            }
            for local in locals.values() {
                for v in &local.geometry.vertices {
                    push_words(
                        &mut self.mesh_bytes,
                        v[..stride].iter().map(|f| f.to_bits()),
                    );
                }
            }
            self.uv_revision = self.uv_revision.wrapping_add(1);
            self.mesh_dirty.mark_full();
            self.node_dirty.mark_full();
        } else {
            self.node_dirty.add_blocks(vec![0], tlas_nodes as u64 * 32);
            self.mesh_dirty.add_blocks(
                vec![u64::from(instance_base) * 4],
                draws * INSTANCE_WORDS as u64 * 4,
            );
        }
        self.mesh_bytes.truncate(instance_base as usize * 4);
        for &i in &tree.order {
            let instance = &instances[i as usize];
            push_words(
                &mut self.mesh_bytes,
                [
                    tlas_nodes + instance.root,
                    instance.material,
                    u32::from(instance.hidden) | (u32::from(instance.inverse.is_none()) << 1),
                    instance.world.determinant().abs().to_bits(),
                ],
            );
            push_words(
                &mut self.mesh_bytes,
                instance.world.to_cols_array().map(f32::to_bits),
            );
            push_words(
                &mut self.mesh_bytes,
                instance
                    .inverse
                    .unwrap_or(Mat4::IDENTITY)
                    .to_cols_array()
                    .map(f32::to_bits),
            );
            push_words(&mut self.mesh_bytes, [instance.identity_offset]);
        }
        for (i, &node) in tree.nodes.iter().enumerate() {
            for (j, w) in node_words(node, 0, 0).enumerate() {
                let pos = i * 32 + j * 4;
                self.node_bytes[pos..pos + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        self.bvh = tree;
        self.parts = parts;
        self.part_bounds = part_bounds;
        self.shared = Some(Box::new(Shared {
            locals,
            instances,
            triangles: triangles as u32,
        }));
        self.revision = self.revision.wrapping_add(1);
        Ok(())
    }
}

impl Shared {
    pub(super) fn query<R>(
        &self,
        tree: &Bvh,
        min: [f64; 3],
        max: [f64; 3],
        visit: &mut impl FnMut([[f32; 3]; 3]) -> Option<R>,
    ) -> Option<R> {
        let mut pending = vec![0];
        while let Some(node) = pending.pop() {
            let n = tree.nodes[node];
            if !(Bounds {
                min: n.min,
                max: n.max,
            })
            .overlaps(min, max)
            {
                continue;
            }
            if n.count == 0 {
                pending.push(n.left as usize + 1);
                pending.push(n.left as usize);
                continue;
            }
            for &i in &tree.order[n.left as usize..(n.left + n.count) as usize] {
                let inst = &self.instances[i as usize];
                if inst.hidden {
                    continue;
                }
                if let Some(hit) = inst.query_world(min, max, visit) {
                    return Some(hit);
                }
            }
        }
        None
    }
}

impl Instance {
    // Test forward-transformed bounds: inverse-rounding a world-coordinate query can exclude
    // a touching face on zero-thickness meshes, especially far from the origin.
    fn query_world<R>(
        &self,
        min: [f64; 3],
        max: [f64; 3],
        visit: &mut impl FnMut([[f32; 3]; 3]) -> Option<R>,
    ) -> Option<R> {
        let local = &self.local.geometry;
        let mut pending = vec![0];
        while let Some(index) = pending.pop() {
            let node = local.bvh.nodes[index];
            let world = Aabb {
                min: Vec3::from_array(node.min),
                max: Vec3::from_array(node.max),
            }
            .transform(&self.world);
            if !(Bounds {
                min: world.min.to_array(),
                max: world.max.to_array(),
            })
            .overlaps(min, max)
            {
                continue;
            }
            if node.count == 0 {
                pending.push(node.left as usize + 1);
                pending.push(node.left as usize);
                continue;
            }
            for &id in &local.bvh.order[node.left as usize..(node.left + node.count) as usize] {
                let [a, b, c, _] = local.triangles[id as usize];
                let points = [a, b, c].map(|v| {
                    self.world
                        .transform_point(Vec3::from_array(vertex_position(
                            &local.vertices[v as usize],
                        )))
                        .to_array()
                });
                let bounds = Aabb::from_points(&points);
                if (Bounds {
                    min: bounds.min.to_array(),
                    max: bounds.max.to_array(),
                })
                .overlaps(min, max)
                    && let Some(result) = visit(points)
                {
                    return Some(result);
                }
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use raa_math::Quat;

    fn mesh() -> MeshInput<'static> {
        MeshInput {
            key: 7,
            mesh: 4,
            material: 2,
            world: Mat4::IDENTITY,
            hidden: false,
            positions: &[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]],
            normals: &[[0., 0., 1.]; 3],
            colors: Some(&[[1., 0., 0., 1.], [0., 1., 0., 1.], [0., 0., 1., 1.]]),
            uvs: Some(&[[0., 0.], [1., 0.], [0., 1.]]),
            indices: &[0, 1, 2],
        }
    }
    fn word(bytes: &[u8], i: usize) -> u32 {
        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
    }
    fn matrix(bytes: &[u8], start: usize) -> Mat4 {
        let mut m = Mat4::IDENTITY;
        for i in 0..16 {
            m.cols[i / 4][i % 4] = f32::from_bits(word(bytes, start + i))
        }
        m
    }

    #[test]
    fn resident_geometry_scales_with_unique_meshes_instead_of_placed_triangles() {
        let indices = [0, 1, 2].repeat(58_022);
        let draws: Vec<_> = (0..36)
            .map(|i| MeshInput {
                world: Mat4::from_translation(Vec3::new(i as f32, 0., 0.)),
                indices: &indices,
                ..mesh()
            })
            .collect();
        let mut g = Geometry::default();
        g.update(&draws, 2 << 20, 64).unwrap();
        assert_eq!(g.structure_counts(), (1, 36, 2_088_792));
        assert_eq!(g.count(), 58_022);
        assert!(g.mesh_bytes.len() < 1 << 20);
        assert!(g.node_bytes.len() < 2 << 20);
        assert_eq!(g.uv_bytes.len(), 3 * 8);
        let old = g.revision;
        assert!(g.update(&draws, 128, 64).is_err());
        assert_eq!(g.revision, old);
        g.update(&draws, 2 << 20, 64).unwrap();
        assert_eq!(g.revision, old);
    }

    #[test]
    fn exact_world_queries_touching_transformed_flat_faces_match_flat_geometry() {
        let world = Mat4::from_trs(
            Vec3::new(745.62, -329.83, 91.27),
            Quat::from_axis_angle(Vec3::new(1.0, 2.0, 3.0).normalize_or_zero(), 0.73),
            Vec3::new(0.13, 0.87, 1.3),
        );
        let input = MeshInput { world, ..mesh() };
        let mut flat = Geometry::default();
        flat.update(&[input], 1 << 20, 0).unwrap();
        let mut shared = Geometry::default();
        shared.update(&[input, mesh()], 1 << 20, 0).unwrap();
        let mut lost_by_inverse = false;
        for &p in input.positions {
            let vertex = world.transform_point(Vec3::from_array(p));
            lost_by_inverse |= world.inverse().unwrap().transform_point(vertex).z != 0.;
            let point = vertex.to_array().map(f64::from);
            let expected = flat.find_triangle(point, point, Some);
            assert!(expected.is_some());
            assert_eq!(shared.find_triangle(point, point, Some), expected);
        }
        assert!(lost_by_inverse);
    }

    #[test]
    fn packed_instances_preserve_material_geometry_and_affine_ray_parameters() {
        let world = Mat4::from_trs(
            Vec3::new(8., 2., 3.),
            Quat::IDENTITY,
            Vec3::new(-2., 3., 4.),
        );
        let singular = Mat4::from_trs(
            Vec3::new(20., 0., 0.),
            Quat::IDENTITY,
            Vec3::new(1., 1., 0.),
        );
        let draws = [
            mesh(),
            MeshInput {
                world,
                material: 5,
                ..mesh()
            },
            MeshInput {
                world: singular,
                material: 8,
                ..mesh()
            },
        ];
        let mut g = Geometry::default();
        g.update(&draws, 1 << 20, 0).unwrap();
        assert_eq!(g.structure_counts(), (1, 3, 3));
        assert_eq!(g.uv_bytes.len(), 24);
        assert_eq!(word(&g.mesh_bytes, 0), SHARED_HEADER | 9);
        let base = word(&g.mesh_bytes, 1) as usize;
        assert_eq!(word(&g.mesh_bytes, 2 + 3), TRIANGLE_HAS_UV);
        let mut materials = Vec::new();
        for i in 0..3 {
            let at = base + i * INSTANCE_WORDS;
            assert_eq!(word(&g.mesh_bytes, at), 1, "same BLAS root");
            let mat = word(&g.mesh_bytes, at + 1);
            materials.push(mat);
            if mat == 5 {
                let w = matrix(&g.mesh_bytes, at + 4);
                let inv = matrix(&g.mesh_bytes, at + 20);
                let o = Vec3::new(7.5, 2.75, 11.);
                let d = Vec3::new(0., 0., -1.);
                let local_o = inv.transform_point(o);
                let local_d = inv.transform_vector(d);
                let t = -local_o.z / local_d.z;
                assert_eq!(t, 8.);
                assert_eq!(local_o + local_d * t, Vec3::new(0.25, 0.25, 0.));
                assert_eq!(w.transform_point(local_o + local_d * t), o + d * t);
                assert_eq!(
                    inv.transpose()
                        .transform_vector(Vec3::new(0., 0., 1.))
                        .normalize_or_zero(),
                    Vec3::new(0., 0., 1.)
                );
                let normal = inv
                    .transpose()
                    .transform_vector(Vec3::new(1., 1., 0.))
                    .normalize_or_zero();
                assert!(normal.x < -0.83 && normal.y > 0.55);
            }
            if mat == 8 {
                assert_eq!(word(&g.mesh_bytes, at + 2), 2);
            }
        }
        materials.sort_unstable();
        assert_eq!(materials, [2, 5, 8]);
        assert!(g.find_triangle([100.; 3], [101.; 3], Some).is_none());
        let points = g.find_triangle([6., 2., 3.], [8., 5., 3.], Some).unwrap();
        assert_eq!(points, [[8., 2., 3.], [6., 2., 3.], [8., 5., 3.]]);
        assert_eq!(
            g.find_triangle([20., 0., 0.], [21., 1., 0.], Some).unwrap()[0],
            [20., 0., 0.]
        );
        let old = g.shared.as_ref().unwrap().instances[0].local.clone();
        let stable = g.mesh_bytes[..base * 4].to_vec();
        g.mesh_dirty.clear();
        g.node_dirty.clear();
        let next = [
            draws[0],
            MeshInput {
                material: 10,
                world: Mat4::from_translation(Vec3::new(9., 0., 0.)),
                ..draws[1]
            },
            draws[2],
        ];
        g.update(&next, 1 << 20, 0).unwrap();
        assert!(Arc::ptr_eq(
            &old,
            &g.shared.as_ref().unwrap().instances[0].local
        ));
        assert_eq!(stable, &g.mesh_bytes[..base * 4]);
        assert!(!g.mesh_dirty.full && !g.node_dirty.full);
        assert!(
            g.mesh_dirty
                .ranges
                .iter()
                .all(|r| r.start >= base as u64 * 4)
        );
        g.update(&[draws[0]], 1 << 20, 0).unwrap();
        assert!(g.shared.is_none());
        assert_eq!(word(&g.mesh_bytes, 0), 9);
    }
}
