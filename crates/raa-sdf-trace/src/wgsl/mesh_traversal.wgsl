// Local BLAS nodes and world-space instance TLAS nodes share binding 2.
// For two-level scenes the mesh header carries the word address of BVH-ordered instance records.
struct Ray { origin: vec3<f32>, direction: vec3<f32> }
struct Hit { t: f32, object: u32, bary: vec2<f32>, instance: u32 }
fn mesh_instanced() -> bool { return (mesh_geometry[0] & 0x80000000u) != 0u; }
fn mesh_header_words() -> u32 { return 1u + u32(mesh_instanced()); }
fn instance_record(index: u32) -> u32 { return mesh_geometry[1] + index * 37u; }
fn trace_object_id(hit: Hit) -> u32 {
    if hit.instance == MISS {return hit.object;}
    return hit.object + mesh_geometry[instance_record(hit.instance)+36u];
}
fn trace_matrix(offset: u32) -> mat4x4<f32> {
    var m: mat4x4<f32>;
    for (var c = 0u; c < 4u; c++) {
        let i = offset + c * 4u;
        m[c] = bitcast<vec4<f32>>(vec4<u32>(mesh_geometry[i], mesh_geometry[i+1u], mesh_geometry[i+2u], mesh_geometry[i+3u]));
    }
    return m;
}
fn triangle_refs(index: u32) -> vec4<u32> {
    let at = mesh_header_words() + index * 4u;
    return vec4<u32>(mesh_geometry[at], mesh_geometry[at + 1u], mesh_geometry[at + 2u], mesh_geometry[at + 3u]);
}

fn vertex_at(index: u32) -> u32 {
    return mesh_header_words() + options[0].x * 4u + index * (mesh_geometry[0] & 0x7fffffffu);
}

fn geometry_vec3(at: u32) -> vec3<f32> {
    return bitcast<vec3<f32>>(vec3<u32>(mesh_geometry[at], mesh_geometry[at + 1u], mesh_geometry[at + 2u]));
}

fn trace_blas(ray: Ray, limit: f32, any_hit: bool, root: u32, instance: u32, determinant: f32) -> Hit {
    var result = Hit(limit, MISS, vec2<f32>(0.0), instance);
    if options[0].x == 0u { return result; }
    var singular = false;
    var world: mat4x4<f32>;
    if instance != MISS {
        let at = instance_record(instance);
        singular = (mesh_geometry[at+2u] & 2u) != 0u;
        if singular {world = trace_matrix(at+4u);}
    }
    var stack: array<u32, 32>;
    stack[0] = root;
    var count = 1u;
    loop {
        if count == 0u { break; }
        count--;
        // The median builder cycles through X, Y and Z. Carry its split axis
        // in the top two bits so the stack stays one word per node.
        let entry = stack[count];
        let axis = entry >> 30u;
        let node = nodes[entry & 0x3fffffffu];
        var lo=node.lo;
        var hi=node.hi;
        if singular {
            let center=(world*vec4<f32>((lo+hi)*0.5,1.0)).xyz;
            let half_extent=(hi-lo)*0.5;
            let radius=abs(world[0].xyz)*half_extent.x+abs(world[1].xyz)*half_extent.y+abs(world[2].xyz)*half_extent.z;
            lo=center-radius;
            hi=center+radius;
        }
        let interval = trace_interval(lo, hi, ray.origin, ray.direction, result.t);
        if interval.x > interval.y { continue; }
        if node.count == 0u {
            let next_axis = select(axis + 1u, 0u, axis == 2u) << 30u;
            let near_left = ray.direction[axis] > 0.0;
            stack[count] = next_axis | (node.left + u32(near_left));
            stack[count + 1u] = next_axis | (node.left + u32(!near_left));
            count += 2u;
            continue;
        }
        for (var i = node.left; i < node.left + node.count; i++) {
            let refs = triangle_refs(i);
            var a = geometry_vec3(vertex_at(refs.x));
            var edge1 = geometry_vec3(vertex_at(refs.y)) - a;
            var edge2 = geometry_vec3(vertex_at(refs.z)) - a;
            if singular {
                a=(world*vec4<f32>(a,1.0)).xyz;
                edge1=(world*vec4<f32>(edge1,0.0)).xyz;
                edge2=(world*vec4<f32>(edge2,0.0)).xyz;
            }
            let p = cross(ray.direction, edge2);
            let det = dot(edge1, p);
            if abs(det) * determinant < 1e-8 { continue; }
            let offset = ray.origin - a;
            let u = dot(offset, p) / det;
            if u < 0.0 || u > 1.0 { continue; }
            let q = cross(offset, edge1);
            let v = dot(ray.direction, q) / det;
            if v < 0.0 || u + v > 1.0 { continue; }
            let t = dot(edge2, q) / det;
            // At identical depths the original right-first traversal preferred the
            // later BVH leaf, then its first matching triangle.
            let preferred_tie = t == result.t && result.object != MISS && node.left > result.object;
            if t >= EPS && (t < result.t || preferred_tie) {
                result = Hit(t, i, vec2<f32>(u, v), instance);
                if any_hit { return result; }
            }
        }
    }
    return result;
}


fn closest(ray: Ray, limit: f32, any_hit: bool) -> Hit {
    var best = Hit(limit, MISS, vec2<f32>(0.0), MISS);
    if options[0].x == 0u {return best;}
    if !mesh_instanced() {return trace_blas(ray, limit, any_hit, 0u, MISS, 1.0);}
    var stack: array<u32,32>;
    stack[0] = 0u;
    var count = 1u;
    loop {
        if count == 0u { break; }
        count--;
        let entry = stack[count];
        let axis = entry >> 30u;
        let node = nodes[entry & 0x3fffffffu];
        let interval = trace_interval(node.lo, node.hi, ray.origin, ray.direction, best.t);
        if interval.x > interval.y {continue;}
        if node.count == 0u {
            let axis_bits = select(axis + 1u, 0u, axis == 2u) << 30u;
            let near_left = ray.direction[axis] > 0.0;
            stack[count] = axis_bits | (node.left + u32(near_left));
            stack[count+1u] = axis_bits | (node.left + u32(!near_left));
            count += 2u;
            continue;
        }
        for (var i = node.left; i < node.left + node.count; i++) {
            let at = instance_record(i);
            if (mesh_geometry[at+2u] & 1u) != 0u {continue;}
            let inv = trace_matrix(at+20u);
            // Keeping the transformed direction unnormalized preserves the world-space ray parameter.
            let local = Ray((inv * vec4<f32>(ray.origin,1.0)).xyz, (inv * vec4<f32>(ray.direction,0.0)).xyz);
            let hit = trace_blas(local, best.t, any_hit, mesh_geometry[at], i, select(bitcast<f32>(mesh_geometry[at+3u]),1.0,(mesh_geometry[at+2u] & 2u) != 0u));
            if hit.object != MISS {
                best = hit;
                if any_hit {return best;}
            }
        }
    }
    return best;
}
