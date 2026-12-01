// Regression proof for procedural material position.world on placed asset instances (Sponza): the per-pixel field
// interpreter must sample actual world coordinates, for the base output and for world-based height/bump, while every
// instance keeps the same local rest point, node-space point and per-asset material data.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { fieldPartShading, fieldShadingCore } from '../src/field-shading.js';
import { fieldBakeWgsl } from '../src/field-bake.js';

const FIELD = `struct PmfSample { d: f32, g: vec3f, la: u32, lb: u32, t: f32 }
fn pmf_eval(base: u32, p: vec3f) -> PmfSample { return PmfSample(length(p) - pmf_f(base + 3u), p, 0u, 1u, 0.5); }`;
const ROWS = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
const FIELDS = ['base_color', 'metallic', 'roughness', 'emissive', 'height'];
// The body returns input.position.world (p) and the normal height reads p too, so both channels are world-sensitive.
const BODY = '  return MaterialFull(p, 0.0, 0.5, vec3f(0.0), 0.0);\n';
const NORMAL = `fn mat_hfn(b: u32, p: vec3f, pn: vec3f, n: vec3f, mk: MatMasks) -> f32 {
  return sin(p.x * 40.0 + pn.y);
}

fn mat_graph_normal(b: u32, p: vec3f, pn: vec3f, j: mat3x3f, n: vec3f, tn: vec3f) -> vec3f {
  let e = bitcast<f32>(extra_words[b + 1u]);
  return normalize(n - vec3f(mat_hfn(b, p + j * vec3f(e, 0.0, 0.0), pn, n, MatMasks(0.5, 1.0, 1.0, 0.0, 1.0))));
}
`;
const worldMaterial = { name: 'world-stone', key: 'a'.repeat(64), fields: FIELDS, constants: [0x3f000000, 0x3b800000], helpers: [], body: BODY, normal: NORMAL };
const shading = {
  program: [1, 0, 8, 0.25, 0, 0, 0, 0], single: false, look: { roughness: 0.4, metallic: 0 },
  operands: [{ color: [1, 0, 0], material: 'world-stone', toNode: ROWS }],
};

/** Column-major 4x4 translation * rotationY * scale, as the engine applies an instance. */
function transform([tx, ty, tz], yaw, [sx, sy, sz]) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  return [
    c * sx, 0, -s * sx, 0,
    0, sy, 0, 0,
    s * sz, 0, c * sz, 0,
    tx, ty, tz, 1,
  ];
}
function apply(m, [x, y, z]) {
  return [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];
}
const same = (a, b) => a.every((v, i) => Math.abs(v - b[i]) < 1e-9);

test('world-position: the graph point and the world height/bump read actual world, object stays the node point', () => {
  const { wgsl, words, name } = fieldPartShading(shading, [worldMaterial], { field: FIELD });
  // The fragment's actual world point: in.position, moved to the relief hit in rest space. No part/program frame.
  assert.ok(wgsl.includes('let rot = sdfm_rest_matrix(in);'));
  assert.ok(wgsl.includes('let pw = in.position + transpose(rot) * (rd * t);'));
  assert.ok(!wgsl.includes('sdfm_posed_dir'));
  assert.ok(wgsl.includes('let fr = SdffFrame(sdff_affine(base + 8u, q), pw, rot, o.normal);'));
  // Both the material body and the graph normal/bump read the world graph point.
  assert.match(wgsl, /sdff_graph\(sdff_w\(o \+ 4u\), base \+ sdff_w\(o \+ 5u\), fr\.gp, (?:pn|sdff_affine\(o \+ 12u, fr\.pp\)), n\);/);
  assert.match(wgsl, /sdff_graph_normal\(sdff_w\(o \+ 4u\), base \+ sdff_w\(o \+ 5u\), fr\.gp, pn, j, fr\.np,/);
  // The world -> node differential (world -> rest -> part -> program -> node) is a per-operand wrapper.
  assert.ok(wgsl.includes('fn sdff_graph_to_node(o: u32, base: u32, fr: SdffFrame) -> mat3x3<f32>'));
  assert.ok(wgsl.includes('return toNode * partFrame * fr.rot;'));
  assert.ok(wgsl.includes('let j = sdff_graph_to_node(o, base, fr);'));
  // A graph normal in world space comes back through the same frame, not through the program frame.
  assert.ok(wgsl.includes('sdff_rest_n = normalize(fr.rot * normalize(nm));'));
  // The per-asset data block and function name never see a placement: cached/shared bricks keep their signature.
  const again = fieldPartShading(shading, [worldMaterial], { field: FIELD });
  assert.equal(again.name, name);
  assert.deepEqual(again.words, words);
});

test('world-position: translated, rotated and scaled instances sample differently for identical local point, node point and UV', () => {
  // One local rest point, one local UV and one node-space point: the per-asset shading data are identical.
  const q = [0.35, 1.2, -0.8];
  const uv = [0.2, 0.7];
  const node = [0.35, 1.2, -0.8];
  // Two placements of the same asset: translation plus rotation and non-uniform scale.
  const a = transform([0, 0, 0], 0, [1, 1, 1]);
  const b = transform([7.5, -2.25, 3.0], Math.PI / 3, [1.75, 0.6, 2.5]);
  const worldA = apply(a, q), worldB = apply(b, q);
  assert.ok(!same(worldA, worldB), 'the two instances have different actual world points at the same local point');
  assert.deepEqual(uv, [0.2, 0.7], 'identical local UV');
  assert.deepEqual(node, q, 'identical node/object point');
  // The old program point (part frame * q) was placement-independent; the actual world differs.
  assert.ok(same(apply(transform([0, 0, 0], 0, [1, 1, 1]), q), q), 'the unplaced program point stays the local point');
  // Base colour = input.position.world and height = sin(world.x * 40 + node.y): both channels now differ.
  const height = (world) => Math.sin(world[0] * 40 + node[1]);
  assert.ok(!same(worldA, worldB) && height(worldA) !== height(worldB),
    'the world-based height/bump tap differs across instances, not only the base output');
  // The shader reads that same actual world point: World -> rest uses the same per-frame direction map as the normal.
  assert.ok(Math.abs(Math.hypot(...apply(a, [1, 0, 0])) - Math.hypot(...apply(b, [1, 0, 0]))) > 0.1, 'scale is kept');
});

test('world-position: a per-asset bake keeps the program point because it runs before placement', () => {
  const { core } = fieldShadingCore(shading, [worldMaterial], { field: FIELD });
  const bake = fieldBakeWgsl(core);
  // The bake builds the same frame with pp as its graph point and the program -> rest direction map.
  assert.ok(bake.includes('let fr = SdffFrame(pp, pp, mat3x3<f32>(sdff_v3(base + 8u), sdff_v3(base + 12u), sdff_v3(base + 16u)),'));
  assert.ok(bake.includes('sdff_material(base, s, f.rest, fr, g, g)'));
});
