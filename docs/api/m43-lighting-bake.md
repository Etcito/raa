# RAA API m43: lighting bake

The declarations are in `packages/raa/types/m43-lighting-bake.d.ts`; the package build appends
them to `packages/raa/index.d.ts`. The full WebGPU engine bakes the static lighting that the
WebGL2 baseline path draws instead of GI and AO (S52 "Baked lighting"). The bake reads the
engine's own scene: the trace geometry of the mesh BVH (raa-sdf-trace `MeshTraceScene`), the
DDGI probe field when the graph runs `pass.gi.ddgi`, the sun, the ambient and the local lights.

```ts
interface Engine {
  bakeLightingPoints(points: Float32Array, options?: LightingBakeOptions): Promise<Float32Array>
  bakeLightingInfo(): LightingBakeInfo
  releaseBakeGeometry(): void
}
```

## bakeLightingPoints

The input holds 6 floats per point: world position, then world normal. One call accepts at most
262144 points. The caller cuts the work into chunks; sdfm sizes them for about 40 ms of GPU time
each, so no submit comes near the watchdog. The promise resolves to 8 floats per point:

| floats | meaning |
| --- | --- |
| 0..2 | indirect irradiance rgb |
| 3 | near-field AO, from 0 (closed) to 1 (open) |
| 4..6 | direct rgb (sun and local lights; 0 unless `sun` / `lights`) |
| 7 | share of hemisphere rays that hit a back face (above about 0.4, the point is inside geometry) |

The units are those of the baseline consumer: `diffuse = base_color * L * (1 - metallic)`.

The kernel (`crates/raa-sdf-trace/src/wgsl/mesh_bake.wgsl`, one thread per point) works as follows:

- Indirect light: it casts `samples` cosine-weighted rays over the normal's hemisphere. A Fibonacci
  set is rotated per point, so neighbouring vertices do not share the same banding.
- AO: a miss counts 1 and a hit at distance t counts `sat(t / aoRadius)^2`.
- DDGI: with the field active, `indirect = raa_ddgi_sample(p, n) * ao`, weighted by the field's
  confidence. Where the field has no confidence, or there is no DDGI, a sky estimate fills the rest.
  The same rays then run to `far`: a miss takes the sky gradient (zenith to horizon) and a hit
  takes the `bounce` radiance. The estimate is weighted by `1 - confidence`.
- Direct sun: `max(samples / 4, 4)` any-hit rays over a cone of `sunAngleDeg`. The result is
  `radiance * n.l * visible / pi`.
- Direct local lights: point, spot and area lights. Each light gets `max(samples / 8, 1)` shadow
  rays, jittered over 0.7 x its radius. Its falloff is the engine's `window^2 / max(d^2, 0.04)`,
  and a spot fades between its inner and outer cones. Directional lights and lights that are off
  are skipped.

The occluders are every instance the trace geometry holds, as the last frame drew them; the host
leaves animated objects out of the bake points.
Refusal: `bake.invalid` (a malformed point array, too many points, or a setting out of range).

## bakeLightingInfo

`{ ddgi, triangles, instances, sun: { direction, radiance }, ambient, lights }`: what a bake
would read. Hosts use it to warn when there is no DDGI and to key re-bakes on the lighting.

## releaseBakeGeometry

Frees the BVH buffers built for the bake when no pass of the graph keeps them.

## Consumer side (baseline)

The baseline engine reads the result through `setBakedLighting(instance, indirect, direct?)`.
Each array holds per-vertex RGBM8 in the instance mesh's vertex order, `meshVertexCount(mesh) * 4`
bytes, decoded as `L = rgb / 255 * a / 255 * 8`. Dynamic objects read
`setBakedProbes({ origin, spacing, dims, cubes })`: 18 floats per probe, an ambient cube in the
face order +X, -X, +Y, -Y, +Z, -Z, with probe index `x + nx * (y + ny * z)`. The graph node
`gl.baked` selects `off`, `indirect` or `all`. sdfm stores the bake as
`levels/<id>.lighting.bin` (format `sdfm.level-lighting`).
