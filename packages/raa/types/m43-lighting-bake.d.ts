// S52 "Baked lighting": the full WebGPU engine bakes the static lighting the WebGL2 baseline path
// draws (api/m43_lighting_bake.rs, docs/api/m43-lighting-bake.md). scripts/build-package.sh
// appends this file to index.d.ts; the `Engine` interface below merges with the v0 declaration.

/** Options of {@link Engine.bakeLightingPoints}. Every field is optional. */
export interface LightingBakeOptions {
  /** Cosine-weighted hemisphere rays per point, a whole number in 1..1024. Default 64. */
  samples?: number;
  /** Distance (m) over which a hit darkens the near-field AO. Default 1.5. */
  aoRadius?: number;
  /** Ray origins are pushed this far (m) along the normal. Default 0.01. */
  normalBias?: number;
  /** Bake the sun's direct light (traced visibility over a soft cone). Default false. */
  sun?: boolean;
  /** Half-angle of the soft sun cone in degrees. Default 1. */
  sunAngleDeg?: number;
  /** Bake the local lights' direct light (traced visibility, falloff and cone). Default false. */
  lights?: boolean;
  /** Read the DDGI probe field when the render graph runs it. Default true. */
  ddgi?: boolean;
  /** Where the field has no confidence (or without DDGI), estimate the sky and one bounce. Default true. */
  skyFill?: boolean;
  /** Sky radiance at the zenith / horizon (linear rgb) for the estimate. Default the scene ambient. */
  skyZenith?: Vec3;
  skyHorizon?: Vec3;
  /** Radiance of a surface a sky ray hits, for the estimate. Default 0.3 x (ambient + 0.15 x sun). */
  bounce?: Vec3;
  /** Length (m) of sun and sky rays. Default 500. */
  far?: number;
  /** Seed of the per-point ray rotation. Default 0. */
  seed?: number;
  /** Overrides of the scene sun: unit vector toward the sun, colour x intensity. */
  sunDirection?: Vec3;
  sunRadiance?: Vec3;
}

/** {@link Engine.bakeLightingInfo}: the scene facts a bake reads. */
export interface LightingBakeInfo {
  /** The DDGI probe field is active (the graph runs pass.gi.ddgi). */
  ddgi: boolean;
  /** Triangles and instances of the trace geometry (last frame or bake; 0 before either). */
  triangles: number;
  instances: number;
  sun: { direction: Vec3; radiance: Vec3 };
  ambient: Vec3;
  /** Local lights a bake with `lights` evaluates (point, spot, area; lights that are off left out). */
  lights: number;
}

export interface Engine {
  /**
   * Bakes the lighting at `points` (6 floats per point: world position then world normal; at
   * most 262144 points per call) against the scene as the last frame drew it (every instance of the
   * trace geometry occludes). Resolves to 8 floats per point: indirect rgb (the DDGI field
   * x near-field AO, filled by the estimate where the field has no confidence), AO, direct rgb,
   * the share of rays that hit a back face (a point inside geometry). Units of L: diffuse =
   * base x L x (1 - metallic). WebGPU engine only. Refusal: `bake.invalid`.
   */
  bakeLightingPoints(points: Float32Array, options?: LightingBakeOptions): Promise<Float32Array>;
  bakeLightingInfo(): LightingBakeInfo;
  /** Frees the trace geometry's GPU buffers again when no pass of the graph needs them. */
  releaseBakeGeometry(): void;
}
