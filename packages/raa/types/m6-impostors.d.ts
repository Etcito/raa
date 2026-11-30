// Automatic octahedral mesh impostors: asynchronous full-sphere bake, one shared atlas,
// one instanced two-triangle draw per pass and automatic LOD groups.
// Binding: crates/raa-js/src/api/m39_octahedral_impostors.rs. scripts/build-package.sh
// appends this file to index.d.ts; the `Engine` interface below merges with the v0
// declaration of the same name.

/** Input of {@link Engine.prepareOctahedralImpostor}. */
export interface OctahedralImpostorDesc {
  /**
   * Caller-owned identity of the source content. Requests with equal key, grid,
   * resolution, material, budgetMiB and persist share one reference-counted bake. RAA
   * does not hash content: change the key when mesh, materials or textures change.
   */
  key: string;
  /** Scene node: the object frame of the bake. Unused with `data`. */
  root: number;
  /** The complete LOD0 instance handles of one placement. Unused with `data`. */
  instances: number[];
  /** Octahedral grid points per side over the full sphere, an integer in 4..16. */
  grid: number;
  /**
   * Texels per view before silhouette cropping. Unique views x resolution² may not
   * exceed 2^24 (`impostor.budget`).
   */
  resolution: 64 | 128 | 256 | 512;
  /** Hard cap on this asset's resident atlas bytes, in MiB. */
  budgetMiB: number;
  /** A material handle that replaces every source material in the bake only. */
  material?: number;
  /** Keep the serialized bake for {@link Engine.exportOctahedralImpostor}. */
  persist?: boolean;
  /** A previous export: published without any capture or read-back. */
  data?: Uint8Array;
}

/** One placement's automatic LOD group. The engine owns the impostor's two triangles. */
export interface OctahedralImpostorGroupDesc {
  /** Scene node whose world transform places the impostor. */
  root: number;
  /** This placement's LOD0 instance handles; disjoint across all LOD groups. */
  full: number[];
  /** A ready atlas handle, possibly baked from another placement of the same source. */
  atlas: number;
  /** Full geometry switches to the impostor below this projected diameter (backing px). */
  switchPixels: number;
  /** The impostor returns to full geometry above switchPixels + hysteresisPixels. */
  hysteresisPixels: number;
  /** Default 'auto'; 0 forces full geometry, 1 the impostor. */
  level?: 'auto' | 0 | 1;
  /** Default true. */
  castShadow?: boolean;
}

export interface OctahedralImpostorGroupState {
  level: 0 | 1;
  /**
   * False until a view prepared it, while the impostor pipelines compile for a level 1
   * request (level then reads 0), and after its atlas or a resource was lost.
   */
  ready: boolean;
  error: string | null;
}

export interface OctahedralImpostorStats {
  assets: number;
  pendingBakes: number;
  atlasPages: number;
  /** Allocated GPU bytes of all atlas pages (22,020,096 per page). */
  atlasBytes: number;
  atlasBudgetBytes: number;
  /**
   * Cumulative creations of the atlas texture set (first asset and page growth) and of
   * the instance buffer; both stay constant over steady-state frames.
   */
  atlasAllocations: number;
  instanceBufferAllocations: number;
  /** 4x4-texel blocks the resident two-triangle footprints own. */
  reservedBlocks: number;
  /** Blocks their bounding rectangles with the same gutters would own. */
  rectangleBlocks: number;
  /** Level-0 texels: reservedBlocks x 16 and rectangleBlocks x 16. */
  reservedTexels: number;
  rectangleTexels: number;
  /** Texels the source silhouettes cover. */
  occupiedTexels: number;
  /**
   * Measured packing: block rows (256 blocks wide, 256 rows per page) each asset needs
   * alone on empty pages, summed, with shaped packing and with rectangle packing.
   */
  packedBlockRows: number;
  rectanglePackedBlockRows: number;
  /** Placements, shadow-casting placements and distinct assets of the last view. */
  instances: number;
  shadowInstances: number;
  sources: number;
  /** Native draw calls of the last view: at most 1 prepass, 1 forward ... */
  prepassDrawCalls: number;
  forwardDrawCalls: number;
  /** ... and one per rendered shadow layer (`shadowLayers`). */
  shadowDrawCalls: number;
  shadowLayers: number;
  trianglesPerInstance: 2;
  /**
   * The camera impostor pipelines are compiled: groups may now hide full geometry. The
   * draw-call counters count recorded draws; while this is false, wgpu drops the draws of
   * still-compiling pipelines (Engine.setAsyncPipelines) before they reach WebGPU.
   */
  pipelinesReady: boolean;
}

export interface Engine {
  /**
   * Resolves with the atlas handle once the asset is resident and drawable. Capture work
   * is submitted by this call; one read-back, CPU processing and the upload follow
   * outside frames. The sources are only read and stay visible. Each resolved call takes
   * one reference.
   * @throws RaaError (rejection) `impostor.invalid`, `impostor.budget`,
   *   `impostor.bake_failed`, `core.gpu`, `api.disposed`.
   */
  prepareOctahedralImpostor(desc: OctahedralImpostorDesc): Promise<number>;

  /**
   * Registers or replaces group `id`, or removes it with null. A refusal changes
   * nothing. Removal restores the caller visibility of `full`.
   * @throws RaaError `impostor.invalid`, `api.disposed`.
   */
  setOctahedralImpostorGroup(id: string, desc: OctahedralImpostorGroupDesc | null): void;

  /** The last prepared status of group `id`, or null. */
  octahedralImpostorGroupState(id: string): OctahedralImpostorGroupState | null;

  /**
   * Drops one reference. The last one shows the full geometry of dependent groups and
   * frees the asset's atlas blocks.
   * @throws RaaError `impostor.invalid` (unknown or released), `api.disposed`.
   */
  releaseOctahedralImpostor(atlas: number): void;

  /**
   * The versioned serialized bake of an asset prepared with `persist`. Storage is the
   * host's; pass the bytes back as `data`.
   * @throws RaaError `impostor.invalid`, `api.disposed`.
   */
  exportOctahedralImpostor(atlas: number): Uint8Array;

  /**
   * Caps all atlas pages (default 256 MiB).
   * @throws RaaError `impostor.budget` (below the allocated pages), `impostor.invalid`.
   */
  setOctahedralImpostorAtlasBudget(mib: number): void;

  octahedralImpostorStats(): OctahedralImpostorStats;
}
