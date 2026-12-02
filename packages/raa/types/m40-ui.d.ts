// UI brick additions (crates/raa-ui, bindings crates/raa-js/src/api/m40_ui.rs). The data layouts are
// the UI stream contract, docs/ui-stream.md (crates/raa-ui-stream). scripts/build-package.sh appends
// this file to index.d.ts; the `Engine` interface merges with the v0 declaration of the same name.

export interface UiStats {
  framesSubmitted: number;
  framesDrawn: number;
  /** Draw calls of the last drawn frame. */
  draws: number;
  /** Item instances of the last frame skipped because their asset handle is not resident. */
  missingAssets: number;
  bufferGrowths: number;
  targetRecreations: number;
}

export interface Engine {
  /** Creates the UI brick (pipelines created now) and installs it as the overlay of every presented frame. Idempotent. Call at load. */
  uiInit(): void;
  /** Removes the overlay and frees the brick. */
  uiDispose(): void;
  /** Adds or replaces an asset block (magic `UIA1`); returns its handle. Throws `api.invalid_argument` on a malformed block. */
  uiSetAsset(block: Uint32Array): number;
  uiReleaseAsset(handle: number): boolean;
  /** Dirty rect `[page, x, y, w, h]` of the 1024 px RGBA8 MSDF atlas page with its tightly packed bytes. */
  uiAtlasRect(rect: Uint32Array, bytes: Uint8Array): void;
  /** Stages a frame command buffer (magic `UIF1`); it is drawn at every present until `uiClear`. */
  uiSubmitFrame(words: Uint32Array): void;
  uiClear(): void;
  uiStats(): UiStats;
}
