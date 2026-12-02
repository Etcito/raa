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
  /** True when every pipeline is compiled (always true without async pipelines): await it at load before drawing. */
  uiPipelinesReady(): boolean;
  uiStats(): UiStats;
}

// ---- The UI runtime in wasm (crates/raa-ui-core, bindings crates/raa-js/src/api/m41_ui_core.rs) ----
// uaa's createUi in Rust: the document, layout, focus, bindings, animations, draw list and the lowering to the stream run
// inside the wasm and feed the brick directly (no command buffer crosses the JS boundary). The host keeps the DOM events,
// the fetches of the asset / document / font files, and (for WOFF2) the Brotli inflate.

export interface UiViewport {
  /** CSS px. */
  width: number;
  height: number;
  pixelRatio: number;
  safeArea?: { top: number; right: number; bottom: number; left: number };
}

export interface UiFontEntry {
  family: string;
  weight: number;
  /** TrueType/OpenType bytes, or a WOFF2 file (then `decompressed` is required). */
  bytes: Uint8Array;
  /** WOFF2 only: the inflated Brotli stream of `uiWoff2Stream(bytes)` (`new Response(new Blob([s]).stream().pipeThrough(new DecompressionStream('brotli')))`). */
  decompressed?: Uint8Array;
}

/** A decoded image for the `image` widgets (version 3 documents): RGBA8, straight alpha, row 0 = top. Images wider or taller than 1020 px are box-filtered down to fit one atlas page. */
export interface UiImageEntry {
  /** The widget's `file`. */
  file: string;
  width: number;
  height: number;
  rgba: Uint8Array;
}

export interface UiCoreConfig {
  /** Text of the `.ui-doc.json`. */
  doc: string;
  /** Texts of the `.ui.json` assets the document lists. */
  assets: string[];
  fonts: UiFontEntry[];
  /** One entry per `file` of an image widget; a missing one fails the create naming the widget. */
  images?: UiImageEntry[];
  viewport: UiViewport;
  nowMs?: number;
  /**
   * MSDF atlas distance range in px of the 48 px em glyph bitmaps. The one documented text-quality setting: 16 (default)
   * keeps outlines of up to about 3 px clear of the shader's range / 2 clamp (a clamped outline fills the whole glyph quad);
   * 8 is the old renderer's value.
   */
  atlasRangePx?: number;
  /** New MSDF glyphs generated per frame at most (default 2; `Infinity` = unlimited). A glyph the warm-up did not cover is drawn by a following frame. */
  glyphBudget?: number;
  /** Characters generated at warm-up for every font of the document besides its own texts (default digits and common symbols). */
  warmCharset?: string;
}

export interface UiCoreProps {
  /** A string applies to the first text slot (or a label); a record goes by slot id. */
  text?: string | Record<string, string>;
  value?: number;
  disabled?: boolean;
  visible?: boolean;
  opacity?: number;
  fill?: string;
}

export type UiCoreEvent =
  | { kind: 'action'; screen: string; widget: string; action: string }
  | { kind: 'back'; screen: string }
  | { kind: 'focus'; screen: string; widget: string | null }
  | { kind: 'screen'; from: string | null; to: string }
  /**
   * Version 4 option widgets ask the host for a new value (the widget never changes itself; push it back with `uiCoreBind`
   * or `uiCoreSet(widget, {value})`): a toggle's 0 or 1, a stepper's option index, a slider's snapped value, or 0 and the
   * captured key `code` of a keycapture. `action` is the widget's `action` string.
   */
  | { kind: 'change'; screen: string; widget: string; action: string; value: number; code?: string }
  /** A keycapture widget starts (`on: true`) or stops waiting for a key; while on, send keys with `uiCoreInput('capture', code)`. */
  | { kind: 'capture'; screen: string; widget: string; action: string; on: boolean };

/** One laid-out widget of the current screen, CSS px (multiply by the pixel ratio for canvas px). */
export interface UiCoreElement {
  id: string;
  type: 'button' | 'panel' | 'badge' | 'icon' | 'label' | 'progress' | 'list' | 'group' | 'image' | 'toggle' | 'stepper' | 'slider' | 'keycapture';
  x: number;
  y: number;
  w: number;
  h: number;
}

/** The compressed table stream of a WOFF2 file, for the host to inflate. */
export function uiWoff2Stream(bytes: Uint8Array): Uint8Array;

export interface Engine {
  /** Creates the runtime (and the brick when needed); replaces a previous one. Throws on an invalid document, asset or font. */
  uiCoreCreate(config: UiCoreConfig): void;
  uiCoreDestroy(): void;
  /** Load-time warm-up, await it before the first frame: assets prepared and uploaded, glyphs generated and uploaded. With `screens` only those screens' glyphs and images are prepared (the others: enqueue them and step). */
  /** Presents one frame holding only the UI over a flat linear colour (the graph does not run): a loading screen that keeps moving while the scene's pipelines compile. */
  uiPresentOnly(r: number, g: number, b: number): void;
  uiCoreWarmup(screens?: string[]): { assets: number; glyphs: number; pages: number };
  /** Queues the glyphs of these screens for `uiCoreWarmStep` (in this order; screens already queued or warmed are skipped). */
  uiCoreWarmEnqueue(screens: string[]): void;
  /** Prepares up to `maxGlyphs` queued glyphs and uploads them; returns the glyphs still queued (0 = done). A screen shown before its glyphs are ready generates them in its frame. */
  uiCoreWarmStep(maxGlyphs: number): number;
  /** Lowers the current screen and hands it to the brick; drawn at every present until `uiClear` / `uiCoreDestroy`. Works while the 3D simulation is paused. */
  /** Returns true when the frame changed (and was submitted), false when nothing changed and the previous frame stays. */
  uiCoreRender(): boolean;
  uiCoreUpdate(nowMs: number): void;
  uiCoreResize(viewport: UiViewport): void;
  uiCoreShow(screen: string, animate: boolean): void;
  uiCoreSet(widget: string, props: UiCoreProps): void;
  /** Values in `uiCoreValueNames()` order, `values[row * names.length + slot]`; `rows` maps a scope name to its row (default row 0). */
  uiCoreBind(values: Float64Array, rows?: Record<string, number>): void;
  uiCoreUnbound(): string[];
  uiCoreValueNames(): string[];
  /**
   * 'nav' (`arg` up|down|left|right; left/right on a focused toggle, stepper or slider change its value instead of moving),
   * 'activate' (down|up), 'back' (cancels a key capture instead of emitting back), 'pointer' (move|down|up|leave, x y in CSS
   * px), 'capture' (`arg` = the key code for the capturing keycapture widget: emits change then capture off; '' cancels).
   */
  uiCoreInput(kind: 'nav' | 'activate' | 'back' | 'pointer' | 'capture', arg: string, x: number, y: number): void;
  uiCoreEvents(): UiCoreEvent[];
  uiCoreScreen(): string;
  uiCoreFocused(): string | undefined;
  /** The keycapture widget waiting for a key, undefined when none. */
  uiCoreCapturing(): string | undefined;
  uiCoreStateOf(widget: string): 'normal' | 'hover' | 'pressed' | 'disabled' | 'focus';
  /** `[x, y, w, h]` CSS px, undefined when hidden or not on the current screen. */
  uiCoreRect(widget: string): [number, number, number, number] | undefined;
  /** Topmost widget at a CSS px point (the editor's picking). */
  uiCoreHit(x: number, y: number): string | undefined;
  /** The laid-out widgets in paint order: the Layers panel list and the selection handles of the editor's gameUI mode. */
  uiCoreElements(): UiCoreElement[];
}
