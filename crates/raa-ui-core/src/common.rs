//! Shared small types: vectors, affines, boxes and the error type (uaa `errors.ts`).

pub type Vec2 = [f64; 2];
/// `[a, b, c, d, e, f]`: x' = a x + c y + e, y' = b x + d y + f (as Canvas2D / SVG).
pub type Affine2 = [f64; 6];

/// A decoded image of an `image` widget: RGBA8, straight alpha, row 0 = top (`width * height * 4` bytes).
#[derive(Debug, Clone, PartialEq)]
pub struct ImageData {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Box2 {
    pub min: Vec2,
    pub max: Vec2,
}

/// uaa's `UaaErrorCode`, spelled as in TypeScript by [`UaaErrorCode::as_str`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UaaErrorCode {
    UiAssetFormat,
    UiAssetVersion,
    UiAssetSchema,
    UiAssetLimit,
    UiDocSchema,
    UiDocRef,
    FontLoad,
    FontMissing,
    FontGlyph,
    GpuUnavailable,
    RendererState,
}

impl UaaErrorCode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UiAssetFormat => "UI_ASSET_FORMAT",
            Self::UiAssetVersion => "UI_ASSET_VERSION",
            Self::UiAssetSchema => "UI_ASSET_SCHEMA",
            Self::UiAssetLimit => "UI_ASSET_LIMIT",
            Self::UiDocSchema => "UI_DOC_SCHEMA",
            Self::UiDocRef => "UI_DOC_REF",
            Self::FontLoad => "FONT_LOAD",
            Self::FontMissing => "FONT_MISSING",
            Self::FontGlyph => "FONT_GLYPH",
            Self::GpuUnavailable => "GPU_UNAVAILABLE",
            Self::RendererState => "RENDERER_STATE",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct UaaIssue {
    pub code: UaaErrorCode,
    /// JSON path, e.g. `render.states.hover.items[2].parts[0].loops[1]`.
    pub path: String,
    pub message: String,
}

/// uaa's `UaaError`: the first issue is the headline, `issues` holds all of them.
#[derive(Debug, Clone, PartialEq)]
pub struct UaaError {
    pub code: UaaErrorCode,
    pub path: String,
    pub message: String,
    pub issues: Vec<UaaIssue>,
}

impl UaaError {
    pub fn new(code: UaaErrorCode, path: impl Into<String>, message: impl Into<String>) -> Self {
        let (path, message) = (path.into(), message.into());
        let issues = vec![UaaIssue {
            code,
            path: path.clone(),
            message: message.clone(),
        }];
        Self {
            code,
            path,
            message,
            issues,
        }
    }
}

impl core::fmt::Display for UaaError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} at '{}': {}",
            self.code.as_str(),
            self.path,
            self.message
        )
    }
}
impl std::error::Error for UaaError {}

/// One segment of a glyph contour (font units, y up): a line or an exact cubic (uaa fonts.ts).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GlyphSeg {
    Line { p: Vec2 },
    Cubic { c1: Vec2, c2: Vec2, p: Vec2 },
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlyphContour {
    pub start: Vec2,
    pub segs: Vec<GlyphSeg>,
}

/// uaa `GlyphOutline`: glyph index, advance and contours in font units.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphOutline {
    pub index: u32,
    pub advance: f64,
    pub contours: Vec<GlyphContour>,
}
