//! Shader composition (S11) and naga validation of composed WGSL.

use std::borrow::Cow;

use naga::valid::{Capabilities, ValidationFlags, Validator};

use crate::error::ShaderError;
use crate::ids::{MaterialFnId, PassKind, SlotId, VariantKey};
use crate::registry::MaterialFnRegistry;
use crate::{
    CLOUD_SHADOW_WGSL, DEPTH_WGSL, LIB_WGSL, LOCAL_LIGHTING_WGSL, PASS_FORWARD_WGSL,
    PASS_FURSHELL_WGSL, PASS_PREPASS_WGSL, PASS_SHADOW_WGSL, PASS_TRANSPARENT_WGSL,
    PASS_VG_GBUFFER_WGSL, PASS_VG_SHADE_WGSL, PRELUDE_WGSL, VARIANT_FLAG_DEPTH_ONLY,
    VARIANT_FLAG_FORWARD_LAYER_INTERLACED, VARIANT_FLAG_FORWARD_LAYER_SIGNALS,
    VARIANT_FLAG_FORWARD_LAYERS, VG_SURFACE_WGSL,
};

/// Inserted after the material function when it defines no `material_vertex`.
const PASSTHROUGH_MATERIAL_VERTEX: &str =
    "fn material_vertex(in: VertexMaterialInput) -> VertexMaterialOutput {
    return VertexMaterialOutput(in.local_position, in.normal);
}
";

/// Foliage material parts, assembled by [`Composer::compose_foliage`] only.
const FOLIAGE_MATERIAL_WGSL: &str = include_str!("wgsl/foliage_material.wgsl");
/// TRANSPARENT | TRANSMISSIVE draw-class bits (S10), never set on a foliage variant.
const FOLIAGE_TRANSLUCENT_CLASSES: u32 = 3;

/// FNV-1a 64-bit offset basis and prime.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Octahedral impostor runtime parts, assembled by [`Composer::compose_impostor`] only.
const IMPOSTOR_WGSL: &str = include_str!("wgsl/pass_impostor.wgsl");

/// The pipeline stage of [`Composer::compose_impostor`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ImpostorStage {
    /// Depth, normal, material and motion targets; atlas in group 2.
    Prepass,
    /// The shared opaque lighting into the HDR target; atlas in group 2.
    Forward,
    /// Depth only through an alpha-tested fragment; caster in group 2, atlas in group 3.
    Shadow,
}

impl ImpostorStage {
    /// The bind group of the impostor atlas in this stage's modules.
    pub const fn atlas_group(self) -> u32 {
        match self {
            ImpostorStage::Prepass | ImpostorStage::Forward => 2,
            ImpostorStage::Shadow => 3,
        }
    }
}

/// Implementation of one slot function (S11). `wgsl` defines exactly
/// [`SlotId::fn_name`] plus private helpers prefixed `raa_<provider>_`.
#[derive(Clone, Debug)]
pub struct SlotProvider {
    pub slot: SlotId,
    /// The highest priority on a slot wins; the default providers use 0.
    pub priority: i32,
    pub provider: &'static str,
    pub wgsl: Cow<'static, str>,
}

/// Builds the WGSL module of a shader variant from the registry and the slot providers.
#[derive(Clone, Debug, Default)]
pub struct Composer {
    providers: Vec<SlotProvider>,
    /// The Transparent pass composes the DDGI probe lookup without binding 21: set when the
    /// device has fewer than 9 fragment storage buffers, where raa-pipeline lays the
    /// transparent group 1 out without binding 21 (`GroupSet::Transparent`).
    transparent_without_probes: bool,
}

impl Composer {
    /// A composer without slot providers.
    pub fn new() -> Composer {
        Composer::default()
    }

    /// Whether the Transparent pass may read the spherical/DDGI data (group 1 binding 21). With
    /// `false` its module declares no binding 21 and the probe lookup of pass_transparent is a
    /// stub (`raa_ddgi_active()` false): the transparent layout of a device with fewer than 9
    /// fragment storage buffers has no binding 21. Default `true`.
    pub fn set_transparent_probes(&mut self, enabled: bool) {
        self.transparent_without_probes = !enabled;
    }

    /// Installs a provider. Refuses `shader.slot_conflict` when the slot already has a
    /// provider with the same priority (the composer is then unchanged).
    pub fn add_slot(&mut self, p: SlotProvider) -> Result<(), ShaderError> {
        if let Some(other) = self
            .providers
            .iter()
            .find(|q| q.slot == p.slot && q.priority == p.priority)
        {
            return Err(ShaderError::new(
                ShaderError::SLOT_CONFLICT,
                format!(
                    "slot {:?} (`{}`): providers {:?} and {:?} both have priority {}",
                    p.slot,
                    p.slot.fn_name(),
                    other.provider,
                    p.provider,
                    p.priority
                ),
            ));
        }
        self.providers.push(p);
        Ok(())
    }

    /// The provider of `slot` with the highest priority.
    pub fn winner(&self, slot: SlotId) -> Option<&SlotProvider> {
        // Priorities on one slot are distinct (add_slot), so the maximum is unique.
        self.providers
            .iter()
            .filter(|p| p.slot == slot)
            .max_by_key(|p| p.priority)
    }

    /// FNV-1a (64-bit) over the winner of every slot in [`SlotId::ALL`] order: provider
    /// name, priority and source, each length-prefixed; a slot without provider hashes a
    /// marker byte. Providers that do not win do not change it.
    pub fn slots_hash(&self) -> u64 {
        let mut h = FNV_OFFSET;
        for slot in SlotId::ALL {
            match self.winner(slot) {
                Some(p) => {
                    h = fnv1a(h, &[1]);
                    h = fnv1a(h, &(p.provider.len() as u64).to_le_bytes());
                    h = fnv1a(h, p.provider.as_bytes());
                    h = fnv1a(h, &p.priority.to_le_bytes());
                    h = fnv1a(h, &(p.wgsl.len() as u64).to_le_bytes());
                    h = fnv1a(h, p.wgsl.as_bytes());
                }
                None => h = fnv1a(h, &[0]),
            }
        }
        h
    }

    /// The WGSL module of `key`, in the S11 order: PRELUDE, LIB, the S25 cloud shadow
    /// sampler, the material function, a passthrough `material_vertex` when the function
    /// defines none, the winner of each slot in [`SlotId::ALL`] order, shared local lighting,
    /// then the pass entry points preceded by the variant
    /// constants `RAA_MSAA` and `RAA_VARIANT_FLAGS`. A [`PassKind::VG`] kind
    /// inserts [`DEPTH_WGSL`] and [`VG_SURFACE_WGSL`] after the local lighting and before
    /// its pass body. The cloud shadow sampler consumes the
    /// weather declarations already in PRELUDE and is available to every provider. Refuses `shader.unknown_fn` when the
    /// registry has no function `key.material_fn` and `shader.slot_missing` when a slot has
    /// no provider. The result is not validated (see [`Composer::validate`]).
    pub fn compose(
        &self,
        reg: &MaterialFnRegistry,
        key: &VariantKey,
    ) -> Result<String, ShaderError> {
        self.compose_pass(reg, key, None)
    }

    /// Composes an unlit billboard bake with diffuse, object normal and opacity targets.
    /// Call [`Composer::validate`] before creating a pipeline. The pipeline must use depth
    /// testing and clear its colour targets to zero.
    ///
    /// Handoff: `Composer::compose_billboard_bake` composes the shader for Render eight directions into the bake targets.
    pub fn compose_billboard_bake(
        &self,
        reg: &MaterialFnRegistry,
        key: &VariantKey,
    ) -> Result<String, ShaderError> {
        self.compose_pass(
            reg,
            key,
            Some(include_str!("wgsl/pass_billboard_bake.wgsl")),
        )
    }

    /// Composes the octahedral impostor bake: the vertex stage of the billboard bake with
    /// albedo/coverage, object normal/roughness, depth/metallic/AO and linear emissive
    /// targets. The pipeline depth tests an orthographic view and clears colour to zero.
    pub fn compose_impostor_bake(
        &self,
        reg: &MaterialFnRegistry,
        key: &VariantKey,
    ) -> Result<String, ShaderError> {
        let bake = include_str!("wgsl/pass_billboard_bake.wgsl");
        let vertex = &bake[..bake
            .find("struct RaaBakeTargets")
            .expect("the billboard bake declares RaaBakeTargets")];
        let body = format!("{vertex}{}", include_str!("wgsl/pass_impostor_bake.wgsl"));
        self.compose_pass(reg, key, Some(&body))
    }

    /// Composes the octahedral impostor runtime of `stage`. It does not depend on any
    /// source material: the standard-model surface comes from the baked atlas, and Forward
    /// shades it with the same `raa_opaque_lighting` and slot providers as opaque meshes.
    pub fn compose_impostor(
        &self,
        reg: &MaterialFnRegistry,
        stage: ImpostorStage,
        msaa: u32,
        flags: u32,
    ) -> Result<String, ShaderError> {
        let part = |name| marked_part(IMPOSTOR_WGSL, "// raa impostor part: ", name);
        let common = part("common").replace("RAA_IMP_GROUP", &stage.atlas_group().to_string());
        let (pass, body) = match stage {
            ImpostorStage::Prepass => (
                PassKind::Prepass,
                format!("{common}{}{}", part("camera"), part("prepass")),
            ),
            ImpostorStage::Forward => {
                let entry = if flags & VARIANT_FLAG_FORWARD_LAYERS == 0 {
                    part("forward").to_string()
                } else {
                    impostor_layers(part("layers"), flags)
                };
                (
                    PassKind::Forward,
                    format!(
                        "{}\n{common}{}{entry}",
                        include_str!("wgsl/opaque_lighting.wgsl"),
                        part("camera"),
                    ),
                )
            }
            ImpostorStage::Shadow => (PassKind::Shadow, format!("{common}{}", part("shadow"))),
        };
        let key = VariantKey {
            material_fn: MaterialFnId::STANDARD,
            pass,
            msaa,
            flags,
        };
        self.compose_pass(reg, &key, Some(&body))
    }

    /// Composes the unlit foliage reference shader: `vs_main` and `fs_main` evaluate the
    /// material function and the vertex path, then write the world normal and coverage
    /// (location 0, Rgba16Float), the standard-Z depth in X and zero YZW (location 1,
    /// Rgba32Float) and the linear unlit albedo and coverage (location 2, Rgba8Unorm).
    /// Coverage is the material opacity of the source. The depth attachment is
    /// Depth32Float with clear 1 and `Less`; every colour target clears to zero.
    ///
    /// Handoff: `Composer::compose_foliage_reference` composes this reference module
    /// (`vs_main` and `fs_main`) for Render reference views and convex-hull bake layers.
    pub fn compose_foliage_reference(
        &self,
        reg: &MaterialFnRegistry,
        key: &VariantKey,
    ) -> Result<String, ShaderError> {
        self.compose_pass(
            reg,
            key,
            Some(include_str!("wgsl/pass_foliage_reference.wgsl")),
        )
    }

    /// Composes the relightable foliage module of `key.pass` ([`PassKind::Prepass`] or
    /// [`PassKind::Forward`]) for `mode` in the m7-foliage-resources rank (spom 0, pom 1,
    /// offset 2, shell 3, stochastic 4, differentiable 5). The pass section holds
    /// `RAA_FOLIAGE_MODE`, the sampling fragments once (group 2 and foliage_parallax.wgsl for
    /// modes 0, 1, 4 and 5; foliage_offset.wgsl, which declares group 2 itself, for modes 2
    /// and 3), then the foliage_material.wgsl material part and its `vs_main`/`fs_main`.
    /// Distilled modes sample the native volume at the source-root position; impostor modes
    /// shade the hull hit. Forward adds backlit translucency yet stays opaque: the
    /// TRANSPARENT and TRANSMISSIVE draw-class bits are cleared from the variant flags. Any
    /// other mode or pass refuses `shader.validate` before a pipeline exists. The result is
    /// not validated (see [`Composer::validate`]).
    ///
    /// Handoff: `Composer::compose_foliage` composes the foliage prepass and forward modules
    /// for Bind foliage resources in lit pipelines.
    pub fn compose_foliage(
        &self,
        reg: &MaterialFnRegistry,
        key: &VariantKey,
        mode: u32,
    ) -> Result<String, ShaderError> {
        let entry = match key.pass {
            PassKind::Prepass => "prepass",
            PassKind::Forward => "forward",
            other => {
                return Err(ShaderError::new(
                    ShaderError::VALIDATE,
                    format!("foliage composes the Prepass and Forward passes, not {other:?}"),
                ));
            }
        };
        let sampling = match mode {
            0 | 1 | 4 | 5 => [
                foliage_part("group2"),
                include_str!("wgsl/foliage_parallax.wgsl"),
                foliage_part("parallax sample"),
            ],
            2 | 3 => [
                "",
                include_str!("wgsl/foliage_offset.wgsl"),
                foliage_part("offset sample"),
            ],
            _ => {
                return Err(ShaderError::new(
                    ShaderError::VALIDATE,
                    format!("foliage mode {mode} is not in 0..=5"),
                ));
            }
        };
        let mut body = format!("const RAA_FOLIAGE_MODE: u32 = {mode}u;\n");
        for part in sampling
            .into_iter()
            .chain([foliage_part("material"), foliage_part(entry)])
        {
            body.push_str(part);
            body.push('\n');
        }
        let key = VariantKey {
            flags: key.flags & !FOLIAGE_TRANSLUCENT_CLASSES,
            ..*key
        };
        self.compose_pass(reg, &key, Some(&body))
    }

    fn compose_pass(
        &self,
        reg: &MaterialFnRegistry,
        key: &VariantKey,
        bake: Option<&str>,
    ) -> Result<String, ShaderError> {
        let entry = reg.get(key.material_fn).ok_or_else(|| {
            ShaderError::new(
                ShaderError::UNKNOWN_FN,
                format!(
                    "material function id {} is not registered ({} registered)",
                    key.material_fn.0,
                    reg.len()
                ),
            )
        })?;
        let mut winners = Vec::with_capacity(SlotId::ALL.len());
        for slot in SlotId::ALL {
            let p = self.winner(slot).ok_or_else(|| {
                ShaderError::new(
                    ShaderError::SLOT_MISSING,
                    format!("slot {slot:?} (`{}`) has no provider", slot.fn_name()),
                )
            })?;
            winners.push(p);
        }

        // A depth-only prepass keeps its material when anything it composes can discard.
        let may_discard =
            entry.wgsl.contains("discard") || winners.iter().any(|p| p.wgsl.contains("discard"));
        let flags = if key.pass == PassKind::Prepass && may_discard {
            key.flags & !VARIANT_FLAG_DEPTH_ONLY
        } else {
            key.flags
        };
        let mut out = String::new();
        out.push_str(&format!(
            "// raa variant: pass {:?}, msaa {}, flags {:#x}, slots {:016x}\n",
            key.pass,
            key.msaa,
            key.flags,
            self.slots_hash()
        ));
        section(&mut out, "prelude", PRELUDE_WGSL);
        section(&mut out, "lib", LIB_WGSL);
        section(&mut out, "cloud shadow", CLOUD_SHADOW_WGSL);
        section(&mut out, "material", &entry.wgsl);
        if !entry.has_vertex {
            section(
                &mut out,
                "material_vertex passthrough",
                PASSTHROUGH_MATERIAL_VERTEX,
            );
        }
        for p in winners {
            let title = format!(
                "slot {:?}, provider {:?}, priority {}",
                p.slot, p.provider, p.priority
            );
            section(&mut out, &title, &p.wgsl);
        }
        section(&mut out, "local lighting", LOCAL_LIGHTING_WGSL);
        // Transparent: the DDGI lookup of transmissive and blended fragments (pass_transparent.wgsl).
        let transparent_probes = key.pass == PassKind::Transparent && !self.transparent_without_probes;
        if matches!(key.pass, PassKind::Forward | PassKind::VgShade) || transparent_probes {
            section(&mut out, "spherical cube", crate::SPHERICAL_CUBE_WGSL);
            section(
                &mut out,
                "spherical GI binding",
                "@group(1) @binding(21) var<storage, read> raa_spherical_data: array<vec4<u32>>;",
            );
            section(&mut out, "spherical GI", crate::SPHERICAL_GI_WGSL);
            section(
                &mut out,
                "DDGI binding",
                "fn raa_ddgi_word(index: u32) -> vec4<u32> { return raa_spherical_data[index]; }",
            );
            section(&mut out, "DDGI", crate::DDGI_GI_WGSL);
        } else if key.pass == PassKind::Transparent {
            // No binding 21 in this device's transparent layout: the lookup is never taken.
            section(
                &mut out,
                "DDGI stub (no binding 21)",
                "fn raa_ddgi_active() -> bool { return false; }\n\
                 fn raa_ddgi_sample(p: vec3<f32>, n: vec3<f32>, view_dir: vec3<f32>) -> vec4<f32> { return vec4<f32>(0.0); }",
            );
        }
        if bake.is_none() && matches!(key.pass, PassKind::VgGbuffer | PassKind::VgShade) {
            section(&mut out, "depth", DEPTH_WGSL);
            section(&mut out, "vg surface", VG_SURFACE_WGSL);
        }
        let layers = key.pass == PassKind::Forward && key.flags & VARIANT_FLAG_FORWARD_LAYERS != 0;
        let body = if layers {
            Cow::Owned(crate::forward_layers_wgsl(key.flags))
        } else {
            Cow::Borrowed(pass_wgsl(key.pass))
        };
        let pass = format!(
            "const RAA_MSAA: u32 = {}u;\nconst RAA_VARIANT_FLAGS: u32 = {}u;\n\n{}",
            key.msaa,
            flags,
            bake.map_or(body, Cow::Borrowed)
        );
        section(&mut out, &format!("pass {:?}", key.pass), &pass);
        Ok(out)
    }

    /// Parses `wgsl` with the naga WGSL front-end and validates every entry point of the
    /// module with the capabilities core WebGPU allows, on the CPU only: a synchronous
    /// setter never waits on a WebGPU error-scope future. Also refuses the unparenthesised
    /// operator mixes browsers reject but naga accepts. Refuses with `shader.parse` or
    /// `shader.validate`; the message starts with the line:col of the first span when naga
    /// gives one.
    pub fn validate(wgsl: &str) -> Result<(), ShaderError> {
        let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| {
            let mut message = e.message().to_string();
            for (_, label) in e.labels() {
                if !label.is_empty() && label != message {
                    message.push_str(&format!("; {label}"));
                }
            }
            for note in e.notes() {
                message.push_str(&format!("; {note}"));
            }
            let span = e.labels().next().map(|(span, _)| span);
            ShaderError::new(ShaderError::PARSE, located(wgsl, span, message))
        })?;
        validate_operator_mixes(wgsl)?;
        validate_local_derivatives(&module)?;
        let mut validator = Validator::new(ValidationFlags::all(), core_webgpu_capabilities());
        validator.validate(&module).map_err(|e| {
            let mut message = e.to_string();
            let mut source = std::error::Error::source(&e);
            while let Some(cause) = source {
                message.push_str(&format!(": {cause}"));
                source = cause.source();
            }
            let mut spans: Vec<String> = Vec::new();
            for (span, label) in e.spans() {
                let label = label.trim_start_matches("naga::ir::");
                spans.push(located(wgsl, Some(*span), label.to_string()));
            }
            if !spans.is_empty() {
                message.push_str(&format!(" (at {})", spans.join("; ")));
            }
            // The narrowest span is the most specific one (an expression inside the
            // function that carries the first span).
            let span = e
                .spans()
                .filter_map(|(span, _)| Some((*span, span.to_range()?.len())))
                .min_by_key(|&(_, len)| len)
                .map(|(span, _)| span);
            ShaderError::new(ShaderError::VALIDATE, located(wgsl, span, message))
        })?;
        Ok(())
    }
}

/// Functions called from non-uniform control flow, with what makes the flow non-uniform: the
/// tiled light loop, and the phase-pixel branch of forward "layers-interlaced"
/// (pass_forward_layers_interlaced.wgsl; also checked in "layers-signals", which calls it
/// uniformly).
const NONUNIFORM_ROOTS: [(&str, &str); 2] = [
    ("raa_local_contribution", "nonuniform local-light loop"),
    ("raa_opaque_signals", "interlaced phase-pixel branch"),
];

// Naga does not reject every interprocedural derivative-uniformity violation (an implicit-lod
// textureSample inside a branch on frag_coord validates). Enforce S11 on the entire call graph
// reached from each NONUNIFORM_ROOTS function.
fn validate_local_derivatives(module: &naga::Module) -> Result<(), ShaderError> {
    for (root, context) in NONUNIFORM_ROOTS {
        validate_derivative_free(module, root, context)?;
    }
    Ok(())
}

fn validate_derivative_free(
    module: &naga::Module,
    root: &str,
    context: &str,
) -> Result<(), ShaderError> {
    let mut pending: Vec<_> = module
        .functions
        .iter()
        .filter(|(_, f)| f.name.as_deref() == Some(root))
        .map(|(h, _)| h)
        .collect();
    let mut visited = std::collections::HashSet::new();
    while let Some(handle) = pending.pop() {
        if !visited.insert(handle) {
            continue;
        }
        let function = &module.functions[handle];
        for (_, expression) in function.expressions.iter() {
            if matches!(
                expression,
                naga::Expression::Derivative { .. }
                    | naga::Expression::ImageSample {
                        level: naga::SampleLevel::Auto | naga::SampleLevel::Bias(_),
                        ..
                    }
            ) {
                return Err(ShaderError::new(
                    ShaderError::VALIDATE,
                    format!(
                        "{context} reaches derivative-dependent function `{}`; use explicit LOD, established gradients or textureLoad",
                        function.name.as_deref().unwrap_or("unnamed")
                    ),
                ));
            }
        }
        let mut blocks = vec![&function.body];
        while let Some(block) = blocks.pop() {
            for statement in block.iter() {
                match statement {
                    naga::Statement::Call { function, .. } => pending.push(*function),
                    naga::Statement::Block(b) => blocks.push(b),
                    naga::Statement::If { accept, reject, .. } => {
                        blocks.extend([accept, reject]);
                    }
                    naga::Statement::Switch { cases, .. } => {
                        blocks.extend(cases.iter().map(|case| &case.body));
                    }
                    naga::Statement::Loop {
                        body, continuing, ..
                    } => {
                        blocks.extend([body, continuing]);
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

// Operator-mix guard ported from solstice@7e465b5,
// crates/solstice-render/src/shaders.rs:272-310. MIT License
//
// Copyright (c) 2026 SamG-Coder
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

/// Refuses the first unparenthesised operator mix in `source` with `shader.validate`.
fn validate_operator_mixes(source: &str) -> Result<(), ShaderError> {
    match unparenthesised_mixes(source).first() {
        Some(problem) => Err(ShaderError::new(
            ShaderError::VALIDATE,
            format!(
                "{problem}: WGSL rejects an unparenthesised mix of a bitwise operator with \
                 another operator; add parentheses"
            ),
        )),
        None => Ok(()),
    }
}

/// Operators WGSL will not mix without parentheses: a bitwise operator with any other
/// binary operator, or two different bitwise operators. Some compilers, naga among them,
/// accept the mix anyway, so validation alone misses it, but browsers reject the shader.
fn unparenthesised_mixes(source: &str) -> Vec<String> {
    const BITWISE: [&str; 3] = [" ^ ", " | ", " & "];
    const OTHER: [&str; 7] = [" * ", " / ", " % ", " + ", " - ", " << ", " >> "];
    let mut found = Vec::new();
    for (number, line) in source.lines().enumerate() {
        let code = line.split("//").next().unwrap_or("");
        // Text at each depth of parentheses, with nested groups left out.
        let mut levels: Vec<String> = vec![String::new()];
        for c in code.chars() {
            match c {
                '(' | '[' => {
                    levels.last_mut().unwrap().push(' ');
                    levels.push(String::new());
                }
                ')' | ']' => {
                    let inner = levels.pop().unwrap_or_default();
                    check(&inner, number, line, &mut found);
                    if levels.is_empty() {
                        levels.push(String::new());
                    }
                }
                // A comma ends an argument or element: operators on its two sides never mix.
                ',' => {
                    let part = std::mem::take(levels.last_mut().unwrap());
                    check(&part, number, line, &mut found);
                }
                _ => levels.last_mut().unwrap().push(c),
            }
        }
        for level in &levels {
            check(level, number, line, &mut found);
        }
    }
    fn check(text: &str, number: usize, line: &str, found: &mut Vec<String>) {
        let text = text.replace("&&", "  ").replace("||", "  ");
        let bitwise: Vec<_> = BITWISE.iter().filter(|op| text.contains(**op)).collect();
        if bitwise.is_empty() {
            return;
        }
        if bitwise.len() > 1 || OTHER.iter().any(|op| text.contains(op)) {
            found.push(format!("line {}: {}", number + 1, line.trim()));
        }
    }
    found
}

/// The "layers" entry part with the extra targets of the forward layers mode in `flags`.
fn impostor_layers(part: &str, flags: u32) -> String {
    let (targets, writes) = if flags & VARIANT_FLAG_FORWARD_LAYER_INTERLACED != 0 {
        (
            "@location(4) e: vec4<f32>,",
            "out.e = vec4<f32>(0.0, 0.0, 0.0, signal);",
        )
    } else if flags & VARIANT_FLAG_FORWARD_LAYER_SIGNALS != 0 {
        (
            "@location(4) e: vec4<f32>,\n    @location(5) residual: vec4<f32>,",
            "out.e = vec4<f32>(0.0);\n    out.residual = vec4<f32>(0.0);",
        )
    } else {
        ("", "")
    };
    format!(
        "const RAA_IMP_INTERLACED: u32 = {VARIANT_FLAG_FORWARD_LAYER_INTERLACED}u;\n{}",
        part.replace("RAA_IMP_EXTRA_TARGETS", targets)
            .replace("RAA_IMP_EXTRA_WRITES", writes)
    )
}

/// The text of the `// raa foliage part: <name>` section of foliage_material.wgsl, up to
/// the next part marker; empty when the part does not exist.
fn foliage_part(name: &str) -> &'static str {
    marked_part(FOLIAGE_MATERIAL_WGSL, "// raa foliage part: ", name)
}

/// The text after the line `<prefix><name>` up to the next `prefix`.
fn marked_part(source: &'static str, prefix: &str, name: &str) -> &'static str {
    let marker = format!("{prefix}{name}\n");
    let start = source
        .find(&marker)
        .map_or(source.len(), |i| i + marker.len());
    let rest = &source[start..];
    &rest[..rest.find(prefix).unwrap_or(rest.len())]
}

/// Entry points of `pass`.
fn pass_wgsl(pass: PassKind) -> &'static str {
    match pass {
        PassKind::Prepass => PASS_PREPASS_WGSL,
        PassKind::Forward => PASS_FORWARD_WGSL,
        PassKind::Shadow => PASS_SHADOW_WGSL,
        PassKind::Transparent => PASS_TRANSPARENT_WGSL,
        PassKind::FurShell => PASS_FURSHELL_WGSL,
        PassKind::VgGbuffer => PASS_VG_GBUFFER_WGSL,
        PassKind::VgShade => PASS_VG_SHADE_WGSL,
    }
}

/// Appends a `// raa section: <title>` comment line, then `body` ending with a newline.
fn section(out: &mut String, title: &str, body: &str) {
    out.push_str("\n// raa section: ");
    out.push_str(title);
    out.push('\n');
    out.push_str(body);
    if !body.ends_with('\n') {
        out.push('\n');
    }
}

fn fnv1a(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

/// Shader capabilities of a core WebGPU device without optional features: what wgpu
/// derives from compliant downlevel flags (multisampled shading, cube array textures,
/// f16 packing in f32).
fn core_webgpu_capabilities() -> Capabilities {
    Capabilities::MULTISAMPLED_SHADING
        | Capabilities::CUBE_ARRAY_TEXTURES
        | Capabilities::SHADER_FLOAT16_IN_FLOAT32
}

/// `message` prefixed with the 1-based `line:col` of `span` in `source` (column in
/// characters); unchanged when the span is absent or does not fall inside `source`.
fn located(source: &str, span: Option<naga::Span>, message: String) -> String {
    let prefix = span
        .and_then(|s| s.to_range())
        .and_then(|range| source.get(..range.start));
    match prefix {
        Some(prefix) => {
            let line = prefix.matches('\n').count() + 1;
            let line_start = prefix.rfind('\n').map_or(0, |i| i + 1);
            let col = prefix[line_start..].chars().count() + 1;
            format!("{line}:{col}: {message}")
        }
        None => message,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRIVIAL: &str = "@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32(i) * 0.5;
    return vec4<f32>(x, 0.0, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.5, 0.25, 1.0);
}
";

    #[test]
    fn validate_accepts_trivial_module() {
        assert_eq!(Composer::validate(TRIVIAL), Ok(()));
    }

    #[test]
    fn validate_refuses_syntax_error_with_line_col() {
        let src = "fn f() -> f32 {\n    let x = 1.0\n    return x;\n}\n";
        let e = Composer::validate(src).unwrap_err();
        assert_eq!(e.code(), "shader.parse");
        assert!(e.message.starts_with("3:5: "), "{e}");
    }

    #[test]
    fn validate_refuses_type_error() {
        let src = "fn f() -> f32 {\n    return 1u;\n}\n";
        let e = Composer::validate(src).unwrap_err();
        assert_eq!(e.code(), "shader.validate");
        assert!(e.message.starts_with("2:12: "), "{e}");
        assert!(e.message.contains("1:1: Function [0]"), "{e}");
    }

    #[test]
    fn validate_refuses_unparenthesised_bitwise_mixes() {
        // Ported cases from solstice@7e465b5's operator-mix tests (MIT).
        let mixed = "fn f(a: u32, b: u32) -> u32 {\n    return a * 3u ^ b * 5u;\n}\n";
        let e = Composer::validate(mixed).unwrap_err();
        assert_eq!(e.code(), "shader.validate", "{e}");
        assert!(e.message.contains("line 2: return a * 3u ^ b * 5u;"), "{e}");
        let two_bitwise = "fn f(a: u32, b: u32) -> u32 {\n    return a & b | a;\n}\n";
        let e = Composer::validate(two_bitwise).unwrap_err();
        assert_eq!(e.code(), "shader.validate", "{e}");
        assert_eq!(unparenthesised_mixes(mixed).len(), 1);
    }

    #[test]
    fn validate_accepts_operators_in_separate_call_arguments() {
        // A comma separates arguments: the shift, the mask and the `&` never share an expression.
        let args = "fn g(a: u32, b: u32, c: u32) -> u32 { return a; }
fn f(p: u32) -> u32 {
    return g(p >> 4u, (p >> 2u) & 3u, p & 3u);
}
";
        assert!(unparenthesised_mixes(args).is_empty());
    }

    #[test]
    fn validate_accepts_parenthesised_mixes() {
        let explicit = "fn f(a: u32, b: u32) -> u32 {\n    return (a * 3u) ^ (b * 5u);\n}\n";
        assert_eq!(Composer::validate(explicit), Ok(()));
        let nested =
            "fn f(a: u32, b: u32) -> u32 {\n    let m = (a & b) | (a >> 1u);\n    return m;\n}\n";
        assert_eq!(Composer::validate(nested), Ok(()));
        // `&&` is a logical operator, not an unparenthesised bitwise mix.
        let logic = "fn f(a: bool, b: bool, c: bool) -> bool {\n    return a && b || c;\n}\n";
        assert_eq!(Composer::validate(logic), Ok(()));
        assert!(unparenthesised_mixes(explicit).is_empty());
    }

    #[test]
    fn validate_allows_core_and_refuses_optional_capabilities() {
        let cube_array = "@group(0) @binding(0) var env: texture_cube_array<f32>;
@group(0) @binding(1) var s: sampler;
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return textureSample(env, s, vec3<f32>(0.0, 0.0, 1.0), 0);
}
";
        assert_eq!(Composer::validate(cube_array), Ok(()));
        let f64_src = "fn f() -> f64 {\n    return 1.0lf;\n}\n";
        let e = Composer::validate(f64_src).unwrap_err();
        assert_eq!(e.code(), "shader.validate", "{e}");
    }

    #[test]
    fn fnv1a_matches_reference_vectors() {
        assert_eq!(fnv1a(FNV_OFFSET, b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(fnv1a(FNV_OFFSET, b"a"), 0xaf63_dc4c_8601_ec8c);
        assert_eq!(fnv1a(FNV_OFFSET, b"foobar"), 0x8594_4171_f739_67e8);
        assert_eq!(
            fnv1a(fnv1a(FNV_OFFSET, b"foo"), b"bar"),
            0x8594_4171_f739_67e8
        );
    }

    #[test]
    fn located_counts_lines_and_characters() {
        let src = "ab\ncé x";
        let span = naga::Span::new(7, 8);
        assert_eq!(located(src, Some(span), "m".into()), "2:4: m");
        assert_eq!(located(src, None, "m".into()), "m");
        assert_eq!(located(src, Some(naga::Span::new(40, 41)), "m".into()), "m");
    }
}
