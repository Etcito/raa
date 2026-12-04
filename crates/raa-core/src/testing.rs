//! Native test helpers: a software-capable headless GPU and the SKIP convention.

use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::Thread;

use crate::{GpuContext, GpuOptions};

/// Headless GPU context that accepts a software adapter. On failure prints
/// `software_gpu: <reason>` to stderr and returns `None`.
pub fn software_gpu() -> Option<GpuContext> {
    let opts = GpuOptions {
        allow_software: true,
        ..GpuOptions::default()
    };
    match block_on(GpuContext::headless(&opts)) {
        Ok(gpu) => Some(gpu),
        Err(e) => {
            eprintln!("software_gpu: {e}");
            None
        }
    }
}

/// Prints `SKIP <test>: no software adapter (<reason>)` to stderr.
pub fn skip(test: &str, reason: &str) {
    eprintln!("SKIP {test}: no software adapter ({reason})");
}

struct ThreadWaker(Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

/// Runs a future to completion on the current thread (parks between polls).
pub fn block_on<F: Future>(future: F) -> F::Output {
    let mut future = pin!(future);
    let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return out,
            Poll::Pending => std::thread::park(),
        }
    }
}

/// A binding type counted against a per-stage WebGPU limit (`max_*_per_shader_stage`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageBinding {
    SampledTexture,
    Sampler,
    StorageBuffer,
    StorageTexture,
    UniformBuffer,
}

impl StageBinding {
    /// Every per-stage kind, in the order of the WebGPU limits table.
    pub const ALL: [StageBinding; 5] = [
        StageBinding::SampledTexture,
        StageBinding::Sampler,
        StageBinding::StorageBuffer,
        StageBinding::StorageTexture,
        StageBinding::UniformBuffer,
    ];

    /// The WebGPU name of the limit this kind counts against.
    pub fn limit_name(self) -> &'static str {
        match self {
            StageBinding::SampledTexture => "maxSampledTexturesPerShaderStage",
            StageBinding::Sampler => "maxSamplersPerShaderStage",
            StageBinding::StorageBuffer => "maxStorageBuffersPerShaderStage",
            StageBinding::StorageTexture => "maxStorageTexturesPerShaderStage",
            StageBinding::UniformBuffer => "maxUniformBuffersPerShaderStage",
        }
    }

    /// This kind's limit in `limits`.
    pub fn limit(self, limits: &wgpu::Limits) -> u32 {
        match self {
            StageBinding::SampledTexture => limits.max_sampled_textures_per_shader_stage,
            StageBinding::Sampler => limits.max_samplers_per_shader_stage,
            StageBinding::StorageBuffer => limits.max_storage_buffers_per_shader_stage,
            StageBinding::StorageTexture => limits.max_storage_textures_per_shader_stage,
            StageBinding::UniformBuffer => limits.max_uniform_buffers_per_shader_stage,
        }
    }

    fn entry(self, binding: u32, stage: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
        let ty = match self {
            StageBinding::SampledTexture => wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            StageBinding::Sampler => {
                wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)
            }
            StageBinding::StorageBuffer => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            StageBinding::StorageTexture => wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::R32Float,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            StageBinding::UniformBuffer => wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
        };
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: stage,
            ty,
            count: None,
        }
    }
}

/// Whether a pipeline layout of `groups` passes wgpu validation on `gpu`.
pub fn layout_fits(gpu: &GpuContext, groups: &[&wgpu::BindGroupLayout]) -> bool {
    let groups: Vec<_> = groups.iter().map(|group| Some(*group)).collect();
    let scope = gpu.device().push_error_scope(wgpu::ErrorFilter::Validation);
    let _layout = gpu
        .device()
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("test.layout_fits"),
            bind_group_layouts: &groups,
            immediate_size: 0,
        });
    block_on(scope.pop()).is_none()
}

/// A probe group of `count` bindings of `kind`, visible to `stage`.
pub fn probe_layout(
    gpu: &GpuContext,
    kind: StageBinding,
    stage: wgpu::ShaderStages,
    count: u32,
) -> wgpu::BindGroupLayout {
    let entries: Vec<_> = (0..count)
        .map(|binding| kind.entry(binding, stage))
        .collect();
    gpu.device()
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("test.probe"),
            entries: &entries,
        })
}

/// How many bindings of `kind` the pipeline layout of `groups` holds in `stage`, measured by
/// wgpu's own validation on `gpu`: the device's limit minus the most probe bindings that still
/// fit beside `groups`. `None` when `groups` alone is refused or leaves no bind group for the
/// probe. Write-only storage textures are not allowed in the vertex stage: do not probe there.
pub fn stage_bindings_used(
    gpu: &GpuContext,
    groups: &[&wgpu::BindGroupLayout],
    kind: StageBinding,
    stage: wgpu::ShaderStages,
) -> Option<u32> {
    if !layout_fits(gpu, groups) || groups.len() as u32 >= gpu.limits().max_bind_groups {
        return None;
    }
    let limit = kind.limit(&gpu.limits());
    let with = |probe: &wgpu::BindGroupLayout| {
        let mut all = groups.to_vec();
        all.push(probe);
        layout_fits(gpu, &all)
    };
    let spare = (0..=limit)
        .rev()
        .find(|&count| with(&probe_layout(gpu, kind, stage, count)))?;
    Some(limit - spare)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_on_returns_a_ready_value() {
        assert_eq!(block_on(async { 7 }), 7);
    }
}
