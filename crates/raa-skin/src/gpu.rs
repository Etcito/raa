//! Vertex and edge compute. Pose ownership and FeaturePass scheduling live above this API.

use crate::SkinMesh;
use raa_core::{GpuContext, Lazy, RaaError, wgpu};

pub const SKIN_WGSL: &str = include_str!("skin.wgsl");
pub const SKIN_EDGES_WGSL: &str = include_str!("skin_edges.wgsl");

/// Immutable packed rest inputs, shared by every instance of a mesh.
pub struct SkinVertexInputs {
    pub buffer: wgpu::Buffer,
    pub edge_pairs: wgpu::Buffer,
    pub vertices: u32,
    pub edges: u32,
}

impl SkinVertexInputs {
    /// Packs validated S18 inputs, resolving generated/default tangents as skin_cpu does.
    /// The rest streams, UVs, colours and topology are never modified. Refuses
    /// `core.gpu: device lost (...)` instead of touching a device the browser lost.
    pub fn new(gpu: &GpuContext, mesh: &SkinMesh) -> Result<Self, RaaError> {
        gpu.ensure_live()?;
        let bytes = Self::bytes(mesh);
        let pairs: Vec<u32> = unique_edges(&mesh.rest.base.indices)
            .into_iter()
            .flat_map(|key| [(key >> 32) as u32, key as u32])
            .collect();
        let pair_bytes: Vec<_> = pairs.iter().flat_map(|i| i.to_le_bytes()).collect();
        // A plain buffer plus a queue write, never `create_buffer_init`: its mapped-at-creation
        // path panics when the browser has already lost the device (the lobby rebuild's skin
        // upload hit exactly that trap). `GpuContext::ensure_live` then reports the loss.
        let buffer = |label: &'static str, contents: &[u8]| {
            let buffer = gpu.device().create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: contents.len() as u64,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::VERTEX
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            if !contents.is_empty() {
                gpu.queue().write_buffer(&buffer, 0, contents);
            }
            buffer
        };
        Ok(Self {
            buffer: buffer("skin.rest", &bytes),
            edge_pairs: buffer("skin.edges", &pair_bytes),
            vertices: mesh.rest.vertex_count() as u32,
            edges: (pairs.len() / 2) as u32,
        })
    }

    /// Little-endian 64-byte records matching binding 0 of [`SKIN_WGSL`].
    pub fn bytes(mesh: &SkinMesh) -> Vec<u8> {
        let generated;
        let rest = if mesh.rest.uvs.is_some() && mesh.rest.tangents.is_none() {
            let mut copy = mesh.rest.clone();
            copy.ensure_tangents();
            generated = copy;
            &generated
        } else {
            &mesh.rest
        };
        let (mut s0, mut s1, mut joints, mut weights) = (vec![], vec![], vec![], vec![]);
        rest.write_stream0_bytes(&mut s0);
        rest.write_stream1_bytes(&mut s1);
        mesh.write_joint_bytes(&mut joints);
        mesh.write_weight_bytes(&mut weights);
        let mut bytes = Vec::with_capacity(rest.vertex_count() * 64);
        for i in 0..rest.vertex_count() {
            bytes.extend_from_slice(&s0[i * 24..i * 24 + 24]);
            bytes.extend_from_slice(&s1[i * 40 + 8..i * 40 + 24]);
            bytes.extend_from_slice(&joints[i * 8..i * 8 + 8]);
            bytes.extend_from_slice(&weights[i * 16..i * 16 + 16]);
        }
        bytes
    }
}

/// Reusable S18 vertex and edge pipelines. Records into the caller's encoder before draws.
/// Both pipelines are built on the first skinned draw (raa_core::Lazy says why).
pub struct SkinVertexKernel {
    pipeline: Lazy<wgpu::ComputePipeline>,
    edges: Lazy<wgpu::ComputePipeline>,
}

impl SkinVertexKernel {
    pub fn new(gpu: &GpuContext) -> Self {
        let pipeline = |label: &'static str, source: &'static str, entry_point: &'static str| {
            let device = gpu.device().clone();
            Lazy::new(move || {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(label),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry_point),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
        };
        Self {
            pipeline: pipeline("skin.vertices", SKIN_WGSL, "skin_vertices"),
            edges: pipeline("skin.edges", SKIN_EDGES_WGSL, "skin_edges"),
        }
    }

    /// Bind a validated instance pose (column-major f32x16 per joint, STORAGE) and
    /// the raa-lit view's private stream0/tangents (24/16 bytes per vertex, STORAGE).
    /// Caller validates pose length, finiteness and joint range before binding.
    /// Shared stream 1 and indices are deliberately not writable or bound here.
    pub fn bind(
        &self,
        gpu: &GpuContext,
        inputs: &SkinVertexInputs,
        pose: &wgpu::Buffer,
        stream0: &wgpu::Buffer,
        tangents: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        assert_eq!(stream0.size(), u64::from(inputs.vertices) * 24);
        assert_eq!(tangents.size(), u64::from(inputs.vertices) * 16);
        let buffers = [&inputs.buffer, pose, stream0, tangents];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skin.instance"),
            layout: &self.pipeline.get().get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// Like [`Self::bind`] with the pose as a buffer range (a palette block: offset a
    /// multiple of 256 B).
    pub fn bind_range(
        &self,
        gpu: &GpuContext,
        inputs: &SkinVertexInputs,
        pose: wgpu::BufferBinding<'_>,
        stream0: &wgpu::Buffer,
        tangents: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        assert_eq!(stream0.size(), u64::from(inputs.vertices) * 24);
        assert_eq!(tangents.size(), u64::from(inputs.vertices) * 16);
        let entries = [
            wgpu::BindGroupEntry {
                binding: 0,
                resource: inputs.buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Buffer(pose),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: stream0.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: tangents.as_entire_binding(),
            },
        ];
        gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skin.instance"),
            layout: &self.pipeline.get().get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// Bind the rest edge topology and the posed stream0 (48-byte segment records).
    pub fn bind_edges(
        &self,
        gpu: &GpuContext,
        inputs: &SkinVertexInputs,
        stream0: &wgpu::Buffer,
        segments: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        assert_eq!(stream0.size(), u64::from(inputs.vertices) * 24);
        assert_eq!(segments.size(), u64::from(inputs.edges) * 48);
        let buffers = [&inputs.edge_pairs, stream0, segments];
        let entries: Vec<_> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("skin.edges"),
            layout: &self.edges.get().get_bind_group_layout(0),
            entries: &entries,
        })
    }

    /// Dispatch once per posed instance. For absent/disabled skinning select rest resources.
    pub fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        binding: &wgpu::BindGroup,
        vertices: u32,
    ) {
        if vertices == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("skin.vertices"),
            timestamp_writes: None,
        });
        pass.set_pipeline(self.pipeline.get());
        pass.set_bind_group(0, binding, &[]);
        pass.dispatch_workgroups(vertices.div_ceil(64), 1, 1);
    }

    /// Dispatch one posed instance: vertices first, then edges when a segment buffer is
    /// bound, so every endpoint comes from that instance's freshly posed stream 0.
    #[allow(clippy::too_many_arguments)] // Explicit GPU resources at the dispatch boundary.
    pub fn dispatch(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &SkinVertexInputs,
        pose: &wgpu::Buffer,
        stream0: &wgpu::Buffer,
        tangents: &wgpu::Buffer,
        segments: Option<&wgpu::Buffer>,
    ) {
        let binding = self.bind(gpu, inputs, pose, stream0, tangents);
        self.encode(encoder, &binding, inputs.vertices);
        if let Some(segments) = segments {
            let edges = self.bind_edges(gpu, inputs, stream0, segments);
            self.encode_edges(encoder, &edges, inputs.edges);
        }
    }

    /// [`Self::dispatch`] with the pose as a buffer range (a palette block). Returns the
    /// number of compute dispatches recorded (vertices, plus edges when bound).
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_binding(
        &self,
        gpu: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        inputs: &SkinVertexInputs,
        pose: wgpu::BufferBinding<'_>,
        stream0: &wgpu::Buffer,
        tangents: &wgpu::Buffer,
        segments: Option<&wgpu::Buffer>,
    ) -> u32 {
        let mut count = 0;
        let binding = self.bind_range(gpu, inputs, pose, stream0, tangents);
        if inputs.vertices > 0 {
            self.encode(encoder, &binding, inputs.vertices);
            count += 1;
        }
        if let Some(segments) = segments
            && inputs.edges > 0
        {
            let edges = self.bind_edges(gpu, inputs, stream0, segments);
            self.encode_edges(encoder, &edges, inputs.edges);
            count += 1;
        }
        count
    }

    /// Dispatch after [`Self::encode`] so endpoints come from that instance's posed stream.
    pub fn encode_edges(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        binding: &wgpu::BindGroup,
        edges: u32,
    ) {
        if edges == 0 {
            return;
        }
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("skin.edges"),
            timestamp_writes: None,
        });
        pass.set_pipeline(self.edges.get());
        pass.set_bind_group(0, binding, &[]);
        pass.dispatch_workgroups(edges.div_ceil(64), 1, 1);
    }
}

/// The undirected edges of a triangle list as `min << 32 | max`, ascending: the order of the
/// `BTreeSet<(min, max)>` this replaced (a sorted vector is several times faster on a
/// 350k-vertex character).
pub fn unique_edges(indices: &[u32]) -> Vec<u64> {
    let mut keys = Vec::with_capacity(indices.len());
    for tri in indices.as_chunks::<3>().0 {
        for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
            keys.push((u64::from(a.min(b)) << 32) | u64::from(a.max(b)));
        }
    }
    keys.sort_unstable();
    keys.dedup();
    keys
}
