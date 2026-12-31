use crate::mesh_builder::{MeshVertex, build_surface_mesh, build_surface_mesh_with_grid};
use crate::splat_builder::{
    GaussianSplat, build_cliff_and_infill_splats, build_cliff_and_infill_splats_with_grid,
    build_layer_splats, build_world3d_splats,
};
use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use pr2_core::{
    CameraMode, Foreground3dTransform, FreeCamera, InfillMode, LayerAsset, ProjectionMode,
    RenderParams, SceneAsset, SplatTech, build_camera_matrices, build_demo_scene,
    perspective_ray_scale,
};
use std::path::Path;
use std::time::Instant;
use wgpu::util::DeviceExt;

/// 32-byte uniform buffer matching `shaders/splat_resolve.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ResolveUniforms {
    pub encode_srgb: u32,
    pub ss_dof: u32,
    pub is_ortho: u32,
    pub _pad0: u32,
    pub focus_view_z: f32,
    pub dof_strength: f32,
    pub canvas_size: [f32; 2],
}

/// 192-byte uniform buffer matching `shaders/splat_project.wgsl`, `splat.wgsl`, and `mesh.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct SplatUniforms {
    pub view: [[f32; 4]; 4],
    pub proj: [[f32; 4]; 4],
    pub eye_pos: [f32; 4],
    pub canvas_size: [f32; 2],
    pub tex_size: [f32; 2],
    pub strength: f32,
    pub focus: f32,
    pub splat_scale: f32,
    pub dof_strength: f32,
    pub tech: u32,
    pub display_mode: u32,
    pub depth_bias: f32,
    pub is_ortho: u32,
}

/// 48-byte projected splat written once per frame by `shaders/splat_project.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ProjectedSplat {
    ndc_z_depth: [f32; 4],
    du_dv_px: [f32; 4],
    color_alpha: [f32; 4],
}

struct HybridMeshGpu {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    mesh_bind_group: wgpu::BindGroup,
    cliff_project_bg: wgpu::BindGroup,
    cliff_draw_bg: wgpu::BindGroup,
    cliff_splat_count: u32,
}

struct GpuLayer {
    tex_size: [f32; 2],
    splat_uniform_buf: wgpu::Buffer,
    project_bg: wgpu::BindGroup,
    splat_draw_bg: wgpu::BindGroup,
    splat_count: u32,
    hybrid: Option<HybridMeshGpu>,
    is_world3d: bool,
}

/// Column-major 4x4 matrix multiplication (`a * b`).
pub fn mul_mat4(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] = a[0][r] * b[c][0]
                + a[1][r] * b[c][1]
                + a[2][r] * b[c][2]
                + a[3][r] * b[c][3];
        }
    }
    out
}

/// Column-major model matrix `T * Ry(yaw) * Rx(pitch) * S(scale)` for the 3DGS foreground layer.
pub fn fg_model_matrix(t: Foreground3dTransform) -> [[f32; 4]; 4] {
    let s = t.scale.max(0.01);
    let (sy, cy) = t.yaw_deg.to_radians().sin_cos();
    let (sp, cp) = t.pitch_deg.to_radians().sin_cos();

    let mat_t = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [t.offset[0], t.offset[1], t.offset[2], 1.0],
    ];
    let mat_ry = [
        [cy, 0.0, -sy, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [sy, 0.0, cy, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mat_rx = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, cp, sp, 0.0],
        [0.0, -sp, cp, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mat_s = [
        [s, 0.0, 0.0, 0.0],
        [0.0, s, 0.0, 0.0],
        [0.0, 0.0, s, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    mul_mat4(mat_t, mul_mat4(mat_ry, mul_mat4(mat_rx, mat_s)))
}

struct SplatScratch {
    size: (u32, u32),
    accum_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    resolve_bind_group: wgpu::BindGroup,
}

/// High-performance hybrid renderer combining:
/// - **Tier 2 (`SplatTech::MeshHybrid`)**: Adaptive textured surface mesh for continuous regions
///   (~1× overdraw, Early-Z, 100% original CG sharpness) + compute-projected 3DGS for cliffs/infill.
/// - **Tier 1 (`SplatTech::Ewa3dgs` / `SplatTech::Surfel2dgs`)**: Pure 3DGS with a once-per-frame
///   compute projection prepass (`splat_project.wgsl`) and tightened quad overdraw.
/// - **Pass 3 (`splat_resolve.wgsl`)**: Shared depth-aware SS DoF resolve pass.
pub struct Pr2Renderer {
    splat_project_pipeline: wgpu::ComputePipeline,
    splat_project_layout: wgpu::BindGroupLayout,
    splat_depth_pipeline: wgpu::RenderPipeline,
    splat_accum_pipeline: wgpu::RenderPipeline,
    splat_draw_layout: wgpu::BindGroupLayout,
    mesh_pipeline: wgpu::RenderPipeline,
    mesh_layout: wgpu::BindGroupLayout,
    splat_resolve_pipeline: wgpu::RenderPipeline,
    splat_resolve_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    resolve_uniform_buf: wgpu::Buffer,
    encode_srgb: u32,
    layers: Vec<GpuLayer>,
    scratch: Option<SplatScratch>,
    active_tech: SplatTech,
    hide_world3d: bool,
    pub scene_name: String,
    pub total_splats: usize,
    pub total_cliff_splats: usize,
    pub total_mesh_triangles: usize,
    pub uploaded_infill: InfillMode,
    pub uploaded_ai_infill: bool,
    pub uploaded_fg_3d_enabled: bool,
}

impl Pr2Renderer {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("pr2_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let premul_blend = Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        });

        let additive_blend = Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        });

        // Compute projection layout: (uniforms, raw splats RO, projected splats RW)
        let splat_project_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pr2_splat_project_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let project_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pr2_splat_project_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/splat_project.wgsl").into()),
        });
        let project_pipe_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pr2_splat_project_pipe_layout"),
                bind_group_layouts: &[&splat_project_layout],
                push_constant_ranges: &[],
            });
        let splat_project_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pr2_splat_project_pipeline"),
                layout: Some(&project_pipe_layout),
                module: &project_shader,
                entry_point: Some("cs_project"),
                compilation_options: Default::default(),
                cache: None,
            });

        // Splat draw layout: (uniforms, projected splats RO)
        let splat_draw_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pr2_splat_draw_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let splat_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pr2_splat_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/splat.wgsl").into()),
        });
        let splat_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pr2_splat_draw_pipe_layout"),
            bind_group_layouts: &[&splat_draw_layout],
            push_constant_ranges: &[],
        });

        let splat_depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pr2_splat_depth_pipeline"),
            layout: Some(&splat_pipe_layout),
            vertex: wgpu::VertexState {
                module: &splat_shader,
                entry_point: Some("vs_depth"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &splat_shader,
                entry_point: Some("fs_depth"),
                // Empty color write mask lets splat_depth_pipeline share the
                // Rgba16Float render pass with mesh_pipeline & splat_accum_pipeline
                // (avoids expensive TBDR tile-memory flush/reload on Apple Silicon).
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let splat_accum_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pr2_splat_accum_pipeline"),
            layout: Some(&splat_pipe_layout),
            vertex: wgpu::VertexState {
                module: &splat_shader,
                entry_point: Some("vs_accum"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &splat_shader,
                entry_point: Some("fs_accum"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: additive_blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Tier 2 Adaptive Textured Surface Mesh pipeline
        let mesh_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pr2_mesh_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let mesh_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pr2_mesh_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/mesh.wgsl").into()),
        });
        let mesh_pipe_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pr2_mesh_pipe_layout"),
            bind_group_layouts: &[&mesh_layout],
            push_constant_ranges: &[],
        });
        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pr2_mesh_pipeline"),
            layout: Some(&mesh_pipe_layout),
            vertex: wgpu::VertexState {
                module: &mesh_shader,
                entry_point: Some("vs_mesh"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<MeshVertex>() as wgpu::BufferAddress,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x4],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &mesh_shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba16Float,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // Pass 3: Resolve Rgba16Float accumulation + Depth32Float onto target format
        let splat_resolve_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pr2_splat_resolve_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });
        let resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pr2_splat_resolve_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/splat_resolve.wgsl").into()),
        });
        let resolve_pipe_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("pr2_splat_resolve_pipeline_layout"),
                bind_group_layouts: &[&splat_resolve_layout],
                push_constant_ranges: &[],
            });
        let splat_resolve_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("pr2_splat_resolve_pipeline"),
                layout: Some(&resolve_pipe_layout),
                vertex: wgpu::VertexState {
                    module: &resolve_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &resolve_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: premul_blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        let encode_srgb = u32::from(!target_format.is_srgb());
        let resolve_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pr2_splat_resolve_uniforms"),
            contents: bytemuck::bytes_of(&ResolveUniforms {
                encode_srgb,
                ss_dof: 0,
                is_ortho: 0,
                _pad0: 0,
                focus_view_z: 2.0,
                dof_strength: 0.35,
                canvas_size: [1.0, 1.0],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        Self {
            splat_project_pipeline,
            splat_project_layout,
            splat_depth_pipeline,
            splat_accum_pipeline,
            splat_draw_layout,
            mesh_pipeline,
            mesh_layout,
            splat_resolve_pipeline,
            splat_resolve_layout,
            sampler,
            resolve_uniform_buf,
            encode_srgb,
            layers: Vec::new(),
            scratch: None,
            active_tech: SplatTech::MeshHybrid,
            hide_world3d: false,
            scene_name: String::new(),
            total_splats: 0,
            total_cliff_splats: 0,
            total_mesh_triangles: 0,
            uploaded_infill: InfillMode::Diffusion,
            uploaded_ai_infill: false,
            uploaded_fg_3d_enabled: false,
        }
    }

    pub fn upload_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SceneAsset,
        infill: InfillMode,
        ai_infill: bool,
        fg_3d_enabled: bool,
    ) {
        self.layers.clear();
        self.total_splats = 0;
        self.total_cliff_splats = 0;
        self.total_mesh_triangles = 0;
        self.scene_name = scene.name.clone();
        self.uploaded_infill = infill;
        self.uploaded_ai_infill = ai_infill;
        self.uploaded_fg_3d_enabled = fg_3d_enabled;

        // When AI backfill is enabled and available, render it first (behind all
        // original layers) WITH the selected 3DGS infill mode so Diffusion/Telea/
        // Dream can fill any secondary cliffs, outer border skirts, or bokeh on
        // the backfill plate. Upload front layers with InfillMode::Off so
        // procedural infill splats never paint over the AI backfill.
        let use_ai = ai_infill && scene.ai_backfill.is_some();
        if use_ai {
            if let Some(backfill) = &scene.ai_backfill {
                let gpu_backfill =
                    self.upload_layer_with_opts(device, queue, &backfill.layer, infill, true);
                self.total_splats += gpu_backfill.splat_count as usize;
                if let Some(ref h) = gpu_backfill.hybrid {
                    self.total_cliff_splats += h.cliff_splat_count as usize;
                    self.total_mesh_triangles += (h.index_count / 3) as usize;
                }
                self.layers.push(gpu_backfill);
            }
        }

        let front_infill = if use_ai { InfillMode::Off } else { infill };
        for layer in &scene.layers {
            let gpu_layer =
                self.upload_layer_with_opts(device, queue, layer, front_infill, false);
            self.total_splats += gpu_layer.splat_count as usize;
            if let Some(ref h) = gpu_layer.hybrid {
                self.total_cliff_splats += h.cliff_splat_count as usize;
                self.total_mesh_triangles += (h.index_count / 3) as usize;
            }
            self.layers.push(gpu_layer);
        }

        // Optional experimental true-3DGS `.ply` foreground layer rendered after 2.5D layers.
        if fg_3d_enabled {
            if let Some(ref fg) = scene.fg_3d {
                let device_max = ((device.limits().max_storage_buffer_binding_size as usize)
                    / std::mem::size_of::<GaussianSplat>())
                .max(1);
                let splats = build_world3d_splats(fg, device_max.min(800_000));
                if !splats.is_empty() {
                    let ref_tex_size = scene
                        .layers
                        .first()
                        .map(|l| [l.width as f32, l.height as f32])
                        .unwrap_or([1280.0, 720.0]);
                    let mut gpu_fg = self.upload_splat_vec(device, ref_tex_size, &splats, None);
                    gpu_fg.is_world3d = true;
                    self.total_splats += gpu_fg.splat_count as usize;
                    self.layers.push(gpu_fg);
                }
            }
        }
    }

    fn create_splat_pair_buffers(
        &self,
        device: &wgpu::Device,
        uniform_buf: &wgpu::Buffer,
        splats: &[GaussianSplat],
        label_prefix: &str,
    ) -> (wgpu::BindGroup, wgpu::BindGroup, u32) {
        let max_splats = ((device.limits().max_storage_buffer_binding_size as usize)
            / std::mem::size_of::<GaussianSplat>())
        .max(1);
        let splats = if splats.len() > max_splats {
            log::warn!(
                "{label_prefix}: clamping {} splats to device storage buffer limit ({max_splats})",
                splats.len()
            );
            &splats[..max_splats]
        } else {
            splats
        };
        let count = splats.len() as u32;
        let dummy = GaussianSplat::zeroed();
        let storage_bytes = if splats.is_empty() {
            bytemuck::bytes_of(&dummy)
        } else {
            bytemuck::cast_slice(splats)
        };
        let splat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label_prefix),
            contents: storage_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let proj_bytes = (splats.len().max(1) * std::mem::size_of::<ProjectedSplat>()) as u64;
        let projected_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pr2_projected_splats_ssbo"),
            size: proj_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let project_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pr2_splat_project_bg"),
            layout: &self.splat_project_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: splat_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: projected_buf.as_entire_binding(),
                },
            ],
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pr2_splat_draw_bg"),
            layout: &self.splat_draw_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: projected_buf.as_entire_binding(),
                },
            ],
        });
        (project_bg, draw_bg, count)
    }

    fn upload_layer_with_opts(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layer: &LayerAsset,
        infill: InfillMode,
        is_backfill: bool,
    ) -> GpuLayer {
        let device_max = ((device.limits().max_storage_buffer_binding_size as usize)
            / std::mem::size_of::<GaussianSplat>())
        .max(1);
        let splat_cap = if is_backfill { 400_000 } else { 1_600_000 };
        let splats = build_layer_splats(layer, device_max.min(splat_cap), infill);
        let hybrid_data = if layer.width >= 2 && layer.height >= 2 {
            // Smooth AI backfill plate uses a lightweight 160×90 mesh grid.
            let (verts, indices, cliff_splats) = if is_backfill {
                let (v, i) = build_surface_mesh_with_grid(layer, 160, 90);
                let c = build_cliff_and_infill_splats_with_grid(layer, infill, 160, 90);
                (v, i, c)
            } else {
                let (v, i) = build_surface_mesh(layer);
                let c = build_cliff_and_infill_splats(layer, infill);
                (v, i, c)
            };
            Some((layer, queue, verts, indices, cliff_splats))
        } else {
            None
        };
        self.upload_splat_vec(
            device,
            [layer.width as f32, layer.height as f32],
            &splats,
            hybrid_data,
        )
    }

    #[allow(clippy::type_complexity)]
    fn upload_splat_vec(
        &self,
        device: &wgpu::Device,
        tex_size: [f32; 2],
        splats: &[GaussianSplat],
        hybrid_data: Option<(
            &LayerAsset,
            &wgpu::Queue,
            Vec<MeshVertex>,
            Vec<u32>,
            Vec<GaussianSplat>,
        )>,
    ) -> GpuLayer {
        let splat_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pr2_splat_uniforms"),
            contents: bytemuck::bytes_of(&SplatUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let (project_bg, splat_draw_bg, splat_count) =
            self.create_splat_pair_buffers(device, &splat_uniform_buf, splats, "pr2_splats_ssbo");

        let hybrid = hybrid_data.map(|(layer, queue, verts, indices, cliff_splats)| {
            let dummy_v = MeshVertex::zeroed();
            let v_bytes = if verts.is_empty() {
                bytemuck::bytes_of(&dummy_v)
            } else {
                bytemuck::cast_slice(&verts)
            };
            let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pr2_mesh_vb"),
                contents: v_bytes,
                usage: wgpu::BufferUsages::VERTEX,
            });
            let dummy_i = 0u32;
            let i_bytes = if indices.is_empty() {
                bytemuck::bytes_of(&dummy_i)
            } else {
                bytemuck::cast_slice(&indices)
            };
            let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("pr2_mesh_ib"),
                contents: i_bytes,
                usage: wgpu::BufferUsages::INDEX,
            });

            let tex_extent = wgpu::Extent3d {
                width: layer.width,
                height: layer.height,
                depth_or_array_layers: 1,
            };
            let color_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("pr2_mesh_color_tex"),
                size: tex_extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8UnormSrgb,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            queue.write_texture(
                color_tex.as_image_copy(),
                &layer.color_rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(layer.width * 4),
                    rows_per_image: Some(layer.height),
                },
                tex_extent,
            );
            let color_view = color_tex.create_view(&Default::default());
            let mesh_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pr2_mesh_bg"),
                layout: &self.mesh_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: splat_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&color_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            });

            let (cliff_project_bg, cliff_draw_bg, cliff_splat_count) = self
                .create_splat_pair_buffers(
                    device,
                    &splat_uniform_buf,
                    &cliff_splats,
                    "pr2_cliff_splats_ssbo",
                );

            HybridMeshGpu {
                vertex_buf,
                index_buf,
                index_count: indices.len() as u32,
                mesh_bind_group,
                cliff_project_bg,
                cliff_draw_bg,
                cliff_splat_count,
            }
        });

        GpuLayer {
            tex_size,
            splat_uniform_buf,
            project_bg,
            splat_draw_bg,
            splat_count,
            hybrid,
            is_world3d: false,
        }
    }

    fn ensure_scratch(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let target = (size.0.max(1), size.1.max(1));
        if self.scratch.as_ref().is_some_and(|s| s.size == target) {
            return;
        }
        let extent = wgpu::Extent3d {
            width: target.0,
            height: target.1,
            depth_or_array_layers: 1,
        };
        let accum_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pr2_splat_accum_rgba16f"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("pr2_splat_depth32f"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let accum_view = accum_tex.create_view(&Default::default());
        let depth_view = depth_tex.create_view(&Default::default());
        let resolve_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("pr2_splat_resolve_bg"),
            layout: &self.splat_resolve_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&accum_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.resolve_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
            ],
        });
        self.scratch = Some(SplatScratch {
            size: target,
            accum_view,
            depth_view,
            resolve_bind_group,
        });
    }

    pub fn prepare_with_device(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_size: (u32, u32),
        offset: [f32; 2],
        free_cam: &FreeCamera,
        params: &RenderParams,
    ) {
        self.active_tech = params.tech;
        self.ensure_scratch(device, target_size);
        let canvas_size = [target_size.0.max(1) as f32, target_size.1.max(1) as f32];
        let canvas_aspect = canvas_size[0] / canvas_size[1];

        let is_original_2d = params.camera_mode == CameraMode::Original2D;
        self.hide_world3d = is_original_2d;
        let eff_strength = if is_original_2d { 0.0 } else { params.strength };
        let eff_display_mode = if is_original_2d {
            0
        } else {
            params.display_mode.as_u32()
        };
        let eff_ss_dof = u32::from(params.ss_dof && !is_original_2d);

        let motion_scale = params.motion_scale.clamp(0.0, 2.0);
        let scaled_offset = [offset[0] * motion_scale, offset[1] * motion_scale];
        let mut last_base_dist = 2.0f32;
        for layer in &self.layers {
            let tex_aspect = layer.tex_size[0] / layer.tex_size[1].max(1.0);
            let mats = build_camera_matrices(
                params.camera_mode,
                params.projection,
                scaled_offset,
                free_cam,
                canvas_aspect,
                tex_aspect,
                params.zoom,
                params.fov_deg,
                eff_strength,
                params.focus,
                params.pivot_uv,
            );
            last_base_dist = mats.base_dist;
            let (view, tech_u32) = if layer.is_world3d {
                (
                    mul_mat4(mats.view, fg_model_matrix(params.fg_3d_transform)),
                    SplatTech::Ewa3dgs.as_u32(),
                )
            } else {
                (mats.view, params.tech.as_u32())
            };
            let splat_u = SplatUniforms {
                view,
                proj: mats.proj,
                eye_pos: [
                    mats.eye_pos[0],
                    mats.eye_pos[1],
                    mats.eye_pos[2],
                    mats.base_dist,
                ],
                canvas_size,
                tex_size: layer.tex_size,
                strength: eff_strength,
                focus: params.focus,
                splat_scale: params.splat_scale,
                dof_strength: params.dof_strength,
                tech: tech_u32,
                display_mode: eff_display_mode,
                depth_bias: 0.014,
                is_ortho: u32::from(params.projection == ProjectionMode::Orthographic),
            };
            queue.write_buffer(&layer.splat_uniform_buf, 0, bytemuck::bytes_of(&splat_u));
        }

        let is_ortho = params.projection == ProjectionMode::Orthographic;
        let focus_view_z = if is_ortho {
            (last_base_dist - (params.focus - 0.5) * eff_strength * 14.0).max(0.2)
        } else {
            (last_base_dist * perspective_ray_scale(params.focus, eff_strength)).max(0.2)
        };
        let resolve_u = ResolveUniforms {
            encode_srgb: self.encode_srgb,
            ss_dof: eff_ss_dof,
            is_ortho: u32::from(is_ortho),
            _pad0: 0,
            focus_view_z,
            dof_strength: params.dof_strength,
            canvas_size,
        };
        queue.write_buffer(
            &self.resolve_uniform_buf,
            0,
            bytemuck::bytes_of(&resolve_u),
        );
    }

    pub fn render_scene(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_rect: Option<(u32, u32, u32, u32)>,
        clear_bg: bool,
    ) {
        if clear_bg {
            let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("pr2_clear_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.04,
                            g: 0.04,
                            b: 0.06,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
        }

        let Some(scratch) = &self.scratch else {
            return;
        };

        for layer in &self.layers {
            if layer.is_world3d && self.hide_world3d {
                continue;
            }
            let use_hybrid = self.active_tech == SplatTech::MeshHybrid && layer.hybrid.is_some();

            if use_hybrid {
                let h = layer.hybrid.as_ref().unwrap();

                // Compute Prepass FIRST (outside the render pass) to project cliff & infill splats.
                if h.cliff_splat_count > 0 {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pr2_cliff_project_pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.splat_project_pipeline);
                    cpass.set_bind_group(0, &h.cliff_project_bg, &[]);
                    cpass.dispatch_workgroups(h.cliff_splat_count.div_ceil(64), 1, 1);
                }

                // Single fused TBDR render pass: Mesh + Cliff Depth + Cliff Accum
                // (avoids 2 full-screen Rgba16Float+Depth32Float tile flushes/reloads per layer).
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("pr2_hybrid_layer_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &scratch.accum_view,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &scratch.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    if h.index_count > 0 {
                        pass.set_pipeline(&self.mesh_pipeline);
                        pass.set_bind_group(0, &h.mesh_bind_group, &[]);
                        pass.set_vertex_buffer(0, h.vertex_buf.slice(..));
                        pass.set_index_buffer(h.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        pass.draw_indexed(0..h.index_count, 0, 0..1);
                    }
                    if h.cliff_splat_count > 0 {
                        pass.set_pipeline(&self.splat_depth_pipeline);
                        pass.set_bind_group(0, &h.cliff_draw_bg, &[]);
                        pass.draw(0..6, 0..h.cliff_splat_count);

                        pass.set_pipeline(&self.splat_accum_pipeline);
                        pass.set_bind_group(0, &h.cliff_draw_bg, &[]);
                        pass.draw(0..6, 0..h.cliff_splat_count);
                    }
                }
            } else {
                if layer.splat_count == 0 {
                    continue;
                }
                // Compute Prepass: project all 3DGS splats ONCE per frame
                {
                    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("pr2_splat_project_pass"),
                        timestamp_writes: None,
                    });
                    cpass.set_pipeline(&self.splat_project_pipeline);
                    cpass.set_bind_group(0, &layer.project_bg, &[]);
                    cpass.dispatch_workgroups(layer.splat_count.div_ceil(64), 1, 1);
                }
                // Single fused TBDR render pass: Depth prepass + Normalized additive accum
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("pr2_splat_layer_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &scratch.accum_view,
                            resolve_target: None,
                            depth_slice: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                                store: wgpu::StoreOp::Store,
                            },
                        })],
                        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                            view: &scratch.depth_view,
                            depth_ops: Some(wgpu::Operations {
                                load: wgpu::LoadOp::Clear(1.0),
                                // Must Store so Pass 3 resolve can read Depth32Float on TBDR Metal!
                                store: wgpu::StoreOp::Store,
                            }),
                            stencil_ops: None,
                        }),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    pass.set_pipeline(&self.splat_depth_pipeline);
                    pass.set_bind_group(0, &layer.splat_draw_bg, &[]);
                    pass.draw(0..6, 0..layer.splat_count);

                    pass.set_pipeline(&self.splat_accum_pipeline);
                    pass.set_bind_group(0, &layer.splat_draw_bg, &[]);
                    pass.draw(0..6, 0..layer.splat_count);
                }
            }

            // Pass 3: Resolve normalized Rgba16Float + SS DoF onto target
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("pr2_splat_resolve_pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target,
                        resolve_target: None,
                        depth_slice: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                if let Some((x, y, w, h)) = clip_rect {
                    pass.set_viewport(x as f32, y as f32, w as f32, h as f32, 0.0, 1.0);
                    pass.set_scissor_rect(x, y, w, h);
                }
                pass.set_pipeline(&self.splat_resolve_pipeline);
                pass.set_bind_group(0, &scratch.resolve_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }
    }
}

/// Summary printed by `pr2-daemon --verify-gpu`.
#[derive(Debug, Clone)]
pub struct GpuVerifyReport {
    pub adapter_name: String,
    pub backend: String,
    pub render_size: (u32, u32),
    pub splat_count: usize,
    pub cliff_splat_count: usize,
    pub mesh_triangles: usize,
    pub mesh_zero_ms: f64,
    pub mesh_tilted_ms: f64,
    pub ewa_tilted_ms: f64,
    pub surfel_2dgs_tilted_ms: f64,
    pub ss_dof_ms: f64,
    pub free3d_ms: f64,
    pub lit_pixels: usize,
}

fn readback_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
) -> Result<Vec<u8>> {
    let bytes_per_row = (width * 4).div_ceil(256) * 256;
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pr2_verify_readback"),
        size: (bytes_per_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pr2_verify_copy_encoder"),
    });
    encoder.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let slice = buf.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    let _ = device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    });
    rx.recv()??;

    let data = slice.get_mapped_range();
    let mut tight = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height as usize {
        let start = y * bytes_per_row as usize;
        tight.extend_from_slice(&data[start..start + (width * 4) as usize]);
    }
    drop(data);
    buf.unmap();
    Ok(tight)
}

/// Headless GPU smoke test + visual verification suite (`pr2-daemon --verify-gpu`).
pub fn verify_gpu_pipelines() -> Result<GpuVerifyReport> {
    let scene = build_demo_scene();
    let w = scene.layers[0].width;
    let h = scene.layers[0].height;
    verify_gpu_pipelines_for_scene(&scene, w, h, InfillMode::Diffusion)
}

/// Steady-state GPU benchmark & verification for an arbitrary scene, viewport size, and infill mode.
pub fn verify_gpu_pipelines_for_scene(
    scene: &SceneAsset,
    width: u32,
    height: u32,
    infill: InfillMode,
) -> Result<GpuVerifyReport> {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .context("No GPU adapter available")?;
    let info = adapter.get_info();

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pr2_verify_device"),
        ..Default::default()
    }))?;

    let format = wgpu::TextureFormat::Rgba8UnormSrgb;

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("pr2_verify_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());

    let mut renderer = Pr2Renderer::new(&device, format);
    renderer.upload_scene(&device, &queue, scene, infill, false, false);
    let base_params = RenderParams {
        infill,
        ..RenderParams::default()
    };
    let save_dir = std::env::var_os("PR2_SAVE_VERIFY_DIR");

    let mut render_and_save =
        |params: RenderParams,
         offset: [f32; 2],
         fc: &FreeCamera,
         filename: &str|
         -> Result<(f64, Vec<u8>)> {
            renderer.prepare_with_device(&device, &queue, (width, height), offset, fc, &params);
            // Warmup 2 frames so shader compilation/caches don't skew timing.
            for _ in 0..2 {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pr2_verify_warmup"),
                });
                renderer.render_scene(&mut encoder, &view, None, true);
                queue.submit(Some(encoder.finish()));
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
            }
            // Average 10 steady-state frames.
            const ITERS: usize = 10;
            let t0 = Instant::now();
            for _ in 0..ITERS {
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("pr2_verify_encoder"),
                });
                renderer.render_scene(&mut encoder, &view, None, true);
                queue.submit(Some(encoder.finish()));
                let _ = device.poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                });
            }
            let ms = (t0.elapsed().as_secs_f64() * 1000.0) / ITERS as f64;
            let px = readback_rgba(&device, &queue, &tex, width, height)?;
            if let Some(ref d) = save_dir {
                if let Some(img) = image::RgbaImage::from_raw(width, height, px.clone()) {
                    let _ = img.save(Path::new(d).join(filename));
                }
            }
            Ok((ms, px))
        };

    let fc_default = FreeCamera::default();
    let (mesh_zero_ms, zero_px) = render_and_save(
        RenderParams {
            tech: SplatTech::MeshHybrid,
            ..base_params
        },
        [0.0, 0.0],
        &fc_default,
        "verify_3dgs_zero.png",
    )?;

    let lit_pixels = zero_px
        .chunks_exact(4)
        .filter(|p| p[0] > 18 || p[1] > 18 || p[2] > 18)
        .count();

    let (mesh_tilted_ms, _) = render_and_save(
        RenderParams {
            tech: SplatTech::MeshHybrid,
            projection: ProjectionMode::Perspective,
            ..base_params
        },
        [0.55, -0.25],
        &fc_default,
        "verify_3dgs_tilted_persp.png",
    )?;

    let (ewa_tilted_ms, _) = render_and_save(
        RenderParams {
            tech: SplatTech::Ewa3dgs,
            projection: ProjectionMode::Perspective,
            ..base_params
        },
        [0.55, -0.25],
        &fc_default,
        "verify_ewa_tilted.png",
    )?;

    let (surfel_2dgs_tilted_ms, _) = render_and_save(
        RenderParams {
            tech: SplatTech::Surfel2dgs,
            projection: ProjectionMode::Perspective,
            ..base_params
        },
        [0.55, -0.25],
        &fc_default,
        "verify_2dgs_tilted.png",
    )?;

    let (ss_dof_ms, _) = render_and_save(
        RenderParams {
            tech: SplatTech::MeshHybrid,
            projection: ProjectionMode::Perspective,
            ss_dof: true,
            dof_strength: 0.55,
            ..base_params
        },
        [0.55, -0.25],
        &fc_default,
        "verify_ss_dof.png",
    )?;

    let mut fc_orbit = FreeCamera::default();
    fc_orbit.orbit(0.45, 0.18);
    fc_orbit.dolly(-0.15);
    let (free3d_ms, _) = render_and_save(
        RenderParams {
            tech: SplatTech::MeshHybrid,
            camera_mode: CameraMode::Free3D,
            projection: ProjectionMode::Perspective,
            ..base_params
        },
        [0.0, 0.0],
        &fc_orbit,
        "verify_3dgs_free3d.png",
    )?;

    anyhow::ensure!(
        lit_pixels > (width * height / 2) as usize,
        "Too few lit pixels ({lit_pixels})"
    );

    Ok(GpuVerifyReport {
        adapter_name: info.name,
        backend: format!("{:?}", info.backend),
        render_size: (width, height),
        splat_count: renderer.total_splats,
        cliff_splat_count: renderer.total_cliff_splats,
        mesh_triangles: renderer.total_mesh_triangles,
        mesh_zero_ms,
        mesh_tilted_ms,
        ewa_tilted_ms,
        surfel_2dgs_tilted_ms,
        ss_dof_ms,
        free3d_ms,
        lit_pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fg_model_matrix_applies_translation_and_scale() {
        let t = Foreground3dTransform {
            scale: 2.0,
            offset: [1.0, -0.5, 0.35],
            yaw_deg: 0.0,
            pitch_deg: 0.0,
        };
        let m = fg_model_matrix(t);
        assert!((m[0][0] - 2.0).abs() < 1e-6);
        assert!((m[1][1] - 2.0).abs() < 1e-6);
        assert!((m[2][2] - 2.0).abs() < 1e-6);
        assert!((m[3][0] - 1.0).abs() < 1e-6);
        assert!((m[3][1] + 0.5).abs() < 1e-6);
        assert!((m[3][2] - 0.35).abs() < 1e-6);
    }

    #[test]
    fn fg_model_matrix_yaw_rotates_x_to_neg_z() {
        let t = Foreground3dTransform {
            scale: 1.0,
            offset: [0.0, 0.0, 0.0],
            yaw_deg: 90.0,
            pitch_deg: 0.0,
        };
        let m = fg_model_matrix(t);
        // Column 0 is Ry(90°) * (1, 0, 0) = (0, 0, -1).
        assert!(m[0][0].abs() < 1e-5);
        assert!((m[0][2] + 1.0).abs() < 1e-5);
    }
}
