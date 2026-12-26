pub mod mesh_builder;
pub mod renderer;
pub mod splat_builder;

pub use mesh_builder::{MeshVertex, build_surface_mesh};
pub use renderer::{
    GpuVerifyReport, Pr2Renderer, verify_gpu_pipelines, verify_gpu_pipelines_for_scene,
};
pub use splat_builder::{
    FLAG_INFILL, FLAG_REAL, GaussianSplat, build_cliff_and_infill_splats, build_layer_splats,
};
