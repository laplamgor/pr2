use iced::widget::shader;
use iced::{Rectangle, mouse};
use pr2_core::{FreeCamera, RenderParams, SceneAsset};
use pr2_render::Pr2Renderer;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Live `iced::widget::shader` program sharing `pr2-render`'s pure 3DGS WGSL pipelines.
pub struct PreviewProgram {
    pub scene: Arc<SceneAsset>,
    pub scene_version: u64,
    pub params: RenderParams,
    pub offset: [f32; 2],
    pub free_cam: FreeCamera,
    pub frame_counter: Arc<AtomicU32>,
}

#[derive(Debug)]
pub struct PreviewPrimitive {
    scene: Arc<SceneAsset>,
    scene_version: u64,
    params: RenderParams,
    offset: [f32; 2],
    free_cam: FreeCamera,
    frame_counter: Arc<AtomicU32>,
}

pub struct PreviewPipeline {
    renderer: Pr2Renderer,
    uploaded_version: u64,
}

impl shader::Pipeline for PreviewPipeline {
    fn new(
        device: &iced::wgpu::Device,
        _queue: &iced::wgpu::Queue,
        format: iced::wgpu::TextureFormat,
    ) -> Self {
        Self {
            renderer: Pr2Renderer::new(device, format),
            uploaded_version: 0,
        }
    }
}

impl shader::Primitive for PreviewPrimitive {
    type Pipeline = PreviewPipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &iced::wgpu::Device,
        queue: &iced::wgpu::Queue,
        bounds: &Rectangle,
        viewport: &shader::Viewport,
    ) {
        if pipeline.uploaded_version != self.scene_version
            || pipeline.renderer.uploaded_infill != self.params.infill
            || pipeline.renderer.uploaded_ai_infill != self.params.ai_infill
            || pipeline.renderer.uploaded_fg_3d_enabled != self.params.fg_3d_enabled
        {
            pipeline.renderer.upload_scene(
                device,
                queue,
                &self.scene,
                self.params.infill,
                self.params.ai_infill,
                self.params.fg_3d_enabled,
            );
            pipeline.uploaded_version = self.scene_version;
        }
        let scale = viewport.scale_factor();
        let target_size = (
            (bounds.width * scale).round().max(1.0) as u32,
            (bounds.height * scale).round().max(1.0) as u32,
        );
        pipeline.renderer.prepare_with_device(
            device,
            queue,
            target_size,
            self.offset,
            &self.free_cam,
            &self.params,
        );
        self.frame_counter.fetch_add(1, Ordering::Relaxed);
    }

    fn render(
        &self,
        pipeline: &Self::Pipeline,
        encoder: &mut iced::wgpu::CommandEncoder,
        target: &iced::wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
    ) {
        pipeline.renderer.render_scene(
            encoder,
            target,
            Some((
                clip_bounds.x,
                clip_bounds.y,
                clip_bounds.width.max(1),
                clip_bounds.height.max(1),
            )),
            false,
        );
    }
}

impl<Message> shader::Program<Message> for PreviewProgram {
    type State = ();
    type Primitive = PreviewPrimitive;

    fn draw(
        &self,
        _state: &Self::State,
        _cursor: mouse::Cursor,
        _bounds: Rectangle,
    ) -> Self::Primitive {
        PreviewPrimitive {
            scene: Arc::clone(&self.scene),
            scene_version: self.scene_version,
            params: self.params,
            offset: self.offset,
            free_cam: self.free_cam,
            frame_counter: Arc::clone(&self.frame_counter),
        }
    }
}
