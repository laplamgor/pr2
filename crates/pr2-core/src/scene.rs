use crate::ply::{Foreground3dAsset, Foreground3dTransform};
use anyhow::{Context, Result};
use image::{DynamicImage, GenericImageView};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Active 3D Gaussian Splatting rendering technique.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplatTech {
    /// Adaptive textured surface mesh for continuous regions + compute-projected 3DGS for cliffs & infill.
    #[default]
    MeshHybrid,
    /// Classic anisotropic Elliptical Weighted Average (EWA) 3DGS.
    /// (Legacy `mip_splat` / `depth_bokeh` settings migrate here.)
    #[serde(alias = "mip_splat", alias = "depth_bokeh")]
    Ewa3dgs,
    /// Surface-aligned planar 2D Gaussian Splatting with ray-plane foreshortening.
    Surfel2dgs,
}

impl SplatTech {
    pub const ALL: [SplatTech; 3] = [
        SplatTech::MeshHybrid,
        SplatTech::Ewa3dgs,
        SplatTech::Surfel2dgs,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SplatTech::MeshHybrid => "Mesh + 3DGS",
            SplatTech::Ewa3dgs => "3DGS EWA",
            SplatTech::Surfel2dgs => "2DGS",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            SplatTech::MeshHybrid => "Mesh+GS",
            SplatTech::Ewa3dgs => "EWA",
            SplatTech::Surfel2dgs => "2DGS",
        }
    }

    /// Plain-language explanation shown as an in-app tooltip.
    pub fn description(self) -> &'static str {
        match self {
            SplatTech::MeshHybrid => "Mesh + 3DGS — adaptive textured surface mesh for smooth CG regions + compute-projected 3DGS for depth cliffs & disocclusion infill. 5×–10× faster and keeps 100% original artwork sharpness (default).",
            SplatTech::Ewa3dgs => "EWA 3DGS — pure compute-projected 3D Gaussian Splatting (Kerbl et al. 2023). Every point is a soft 3D ellipsoid projected with an EWA filter.",
            SplatTech::Surfel2dgs => "2DGS — 2D Gaussian Splatting (Huang et al. 2024). Flat oriented discs lying on the surface instead of blobs. Crisp edges under tilt.",
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            SplatTech::Ewa3dgs => 0,
            SplatTech::Surfel2dgs => 1,
            SplatTech::MeshHybrid => 2,
        }
    }

    pub fn as_cli(self) -> &'static str {
        match self {
            SplatTech::MeshHybrid => "mesh",
            SplatTech::Ewa3dgs => "ewa",
            SplatTech::Surfel2dgs => "2dgs",
        }
    }

    pub fn from_cli(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "mesh" | "hybrid" | "mesh_hybrid" | "mesh+gs" => Some(Self::MeshHybrid),
            "ewa" | "3dgs" | "gs" | "gaussian" | "mip" | "mipsplat" | "mip_splat" | "dof"
            | "bokeh" => Some(Self::Ewa3dgs),
            "2dgs" | "surfel" => Some(Self::Surfel2dgs),
            _ => None,
        }
    }
}

/// Camera projection model for viewing 3DGS scenes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionMode {
    #[default]
    Perspective,
    Orthographic,
}

impl ProjectionMode {
    pub fn label(self) -> &'static str {
        match self {
            ProjectionMode::Perspective => "Perspective",
            ProjectionMode::Orthographic => "Orthographic",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            ProjectionMode::Perspective => "Persp",
            ProjectionMode::Orthographic => "Ortho",
        }
    }

    pub fn as_cli(self) -> &'static str {
        match self {
            ProjectionMode::Perspective => "persp",
            ProjectionMode::Orthographic => "ortho",
        }
    }

    pub fn from_cli(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "persp" | "perspective" => Some(Self::Perspective),
            "ortho" | "orthographic" => Some(Self::Orthographic),
            _ => None,
        }
    }
}

/// Camera interaction mode in Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CameraMode {
    /// Subtle cursor-driven parallax tilt & idle breathing (matches desktop wallpaper).
    #[default]
    Wallpaper,
    /// Free 3D viewer: drag to orbit, right/shift-drag to pan, scroll to zoom, WASD/QE to fly.
    Free3D,
    /// Flat original 2D image with zero parallax, depth displacement, or DoF.
    Original2D,
}

/// Background disocclusion infill strategy for occluded regions revealed by camera tilt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InfillMode {
    /// No disocclusion infill (raw single-view surfels only).
    Off,
    /// Multi-scale push-pull Gaussian diffusion pyramid background inpainting.
    /// (Legacy `skirt` / `patch_clone` / `ai` settings migrate here.)
    #[default]
    #[serde(alias = "skirt", alias = "patch_clone", alias = "ai", alias = "neural", alias = "nn")]
    Diffusion,
    /// Iterative boundary-marching extrapolation weighted by distance & depth similarity.
    Telea,
    /// Diffusion + large soft atmospheric bokeh Gaussians for cinematic gap fill.
    DreamBlur,
}

impl InfillMode {
    pub fn short_label(self) -> &'static str {
        match self {
            InfillMode::Off => "Off",
            InfillMode::Diffusion => "Diffusion",
            InfillMode::Telea => "Telea",
            InfillMode::DreamBlur => "Dream",
        }
    }

    /// Plain-language explanation shown in-app.
    pub fn description(self) -> &'static str {
        match self {
            InfillMode::Off => "No fill. Areas hidden behind objects stay empty when the camera tilts.",
            InfillMode::Diffusion => "Push-pull pyramid: smoothly spreads nearby background colors into the hidden area. Soft and clean (recommended).",
            InfillMode::Telea => "Fast-marching inpaint (Telea 2004): grows background inward from the edge, keeping more local color structure.",
            InfillMode::DreamBlur => "Diffusion plus large soft bokeh blobs: a dreamy, out-of-focus fill.",
        }
    }

    pub fn as_cli(self) -> &'static str {
        match self {
            InfillMode::Off => "off",
            InfillMode::Diffusion => "diffusion",
            InfillMode::Telea => "telea",
            InfillMode::DreamBlur => "dream",
        }
    }

    pub fn from_cli(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "diffusion" | "inpaint" | "pyramid" => Some(Self::Diffusion),
            "telea" | "march" => Some(Self::Telea),
            "dream" | "dream_blur" | "bokeh" => Some(Self::DreamBlur),
            _ => None,
        }
    }
}

/// Visualization channel for debugging Depth Pro 2 maps and normals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayMode {
    #[default]
    Color,
    Depth,
    Normals,
}

impl DisplayMode {
    pub const ALL: [DisplayMode; 3] = [DisplayMode::Color, DisplayMode::Depth, DisplayMode::Normals];

    pub fn label(self) -> &'static str {
        match self {
            DisplayMode::Color => "Color",
            DisplayMode::Depth => "Depth",
            DisplayMode::Normals => "Normals",
        }
    }

    pub fn as_u32(self) -> u32 {
        match self {
            DisplayMode::Color => 0,
            DisplayMode::Depth => 1,
            DisplayMode::Normals => 2,
        }
    }
}

/// Encoding format of a depth map image.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DepthEncoding {
    /// Detect automatically from image color type & RGB channel difference.
    #[default]
    Auto,
    /// Kantai3D / Depth Pro 2 web-safe 16-bit split across R (high byte) and G (low byte).
    KantaiRg16,
    /// Native 16-bit grayscale PNG (`u16 / 65535.0`).
    Grayscale16,
    /// Standard 8-bit grayscale PNG (`u8 / 255.0`).
    Grayscale8,
}

/// Shared rendering parameters sent between `pr2-app` and `pr2-daemon`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RenderParams {
    #[serde(default)]
    pub tech: SplatTech,
    #[serde(default)]
    pub projection: ProjectionMode,
    #[serde(default)]
    pub camera_mode: CameraMode,
    #[serde(default)]
    pub infill: InfillMode,
    /// Enable the AI-inpainted background backfill plate behind original layers.
    /// Can be combined with any 3DGS `InfillMode` (`Off`, `Diffusion`, `Telea`, `DreamBlur`).
    #[serde(default)]
    pub ai_infill: bool,
    #[serde(default)]
    pub display_mode: DisplayMode,
    /// Depth relief / parallax displacement magnitude (0.0 ..= 0.14).
    pub strength: f32,
    /// Neutral pivot depth plane (0.0 = far, 1.0 = near).
    pub focus: f32,
    /// Normalized pivot point in image UV coordinates (`[0.5, 0.5]` = center).
    /// Clicking anywhere in Studio Wallpaper mode sets the 3D orbit pivot here.
    #[serde(default = "default_pivot_uv")]
    pub pivot_uv: [f32; 2],
    /// Viewport zoom factor.
    pub zoom: f32,
    /// Splat size multiplier for 3D Gaussian Splatting (0.5 ..= 2.5).
    pub splat_scale: f32,
    /// Vertical field of view in degrees when using Perspective projection.
    #[serde(default = "default_fov_deg")]
    pub fov_deg: f32,
    /// Screen-space Depth-of-Field blur intensity when `ss_dof` is enabled.
    #[serde(default = "default_dof_strength")]
    pub dof_strength: f32,
    /// Enable depth-aware Screen-Space Depth of Field (SS DoF) in the resolve pass.
    #[serde(default)]
    pub ss_dof: bool,
    /// Gentle idle camera breathing amplitude (0.0 disables continuous render -> 0% idle GPU).
    pub breathing: f32,
    /// Multiplier for how strongly cursor motion tilts/pans the camera (`0.0 ..= 2.0`).
    #[serde(default = "default_motion_scale")]
    pub motion_scale: f32,
    /// Target frame cap when actively animating (`0` = hardware max refresh rate).
    pub target_fps: u32,
    /// Enable the experimental true-3DGS `.ply` foreground layer over the 2.5D background.
    #[serde(default)]
    pub fg_3d_enabled: bool,
    /// Transform applied to the experimental true-3DGS `.ply` foreground layer.
    #[serde(default)]
    pub fg_3d_transform: Foreground3dTransform,
}

fn default_pivot_uv() -> [f32; 2] {
    [0.5, 0.5]
}

fn default_fov_deg() -> f32 {
    38.0
}

fn default_dof_strength() -> f32 {
    0.35
}

fn default_motion_scale() -> f32 {
    1.0
}

impl Default for RenderParams {
    fn default() -> Self {
        Self {
            tech: SplatTech::MeshHybrid,
            projection: ProjectionMode::Perspective,
            camera_mode: CameraMode::Wallpaper,
            infill: InfillMode::Diffusion,
            ai_infill: false,
            display_mode: DisplayMode::Color,
            strength: 0.055,
            focus: 0.50,
            pivot_uv: [0.5, 0.5],
            zoom: 1.0,
            splat_scale: 1.0,
            fov_deg: 38.0,
            dof_strength: 0.35,
            ss_dof: false,
            breathing: 0.0,
            motion_scale: 1.0,
            target_fps: 0,
            fg_3d_enabled: false,
            fg_3d_transform: Foreground3dTransform::default(),
        }
    }
}

/// Manifest stored in `<scene>.pr2/scene.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneManifest {
    pub name: String,
    #[serde(default)]
    pub layers: Vec<LayerSpec>,
    #[serde(default)]
    pub params: RenderParams,
}

/// Declarative description of a single image + depth layer inside a `.pr2` scene.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LayerSpec {
    pub name: String,
    pub color_path: PathBuf,
    pub depth_path: PathBuf,
    #[serde(default)]
    pub encoding: DepthEncoding,
    #[serde(default)]
    pub is_foreground: bool,
    #[serde(default = "default_layer_depth_scale")]
    pub depth_scale: f32,
    #[serde(default)]
    pub z_offset: f32,
}

fn default_layer_depth_scale() -> f32 {
    1.0
}

/// Decoded RGBA8 + normalized 16-bit depth asset ready for GPU upload.
#[derive(Debug, Clone)]
pub struct LayerAsset {
    pub name: String,
    pub width: u32,
    pub height: u32,
    /// Straight RGBA8 pixel data (width * height * 4 bytes).
    pub color_rgba: Vec<u8>,
    /// Linear normalized depth in `[0.0, 1.0]`, where `1.0` is closest to camera.
    pub depth_f32: Vec<f32>,
    /// Packed RG16 texture in RGBA8 (`R` = high byte, `G` = low byte, `B` = 0, `A` = 255).
    /// Universally linear-filterable across Metal and DX12 without extra feature flags.
    pub depth_rg16: Vec<u8>,
    /// True for foreground characters/objects where transparent rays must pass through.
    pub is_foreground: bool,
    /// True when backed by a real depth model (e.g. Depth Pro 2) rather than a flat 2D plane.
    pub has_real_depth: bool,
    pub depth_scale: f32,
    pub z_offset: f32,
}

impl LayerAsset {
    pub fn from_raw(
        name: impl Into<String>,
        width: u32,
        height: u32,
        color_rgba: Vec<u8>,
        depth_f32: Vec<f32>,
        is_foreground: bool,
    ) -> Self {
        let count = (width as usize) * (height as usize);
        debug_assert_eq!(color_rgba.len(), count * 4);
        debug_assert_eq!(depth_f32.len(), count);
        let depth_rg16 = pack_depth_rg16(&depth_f32);
        Self {
            name: name.into(),
            width,
            height,
            color_rgba,
            depth_f32,
            depth_rg16,
            is_foreground,
            has_real_depth: true,
            depth_scale: 1.0,
            z_offset: 0.0,
        }
    }

    /// Create a flat 2D image layer with uniform depth (`0.5`) — no fake depth heuristic.
    pub fn from_flat_image(
        name: impl Into<String>,
        width: u32,
        height: u32,
        color_rgba: Vec<u8>,
    ) -> Self {
        let count = (width as usize) * (height as usize);
        debug_assert_eq!(color_rgba.len(), count * 4);
        let depth_f32 = vec![0.5f32; count];
        let depth_rg16 = pack_depth_rg16(&depth_f32);
        Self {
            name: name.into(),
            width,
            height,
            color_rgba,
            depth_f32,
            depth_rg16,
            is_foreground: false,
            has_real_depth: false,
            depth_scale: 1.0,
            z_offset: 0.0,
        }
    }
}

/// Optional AI-generated background/backfill plate rendered behind the
/// original layers when `RenderParams::ai_infill` is enabled.
#[derive(Debug, Clone)]
pub struct AiBackfill {
    pub layer: LayerAsset,
    pub model_id: String,
}

/// Complete multi-layer scene (sorted back-to-front: index 0 is farthest background).
#[derive(Debug, Clone)]
pub struct SceneAsset {
    pub name: String,
    pub layers: Vec<LayerAsset>,
    /// Optional vertical FOV (degrees) estimated by Depth Pro 2's focal length head.
    pub estimated_fov_deg: Option<f32>,
    /// AI-inpainted hidden background layer for Free3D disocclusion.
    pub ai_backfill: Option<AiBackfill>,
    /// Optional true-3DGS `.ply` foreground asset (Hybrid 2-Layer Mode).
    pub fg_3d: Option<Foreground3dAsset>,
}

impl SceneAsset {
    /// True if backed by at least one real Depth Pro 2 layer.
    pub fn has_real_depth(&self) -> bool {
        self.layers.iter().any(|l| l.has_real_depth)
    }

    /// Sample normalized depth `[0.0, 1.0]` at image UV coordinates `(u, v)`,
    /// checking foreground layers first so clicking on a character picks their depth.
    pub fn sample_depth_at_uv(&self, u: f32, v: f32) -> Option<f32> {
        let u = u.clamp(0.0, 1.0);
        let v = v.clamp(0.0, 1.0);
        for layer in self.layers.iter().rev() {
            if !layer.has_real_depth || layer.width == 0 || layer.height == 0 {
                continue;
            }
            let w = layer.width as usize;
            let h = layer.height as usize;
            let px = ((u * (w - 1) as f32).round() as usize).min(w - 1);
            let py = ((v * (h - 1) as f32).round() as usize).min(h - 1);
            let idx = py * w + px;
            if layer.color_rgba.get(idx * 4 + 3).copied().unwrap_or(0) >= 32 {
                if let Some(&d) = layer.depth_f32.get(idx) {
                    return Some(d.clamp(0.0, 1.0));
                }
            }
        }
        None
    }
}

/// Pack normalized `[0.0, 1.0]` depth values into RGBA8 with `R` = high byte, `G` = low byte.
pub fn pack_depth_rg16(depth: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(depth.len() * 4);
    for &d in depth {
        let v16 = (d.clamp(0.0, 1.0) * 65535.0).round() as u16;
        out.push((v16 >> 8) as u8);
        out.push((v16 & 0xFF) as u8);
        out.push(0);
        out.push(255);
    }
    out
}

/// Decode any supported depth image into normalized `[0.0, 1.0]` floats (`1.0` = near).
pub fn decode_depth_image(img: &DynamicImage, encoding: DepthEncoding) -> (u32, u32, Vec<f32>) {
    let (w, h) = img.dimensions();
    let count = (w as usize) * (h as usize);
    let resolved = match encoding {
        DepthEncoding::Auto => detect_depth_encoding(img),
        other => other,
    };

    let mut out = vec![0.5f32; count];
    match resolved {
        DepthEncoding::Grayscale16 => {
            let luma = img.to_luma16();
            for (dst, px) in out.iter_mut().zip(luma.pixels()) {
                *dst = px[0] as f32 / 65535.0;
            }
        }
        DepthEncoding::KantaiRg16 => {
            let rgb = img.to_rgb8();
            for (dst, px) in out.iter_mut().zip(rgb.pixels()) {
                let v16 = (px[0] as u32) * 256 + (px[1] as u32);
                *dst = (v16 as f32 / 65535.0).clamp(0.0, 1.0);
            }
        }
        DepthEncoding::Grayscale8 | DepthEncoding::Auto => {
            let luma = img.to_luma8();
            for (dst, px) in out.iter_mut().zip(luma.pixels()) {
                *dst = px[0] as f32 / 255.0;
            }
        }
    }
    (w, h, out)
}

fn detect_depth_encoding(img: &DynamicImage) -> DepthEncoding {
    match img {
        DynamicImage::ImageLuma16(_) | DynamicImage::ImageLumaA16(_) => DepthEncoding::Grayscale16,
        DynamicImage::ImageLuma8(_) | DynamicImage::ImageLumaA8(_) => DepthEncoding::Grayscale8,
        _ => {
            let rgb = img.to_rgb8();
            let step = (rgb.width() as usize * rgb.height() as usize / 2048).max(1);
            let mut rg_diff_pixels = 0usize;
            for px in rgb.pixels().step_by(step) {
                if px[0] != px[1] {
                    rg_diff_pixels += 1;
                }
            }
            if rg_diff_pixels > 16 {
                DepthEncoding::KantaiRg16
            } else {
                DepthEncoding::Grayscale8
            }
        }
    }
}

/// Center-aligned bilinear resize for decoded `[0.0, 1.0]` depth buffers.
/// Avoids RG16 byte-wrap sawtooth artifacts when upscaling Kantai3D-encoded depth maps.
fn resize_depth_f32_bilinear(src: &[f32], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<f32> {
    let sw_i = sw.max(1) as usize;
    let sh_i = sh.max(1) as usize;
    let dw_i = dw.max(1) as usize;
    let dh_i = dh.max(1) as usize;
    let mut dst = vec![0.0f32; dw_i * dh_i];
    let scale_x = sw_i as f32 / dw_i as f32;
    let scale_y = sh_i as f32 / dh_i as f32;

    for y in 0..dh_i {
        let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (sh_i - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh_i - 1);
        let ty = sy - y0 as f32;
        let row0 = y0 * sw_i;
        let row1 = y1 * sw_i;
        for x in 0..dw_i {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (sw_i - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw_i - 1);
            let tx = sx - x0 as f32;
            let v00 = src[row0 + x0];
            let v10 = src[row0 + x1];
            let v01 = src[row1 + x0];
            let v11 = src[row1 + x1];
            let top = v00 + (v10 - v00) * tx;
            let bot = v01 + (v11 - v01) * tx;
            dst[y * dw_i + x] = (top + (bot - top) * ty).clamp(0.0, 1.0);
        }
    }
    dst
}

/// Load a color + depth image pair from disk and resize depth if dimensions differ.
pub fn load_layer_pair(
    name: impl Into<String>,
    color_path: &Path,
    depth_path: &Path,
    encoding: DepthEncoding,
    is_foreground: bool,
) -> Result<LayerAsset> {
    let color_img = image::open(color_path)
        .with_context(|| format!("Failed to open color image: {}", color_path.display()))?
        .to_rgba8();
    let (cw, ch) = color_img.dimensions();

    let depth_raw = image::open(depth_path)
        .with_context(|| format!("Failed to open depth image: {}", depth_path.display()))?;
    let (dw, dh, mut depth_f32) = decode_depth_image(&depth_raw, encoding);
    if (dw, dh) != (cw, ch) {
        depth_f32 = resize_depth_f32_bilinear(&depth_f32, dw, dh, cw, ch);
    }

    Ok(LayerAsset::from_raw(
        name,
        cw,
        ch,
        color_img.into_raw(),
        depth_f32,
        is_foreground,
    ))
}

/// Load a `.pr2` scene folder containing `scene.json`.
pub fn load_scene_from_dir(dir: &Path) -> Result<(SceneAsset, RenderParams)> {
    let manifest_path = dir.join("scene.json");
    let raw = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("Failed to read {}", manifest_path.display()))?;
    let manifest: SceneManifest = serde_json::from_str(&raw)
        .with_context(|| format!("Invalid scene manifest: {}", manifest_path.display()))?;

    let mut layers = Vec::with_capacity(manifest.layers.len());
    for spec in &manifest.layers {
        let cpath = if spec.color_path.is_absolute() {
            spec.color_path.clone()
        } else {
            dir.join(&spec.color_path)
        };
        let dpath = if spec.depth_path.is_absolute() {
            spec.depth_path.clone()
        } else {
            dir.join(&spec.depth_path)
        };
        let mut asset = load_layer_pair(&spec.name, &cpath, &dpath, spec.encoding, spec.is_foreground)?;
        asset.depth_scale = spec.depth_scale;
        asset.z_offset = spec.z_offset;
        layers.push(asset);
    }

    Ok((
        SceneAsset {
            name: manifest.name,
            layers,
            estimated_fov_deg: None,
            ai_backfill: None,
            fg_3d: None,
        },
        manifest.params,
    ))
}

/// Locate the bundled 16:9 anime demo scene directory (`assets/demo`) if present.
pub fn demo_scene_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    candidates.push(PathBuf::from("assets/demo"));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(parent) = exe.parent() {
            candidates.push(parent.join("assets/demo"));
            candidates.push(parent.join("../../assets/demo"));
            candidates.push(parent.join("../../../assets/demo"));
        }
    }
    candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../assets/demo"));
    candidates
        .into_iter()
        .find(|p| p.join("scene.json").is_file())
}

/// Load the bundled 16:9 anime *Coastal Overlook* demo scene from `assets/demo`.
/// Falls back to a procedural 2-layer scene only if the asset bundle is missing.
pub fn build_demo_scene() -> SceneAsset {
    if let Some(dir) = demo_scene_dir() {
        if let Ok((scene, _)) = load_scene_from_dir(&dir) {
            return scene;
        }
    }
    build_procedural_demo_scene()
}

/// Fallback procedural single-layer anime sunset/shrine scene.
pub fn build_procedural_demo_scene() -> SceneAsset {
    let w: u32 = 640;
    let h: u32 = 360;
    let count = (w as usize) * (h as usize);

    // Layer 0: Twilight anime sky + layered mountains + vermilion torii gate + water reflection.
    let mut bg_rgba = vec![0u8; count * 4];
    let mut bg_depth = vec![0.0f32; count];

    for y in 0..h {
        let v = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let u = x as f32 / (w - 1) as f32;
            let idx = (y * w + x) as usize;

            // Smooth anime sunset gradient
            let mut r = lerp(24.0, 250.0, v.powf(0.85) * 0.9);
            let mut g = lerp(28.0, 122.0, v.powf(1.2));
            let mut b = lerp(74.0, 138.0, (1.0 - (v - 0.45).abs() * 1.4).clamp(0.0, 1.0));
            let mut d = 0.06 + v * 0.08;

            // Glowing setting sun
            let sx = u - 0.56;
            let sy = (v - 0.43) * (h as f32 / w as f32);
            let sun_dist = (sx * sx + sy * sy).sqrt();
            if sun_dist < 0.14 {
                let glow = (1.0 - sun_dist / 0.14).powf(2.0);
                r = lerp(r, 255.0, glow * 0.95);
                g = lerp(g, 224.0, glow * 0.9);
                b = lerp(b, 178.0, glow * 0.7);
            }
            if sun_dist < 0.055 {
                r = 255.0;
                g = 240.0;
                b = 212.0;
                d = 0.05;
            }

            // Soft clouds
            let cloud_band = (-(v - 0.25) * 18.0).exp().min(1.0);
            let cloud_wave = (u * 14.0 + v * 3.0).sin() * (u * 23.0 - 1.3).cos();
            if v < 0.46 && cloud_wave > 0.38 {
                let c_alpha = ((cloud_wave - 0.38) * 1.6 * (1.0 - v * 1.6)).clamp(0.0, 0.75)
                    * cloud_band.max(0.25);
                r = lerp(r, 255.0, c_alpha);
                g = lerp(g, 198.0, c_alpha);
                b = lerp(b, 205.0, c_alpha);
                d = d.max(0.11);
            }

            // Far mountain ridge
            let m_far = 0.50 + 0.055 * (u * 7.5 + 0.5).sin() + 0.03 * (u * 17.0).cos();
            if v > m_far && v < 0.72 {
                r = 78.0;
                g = 62.0;
                b = 114.0;
                d = 0.22 + (v - m_far) * 0.2;
            }

            // Near mountain ridge
            let m_near = 0.57 + 0.045 * (u * 9.5 + 2.1).sin() - 0.025 * (u * 19.0 + 0.4).cos();
            if v > m_near && v < 0.76 {
                r = 44.0;
                g = 36.0;
                b = 76.0;
                d = 0.34 + (v - m_near) * 0.25;
            }

            // Reflective twilight water plane
            if v >= 0.68 {
                let wv = (v - 0.68) / 0.32;
                let ripple = (u * 40.0 + (wv * 80.0).sin() * 2.5).sin() * 0.5 + 0.5;
                let sun_refl = (-((u - 0.56) * 8.0).powi(2)).exp();
                r = lerp(52.0, 235.0, sun_refl * (0.35 + ripple * 0.35) * (1.0 - wv * 0.4));
                g = lerp(42.0, 145.0, sun_refl * (0.28 + ripple * 0.25) * (1.0 - wv * 0.4));
                b = lerp(92.0, 152.0, 0.25 + (1.0 - wv) * 0.2);
                d = 0.38 + wv * 0.36;
            }

            // Vermilion Torii gate silhouette in mid-ground
            let tx = u - 0.56;
            let in_left_pillar = (tx + 0.068).abs() < 0.011 && v > 0.42 && v < 0.73;
            let in_right_pillar = (tx - 0.068).abs() < 0.011 && v > 0.42 && v < 0.73;
            let top_curve = 0.415 - (tx * tx) * 1.4;
            let in_top_beam = tx.abs() < 0.118 && v > top_curve && v < top_curve + 0.022;
            let in_mid_beam = tx.abs() < 0.092 && v > 0.468 && v < 0.486;
            if in_left_pillar || in_right_pillar || in_top_beam || in_mid_beam {
                r = 212.0;
                g = 56.0;
                b = 58.0;
                d = 0.48;
            }

            let o = idx * 4;
            bg_rgba[o] = r.clamp(0.0, 255.0) as u8;
            bg_rgba[o + 1] = g.clamp(0.0, 255.0) as u8;
            bg_rgba[o + 2] = b.clamp(0.0, 255.0) as u8;
            bg_rgba[o + 3] = 255;
            bg_depth[idx] = d.clamp(0.0, 1.0);
        }
    }

    // Layer 1: Foreground anime-style character silhouette + flowing ribbon/hair + sakura petals.
    let mut fg_rgba = vec![0u8; count * 4];
    let mut fg_depth = vec![0.0f32; count];

    let aspect = w as f32 / h as f32;
    let cx = 0.34f32;

    for y in 0..h {
        let v = y as f32 / (h - 1) as f32;
        for x in 0..w {
            let u = x as f32 / (w - 1) as f32;
            let idx = (y * w + x) as usize;

            let dx = (u - cx) * aspect;
            let dy_head = v - 0.34;
            let head_r = (dx * dx + dy_head * dy_head).sqrt();

            let mut hit = false;
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            let mut a = 0.0f32;
            let mut d = 0.0f32;

            // Flowing anime hair back sweep
            let hair_offset = 0.06 * ((v - 0.34) * 5.0).sin() - (v - 0.34).max(0.0) * 0.22;
            let hair_w = 0.095 + (v - 0.34).max(0.0) * 0.36;
            if v > 0.24 && v < 0.86 && (dx - hair_offset).abs() < hair_w * 0.68 {
                let edge = 1.0 - ((dx - hair_offset).abs() / (hair_w * 0.68));
                hit = true;
                r = lerp(42.0, 138.0, edge.powf(0.7));
                g = lerp(34.0, 92.0, edge.powf(0.7));
                b = lerp(74.0, 152.0, edge.powf(0.7));
                a = 1.0;
                d = 0.72 + edge * 0.08;
            }

            // Shoulders / kimono cape
            if v > 0.44 {
                let body_w = 0.08 + (v - 0.44) * 0.56;
                if dx.abs() < body_w * 0.72 {
                    let norm_x = dx / (body_w * 0.72);
                    let dome = (1.0 - norm_x * norm_x).max(0.0).sqrt();
                    hit = true;
                    // Rim light from sunset on right side
                    let rim = ((norm_x - 0.45) * 2.2).clamp(0.0, 1.0);
                    r = lerp(242.0, 255.0, rim);
                    g = lerp(228.0, 178.0, rim);
                    b = lerp(240.0, 168.0, rim);
                    if (v - 0.54).abs() < 0.045 || (norm_x.abs() > 0.52 && v > 0.62) {
                        // Accent sash / collar trim
                        r = lerp(218.0, 255.0, rim * 0.5);
                        g = 72.0;
                        b = 104.0;
                    }
                    a = 1.0;
                    d = 0.76 + dome * 0.14;
                }
            }

            // Head (smooth spherical depth for natural 3D turn)
            if head_r < 0.095 {
                let dome = (1.0 - (head_r / 0.095).powi(2)).max(0.0).sqrt();
                let rim = ((dx / 0.095 - 0.35) * 1.9).clamp(0.0, 1.0);
                hit = true;
                r = lerp(255.0, 255.0, rim);
                g = lerp(228.0, 198.0, rim);
                b = lerp(218.0, 185.0, rim);
                // Anime hair bangs
                if dy_head < -0.015 + 0.025 * (dx * 55.0).sin() {
                    r = lerp(52.0, 185.0, rim * 0.7);
                    g = lerp(38.0, 118.0, rim * 0.7);
                    b = lerp(84.0, 164.0, rim * 0.7);
                }
                a = 1.0;
                d = 0.80 + dome * 0.16;
            }

            // Floating sakura petals at varied foreground depths
            for p in 0..14 {
                let pf = p as f32;
                let px = (0.12 + pf * 0.067 + (pf * 3.7).sin() * 0.05) % 0.96;
                let py = (0.10 + (pf * 0.19) % 0.82 + (pf * 2.1).cos() * 0.03) % 0.92;
                let pdx = (u - px) * aspect;
                let pdy = v - py;
                let dist = (pdx * pdx * 1.6 + pdy * pdy).sqrt();
                let radius = 0.010 + (p % 3) as f32 * 0.004;
                if dist < radius {
                    hit = true;
                    r = 255.0;
                    g = 192.0 + (p % 4) as f32 * 10.0;
                    b = 216.0;
                    a = ((1.0 - dist / radius) * 2.2).clamp(0.0, 0.95);
                    d = 0.62 + (p % 5) as f32 * 0.09;
                }
            }

            if hit {
                let o = idx * 4;
                fg_rgba[o] = r.clamp(0.0, 255.0) as u8;
                fg_rgba[o + 1] = g.clamp(0.0, 255.0) as u8;
                fg_rgba[o + 2] = b.clamp(0.0, 255.0) as u8;
                fg_rgba[o + 3] = (a * 255.0).clamp(0.0, 255.0) as u8;
                fg_depth[idx] = d.clamp(0.0, 1.0);
            }
        }
    }

    // Composite foreground over background into a single image + depth layer.
    for idx in 0..count {
        let o = idx * 4;
        let fa = fg_rgba[o + 3] as f32 / 255.0;
        if fa > 0.0 {
            let inv = 1.0 - fa;
            bg_rgba[o] = (fg_rgba[o] as f32 * fa + bg_rgba[o] as f32 * inv).clamp(0.0, 255.0) as u8;
            bg_rgba[o + 1] =
                (fg_rgba[o + 1] as f32 * fa + bg_rgba[o + 1] as f32 * inv).clamp(0.0, 255.0) as u8;
            bg_rgba[o + 2] =
                (fg_rgba[o + 2] as f32 * fa + bg_rgba[o + 2] as f32 * inv).clamp(0.0, 255.0) as u8;
            bg_rgba[o + 3] = 255;
            if fa >= 0.5 {
                bg_depth[idx] = fg_depth[idx];
            }
        }
    }

    SceneAsset {
        name: "Twilight Shrine (Demo)".to_string(),
        layers: vec![LayerAsset::from_raw(
            "Twilight Shrine",
            w,
            h,
            bg_rgba,
            bg_depth,
            false,
        )],
        estimated_fov_deg: None,
        ai_backfill: None,
        fg_3d: None,
    }
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, Luma, Rgb};

    #[test]
    fn decodes_kantai_rg16() {
        let img = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(2, 2, Rgb([128, 64, 0])));
        let (_, _, depth) = decode_depth_image(&img, DepthEncoding::KantaiRg16);
        let expected = (128.0 * 256.0 + 64.0) / 65535.0;
        assert!((depth[0] - expected).abs() < 1e-5);
    }

    #[test]
    fn decodes_native_luma16() {
        let img = DynamicImage::ImageLuma16(ImageBuffer::from_pixel(2, 2, Luma([40000u16])));
        let (_, _, depth) = decode_depth_image(&img, DepthEncoding::Auto);
        let expected = 40000.0 / 65535.0;
        assert!((depth[0] - expected).abs() < 1e-5);
    }

    #[test]
    fn demo_scene_is_single_layer_with_depth() {
        let scene = build_demo_scene();
        assert_eq!(scene.layers.len(), 1);
        assert!(!scene.layers[0].is_foreground);
        assert!(scene.layers[0].has_real_depth);
        let opaque = scene.layers[0]
            .color_rgba
            .chunks_exact(4)
            .filter(|px| px[3] > 200)
            .count();
        assert!(opaque > 5000);
    }

    #[test]
    fn flat_image_has_no_fake_depth() {
        let rgba = vec![200u8; 4 * 4 * 4];
        let layer = LayerAsset::from_flat_image("Flat", 4, 4, rgba);
        assert!(!layer.has_real_depth);
        assert!(layer.depth_f32.iter().all(|&d| (d - 0.5).abs() < 1e-6));
        let scene = SceneAsset {
            name: "Flat Scene".to_string(),
            layers: vec![layer],
            estimated_fov_deg: None,
            ai_backfill: None,
            fg_3d: None,
        };
        assert!(!scene.has_real_depth());
    }

    #[test]
    fn bilinear_depth_resize_is_monotonic_across_rg16_byte_boundary() {
        // Values straddling the 0x00FF -> 0x0100 RG16 boundary must stay smooth in f32 space.
        let src = vec![250.0 / 65535.0, 260.0 / 65535.0, 250.0 / 65535.0, 260.0 / 65535.0];
        let out = resize_depth_f32_bilinear(&src, 2, 2, 8, 2);
        assert_eq!(out.len(), 16);
        assert!((out[0] - src[0]).abs() < 1e-6);
        assert!((out[7] - src[1]).abs() < 1e-6);
        for pair in out[..8].windows(2) {
            assert!(
                pair[1] + 1e-6 >= pair[0],
                "depth dipped across RG16 boundary: {} -> {}",
                pair[0],
                pair[1]
            );
        }
    }
}
