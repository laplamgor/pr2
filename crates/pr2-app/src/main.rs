mod depth_manager;
mod icons;
mod preview;
mod theme;

use depth_manager::{
    HardwareProfile, InpaintModelInfo, ModelPresetInfo, clean_unused_inpaint_models,
    clean_unused_models, detect_hardware, format_bytes, open_folder, read_progress_file,
    recommended_inpaint_model, remove_inpaint_path, scan_inpaint_models, scan_models,
    torch_checkpoints_dir, total_cache_bytes, total_inpaint_bytes,
};
use iced::widget::{
    Space, button, column, container, image as img, progress_bar, row, scrollable, shader, slider,
    stack, text, text_input, tooltip,
};
use iced::{Alignment, Color, ContentFit, Element, Length, Padding, Subscription, Task, Theme};
use pr2_core::sources::{
    AspectFilter, ImagePost, ImageSource, MinResolution, PostFilter, SortOrder, TagSuggestionMode,
    autocomplete_suggestions, download_image_bytes, fetch_posts, fetch_source_tags,
};
use pr2_core::{
    AiBackfill, AppStorage, BrowseHistoryItem, CameraMode, DaemonCommand, DaemonStatus,
    DepthEncoding, DisplayMode, FreeCamera, InfillMode, LayerAsset, ParallaxCamera,
    ProjectionMode, RenderParams, SceneAsset, SearchHistoryItem, SmartAlbum, SplatTech,
    TagSuggestion, ThumbDiskCache, WallpaperHistoryItem, build_demo_scene, demo_scene_dir,
    ipc_endpoint, load_layer_pair, scenes_dir,
};
use preview::PreviewProgram;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// Lock-free handoff for high-frequency macOS cursor moves (250–1000 Hz):
// storing the latest point directly avoids triggering a full iced
// update()->view()->layout() rebuild on every raw mouse event in Wallpaper mode.
static LATEST_CURSOR: AtomicU64 = AtomicU64::new(0);
static CURSOR_HAS_VALUE: AtomicBool = AtomicBool::new(false);
static WANT_CURSOR_MSG: AtomicBool = AtomicBool::new(true);

#[inline]
fn store_latest_cursor(pt: iced::Point) {
    let packed = ((pt.x.to_bits() as u64) << 32) | (pt.y.to_bits() as u64);
    LATEST_CURSOR.store(packed, Ordering::Relaxed);
    CURSOR_HAS_VALUE.store(true, Ordering::Release);
}

#[inline]
fn load_latest_cursor() -> Option<iced::Point> {
    if !CURSOR_HAS_VALUE.load(Ordering::Acquire) {
        return None;
    }
    let packed = LATEST_CURSOR.load(Ordering::Relaxed);
    let x = f32::from_bits((packed >> 32) as u32);
    let y = f32::from_bits(packed as u32);
    Some(iced::Point::new(x, y))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NavPage {
    Studio,
    Favorites,
    BrowseHistory,
    WallpaperHistory,
    Board(ImageSource),
    Settings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InspectorSection {
    Scene,
    Camera,
    Infill,
    Dof,
}

#[derive(Debug, Clone)]
enum Message {
    Navigate(NavPage),
    ToggleSidebar,
    ToggleInspector,
    ToggleInspectorSection(InspectorSection),
    ToggleHud,
    ToggleInfoPanel,
    ToggleFilters,
    ToggleSearchHistoryStrip,
    WindowResized(f32, f32),
    CursorMoved(iced::Point),
    MousePressed(iced::mouse::Button),
    MouseReleased(iced::mouse::Button),
    MouseScrolled(iced::mouse::ScrollDelta),
    ModifiersChanged(iced::keyboard::Modifiers),
    KeyReleased(iced::keyboard::Key),
    Tick(Instant),
    KeyPressed(iced::keyboard::Key),

    // Studio Controls
    SetTech(SplatTech),
    ToggleProjection,
    SetProjection(ProjectionMode),
    ToggleCameraMode,
    SetCameraMode(CameraMode),
    ResetFreeCamera,
    ResetPivot,
    SetInfill(InfillMode),
    CycleDisplayMode,
    SetStrength(f32),
    SetFocus(f32),
    SetZoom(f32),
    SetFov(f32),
    ApplyEstimatedFov,
    SetDofStrength(f32),
    ToggleSsDof,
    SetSplatScale(f32),
    SetBreathing(f32),
    SetMotionScale(f32),
    LoadDemoScene,
    PickSinglePair,
    ImportLocalImages,
    ImportLocalFolder,
    LocalImportsLoaded {
        token: u64,
        items: Vec<LocalImportItem>,
        selected: usize,
        result: Result<SceneAsset, String>,
    },
    LocalImportSelectedLoaded {
        token: u64,
        index: usize,
        result: Result<SceneAsset, String>,
    },
    SelectLocalImport(usize),
    StepLocalImport(i32),
    ClearLocalImports,
    DesktopApplyFinished(Result<(), String>),
    ApplyToDesktop,
    StopDaemon,
    DaemonStatusUpdated(Option<DaemonStatus>),
    GenerateDepthPro2,
    DepthPro2Finished {
        elapsed_secs: f32,
        bg_paths: Option<(PathBuf, PathBuf)>,
        fg_paths: Option<(PathBuf, PathBuf)>,
        result: Result<SceneAsset, String>,
    },
    SelectDepthModel(String),
    DownloadDepthModel(String),
    DownloadDepthModelDone {
        model_id: String,
        result: Result<(), String>,
    },
    DeleteDepthModel(PathBuf),
    CleanUnusedDepthModels,
    RefreshDepthModels,
    OpenDepthCacheFolder,
    DismissDepthError,

    // AI Inpainting Models & Backfill
    ToggleAiInfill,
    GenerateAiInfill,
    AiInfillFinished {
        model_id: String,
        elapsed_secs: f32,
        result: Result<LayerAsset, String>,
    },
    SelectInpaintModel(String),
    DownloadInpaintModel(String),
    DownloadInpaintModelDone {
        model_id: String,
        result: Result<(), String>,
    },
    DeleteInpaintModel(PathBuf),
    CleanUnusedInpaintModels,
    RefreshInpaintModels,

    // Booru Grid & Filter Controls
    SetSearchQuery(String),
    ApplyTagSuggestion(String),
    ApplySearchHistory(ImageSource, String),
    SetSourceQueryPreset(String),
    DeleteSearchHistory(i64),
    ClearSearchHistory,
    SearchSubmitted,
    LoadMore,
    SetGridZoom(f32),
    SetGridFill(bool),
    SetAspectFilter(AspectFilter),
    SetMinRes(MinResolution),
    SetSortOrder(SortOrder),
    ToggleCleanWallpaper,
    CycleRatingMode,
    PinSmartAlbum,
    OpenSmartAlbum(SmartAlbum),
    DeleteSmartAlbum(i64),
    PostsLoaded {
        host: ImageSource,
        page: u32,
        append: bool,
        result: Result<Vec<ImagePost>, String>,
    },
    ThumbLoaded {
        key: String,
        bytes: Option<Vec<u8>>,
    },
    TagSummaryLoaded {
        host: ImageSource,
        tags: Vec<(String, u8)>,
    },
    SourceSuggestLoaded(Vec<(String, u8)>),

    // Browse History
    TogglePauseHistory,
    ClearBrowseHistory,

    // Wallpaper History
    RestoreWallpaper(WallpaperHistoryItem, bool), // (item, also_apply_desktop)
    UndoPreviousWallpaper,
    DeleteWallpaperHistory(i64),
    ClearWallpaperHistory,

    // Detail Lightbox Controls
    OpenDetail(ImagePost),
    CloseDetail,
    StepDetail(i32),
    FullImageLoaded {
        key: String,
        bytes: Option<Vec<u8>>,
    },
    ToggleFavorite(ImagePost),
    SaveOriginal(ImagePost),
    SaveOriginalDone(Result<String, String>),
    SearchByTag(String),
    SelectStudioVariant(String),
    OpenPostInStudio(ImagePost),
    StudioImageReady {
        title: String,
        result: Result<SceneAsset, String>,
    },
}

#[derive(Debug, Clone)]
struct LocalImportItem {
    path: PathBuf,
    name: String,
    thumb: img::Handle,
}

struct Pr2App {
    storage: AppStorage,
    thumb_cache: ThumbDiskCache,

    // Window & Navigation
    nav: NavPage,
    sidebar_open: bool,
    inspector_open: bool,
    sec_scene: bool,
    sec_camera: bool,
    sec_infill: bool,
    sec_dof: bool,
    hud_visible: bool,
    info_open: bool,
    filters_open: bool,
    show_search_history: bool,
    history_paused: bool,
    win_size: (f32, f32),

    // 3D Studio
    scene: Arc<SceneAsset>,
    scene_version: u64,
    studio_2d_handle: Option<img::Handle>,
    bg_paths: Option<(PathBuf, PathBuf)>,
    fg_paths: Option<(PathBuf, PathBuf)>,
    local_imports: Vec<LocalImportItem>,
    local_import_index: usize,
    local_import_token: u64,
    importing_local: bool,
    params: RenderParams,
    target_focus: f32,
    camera: ParallaxCamera,
    free_cam: FreeCamera,
    drag_button: Option<iced::mouse::Button>,
    last_cursor: Option<iced::Point>,
    shift_down: bool,
    ctrl_down: bool,
    held_keys: HashSet<String>,
    last_tick: Instant,
    gpu_frame_counter: Arc<AtomicU32>,
    fps_sample_at: Instant,
    measured_fps: f32,
    status_toast: String,
    daemon_status: Option<DaemonStatus>,
    depth_pro2_running: bool,
    inpaint_running: bool,
    selected_depth_model: String,
    depth_models: Vec<ModelPresetInfo>,
    selected_inpaint_model: String,
    inpaint_models: Vec<InpaintModelInfo>,
    depth_progress: f32,
    depth_stage: String,
    depth_started_at: Option<Instant>,
    depth_progress_file: Option<PathBuf>,
    depth_error: Option<String>,
    downloading_model: Option<String>,
    hw_profile: HardwareProfile,
    spinner_frame: usize,

    // Booru Browser & Photos Grid
    search_query: String,
    filter: PostFilter,
    posts: Vec<ImagePost>,
    current_host: ImageSource,
    current_page: u32,
    loading_posts: bool,
    source_error: Option<String>,
    grid_zoom: f32,  // 3.0..=7.0 columns
    grid_fill: bool, // Fill (Cover) vs Fit (Contain original aspect ratio)
    thumbs: HashMap<String, img::Handle>,
    inflight_thumbs: HashSet<String>,
    tag_suggestions: Vec<TagSuggestion>,
    tag_sync_started: HashSet<String>,

    // Persisted Local Collections
    favorites: Vec<ImagePost>,
    browse_history: Vec<BrowseHistoryItem>,
    search_history: Vec<SearchHistoryItem>,
    wallpaper_history: Vec<WallpaperHistoryItem>,
    smart_albums: Vec<SmartAlbum>,
    wp_thumbs: HashMap<i64, img::Handle>,

    // Lightbox Detail
    selected_post: Option<ImagePost>,
    full_images: HashMap<String, img::Handle>,
    full_raw_bytes: HashMap<String, Vec<u8>>,
    loading_full: bool,
    loading_studio_post: bool,
    selected_studio_url: Option<String>,
}

fn default_demo_paths() -> (Option<(PathBuf, PathBuf)>, Option<(PathBuf, PathBuf)>) {
    if let Some(dir) = demo_scene_dir() {
        let c = dir.join("color.png");
        let d = dir.join("depth.png");
        let bg = (c.is_file() && d.is_file()).then_some((c, d));
        return (bg, None);
    }
    (None, None)
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn history_bucket(viewed_at: i64, now: i64) -> &'static str {
    let diff = (now - viewed_at).max(0);
    if diff < 86_400 {
        "Today"
    } else if diff < 86_400 * 2 {
        "Yesterday"
    } else if diff < 86_400 * 7 {
        "This Week"
    } else {
        "Earlier"
    }
}

fn format_age(ts: i64, now: i64) -> String {
    let diff = (now - ts).max(0);
    if diff < 60 {
        "just now".into()
    } else if diff < 3600 {
        format!("{}m ago", diff / 60)
    } else if diff < 86_400 {
        format!("{}h ago", diff / 3600)
    } else {
        format!("{}d ago", diff / 86_400)
    }
}

fn load_wp_thumbs(items: &[WallpaperHistoryItem]) -> HashMap<i64, img::Handle> {
    let mut map = HashMap::new();
    for item in items {
        if let Some(path) = &item.thumb_path {
            if let Ok(bytes) = std::fs::read(path) {
                map.insert(item.id, img::Handle::from_bytes(bytes));
            }
        }
    }
    map
}

fn snapshot_scene_for_history(
    scene: &SceneAsset,
    bg_paths: &Option<(PathBuf, PathBuf)>,
    fg_paths: &Option<(PathBuf, PathBuf)>,
    params: RenderParams,
) -> anyhow::Result<WallpaperHistoryItem> {
    let ts = now_unix();
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let dir = scenes_dir().join(format!("wp_{ms}"));
    std::fs::create_dir_all(&dir)?;

    let mut saved_bg = None;
    let mut saved_fg = None;

    if let (Some((bc, bd)), true) = (bg_paths, scene.layers.len() >= 2 || fg_paths.is_none()) {
        let out_c = dir.join("bg_color.png");
        let out_d = dir.join("bg_depth.png");
        let _ = std::fs::copy(bc, &out_c);
        let _ = std::fs::copy(bd, &out_d);
        if out_c.is_file() && out_d.is_file() {
            saved_bg = Some((out_c, out_d));
        }
    } else if let Some(l0) = scene.layers.first() {
        let out_c = dir.join("bg_color.png");
        let out_d = dir.join("bg_depth.png");
        if let Some(img) = image::RgbaImage::from_raw(l0.width, l0.height, l0.color_rgba.clone()) {
            img.save(&out_c)?;
        }
        if let Some(dimg) =
            image::RgbaImage::from_raw(l0.width, l0.height, l0.depth_rg16.clone())
        {
            dimg.save(&out_d)?;
        }
        saved_bg = Some((out_c, out_d));
    }

    if let Some((fc, fd)) = fg_paths {
        let out_c = dir.join("fg_color.png");
        let out_d = dir.join("fg_depth.png");
        let _ = std::fs::copy(fc, &out_c);
        let _ = std::fs::copy(fd, &out_d);
        if out_c.is_file() && out_d.is_file() {
            saved_fg = Some((out_c, out_d));
        }
    }

    let mut saved_ai = None;
    if let Some(backfill) = &scene.ai_backfill {
        let out_c = dir.join("ai_color.png");
        let out_d = dir.join("ai_depth.png");
        let color_ok = image::RgbaImage::from_raw(
            backfill.layer.width,
            backfill.layer.height,
            backfill.layer.color_rgba.clone(),
        )
        .map(|img| img.save(&out_c).is_ok())
        .unwrap_or(false);
        let depth_ok = image::RgbaImage::from_raw(
            backfill.layer.width,
            backfill.layer.height,
            backfill.layer.depth_rg16.clone(),
        )
        .map(|img| img.save(&out_d).is_ok())
        .unwrap_or(false);
        if color_ok && depth_ok {
            saved_ai = Some((out_c, out_d));
        }
    }

    // Generate compact preview thumbnail for Wallpaper History grid.
    let thumb_path = if let Some(base) = scene.layers.first() {
        if let Some(rgba) =
            image::RgbaImage::from_raw(base.width, base.height, base.color_rgba.clone())
        {
            let thumb = image::DynamicImage::ImageRgba8(rgba).resize(
                480,
                270,
                image::imageops::FilterType::Triangle,
            );
            let tp = dir.join("preview.jpg");
            let _ = thumb.to_rgb8().save(&tp);
            tp.is_file().then_some(tp)
        } else {
            None
        }
    } else {
        None
    };

    Ok(WallpaperHistoryItem {
        id: 0,
        applied_at: ts,
        title: scene.name.clone(),
        bg_color: saved_bg.as_ref().map(|(c, _)| c.clone()),
        bg_depth: saved_bg.as_ref().map(|(_, d)| d.clone()),
        fg_color: saved_fg.as_ref().map(|(c, _)| c.clone()),
        fg_depth: saved_fg.as_ref().map(|(_, d)| d.clone()),
        ai_color: saved_ai.as_ref().map(|(c, _)| c.clone()),
        ai_depth: saved_ai.as_ref().map(|(_, d)| d.clone()),
        thumb_path,
        params,
    })
}

const LOCAL_IMAGE_EXTS: &[&str] = &[
    "png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff", "ico", "tga",
];
const LOCAL_IMAGE_DIALOG_EXTS: &[&str] = &[
    "png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff", "ico", "tga",
];
const MAX_LOCAL_IMPORTS: usize = 500;

fn is_supported_local_image(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| LOCAL_IMAGE_EXTS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

fn scan_folder_images(folder: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(folder) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.is_file() && is_supported_local_image(&p) {
                out.push(p);
            }
        }
    }
    out.sort_by(|a, b| {
        let la = a
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let lb = b
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        la.cmp(&lb)
    });
    out.truncate(MAX_LOCAL_IMPORTS);
    out
}

fn local_file_label(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "Local Image".to_string())
}

fn make_local_thumb(decoded: &image::DynamicImage) -> img::Handle {
    let rgba = decoded.thumbnail(200, 120).to_rgba8();
    let (tw, th) = rgba.dimensions();
    img::Handle::from_rgba(tw, th, rgba.into_raw())
}

fn decode_local_image_scene_and_thumb(path: &Path) -> Result<(SceneAsset, img::Handle), String> {
    let mut decoded =
        image::open(path).map_err(|e| format!("Cannot decode {}: {e}", path.display()))?;
    if decoded.width() > 8192 || decoded.height() > 8192 {
        decoded = decoded.resize(8192, 8192, image::imageops::FilterType::Lanczos3);
    }
    let thumb = make_local_thumb(&decoded);
    let rgba = decoded.to_rgba8();
    let (w, h) = rgba.dimensions();
    let scene = SceneAsset {
        name: local_file_label(path),
        layers: vec![LayerAsset::from_flat_image(
            "Local Image",
            w,
            h,
            rgba.into_raw(),
        )],
        estimated_fov_deg: None,
        ai_backfill: None,
    };
    Ok((scene, thumb))
}

fn decode_local_image_scene(path: &Path) -> Result<SceneAsset, String> {
    decode_local_image_scene_and_thumb(path).map(|(scene, _)| scene)
}

fn decode_local_thumb(path: &Path) -> Option<img::Handle> {
    let reader = image::ImageReader::open(path)
        .ok()?
        .with_guessed_format()
        .ok()?;
    let decoded = reader.decode().ok()?;
    Some(make_local_thumb(&decoded))
}

fn build_local_import_batch(
    paths: &[PathBuf],
) -> (Vec<LocalImportItem>, usize, Result<SceneAsset, String>) {
    let mut first_error: Option<String> = None;
    let mut first_scene: Option<SceneAsset> = None;
    let mut first_thumb: Option<img::Handle> = None;

    if let Some(p) = paths.first() {
        match decode_local_image_scene_and_thumb(p) {
            Ok((scene, thumb)) => {
                first_scene = Some(scene);
                first_thumb = Some(thumb);
            }
            Err(e) => first_error = Some(e),
        }
    }

    let mut items = Vec::new();
    for (i, path) in paths.iter().enumerate() {
        let thumb = if i == 0 {
            first_thumb.clone().or_else(|| decode_local_thumb(path))
        } else {
            decode_local_thumb(path)
        };
        if let Some(thumb) = thumb {
            items.push(LocalImportItem {
                path: path.clone(),
                name: local_file_label(path),
                thumb,
            });
        }
    }

    if let Some(scene) = first_scene {
        (items, 0, Ok(scene))
    } else if let Some(item) = items.first() {
        let fallback = decode_local_image_scene(&item.path)
            .map_err(|e| format!("{} ({e})", first_error.unwrap_or_default()));
        (items, 0, fallback)
    } else {
        (
            items,
            0,
            Err(first_error.unwrap_or_else(|| "No valid images found".to_string())),
        )
    }
}

impl Pr2App {
    fn new() -> (Self, Task<Message>) {
        let storage = AppStorage::open_default()
            .unwrap_or_else(|_| AppStorage::open_in_memory().expect("in-memory SQLite"));
        let thumb_cache = ThumbDiskCache::default();
        thumb_cache.prune_if_needed();

        let favorites = storage.list_favorites();
        let browse_history = storage.list_browse_history(120);
        let search_history = storage.list_search_history(24);
        let wallpaper_history = storage.list_wallpaper_history(60);
        let smart_albums = storage.list_smart_albums();
        let wp_thumbs = load_wp_thumbs(&wallpaper_history);
        let depth_models = scan_models();
        let inpaint_models = scan_inpaint_models();
        let hw_profile = detect_hardware();
        let default_model = hw_profile.recommended_model.to_string();
        let default_inpaint_model =
            recommended_inpaint_model(hw_profile.recommended_model).to_string();

        let scene = Arc::new(build_demo_scene());
        let studio_2d_handle = scene
            .layers
            .first()
            .map(|l| img::Handle::from_rgba(l.width, l.height, l.color_rgba.clone()));
        let (bg_paths, fg_paths) = default_demo_paths();
        let summary = format!(
            "{} · {} layers · {}×{}",
            scene.name,
            scene.layers.len(),
            scene.layers.first().map(|l| l.width).unwrap_or(0),
            scene.layers.first().map(|l| l.height).unwrap_or(0),
        );

        (
            Self {
                storage,
                thumb_cache,
                nav: NavPage::Studio,
                sidebar_open: true,
                inspector_open: true,
                sec_scene: true,
                sec_camera: true,
                sec_infill: true,
                sec_dof: true,
                hud_visible: true,
                info_open: true,
                filters_open: false,
                show_search_history: false,
                history_paused: false,
                win_size: (1360.0, 820.0),
                scene,
                scene_version: 1,
                studio_2d_handle,
                bg_paths,
                fg_paths,
                local_imports: Vec::new(),
                local_import_index: 0,
                local_import_token: 0,
                importing_local: false,
                params: RenderParams::default(),
                target_focus: RenderParams::default().focus,
                camera: ParallaxCamera::default(),
                free_cam: FreeCamera::default(),
                drag_button: None,
                last_cursor: None,
                shift_down: false,
                ctrl_down: false,
                held_keys: HashSet::new(),
                last_tick: Instant::now(),
                gpu_frame_counter: Arc::new(AtomicU32::new(0)),
                fps_sample_at: Instant::now(),
                measured_fps: 0.0,
                status_toast: summary,
                daemon_status: None,
                depth_pro2_running: false,
                inpaint_running: false,
                selected_depth_model: default_model,
                depth_models,
                selected_inpaint_model: default_inpaint_model,
                inpaint_models,
                depth_progress: 0.0,
                depth_stage: String::new(),
                depth_started_at: None,
                depth_progress_file: None,
                depth_error: None,
                downloading_model: None,
                hw_profile,
                spinner_frame: 0,
                search_query: String::new(),
                filter: PostFilter::default(),
                posts: Vec::new(),
                current_host: ImageSource::Yandere,
                current_page: 1,
                loading_posts: false,
                source_error: None,
                grid_zoom: 4.5,
                grid_fill: true,
                thumbs: HashMap::new(),
                inflight_thumbs: HashSet::new(),
                tag_suggestions: Vec::new(),
                tag_sync_started: HashSet::new(),
                favorites,
                browse_history,
                search_history,
                wallpaper_history,
                smart_albums,
                wp_thumbs,
                selected_post: None,
                full_images: HashMap::new(),
                full_raw_bytes: HashMap::new(),
                loading_full: false,
                loading_studio_post: false,
                selected_studio_url: None,
            },
            Task::perform(query_daemon_status(), Message::DaemonStatusUpdated),
        )
    }

    fn rebuild_2d_handle(&mut self) {
        self.studio_2d_handle = self
            .scene
            .layers
            .first()
            .map(|l| img::Handle::from_rgba(l.width, l.height, l.color_rgba.clone()));
    }

    fn reload_history_lists(&mut self) {
        self.favorites = self.storage.list_favorites();
        self.browse_history = self.storage.list_browse_history(120);
        self.search_history = self.storage.list_search_history(24);
        self.wallpaper_history = self.storage.list_wallpaper_history(60);
        self.smart_albums = self.storage.list_smart_albums();
    }

    fn selected_inpaint_label(&self) -> String {
        self.inpaint_models
            .iter()
            .find(|m| m.id == self.selected_inpaint_model)
            .map(|m| m.label.to_string())
            .unwrap_or_else(|| self.selected_inpaint_model.clone())
    }

    fn start_ai_inpaint_task(&mut self) -> Task<Message> {
        if self.inpaint_running || self.depth_pro2_running {
            return Task::none();
        }
        let Some((python, script)) = find_inpaint_runner() else {
            let msg = "Inpaint runner not found (.venv & scripts/inpaint_backfill.py)".to_string();
            self.depth_error = Some(msg.clone());
            self.status_toast = msg;
            return Task::none();
        };
        let Some(target_layer) = self
            .scene
            .layers
            .iter()
            .find(|l| l.has_real_depth && !l.is_foreground)
            .or_else(|| self.scene.layers.iter().find(|l| l.has_real_depth))
            .cloned()
        else {
            let msg = "Generate Depth Pro 2 first before running AI inpainting.".to_string();
            self.depth_error = Some(msg.clone());
            self.status_toast = msg;
            return Task::none();
        };

        let model_id = self.selected_inpaint_model.clone();
        let model_label = self.selected_inpaint_label();
        self.inpaint_running = true;
        self.depth_error = None;
        self.depth_progress = 4.0;
        self.depth_stage = format!("Starting {model_label}...");
        self.depth_started_at = Some(Instant::now());
        self.status_toast = format!("Running AI inpainting ({model_label})...");

        let job_id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let job_dir = scenes_dir().join(format!("ai_{job_id}"));
        let progress_file = job_dir.join("progress.txt");
        self.depth_progress_file = Some(progress_file.clone());

        Task::perform(
            async move {
                let t0 = Instant::now();
                let res = run_inpaint_job(
                    python,
                    script,
                    model_id.clone(),
                    Arc::new(target_layer),
                    job_dir,
                    progress_file,
                )
                .await;
                let elapsed_secs = t0.elapsed().as_secs_f32();
                Message::AiInfillFinished {
                    model_id,
                    elapsed_secs,
                    result: res.map_err(|e| format!("{e:#}")),
                }
            },
            |msg| msg,
        )
    }

    fn maybe_sync_tags(&mut self, host: ImageSource) -> Task<Message> {
        if !host.capabilities().tag_sync {
            return Task::none();
        }
        let slug = host.slug().to_string();
        if self.tag_sync_started.contains(&slug) || self.storage.tag_count(host) > 0 {
            return Task::none();
        }
        self.tag_sync_started.insert(slug);
        Task::perform(
            async move {
                fetch_source_tags(host)
                    .await
                    .unwrap_or_default()
            },
            move |tags| Message::TagSummaryLoaded { host, tags },
        )
    }

    fn fetch_source_task(&mut self, host: ImageSource, page: u32, append: bool) -> Task<Message> {
        let previous_host = self.current_host;
        let host_changed = previous_host != host;
        if host_changed {
            let prev_caps = previous_host.capabilities();
            let new_caps = host.capabilities();
            if !new_caps.supports_search && !new_caps.query_presets.is_empty() {
                self.search_query.clear();
            } else if !prev_caps.supports_search && new_caps.supports_search {
                self.search_query.clear();
            }
        }
        self.loading_posts = true;
        self.source_error = None;
        self.current_host = host;
        self.current_page = page;
        let query = self.search_query.clone();
        let filter = self.filter.clone();
        let fetch_task = Task::perform(
            async move {
                fetch_posts(host, &query, page, 30, &filter)
                    .await
                    .map_err(|e| format!("{e:#}"))
            },
            move |result| Message::PostsLoaded {
                host,
                page,
                append,
                result,
            },
        );
        let sync_task = self.maybe_sync_tags(host);
        Task::batch([fetch_task, sync_task])
    }

    fn spawn_thumb_tasks(&mut self, posts: &[ImagePost]) -> Task<Message> {
        let mut tasks = Vec::new();
        for post in posts {
            let key = post.cache_key();
            if self.thumbs.contains_key(&key) || self.inflight_thumbs.contains(&key) {
                continue;
            }
            // Instant disk-cache hit!
            if let Some(bytes) = self.thumb_cache.get(&key) {
                self.thumbs.insert(key, img::Handle::from_bytes(bytes));
                continue;
            }
            let url = post.best_thumb_url().to_string();
            if url.is_empty() {
                continue;
            }
            self.inflight_thumbs.insert(key.clone());
            let key_ret = key.clone();
            let host = post.host;
            let cache = self.thumb_cache.clone();
            tasks.push(Task::perform(
                async move {
                    let bytes = download_image_bytes(&url, host).await.ok()?;
                    cache.put(&key, &bytes);
                    Some(bytes)
                },
                move |bytes| Message::ThumbLoaded {
                    key: key_ret,
                    bytes,
                },
            ));
        }
        Task::batch(tasks)
    }

    fn apply_current_scene_to_desktop(&mut self) -> Task<Message> {
        // Persist a permanent snapshot into Wallpaper History!
        let snap = snapshot_scene_for_history(
            &self.scene,
            &self.bg_paths,
            &self.fg_paths,
            self.params,
        )
        .ok();
        if let Some(snap) = &snap {
            if let Ok(id) = self.storage.record_wallpaper(snap) {
                if let Some(tp) = &snap.thumb_path {
                    if let Ok(bytes) = std::fs::read(tp) {
                        self.wp_thumbs.insert(id, img::Handle::from_bytes(bytes));
                    }
                }
                self.wallpaper_history = self.storage.list_wallpaper_history(60);
            }
        }

        // Prefer the persisted snapshot paths so single-layer flat imports / booru images
        // are pushed to the daemon instead of falling back to SetDemoScene.
        let cmd = if let Some(s) = &snap {
            DaemonCommand::SetScenePair {
                bg_color: s.bg_color.clone(),
                bg_depth: s.bg_depth.clone(),
                fg_color: s.fg_color.clone(),
                fg_depth: s.fg_depth.clone(),
                ai_color: s.ai_color.clone(),
                ai_depth: s.ai_depth.clone(),
                encoding: DepthEncoding::Auto,
                params: self.params,
            }
        } else if self.bg_paths.is_some() || self.fg_paths.is_some() {
            DaemonCommand::SetScenePair {
                bg_color: self.bg_paths.as_ref().map(|(c, _)| c.clone()),
                bg_depth: self.bg_paths.as_ref().map(|(_, d)| d.clone()),
                fg_color: self.fg_paths.as_ref().map(|(c, _)| c.clone()),
                fg_depth: self.fg_paths.as_ref().map(|(_, d)| d.clone()),
                ai_color: None,
                ai_depth: None,
                encoding: DepthEncoding::Auto,
                params: self.params,
            }
        } else {
            DaemonCommand::SetDemoScene {
                params: self.params,
            }
        };

        if send_ipc_command(&cmd).is_ok() {
            self.status_toast = "Updated live desktop wallpaper & saved to history".to_string();
            Task::perform(query_daemon_status(), Message::DaemonStatusUpdated)
        } else {
            let (init_bg, init_fg) = match &cmd {
                DaemonCommand::SetScenePair {
                    bg_color,
                    bg_depth,
                    fg_color,
                    fg_depth,
                    ..
                } => (
                    bg_color.clone().zip(bg_depth.clone()),
                    fg_color.clone().zip(fg_depth.clone()),
                ),
                _ => (None, None),
            };
            match self.spawn_daemon(init_bg, init_fg) {
                Ok(()) => {
                    self.status_toast =
                        "Starting pr2-daemon & applying wallpaper...".to_string();
                    Task::perform(
                        async move {
                            tokio::task::spawn_blocking(move || {
                                for _ in 0..75 {
                                    if send_ipc_command(&cmd).is_ok() {
                                        return Ok(());
                                    }
                                    std::thread::sleep(Duration::from_millis(400));
                                }
                                Err("Timed out connecting to pr2-daemon IPC after 30s".to_string())
                            })
                            .await
                            .unwrap_or_else(|e| Err(format!("IPC task failed: {e}")))
                        },
                        Message::DesktopApplyFinished,
                    )
                }
                Err(e) => {
                    self.status_toast = format!("Launch failed: {e}");
                    Task::perform(query_daemon_status(), Message::DaemonStatusUpdated)
                }
            }
        }
    }

    fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Navigate(page) => {
                self.nav = page;
                self.selected_post = None;
                match page {
                    NavPage::Studio => Task::none(),
                    NavPage::Favorites => {
                        let favs = self.favorites.clone();
                        self.spawn_thumb_tasks(&favs)
                    }
                    NavPage::BrowseHistory => {
                        self.browse_history = self.storage.list_browse_history(120);
                        let posts: Vec<ImagePost> =
                            self.browse_history.iter().map(|i| i.post.clone()).collect();
                        self.spawn_thumb_tasks(&posts)
                    }
                    NavPage::WallpaperHistory => {
                        self.wallpaper_history = self.storage.list_wallpaper_history(60);
                        self.wp_thumbs = load_wp_thumbs(&self.wallpaper_history);
                        Task::none()
                    }
                    NavPage::Board(host) => {
                        if self.current_host != host || self.posts.is_empty() {
                            self.posts.clear();
                            self.fetch_source_task(host, 1, false)
                        } else {
                            self.maybe_sync_tags(host)
                        }
                    }
                    NavPage::Settings => {
                        self.depth_models = scan_models();
                        self.inpaint_models = scan_inpaint_models();
                        Task::none()
                    }
                }
            }
            Message::ToggleSidebar => {
                self.sidebar_open = !self.sidebar_open;
                Task::none()
            }
            Message::ToggleInspector => {
                self.inspector_open = !self.inspector_open;
                Task::none()
            }
            Message::ToggleInspectorSection(sec) => {
                match sec {
                    InspectorSection::Scene => self.sec_scene = !self.sec_scene,
                    InspectorSection::Camera => self.sec_camera = !self.sec_camera,
                    InspectorSection::Infill => self.sec_infill = !self.sec_infill,
                    InspectorSection::Dof => self.sec_dof = !self.sec_dof,
                }
                Task::none()
            }
            Message::ToggleHud => {
                self.hud_visible = !self.hud_visible;
                Task::none()
            }
            Message::ToggleInfoPanel => {
                self.info_open = !self.info_open;
                Task::none()
            }
            Message::ToggleFilters => {
                self.filters_open = !self.filters_open;
                Task::none()
            }
            Message::ToggleSearchHistoryStrip => {
                self.show_search_history = !self.show_search_history;
                Task::none()
            }
            Message::WindowResized(w, h) => {
                self.win_size = (w.max(320.0), h.max(240.0));
                Task::none()
            }
            Message::CursorMoved(pt) => {
                if self.params.camera_mode == CameraMode::Free3D && self.nav == NavPage::Studio {
                    if let (Some(btn), Some(prev)) = (self.drag_button, self.last_cursor) {
                        let dx = pt.x - prev.x;
                        let dy = pt.y - prev.y;
                        if btn == iced::mouse::Button::Right
                            || btn == iced::mouse::Button::Middle
                            || (btn == iced::mouse::Button::Left && self.shift_down)
                        {
                            self.free_cam.pan(dx, dy);
                        } else if btn == iced::mouse::Button::Left {
                            self.free_cam.orbit(-dx * 0.006, dy * 0.006);
                        }
                    }
                    self.last_cursor = Some(pt);
                    return Task::none();
                }
                self.last_cursor = Some(pt);
                let (w, h) = self.win_size;
                let nx = (pt.x / w) * 2.0 - 1.0;
                let ny = (pt.y / h) * 2.0 - 1.0;
                self.camera.set_target(nx, ny);
                Task::none()
            }
            Message::MousePressed(btn) => {
                if self.nav == NavPage::Studio && !self.depth_pro2_running {
                    if self.params.camera_mode == CameraMode::Free3D {
                        self.drag_button = Some(btn);
                    } else if self.params.camera_mode == CameraMode::Wallpaper
                        && btn == iced::mouse::Button::Left
                    {
                        if let Some(pt) = load_latest_cursor().or(self.last_cursor) {
                            let (win_w, win_h) = (self.win_size.0.max(1.0), self.win_size.1.max(1.0));
                            let canvas_aspect = win_w / win_h;
                            let tex_aspect = self
                                .scene
                                .layers
                                .first()
                                .filter(|l| l.height > 0)
                                .map(|l| l.width as f32 / l.height as f32)
                                .unwrap_or(16.0 / 9.0);
                            let nx = (pt.x / win_w) - 0.5;
                            let ny = (pt.y / win_h) - 0.5;
                            let (u, v) = if canvas_aspect > tex_aspect {
                                (0.5 + nx, 0.5 + ny * (tex_aspect / canvas_aspect))
                            } else {
                                (0.5 + nx * (canvas_aspect / tex_aspect), 0.5 + ny)
                            };
                            if let Some(d) = self.scene.sample_depth_at_uv(u, v) {
                                self.target_focus = d;
                                self.push_live_params();
                            }
                        }
                    }
                }
                Task::none()
            }
            Message::MouseReleased(btn) => {
                if self.drag_button == Some(btn) {
                    self.drag_button = None;
                }
                Task::none()
            }
            Message::MouseScrolled(delta) => {
                if self.nav == NavPage::Studio && self.params.camera_mode == CameraMode::Free3D {
                    let dy = match delta {
                        iced::mouse::ScrollDelta::Lines { y, .. } => y * 0.09,
                        iced::mouse::ScrollDelta::Pixels { y, .. } => y * 0.002,
                    };
                    self.free_cam.dolly(-dy);
                }
                Task::none()
            }
            Message::ModifiersChanged(mods) => {
                self.shift_down = mods.shift();
                self.ctrl_down = mods.control();
                Task::none()
            }
            Message::KeyReleased(key) => {
                if let iced::keyboard::Key::Character(ref c) = key {
                    self.held_keys.remove(&c.to_ascii_lowercase());
                }
                Task::none()
            }
            Message::Tick(now) => {
                let dt = now.duration_since(self.last_tick).as_secs_f32().min(0.1);
                self.last_tick = now;
                if self.nav == NavPage::Studio {
                    if self.params.camera_mode == CameraMode::Free3D {
                        let fwd = (self.held_keys.contains("w") as i32
                            - self.held_keys.contains("s") as i32) as f32;
                        let right = (self.held_keys.contains("d") as i32
                            - self.held_keys.contains("a") as i32) as f32;
                        let up = (self.held_keys.contains("e") as i32
                            - self.held_keys.contains("q") as i32) as f32;
                        if fwd != 0.0 || right != 0.0 || up != 0.0 {
                            self.free_cam.fly(fwd, right, up, dt);
                        }
                    } else {
                        if self.params.camera_mode == CameraMode::Wallpaper {
                            if let Some(pt) = load_latest_cursor() {
                                self.last_cursor = Some(pt);
                                let (w, h) = self.win_size;
                                let nx = (pt.x / w) * 2.0 - 1.0;
                                let ny = (pt.y / h) * 2.0 - 1.0;
                                self.camera.set_target(nx, ny);
                            }
                        }
                        self.camera.step(dt, self.params.breathing);
                    }
                    let df = self.target_focus - self.params.focus;
                    if df.abs() > 1e-4 {
                        if df.abs() <= 5e-4 {
                            self.params.focus = self.target_focus;
                        } else {
                            let alpha = 1.0 - (-10.0 * dt).exp();
                            self.params.focus += df * alpha;
                        }
                        self.push_live_params();
                    }
                    let elapsed = now.duration_since(self.fps_sample_at).as_secs_f32();
                    if elapsed >= 0.35 {
                        let frames = self.gpu_frame_counter.swap(0, Ordering::Relaxed);
                        self.measured_fps = frames as f32 / elapsed;
                        self.fps_sample_at = now;
                    }
                }
                if self.depth_pro2_running || self.inpaint_running || self.downloading_model.is_some() {
                    self.spinner_frame = self.spinner_frame.wrapping_add(1);
                    if let Some(pf) = &self.depth_progress_file {
                        if let Some((pct, stage)) = read_progress_file(pf) {
                            self.depth_progress = pct;
                            self.depth_stage = stage;
                        }
                    }
                }
                Task::none()
            }
            Message::KeyPressed(key) => {
                use iced::keyboard::Key;
                use iced::keyboard::key::Named;
                if let Key::Character(ref c) = key {
                    self.held_keys.insert(c.to_ascii_lowercase());
                }
                match key {
                    Key::Character(ref c) if self.ctrl_down && c.eq_ignore_ascii_case("o") => {
                        self.update(Message::ImportLocalImages)
                    }
                    Key::Named(Named::Escape) => {
                        if self.selected_post.is_some() {
                            self.selected_post = None;
                        } else if !self.hud_visible {
                            self.hud_visible = true;
                        }
                        Task::none()
                    }
                    Key::Named(Named::ArrowLeft) if self.selected_post.is_some() => {
                        self.update(Message::StepDetail(-1))
                    }
                    Key::Named(Named::ArrowRight) if self.selected_post.is_some() => {
                        self.update(Message::StepDetail(1))
                    }
                    Key::Named(Named::ArrowLeft)
                        if self.selected_post.is_none()
                            && self.nav == NavPage::Studio
                            && self.local_imports.len() > 1 =>
                    {
                        self.update(Message::StepLocalImport(-1))
                    }
                    Key::Named(Named::ArrowRight)
                        if self.selected_post.is_none()
                            && self.nav == NavPage::Studio
                            && self.local_imports.len() > 1 =>
                    {
                        self.update(Message::StepLocalImport(1))
                    }
                    Key::Named(Named::Space)
                        if self.selected_post.is_some() && !self.loading_studio_post =>
                    {
                        let p = self.selected_post.clone().unwrap();
                        self.update(Message::OpenPostInStudio(p))
                    }
                    Key::Character(ref c) if self.selected_post.is_some() && c.eq_ignore_ascii_case("f") => {
                        let p = self.selected_post.clone().unwrap();
                        self.update(Message::ToggleFavorite(p))
                    }
                    Key::Character(ref c) if self.nav == NavPage::Studio && !self.ctrl_down => {
                        match c.to_ascii_lowercase().as_str() {
                            "1" => self.update(Message::SetTech(SplatTech::MeshHybrid)),
                            "2" => self.update(Message::SetTech(SplatTech::Ewa3dgs)),
                            "3" => self.update(Message::SetTech(SplatTech::Surfel2dgs)),
                            "p" => self.update(Message::ToggleProjection),
                            "v" => self.update(Message::ToggleCameraMode),
                            "r" => {
                                if self.params.camera_mode == CameraMode::Free3D {
                                    self.update(Message::ResetFreeCamera)
                                } else {
                                    self.update(Message::ResetPivot)
                                }
                            }
                            _ => Task::none(),
                        }
                    }
                    _ => Task::none(),
                }
            }
            Message::SetTech(tech) => {
                self.params.tech = tech;
                self.push_live_params();
                Task::none()
            }
            Message::ToggleProjection => {
                self.params.projection = match self.params.projection {
                    ProjectionMode::Perspective => ProjectionMode::Orthographic,
                    ProjectionMode::Orthographic => ProjectionMode::Perspective,
                };
                self.push_live_params();
                Task::none()
            }
            Message::SetProjection(proj) => {
                self.params.projection = proj;
                self.push_live_params();
                Task::none()
            }
            Message::ToggleCameraMode => {
                self.params.camera_mode = match self.params.camera_mode {
                    CameraMode::Original2D => CameraMode::Wallpaper,
                    CameraMode::Wallpaper => CameraMode::Free3D,
                    CameraMode::Free3D => CameraMode::Original2D,
                };
                self.drag_button = None;
                self.held_keys.clear();
                Task::none()
            }
            Message::SetCameraMode(mode) => {
                self.params.camera_mode = mode;
                self.drag_button = None;
                self.held_keys.clear();
                Task::none()
            }
            Message::ResetFreeCamera => {
                self.free_cam.reset();
                Task::none()
            }
            Message::ResetPivot => {
                self.params.pivot_uv = [0.5, 0.5];
                self.target_focus = 0.5;
                self.push_live_params();
                Task::none()
            }
            Message::SetInfill(infill) => {
                self.params.infill = infill;
                self.push_live_params();
                Task::none()
            }
            Message::ToggleAiInfill => {
                self.params.ai_infill = !self.params.ai_infill;
                self.push_live_params();
                if self.params.ai_infill && !self.inpaint_running {
                    let needs_backfill = match &self.scene.ai_backfill {
                        Some(b) => b.model_id != self.selected_inpaint_model,
                        None => true,
                    };
                    if needs_backfill {
                        return self.start_ai_inpaint_task();
                    }
                }
                Task::none()
            }
            Message::CycleDisplayMode => {
                self.params.display_mode = match self.params.display_mode {
                    DisplayMode::Color => DisplayMode::Depth,
                    DisplayMode::Depth => DisplayMode::Normals,
                    DisplayMode::Normals => DisplayMode::Color,
                };
                self.push_live_params();
                Task::none()
            }
            Message::SetStrength(v) => {
                self.params.strength = v;
                self.push_live_params();
                Task::none()
            }
            Message::SetFocus(v) => {
                self.params.focus = v;
                self.target_focus = v;
                self.push_live_params();
                Task::none()
            }
            Message::SetZoom(v) => {
                self.params.zoom = v;
                self.push_live_params();
                Task::none()
            }
            Message::SetFov(v) => {
                self.params.fov_deg = v;
                self.push_live_params();
                Task::none()
            }
            Message::ApplyEstimatedFov => {
                if let Some(fov) = self.scene.estimated_fov_deg {
                    self.params.fov_deg = fov;
                    self.push_live_params();
                    self.status_toast = format!("Applied Depth Pro 2 estimated FOV: {fov:.1}°");
                }
                Task::none()
            }
            Message::SetDofStrength(v) => {
                self.params.dof_strength = v;
                self.push_live_params();
                Task::none()
            }
            Message::ToggleSsDof => {
                self.params.ss_dof = !self.params.ss_dof;
                self.push_live_params();
                Task::none()
            }
            Message::SetSplatScale(v) => {
                self.params.splat_scale = v;
                self.push_live_params();
                Task::none()
            }
            Message::SetBreathing(v) => {
                self.params.breathing = v;
                self.push_live_params();
                Task::none()
            }
            Message::SetMotionScale(v) => {
                self.params.motion_scale = v.clamp(0.0, 2.0);
                self.push_live_params();
                Task::none()
            }
            Message::LoadDemoScene => {
                let scene = Arc::new(build_demo_scene());
                let (bg, fg) = default_demo_paths();
                self.scene = scene;
                self.scene_version += 1;
                self.rebuild_2d_handle();
                self.bg_paths = bg;
                self.fg_paths = fg;
                self.depth_error = None;
                self.status_toast = "Loaded Coastal Overlook (16:9 anime demo)".to_string();
                let _ = send_ipc_command(&DaemonCommand::SetDemoScene {
                    params: self.params,
                });
                Task::none()
            }
            Message::PickSinglePair => {
                let color = rfd::FileDialog::new()
                    .set_title("Select Color Image")
                    .add_filter("Images", &["png", "jpg", "jpeg", "webp"])
                    .pick_file();
                let Some(cpath) = color else {
                    return Task::none();
                };
                let depth = rfd::FileDialog::new()
                    .set_title("Select Depth Pro 2 Map")
                    .add_filter("Images", &["png", "webp"])
                    .pick_file();
                let Some(dpath) = depth else {
                    return Task::none();
                };
                match load_layer_pair("Custom Layer", &cpath, &dpath, DepthEncoding::Auto, false) {
                    Ok(layer) => {
                        let name = cpath
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| "Custom".into());
                        self.scene = Arc::new(SceneAsset {
                            name: name.clone(),
                            layers: vec![layer],
                            estimated_fov_deg: None,
                            ai_backfill: None,
                        });
                        self.scene_version += 1;
                        self.rebuild_2d_handle();
                        self.bg_paths = Some((cpath, dpath));
                        self.fg_paths = None;
                        self.depth_error = None;
                        self.status_toast = format!("Loaded {name}");
                    }
                    Err(e) => self.status_toast = format!("Load failed: {e}"),
                }
                Task::none()
            }
            Message::ImportLocalImages => {
                let files = rfd::FileDialog::new()
                    .set_title("Import Local Images")
                    .add_filter("Images", LOCAL_IMAGE_DIALOG_EXTS)
                    .pick_files();
                match files {
                    Some(paths) if !paths.is_empty() => self.start_local_import(paths),
                    _ => Task::none(),
                }
            }
            Message::ImportLocalFolder => {
                let folder = rfd::FileDialog::new()
                    .set_title("Import Images from Folder")
                    .pick_folder();
                match folder {
                    Some(dir) => {
                        let paths = scan_folder_images(&dir);
                        self.start_local_import(paths)
                    }
                    None => Task::none(),
                }
            }
            Message::LocalImportsLoaded {
                token,
                items,
                selected,
                result,
            } => {
                if token != self.local_import_token {
                    return Task::none();
                }
                self.importing_local = false;
                self.local_imports = items;
                self.local_import_index = selected.min(self.local_imports.len().saturating_sub(1));
                match result {
                    Ok(scene) => {
                        let count = self.local_imports.len();
                        let (title, w, h) = self.apply_local_scene(scene);
                        self.status_toast = format!(
                            "Imported {title} ({w}×{h}) · {count} image(s) — click Generate Depth Pro 2 for 3D parallax or Set Wallpaper"
                        );
                    }
                    Err(e) => {
                        self.status_toast = format!("Import failed: {e}");
                    }
                }
                Task::none()
            }
            Message::LocalImportSelectedLoaded {
                token,
                index,
                result,
            } => {
                if token != self.local_import_token {
                    return Task::none();
                }
                self.importing_local = false;
                if index < self.local_imports.len() {
                    self.local_import_index = index;
                }
                match result {
                    Ok(scene) => {
                        let (title, w, h) = self.apply_local_scene(scene);
                        let pos = self.local_import_index + 1;
                        let total = self.local_imports.len();
                        self.status_toast = format!(
                            "Loaded {title} ({w}×{h}) [{pos}/{total}] — Set Wallpaper to apply"
                        );
                    }
                    Err(e) => self.status_toast = format!("Load failed: {e}"),
                }
                Task::none()
            }
            Message::SelectLocalImport(index) => self.load_local_import_at(index),
            Message::StepLocalImport(delta) => {
                if self.local_imports.is_empty() {
                    return Task::none();
                }
                let len = self.local_imports.len() as i32;
                let next = (self.local_import_index as i32 + delta).rem_euclid(len) as usize;
                self.load_local_import_at(next)
            }
            Message::ClearLocalImports => {
                self.local_import_token = self.local_import_token.wrapping_add(1);
                self.local_imports.clear();
                self.local_import_index = 0;
                self.importing_local = false;
                self.status_toast = "Cleared local image import list".to_string();
                Task::none()
            }
            Message::DesktopApplyFinished(res) => {
                match res {
                    Ok(()) => {
                        self.status_toast =
                            "Updated live desktop wallpaper & saved to history".to_string();
                    }
                    Err(e) => self.status_toast = format!("Apply failed: {e}"),
                }
                Task::perform(query_daemon_status(), Message::DaemonStatusUpdated)
            }
            Message::ApplyToDesktop => self.apply_current_scene_to_desktop(),
            Message::StopDaemon => {
                if send_ipc_command(&DaemonCommand::Shutdown).is_ok() {
                    self.status_toast = "Stopped wallpaper daemon".to_string();
                }
                self.daemon_status = None;
                Task::none()
            }
            Message::DaemonStatusUpdated(st) => {
                self.daemon_status = st;
                Task::none()
            }
            Message::GenerateDepthPro2 => {
                if self.depth_pro2_running || self.inpaint_running {
                    return Task::none();
                }
                let Some((python, script)) = find_depth_pro2_runner() else {
                    self.status_toast =
                        "Depth Pro 2 venv/script not found (.venv & scripts/depth_pro2_export.py)"
                            .to_string();
                    return Task::none();
                };
                self.depth_pro2_running = true;
                self.depth_error = None;
                self.depth_progress = 4.0;
                self.depth_stage = format!("Starting {}...", self.selected_depth_model);
                self.depth_started_at = Some(Instant::now());
                self.status_toast = format!("Running {} on GPU...", self.selected_depth_model);

                let scene_snapshot = Arc::clone(&self.scene);
                let job_id = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_millis())
                    .unwrap_or(0);
                let job_dir = scenes_dir().join(format!("dp2_{job_id}"));
                let progress_file = job_dir.join("progress.txt");
                let model_name = self.selected_depth_model.clone();
                let (sw, sh) = pr2_platform::primary_screen_size();
                let max_depth_dim = sw.max(sh).max(1920);
                self.depth_progress_file = Some(progress_file.clone());

                Task::perform(
                    async move {
                        let t0 = Instant::now();
                        let res = run_depth_pro2_job(
                            python,
                            script,
                            model_name,
                            max_depth_dim,
                            progress_file,
                            scene_snapshot,
                            job_dir,
                        )
                        .await;
                        let elapsed_secs = t0.elapsed().as_secs_f32();
                        match res {
                            Ok((scene, bg_paths, fg_paths)) => Message::DepthPro2Finished {
                                elapsed_secs,
                                bg_paths,
                                fg_paths,
                                result: Ok(scene),
                            },
                            Err(err) => Message::DepthPro2Finished {
                                elapsed_secs,
                                bg_paths: None,
                                fg_paths: None,
                                result: Err(format!("{err:#}")),
                            },
                        }
                    },
                    |msg| msg,
                )
            }
            Message::DepthPro2Finished {
                elapsed_secs,
                bg_paths,
                fg_paths,
                result,
            } => {
                self.depth_pro2_running = false;
                self.depth_started_at = None;
                self.depth_progress_file = None;
                self.depth_progress = 0.0;
                self.depth_stage.clear();
                self.depth_models = scan_models();
                match result {
                    Ok(scene) => {
                        let fov_msg = if let Some(fov) = scene.estimated_fov_deg {
                            self.params.fov_deg = fov;
                            self.push_live_params();
                            format!(" · FOV {fov:.1}°")
                        } else {
                            String::new()
                        };
                        self.scene = Arc::new(scene);
                        self.scene_version += 1;
                        self.rebuild_2d_handle();
                        self.bg_paths = bg_paths;
                        self.fg_paths = fg_paths;
                        self.depth_error = None;
                        self.status_toast = format!(
                            "{} complete in {elapsed_secs:.1}s{fov_msg}!",
                            self.selected_depth_model
                        );
                    }
                    Err(e) => {
                        self.depth_error = Some(e.clone());
                        self.status_toast = format!("Depth Pro 2 failed: {e}");
                    }
                }
                Task::none()
            }
            Message::SelectDepthModel(id) => {
                self.selected_depth_model = id.clone();
                self.status_toast = format!("Selected depth preset: {id}");
                Task::none()
            }
            Message::DownloadDepthModel(model_id) => {
                if self.downloading_model.is_some() || self.depth_pro2_running || self.inpaint_running {
                    return Task::none();
                }
                let Some((python, script)) = find_depth_pro2_runner() else {
                    self.status_toast =
                        "Depth Pro 2 venv/script not found (.venv & scripts/depth_pro2_export.py)"
                            .to_string();
                    return Task::none();
                };
                let pf = std::env::temp_dir().join(format!("pr2-dl-{model_id}.txt"));
                let _ = std::fs::remove_file(&pf);
                self.downloading_model = Some(model_id.clone());
                self.depth_progress = 5.0;
                self.depth_stage = format!("Downloading {model_id}...");
                self.depth_started_at = Some(Instant::now());
                self.depth_progress_file = Some(pf.clone());
                let model_ret = model_id.clone();
                Task::perform(
                    async move {
                        let out = tokio::process::Command::new(&python)
                            .env("PYTORCH_ENABLE_MPS_FALLBACK", "1")
                            .arg(&script)
                            .arg("--download-only")
                            .arg("--model")
                            .arg(&model_id)
                            .arg("--progress-file")
                            .arg(&pf)
                            .output()
                            .await;
                        match out {
                            Ok(o) if o.status.success() => Ok(()),
                            Ok(o) => {
                                let err = String::from_utf8_lossy(&o.stderr);
                                Err(err.lines().last().unwrap_or("Download failed").to_string())
                            }
                            Err(e) => Err(format!("{e}")),
                        }
                    },
                    move |result| Message::DownloadDepthModelDone {
                        model_id: model_ret,
                        result,
                    },
                )
            }
            Message::DownloadDepthModelDone { model_id, result } => {
                self.downloading_model = None;
                self.depth_started_at = None;
                self.depth_progress_file = None;
                self.depth_progress = 0.0;
                self.depth_stage.clear();
                self.depth_models = scan_models();
                match result {
                    Ok(()) => self.status_toast = format!("Downloaded {model_id}"),
                    Err(e) => self.status_toast = format!("Download failed: {e}"),
                }
                Task::none()
            }
            Message::DeleteDepthModel(path) => {
                match std::fs::remove_file(&path) {
                    Ok(()) => {
                        self.depth_models = scan_models();
                        self.status_toast = format!(
                            "Deleted {}",
                            path.file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default()
                        );
                    }
                    Err(e) => self.status_toast = format!("Delete failed: {e}"),
                }
                Task::none()
            }
            Message::CleanUnusedDepthModels => {
                let (deleted, freed) = clean_unused_models(&self.selected_depth_model);
                self.depth_models = scan_models();
                self.status_toast = if deleted == 0 {
                    "No unused Depth Pro 2 weights found".to_string()
                } else {
                    format!(
                        "Removed {deleted} unused weight file(s) — freed {}",
                        format_bytes(freed)
                    )
                };
                Task::none()
            }
            Message::RefreshDepthModels => {
                self.depth_models = scan_models();
                Task::none()
            }
            Message::OpenDepthCacheFolder => {
                open_folder(&torch_checkpoints_dir());
                Task::none()
            }
            Message::DismissDepthError => {
                self.depth_error = None;
                Task::none()
            }

            // --- AI Inpainting Models & Backfill ---
            Message::GenerateAiInfill => self.start_ai_inpaint_task(),
            Message::AiInfillFinished {
                model_id,
                elapsed_secs,
                result,
            } => {
                self.inpaint_running = false;
                self.depth_started_at = None;
                self.depth_progress_file = None;
                self.depth_progress = 0.0;
                self.depth_stage.clear();
                self.inpaint_models = scan_inpaint_models();
                match result {
                    Ok(layer) => {
                        let mut scene = (*self.scene).clone();
                        scene.ai_backfill = Some(AiBackfill {
                            layer,
                            model_id: model_id.clone(),
                        });
                        self.scene = Arc::new(scene);
                        self.scene_version += 1;
                        self.params.ai_infill = true;
                        self.push_live_params();
                        self.depth_error = None;
                        self.status_toast = format!(
                            "AI Inpaint ({model_id}) complete in {elapsed_secs:.1}s"
                        );
                    }
                    Err(e) => {
                        self.depth_error = Some(e.clone());
                        self.status_toast = format!("AI Inpaint failed: {e}");
                    }
                }
                Task::none()
            }
            Message::SelectInpaintModel(id) => {
                self.selected_inpaint_model = id.clone();
                self.status_toast = format!("Selected inpaint model: {id}");
                Task::none()
            }
            Message::DownloadInpaintModel(model_id) => {
                if self.downloading_model.is_some()
                    || self.depth_pro2_running
                    || self.inpaint_running
                {
                    return Task::none();
                }
                let Some((python, script)) = find_inpaint_runner() else {
                    self.status_toast =
                        "Inpaint runner not found (.venv & scripts/inpaint_backfill.py)"
                            .to_string();
                    return Task::none();
                };
                let pf = std::env::temp_dir().join(format!("pr2-inpaint-dl-{model_id}.txt"));
                let _ = std::fs::remove_file(&pf);
                self.downloading_model = Some(model_id.clone());
                self.depth_progress = 5.0;
                self.depth_stage = format!("Downloading {model_id}...");
                self.depth_started_at = Some(Instant::now());
                self.depth_progress_file = Some(pf.clone());
                let model_ret = model_id.clone();
                Task::perform(
                    async move {
                        let out = tokio::process::Command::new(&python)
                            .arg(&script)
                            .arg("--download-only")
                            .arg("--model")
                            .arg(&model_id)
                            .arg("--progress-file")
                            .arg(&pf)
                            .output()
                            .await;
                        match out {
                            Ok(o) if o.status.success() => Ok(()),
                            Ok(o) => {
                                let err = String::from_utf8_lossy(&o.stderr);
                                Err(err.lines().last().unwrap_or("Download failed").to_string())
                            }
                            Err(e) => Err(format!("{e}")),
                        }
                    },
                    move |result| Message::DownloadInpaintModelDone {
                        model_id: model_ret,
                        result,
                    },
                )
            }
            Message::DownloadInpaintModelDone { model_id, result } => {
                self.downloading_model = None;
                self.depth_started_at = None;
                self.depth_progress_file = None;
                self.depth_progress = 0.0;
                self.depth_stage.clear();
                self.inpaint_models = scan_inpaint_models();
                match result {
                    Ok(()) => self.status_toast = format!("Downloaded {model_id}"),
                    Err(e) => self.status_toast = format!("Download failed: {e}"),
                }
                Task::none()
            }
            Message::DeleteInpaintModel(path) => {
                match remove_inpaint_path(&path) {
                    Ok(()) => {
                        self.inpaint_models = scan_inpaint_models();
                        self.status_toast = format!(
                            "Deleted {}",
                            path.file_name()
                                .map(|n| n.to_string_lossy().into_owned())
                                .unwrap_or_default()
                        );
                    }
                    Err(e) => self.status_toast = format!("Delete failed: {e}"),
                }
                Task::none()
            }
            Message::CleanUnusedInpaintModels => {
                let (deleted, freed) = clean_unused_inpaint_models(&self.selected_inpaint_model);
                self.inpaint_models = scan_inpaint_models();
                self.status_toast = if deleted == 0 {
                    "No unused inpainting weights found".to_string()
                } else {
                    format!(
                        "Removed {deleted} unused inpaint weight file(s) — freed {}",
                        format_bytes(freed)
                    )
                };
                Task::none()
            }
            Message::RefreshInpaintModels => {
                self.inpaint_models = scan_inpaint_models();
                Task::none()
            }

            // --- Search, Autocomplete, Filters & Smart Albums ---
            Message::SetSearchQuery(q) => {
                if !self.current_host.capabilities().supports_search {
                    return Task::none();
                }
                self.search_query = q.clone();
                let last_word = q.split_whitespace().last().unwrap_or("").to_string();
                let clean = last_word.strip_prefix('-').unwrap_or(&last_word).to_string();
                if clean.len() < 2 || q.ends_with(' ') {
                    self.tag_suggestions.clear();
                    return Task::none();
                }
                match self.current_host.capabilities().tag_suggestions {
                    TagSuggestionMode::Remote => {
                        let source = self.current_host;
                        Task::perform(
                            async move { autocomplete_suggestions(source, &clean).await },
                            Message::SourceSuggestLoaded,
                        )
                    }
                    TagSuggestionMode::Cached => {
                        self.tag_suggestions =
                            self.storage.autocomplete_tags(self.current_host, &clean, 8);
                        Task::none()
                    }
                    TagSuggestionMode::None => {
                        self.tag_suggestions.clear();
                        Task::none()
                    }
                }
            }
            Message::ApplyTagSuggestion(tag) => {
                let mut parts: Vec<String> = self
                    .search_query
                    .split_whitespace()
                    .map(|s| s.to_string())
                    .collect();
                if let Some(last) = parts.last_mut() {
                    let prefix = if last.starts_with('-') { "-" } else { "" };
                    *last = format!("{prefix}{tag}");
                } else {
                    parts.push(tag);
                }
                self.search_query = format!("{} ", parts.join(" "));
                self.tag_suggestions.clear();
                Task::none()
            }
            Message::ApplySearchHistory(host, query) => {
                if !host.capabilities().supports_search {
                    return Task::none();
                }
                self.current_host = host;
                self.nav = NavPage::Board(host);
                self.search_query = query;
                self.show_search_history = false;
                self.tag_suggestions.clear();
                self.posts.clear();
                self.fetch_source_task(host, 1, false)
            }
            Message::SetSourceQueryPreset(query) => {
                self.search_query = query;
                self.tag_suggestions.clear();
                self.show_search_history = false;
                self.posts.clear();
                let host = self.current_host;
                self.fetch_source_task(host, 1, false)
            }
            Message::DeleteSearchHistory(id) => {
                self.storage.delete_search_history(id);
                self.search_history = self.storage.list_search_history(24);
                Task::none()
            }
            Message::ClearSearchHistory => {
                self.storage.clear_search_history();
                self.search_history.clear();
                Task::none()
            }
            Message::SearchSubmitted => {
                let host = match self.nav {
                    NavPage::Board(h) => h,
                    _ => self.current_host,
                };
                if !host.capabilities().supports_search {
                    return Task::none();
                }
                self.storage.record_search(host, &self.search_query);
                self.search_history = self.storage.list_search_history(24);
                self.tag_suggestions.clear();
                self.show_search_history = false;
                self.posts.clear();
                self.fetch_source_task(host, 1, false)
            }
            Message::LoadMore => {
                let host = self.current_host;
                let next_page = self.current_page + 1;
                self.fetch_source_task(host, next_page, true)
            }
            Message::SetGridZoom(z) => {
                self.grid_zoom = z.clamp(3.0, 7.0);
                Task::none()
            }
            Message::SetGridFill(fill) => {
                self.grid_fill = fill;
                Task::none()
            }
            Message::SetAspectFilter(aspect) => {
                self.filter.aspect = aspect;
                self.refetch_if_board()
            }
            Message::SetMinRes(min_res) => {
                self.filter.min_res = min_res;
                self.refetch_if_board()
            }
            Message::SetSortOrder(sort) => {
                self.filter.sort = sort;
                self.refetch_if_board()
            }
            Message::ToggleCleanWallpaper => {
                self.filter.clean_wallpaper = !self.filter.clean_wallpaper;
                self.refetch_if_board()
            }
            Message::CycleRatingMode => {
                if !self.filter.allow_questionable && !self.filter.allow_explicit {
                    self.filter.allow_questionable = true;
                } else if self.filter.allow_questionable && !self.filter.allow_explicit {
                    self.filter.allow_explicit = true;
                } else {
                    self.filter.allow_questionable = false;
                    self.filter.allow_explicit = false;
                }
                self.refetch_if_board()
            }
            Message::PinSmartAlbum => {
                let base_name = if self.search_query.trim().is_empty() {
                    format!(
                        "{} {}",
                        self.current_host.label(),
                        self.filter.sort.label()
                    )
                } else {
                    self.search_query.trim().to_string()
                };
                let _ = self.storage.create_smart_album(
                    &base_name,
                    self.current_host,
                    &self.search_query,
                    &self.filter,
                );
                self.smart_albums = self.storage.list_smart_albums();
                self.status_toast = format!("Pinned Smart Album: {base_name}");
                Task::none()
            }
            Message::OpenSmartAlbum(album) => {
                self.current_host = album.host;
                self.nav = NavPage::Board(album.host);
                self.search_query = album.query;
                self.filter = album.filter;
                self.posts.clear();
                self.fetch_source_task(album.host, 1, false)
            }
            Message::DeleteSmartAlbum(id) => {
                self.storage.delete_smart_album(id);
                self.smart_albums = self.storage.list_smart_albums();
                Task::none()
            }
            Message::PostsLoaded {
                host,
                page,
                append,
                result,
            } => {
                self.loading_posts = false;
                if host != self.current_host {
                    return Task::none();
                }
                match result {
                    Ok(new_posts) => {
                        let thumb_task = self.spawn_thumb_tasks(&new_posts);
                        if append {
                            self.posts.extend(new_posts);
                        } else {
                            self.posts = new_posts;
                        }
                        self.current_page = page;
                        thumb_task
                    }
                    Err(e) => {
                        self.source_error = Some(e);
                        Task::none()
                    }
                }
            }
            Message::ThumbLoaded { key, bytes } => {
                self.inflight_thumbs.remove(&key);
                if let Some(data) = bytes {
                    self.thumbs.insert(key, img::Handle::from_bytes(data));
                }
                Task::none()
            }
            Message::TagSummaryLoaded { host, tags } => {
                if !tags.is_empty() {
                    let _ = self.storage.replace_tags(host, &tags);
                }
                Task::none()
            }
            Message::SourceSuggestLoaded(items) => {
                self.tag_suggestions = items
                    .into_iter()
                    .map(|(name, tag_type)| TagSuggestion { name, tag_type })
                    .collect();
                Task::none()
            }

            // --- Browse History ---
            Message::TogglePauseHistory => {
                self.history_paused = !self.history_paused;
                Task::none()
            }
            Message::ClearBrowseHistory => {
                self.storage.clear_browse_history();
                self.browse_history.clear();
                Task::none()
            }

            // --- Wallpaper History ---
            Message::RestoreWallpaper(item, apply_desktop) => {
                let mut layers = Vec::new();
                if let (Some(c), Some(d)) = (&item.bg_color, &item.bg_depth) {
                    if let Ok(l) = load_layer_pair("Background", c, d, DepthEncoding::Auto, false) {
                        layers.push(l);
                    }
                }
                if let (Some(c), Some(d)) = (&item.fg_color, &item.fg_depth) {
                    let is_fg = !layers.is_empty();
                    if let Ok(l) = load_layer_pair("Foreground", c, d, DepthEncoding::Auto, is_fg) {
                        layers.push(l);
                    }
                }
                if layers.is_empty() {
                    self.status_toast = "Saved wallpaper files no longer exist on disk".into();
                    return Task::none();
                }
                let ai_backfill = match (&item.ai_color, &item.ai_depth) {
                    (Some(c), Some(d)) => load_layer_pair(
                        "AI Backfill",
                        c,
                        d,
                        DepthEncoding::KantaiRg16,
                        false,
                    )
                    .ok()
                    .map(|layer| AiBackfill {
                        layer,
                        model_id: self.selected_inpaint_model.clone(),
                    }),
                    _ => None,
                };
                self.scene = Arc::new(SceneAsset {
                    name: item.title.clone(),
                    layers,
                    estimated_fov_deg: None,
                    ai_backfill,
                });
                self.scene_version += 1;
                self.rebuild_2d_handle();
                self.bg_paths = item.bg_color.zip(item.bg_depth);
                self.fg_paths = item.fg_color.zip(item.fg_depth);
                self.depth_error = None;
                self.params = item.params;
                self.target_focus = item.params.focus;
                if apply_desktop {
                    return self.apply_current_scene_to_desktop();
                } else {
                    self.nav = NavPage::Studio;
                    self.status_toast = format!("Restored '{}' to Studio", item.title);
                }
                Task::none()
            }
            Message::UndoPreviousWallpaper => {
                if self.wallpaper_history.len() >= 2 {
                    let prev = self.wallpaper_history[1].clone();
                    return self.update(Message::RestoreWallpaper(prev, true));
                } else {
                    self.status_toast = "No previous wallpaper to undo to".into();
                }
                Task::none()
            }
            Message::DeleteWallpaperHistory(id) => {
                self.storage.delete_wallpaper_history(id);
                self.wp_thumbs.remove(&id);
                self.wallpaper_history = self.storage.list_wallpaper_history(60);
                Task::none()
            }
            Message::ClearWallpaperHistory => {
                self.storage.clear_wallpaper_history();
                self.wp_thumbs.clear();
                self.wallpaper_history.clear();
                Task::none()
            }

            // --- Lightbox Detail ---
            Message::OpenDetail(post) => {
                if !self.history_paused {
                    self.storage.record_browse(&post);
                    self.browse_history = self.storage.list_browse_history(120);
                }
                let key = post.cache_key();
                self.selected_post = Some(post.clone());
                self.selected_studio_url = Some(post.best_studio_url().to_string());
                if self.full_images.contains_key(&key) {
                    self.loading_full = false;
                    return Task::none();
                }
                let url = post.best_view_url().to_string();
                let host = post.host;
                self.loading_full = true;
                Task::perform(
                    async move { download_image_bytes(&url, host).await.ok() },
                    move |bytes| Message::FullImageLoaded {
                        key: key.clone(),
                        bytes,
                    },
                )
            }
            Message::CloseDetail => {
                self.selected_post = None;
                self.selected_studio_url = None;
                Task::none()
            }
            Message::StepDetail(delta) => {
                let list = self.active_detail_list();
                if let Some(cur) = &self.selected_post {
                    if let Some(idx) = list.iter().position(|p| p.id == cur.id && p.host == cur.host)
                    {
                        let next_idx =
                            (idx as i32 + delta).clamp(0, list.len() as i32 - 1) as usize;
                        if next_idx != idx {
                            let next_post = list[next_idx].clone();
                            return self.update(Message::OpenDetail(next_post));
                        }
                    }
                }
                Task::none()
            }
            Message::FullImageLoaded { key, bytes } => {
                self.loading_full = false;
                if let Some(data) = bytes {
                    self.full_images
                        .insert(key.clone(), img::Handle::from_bytes(data.clone()));
                    self.full_raw_bytes.insert(key, data);
                }
                Task::none()
            }
            Message::ToggleFavorite(post) => {
                self.storage.toggle_favorite(&post);
                self.reload_history_lists();
                Task::none()
            }
            Message::SaveOriginal(post) => {
                let url = post.best_download_url().to_string();
                let ext = url
                    .rsplit('.')
                    .next()
                    .and_then(|e| e.split('?').next())
                    .filter(|e| e.len() <= 4)
                    .unwrap_or("png");
                let Some(dest) = rfd::FileDialog::new()
                    .set_file_name(format!("{}_{}.{}", post.host.slug(), post.id, ext))
                    .save_file()
                else {
                    return Task::none();
                };
                let host = post.host;
                Task::perform(
                    async move {
                        let bytes = download_image_bytes(&url, host)
                            .await
                            .map_err(|e| format!("{e:#}"))?;
                        std::fs::write(&dest, bytes).map_err(|e| format!("{e}"))?;
                        Ok(dest.to_string_lossy().into_owned())
                    },
                    Message::SaveOriginalDone,
                )
            }
            Message::SaveOriginalDone(res) => {
                match res {
                    Ok(p) => self.status_toast = format!("Saved original to {p}"),
                    Err(e) => self.status_toast = format!("Save failed: {e}"),
                }
                Task::none()
            }
            Message::SearchByTag(tag) => {
                self.search_query = tag.clone();
                self.selected_post = None;
                let host = self.current_host;
                self.storage.record_search(host, &tag);
                self.search_history = self.storage.list_search_history(24);
                self.nav = NavPage::Board(host);
                self.posts.clear();
                self.fetch_source_task(host, 1, false)
            }
            Message::SelectStudioVariant(url) => {
                self.selected_studio_url = Some(url);
                Task::none()
            }
            Message::OpenPostInStudio(post) => {
                if self.loading_studio_post {
                    return Task::none();
                }
                let key = post.cache_key();
                let title = if post.title.trim().is_empty() {
                    format!("{} #{}", post.host.label(), post.id)
                } else {
                    format!("{} · {}", post.host.label(), post.title)
                };
                let studio_url = self
                    .selected_studio_url
                    .clone()
                    .filter(|u| !u.is_empty())
                    .unwrap_or_else(|| post.best_studio_url().to_string());
                let view_url = post.best_view_url().to_string();
                let cached = (studio_url == view_url)
                    .then(|| self.full_raw_bytes.get(&key).cloned())
                    .flatten();
                let host = post.host;
                self.loading_studio_post = true;
                self.status_toast = format!("Downloading full resolution for {title}...");
                let title_ret = title.clone();
                Task::perform(
                    async move {
                        let bytes = match cached {
                            Some(b) => b,
                            None => download_image_bytes(&studio_url, host)
                                .await
                                .map_err(|e| format!("{e:#}"))?,
                        };
                        let mut decoded = image::load_from_memory(&bytes)
                            .map_err(|e| format!("Decode failed: {e}"))?;
                        if decoded.width() > 8192 || decoded.height() > 8192 {
                            decoded = decoded.resize(
                                8192,
                                8192,
                                image::imageops::FilterType::Lanczos3,
                            );
                        }
                        let img = decoded.to_rgba8();
                        let (w, h) = img.dimensions();
                        let raw = img.into_raw();
                        Ok(SceneAsset {
                            name: title,
                            layers: vec![LayerAsset::from_flat_image(
                                "Booru Artwork",
                                w,
                                h,
                                raw,
                            )],
                            estimated_fov_deg: None,
                            ai_backfill: None,
                        })
                    },
                    move |result| Message::StudioImageReady {
                        title: title_ret,
                        result,
                    },
                )
            }
            Message::StudioImageReady { title, result } => {
                self.loading_studio_post = false;
                match result {
                    Ok(scene) => {
                        let (w, h) = scene
                            .layers
                            .first()
                            .map(|l| (l.width, l.height))
                            .unwrap_or((0, 0));
                        self.scene = Arc::new(scene);
                        self.scene_version += 1;
                        self.rebuild_2d_handle();
                        self.bg_paths = None;
                        self.fg_paths = None;
                        self.depth_error = None;
                        self.nav = NavPage::Studio;
                        self.selected_post = None;
                        self.selected_studio_url = None;
                        self.status_toast = format!(
                            "Opened {title} ({w}×{h}) — click Depth Pro 2 for real 3D depth"
                        );
                    }
                    Err(e) => self.status_toast = format!("Failed to open in Studio: {e}"),
                }
                Task::none()
            }
        }
    }

    fn refetch_if_board(&mut self) -> Task<Message> {
        if matches!(self.nav, NavPage::Board(_)) {
            let host = self.current_host;
            self.posts.clear();
            self.fetch_source_task(host, 1, false)
        } else {
            Task::none()
        }
    }

    fn active_detail_list(&self) -> Vec<ImagePost> {
        match self.nav {
            NavPage::Favorites => self.favorites.clone(),
            NavPage::BrowseHistory => self.browse_history.iter().map(|i| i.post.clone()).collect(),
            _ => self.posts.clone(),
        }
    }

    fn push_live_params(&self) {
        let _ = send_ipc_command(&DaemonCommand::UpdateParams {
            params: self.params,
        });
    }

    fn spawn_daemon(
        &self,
        init_bg: Option<(PathBuf, PathBuf)>,
        init_fg: Option<(PathBuf, PathBuf)>,
    ) -> anyhow::Result<()> {
        let exe = std::env::current_exe()?;
        let daemon = exe
            .parent()
            .map(|p| {
                #[cfg(windows)]
                {
                    p.join("pr2-daemon.exe")
                }
                #[cfg(not(windows))]
                {
                    p.join("pr2-daemon")
                }
            })
            .unwrap_or_else(|| PathBuf::from("pr2-daemon"));

        let bg = init_bg.as_ref().or(self.bg_paths.as_ref());
        let fg = init_fg.as_ref().or(self.fg_paths.as_ref());
        let mut cmd = Command::new(daemon);
        cmd.args([
            "--tech",
            self.params.tech.as_cli(),
            "--proj",
            self.params.projection.as_cli(),
            "--infill",
            self.params.infill.as_cli(),
            "--fps",
            &self.params.target_fps.to_string(),
            "--strength",
            &format!("{:.4}", self.params.strength),
            "--breathing",
            &format!("{:.3}", self.params.breathing),
        ]);
        if self.params.ss_dof {
            cmd.arg("--ss-dof");
        }
        if let Some((c, d)) = bg {
            cmd.arg("--bg-color").arg(c).arg("--bg-depth").arg(d);
        }
        if let Some((c, d)) = fg {
            cmd.arg("--fg-color").arg(c).arg("--fg-depth").arg(d);
        }
        cmd.spawn()?;
        Ok(())
    }

    fn start_local_import(&mut self, paths: Vec<PathBuf>) -> Task<Message> {
        let mut clean = Vec::with_capacity(paths.len().min(MAX_LOCAL_IMPORTS));
        for p in paths {
            if is_supported_local_image(&p) && !clean.contains(&p) {
                clean.push(p);
                if clean.len() >= MAX_LOCAL_IMPORTS {
                    break;
                }
            }
        }
        if clean.is_empty() {
            self.status_toast =
                "No supported images found (PNG, JPG, WebP, BMP, GIF, TIFF, ICO, TGA)".to_string();
            return Task::none();
        }

        self.local_import_token = self.local_import_token.wrapping_add(1);
        let token = self.local_import_token;
        self.importing_local = true;
        self.status_toast = format!("Importing {} image(s)...", clean.len());

        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || build_local_import_batch(&clean))
                    .await
                    .unwrap_or_else(|e| {
                        (Vec::new(), 0, Err(format!("Import task panicked: {e}")))
                    })
            },
            move |(items, selected, result)| Message::LocalImportsLoaded {
                token,
                items,
                selected,
                result,
            },
        )
    }

    fn load_local_import_at(&mut self, index: usize) -> Task<Message> {
        if index >= self.local_imports.len() {
            return Task::none();
        }
        self.local_import_index = index;
        self.importing_local = true;
        self.local_import_token = self.local_import_token.wrapping_add(1);
        let token = self.local_import_token;
        let path = self.local_imports[index].path.clone();
        self.status_toast = format!(
            "Loading {}...",
            path.file_name()
                .map(|n| n.to_string_lossy())
                .unwrap_or_default()
        );
        Task::perform(
            async move {
                tokio::task::spawn_blocking(move || decode_local_image_scene(&path))
                    .await
                    .unwrap_or_else(|e| Err(format!("Decode task failed: {e}")))
            },
            move |result| Message::LocalImportSelectedLoaded {
                token,
                index,
                result,
            },
        )
    }

    fn apply_local_scene(&mut self, scene: SceneAsset) -> (String, u32, u32) {
        let title = scene.name.clone();
        let (w, h) = scene
            .layers
            .first()
            .map(|l| (l.width, l.height))
            .unwrap_or((0, 0));
        self.scene = Arc::new(scene);
        self.scene_version += 1;
        self.rebuild_2d_handle();
        self.bg_paths = None;
        self.fg_paths = None;
        self.depth_error = None;
        self.nav = NavPage::Studio;
        self.selected_post = None;
        self.selected_studio_url = None;
        self.camera = ParallaxCamera::default();
        self.free_cam = FreeCamera::default();
        self.target_focus = self.params.focus;
        (title, w, h)
    }

    fn subscription(&self) -> Subscription<Message> {
        let frames_active = self.nav == NavPage::Studio
            && self.params.camera_mode != CameraMode::Original2D
            && ((self.params.camera_mode == CameraMode::Free3D && !self.held_keys.is_empty())
                || self.params.breathing > 0.001
                || !self.camera.is_settled(self.params.breathing)
                || (self.target_focus - self.params.focus).abs() > 1e-4);

        // Only forward raw CursorMoved events as iced Messages when dragging in
        // Free3D or when Wallpaper mode is idle (so the first move wakes frames()).
        // While Wallpaper mode is animating, Tick consumes LATEST_CURSOR once per VSync.
        let want_cursor = (self.nav == NavPage::Studio
            && self.params.camera_mode == CameraMode::Free3D
            && self.drag_button.is_some())
            || (self.nav == NavPage::Studio
                && self.params.camera_mode == CameraMode::Wallpaper
                && !frames_active);
        WANT_CURSOR_MSG.store(want_cursor, Ordering::Relaxed);

        let events = iced::event::listen_with(|event, status, _id| {
            if status == iced::event::Status::Captured {
                return None;
            }
            match event {
                iced::Event::Mouse(iced::mouse::Event::CursorMoved { position }) => {
                    store_latest_cursor(position);
                    if WANT_CURSOR_MSG.load(Ordering::Relaxed) {
                        Some(Message::CursorMoved(position))
                    } else {
                        None
                    }
                }
                iced::Event::Mouse(iced::mouse::Event::ButtonPressed(btn)) => {
                    Some(Message::MousePressed(btn))
                }
                iced::Event::Mouse(iced::mouse::Event::ButtonReleased(btn)) => {
                    Some(Message::MouseReleased(btn))
                }
                iced::Event::Mouse(iced::mouse::Event::WheelScrolled { delta }) => {
                    Some(Message::MouseScrolled(delta))
                }
                iced::Event::Keyboard(iced::keyboard::Event::ModifiersChanged(mods)) => {
                    Some(Message::ModifiersChanged(mods))
                }
                iced::Event::Keyboard(iced::keyboard::Event::KeyReleased { key, .. }) => {
                    Some(Message::KeyReleased(key))
                }
                iced::Event::Window(iced::window::Event::Resized(size)) => {
                    Some(Message::WindowResized(size.width, size.height))
                }
                iced::Event::Keyboard(iced::keyboard::Event::KeyPressed { key, .. }) => {
                    Some(Message::KeyPressed(key))
                }
                _ => None,
            }
        });
        let tick = if self.depth_pro2_running || self.inpaint_running || self.downloading_model.is_some() {
            iced::time::every(Duration::from_millis(80)).map(Message::Tick)
        } else if frames_active {
            // Lock redraws directly to macOS DisplayLink / Metal VSync.
            iced::window::frames().map(Message::Tick)
        } else {
            Subscription::none()
        };
        Subscription::batch([events, tick])
    }

    // --- macOS Photos v12 View Hierarchy ---

    fn view(&self) -> Element<'_, Message> {
        let content: Element<'_, Message> = if let Some(post) = self.selected_post.clone() {
            self.view_lightbox(post)
        } else {
            match self.nav {
                NavPage::Studio => self.view_studio(),
                NavPage::Favorites => self.view_grid(true),
                NavPage::BrowseHistory => self.view_browse_history(),
                NavPage::WallpaperHistory => self.view_wallpaper_history(),
                NavPage::Board(_) => self.view_grid(false),
                NavPage::Settings => self.view_settings(),
            }
        };

        if self.sidebar_open && self.selected_post.is_none() && self.hud_visible {
            stack![
                content,
                row![
                    container(self.view_sidebar())
                        .padding(Padding::from([12, 12]))
                        .width(Length::Fixed(236.0))
                        .height(Length::Fill),
                    Space::new().width(Length::Fill),
                ]
            ]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
        } else {
            content
        }
    }

    fn view_sidebar(&self) -> Element<'_, Message> {
        let is_daemon_on = self.daemon_status.is_some();
        let dot_color = if is_daemon_on {
            theme::STATUS_GREEN
        } else {
            theme::TEXT_MUTED
        };
        let status_label = match &self.daemon_status {
            Some(st) => format!("Active · {}", st.tech.short_label()),
            None => "Daemon Idle".to_string(),
        };

        let mut nav_col = column![
            row![
                text("pr²").size(19).color(Color::WHITE),
                Space::new().width(Length::Fill),
                text("MIT").size(10).color(theme::TEXT_MUTED),
            ]
            .align_y(Alignment::Center)
            .padding(Padding::from([4, 6])),
            Space::new().height(8),
            text("LIBRARY").size(10).color(theme::TEXT_MUTED),
            sidebar_row(
                "3D Studio",
                Some(icons::SidebarIcon::Studio),
                self.nav == NavPage::Studio,
                NavPage::Studio,
            ),
            sidebar_row(
                format!("Favorites ({})", self.favorites.len()),
                Some(icons::SidebarIcon::Favorites),
                self.nav == NavPage::Favorites,
                NavPage::Favorites,
            ),
            sidebar_row(
                format!("Recently Viewed ({})", self.browse_history.len()),
                Some(icons::SidebarIcon::RecentlyViewed),
                self.nav == NavPage::BrowseHistory,
                NavPage::BrowseHistory,
            ),
            sidebar_row(
                format!("Wallpaper History ({})", self.wallpaper_history.len()),
                Some(icons::SidebarIcon::WallpaperHistory),
                self.nav == NavPage::WallpaperHistory,
                NavPage::WallpaperHistory,
            ),
        ]
        .spacing(3);

        if !self.smart_albums.is_empty() {
            nav_col = nav_col
                .push(Space::new().height(10))
                .push(text("SMART ALBUMS").size(10).color(theme::TEXT_MUTED));
            for album in &self.smart_albums {
                nav_col = nav_col.push(
                    row![
                        button(
                            row![
                                icons::sidebar_icon(icons::SidebarIcon::SmartAlbum, false),
                                text(album.name.clone()).size(12),
                            ]
                            .spacing(8)
                            .align_y(Alignment::Center),
                        )
                        .on_press(Message::OpenSmartAlbum(album.clone()))
                        .padding([6, 8])
                        .width(Length::Fill)
                        .style(theme::sidebar_item(false)),
                        button(text("×").size(11))
                            .on_press(Message::DeleteSmartAlbum(album.id))
                            .padding([5, 6])
                            .style(theme::segment_button(false)),
                    ]
                    .spacing(2)
                    .align_y(Alignment::Center),
                );
            }
        }

        nav_col = nav_col
            .push(Space::new().height(10))
            .push(text("DISCOVER").size(10).color(theme::TEXT_MUTED));
        for source in ImageSource::ALL {
            nav_col = nav_col.push(sidebar_row(
                source.label(),
                None,
                self.nav == NavPage::Board(source),
                NavPage::Board(source),
            ));
        }
        nav_col = nav_col
            .push(Space::new().height(10))
            .push(text("SYSTEM").size(10).color(theme::TEXT_MUTED))
            .push(sidebar_row(
                "Model Settings",
                Some(icons::SidebarIcon::Settings),
                self.nav == NavPage::Settings,
                NavPage::Settings,
            ));

        let body = column![
            scrollable(nav_col).height(Length::Fill),
            container(
                column![
                    row![
                        container(Space::new().width(7).height(7)).style(move |_| {
                            container::Style {
                                background: Some(iced::Background::Color(dot_color)),
                                border: iced::Border {
                                    radius: 999.0.into(),
                                    ..Default::default()
                                },
                                ..Default::default()
                            }
                        }),
                        text(status_label).size(11).color(theme::TEXT_PRIMARY),
                    ]
                    .spacing(7)
                    .align_y(Alignment::Center),
                    text(if is_daemon_on {
                        "Desktop wallpaper running"
                    } else {
                        "0 MB background RAM"
                    })
                    .size(10)
                    .color(theme::TEXT_MUTED),
                    row![
                        button(text(if is_daemon_on { "Update" } else { "Start" }).size(11))
                            .on_press(Message::ApplyToDesktop)
                            .padding([4, 10])
                            .style(theme::glass_button),
                        button(text("Stop").size(11))
                            .on_press(Message::StopDaemon)
                            .padding([4, 10])
                            .style(theme::glass_button),
                    ]
                    .spacing(6),
                ]
                .spacing(6)
                .padding(10)
            )
            .width(Length::Fill)
            .style(theme::inset_card),
        ]
        .spacing(8)
        .padding(12)
        .height(Length::Fill);

        container(body)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(theme::glass_panel)
            .into()
    }

    fn view_studio(&self) -> Element<'_, Message> {
        let canvas_content: Element<'_, Message> =
            if self.params.camera_mode == CameraMode::Original2D {
                if let Some(ref handle) = self.studio_2d_handle {
                    img(handle.clone())
                        .width(Length::Fill)
                        .height(Length::Fill)
                        .content_fit(ContentFit::Contain)
                        .into()
                } else {
                    Space::new().width(Length::Fill).height(Length::Fill).into()
                }
            } else {
                shader(PreviewProgram {
                    scene: Arc::clone(&self.scene),
                    scene_version: self.scene_version,
                    params: self.params,
                    offset: self.camera.offset(self.params.breathing),
                    free_cam: self.free_cam,
                    frame_counter: Arc::clone(&self.gpu_frame_counter),
                })
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
            };
        let canvas = container(canvas_content)
            .width(Length::Fill)
            .height(Length::Fill)
            .align_x(Alignment::Center)
            .align_y(Alignment::Center)
            .style(theme::studio_backdrop);

        if !self.hud_visible {
            return stack![
                canvas,
                column![
                    row![
                        Space::new().width(Length::Fill),
                        container(
                            button(text("Show HUD (Esc)").size(11))
                                .on_press(Message::ToggleHud)
                                .padding([5, 12])
                                .style(theme::segment_button(false))
                        )
                        .padding(4)
                        .style(theme::glass_capsule),
                    ]
                    .padding(14),
                    Space::new().height(Length::Fill),
                ]
            ]
            .width(Length::Fill)
            .height(Length::Fill)
            .into();
        }

        let left_pad = if self.sidebar_open { 248.0 } else { 14.0 };
        let tech_capsule = container(
            row![
                tip_pill("Mesh+GS", self.params.tech == SplatTech::MeshHybrid, Message::SetTech(SplatTech::MeshHybrid), SplatTech::MeshHybrid.description()),
                tip_pill("EWA", self.params.tech == SplatTech::Ewa3dgs, Message::SetTech(SplatTech::Ewa3dgs), SplatTech::Ewa3dgs.description()),
                tip_pill("2DGS", self.params.tech == SplatTech::Surfel2dgs, Message::SetTech(SplatTech::Surfel2dgs), SplatTech::Surfel2dgs.description()),
            ]
            .spacing(2),
        )
        .padding(4)
        .style(theme::glass_capsule);

        let fx_capsule = container(
            row![
                tip_pill("SS DoF", self.params.ss_dof, Message::ToggleSsDof, "Screen-Space Depth of Field using the hardware depth buffer. Smooth, halo-free bokeh around the Focus Plane."),
            ]
            .spacing(2),
        )
        .padding(4)
        .style(theme::glass_capsule);

        let proj_capsule = container(
            row![
                seg_pill("Persp", self.params.projection == ProjectionMode::Perspective, Message::SetProjection(ProjectionMode::Perspective)),
                seg_pill("Ortho", self.params.projection == ProjectionMode::Orthographic, Message::SetProjection(ProjectionMode::Orthographic)),
            ]
            .spacing(2),
        )
        .padding(4)
        .style(theme::glass_capsule);

        let cam_capsule = container(
            row![
                seg_pill("2D", self.params.camera_mode == CameraMode::Original2D, Message::SetCameraMode(CameraMode::Original2D)),
                seg_pill("3D", self.params.camera_mode == CameraMode::Wallpaper, Message::SetCameraMode(CameraMode::Wallpaper)),
                seg_pill("Free", self.params.camera_mode == CameraMode::Free3D, Message::SetCameraMode(CameraMode::Free3D)),
            ]
            .spacing(2),
        )
        .padding(4)
        .style(theme::glass_capsule);

        let top_bar = row![
            Space::new().width(Length::Fixed(left_pad)),
            container(
                row![
                    button(text(if self.sidebar_open { "◧" } else { "☰" }).size(13))
                        .on_press(Message::ToggleSidebar)
                        .padding([4, 9])
                        .style(theme::segment_button(false)),
                    column![
                        text(&self.scene.name).size(12).color(Color::WHITE),
                        text(if self.scene.has_real_depth() {
                            format!("{} layer · Depth Pro 2", self.scene.layers.len())
                        } else {
                            "2D Flat (no depth)".to_string()
                        })
                        .size(10)
                        .color(theme::TEXT_SECONDARY),
                    ]
                    .spacing(0),
                ]
                .spacing(8)
                .align_y(Alignment::Center)
                .padding([4, 12])
            )
            .style(theme::glass_capsule),
            Space::new().width(Length::Fill),
            tech_capsule,
            fx_capsule,
            proj_capsule,
            cam_capsule,
            Space::new().width(Length::Fill),
            container(
                row![
                    button(text(self.params.display_mode.label()).size(11))
                        .on_press(Message::CycleDisplayMode)
                        .padding([5, 11])
                        .style(theme::segment_button(
                            self.params.display_mode != DisplayMode::Color
                        )),
                    button(text("Adjust").size(11))
                        .on_press(Message::ToggleInspector)
                        .padding([5, 11])
                        .style(theme::segment_button(self.inspector_open)),
                    button(text("Hide").size(11))
                        .on_press(Message::ToggleHud)
                        .padding([5, 10])
                        .style(theme::segment_button(false)),
                ]
                .spacing(2)
            )
            .padding(4)
            .style(theme::glass_capsule),
            button(text("Set Wallpaper").size(12))
                .on_press(Message::ApplyToDesktop)
                .padding([7, 14])
                .style(theme::accent_button),
        ]
        .spacing(6)
        .align_y(Alignment::Center)
        .padding(Padding::from([12, 14]));

        let mut overlay = column![top_bar];
        if self.inspector_open {
            overlay = overlay.push(
                row![
                    Space::new().width(Length::Fill),
                    container(self.view_inspector())
                        .padding(Padding::new(0.0).right(14).bottom(14))
                        .width(Length::Fixed(300.0))
                        .height(Length::Fill),
                ]
                .height(Length::Fill),
            );
        } else {
            overlay = overlay.push(Space::new().height(Length::Fill));
        }

        if self.depth_pro2_running || self.inpaint_running {
            const SPIN: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
            let spin = SPIN[self.spinner_frame % SPIN.len()];
            let elapsed = self
                .depth_started_at
                .map(|t| t.elapsed().as_secs_f32())
                .unwrap_or(0.0);
            let progress_hud = container(
                column![
                    row![
                        text(format!("{spin}  {}", self.depth_stage)).size(12).color(Color::WHITE),
                        Space::new().width(Length::Fill),
                        text(format!("{:.0}% · {:.1}s", self.depth_progress, elapsed))
                            .size(11)
                            .color(theme::TEXT_SECONDARY),
                    ]
                    .align_y(Alignment::Center),
                    progress_bar(0.0..=100.0, self.depth_progress)
                        .length(Length::Fill)
                        .girth(Length::Fixed(5.0))
                        .style(theme::apple_progress_bar),
                ]
                .spacing(6)
                .padding([10, 16]),
            )
            .width(Length::Fixed(390.0))
            .style(theme::glass_panel);

            overlay = overlay.push(
                container(progress_hud)
                    .width(Length::Fill)
                    .align_x(Alignment::Center)
                    .padding(Padding::new(0.0).bottom(22)),
            );
        }

        if let Some(ref err) = self.depth_error {
            if !self.depth_pro2_running && !self.inpaint_running {
                overlay = overlay.push(
                    container(
                        container(
                            row![
                                text(err.clone())
                                    .size(11.5)
                                    .color(Color::from_rgb(1.0, 0.62, 0.62)),
                                button(text("Model Settings").size(11))
                                    .on_press(Message::Navigate(NavPage::Settings))
                                    .padding([5, 11])
                                    .style(theme::accent_button),
                                button(text("Dismiss").size(11))
                                    .on_press(Message::DismissDepthError)
                                    .padding([5, 10])
                                    .style(theme::segment_button(false)),
                            ]
                            .spacing(10)
                            .align_y(Alignment::Center)
                            .padding([9, 14]),
                        )
                        .max_width(780)
                        .style(theme::glass_panel),
                    )
                    .width(Length::Fill)
                    .align_x(Alignment::Center)
                    .padding(Padding::new(0.0).bottom(12)),
                );
            }
        }

        if !self.scene.has_real_depth() && !self.depth_pro2_running {
            overlay = overlay.push(
                container(
                    container(
                        row![
                            text("2D Flat Image — No fake depth used.").size(12).color(Color::WHITE),
                            button(text("Generate Depth Pro 2").size(11))
                                .on_press(Message::GenerateDepthPro2)
                                .padding([5, 11])
                                .style(theme::accent_button),
                        ]
                        .spacing(10)
                        .align_y(Alignment::Center)
                        .padding([8, 14]),
                    )
                    .style(theme::glass_capsule),
                )
                .width(Length::Fill)
                .align_x(Alignment::Center)
                .padding(Padding::new(0.0).bottom(18)),
            );
        } else if self.params.camera_mode == CameraMode::Free3D && !self.depth_pro2_running {
            overlay = overlay.push(
                container(
                    container(
                        row![
                            text("Free 3D · Drag: Orbit · Right/Shift+Drag: Pan · Scroll: Zoom · WASD/QE: Fly")
                                .size(11)
                                .color(theme::TEXT_SECONDARY),
                            button(text("Reset Cam (R)").size(10))
                                .on_press(Message::ResetFreeCamera)
                                .padding([3, 9])
                                .style(theme::segment_button(false)),
                        ]
                        .spacing(10)
                        .align_y(Alignment::Center)
                        .padding([6, 14]),
                    )
                    .style(theme::glass_capsule),
                )
                .width(Length::Fill)
                .align_x(Alignment::Center)
                .padding(Padding::new(0.0).bottom(16)),
            );
        }

        let is_idle = self.params.camera_mode == CameraMode::Original2D
            || (self.params.camera_mode == CameraMode::Wallpaper
                && self.camera.is_settled(self.params.breathing)
                && (self.target_focus - self.params.focus).abs() <= 1e-4);
        let fps_label = if is_idle {
            "Idle · 0 FPS".to_string()
        } else {
            format!("{:.0} FPS", self.measured_fps)
        };
        let fps_badge = container(
            text(fps_label).size(11).color(if is_idle {
                theme::TEXT_MUTED
            } else {
                Color::from_rgb(0.55, 0.92, 0.68)
            }),
        )
        .padding([4, 10])
        .style(theme::glass_capsule);
        let bottom_left_fps = row![
            Space::new().width(Length::Fixed(left_pad)),
            fps_badge,
            Space::new().width(Length::Fill),
        ]
        .padding(Padding::new(0.0).left(14).bottom(14));
        overlay = overlay.push(bottom_left_fps);

        stack![canvas, overlay]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn view_inspector(&self) -> Element<'_, Message> {
        let mut scene_body = column![
            button(
                text(if self.depth_pro2_running {
                    format!(
                        "Running {} ({:.0}%)",
                        self.selected_depth_model, self.depth_progress
                    )
                } else {
                    format!("Generate Depth ({})", self.selected_depth_model)
                })
                .size(11),
            )
            .on_press_maybe(
                (!self.depth_pro2_running && !self.inpaint_running)
                    .then_some(Message::GenerateDepthPro2),
            )
            .padding([7, 12])
            .width(Length::Fill)
            .style(theme::accent_button),
            if self.depth_pro2_running {
                Element::from(
                    progress_bar(0.0..=100.0, self.depth_progress)
                        .length(Length::Fill)
                        .girth(Length::Fixed(4.0))
                        .style(theme::apple_progress_bar),
                )
            } else {
                Space::new().height(0).into()
            },
            row![
                button(text("Anime Demo").size(11))
                    .on_press(Message::LoadDemoScene)
                    .padding([6, 10])
                    .width(Length::Fill)
                    .style(theme::glass_button),
                button(text("Color + Depth").size(11))
                    .on_press(Message::PickSinglePair)
                    .padding([6, 10])
                    .width(Length::Fill)
                    .style(theme::glass_button),
            ]
            .spacing(6),
            row![
                button(text(if self.importing_local {
                    "Importing…"
                } else {
                    "Import Image"
                }).size(11))
                    .on_press_maybe((!self.importing_local).then_some(Message::ImportLocalImages))
                    .padding([6, 10])
                    .width(Length::Fill)
                    .style(theme::accent_button),
                button(text("Folder").size(11))
                    .on_press_maybe((!self.importing_local).then_some(Message::ImportLocalFolder))
                    .padding([6, 10])
                    .width(Length::Fill)
                    .style(theme::glass_button),
            ]
            .spacing(6),
        ]
        .spacing(8);

        if !self.local_imports.is_empty() {
            let cur = self.local_import_index.min(self.local_imports.len() - 1);
            let mut thumbs = row![].spacing(4);
            for (idx, item) in self.local_imports.iter().enumerate() {
                thumbs = thumbs.push(
                    button(
                        img(item.thumb.clone())
                            .width(Length::Fixed(80.0))
                            .height(Length::Fixed(48.0))
                            .content_fit(ContentFit::Cover),
                    )
                    .on_press(Message::SelectLocalImport(idx))
                    .padding(2)
                    .style(theme::segment_button(idx == cur)),
                );
            }
            let current_name = self.local_imports[cur].name.clone();
            scene_body = scene_body.push(
                container(
                    column![
                        row![
                            text(format!(
                                "LOCAL IMAGES ({}/{})",
                                cur + 1,
                                self.local_imports.len()
                            ))
                            .size(10)
                            .color(theme::TEXT_MUTED),
                            Space::new().width(Length::Fill),
                            button(text("Clear").size(10))
                                .on_press(Message::ClearLocalImports)
                                .padding([2, 7])
                                .style(theme::segment_button(false)),
                        ]
                        .align_y(Alignment::Center),
                        row![
                            button(text("‹").size(12))
                                .on_press(Message::StepLocalImport(-1))
                                .padding([3, 9])
                                .style(theme::glass_button),
                            container(text(current_name).size(11).color(theme::TEXT_SECONDARY))
                                .width(Length::Fill)
                                .align_x(Alignment::Center),
                            button(text("›").size(12))
                                .on_press(Message::StepLocalImport(1))
                                .padding([3, 9])
                                .style(theme::glass_button),
                        ]
                        .spacing(6)
                        .align_y(Alignment::Center),
                        scrollable(thumbs).direction(scrollable::Direction::Horizontal(
                            scrollable::Scrollbar::hidden(),
                        )),
                    ]
                    .spacing(6),
                )
                .padding(8)
                .width(Length::Fill)
                .style(theme::inset_card),
            );
        }

        let mut camera_body = column![
            thin_slider(
                "Parallax Depth",
                format!("{:.3}", self.params.strength),
                0.0..=0.12,
                self.params.strength,
                0.002,
                Message::SetStrength,
            ),
            thin_slider(
                "Camera Motion",
                format!("{:.2}×", self.params.motion_scale),
                0.0..=2.0,
                self.params.motion_scale,
                0.05,
                Message::SetMotionScale,
            ),
            thin_slider(
                "Zoom",
                format!("{:.2}×", self.params.zoom),
                0.8..=1.6,
                self.params.zoom,
                0.02,
                Message::SetZoom,
            ),
            thin_slider(
                "Perspective FOV",
                format!("{:.1}°", self.params.fov_deg),
                16.0..=82.0,
                self.params.fov_deg,
                0.5,
                Message::SetFov,
            ),
        ]
        .spacing(10);
        if let Some(fov) = self.scene.estimated_fov_deg {
            camera_body = camera_body.push(
                button(text(format!("Use Depth Pro 2 FOV ({fov:.1}°)")).size(10))
                    .on_press(Message::ApplyEstimatedFov)
                    .padding([4, 10])
                    .width(Length::Fill)
                    .style(theme::glass_button),
            );
        }
        camera_body = camera_body.push(thin_slider(
            "Idle Breathing",
            format!("{:.2}", self.params.breathing),
            0.0..=1.0,
            self.params.breathing,
            0.02,
            Message::SetBreathing,
        ));
        camera_body = camera_body.push(
            text("Warning: continuously renders even when idle, increasing GPU power usage and battery drain (0.00 = 0% idle GPU).")
                .size(10)
                .color(if self.params.breathing > 0.001 {
                    Color::from_rgb(0.98, 0.72, 0.32)
                } else {
                    theme::TEXT_MUTED
                }),
        );

        let infill_body = column![
            text("Disocclusion Infill").size(10).color(theme::TEXT_MUTED),
            row![
                tip_pill("Off", self.params.infill == InfillMode::Off, Message::SetInfill(InfillMode::Off), InfillMode::Off.description()),
                tip_pill("Diffusion", self.params.infill == InfillMode::Diffusion, Message::SetInfill(InfillMode::Diffusion), InfillMode::Diffusion.description()),
                tip_pill("Telea", self.params.infill == InfillMode::Telea, Message::SetInfill(InfillMode::Telea), InfillMode::Telea.description()),
                tip_pill("Dream", self.params.infill == InfillMode::DreamBlur, Message::SetInfill(InfillMode::DreamBlur), InfillMode::DreamBlur.description()),
            ]
            .spacing(4),
            row![
                tip_pill(
                    "AI Backfill",
                    self.params.ai_infill,
                    Message::ToggleAiInfill,
                    "Layer an AI-inpainted background plate behind the scene. Combines with any 3DGS infill above (Off for pure AI, or Diffusion/Telea/Dream for hybrid border & gap fill).",
                ),
                button(
                    text(if self.inpaint_running {
                        "Inpainting…"
                    } else if self.scene.ai_backfill.is_some() {
                        "Regenerate AI"
                    } else {
                        "Generate AI Inpaint"
                    })
                    .size(10),
                )
                .on_press_maybe(
                    (!self.inpaint_running && !self.depth_pro2_running)
                        .then_some(Message::GenerateAiInfill),
                )
                .padding([5, 10])
                .style(theme::glass_button),
            ]
            .spacing(4)
            .align_y(Alignment::Center),
            text(format!(
                "AI model: {} · Combine with {} infill",
                self.selected_inpaint_label(),
                self.params.infill.short_label(),
            ))
            .size(10)
            .color(theme::TEXT_MUTED),
            text(self.params.infill.description()).size(10).color(theme::TEXT_MUTED),
            thin_slider(
                "3DGS Splat Scale",
                format!("{:.2}", self.params.splat_scale),
                0.5..=2.5,
                self.params.splat_scale,
                0.05,
                Message::SetSplatScale,
            ),
            text(format!("Splat tech — {}", self.params.tech.description()))
                .size(10)
                .color(theme::TEXT_MUTED),
        ]
        .spacing(10);

        let dof_body = column![
            tip_pill(
                "SS DoF",
                self.params.ss_dof,
                Message::ToggleSsDof,
                "Screen-Space Depth of Field using the hardware depth buffer.",
            ),
            thin_slider(
                "Focus Plane",
                format!("{:.2}", self.params.focus),
                0.0..=1.0,
                self.params.focus,
                0.01,
                Message::SetFocus,
            ),
            text("Click image to smoothly rack focus")
                .size(10)
                .color(theme::TEXT_MUTED),
            thin_slider(
                "SS DoF Blur",
                format!("{:.2}", self.params.dof_strength),
                0.0..=1.2,
                self.params.dof_strength,
                0.02,
                Message::SetDofStrength,
            ),
        ]
        .spacing(10);

        let content = scrollable(
            column![
                text("ADJUST").size(10).color(theme::TEXT_MUTED),
                collapsible_section("DEPTH & SCENE", self.sec_scene, InspectorSection::Scene, scene_body.into()),
                collapsible_section("3D & CAMERA", self.sec_camera, InspectorSection::Camera, camera_body.into()),
                collapsible_section("RENDERING & INFILL", self.sec_infill, InspectorSection::Infill, infill_body.into()),
                collapsible_section("SCREEN-SPACE DOF", self.sec_dof, InspectorSection::Dof, dof_body.into()),
                container(Space::new().height(1)).width(Length::Fill).style(theme::hairline),
                text(&self.status_toast).size(11).color(theme::TEXT_SECONDARY),
                text("Keys: 1-3 Tech · P Persp/Ortho · V Mode · R Reset").size(10).color(theme::TEXT_MUTED),
            ]
            .spacing(8)
            .padding(14),
        );

        container(content)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(theme::glass_panel)
            .into()
    }

    fn view_grid(&self, is_favorites: bool) -> Element<'_, Message> {
        let left_pad = if self.sidebar_open { 248.0 } else { 14.0 };
        let posts = if is_favorites {
            &self.favorites
        } else {
            &self.posts
        };
        let title = if is_favorites {
            "Favorites"
        } else {
            self.current_host.label()
        };
        let caps = self.current_host.capabilities();
        let active_filters = self.filter.active_count_for(Some(&caps));
        let filters_label = if active_filters > 0 {
            format!("Filters ({active_filters})")
        } else {
            "Filters".into()
        };

        let toolbar = row![
            Space::new().width(Length::Fixed(left_pad)),
            container(
                row![
                    button(text(if self.sidebar_open { "◧" } else { "☰" }).size(13))
                        .on_press(Message::ToggleSidebar)
                        .padding([4, 9])
                        .style(theme::segment_button(false)),
                    text(title).size(14).color(Color::WHITE),
                    text(format!("{} items", posts.len()))
                        .size(11)
                        .color(theme::TEXT_MUTED),
                ]
                .spacing(8)
                .align_y(Alignment::Center)
                .padding([5, 12])
            )
            .style(theme::glass_capsule),
            Space::new().width(Length::Fill),
            if !is_favorites {
                let mut search_row = row![].spacing(4).align_y(Alignment::Center);
                if caps.supports_search {
                    search_row = search_row.push(
                        text_input(caps.search_placeholder, &self.search_query)
                            .on_input(Message::SetSearchQuery)
                            .on_submit(Message::SearchSubmitted)
                            .padding([5, 12])
                            .size(12)
                            .width(Length::Fixed(200.0))
                            .style(theme::glass_search_input),
                    );
                    search_row = search_row.push(
                        button(text("History").size(11))
                            .on_press(Message::ToggleSearchHistoryStrip)
                            .padding([5, 9])
                            .style(theme::segment_button(self.show_search_history)),
                    );
                }
                search_row = search_row.push(
                    button(text(filters_label).size(11))
                        .on_press(Message::ToggleFilters)
                        .padding([5, 10])
                        .style(theme::segment_button(self.filters_open || active_filters > 0)),
                );
                if caps.supports_search {
                    search_row = search_row.push(
                        button(text(if self.loading_posts { "…" } else { "Go" }).size(11))
                            .on_press(Message::SearchSubmitted)
                            .padding([5, 12])
                            .style(theme::accent_button),
                    );
                }
                Element::from(
                    container(search_row)
                        .padding(4)
                        .style(theme::glass_capsule),
                )
            } else {
                Space::new().width(1).into()
            },
            Space::new().width(Length::Fill),
            self.view_grid_controls(),
        ]
        .spacing(8)
        .align_y(Alignment::Center)
        .padding(Padding::from([12, 14]));

        let mut root = column![toolbar].spacing(6);

        // Optional source query presets (e.g. Bing country editions)
        if !is_favorites && !caps.query_presets.is_empty() {
            let current_query = self.search_query.trim();
            let mut prow = row![
                text(format!("{}:", caps.query_presets_label))
                    .size(10)
                    .color(theme::TEXT_MUTED),
            ]
            .spacing(6)
            .align_y(Alignment::Center);
            for choice in caps.query_presets {
                let selected = current_query == choice.query
                    || (current_query.is_empty() && choice.query == "edition:us");
                prow = prow.push(
                    button(text(choice.label).size(11))
                        .on_press(Message::SetSourceQueryPreset(choice.query.to_string()))
                        .padding([3, 9])
                        .style(theme::segment_button(selected)),
                );
            }
            root = root.push(
                container(
                    scrollable(prow).direction(scrollable::Direction::Horizontal(
                        scrollable::Scrollbar::hidden(),
                    )),
                )
                .padding(Padding::new(0.0).left(left_pad).right(14)),
            );
        }

        // Optional autocomplete suggestions strip
        if !is_favorites && caps.supports_search && !self.tag_suggestions.is_empty() {
            let mut srow = row![text("Tags:").size(10).color(theme::TEXT_MUTED)].spacing(6).align_y(Alignment::Center);
            for s in &self.tag_suggestions {
                srow = srow.push(
                    button(text(s.name.clone()).size(11))
                        .on_press(Message::ApplyTagSuggestion(s.name.clone()))
                        .padding([3, 9])
                        .style(theme::tag_chip),
                );
            }
            root = root.push(
                container(scrollable(srow).direction(scrollable::Direction::Horizontal(scrollable::Scrollbar::hidden())))
                    .padding(Padding::new(0.0).left(left_pad).right(14)),
            );
        }

        // Optional recent search history strip
        if !is_favorites && caps.supports_search && self.show_search_history {
            let mut hrow = row![
                text("Recent:").size(10).color(theme::TEXT_MUTED),
            ]
            .spacing(6)
            .align_y(Alignment::Center);
            for item in self
                .search_history
                .iter()
                .filter(|item| item.host.capabilities().supports_search)
                .take(10)
            {
                hrow = hrow.push(
                    row![
                        button(text(format!("{} · {}", item.host.label(), item.query)).size(11))
                            .on_press(Message::ApplySearchHistory(item.host, item.query.clone()))
                            .padding([3, 8])
                            .style(theme::tag_chip),
                        button(text("×").size(10))
                            .on_press(Message::DeleteSearchHistory(item.id))
                            .padding([3, 5])
                            .style(theme::segment_button(false)),
                    ]
                    .spacing(1),
                );
            }
            if !self.search_history.is_empty() {
                hrow = hrow.push(
                    button(text("Clear").size(10))
                        .on_press(Message::ClearSearchHistory)
                        .padding([3, 8])
                        .style(theme::segment_button(false)),
                );
            }
            root = root.push(
                container(scrollable(hrow).direction(scrollable::Direction::Horizontal(scrollable::Scrollbar::hidden())))
                    .padding(Padding::new(0.0).left(left_pad).right(14)),
            );
        }

        // Collapsible Wallpaper-First Filter Bar
        if !is_favorites && self.filters_open {
            let aspect_pills = AspectFilter::ALL.into_iter().fold(row![].spacing(3), |r, a| {
                r.push(seg_pill(a.label(), self.filter.aspect == a, Message::SetAspectFilter(a)))
            });
            let res_pills = MinResolution::ALL.into_iter().fold(row![].spacing(3), |r, m| {
                r.push(seg_pill(m.label(), self.filter.min_res == m, Message::SetMinRes(m)))
            });
            let mut filter_left = row![
                column![text("ASPECT").size(9).color(theme::TEXT_MUTED), aspect_pills].spacing(3),
                column![text("MIN RES").size(9).color(theme::TEXT_MUTED), res_pills].spacing(3),
            ]
            .spacing(12)
            .align_y(Alignment::Center);
            if caps.supports_sort {
                let sort_pills = SortOrder::ALL.into_iter().fold(row![].spacing(3), |r, s| {
                    r.push(seg_pill(s.label(), self.filter.sort == s, Message::SetSortOrder(s)))
                });
                filter_left = filter_left.push(
                    column![text("SORT").size(9).color(theme::TEXT_MUTED), sort_pills].spacing(3),
                );
            }
            let mut filter_right = row![].spacing(6).align_y(Alignment::Center);
            if caps.supports_rating_filter {
                filter_right = filter_right.push(
                    button(text(self.filter.rating_label()).size(11))
                        .on_press(Message::CycleRatingMode)
                        .padding([5, 11])
                        .style(theme::segment_button(
                            self.filter.allow_questionable || self.filter.allow_explicit,
                        )),
                );
            }
            if caps.supports_clean_filter {
                filter_right = filter_right.push(
                    button(text("Clean Art").size(11))
                        .on_press(Message::ToggleCleanWallpaper)
                        .padding([5, 11])
                        .style(theme::segment_button(self.filter.clean_wallpaper)),
                );
            }
            filter_right = filter_right.push(
                button(text("☆ Pin Album").size(11))
                    .on_press(Message::PinSmartAlbum)
                    .padding([5, 11])
                    .style(theme::glass_button),
            );
            let filter_bar = container(
                row![
                    filter_left,
                    Space::new().width(Length::Fill),
                    filter_right,
                ]
                .spacing(12)
                .align_y(Alignment::Center)
                .padding([8, 12]),
            )
            .width(Length::Fill)
            .style(theme::glass_panel);

            root = root.push(
                container(filter_bar).padding(Padding::new(0.0).left(left_pad).right(14)),
            );
        }

        let available_w = (self.win_size.0 - left_pad - 28.0).max(400.0);
        let mut grid_col = column![].spacing(8.0);
        if let Some(err) = &self.source_error {
            grid_col = grid_col.push(
                container(
                    text(format!("Error: {err}"))
                        .size(12)
                        .color(Color::from_rgb(1.0, 0.45, 0.45)),
                )
                .padding(12)
                .style(theme::inset_card),
            );
        }

        if posts.is_empty() && !self.loading_posts {
            let empty_msg = if is_favorites {
                "No favorites yet. Click any artwork and hit ♥ Favorite."
            } else {
                "No artworks matched your filters. Try loosening Aspect / Min Res or changing tags."
            };
            grid_col = grid_col.push(
                container(text(empty_msg).size(13).color(theme::TEXT_SECONDARY))
                    .padding(36)
                    .width(Length::Fill)
                    .align_x(Alignment::Center),
            );
        } else {
            grid_col = grid_col.push(self.render_photo_rows(posts, available_w));
        }

        if !is_favorites && !posts.is_empty() {
            grid_col = grid_col.push(
                container(
                    button(text(if self.loading_posts { "Loading..." } else { "Load More" }).size(12))
                        .on_press(Message::LoadMore)
                        .padding([8, 22])
                        .style(theme::glass_button),
                )
                .width(Length::Fill)
                .align_x(Alignment::Center)
                .padding(Padding::from([16, 0])),
            );
        }

        root = root.push(
            scrollable(
                container(grid_col)
                    .padding(Padding::new(0.0).left(left_pad).right(14).bottom(24))
                    .width(Length::Fill),
            )
            .height(Length::Fill),
        );

        container(root)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(theme::grid_backdrop)
            .into()
    }

    fn view_grid_controls(&self) -> Element<'_, Message> {
        container(
            row![
                seg_pill("Fill", self.grid_fill, Message::SetGridFill(true)),
                seg_pill("Fit", !self.grid_fill, Message::SetGridFill(false)),
                Space::new().width(Length::Fixed(4.0)),
                text("−").size(12).color(theme::TEXT_MUTED),
                slider(3.0..=7.0, 10.0 - self.grid_zoom, |v| {
                    Message::SetGridZoom(10.0 - v)
                })
                .step(0.5_f32)
                .width(Length::Fixed(72.0))
                .style(theme::apple_slider),
                text("+").size(12).color(theme::TEXT_MUTED),
            ]
            .spacing(4)
            .align_y(Alignment::Center)
            .padding([4, 10]),
        )
        .style(theme::glass_capsule)
        .into()
    }

    fn render_photo_rows<'a>(&'a self, posts: &[ImagePost], available_w: f32) -> Element<'a, Message> {
        let gap = 8.0;
        let fav_keys: HashSet<String> = self.favorites.iter().map(|p| p.cache_key()).collect();
        let fit = if self.grid_fill {
            ContentFit::Cover
        } else {
            ContentFit::Contain
        };
        let cols = self.grid_zoom.round().clamp(3.0, 7.0) as usize;
        let tile_w = ((available_w - gap * (cols as f32 - 1.0)) / cols as f32).max(120.0);
        let tile_h = tile_w;
        let mut out = column![].spacing(gap);
        for chunk in posts.chunks(cols) {
            let mut r = row![].spacing(gap);
            for post in chunk {
                r = r.push(self.photo_tile(
                    post,
                    tile_w,
                    tile_h,
                    fit,
                    fav_keys.contains(&post.cache_key()),
                ));
            }
            out = out.push(r);
        }
        out.into()
    }

    fn photo_tile<'a>(
        &'a self,
        post: &ImagePost,
        w: f32,
        h: f32,
        fit: ContentFit,
        is_fav: bool,
    ) -> Element<'a, Message> {
        let key = post.cache_key();
        let inner_w = (w - 4.0).max(1.0);
        let inner_h = (h - 4.0).max(1.0);
        let base: Element<'_, Message> = if let Some(handle) = self.thumbs.get(&key) {
            img(handle.clone())
                .width(Length::Fixed(inner_w))
                .height(Length::Fixed(inner_h))
                .content_fit(fit)
                .into()
        } else {
            container(text(format!("#{}", post.id)).size(11).color(theme::TEXT_MUTED))
                .width(Length::Fixed(inner_w))
                .height(Length::Fixed(inner_h))
                .align_x(Alignment::Center)
                .align_y(Alignment::Center)
                .style(theme::photo_card)
                .into()
        };

        let mut badge_row = row![Space::new().width(Length::Fill)].spacing(4).padding(5);
        if is_fav {
            badge_row = badge_row.push(
                container(text("♥").size(10).color(Color::from_rgb(1.0, 0.36, 0.45)))
                    .padding([2, 5])
                    .style(theme::glass_capsule),
            );
        }
        if let Some(res) = post.resolution_badge() {
            badge_row = badge_row.push(
                container(text(res).size(9).color(Color::WHITE))
                    .padding([2, 6])
                    .style(theme::glass_capsule),
            );
        }

        let card = stack![
            base,
            column![badge_row, Space::new().height(Length::Fill)]
                .width(Length::Fixed(inner_w))
                .height(Length::Fixed(inner_h)),
        ];

        button(card)
            .on_press(Message::OpenDetail(post.clone()))
            .padding(2)
            .style(theme::card_button)
            .into()
    }

    fn view_browse_history(&self) -> Element<'_, Message> {
        let left_pad = if self.sidebar_open { 248.0 } else { 14.0 };
        let toolbar = row![
            Space::new().width(Length::Fixed(left_pad)),
            container(
                row![
                    button(text(if self.sidebar_open { "◧" } else { "☰" }).size(13))
                        .on_press(Message::ToggleSidebar)
                        .padding([4, 9])
                        .style(theme::segment_button(false)),
                    text("Recently Viewed").size(14).color(Color::WHITE),
                    text(format!("{} items", self.browse_history.len()))
                        .size(11)
                        .color(theme::TEXT_MUTED),
                ]
                .spacing(8)
                .align_y(Alignment::Center)
                .padding([5, 12])
            )
            .style(theme::glass_capsule),
            Space::new().width(Length::Fill),
            self.view_grid_controls(),
            container(
                row![
                    button(text(if self.history_paused { "Resume Recording" } else { "Pause History" }).size(11))
                        .on_press(Message::TogglePauseHistory)
                        .padding([5, 11])
                        .style(theme::segment_button(self.history_paused)),
                    button(text("Clear History").size(11))
                        .on_press(Message::ClearBrowseHistory)
                        .padding([5, 11])
                        .style(theme::segment_button(false)),
                ]
                .spacing(3)
            )
            .padding(4)
            .style(theme::glass_capsule),
        ]
        .spacing(8)
        .align_y(Alignment::Center)
        .padding(Padding::from([12, 14]));

        let now = now_unix();
        let available_w = (self.win_size.0 - left_pad - 28.0).max(400.0);
        let mut content = column![].spacing(12);

        if self.browse_history.is_empty() {
            content = content.push(
                container(text("No browse history yet. Open any image from a Discover source.").size(13).color(theme::TEXT_SECONDARY))
                    .padding(36)
                    .width(Length::Fill)
                    .align_x(Alignment::Center),
            );
        } else {
            for label in ["Today", "Yesterday", "This Week", "Earlier"] {
                let group: Vec<ImagePost> = self
                    .browse_history
                    .iter()
                    .filter(|i| history_bucket(i.viewed_at, now) == label)
                    .map(|i| i.post.clone())
                    .collect();
                if group.is_empty() {
                    continue;
                }
                content = content
                    .push(text(label).size(13).color(theme::TEXT_SECONDARY))
                    .push(self.render_photo_rows(&group, available_w));
            }
        }

        container(
            column![
                toolbar,
                scrollable(
                    container(content)
                        .padding(Padding::new(0.0).left(left_pad).right(14).bottom(24))
                        .width(Length::Fill)
                )
                .height(Length::Fill),
            ]
            .spacing(6),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .style(theme::grid_backdrop)
        .into()
    }

    fn view_wallpaper_history(&self) -> Element<'_, Message> {
        let left_pad = if self.sidebar_open { 248.0 } else { 14.0 };
        let can_undo = self.wallpaper_history.len() >= 2;
        let toolbar = row![
            Space::new().width(Length::Fixed(left_pad)),
            container(
                row![
                    button(text(if self.sidebar_open { "◧" } else { "☰" }).size(13))
                        .on_press(Message::ToggleSidebar)
                        .padding([4, 9])
                        .style(theme::segment_button(false)),
                    text("Wallpaper History").size(14).color(Color::WHITE),
                    text(format!("{} snapshots", self.wallpaper_history.len()))
                        .size(11)
                        .color(theme::TEXT_MUTED),
                ]
                .spacing(8)
                .align_y(Alignment::Center)
                .padding([5, 12])
            )
            .style(theme::glass_capsule),
            Space::new().width(Length::Fill),
            container(
                row![
                    button(text("↺ Undo Previous").size(11))
                        .on_press_maybe(can_undo.then_some(Message::UndoPreviousWallpaper))
                        .padding([5, 12])
                        .style(theme::accent_button),
                    button(text("Clear").size(11))
                        .on_press(Message::ClearWallpaperHistory)
                        .padding([5, 11])
                        .style(theme::segment_button(false)),
                ]
                .spacing(4)
            )
            .padding(4)
            .style(theme::glass_capsule),
        ]
        .spacing(8)
        .align_y(Alignment::Center)
        .padding(Padding::from([12, 14]));

        let now = now_unix();
        let mut list = column![].spacing(10);
        if self.wallpaper_history.is_empty() {
            list = list.push(
                container(text("No wallpaper history yet. Click 'Set Wallpaper' in Studio to save snapshots here.").size(13).color(theme::TEXT_SECONDARY))
                    .padding(36)
                    .width(Length::Fill)
                    .align_x(Alignment::Center),
            );
        } else {
            for (idx, item) in self.wallpaper_history.iter().enumerate() {
                let thumb: Element<'_, Message> = if let Some(h) = self.wp_thumbs.get(&item.id) {
                    img(h.clone())
                        .width(Length::Fixed(192.0))
                        .height(Length::Fixed(108.0))
                        .content_fit(ContentFit::Cover)
                        .into()
                } else {
                    container(text("No Preview").size(11).color(theme::TEXT_MUTED))
                        .width(Length::Fixed(192.0))
                        .height(Length::Fixed(108.0))
                        .align_x(Alignment::Center)
                        .align_y(Alignment::Center)
                        .style(theme::photo_card)
                        .into()
                };

                let card = container(
                    row![
                        thumb,
                        column![
                            row![
                                text(item.title.clone()).size(14).color(Color::WHITE),
                                if idx == 0 {
                                    container(text("Current").size(10).color(Color::WHITE))
                                        .padding([2, 8])
                                        .style(theme::glass_capsule)
                                } else {
                                    container(text("").size(10))
                                },
                            ]
                            .spacing(8)
                            .align_y(Alignment::Center),
                            text(format!(
                                "{} · {} · {} · Strength {:.3}",
                                format_age(item.applied_at, now),
                                item.params.tech.label(),
                                item.params.projection.short_label(),
                                item.params.strength,
                            ))
                            .size(11)
                            .color(theme::TEXT_SECONDARY),
                            Space::new().height(6),
                            row![
                                button(text("Restore to Desktop").size(11))
                                    .on_press(Message::RestoreWallpaper(item.clone(), true))
                                    .padding([6, 12])
                                    .style(theme::accent_button),
                                button(text("Open in Studio").size(11))
                                    .on_press(Message::RestoreWallpaper(item.clone(), false))
                                    .padding([6, 12])
                                    .style(theme::glass_button),
                                button(text("Delete").size(11))
                                    .on_press(Message::DeleteWallpaperHistory(item.id))
                                    .padding([6, 10])
                                    .style(theme::glass_button),
                            ]
                            .spacing(6),
                        ]
                        .spacing(5)
                        .width(Length::Fill),
                    ]
                    .spacing(14)
                    .align_y(Alignment::Center)
                    .padding(12),
                )
                .width(Length::Fill)
                .style(theme::inset_card);
                list = list.push(card);
            }
        }

        container(
            column![
                toolbar,
                scrollable(
                    container(list)
                        .padding(Padding::new(0.0).left(left_pad).right(14).bottom(24))
                        .width(Length::Fill)
                )
                .height(Length::Fill),
            ]
            .spacing(6),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .style(theme::grid_backdrop)
        .into()
    }

    fn view_lightbox(&self, post: ImagePost) -> Element<'_, Message> {
        let key = post.cache_key();
        let is_fav = self.favorites.iter().any(|p| p.cache_key() == key);

        let image_el: Element<'_, Message> = if let Some(h) = self.full_images.get(&key) {
            img(h.clone())
                .width(Length::Fill)
                .height(Length::Fill)
                .content_fit(ContentFit::Contain)
                .into()
        } else if let Some(h) = self.thumbs.get(&key) {
            img(h.clone())
                .width(Length::Fill)
                .height(Length::Fill)
                .content_fit(ContentFit::Contain)
                .into()
        } else {
            text("Loading artwork...").size(14).color(theme::TEXT_SECONDARY).into()
        };

        let variants = post.studio_variants();
        let active_studio_url = self
            .selected_studio_url
            .as_deref()
            .unwrap_or_else(|| post.best_studio_url());
        let mut res_row = row![].spacing(2);
        for v in variants {
            let is_active = v.url == active_studio_url;
            res_row = res_row.push(
                button(text(v.label).size(10.5))
                    .on_press(Message::SelectStudioVariant(v.url))
                    .padding([5, 9])
                    .style(theme::segment_button(is_active)),
            );
        }
        let res_capsule = container(res_row).padding(4).style(theme::glass_capsule);

        let post_label = if post.title.trim().is_empty() {
            format!(
                "{} #{} · {}×{} · ★ {}",
                post.host.label(),
                post.id,
                post.width,
                post.height,
                post.score
            )
        } else {
            format!(
                "{} · {} · {}×{}",
                post.host.label(),
                post.title,
                post.width,
                post.height
            )
        };
        let top_bar = row![
            container(
                row![
                    button(text("‹ Back").size(12))
                        .on_press(Message::CloseDetail)
                        .padding([5, 12])
                        .style(theme::segment_button(false)),
                    text(post_label)
                    .size(12)
                    .color(theme::TEXT_SECONDARY),
                    if self.loading_studio_post {
                        text("  Downloading Full Res...")
                            .size(11)
                            .color(theme::ACCENT_BLUE)
                    } else if self.loading_full {
                        text("  Loading HD...").size(11).color(theme::ACCENT_BLUE)
                    } else {
                        text("").size(11)
                    },
                ]
                .spacing(6)
                .align_y(Alignment::Center)
                .padding([4, 10])
            )
            .style(theme::glass_capsule),
            Space::new().width(Length::Fill),
            container(
                row![
                    button(text("‹").size(13)).on_press(Message::StepDetail(-1)).padding([4, 10]).style(theme::segment_button(false)),
                    button(text("›").size(13)).on_press(Message::StepDetail(1)).padding([4, 10]).style(theme::segment_button(false)),
                    button(text(if is_fav { "♥ Saved" } else { "♡ Favorite" }).size(11))
                        .on_press(Message::ToggleFavorite(post.clone()))
                        .padding([5, 11])
                        .style(theme::segment_button(is_fav)),
                    button(text("Save Original").size(11))
                        .on_press(Message::SaveOriginal(post.clone()))
                        .padding([5, 11])
                        .style(theme::segment_button(false)),
                    button(text("Info (i)").size(11))
                        .on_press(Message::ToggleInfoPanel)
                        .padding([5, 11])
                        .style(theme::segment_button(self.info_open)),
                ]
                .spacing(2)
            )
            .padding(4)
            .style(theme::glass_capsule),
            res_capsule,
            button(
                text(if self.loading_studio_post {
                    "Downloading Full Res…"
                } else {
                    "Open in 3D Studio"
                })
                .size(12),
            )
            .on_press_maybe(
                (!self.loading_studio_post).then_some(Message::OpenPostInStudio(post.clone())),
            )
            .padding([7, 14])
            .style(theme::accent_button),
        ]
        .spacing(8)
        .align_y(Alignment::Center)
        .padding(14);

        let canvas = container(image_el)
            .width(Length::Fill)
            .height(Length::Fill)
            .align_x(Alignment::Center)
            .align_y(Alignment::Center)
            .style(theme::studio_backdrop);

        let mut overlay = column![top_bar];
        if self.info_open {
            let post_caps = post.host.capabilities();
            let mut tags_col = column![].spacing(6);
            let tags: Vec<String> = post
                .tags
                .split_whitespace()
                .take(36)
                .map(|s| s.to_string())
                .collect();
            for chunk in tags.chunks(2) {
                let mut r = row![].spacing(6);
                for t in chunk {
                    if post_caps.supports_search {
                        r = r.push(
                            button(text(t.clone()).size(11))
                                .on_press(Message::SearchByTag(t.clone()))
                                .padding([4, 10])
                                .style(theme::tag_chip),
                        );
                    } else {
                        r = r.push(
                            container(text(t.clone()).size(11))
                                .padding([4, 10])
                                .style(theme::static_tag_chip),
                        );
                    }
                }
                tags_col = tags_col.push(r);
            }

            let mut info_rows = column![
                info_kv("Source", post.host.label().to_string()),
            ]
            .spacing(6);
            if !post.title.trim().is_empty() {
                info_rows = info_rows.push(info_kv("Title", post.title.clone()));
            }
            info_rows = info_rows.push(info_kv(
                "Resolution",
                format!("{} × {}", post.width, post.height),
            ));
            if post_caps.supports_rating_filter {
                info_rows = info_rows.push(info_kv("Rating", post.rating.to_uppercase()));
            }
            if post_caps.supports_sort {
                info_rows = info_rows.push(info_kv("Score", post.score.to_string()));
            }
            info_rows = info_rows.padding(12);
            if let Some(src_url) = post.normalized_source_url() {
                info_rows = info_rows
                    .push(container(Space::new().height(1)).width(Length::Fill).style(theme::hairline))
                    .push(text(src_url).size(10).color(theme::ACCENT_BLUE));
            }

            let mut info_col = column![
                text("INFO").size(10).color(theme::TEXT_MUTED),
                container(info_rows).width(Length::Fill).style(theme::inset_card),
            ]
            .spacing(10);
            if !tags.is_empty() {
                info_col = info_col
                    .push(text(if post_caps.supports_search {
                        "TAGS (click to search)"
                    } else {
                        "ARCHIVE / TAGS"
                    }).size(10).color(theme::TEXT_MUTED))
                    .push(tags_col);
            }
            info_col = info_col.push(
                text("Keys: ←/→ Step · F Fav · Space 3D").size(10).color(theme::TEXT_MUTED),
            );

            let info_panel = container(
                scrollable(info_col.spacing(10).padding(14)),
            )
            .width(Length::Fixed(296.0))
            .height(Length::Fill)
            .style(theme::glass_panel);

            overlay = overlay.push(
                row![
                    Space::new().width(Length::Fill),
                    container(info_panel).padding(Padding::new(0.0).right(14).bottom(14)),
                ]
                .height(Length::Fill),
            );
        } else {
            overlay = overlay.push(Space::new().height(Length::Fill));
        }

        stack![canvas, overlay]
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn view_settings(&self) -> Element<'_, Message> {
        let left_pad = if self.sidebar_open { 248.0 } else { 14.0 };
        let cache_dir = torch_checkpoints_dir();
        let total_sz = format_bytes(
            total_cache_bytes(&self.depth_models) + total_inpaint_bytes(&self.inpaint_models),
        );
        let runner_status = match find_depth_pro2_runner() {
            Some((py, _)) => format!("Ready · {}", py.display()),
            None => "Missing .venv or scripts/depth_pro2_export.py".to_string(),
        };
        let inpaint_runner_status = match find_inpaint_runner() {
            Some((py, _)) => format!("Ready · {}", py.display()),
            None => "Missing .venv or scripts/inpaint_backfill.py".to_string(),
        };
        let recommended_inpaint = recommended_inpaint_model(self.hw_profile.recommended_model);

        let unused_models: Vec<&ModelPresetInfo> = self
            .depth_models
            .iter()
            .filter(|m| !m.is_shared && m.id != self.selected_depth_model && m.installed_path.is_some())
            .collect();
        let unused_bytes: u64 = unused_models.iter().map(|m| m.installed_bytes).sum();

        let mut toolbar_actions = row![].spacing(3);
        if !unused_models.is_empty() {
            toolbar_actions = toolbar_actions.push(
                button(
                    text(format!(
                        "Clean Unused Weights ({})",
                        format_bytes(unused_bytes)
                    ))
                    .size(11),
                )
                .on_press(Message::CleanUnusedDepthModels)
                .padding([5, 11])
                .style(theme::segment_button(false)),
            );
        }
        toolbar_actions = toolbar_actions
            .push(
                button(text("Refresh").size(11))
                    .on_press(Message::RefreshDepthModels)
                    .padding([5, 11])
                    .style(theme::segment_button(false)),
            )
            .push(
                button(text("Open Cache Folder").size(11))
                    .on_press(Message::OpenDepthCacheFolder)
                    .padding([5, 11])
                    .style(theme::segment_button(false)),
            );

        let toolbar = row![
            Space::new().width(Length::Fixed(left_pad)),
            container(
                row![
                    button(text(if self.sidebar_open { "◧" } else { "☰" }).size(13))
                        .on_press(Message::ToggleSidebar)
                        .padding([4, 9])
                        .style(theme::segment_button(false)),
                    text("Model Settings").size(14).color(Color::WHITE),
                ]
                .spacing(8)
                .align_y(Alignment::Center)
                .padding([5, 12])
            )
            .style(theme::glass_capsule),
            Space::new().width(Length::Fill),
            container(toolbar_actions)
                .padding(4)
                .style(theme::glass_capsule),
        ]
        .spacing(8)
        .align_y(Alignment::Center)
        .padding(Padding::from([12, 14]));

        let render_model_row = |m: &ModelPresetInfo| -> Element<'_, Message> {
            let is_installed = m.installed_path.is_some();
            let is_active = self.selected_depth_model == m.id;
            let is_downloading = self.downloading_model.as_deref() == Some(m.id);
            let dot_col = if is_installed {
                theme::STATUS_GREEN
            } else {
                theme::TEXT_MUTED
            };

            let mut actions = row![].spacing(6).align_y(Alignment::Center);
            if !m.is_shared {
                actions = actions.push(
                    button(text(if is_active { "Active" } else { "Use" }).size(11))
                        .on_press(Message::SelectDepthModel(m.id.to_string()))
                        .padding([5, 12])
                        .style(if is_active {
                            theme::accent_button
                        } else {
                            theme::glass_button
                        }),
                );
            }
            if !is_installed && !m.is_shared {
                let busy = self.downloading_model.is_some()
                    || self.depth_pro2_running
                    || self.inpaint_running;
                actions = actions.push(
                    button(text(if is_downloading { "Downloading…" } else { "Download" }).size(11))
                        .on_press_maybe((!busy).then_some(Message::DownloadDepthModel(m.id.to_string())))
                        .padding([5, 12])
                        .style(theme::glass_button),
                );
            }
            if let Some(ref p) = m.installed_path {
                actions = actions.push(
                    button(text("Delete").size(11))
                        .on_press(Message::DeleteDepthModel(p.clone()))
                        .padding([5, 11])
                        .style(theme::glass_button),
                );
            }

            let size_label = if is_installed {
                format!("{} · {}", format_bytes(m.installed_bytes), m.min_vram_hint)
            } else {
                format!("{} · {} (not downloaded)", m.approx_size, m.min_vram_hint)
            };
            let is_recommended = m.id == self.hw_profile.recommended_model;

            container(
                row![
                    container(Space::new().width(8).height(8)).style(move |_| {
                        container::Style {
                            background: Some(iced::Background::Color(dot_col)),
                            border: iced::Border {
                                radius: 999.0.into(),
                                ..Default::default()
                            },
                            ..Default::default()
                        }
                    }),
                    column![
                        row![
                            text(m.label).size(13).color(Color::WHITE),
                            if is_recommended {
                                Element::from(
                                    container(text("Recommended").size(10).color(Color::WHITE))
                                        .padding([2, 8])
                                        .style(theme::glass_capsule),
                                )
                            } else {
                                Space::new().width(0).into()
                            },
                            text(size_label).size(11).color(theme::TEXT_SECONDARY),
                        ]
                        .spacing(10)
                        .align_y(Alignment::Center),
                        text(m.desc).size(11).color(theme::TEXT_MUTED),
                    ]
                    .spacing(2)
                    .width(Length::Fill),
                    actions,
                ]
                .spacing(12)
                .align_y(Alignment::Center)
                .padding(12),
            )
            .width(Length::Fill)
            .style(theme::inset_card)
            .into()
        };

        let mut models_col = column![
            text("MODEL WEIGHTS").size(10).color(theme::TEXT_MUTED),
            text("Auto-selects the largest preset that fits your GPU VRAM / unified memory. Only the active preset (+ shared FOV estimator) is downloaded automatically; you can switch presets below anytime.")
                .size(11)
                .color(theme::TEXT_SECONDARY),
        ]
        .spacing(8);

        for m in &self.depth_models {
            models_col = models_col.push(render_model_row(m));
        }

        let render_inpaint_row = |m: &InpaintModelInfo| -> Element<'_, Message> {
            let is_installed = m.installed_path.is_some();
            let is_active = self.selected_inpaint_model == m.id;
            let is_downloading = self.downloading_model.as_deref() == Some(m.id);
            let dot_col = if is_installed {
                theme::STATUS_GREEN
            } else {
                theme::TEXT_MUTED
            };

            let mut actions = row![].spacing(6).align_y(Alignment::Center);
            actions = actions.push(
                button(text(if is_active { "Active" } else { "Use" }).size(11))
                    .on_press(Message::SelectInpaintModel(m.id.to_string()))
                    .padding([5, 12])
                    .style(if is_active {
                        theme::accent_button
                    } else {
                        theme::glass_button
                    }),
            );
            if !is_installed {
                let busy = self.downloading_model.is_some()
                    || self.depth_pro2_running
                    || self.inpaint_running;
                actions = actions.push(
                    button(text(if is_downloading { "Downloading…" } else { "Download" }).size(11))
                        .on_press_maybe(
                            (!busy).then_some(Message::DownloadInpaintModel(m.id.to_string())),
                        )
                        .padding([5, 12])
                        .style(theme::glass_button),
                );
            }
            if let Some(ref p) = m.installed_path {
                actions = actions.push(
                    button(text("Delete").size(11))
                        .on_press(Message::DeleteInpaintModel(p.clone()))
                        .padding([5, 11])
                        .style(theme::glass_button),
                );
            }

            let size_label = if is_installed {
                format!("{} · {}", format_bytes(m.installed_bytes), m.speed_hint)
            } else {
                format!("{} · {} (not downloaded)", m.approx_size, m.speed_hint)
            };
            let is_recommended = m.id == recommended_inpaint;

            container(
                row![
                    container(Space::new().width(8).height(8)).style(move |_| {
                        container::Style {
                            background: Some(iced::Background::Color(dot_col)),
                            border: iced::Border {
                                radius: 999.0.into(),
                                ..Default::default()
                            },
                            ..Default::default()
                        }
                    }),
                    column![
                        row![
                            text(m.label).size(13).color(Color::WHITE),
                            if is_recommended {
                                Element::from(
                                    container(text("Recommended").size(10).color(Color::WHITE))
                                        .padding([2, 8])
                                        .style(theme::glass_capsule),
                                )
                            } else {
                                Space::new().width(0).into()
                            },
                            text(size_label).size(11).color(theme::TEXT_SECONDARY),
                        ]
                        .spacing(10)
                        .align_y(Alignment::Center),
                        text(m.desc).size(11).color(theme::TEXT_MUTED),
                    ]
                    .spacing(2)
                    .width(Length::Fill),
                    actions,
                ]
                .spacing(12)
                .align_y(Alignment::Center)
                .padding(12),
            )
            .width(Length::Fill)
            .style(theme::inset_card)
            .into()
        };

        let unused_inpaint: Vec<&InpaintModelInfo> = self
            .inpaint_models
            .iter()
            .filter(|m| m.id != self.selected_inpaint_model && m.installed_path.is_some())
            .collect();
        let unused_inpaint_bytes: u64 = unused_inpaint.iter().map(|m| m.installed_bytes).sum();
        let mut inpaint_header = row![
            text("INPAINTING MODELS").size(10).color(theme::TEXT_MUTED),
            Space::new().width(Length::Fill),
        ]
        .align_y(Alignment::Center);
        if !unused_inpaint.is_empty() {
            inpaint_header = inpaint_header.push(
                button(
                    text(format!(
                        "Clean Unused ({})",
                        format_bytes(unused_inpaint_bytes)
                    ))
                    .size(10),
                )
                .on_press(Message::CleanUnusedInpaintModels)
                .padding([4, 9])
                .style(theme::segment_button(false)),
            );
        }
        inpaint_header = inpaint_header.push(
            button(text("Refresh").size(10))
                .on_press(Message::RefreshInpaintModels)
                .padding([4, 9])
                .style(theme::segment_button(false)),
        );
        let mut inpaint_col = column![
            inpaint_header,
            text("Neural models for the AI infill mode. The generated backfill plate is rendered only when AI mode is active.")
                .size(11)
                .color(theme::TEXT_SECONDARY),
        ]
        .spacing(8);
        for m in &self.inpaint_models {
            inpaint_col = inpaint_col.push(render_inpaint_row(m));
        }

        let mut body = column![
            container(
                column![
                    text("ENVIRONMENT").size(10).color(theme::TEXT_MUTED),
                    info_kv("Depth Runner", runner_status),
                    info_kv("Inpaint Runner", inpaint_runner_status),
                    info_kv("Hardware", self.hw_profile.label.clone()),
                    info_kv("Auto-Recom. Depth", self.hw_profile.recommended_model.to_string()),
                    info_kv("Active Depth", self.selected_depth_model.clone()),
                    info_kv(
                        "Active Inpaint",
                        format!(
                            "{} ({})",
                            self.selected_inpaint_label(),
                            self.selected_inpaint_model
                        ),
                    ),
                    info_kv("Cache Directory", cache_dir.to_string_lossy().into_owned()),
                    info_kv("Total Cached Size", total_sz),
                ]
                .spacing(6)
                .padding(14),
            )
            .width(Length::Fill)
            .style(theme::inset_card),
        ]
        .spacing(12);

        if let Some(ref dl_id) = self.downloading_model {
            const SPIN: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
            let spin = SPIN[self.spinner_frame % SPIN.len()];
            body = body.push(
                container(
                    column![
                        row![
                            text(format!("{spin}  Downloading {dl_id} — {}", self.depth_stage))
                                .size(12)
                                .color(Color::WHITE),
                            Space::new().width(Length::Fill),
                            text(format!("{:.0}%", self.depth_progress))
                                .size(11)
                                .color(theme::TEXT_SECONDARY),
                        ],
                        progress_bar(0.0..=100.0, self.depth_progress)
                            .length(Length::Fill)
                            .girth(Length::Fixed(6.0))
                            .style(theme::apple_progress_bar),
                    ]
                    .spacing(6)
                    .padding(12),
                )
                .width(Length::Fill)
                .style(theme::glass_panel),
            );
        }

        body = body.push(models_col).push(inpaint_col).push(
            container(
                column![
                    text("LICENSE NOTICE").size(10).color(theme::TEXT_MUTED),
                    text(
                        "pr² source code is licensed under MIT. Optional external Apple Depth Pro 2 weights remain governed by Apple's Research-Only LICENSE_MODEL. Optional inpainting weights: LaMa (Apache-2.0) and MI-GAN (MIT); downloaded directly to your local cache."
                    )
                    .size(11)
                    .color(theme::TEXT_SECONDARY),
                ]
                .spacing(4)
                .padding(12),
            )
            .width(Length::Fill)
            .style(theme::inset_card),
        );

        container(
            column![
                toolbar,
                scrollable(
                    container(body)
                        .padding(Padding::new(0.0).left(left_pad).right(14).bottom(24))
                        .width(Length::Fill),
                )
                .height(Length::Fill),
            ]
            .spacing(6),
        )
        .width(Length::Fill)
        .height(Length::Fill)
        .style(theme::grid_backdrop)
        .into()
    }
}

fn sidebar_row<'a>(
    label: impl Into<String>,
    icon: Option<icons::SidebarIcon>,
    active: bool,
    nav: NavPage,
) -> Element<'a, Message> {
    let mut r = row![].spacing(8).width(Length::Fill).align_y(Alignment::Center);
    if let Some(ic) = icon {
        r = r.push(icons::sidebar_icon(ic, active));
    }
    r = r.push(text(label.into()).size(12.5));
    button(r)
        .on_press(Message::Navigate(nav))
        .padding([6, 10])
        .width(Length::Fill)
        .style(theme::sidebar_item(active))
        .into()
}

fn collapsible_section<'a>(
    title: &'a str,
    open: bool,
    section: InspectorSection,
    body: Element<'a, Message>,
) -> Element<'a, Message> {
    let chevron = if open { "▾" } else { "▸" };
    let header = button(
        row![
            text(chevron).size(10).color(theme::TEXT_MUTED),
            text(title).size(10).color(theme::TEXT_SECONDARY),
            Space::new().width(Length::Fill),
        ]
        .spacing(6)
        .align_y(Alignment::Center),
    )
    .on_press(Message::ToggleInspectorSection(section))
    .padding([4, 2])
    .width(Length::Fill)
    .style(theme::sidebar_item(false));

    let mut col = column![header].spacing(if open { 10 } else { 0 });
    if open {
        col = col.push(body);
    }
    container(col.padding([8, 12]))
        .width(Length::Fill)
        .style(theme::inset_card)
        .into()
}

fn seg_pill<'a>(label: &'a str, active: bool, msg: Message) -> Element<'a, Message> {
    button(text(label).size(11))
        .on_press(msg)
        .padding([5, 11])
        .style(theme::segment_button(active))
        .into()
}

/// Segment pill with a hover tooltip explaining what the option does.
fn tip_pill<'a>(label: &'a str, active: bool, msg: Message, tip: &'static str) -> Element<'a, Message> {
    tooltip(
        seg_pill(label, active, msg),
        container(text(tip).size(11).color(theme::TEXT_PRIMARY))
            .max_width(300)
            .padding([8, 10])
            .style(theme::glass_capsule),
        tooltip::Position::Bottom,
    )
    .gap(6)
    .into()
}

fn thin_slider<'a>(
    label: &'a str,
    val_text: String,
    range: std::ops::RangeInclusive<f32>,
    value: f32,
    step: f32,
    on_change: fn(f32) -> Message,
) -> Element<'a, Message> {
    column![
        row![
            text(label).size(11).color(theme::TEXT_PRIMARY),
            Space::new().width(Length::Fill),
            text(val_text).size(11).color(theme::TEXT_SECONDARY),
        ],
        slider(range, value, on_change)
            .step(step)
            .style(theme::apple_slider),
    ]
    .spacing(3)
    .into()
}

fn info_kv<'a>(k: &'a str, v: String) -> Element<'a, Message> {
    row![
        text(k).size(11).color(theme::TEXT_MUTED),
        Space::new().width(Length::Fill),
        text(v).size(11).color(theme::TEXT_PRIMARY),
    ]
    .into()
}

fn send_ipc_command(cmd: &DaemonCommand) -> anyhow::Result<Option<String>> {
    #[cfg(unix)]
    {
        use std::os::unix::net::UnixStream;
        let mut stream = UnixStream::connect(ipc_endpoint())?;
        stream.set_read_timeout(Some(Duration::from_millis(350)))?;
        let line = serde_json::to_string(cmd)?;
        writeln!(stream, "{line}")?;
        stream.flush()?;
        let mut resp = String::new();
        let mut reader = BufReader::new(stream);
        let _ = reader.read_line(&mut resp);
        Ok(if resp.trim().is_empty() {
            None
        } else {
            Some(resp)
        })
    }
    #[cfg(not(unix))]
    {
        let _ = cmd;
        anyhow::bail!("Windows Named Pipe IPC client not wired yet")
    }
}

async fn query_daemon_status() -> Option<DaemonStatus> {
    let resp = send_ipc_command(&DaemonCommand::GetStatus).ok()??;
    serde_json::from_str(resp.trim()).ok()
}

fn find_python_runner(script_rel: &str) -> Option<(PathBuf, PathBuf)> {
    let mut script_candidates = vec![PathBuf::from(script_rel)];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            script_candidates.push(p.join(script_rel));
            script_candidates.push(p.join("../..").join(script_rel));
            script_candidates.push(p.join("../../..").join(script_rel));
        }
    }
    script_candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(script_rel));
    let script = script_candidates.into_iter().find(|p| p.is_file())?;

    let mut py_candidates = Vec::new();
    if let Ok(env_py) = std::env::var("PR2_PYTHON") {
        py_candidates.push(PathBuf::from(env_py));
    }
    let venv_rel = if cfg!(windows) {
        ".venv/Scripts/python.exe"
    } else {
        ".venv/bin/python"
    };
    py_candidates.push(PathBuf::from(venv_rel));
    if let Ok(exe) = std::env::current_exe() {
        if let Some(p) = exe.parent() {
            py_candidates.push(p.join(venv_rel));
            py_candidates.push(p.join("../..").join(venv_rel));
        }
    }
    py_candidates.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").join(venv_rel));

    let python = py_candidates
        .into_iter()
        .find(|p| p.is_file())
        .unwrap_or_else(|| PathBuf::from(if cfg!(windows) { "python" } else { "python3" }));

    Some((python, script))
}

fn find_depth_pro2_runner() -> Option<(PathBuf, PathBuf)> {
    find_python_runner("scripts/depth_pro2_export.py")
}

fn find_inpaint_runner() -> Option<(PathBuf, PathBuf)> {
    find_python_runner("scripts/inpaint_backfill.py")
}

async fn run_depth_pro2_job(
    python: PathBuf,
    script: PathBuf,
    model_name: String,
    max_depth_dim: u32,
    progress_file: PathBuf,
    scene: Arc<SceneAsset>,
    job_dir: PathBuf,
) -> anyhow::Result<(
    SceneAsset,
    Option<(PathBuf, PathBuf)>,
    Option<(PathBuf, PathBuf)>,
)> {
    tokio::task::spawn_blocking({
        let scene = Arc::clone(&scene);
        let job_dir = job_dir.clone();
        move || -> anyhow::Result<()> {
            std::fs::create_dir_all(&job_dir)?;
            if scene.layers.len() >= 2 {
                let bg = &scene.layers[0];
                let fg = &scene.layers[1];
                let bg_img = image::RgbaImage::from_raw(bg.width, bg.height, bg.color_rgba.clone())
                    .ok_or_else(|| anyhow::anyhow!("Invalid BG buffer"))?;
                let fg_img = image::RgbaImage::from_raw(fg.width, fg.height, fg.color_rgba.clone())
                    .ok_or_else(|| anyhow::anyhow!("Invalid FG buffer"))?;
                bg_img.save(job_dir.join("bg_color.png"))?;
                fg_img.save(job_dir.join("fg_color.png"))?;
            } else if let Some(l0) = scene.layers.first() {
                let img = image::RgbaImage::from_raw(l0.width, l0.height, l0.color_rgba.clone())
                    .ok_or_else(|| anyhow::anyhow!("Invalid layer buffer"))?;
                img.save(job_dir.join("color.png"))?;
            }
            Ok(())
        }
    })
    .await??;

    let mut cmd = tokio::process::Command::new(&python);
    cmd.env("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        .arg(&script)
        .arg("--model")
        .arg(&model_name)
        .arg("--max-size")
        .arg(max_depth_dim.to_string())
        .arg("--progress-file")
        .arg(&progress_file);

    let is_two_layer = scene.layers.len() >= 2;
    if is_two_layer {
        cmd.arg("--bg")
            .arg(job_dir.join("bg_color.png"))
            .arg("--fg")
            .arg(job_dir.join("fg_color.png"))
            .arg("--out-dir")
            .arg(&job_dir);
    } else {
        cmd.arg("--input")
            .arg(job_dir.join("color.png"))
            .arg("--out-depth")
            .arg(job_dir.join("depth.png"));
        if scene.layers.first().is_some_and(|l| l.is_foreground) {
            cmd.arg("--foreground");
        }
    }

    let output = cmd.output().await?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        if let Some(msg) = stderr
            .lines()
            .find_map(|l| l.trim().strip_prefix("PR2_USER_ERROR:"))
        {
            anyhow::bail!("{}", msg.trim());
        }
        let tail: String = stderr
            .lines()
            .rev()
            .take(3)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ");
        anyhow::bail!("{}", if tail.is_empty() { "depth_pro2_export.py failed".into() } else { tail });
    }

    let estimated_fov_deg = String::from_utf8_lossy(&output.stdout)
        .lines()
        .find_map(|l| l.strip_prefix("FOV_Y_DEG="))
        .and_then(|v| v.trim().parse::<f32>().ok())
        .map(|f| f.clamp(16.0, 82.0));

    let mut out_layers = Vec::new();
    let (bg_paths, fg_paths) = if is_two_layer {
        let bc = job_dir.join("bg_color.png");
        let bd = job_dir.join("bg_depth.png");
        let fc = job_dir.join("fg_color.png");
        let fd = job_dir.join("fg_depth.png");
        out_layers.push(load_layer_pair(
            &scene.layers[0].name,
            &bc,
            &bd,
            DepthEncoding::KantaiRg16,
            false,
        )?);
        out_layers.push(load_layer_pair(
            &scene.layers[1].name,
            &fc,
            &fd,
            DepthEncoding::KantaiRg16,
            true,
        )?);
        (Some((bc, bd)), Some((fc, fd)))
    } else {
        let c = job_dir.join("color.png");
        let d = job_dir.join("depth.png");
        let is_fg = scene.layers.first().is_some_and(|l| l.is_foreground);
        let name = scene
            .layers
            .first()
            .map(|l| l.name.clone())
            .unwrap_or_else(|| "Layer 0".into());
        out_layers.push(load_layer_pair(name, &c, &d, DepthEncoding::KantaiRg16, is_fg)?);
        if is_fg {
            (None, Some((c, d)))
        } else {
            (Some((c, d)), None)
        }
    };

    Ok((
        SceneAsset {
            name: scene.name.clone(),
            layers: out_layers,
            estimated_fov_deg,
            ai_backfill: None,
        },
        bg_paths,
        fg_paths,
    ))
}

async fn run_inpaint_job(
    python: PathBuf,
    script: PathBuf,
    model_id: String,
    layer: Arc<LayerAsset>,
    job_dir: PathBuf,
    progress_file: PathBuf,
) -> anyhow::Result<LayerAsset> {
    tokio::task::spawn_blocking({
        let layer = Arc::clone(&layer);
        let job_dir = job_dir.clone();
        move || -> anyhow::Result<()> {
            std::fs::create_dir_all(&job_dir)?;
            let color =
                image::RgbaImage::from_raw(layer.width, layer.height, layer.color_rgba.clone())
                    .ok_or_else(|| anyhow::anyhow!("Invalid layer color buffer"))?;
            color.save(job_dir.join("inpaint_color.png"))?;
            let depth =
                image::RgbaImage::from_raw(layer.width, layer.height, layer.depth_rg16.clone())
                    .ok_or_else(|| anyhow::anyhow!("Invalid layer depth buffer"))?;
            depth.save(job_dir.join("inpaint_depth.png"))?;
            Ok(())
        }
    })
    .await??;

    let out_color = job_dir.join("ai_color.png");
    let out_depth = job_dir.join("ai_depth.png");
    let output = tokio::process::Command::new(&python)
        .arg(&script)
        .arg("--model")
        .arg(&model_id)
        .arg("--color")
        .arg(job_dir.join("inpaint_color.png"))
        .arg("--depth")
        .arg(job_dir.join("inpaint_depth.png"))
        .arg("--out-color")
        .arg(&out_color)
        .arg("--out-depth")
        .arg(&out_depth)
        .arg("--progress-file")
        .arg(&progress_file)
        .output()
        .await?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: String = stderr
            .lines()
            .rev()
            .take(3)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ");
        anyhow::bail!(
            "{}",
            if tail.is_empty() {
                "inpaint_backfill.py failed".into()
            } else {
                tail
            }
        );
    }

    let layer = load_layer_pair(
        format!("AI Backfill ({model_id})"),
        &out_color,
        &out_depth,
        DepthEncoding::KantaiRg16,
        false,
    )?;
    Ok(layer)
}

fn main() -> iced::Result {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn")).init();
    iced::application(Pr2App::new, Pr2App::update, Pr2App::view)
        .title("pr²")
        .theme(Theme::Dark)
        .subscription(Pr2App::subscription)
        .window_size((1360.0, 820.0))
        .run()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_image_extension_filtering() {
        assert!(is_supported_local_image(Path::new("photo.JPG")));
        assert!(is_supported_local_image(Path::new("wallpaper.WebP")));
        assert!(is_supported_local_image(Path::new("scan.TIFF")));
        assert!(is_supported_local_image(Path::new("anim.gif")));
        assert!(is_supported_local_image(Path::new("icon.bmp")));
        assert!(!is_supported_local_image(Path::new("notes.txt")));
        assert!(!is_supported_local_image(Path::new("archive.zip")));
        assert!(!is_supported_local_image(Path::new("noext")));
    }

    #[test]
    fn local_image_batch_decode_and_snapshot_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "pr2-local-import-test-{}",
            std::time::SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let src = image::RgbImage::from_fn(320, 180, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        });
        let png_path = dir.join("b_second.png");
        let bmp_path = dir.join("a_first.bmp");
        let jpg_path = dir.join("c_third.jpg");
        let txt_path = dir.join("ignore.txt");
        src.save(&png_path).unwrap();
        src.save(&bmp_path).unwrap();
        src.save(&jpg_path).unwrap();
        std::fs::write(&txt_path, b"not an image").unwrap();
        std::fs::create_dir_all(dir.join("subfolder.png")).unwrap();

        let scanned = scan_folder_images(&dir);
        assert_eq!(scanned, vec![bmp_path.clone(), png_path.clone(), jpg_path.clone()]);

        let (items, selected, result) = build_local_import_batch(&scanned);
        assert_eq!(items.len(), 3);
        assert_eq!(selected, 0);
        assert_eq!(items[0].name, "a_first.bmp");
        let scene = result.expect("first bmp decodes");
        assert_eq!(scene.layers.len(), 1);
        assert!(!scene.has_real_depth());
        assert_eq!((scene.layers[0].width, scene.layers[0].height), (320, 180));

        // Corrupt first path falls back to a decodable sibling and still keeps valid thumbs.
        let corrupt = dir.join("0_corrupt.png");
        std::fs::write(&corrupt, b"broken bytes").unwrap();
        let mut mixed = vec![corrupt];
        mixed.extend(scanned.clone());
        let (items2, _, result2) = build_local_import_batch(&mixed);
        assert!(result2.is_ok());
        assert_eq!(items2.len(), 3);

        // Snapshot produces real color+depth PNGs that load via DepthEncoding::Auto.
        let snap = snapshot_scene_for_history(&scene, &None, &None, RenderParams::default())
            .expect("snapshot ok");
        assert!(snap.bg_color.as_ref().unwrap().is_file());
        assert!(snap.bg_depth.as_ref().unwrap().is_file());
        let layer = load_layer_pair(
            "Local Image",
            snap.bg_color.as_ref().unwrap(),
            snap.bg_depth.as_ref().unwrap(),
            DepthEncoding::Auto,
            false,
        )
        .expect("snapshot loads as color+depth pair");
        assert_eq!((layer.width, layer.height), (320, 180));
        assert!(layer.depth_f32.iter().all(|d| (*d - 0.5).abs() < 0.01));

        let cmd = DaemonCommand::SetScenePair {
            bg_color: snap.bg_color.clone(),
            bg_depth: snap.bg_depth.clone(),
            fg_color: snap.fg_color.clone(),
            fg_depth: snap.fg_depth.clone(),
            ai_color: snap.ai_color.clone(),
            ai_depth: snap.ai_depth.clone(),
            encoding: DepthEncoding::Auto,
            params: RenderParams::default(),
        };
        let json = serde_json::to_string(&cmd).unwrap();
        assert!(json.contains("\"cmd\":\"set_scene_pair\""));

        if let Some(p) = snap.bg_color.as_ref().and_then(|p| p.parent()) {
            let _ = std::fs::remove_dir_all(p);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "spawns pr2-daemon on the live desktop session; run explicitly"]
    fn live_ipc_applies_flat_snapshot_scene() {
        let rgba = image::RgbaImage::from_fn(640, 360, |x, y| {
            image::Rgba([(x % 256) as u8, (y % 256) as u8, 200, 255])
        });
        let raw = rgba.into_raw();
        let scene = SceneAsset {
            name: "local_import_e2e.png".to_string(),
            layers: vec![LayerAsset::from_flat_image("Local Image", 640, 360, raw)],
            estimated_fov_deg: None,
            ai_backfill: None,
        };
        let snap = snapshot_scene_for_history(&scene, &None, &None, RenderParams::default())
            .expect("snapshot ok");
        let cmd = DaemonCommand::SetScenePair {
            bg_color: snap.bg_color.clone(),
            bg_depth: snap.bg_depth.clone(),
            fg_color: snap.fg_color.clone(),
            fg_depth: snap.fg_depth.clone(),
            ai_color: snap.ai_color.clone(),
            ai_depth: snap.ai_depth.clone(),
            encoding: DepthEncoding::Auto,
            params: RenderParams::default(),
        };

        // Ensure no stale daemon is bound before starting our own.
        let _ = send_ipc_command(&DaemonCommand::Shutdown);
        std::thread::sleep(Duration::from_millis(1500));

        let daemon_bin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/debug/pr2-daemon")
            .canonicalize()
            .expect("pr2-daemon built at target/debug/pr2-daemon");
        let mut child = std::process::Command::new(&daemon_bin)
            .args([
                "--tech",
                "mesh",
                "--proj",
                "perspective",
                "--infill",
                "telea",
                "--fps",
                "60",
            ])
            .spawn()
            .expect("spawn pr2-daemon");

        let mut delivered = false;
        for _ in 0..75 {
            if send_ipc_command(&cmd).is_ok() {
                delivered = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(400));
        }
        assert!(delivered, "SetScenePair IPC never reached daemon");

        let mut matched = false;
        for _ in 0..40 {
            if let Ok(Some(resp)) = send_ipc_command(&DaemonCommand::GetStatus) {
                if let Ok(st) = serde_json::from_str::<DaemonStatus>(resp.trim()) {
                    if st.scene_name == "Custom Scene" && st.splat_count > 0 {
                        matched = true;
                        break;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(250));
        }

        let _ = send_ipc_command(&DaemonCommand::Shutdown);
        let mut exit_status = None;
        for _ in 0..60 {
            if let Ok(Some(s)) = child.try_wait() {
                exit_status = Some(s);
                break;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        if exit_status.is_none() {
            let _ = child.kill();
        }
        assert!(matched, "daemon did not load imported scene via SetScenePair");
        assert!(
            exit_status.map(|s| s.success()).unwrap_or(false),
            "daemon did not exit cleanly after restore"
        );

        if let Some(p) = snap.bg_color.as_ref().and_then(|p| p.parent()) {
            let _ = std::fs::remove_dir_all(p);
        }
    }
}
