use anyhow::{Context, Result};
use pr2_core::{
    DaemonCommand, DaemonStatus, DepthEncoding, FreeCamera, InfillMode, ParallaxCamera,
    ProjectionMode, RenderParams, SceneAsset, SplatTech, build_demo_scene, ipc_endpoint,
    load_3dgs_ply, load_layer_pair,
};
use pr2_platform::{DesktopHost, PlatformDesktopHost, PowerState};
use pr2_render::{Pr2Renderer, verify_gpu_pipelines_for_scene};
#[cfg(unix)]
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

struct CliArgs {
    verify_gpu: bool,
    width: Option<u32>,
    height: Option<u32>,
    params: RenderParams,
    bg_color: Option<PathBuf>,
    bg_depth: Option<PathBuf>,
    fg_color: Option<PathBuf>,
    fg_depth: Option<PathBuf>,
    fg_ply: Option<PathBuf>,
}

fn parse_args() -> CliArgs {
    let mut args = std::env::args().skip(1);
    let mut out = CliArgs {
        verify_gpu: false,
        width: None,
        height: None,
        params: RenderParams::default(),
        bg_color: None,
        bg_depth: None,
        fg_color: None,
        fg_depth: None,
        fg_ply: None,
    };

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--verify-gpu" => out.verify_gpu = true,
            "--tech" | "--mode" => {
                if let Some(t) = args.next().and_then(|s| SplatTech::from_cli(&s)) {
                    out.params.tech = t;
                }
            }
            "--proj" => {
                if let Some(p) = args.next().and_then(|s| ProjectionMode::from_cli(&s)) {
                    out.params.projection = p;
                }
            }
            "--infill" => {
                if let Some(i) = args.next().and_then(|s| InfillMode::from_cli(&s)) {
                    out.params.infill = i;
                }
            }
            "--fps" => {
                if let Some(s) = args.next() {
                    let lower = s.to_ascii_lowercase();
                    if lower == "uncapped" || lower == "max" {
                        out.params.target_fps = 9999;
                    } else if let Ok(v) = s.parse::<u32>() {
                        out.params.target_fps = if v == 0 {
                            0
                        } else if v >= 9999 {
                            9999
                        } else {
                            v.clamp(10, 240)
                        };
                    }
                }
            }
            "--strength" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<f32>().ok()) {
                    out.params.strength = v.clamp(0.0, 0.15);
                }
            }
            "--breathing" => {
                if let Some(v) = args.next().and_then(|s| s.parse::<f32>().ok()) {
                    out.params.breathing = v.clamp(0.0, 1.0);
                }
            }
            "--ss-dof" => out.params.ss_dof = true,
            "--bg-color" => out.bg_color = args.next().map(PathBuf::from),
            "--bg-depth" => out.bg_depth = args.next().map(PathBuf::from),
            "--color" | "--fg-color" => out.fg_color = args.next().map(PathBuf::from),
            "--depth" | "--fg-depth" => out.fg_depth = args.next().map(PathBuf::from),
            "--fg-ply" => {
                out.fg_ply = args.next().map(PathBuf::from);
                if out.fg_ply.is_some() {
                    out.params.fg_3d_enabled = true;
                }
            }
            "--width" => out.width = args.next().and_then(|s| s.parse::<u32>().ok()),
            "--height" => out.height = args.next().and_then(|s| s.parse::<u32>().ok()),
            _ => {}
        }
    }
    out
}

fn load_scene_from_paths(
    bg_color: Option<PathBuf>,
    bg_depth: Option<PathBuf>,
    fg_color: Option<PathBuf>,
    fg_depth: Option<PathBuf>,
    ai_color: Option<PathBuf>,
    ai_depth: Option<PathBuf>,
    fg_ply: Option<PathBuf>,
    encoding: DepthEncoding,
) -> Result<SceneAsset> {
    let fg_3d = fg_ply.and_then(|p| match load_3dgs_ply(&p) {
        Ok(asset) => Some(asset),
        Err(err) => {
            log::warn!("Failed to load 3DGS foreground PLY {}: {err:#}", p.display());
            None
        }
    });
    let mut layers = Vec::new();
    if let (Some(c), Some(d)) = (bg_color, bg_depth) {
        layers.push(load_layer_pair("Background", &c, &d, encoding, false)?);
    }
    if let (Some(c), Some(d)) = (fg_color, fg_depth) {
        let is_fg = !layers.is_empty();
        layers.push(load_layer_pair(
            if is_fg { "Foreground" } else { "Layer 0" },
            &c,
            &d,
            encoding,
            is_fg,
        )?);
    }
    if layers.is_empty() {
        let mut demo = build_demo_scene();
        demo.fg_3d = fg_3d;
        Ok(demo)
    } else {
        let ai_backfill = match (ai_color, ai_depth) {
            (Some(c), Some(d)) => load_layer_pair(
                "AI Backfill",
                &c,
                &d,
                DepthEncoding::KantaiRg16,
                false,
            )
            .ok()
            .map(|layer| pr2_core::AiBackfill {
                layer,
                model_id: "ai".to_string(),
            }),
            _ => None,
        };
        Ok(SceneAsset {
            name: "Custom Scene".to_string(),
            layers,
            estimated_fov_deg: None,
            ai_backfill,
            fg_3d,
        })
    }
}

#[cfg(unix)]
fn spawn_ipc_server(
    tx: mpsc::Sender<(DaemonCommand, Option<mpsc::Sender<DaemonStatus>>)>,
) -> Result<()> {
    use std::os::unix::net::UnixListener;

    let path = ipc_endpoint();
    let _ = std::fs::remove_file(path);
    let listener = UnixListener::bind(path)
        .with_context(|| format!("Failed to bind IPC socket {path}"))?;
    log::info!("IPC listening on {path}");

    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut reader = BufReader::new(match stream.try_clone() {
                Ok(s) => s,
                Err(_) => continue,
            });
            let mut writer = stream;
            let mut line = String::new();
            if reader.read_line(&mut line).is_ok() && !line.trim().is_empty() {
                if let Ok(cmd) = serde_json::from_str::<DaemonCommand>(line.trim()) {
                    let wants_status = matches!(cmd, DaemonCommand::GetStatus);
                    if wants_status {
                        let (rtx, rrx) = mpsc::channel();
                        let _ = tx.send((cmd, Some(rtx)));
                        if let Ok(status) = rrx.recv_timeout(Duration::from_millis(500)) {
                            let _ = writeln!(
                                writer,
                                "{}",
                                serde_json::to_string(&status).unwrap_or_default()
                            );
                        }
                    } else {
                        let _ = tx.send((cmd, None));
                        let _ = writeln!(writer, "{{\"ok\":true}}");
                    }
                }
            }
        }
    });
    Ok(())
}

#[cfg(windows)]
fn spawn_ipc_server(
    tx: mpsc::Sender<(DaemonCommand, Option<mpsc::Sender<DaemonStatus>>)>,
) -> Result<()> {
    let pipe = ipc_endpoint();
    pr2_platform::spawn_named_pipe_server(pipe, move |line| {
        let cmd = serde_json::from_str::<DaemonCommand>(line).ok()?;
        let wants_status = matches!(cmd, DaemonCommand::GetStatus);
        if wants_status {
            let (rtx, rrx) = mpsc::channel();
            let _ = tx.send((cmd, Some(rtx)));
            let status = rrx.recv_timeout(Duration::from_millis(500)).ok()?;
            serde_json::to_string(&status).ok()
        } else {
            let _ = tx.send((cmd, None));
            Some("{\"ok\":true}".to_string())
        }
    })?;
    log::info!("IPC listening on {pipe}");
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn spawn_ipc_server(
    _tx: mpsc::Sender<(DaemonCommand, Option<mpsc::Sender<DaemonStatus>>)>,
) -> Result<()> {
    Ok(())
}

fn run_daemon(args: CliArgs) -> Result<()> {
    #[cfg(windows)]
    {
        if pr2_platform::send_named_pipe_request(ipc_endpoint(), r#"{"cmd":"shutdown"}"#).is_ok() {
            log::info!("Requested existing pr2-daemon to shut down");
            std::thread::sleep(Duration::from_millis(150));
        }
    }

    let (ipc_tx, ipc_rx): (
        mpsc::Sender<(DaemonCommand, Option<mpsc::Sender<DaemonStatus>>)>,
        Receiver<(DaemonCommand, Option<mpsc::Sender<DaemonStatus>>)>,
    ) = mpsc::channel();
    spawn_ipc_server(ipc_tx)?;

    let mut host = PlatformDesktopHost::new()?;
    let (width, height) = host.drawable_size();
    let monitor_viewports = host.monitor_viewports();
    log::info!(
        "Desktop wallpaper host ready: {}x{}, monitors={:?} (tech={}, proj={}, infill={})",
        width,
        height,
        monitor_viewports,
        args.params.tech.as_cli(),
        args.params.projection.as_cli(),
        args.params.infill.as_cli(),
    );

    let instance = wgpu::Instance::default();
    let surface = unsafe {
        instance.create_surface_unsafe(
            wgpu::SurfaceTargetUnsafe::from_window(&host)
                .context("Failed to create raw surface target")?,
        )
    }
    .context("Failed to create wgpu desktop surface")?;

    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::LowPower,
        compatible_surface: Some(&surface),
        force_fallback_adapter: false,
    }))
    .context("No compatible GPU adapter found")?;

    let info = adapter.get_info();
    log::info!("Using GPU adapter: {} ({:?})", info.name, info.backend);

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("pr2_daemon_device"),
        required_limits: wgpu::Limits::default().using_resolution(adapter.limits()),
        ..Default::default()
    }))
    .context("Failed to open GPU device")?;

    let caps = surface.get_capabilities(&adapter);
    let format = caps
        .formats
        .iter()
        .copied()
        .find(|f| f.is_srgb())
        .unwrap_or(caps.formats[0]);

    let pick_present_mode = |fps_cap: u32| -> wgpu::PresentMode {
        if fps_cap >= 9999 {
            if caps.present_modes.contains(&wgpu::PresentMode::Immediate) {
                wgpu::PresentMode::Immediate
            } else if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
                wgpu::PresentMode::Mailbox
            } else {
                wgpu::PresentMode::Fifo
            }
        } else {
            wgpu::PresentMode::Fifo
        }
    };
    let mut current_present_mode = pick_present_mode(args.params.target_fps);

    let mut config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width,
        height,
        present_mode: current_present_mode,
        alpha_mode: caps.alpha_modes[0],
        view_formats: vec![],
        desired_maximum_frame_latency: 1,
    };
    surface.configure(&device, &config);

    let mut renderer = Pr2Renderer::new(&device, format);
    let mut current_scene = load_scene_from_paths(
        args.bg_color,
        args.bg_depth,
        args.fg_color,
        args.fg_depth,
        None,
        None,
        args.fg_ply,
        DepthEncoding::Auto,
    )?;
    renderer.upload_scene(
        &device,
        &queue,
        &current_scene,
        args.params.infill,
        args.params.ai_infill,
        args.params.fg_3d_enabled,
    );

    let mut params = args.params;
    params.camera_mode = pr2_core::CameraMode::Wallpaper;
    let mut camera = ParallaxCamera::default();
    let free_cam = FreeCamera::default();
    let mut manual_pause = false;
    let mut dirty = true;
    let mut last_tick = Instant::now();
    let mut last_render = Instant::now();

    loop {
        host.pump_events();

        while let Ok((cmd, reply)) = ipc_rx.try_recv() {
            match cmd {
                DaemonCommand::UpdateParams { params: p } => {
                    let infill_changed = p.infill != params.infill
                        || p.ai_infill != params.ai_infill
                        || p.fg_3d_enabled != params.fg_3d_enabled;
                    params = p;
                    params.camera_mode = pr2_core::CameraMode::Wallpaper;
                    if infill_changed {
                        renderer.upload_scene(
                            &device,
                            &queue,
                            &current_scene,
                            params.infill,
                            params.ai_infill,
                            params.fg_3d_enabled,
                        );
                    }
                    dirty = true;
                }
                DaemonCommand::SetScenePair {
                    bg_color,
                    bg_depth,
                    fg_color,
                    fg_depth,
                    ai_color,
                    ai_depth,
                    fg_ply,
                    encoding,
                    params: p,
                } => {
                    params = p;
                    params.camera_mode = pr2_core::CameraMode::Wallpaper;
                    match load_scene_from_paths(
                        bg_color,
                        bg_depth,
                        fg_color,
                        fg_depth,
                        ai_color,
                        ai_depth,
                        fg_ply,
                        encoding,
                    ) {
                        Ok(scene) => {
                            renderer.upload_scene(
                                &device,
                                &queue,
                                &scene,
                                params.infill,
                                params.ai_infill,
                                params.fg_3d_enabled,
                            );
                            current_scene = scene;
                            dirty = true;
                        }
                        Err(err) => log::error!("Failed to load scene via IPC: {err:#}"),
                    }
                }
                DaemonCommand::SetDemoScene { params: p } => {
                    params = p;
                    params.camera_mode = pr2_core::CameraMode::Wallpaper;
                    let demo = build_demo_scene();
                    renderer.upload_scene(
                        &device,
                        &queue,
                        &demo,
                        params.infill,
                        params.ai_infill,
                        params.fg_3d_enabled,
                    );
                    current_scene = demo;
                    dirty = true;
                }
                DaemonCommand::SetPaused { paused } => {
                    manual_pause = paused;
                    dirty = true;
                }
                DaemonCommand::GetStatus => {
                    if let Some(rtx) = reply {
                        let ps = host.query_power_state();
                        let power_paused = matches!(
                            ps,
                            PowerState::Occluded | PowerState::FullscreenApp | PowerState::Sleeping
                        );
                        let is_paused = manual_pause || power_paused;
                        let is_uncapped = params.target_fps >= 9999;
                        let base_fps = if params.target_fps == 0 {
                            host.max_refresh_rate()
                        } else {
                            params.target_fps
                        };
                        let active_fps = if is_paused {
                            0.0
                        } else if ps == PowerState::LowPower && !is_uncapped {
                            base_fps.min(15) as f32
                        } else {
                            base_fps as f32
                        };
                        let _ = rtx.send(DaemonStatus {
                            running: true,
                            paused: is_paused,
                            pause_reason: if manual_pause {
                                "manual".to_string()
                            } else {
                                ps.as_str().to_string()
                            },
                            tech: params.tech,
                            active_fps,
                            splat_count: renderer.total_splats,
                            scene_name: renderer.scene_name.clone(),
                        });
                    }
                }
                DaemonCommand::Shutdown => {
                    log::info!("Shutdown requested via IPC");
                    #[cfg(unix)]
                    let _ = std::fs::remove_file(ipc_endpoint());
                    return Ok(());
                }
            }
        }

        let power = host.query_power_state();
        if !dirty
            && (manual_pause
                || matches!(
                    power,
                    PowerState::Occluded | PowerState::FullscreenApp | PowerState::Sleeping
                ))
        {
            std::thread::sleep(Duration::from_millis(250));
            last_tick = Instant::now();
            continue;
        }

        let desired_pm = pick_present_mode(params.target_fps);
        if desired_pm != current_present_mode {
            current_present_mode = desired_pm;
            config.present_mode = desired_pm;
            surface.configure(&device, &config);
        }

        let is_uncapped = params.target_fps >= 9999;
        let target_fps = if params.target_fps == 0 {
            host.max_refresh_rate()
        } else {
            params.target_fps
        };
        let effective_fps = if power == PowerState::LowPower && !is_uncapped {
            target_fps.min(15)
        } else {
            target_fps
        };
        let effective_breathing = if power == PowerState::LowPower {
            0.0
        } else {
            params.breathing
        };

        if !is_uncapped {
            let frame_budget = Duration::from_secs_f32(1.0 / effective_fps.clamp(10, 240) as f32);
            if last_render.elapsed() < frame_budget && !dirty {
                std::thread::sleep(Duration::from_millis(1));
                continue;
            }
        }

        let dt = last_tick.elapsed().as_secs_f32();
        last_tick = Instant::now();

        let (cx, cy) = host.poll_cursor_normalized();
        camera.set_target(cx, cy);
        camera.step(dt, effective_breathing);

        if !dirty && !is_uncapped && camera.is_settled(effective_breathing) {
            std::thread::sleep(Duration::from_millis(12));
            continue;
        }

        let frame = match surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                surface.configure(&device, &config);
                continue;
            }
            Err(wgpu::SurfaceError::Timeout) => continue,
            Err(e) => {
                log::warn!("Surface error: {e:?}");
                continue;
            }
        };

        let view = frame.texture.create_view(&Default::default());
        let viewports = host.monitor_viewports();
        let offset = camera.offset(effective_breathing);
        if viewports.len() <= 1 && viewports.first().copied() == Some((0, 0, width, height)) {
            renderer.prepare_with_device(
                &device,
                &queue,
                (width, height),
                offset,
                &free_cam,
                &params,
            );
            let mut encoder = device.create_command_encoder(&Default::default());
            renderer.render_scene(&mut encoder, &view, None, true);
            queue.submit(Some(encoder.finish()));
        } else {
            for (idx, &(vx, vy, vw, vh)) in viewports.iter().enumerate() {
                renderer.prepare_with_device(
                    &device,
                    &queue,
                    (vw, vh),
                    offset,
                    &free_cam,
                    &params,
                );
                let mut encoder = device.create_command_encoder(&Default::default());
                renderer.render_scene(&mut encoder, &view, Some((vx, vy, vw, vh)), idx == 0);
                queue.submit(Some(encoder.finish()));
            }
        }
        frame.present();

        dirty = false;
        last_render = Instant::now();
    }
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = parse_args();

    if args.verify_gpu {
        let scene = load_scene_from_paths(
            args.bg_color,
            args.bg_depth,
            args.fg_color,
            args.fg_depth,
            None,
            None,
            args.fg_ply,
            DepthEncoding::Auto,
        )?;
        let w = args.width.unwrap_or(scene.layers[0].width);
        let h = args.height.unwrap_or(scene.layers[0].height);
        let report = verify_gpu_pipelines_for_scene(&scene, w, h, args.params.infill)?;
        let fps = |ms: f64| if ms > 0.0 { 1000.0 / ms } else { 0.0 };
        println!("GPU verification PASSED");
        println!("  Adapter:                {}", report.adapter_name);
        println!("  Backend:                {}", report.backend);
        println!("  Render size:            {}x{}", report.render_size.0, report.render_size.1);
        println!("  Infill mode:            {}", args.params.infill.short_label());
        println!("  Mesh triangles:         {}", report.mesh_triangles);
        println!("  3DGS splat count:       {}", report.splat_count);
        println!("  Mesh+GS cliff splats:   {}", report.cliff_splat_count);
        println!("  Mesh+GS @ 0° time:      {:.2} ms ({:.0} FPS)", report.mesh_zero_ms, fps(report.mesh_zero_ms));
        println!("  Mesh+GS tilted time:    {:.2} ms ({:.0} FPS)", report.mesh_tilted_ms, fps(report.mesh_tilted_ms));
        println!("  EWA (compute) tilted:   {:.2} ms ({:.0} FPS)", report.ewa_tilted_ms, fps(report.ewa_tilted_ms));
        println!("  2DGS (compute) tilted:  {:.2} ms ({:.0} FPS)", report.surfel_2dgs_tilted_ms, fps(report.surfel_2dgs_tilted_ms));
        println!("  Mesh+GS + SS DoF:       {:.2} ms ({:.0} FPS)", report.ss_dof_ms, fps(report.ss_dof_ms));
        println!("  Mesh+GS Free 3D orbit:  {:.2} ms ({:.0} FPS)", report.free3d_ms, fps(report.free3d_ms));
        println!("  Lit pixels:             {}", report.lit_pixels);
        return Ok(());
    }

    run_daemon(args)
}
