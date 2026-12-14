use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use crossbeam_channel::{unbounded, Receiver, Sender};
use swapface_core::{
    resize_bgr, AppConfig, AppSettingsPayload, GalleryItem, GalleryStore, HardwareCapabilities,
    HardwareReport, ImageBgr, Interpolation, LutItem, ModelItem, ProfileConfig, ProfileName,
    SettingsStore, SwapEngine, TelemetryService,
};
use swapface_video::{
    collect_hardware_capabilities, convert_gif_webp_to_mp4, list_cameras, load_image_bgr,
    probe_video_info, probe_virtual_cameras, swap_single_image, CameraInfoSummary, GifToMp4Result,
    ImageSwapRequest, ImageSwapResult, VideoInfo,
};

use crate::state::{SourceAnalysisPayload, TargetAnalysisPayload};

#[cfg(windows)]
use std::os::windows::process::CommandExt;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

pub enum WorkerCommand {
    AnalyzeSource {
        path: PathBuf,
    },
    RemoveVaultSource {
        source_id: String,
    },
    ProbeVideo {
        path: PathBuf,
        detect_thresh: f32,
    },
    SeekVideoFrame {
        path: PathBuf,
        time_s: f64,
        detect_thresh: f32,
    },
    AnalyzeTargetPhoto {
        path: PathBuf,
        detect_thresh: f32,
    },
    SwapSingleImage {
        req: ImageSwapRequest,
    },
    RefreshGallery,
    DeleteGalleryItem {
        item_id: String,
    },
    SaveSettings {
        settings: AppSettingsPayload,
    },
    SwitchProfile {
        profile: ProfileName,
    },
    RefreshTelemetry,
    RefreshCameras,
    RescanModels,
    ConvertGifToMp4 {
        input_path: PathBuf,
        output_dir: PathBuf,
    },
}

pub enum WorkerEvent {
    Initialized {
        config: AppConfig,
        engine: Arc<Mutex<SwapEngine>>,
        gallery: Arc<GalleryStore>,
        settings: AppSettingsPayload,
        profile: ProfileName,
        profile_config: ProfileConfig,
        models: Vec<ModelItem>,
        luts: Vec<LutItem>,
        hardware: HardwareReport,
        gallery_items: Vec<GalleryItem>,
        cameras: Vec<CameraInfoSummary>,
        virtual_cams: Vec<String>,
    },
    InitFailed(String),
    SourceAnalyzed(std::result::Result<SourceAnalysisPayload, String>),
    VideoProbed(std::result::Result<(VideoInfo, TargetAnalysisPayload), String>),
    VideoFrameSeeked(std::result::Result<TargetAnalysisPayload, String>),
    PhotoTargetAnalyzed(std::result::Result<TargetAnalysisPayload, String>),
    SingleImageSwapped(std::result::Result<ImageSwapResult, String>),
    GalleryLoaded(Vec<GalleryItem>),
    SettingsSaved(std::result::Result<AppSettingsPayload, String>),
    ProfileSwitched {
        profile: ProfileName,
        profile_config: ProfileConfig,
        hardware: HardwareReport,
    },
    TelemetryUpdated {
        hardware: HardwareReport,
        models: Vec<ModelItem>,
    },
    CamerasUpdated {
        cameras: Vec<CameraInfoSummary>,
        virtual_cams: Vec<String>,
    },
    ModelsUpdated(std::result::Result<Vec<ModelItem>, String>),
    GifConverted(std::result::Result<GifToMp4Result, String>),
}

pub struct WorkerHandle {
    pub tx: Sender<WorkerCommand>,
    pub rx: Receiver<WorkerEvent>,
}

pub fn spawn_worker(ctx: egui::Context) -> WorkerHandle {
    let (cmd_tx, cmd_rx) = unbounded::<WorkerCommand>();
    let (ev_tx, ev_rx) = unbounded::<WorkerEvent>();

    std::thread::Builder::new()
        .name("oswf-gui-worker".to_string())
        .spawn(move || {
            run_worker_loop(ctx, cmd_rx, ev_tx);
        })
        .expect("Failed to spawn GUI background worker");

    WorkerHandle {
        tx: cmd_tx,
        rx: ev_rx,
    }
}

fn send_event(ctx: &egui::Context, tx: &Sender<WorkerEvent>, ev: WorkerEvent) {
    let _ = tx.send(ev);
    ctx.request_repaint();
}

fn collect_models(engine: &SwapEngine) -> Vec<ModelItem> {
    let vm = engine.vram_manager();
    vm.registry()
        .list_models()
        .into_iter()
        .map(|m| {
            let loaded = vm.is_loaded(&m.id);
            m.to_schema(loaded)
        })
        .collect()
}

fn bgr_to_rgb(img: &ImageBgr) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(img.data.len());
    for px in img.data.chunks_exact(3) {
        rgb.push(px[2]);
        rgb.push(px[1]);
        rgb.push(px[0]);
    }
    rgb
}

fn extract_video_frame_bgr(ffmpeg: &Path, video_path: &Path, time_s: f64) -> Result<ImageBgr> {
    let mut cmd = std::process::Command::new(ffmpeg);
    #[cfg(windows)]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let ss = time_s.max(0.0);
    let out = cmd
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            &format!("{ss:.3}"),
            "-i",
        ])
        .arg(video_path)
        .args([
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("Failed to extract preview frame from {}", video_path.display()))?;

    if !out.status.success() || out.stdout.is_empty() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        anyhow::bail!("Preview frame extraction failed: {}", stderr.trim());
    }

    let dyn_img = image::load_from_memory(&out.stdout)
        .context("Failed to decode extracted video preview frame")?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let raw = rgb.into_raw();
    let mut bgr = Vec::with_capacity(raw.len());
    for px in raw.chunks_exact(3) {
        bgr.push(px[2]);
        bgr.push(px[1]);
        bgr.push(px[0]);
    }
    Ok(ImageBgr::new(w as usize, h as usize, bgr)?)
}

fn make_preview_payload(
    engine: &mut SwapEngine,
    frame_bgr: &ImageBgr,
    thresh: f32,
    max_w: usize,
) -> Result<TargetAnalysisPayload> {
    let target_res = engine.analyze_target(
        &frame_bgr.data,
        frame_bgr.width as u32,
        frame_bgr.height as u32,
        thresh,
    )?;

    let preview_bgr = if frame_bgr.width > max_w && frame_bgr.width > 0 {
        let nh = ((frame_bgr.height as f64 * max_w as f64) / frame_bgr.width as f64)
            .round()
            .max(2.0) as usize;
        resize_bgr(frame_bgr, max_w, nh, Interpolation::Linear)
    } else {
        frame_bgr.clone()
    };

    Ok(TargetAnalysisPayload {
        target_res,
        preview_rgb: bgr_to_rgb(&preview_bgr),
        preview_w: preview_bgr.width as u32,
        preview_h: preview_bgr.height as u32,
    })
}

fn run_worker_loop(
    ctx: egui::Context,
    cmd_rx: Receiver<WorkerCommand>,
    ev_tx: Sender<WorkerEvent>,
) {
    let config = AppConfig::load();
    let settings_store = match SettingsStore::new(&config.outputs_dir) {
        Ok(s) => s,
        Err(err) => {
            send_event(
                &ctx,
                &ev_tx,
                WorkerEvent::InitFailed(format!("Failed to load settings: {err}")),
            );
            return;
        }
    };
    let settings = settings_store.get();
    let gallery = Arc::new(GalleryStore::new(&config.outputs_dir, 200));
    let telemetry = TelemetryService::new(&config);

    let engine = match SwapEngine::from_config(config.clone()) {
        Ok(eng) => {
            eng.vram_manager().set_prefer_fp16(settings.prefer_fp16);
            Arc::new(Mutex::new(eng))
        }
        Err(err) => {
            send_event(
                &ctx,
                &ev_tx,
                WorkerEvent::InitFailed(format!("Failed to initialize SwapEngine: {err}")),
            );
            return;
        }
    };

    let caps: HardwareCapabilities = collect_hardware_capabilities(&config);
    let (profile, profile_config, models, luts) = {
        let eng = engine.lock().expect("engine lock poisoned");
        let prof_cfg = eng.vram_manager().profile();
        let mods = collect_models(&eng);
        let luts = eng.lut_cache().scan_luts(&config.luts_dir);
        (prof_cfg.name, prof_cfg, mods, luts)
    };
    let hardware = telemetry.hardware_report(&profile_config, caps.clone());
    let gallery_items = gallery.list_items();
    let cameras = list_cameras();
    let virtual_cams = probe_virtual_cameras();

    send_event(
        &ctx,
        &ev_tx,
        WorkerEvent::Initialized {
            config: config.clone(),
            engine: Arc::clone(&engine),
            gallery: Arc::clone(&gallery),
            settings,
            profile,
            profile_config,
            models,
            luts,
            hardware,
            gallery_items,
            cameras,
            virtual_cams,
        },
    );

    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            WorkerCommand::AnalyzeSource { path } => {
                let res = (|| -> Result<SourceAnalysisPayload> {
                    let img = load_image_bgr(&path)?;
                    let mut eng = engine.lock().map_err(|_| anyhow::anyhow!("Engine locked"))?;
                    let analyzed =
                        eng.analyze_source(&img.data, img.width as u32, img.height as u32)?;
                    let label = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("Face")
                        .to_string();
                    Ok(SourceAnalysisPayload {
                        label,
                        result: analyzed,
                    })
                })();
                send_event(
                    &ctx,
                    &ev_tx,
                    WorkerEvent::SourceAnalyzed(res.map_err(|e| e.to_string())),
                );
            }
            WorkerCommand::RemoveVaultSource { source_id } => {
                if let Ok(eng) = engine.lock() {
                    eng.source_vault().remove(&source_id);
                }
            }
            WorkerCommand::ProbeVideo {
                path,
                detect_thresh,
            } => {
                let res = (|| -> Result<(VideoInfo, TargetAnalysisPayload)> {
                    let ffprobe = config
                        .find_ffprobe()
                        .context("ffprobe not found in scripts/ffmpeg/bin or PATH")?;
                    let ffmpeg = config
                        .find_ffmpeg()
                        .context("ffmpeg not found in scripts/ffmpeg/bin or PATH")?;
                    let info = probe_video_info(&ffprobe, &path)?;
                    let frame = extract_video_frame_bgr(&ffmpeg, &path, 0.0)?;
                    let mut eng = engine.lock().map_err(|_| anyhow::anyhow!("Engine locked"))?;
                    let payload = make_preview_payload(&mut eng, &frame, detect_thresh, 960)?;
                    Ok((info, payload))
                })();
                send_event(
                    &ctx,
                    &ev_tx,
                    WorkerEvent::VideoProbed(res.map_err(|e| e.to_string())),
                );
            }
            WorkerCommand::SeekVideoFrame {
                path,
                time_s,
                detect_thresh,
            } => {
                let res = (|| -> Result<TargetAnalysisPayload> {
                    let ffmpeg = config
                        .find_ffmpeg()
                        .context("ffmpeg not found in scripts/ffmpeg/bin or PATH")?;
                    let frame = extract_video_frame_bgr(&ffmpeg, &path, time_s)?;
                    let mut eng = engine.lock().map_err(|_| anyhow::anyhow!("Engine locked"))?;
                    make_preview_payload(&mut eng, &frame, detect_thresh, 960)
                })();
                send_event(
                    &ctx,
                    &ev_tx,
                    WorkerEvent::VideoFrameSeeked(res.map_err(|e| e.to_string())),
                );
            }
            WorkerCommand::AnalyzeTargetPhoto {
                path,
                detect_thresh,
            } => {
                let res = (|| -> Result<TargetAnalysisPayload> {
                    let img = load_image_bgr(&path)?;
                    let mut eng = engine.lock().map_err(|_| anyhow::anyhow!("Engine locked"))?;
                    make_preview_payload(&mut eng, &img, detect_thresh, 1440)
                })();
                send_event(
                    &ctx,
                    &ev_tx,
                    WorkerEvent::PhotoTargetAnalyzed(res.map_err(|e| e.to_string())),
                );
            }
            WorkerCommand::SwapSingleImage { req } => {
                let res = (|| -> Result<ImageSwapResult> {
                    let mut eng = engine.lock().map_err(|_| anyhow::anyhow!("Engine locked"))?;
                    swap_single_image(&mut eng, req, Some(&gallery))
                })();
                let items = gallery.list_items();
                send_event(
                    &ctx,
                    &ev_tx,
                    WorkerEvent::SingleImageSwapped(res.map_err(|e| e.to_string())),
                );
                send_event(&ctx, &ev_tx, WorkerEvent::GalleryLoaded(items));
            }
            WorkerCommand::RefreshGallery => {
                let items = gallery.list_items();
                send_event(&ctx, &ev_tx, WorkerEvent::GalleryLoaded(items));
            }
            WorkerCommand::DeleteGalleryItem { item_id } => {
                let _ = gallery.delete(&item_id);
                let items = gallery.list_items();
                send_event(&ctx, &ev_tx, WorkerEvent::GalleryLoaded(items));
            }
            WorkerCommand::SaveSettings { settings: next } => {
                let res = settings_store.update(next).map_err(|e| e.to_string());
                if let Ok(ref saved) = res {
                    if let Ok(eng) = engine.lock() {
                        eng.vram_manager().set_prefer_fp16(saved.prefer_fp16);
                    }
                }
                send_event(&ctx, &ev_tx, WorkerEvent::SettingsSaved(res));
            }
            WorkerCommand::SwitchProfile { profile } => {
                let prof_cfg = ProfileConfig::for_profile(profile);
                if let Ok(eng) = engine.lock() {
                    eng.vram_manager().update_profile(prof_cfg.clone());
                }
                let hw = telemetry.hardware_report(&prof_cfg, caps.clone());
                send_event(
                    &ctx,
                    &ev_tx,
                    WorkerEvent::ProfileSwitched {
                        profile,
                        profile_config: prof_cfg,
                        hardware: hw,
                    },
                );
            }
            WorkerCommand::RefreshTelemetry => {
                let (prof_cfg, mods) = if let Ok(eng) = engine.lock() {
                    (eng.vram_manager().profile(), collect_models(&eng))
                } else {
                    (ProfileConfig::for_profile(ProfileName::Balanced), Vec::new())
                };
                let hw = telemetry.hardware_report(&prof_cfg, caps.clone());
                send_event(
                    &ctx,
                    &ev_tx,
                    WorkerEvent::TelemetryUpdated {
                        hardware: hw,
                        models: mods,
                    },
                );
            }
            WorkerCommand::RefreshCameras => {
                let cameras = list_cameras();
                let virtual_cams = probe_virtual_cameras();
                send_event(
                    &ctx,
                    &ev_tx,
                    WorkerEvent::CamerasUpdated {
                        cameras,
                        virtual_cams,
                    },
                );
            }
            WorkerCommand::RescanModels => {
                let res = (|| -> Result<Vec<ModelItem>> {
                    let eng = engine.lock().map_err(|_| anyhow::anyhow!("Engine locked"))?;
                    let _ = eng.vram_manager().registry().rescan(false)?;
                    Ok(collect_models(&eng))
                })();
                send_event(
                    &ctx,
                    &ev_tx,
                    WorkerEvent::ModelsUpdated(res.map_err(|e| e.to_string())),
                );
            }
            WorkerCommand::ConvertGifToMp4 {
                input_path,
                output_dir,
            } => {
                let res = (|| -> Result<GifToMp4Result> {
                    let ffmpeg = config
                        .find_ffmpeg()
                        .context("ffmpeg not found in scripts/ffmpeg/bin or PATH")?;
                    let stem = input_path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("clip");
                    let out_path = output_dir.join(format!("{stem}.mp4"));
                    convert_gif_webp_to_mp4(&input_path, Some(&out_path), &ffmpeg)
                })();
                send_event(
                    &ctx,
                    &ev_tx,
                    WorkerEvent::GifConverted(res.map_err(|e| e.to_string())),
                );
            }
        }
    }
}
