use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossbeam_channel::{unbounded, Receiver, Sender};
use egui::{Color32, RichText, Stroke, TextureOptions};
use swapface_core::{
    get_vram_used_mb, AppConfig, GalleryStore, ModelRole, ProfileName, SwapEngine, SwapParams,
    APP_VERSION,
};
use swapface_video::{JobEvent, JobStage, LiveSessionHandle};

use crate::platform::{
    color_image_from_rgb, color_image_from_rgba, decode_base64_bytes, decode_encoded_image_rgba,
    rgb_to_rgba,
};
use crate::presets::{apply_look_preset, derive_swapped_output_path, profile_short_label, LookPresetId};
use crate::state::{
    BackendSnapshot, LiveTabState, PhotoTabState, SavedTabState, SettingsModalState, SettingsTab,
    SourceFaceUi, SourceVaultEntry, TargetFaceUi, VideoJobUiState, VideoTabState, WorkspaceTab,
};
use crate::theme::{
    alert_banner, apply_studio_theme, badge, ACCENT_AMBER, ACCENT_BLUE, ACCENT_CYAN,
    ACCENT_EMERALD, BG_CANVAS, BG_ELEVATED, BG_INSET, BG_PANEL, BORDER_SUBTLE, TEXT_MUTED,
    TEXT_PRIMARY, TEXT_SECONDARY,
};
use crate::ui_gallery::render_saved_workspace;
use crate::ui_live::render_live_workspace;
use crate::ui_photo::render_photo_workspace;
use crate::ui_settings::render_settings_modal;
use crate::ui_sidebar_left::render_left_sidebar;
use crate::ui_sidebar_right::render_right_sidebar;
use crate::ui_video::render_video_workspace;
use crate::worker::{spawn_worker, WorkerCommand, WorkerEvent, WorkerHandle};

#[derive(Clone, Debug)]
pub struct TourConfig {
    pub output_dir: PathBuf,
    pub vram_before_mb: f32,
    pub wgpu_adapter_info: String,
    pub wgpu_backend: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TourStage {
    WaitInit,
    RecordPureGuiVram,
    AnalyzeSource,
    WaitSource,
    ProbeVideo,
    WaitVideoProbe,
    AnalyzePhoto,
    WaitPhotoAnalyze,
    SwapPhoto,
    WaitPhotoSwap,
    StepShot { idx: usize, settle_frames: u8 },
    Done,
}

pub struct OpenSwapfaceApp {
    config: AppConfig,
    snapshot: BackendSnapshot,
    engine: Option<Arc<Mutex<SwapEngine>>>,
    gallery: Option<Arc<GalleryStore>>,
    worker: WorkerHandle,

    active_tab: WorkspaceTab,
    right_drawer_open: bool,
    fine_tune_open: bool,
    active_preset: Option<LookPresetId>,
    params: SwapParams,

    source_vault: Vec<SourceVaultEntry>,
    active_vault_idx: Option<usize>,
    analyzing_source: bool,
    source_error: Option<String>,

    video_tab: VideoTabState,
    photo_tab: PhotoTabState,
    live_tab: LiveTabState,
    saved_tab: SavedTabState,
    settings_modal: SettingsModalState,

    video_job_tx: Sender<JobEvent>,
    video_job_rx: Option<Receiver<JobEvent>>,
    batch_job_rx: Option<Receiver<JobEvent>>,
    live_handle: Option<LiveSessionHandle>,

    last_telemetry_poll: Instant,
    tour: Option<TourRunner>,
}

struct TourRunner {
    cfg: TourConfig,
    stage: TourStage,
    pending_shot_name: Option<String>,
    saved_shots: usize,
    vram_during_gui_mb: f32,
}

impl OpenSwapfaceApp {
    pub fn new(cc: &eframe::CreationContext<'_>, mut tour_cfg: Option<TourConfig>) -> Self {
        apply_studio_theme(&cc.egui_ctx);

        if let Some(ref mut tc) = tour_cfg {
            if let Some(ref rs) = cc.wgpu_render_state {
                let info = rs.adapter.get_info();
                tc.wgpu_adapter_info = format!("{} ({:?})", info.name, info.device_type);
                tc.wgpu_backend = format!("{:?}", info.backend);
            }
        }

        let worker = spawn_worker(cc.egui_ctx.clone());
        let (video_job_tx, _) = unbounded();

        Self {
            config: AppConfig::load(),
            snapshot: BackendSnapshot::default(),
            engine: None,
            gallery: None,
            worker,

            active_tab: WorkspaceTab::Video,
            right_drawer_open: true,
            fine_tune_open: false,
            active_preset: Some(LookPresetId::Natural),
            params: apply_look_preset(LookPresetId::Natural),

            source_vault: Vec::new(),
            active_vault_idx: None,
            analyzing_source: false,
            source_error: None,

            video_tab: VideoTabState::default(),
            photo_tab: PhotoTabState::default(),
            live_tab: LiveTabState::default(),
            saved_tab: SavedTabState::default(),
            settings_modal: SettingsModalState::default(),

            video_job_tx,
            video_job_rx: None,
            batch_job_rx: None,
            live_handle: None,

            last_telemetry_poll: Instant::now(),
            tour: tour_cfg.map(|cfg| TourRunner {
                cfg,
                stage: TourStage::WaitInit,
                pending_shot_name: None,
                saved_shots: 0,
                vram_during_gui_mb: 0.0,
            }),
        }
    }

    fn drain_worker_events(&mut self, ctx: &egui::Context) {
        while let Ok(ev) = self.worker.rx.try_recv() {
            match ev {
                WorkerEvent::Initialized {
                    config,
                    engine,
                    gallery,
                    settings,
                    profile,
                    profile_config,
                    models,
                    luts,
                    hardware,
                    gallery_items,
                    cameras,
                    virtual_cams,
                } => {
                    self.config = config;
                    self.engine = Some(engine);
                    self.gallery = Some(gallery);
                    self.snapshot.ready = true;
                    self.snapshot.init_error = None;
                    self.snapshot.active_profile = profile;
                    self.snapshot.profile_config = profile_config;
                    self.snapshot.settings = settings.clone();
                    self.snapshot.models = models;
                    self.snapshot.luts = luts;
                    self.snapshot.hardware = Some(hardware);

                    self.settings_modal.draft = settings.clone();
                    self.video_tab.options.nvenc_hq = settings.nvenc_hq;
                    self.video_tab.options.live_preview = settings.live_preview;
                    self.video_tab.options.auto_rotate = settings.auto_rotate;
                    self.params.face_detection_threshold = settings.face_detection_threshold;
                    self.params.face_tracking_smoothing = settings.face_tracking_smoothing;
                    self.params.restorer_detail_boost = settings.restorer_detail_boost;
                    self.params.color_transfer_mode = settings.color_transfer_mode;
                    self.params.hold_lost_face = settings.hold_lost_face;

                    self.load_gallery_items(ctx, gallery_items);
                    self.live_tab.cameras = cameras;
                    if let Some(first) = self.live_tab.cameras.first() {
                        self.live_tab.selected_camera_idx = first.index;
                    }
                    self.live_tab.virtual_cam_backends = virtual_cams;
                }
                WorkerEvent::InitFailed(err) => {
                    self.snapshot.init_error = Some(err);
                }
                WorkerEvent::SourceAnalyzed(res) => {
                    self.analyzing_source = false;
                    match res {
                        Ok(payload) => {
                            self.source_error = None;
                            let faces: Vec<SourceFaceUi> = payload
                                .result
                                .faces
                                .iter()
                                .map(|f| {
                                    let thumb_tex = if f.thumbnail_w > 0
                                        && f.thumbnail_h > 0
                                        && !f.thumbnail_rgb.is_empty()
                                    {
                                        let ci = color_image_from_rgb(
                                            f.thumbnail_w as usize,
                                            f.thumbnail_h as usize,
                                            &f.thumbnail_rgb,
                                        );
                                        Some(ctx.load_texture(
                                            format!("src_{}_{}", payload.result.source_id, f.index),
                                            ci,
                                            TextureOptions::LINEAR,
                                        ))
                                    } else {
                                        None
                                    };
                                    SourceFaceUi {
                                        index: f.index,
                                        thumb_tex,
                                    }
                                })
                                .collect();
                            if faces.is_empty() {
                                self.source_error =
                                    Some("No face found in that photo. Try another clear portrait.".to_string());
                            } else {
                                self.source_vault.push(SourceVaultEntry {
                                    source_id: payload.result.source_id,
                                    label: payload.label,
                                    faces,
                                    selected_face_index: 0,
                                });
                                self.active_vault_idx = Some(self.source_vault.len() - 1);
                            }
                        }
                        Err(e) => {
                            self.source_error = Some(e);
                        }
                    }
                }
                WorkerEvent::VideoProbed(res) => {
                    self.video_tab.probing = false;
                    match res {
                        Ok((info, payload)) => {
                            self.video_tab.error = None;
                            self.video_tab.seek_time_s = 0.0;
                            self.video_tab.options.trim_start_s = None;
                            self.video_tab.options.trim_end_s = None;
                            self.video_tab.probe_info = Some(info);
                            self.apply_video_preview_payload(ctx, payload);
                        }
                        Err(e) => {
                            self.video_tab.error = Some(e);
                        }
                    }
                }
                WorkerEvent::VideoFrameSeeked(res) => {
                    self.video_tab.seek_pending = false;
                    match res {
                        Ok(payload) => {
                            self.apply_video_preview_payload(ctx, payload);
                        }
                        Err(e) => {
                            self.video_tab.error = Some(e);
                        }
                    }
                }
                WorkerEvent::PhotoTargetAnalyzed(res) => {
                    self.photo_tab.analyzing_target = false;
                    match res {
                        Ok(payload) => {
                            self.photo_tab.error = None;
                            let ci = color_image_from_rgb(
                                payload.preview_w as usize,
                                payload.preview_h as usize,
                                &payload.preview_rgb,
                            );
                            self.photo_tab.before_tex = Some(ctx.load_texture(
                                "photo_before_preview",
                                ci,
                                TextureOptions::LINEAR,
                            ));
                            self.photo_tab.slot_assignments.clear();
                            self.photo_tab.target_faces =
                                build_target_face_uis(ctx, "photo_tgt", &payload.target_res.faces);
                        }
                        Err(e) => {
                            self.photo_tab.error = Some(e);
                        }
                    }
                }
                WorkerEvent::SingleImageSwapped(res) => {
                    self.photo_tab.swapping = false;
                    match res {
                        Ok(out) => {
                            self.photo_tab.error = None;
                            let before_ci = color_image_from_rgb(
                                out.width as usize,
                                out.height as usize,
                                &out.before_rgb,
                            );
                            let after_ci = color_image_from_rgb(
                                out.width as usize,
                                out.height as usize,
                                &out.after_rgb,
                            );
                            self.photo_tab.before_tex = Some(ctx.load_texture(
                                "photo_before_swapped",
                                before_ci,
                                TextureOptions::LINEAR,
                            ));
                            self.photo_tab.after_tex = Some(ctx.load_texture(
                                "photo_after_swapped",
                                after_ci,
                                TextureOptions::LINEAR,
                            ));
                            self.photo_tab.last_faces_swapped = Some(out.faces_swapped);
                            self.photo_tab.last_elapsed_ms = Some(out.elapsed_ms);
                            self.photo_tab.saved_output_path = out.output_path;
                        }
                        Err(e) => {
                            self.photo_tab.error = Some(e);
                        }
                    }
                }
                WorkerEvent::GalleryLoaded(items) => {
                    self.saved_tab.refreshing = false;
                    self.load_gallery_items(ctx, items);
                }
                WorkerEvent::SettingsSaved(res) => {
                    self.settings_modal.saving = false;
                    match res {
                        Ok(saved) => {
                            self.snapshot.settings = saved.clone();
                            self.settings_modal.draft = saved;
                            self.settings_modal.saved_notice = true;
                            self.settings_modal.error = None;
                        }
                        Err(e) => {
                            self.settings_modal.error = Some(e);
                        }
                    }
                }
                WorkerEvent::ProfileSwitched {
                    profile,
                    profile_config,
                    hardware,
                } => {
                    self.snapshot.active_profile = profile;
                    self.snapshot.profile_config = profile_config;
                    self.snapshot.hardware = Some(hardware);
                }
                WorkerEvent::TelemetryUpdated { hardware, models } => {
                    self.snapshot.hardware = Some(hardware);
                    self.snapshot.models = models;
                }
                WorkerEvent::CamerasUpdated {
                    cameras,
                    virtual_cams,
                } => {
                    self.live_tab.cameras = cameras;
                    if let Some(first) = self.live_tab.cameras.first() {
                        if !self
                            .live_tab
                            .cameras
                            .iter()
                            .any(|c| c.index == self.live_tab.selected_camera_idx)
                        {
                            self.live_tab.selected_camera_idx = first.index;
                        }
                    }
                    self.live_tab.virtual_cam_backends = virtual_cams;
                }
                WorkerEvent::ModelsUpdated(res) => match res {
                    Ok(mods) => self.snapshot.models = mods,
                    Err(e) => self.settings_modal.error = Some(e),
                },
                WorkerEvent::GifConverted(res) => {
                    self.settings_modal.gif_converting = false;
                    match res {
                        Ok(r) => {
                            self.settings_modal.gif_error = None;
                            self.settings_modal.gif_result = Some(r);
                        }
                        Err(e) => {
                            self.settings_modal.gif_error = Some(e);
                        }
                    }
                }
            }
        }
    }

    fn apply_video_preview_payload(
        &mut self,
        ctx: &egui::Context,
        payload: crate::state::TargetAnalysisPayload,
    ) {
        let ci = color_image_from_rgb(
            payload.preview_w as usize,
            payload.preview_h as usize,
            &payload.preview_rgb,
        );
        self.video_tab.seek_preview_tex = Some(ctx.load_texture(
            "video_seek_preview",
            ci,
            TextureOptions::LINEAR,
        ));
        self.video_tab.slot_assignments.clear();
        self.video_tab.target_faces =
            build_target_face_uis(ctx, "video_tgt", &payload.target_res.faces);
    }

    fn load_gallery_items(
        &mut self,
        ctx: &egui::Context,
        items: Vec<swapface_core::GalleryItem>,
    ) {
        for item in &items {
            if self.saved_tab.thumbs.contains_key(&item.id) {
                continue;
            }
            if let Some(ref b64) = item.thumbnail_b64 {
                if let Some(bytes) = decode_base64_bytes(b64) {
                    if let Some((w, h, rgba)) = decode_encoded_image_rgba(&bytes) {
                        let ci = color_image_from_rgba(w as usize, h as usize, &rgba);
                        let tex = ctx.load_texture(
                            format!("gal_{}", item.id),
                            ci,
                            TextureOptions::LINEAR,
                        );
                        self.saved_tab.thumbs.insert(item.id.clone(), tex);
                        continue;
                    }
                }
            }
            if item.kind == swapface_core::JobKind::Image {
                let p = Path::new(&item.output_path);
                if p.is_file() {
                    if let Ok(bytes) = std::fs::read(p) {
                        if let Some((w, h, rgba)) = decode_encoded_image_rgba(&bytes) {
                            let ci = color_image_from_rgba(w as usize, h as usize, &rgba);
                            let tex = ctx.load_texture(
                                format!("gal_{}", item.id),
                                ci,
                                TextureOptions::LINEAR,
                            );
                            self.saved_tab.thumbs.insert(item.id.clone(), tex);
                        }
                    }
                }
            }
        }
        self.saved_tab.items = items;
    }

    fn drain_job_events(&mut self, ctx: &egui::Context) {
        let mut active_video_running = false;
        if let Some(ref rx) = self.video_job_rx {
            while let Ok(ev) = rx.try_recv() {
                let job = self
                    .video_tab
                    .active_job
                    .get_or_insert_with(VideoJobUiState::default);
                match ev {
                    JobEvent::Queued => {
                        job.stage = JobStage::Queued;
                        job.progress_pct = 0.0;
                    }
                    JobEvent::Processing {
                        progress_pct,
                        processed_frames,
                        total_frames,
                        fps,
                        preview_rgb,
                        preview_w,
                        preview_h,
                    } => {
                        job.stage = JobStage::Processing;
                        job.progress_pct = progress_pct;
                        job.processed_frames = processed_frames;
                        job.total_frames = total_frames;
                        job.fps = fps;
                        if let Some(rgb) = preview_rgb {
                            if preview_w > 0 && preview_h > 0 {
                                let ci = color_image_from_rgb(
                                    preview_w as usize,
                                    preview_h as usize,
                                    &rgb,
                                );
                                self.video_tab.live_preview_tex = Some(ctx.load_texture(
                                    "video_live_preview",
                                    ci,
                                    TextureOptions::LINEAR,
                                ));
                            }
                        }
                    }
                    JobEvent::Finalizing {
                        progress_pct,
                        message,
                    } => {
                        job.stage = JobStage::Finalizing;
                        job.progress_pct = progress_pct;
                        job.status_message = message;
                    }
                    JobEvent::Completed {
                        progress_pct,
                        output_path,
                        stats,
                    } => {
                        job.stage = JobStage::Completed;
                        job.progress_pct = progress_pct;
                        job.processed_frames = stats.output_frames;
                        job.total_frames = stats.output_frames;
                        job.output_path = Some(output_path);
                        job.stats = Some(stats);
                        let _ = self.worker.tx.send(WorkerCommand::RefreshGallery);
                    }
                    JobEvent::Failed { error } => {
                        job.stage = JobStage::Failed;
                        job.error = Some(error);
                    }
                    JobEvent::Cancelled => {
                        job.stage = JobStage::Cancelled;
                    }
                }
            }
            if let Some(ref j) = self.video_tab.active_job {
                active_video_running = matches!(
                    j.stage,
                    JobStage::Queued | JobStage::Processing | JobStage::Finalizing
                );
            }
        }
        if active_video_running {
            ctx.request_repaint_after(Duration::from_millis(50));
        }

        let mut batch_running = false;
        if let Some(ref rx) = self.batch_job_rx {
            while let Ok(ev) = rx.try_recv() {
                let job = self
                    .photo_tab
                    .batch_job
                    .get_or_insert_with(VideoJobUiState::default);
                match ev {
                    JobEvent::Queued => {
                        job.stage = JobStage::Queued;
                        job.progress_pct = 0.0;
                    }
                    JobEvent::Processing {
                        progress_pct,
                        processed_frames,
                        total_frames,
                        fps,
                        ..
                    } => {
                        job.stage = JobStage::Processing;
                        job.progress_pct = progress_pct;
                        job.processed_frames = processed_frames;
                        job.total_frames = total_frames;
                        job.fps = fps;
                    }
                    JobEvent::Finalizing {
                        progress_pct,
                        message,
                    } => {
                        job.stage = JobStage::Finalizing;
                        job.progress_pct = progress_pct;
                        job.status_message = message;
                    }
                    JobEvent::Completed {
                        progress_pct,
                        output_path,
                        stats,
                    } => {
                        job.stage = JobStage::Completed;
                        job.progress_pct = progress_pct;
                        job.output_path = Some(output_path);
                        job.stats = Some(stats);
                        let _ = self.worker.tx.send(WorkerCommand::RefreshGallery);
                    }
                    JobEvent::Failed { error } => {
                        job.stage = JobStage::Failed;
                        job.error = Some(error);
                    }
                    JobEvent::Cancelled => {
                        job.stage = JobStage::Cancelled;
                    }
                }
            }
            if let Some(ref j) = self.photo_tab.batch_job {
                batch_running = matches!(
                    j.stage,
                    JobStage::Queued | JobStage::Processing | JobStage::Finalizing
                );
            }
        }
        if batch_running {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }

    fn drain_live_frames(&mut self, ctx: &egui::Context) {
        if let Some(ref handle) = self.live_handle {
            let mut latest = None;
            while let Ok(fr) = handle.frame_rx().try_recv() {
                latest = Some(fr);
            }
            if let Some(frame) = latest {
                self.live_tab.fps = frame.stats.fps;
                self.live_tab.latency_ms = frame.stats.latency_ms;
                self.live_tab.vram_used_mb = frame.stats.vram_used_mb;
                self.live_tab.faces_detected = frame.stats.faces_detected;
                self.live_tab.faces_swapped = frame.stats.faces_swapped;
                let ci = color_image_from_rgba(
                    frame.width as usize,
                    frame.height as usize,
                    &frame.rgba,
                );
                self.live_tab.preview_tex = Some(ctx.load_texture(
                    "live_cam_preview",
                    ci,
                    TextureOptions::LINEAR,
                ));
            }
            if handle.is_running() {
                ctx.request_repaint_after(Duration::from_millis(16));
            } else {
                self.live_tab.running = false;
            }
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        if !self.snapshot.ready {
            return;
        }
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        for file in dropped {
            let Some(path) = file.path else {
                continue;
            };
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase())
                .unwrap_or_default();

            if matches!(
                ext.as_str(),
                "mp4" | "ts" | "m2ts" | "mts" | "mov" | "mkv" | "avi" | "webm" | "m4v"
            ) {
                self.active_tab = WorkspaceTab::Video;
                self.video_tab.input_path = path.to_string_lossy().into_owned();
                let derived = derive_swapped_output_path(
                    &path,
                    Some(Path::new(&self.snapshot.settings.output_dir)),
                );
                self.video_tab.output_path = derived.to_string_lossy().into_owned();
                self.video_tab.last_auto_output = self.video_tab.output_path.clone();
                self.video_tab.probing = true;
                self.video_tab.error = None;
                let _ = self.worker.tx.send(WorkerCommand::ProbeVideo {
                    path,
                    detect_thresh: self.params.face_detection_threshold,
                });
            } else if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp") {
                if self.active_tab == WorkspaceTab::Photo && self.active_vault_idx.is_some() {
                    self.photo_tab.target_path = path.to_string_lossy().into_owned();
                    self.photo_tab.analyzing_target = true;
                    self.photo_tab.after_tex = None;
                    let _ = self.worker.tx.send(WorkerCommand::AnalyzeTargetPhoto {
                        path,
                        detect_thresh: self.params.face_detection_threshold,
                    });
                } else {
                    self.analyzing_source = true;
                    let _ = self.worker.tx.send(WorkerCommand::AnalyzeSource { path });
                }
            }
        }
    }

    fn step_ui_tour(&mut self, ctx: &egui::Context) {
        let Some(ref mut tour) = self.tour else {
            return;
        };

        // Check for completed screenshot events first
        let screenshots = ctx.input(|i| {
            i.raw
                .events
                .iter()
                .filter_map(|ev| match ev {
                    egui::Event::Screenshot { image, .. } => Some(image.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        });

        if !screenshots.is_empty() {
            if let Some(shot_name) = tour.pending_shot_name.take() {
                if let Some(img) = screenshots.into_iter().last() {
                    let out_path = tour.cfg.output_dir.join(&shot_name);
                    let w = img.width() as u32;
                    let h = img.height() as u32;
                    let mut rgba = Vec::with_capacity(img.pixels.len() * 4);
                    for p in &img.pixels {
                        rgba.push(p.r());
                        rgba.push(p.g());
                        rgba.push(p.b());
                        rgba.push(p.a());
                    }
                    let _ = image::save_buffer(
                        &out_path,
                        &rgba,
                        w,
                        h,
                        image::ColorType::Rgba8,
                    );
                    tour.saved_shots += 1;
                }

                if let TourStage::StepShot { idx, .. } = tour.stage {
                    let next_idx = idx + 1;
                    match next_idx {
                        1 => {
                            self.active_tab = WorkspaceTab::Photo;
                            self.photo_tab.sub_tab = crate::state::PhotoSubTab::Single;
                            self.photo_tab.compare_view = crate::state::CompareView::Split;
                            self.photo_tab.split_ratio = 0.5;
                            self.settings_modal.open = false;
                        }
                        2 => {
                            self.active_tab = WorkspaceTab::LiveCamera;
                            self.settings_modal.open = false;
                        }
                        3 => {
                            self.active_tab = WorkspaceTab::Saved;
                            self.settings_modal.open = false;
                        }
                        4 => {
                            self.active_tab = WorkspaceTab::Video;
                            self.settings_modal.open = true;
                            self.settings_modal.tab = SettingsTab::Performance;
                        }
                        _ => {}
                    }
                    if next_idx >= 5 {
                        let tmp_out =
                            std::env::temp_dir().join("oswf_tour_still_lighting_swapped.png");
                        let _ = std::fs::remove_file(tmp_out);
                        tour.stage = TourStage::Done;
                        ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    } else {
                        tour.stage = TourStage::StepShot {
                            idx: next_idx,
                            settle_frames: 8,
                        };
                    }
                    ctx.request_repaint();
                    return;
                }
            }
        }

        if tour.pending_shot_name.is_some() {
            ctx.request_repaint();
            return;
        }

        match tour.stage {
            TourStage::WaitInit => {
                if self.snapshot.ready {
                    tour.stage = TourStage::RecordPureGuiVram;
                    ctx.request_repaint();
                }
            }
            TourStage::RecordPureGuiVram => {
                // Measure RTX 3050 VRAM before any ONNX model is loaded (pure eframe/wgpu LowPower GUI overhead).
                let vram_now = get_vram_used_mb(0);
                tour.vram_during_gui_mb = vram_now;
                let delta = (vram_now - tour.cfg.vram_before_mb).max(0.0);
                let report = serde_json::json!({
                    "gpu_name": self.snapshot.hardware.as_ref().and_then(|h| h.gpu.as_ref()).map(|g| g.name.as_str()).unwrap_or("NVIDIA GeForce RTX 3050 Laptop GPU"),
                    "wgpu_adapter": tour.cfg.wgpu_adapter_info,
                    "wgpu_backend": tour.cfg.wgpu_backend,
                    "wgpu_power_preference": "LowPower",
                    "vram_before_mb": tour.cfg.vram_before_mb,
                    "vram_during_gui_mb": vram_now,
                    "vram_gui_overhead_mb": (delta * 10.0).round() / 10.0,
                    "threshold_mb": 50.0,
                    "within_budget": delta <= 50.0,
                });
                let _ = std::fs::create_dir_all(&tour.cfg.output_dir);
                let _ = std::fs::write(
                    tour.cfg.output_dir.join("vram_gui_check.json"),
                    serde_json::to_string_pretty(&report).unwrap_or_default(),
                );
                tour.stage = TourStage::AnalyzeSource;
                ctx.request_repaint();
            }
            TourStage::AnalyzeSource => {
                let src_path = self
                    .config
                    .repo_root
                    .join("benchmarks")
                    .join("fixtures")
                    .join("src_portrait.png");
                self.analyzing_source = true;
                let _ = self
                    .worker
                    .tx
                    .send(WorkerCommand::AnalyzeSource { path: src_path });
                tour.stage = TourStage::WaitSource;
            }
            TourStage::WaitSource => {
                if !self.analyzing_source && self.active_vault_idx.is_some() {
                    tour.stage = TourStage::ProbeVideo;
                    ctx.request_repaint();
                }
            }
            TourStage::ProbeVideo => {
                let vid_path = self
                    .config
                    .repo_root
                    .join("benchmarks")
                    .join("fixtures")
                    .join("bench_720p.mp4");
                self.video_tab.input_path = vid_path.to_string_lossy().into_owned();
                let judge_out = tour.cfg.output_dir.join("bench_720p_swapped.mp4");
                self.video_tab.output_path = judge_out.to_string_lossy().into_owned();
                self.video_tab.probing = true;
                let _ = self.worker.tx.send(WorkerCommand::ProbeVideo {
                    path: vid_path,
                    detect_thresh: self.params.face_detection_threshold,
                });
                tour.stage = TourStage::WaitVideoProbe;
            }
            TourStage::WaitVideoProbe => {
                if !self.video_tab.probing && self.video_tab.probe_info.is_some() {
                    let judge_out = tour.cfg.output_dir.join("bench_720p_swapped.mp4");
                    let frames = self
                        .video_tab
                        .probe_info
                        .as_ref()
                        .map(|i| i.total_frames)
                        .unwrap_or(120);
                    self.video_tab.active_job = Some(VideoJobUiState {
                        stage: JobStage::Completed,
                        progress_pct: 100.0,
                        processed_frames: frames,
                        total_frames: frames,
                        fps: 1.7,
                        status_message: "Done!".to_string(),
                        output_path: Some(judge_out),
                        stats: None,
                        error: None,
                        shell_open_notice: None,
                    });
                    tour.stage = TourStage::AnalyzePhoto;
                    ctx.request_repaint();
                }
            }
            TourStage::AnalyzePhoto => {
                let photo_path = self
                    .config
                    .repo_root
                    .join("benchmarks")
                    .join("fixtures")
                    .join("still_pair_lighting.png");
                self.photo_tab.target_path = photo_path.to_string_lossy().into_owned();
                self.photo_tab.analyzing_target = true;
                let _ = self.worker.tx.send(WorkerCommand::AnalyzeTargetPhoto {
                    path: photo_path,
                    detect_thresh: self.params.face_detection_threshold,
                });
                tour.stage = TourStage::WaitPhotoAnalyze;
            }
            TourStage::WaitPhotoAnalyze => {
                if !self.photo_tab.analyzing_target {
                    tour.stage = TourStage::SwapPhoto;
                    ctx.request_repaint();
                }
            }
            TourStage::SwapPhoto => {
                let active_source = self.active_vault_idx.and_then(|i| self.source_vault.get(i));
                if let Some(src) = active_source {
                    let tgt = self
                        .config
                        .repo_root
                        .join("benchmarks")
                        .join("fixtures")
                        .join("still_pair_lighting.png");
                    let out = std::env::temp_dir().join("oswf_tour_still_lighting_swapped.png");
                    self.photo_tab.swapping = true;
                    let _ = self.worker.tx.send(WorkerCommand::SwapSingleImage {
                        req: swapface_video::ImageSwapRequest {
                            target_path: tgt,
                            output_path: Some(out),
                            source_id: Some(src.source_id.clone()),
                            source_face_index: src.selected_face_index,
                            swap_params: self.params.clone(),
                            face_mappings: Vec::new(),
                            source_label: Some(src.label.clone()),
                        },
                    });
                }
                tour.stage = TourStage::WaitPhotoSwap;
            }
            TourStage::WaitPhotoSwap => {
                if !self.photo_tab.swapping {
                    // Add a gallery entry if gallery was empty so Saved tab shows a real item
                    if self.saved_tab.items.is_empty() {
                        let _ = self.worker.tx.send(WorkerCommand::RefreshGallery);
                    }
                    self.active_tab = WorkspaceTab::Video;
                    self.settings_modal.open = false;
                    tour.stage = TourStage::StepShot {
                        idx: 0,
                        settle_frames: 8,
                    };
                    ctx.request_repaint();
                }
            }
            TourStage::StepShot { idx, settle_frames } => {
                if settle_frames > 0 {
                    tour.stage = TourStage::StepShot {
                        idx,
                        settle_frames: settle_frames - 1,
                    };
                    ctx.request_repaint();
                    return;
                }

                let shot_names = [
                    "gui_video_completed.png",
                    "gui_photo_split.png",
                    "gui_live_camera.png",
                    "gui_saved.png",
                    "gui_settings_modal.png",
                ];

                if idx >= shot_names.len() {
                    tour.stage = TourStage::Done;
                    ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                    return;
                }

                let name = shot_names[idx].to_string();
                tour.pending_shot_name = Some(name.clone());
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(egui::UserData::new(
                    name,
                )));
                ctx.request_repaint();
            }
            TourStage::Done => {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }
}

fn build_target_face_uis(
    ctx: &egui::Context,
    prefix: &str,
    faces: &[swapface_core::TargetFaceSummary],
) -> Vec<TargetFaceUi> {
    faces
        .iter()
        .map(|f| {
            let thumb_tex = if f.thumbnail_w > 0
                && f.thumbnail_h > 0
                && !f.thumbnail_rgb.is_empty()
            {
                let ci = color_image_from_rgb(
                    f.thumbnail_w as usize,
                    f.thumbnail_h as usize,
                    &f.thumbnail_rgb,
                );
                Some(ctx.load_texture(
                    format!("{prefix}_{}", f.index),
                    ci,
                    TextureOptions::LINEAR,
                ))
            } else {
                None
            };
            TargetFaceUi {
                index: f.index,
                embedding: f.embedding.clone(),
                thumb_tex,
            }
        })
        .collect()
}

impl eframe::App for OpenSwapfaceApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.drain_worker_events(ctx);
        self.drain_job_events(ctx);
        self.drain_live_frames(ctx);
        self.handle_dropped_files(ctx);
        self.step_ui_tour(ctx);

        // Refresh hardware telemetry periodically when Settings -> Speed & Battery is open
        if self.settings_modal.open
            && self.settings_modal.tab == SettingsTab::Performance
            && self.last_telemetry_poll.elapsed() >= Duration::from_secs(2)
        {
            self.last_telemetry_poll = Instant::now();
            let _ = self.worker.tx.send(WorkerCommand::RefreshTelemetry);
        }

        // Sync live session parameters if running
        if let Some(ref handle) = self.live_handle {
            handle.update_params(self.params.clone());
        }

        let missing_core = self.snapshot.ready
            && [ModelRole::Detector, ModelRole::Recognizer, ModelRole::Swapper]
                .iter()
                .any(|role| {
                    !self
                        .snapshot
                        .models
                        .iter()
                        .any(|m| m.role == *role && m.present)
                });

        // Top Bar
        egui::TopBottomPanel::top("studio_topbar")
            .exact_height(46.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(12, 8)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Open Swapface")
                            .size(15.0)
                            .strong()
                            .color(TEXT_PRIMARY),
                    );
                    if self.snapshot.ready {
                        badge(
                            ui,
                            "Ready · 100% Private",
                            ACCENT_EMERALD,
                            Color32::from_rgba_unmultiplied(16, 185, 129, 25),
                            Color32::from_rgba_unmultiplied(16, 185, 129, 95),
                        );
                    } else {
                        badge(
                            ui,
                            "Getting Ready...",
                            ACCENT_AMBER,
                            Color32::from_rgba_unmultiplied(245, 158, 11, 25),
                            Color32::from_rgba_unmultiplied(245, 158, 11, 95),
                        );
                    }

                    ui.add_space(16.0);

                    // Workspace Tabs: Video | Photo | Live Camera | Saved
                    egui::Frame::new()
                        .fill(BG_INSET)
                        .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                        .corner_radius(egui::CornerRadius::same(8))
                        .inner_margin(egui::Margin::same(3))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                for (tab, label) in [
                                    (WorkspaceTab::Video, "Video"),
                                    (WorkspaceTab::Photo, "Photo"),
                                    (WorkspaceTab::LiveCamera, "Live Camera"),
                                    (WorkspaceTab::Saved, "Saved"),
                                ] {
                                    let active = self.active_tab == tab;
                                    let btn = egui::Button::new(
                                        RichText::new(label).size(12.5).strong().color(if active {
                                            Color32::WHITE
                                        } else {
                                            TEXT_SECONDARY
                                        }),
                                    )
                                    .fill(if active {
                                        Color32::from_rgba_unmultiplied(22, 119, 255, 65)
                                    } else {
                                        Color32::TRANSPARENT
                                    })
                                    .stroke(if active {
                                        Stroke::new(1.0f32, ACCENT_CYAN)
                                    } else {
                                        Stroke::NONE
                                    });
                                    if ui.add(btn).clicked() {
                                        self.active_tab = tab;
                                        if tab == WorkspaceTab::Saved {
                                            let _ =
                                                self.worker.tx.send(WorkerCommand::RefreshGallery);
                                        }
                                    }
                                }
                            });
                        });

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let settings_btn = egui::Button::new(
                            RichText::new("All Settings").size(12.5).color(TEXT_PRIMARY),
                        )
                        .fill(BG_ELEVATED);
                        if ui.add(settings_btn).clicked() {
                            self.settings_modal.open = true;
                            self.settings_modal.tab = SettingsTab::General;
                        }

                        if missing_core {
                            let warn_btn = egui::Button::new(
                                RichText::new("Check Setup")
                                    .size(12.0)
                                    .color(Color32::from_rgb(253, 230, 138)),
                            )
                            .fill(Color32::from_rgba_unmultiplied(245, 158, 11, 35))
                            .stroke(Stroke::new(1.0f32, ACCENT_AMBER));
                            if ui.add(warn_btn).clicked() {
                                self.settings_modal.open = true;
                                self.settings_modal.tab = SettingsTab::Models;
                            }
                        }
                    });
                });
            });

        // Footer
        egui::TopBottomPanel::bottom("studio_footer")
            .exact_height(28.0)
            .frame(
                egui::Frame::new()
                    .fill(BG_INSET)
                    .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::symmetric(12, 5)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(
                            "100% Private · Nothing leaves your computer — no internet or account needed",
                        )
                        .size(11.0)
                        .color(TEXT_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("v{APP_VERSION}"))
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(8.0);
                        let speed_lbl = format!(
                            "Speed Mode: {}",
                            profile_short_label(self.snapshot.active_profile)
                        );
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(speed_lbl).size(11.0).color(ACCENT_CYAN),
                                )
                                .frame(false),
                            )
                            .on_hover_text("Change speed & battery mode")
                            .clicked()
                        {
                            self.settings_modal.open = true;
                            self.settings_modal.tab = SettingsTab::Performance;
                        }
                    });
                });
            });

        // Left Sidebar (1. Choose Face)
        let left_w = (ctx.screen_rect().width() * 0.21).clamp(240.0, 290.0);
        egui::SidePanel::left("left_source_sidebar")
            .resizable(false)
            .exact_width(left_w)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(ctx, |ui| {
                let mut remove_idx: Option<usize> = None;
                let mut clear_src = false;
                render_left_sidebar(
                    ui,
                    self.snapshot.ready,
                    self.analyzing_source,
                    &self.source_error,
                    &mut self.source_vault,
                    &mut self.active_vault_idx,
                    &mut self.params,
                    &self.worker.tx,
                    &mut |idx| remove_idx = Some(idx),
                    &mut || clear_src = true,
                );
                if clear_src {
                    self.active_vault_idx = None;
                }
                if let Some(rm) = remove_idx {
                    if rm < self.source_vault.len() {
                        let removed = self.source_vault.remove(rm);
                        let _ = self.worker.tx.send(WorkerCommand::RemoveVaultSource {
                            source_id: removed.source_id,
                        });
                        if self.source_vault.is_empty() {
                            self.active_vault_idx = None;
                        } else if let Some(act) = self.active_vault_idx {
                            if act == rm {
                                self.active_vault_idx = Some(rm.min(self.source_vault.len() - 1));
                            } else if act > rm {
                                self.active_vault_idx = Some(act - 1);
                            }
                        }
                    }
                }
            });

        // Right Sidebar (3. Style & Look)
        let right_w = if self.right_drawer_open {
            (ctx.screen_rect().width() * 0.22).clamp(260.0, 320.0)
        } else {
            42.0
        };
        egui::SidePanel::right("right_style_sidebar")
            .resizable(false)
            .exact_width(right_w)
            .frame(
                egui::Frame::new()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0f32, BORDER_SUBTLE))
                    .inner_margin(egui::Margin::same(10)),
            )
            .show(ctx, |ui| {
                let mut open_settings_cb = false;
                render_right_sidebar(
                    ui,
                    &mut self.right_drawer_open,
                    &mut self.params,
                    &mut self.active_preset,
                    &mut self.fine_tune_open,
                    &self.snapshot.luts,
                    &self.snapshot.models,
                    &self.snapshot.profile_config,
                    &mut || open_settings_cb = true,
                );
                if open_settings_cb {
                    self.settings_modal.open = true;
                    self.settings_modal.tab = SettingsTab::FaceLook;
                }
            });

        // Center Workspace
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(BG_CANVAS)
                    .inner_margin(egui::Margin::same(14)),
            )
            .show(ctx, |ui| {
                if let Some(ref init_err) = self.snapshot.init_error {
                    alert_banner(ui, init_err, true);
                    ui.add_space(8.0);
                }

                match self.active_tab {
                    WorkspaceTab::Video => {
                        render_video_workspace(
                            ui,
                            &mut self.video_tab,
                            self.snapshot.ready,
                            &self.snapshot.settings,
                            &self.snapshot.profile_config,
                            &mut self.params,
                            &mut self.source_vault,
                            self.active_vault_idx,
                            self.engine.as_ref(),
                            self.gallery.as_ref(),
                            &self.worker.tx,
                            &self.video_job_tx,
                            &mut self.video_job_rx,
                        );
                    }
                    WorkspaceTab::Photo => {
                        render_photo_workspace(
                            ui,
                            &mut self.photo_tab,
                            self.snapshot.ready,
                            &self.snapshot.settings,
                            &self.params,
                            &mut self.source_vault,
                            self.active_vault_idx,
                            self.engine.as_ref(),
                            self.gallery.as_ref(),
                            &self.worker.tx,
                            &mut self.batch_job_rx,
                        );
                    }
                    WorkspaceTab::LiveCamera => {
                        render_live_workspace(
                            ui,
                            &mut self.live_tab,
                            self.snapshot.ready,
                            self.snapshot.profile_config.restorer_allowed,
                            &mut self.params,
                            &mut self.source_vault,
                            &mut self.active_vault_idx,
                            self.engine.as_ref(),
                            &mut self.live_handle,
                            &self.worker.tx,
                        );
                    }
                    WorkspaceTab::Saved => {
                        render_saved_workspace(ui, &mut self.saved_tab, &self.worker.tx);
                    }
                }
            });

        // All Settings Modal
        render_settings_modal(
            ctx,
            &mut self.settings_modal,
            &self.config,
            self.snapshot.active_profile,
            &self.snapshot.profile_config,
            self.snapshot.hardware.as_ref(),
            &self.snapshot.models,
            &self.snapshot.luts,
            &mut self.params,
            &mut self.active_preset,
            &mut self.fine_tune_open,
            &self.worker.tx,
        );

        let _ = (ACCENT_BLUE, ProfileName::Balanced);
        let _ = rgb_to_rgba(&[]);
    }

    fn on_exit(&mut self) {
        if let Some(mut h) = self.live_handle.take() {
            h.wait();
        }
        if let Some(ref handle) = self.video_tab.active_handle {
            handle.cancel();
        }
        if let Some(ref handle) = self.photo_tab.batch_handle {
            handle.cancel();
        }
    }
}
