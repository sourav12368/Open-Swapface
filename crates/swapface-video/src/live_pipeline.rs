use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use crossbeam_channel::{bounded, Receiver, Sender};
use nokhwa::pixel_format::RgbFormat;
use nokhwa::utils::{ApiBackend, CameraIndex, RequestedFormat, RequestedFormatType, Resolution};
use nokhwa::Camera;
use serde::{Deserialize, Serialize};

use swapface_core::{
    get_vram_used_mb, FaceMappingSlot, FrameProcessContext, ImageBgr, SwapEngine, SwapParams,
};

/// Summary of a discovered local webcam device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CameraInfoSummary {
    pub index: u32,
    pub name: String,
    pub description: String,
}

/// Real-time performance metrics for a live camera swap session.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LiveStats {
    pub fps: f64,
    pub latency_ms: f64,
    pub faces_detected: usize,
    pub faces_swapped: usize,
    pub vram_used_mb: f32,
    pub dropped_frames: u64,
}

/// Processed RGBA frame delivered to the GUI preview texture.
#[derive(Clone, Debug)]
pub struct LiveFrame {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub stats: LiveStats,
}

/// Configuration for starting a live camera capture + swap session.
#[derive(Clone, Debug)]
pub struct LiveSessionConfig {
    pub camera_index: u32,
    pub width: u32,
    pub height: u32,
    pub mirror: bool,
    pub paused: bool,
    pub source_id: Option<String>,
    pub source_face_index: usize,
    pub swap_params: SwapParams,
    pub face_mappings: Vec<FaceMappingSlot>,
}

impl Default for LiveSessionConfig {
    fn default() -> Self {
        Self {
            camera_index: 0,
            width: 1280,
            height: 720,
            mirror: true,
            paused: false,
            source_id: None,
            source_face_index: 0,
            swap_params: SwapParams::default(),
            face_mappings: Vec::new(),
        }
    }
}

/// Enumerate attached webcams via `nokhwa` (`MediaFoundation` on Windows).
/// Gracefully returns an empty `Vec` when 0 cameras are attached or backend query fails.
pub fn list_cameras() -> Vec<CameraInfoSummary> {
    let backend = nokhwa::native_api_backend().unwrap_or(ApiBackend::Auto);
    let Ok(cams) = nokhwa::query(backend) else {
        return Vec::new();
    };
    cams.into_iter()
        .enumerate()
        .map(|(fallback_idx, info)| {
            let index = info.index().as_index().unwrap_or(fallback_idx as u32);
            CameraInfoSummary {
                index,
                name: info.human_name().trim().to_string(),
                description: info.description().trim().to_string(),
            }
        })
        .collect()
}

#[derive(Clone)]
struct CapturedRgb {
    width: u32,
    height: u32,
    rgb: Vec<u8>,
}

/// Triple-buffered drop-stale-frame mailbox between capture and inference threads.
struct TripleBufferMailbox {
    slots: [Mutex<Option<CapturedRgb>>; 3],
    latest_idx: AtomicUsize,
    reading_idx: AtomicUsize,
    has_new: AtomicBool,
    dropped_frames: AtomicU64,
    notify_lock: Mutex<()>,
    notify_cv: Condvar,
}

impl TripleBufferMailbox {
    fn new() -> Self {
        Self {
            slots: [Mutex::new(None), Mutex::new(None), Mutex::new(None)],
            latest_idx: AtomicUsize::new(0),
            reading_idx: AtomicUsize::new(2),
            has_new: AtomicBool::new(false),
            dropped_frames: AtomicU64::new(0),
            notify_lock: Mutex::new(()),
            notify_cv: Condvar::new(),
        }
    }

    fn push(&self, frame: CapturedRgb) {
        let cur_latest = self.latest_idx.load(Ordering::Acquire);
        let cur_reading = self.reading_idx.load(Ordering::Acquire);
        let write_idx = (0..3)
            .find(|&i| i != cur_latest && i != cur_reading)
            .unwrap_or(0);

        if let Ok(mut slot) = self.slots[write_idx].lock() {
            *slot = Some(frame);
        }
        let was_unread = self.has_new.swap(true, Ordering::AcqRel);
        if was_unread {
            self.dropped_frames.fetch_add(1, Ordering::Relaxed);
        }
        self.latest_idx.store(write_idx, Ordering::Release);
        let _g = self.notify_lock.lock();
        self.notify_cv.notify_one();
    }

    fn pop_latest(&self, stop: &AtomicBool, timeout: Duration) -> Option<CapturedRgb> {
        if !self.has_new.load(Ordering::Acquire) {
            let guard = self.notify_lock.lock().ok()?;
            let _ = self
                .notify_cv
                .wait_timeout_while(guard, timeout, |_| {
                    !self.has_new.load(Ordering::Acquire) && !stop.load(Ordering::Acquire)
                });
        }
        if stop.load(Ordering::Acquire) || !self.has_new.swap(false, Ordering::AcqRel) {
            return None;
        }
        let idx = self.latest_idx.load(Ordering::Acquire);
        self.reading_idx.store(idx, Ordering::Release);
        let mut slot = self.slots[idx].lock().ok()?;
        slot.take()
    }

    fn dropped_count(&self) -> u64 {
        self.dropped_frames.load(Ordering::Relaxed)
    }
}

/// Live webcam capture + swap session controller.
pub struct LiveSessionHandle {
    stop_flag: Arc<AtomicBool>,
    running_flag: Arc<AtomicBool>,
    paused_flag: Arc<AtomicBool>,
    mirror_flag: Arc<AtomicBool>,
    params: Arc<Mutex<SwapParams>>,
    source_id: Arc<Mutex<Option<String>>>,
    source_face_index: Arc<AtomicUsize>,
    face_mappings: Arc<Mutex<Vec<FaceMappingSlot>>>,
    latest_stats: Arc<Mutex<LiveStats>>,
    frame_rx: Receiver<LiveFrame>,
    capture_thread: Option<JoinHandle<()>>,
    infer_thread: Option<JoinHandle<()>>,
}

impl LiveSessionHandle {
    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::SeqCst);
    }

    pub fn is_running(&self) -> bool {
        self.running_flag.load(Ordering::SeqCst)
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused_flag.store(paused, Ordering::SeqCst);
    }

    pub fn set_mirror(&self, mirror: bool) {
        self.mirror_flag.store(mirror, Ordering::SeqCst);
    }

    pub fn update_params(&self, new_params: SwapParams) {
        if let Ok(mut g) = self.params.lock() {
            *g = new_params;
        }
    }

    pub fn update_source(&self, source_id: Option<String>, face_index: usize) {
        if let Ok(mut g) = self.source_id.lock() {
            *g = source_id;
        }
        self.source_face_index.store(face_index, Ordering::SeqCst);
    }

    pub fn update_face_mappings(&self, mappings: Vec<FaceMappingSlot>) {
        if let Ok(mut g) = self.face_mappings.lock() {
            *g = mappings;
        }
    }

    pub fn latest_stats(&self) -> LiveStats {
        self.latest_stats
            .lock()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn frame_rx(&self) -> &Receiver<LiveFrame> {
        &self.frame_rx
    }

    pub fn wait(&mut self) {
        self.stop();
        if let Some(h) = self.capture_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.infer_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for LiveSessionHandle {
    fn drop(&mut self) {
        self.wait();
    }
}

fn open_camera_with_fallback(cfg: &LiveSessionConfig) -> Result<Camera> {
    let idx = CameraIndex::Index(cfg.camera_index);
    let backend = nokhwa::native_api_backend().unwrap_or(ApiBackend::Auto);

    let req_res = RequestedFormat::new::<RgbFormat>(RequestedFormatType::HighestResolution(
        Resolution::new(cfg.width, cfg.height),
    ));
    if let Ok(mut cam) = Camera::with_backend(idx.clone(), req_res, backend) {
        if cam.open_stream().is_ok() {
            return Ok(cam);
        }
    }

    let req_fps = RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
    let mut cam = Camera::with_backend(idx, req_fps, backend)
        .map_err(|e| anyhow::anyhow!("Failed to open webcam #{}: {e}", cfg.camera_index))?;
    cam.open_stream()
        .map_err(|e| anyhow::anyhow!("Failed to start webcam stream #{}: {e}", cfg.camera_index))?;
    Ok(cam)
}

fn rgb_to_bgr_image(width: u32, height: u32, rgb: &[u8], mirror: bool) -> Result<ImageBgr> {
    let w = width as usize;
    let h = height as usize;
    let mut bgr = vec![0u8; w * h * 3];
    if !mirror {
        for (dst, src) in bgr.chunks_exact_mut(3).zip(rgb.chunks_exact(3)) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        }
    } else {
        for y in 0..h {
            let row_off = y * w * 3;
            for x in 0..w {
                let s_off = row_off + (w - 1 - x) * 3;
                let d_off = row_off + x * 3;
                bgr[d_off] = rgb[s_off + 2];
                bgr[d_off + 1] = rgb[s_off + 1];
                bgr[d_off + 2] = rgb[s_off];
            }
        }
    }
    Ok(ImageBgr::new(w, h, bgr)?)
}

fn bgr_to_rgba_vec(img: &ImageBgr) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(img.width * img.height * 4);
    for px in img.data.chunks_exact(3) {
        rgba.push(px[2]);
        rgba.push(px[1]);
        rgba.push(px[0]);
        rgba.push(255);
    }
    rgba
}

fn push_drop_stale(tx: &Sender<LiveFrame>, rx: &Receiver<LiveFrame>, frame: LiveFrame) {
    if tx.try_send(frame.clone()).is_err() {
        let _ = rx.try_recv();
        let _ = tx.try_send(frame);
    }
}

/// Start a live webcam face-swap session backed by `nokhwa` + triple-buffered mailbox.
/// Returns an informative error if 0 cameras are available or opening fails.
pub fn start_live_session(
    engine: Arc<Mutex<SwapEngine>>,
    cfg: LiveSessionConfig,
) -> Result<LiveSessionHandle> {
    let cams = list_cameras();
    if cams.is_empty() {
        anyhow::bail!("No cameras attached to this system");
    }

    let stop_flag = Arc::new(AtomicBool::new(false));
    let running_flag = Arc::new(AtomicBool::new(true));
    let paused_flag = Arc::new(AtomicBool::new(cfg.paused));
    let mirror_flag = Arc::new(AtomicBool::new(cfg.mirror));
    let params = Arc::new(Mutex::new(cfg.swap_params.clone()));
    let source_id = Arc::new(Mutex::new(cfg.source_id.clone()));
    let source_face_index = Arc::new(AtomicUsize::new(cfg.source_face_index));
    let face_mappings = Arc::new(Mutex::new(cfg.face_mappings.clone()));
    let latest_stats = Arc::new(Mutex::new(LiveStats::default()));

    let mailbox = Arc::new(TripleBufferMailbox::new());
    let (frame_tx, frame_rx) = bounded::<LiveFrame>(2);
    let gui_rx_drain = frame_rx.clone();

    let (ready_tx, ready_rx) = bounded::<Result<()>>(1);
    let cap_stop = Arc::clone(&stop_flag);
    let cap_mb = Arc::clone(&mailbox);
    let cap_cfg = cfg.clone();
    let capture_thread = std::thread::Builder::new()
        .name("oswf-cam-capture".to_string())
        .spawn(move || {
            let mut cam = match open_camera_with_fallback(&cap_cfg) {
                Ok(c) => {
                    let _ = ready_tx.send(Ok(()));
                    c
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            while !cap_stop.load(Ordering::Acquire) {
                match cam.frame() {
                    Ok(buf) => {
                        if let Ok(decoded) = buf.decode_image::<RgbFormat>() {
                            let (w, h) = decoded.dimensions();
                            cap_mb.push(CapturedRgb {
                                width: w,
                                height: h,
                                rgb: decoded.into_raw(),
                            });
                        }
                    }
                    Err(e) => {
                        tracing::debug!("Camera frame capture error: {e}");
                        std::thread::sleep(Duration::from_millis(10));
                    }
                }
            }
            let _ = cam.stop_stream();
        })
        .context("Failed to spawn camera capture thread")?;

    match ready_rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(e)) => {
            let _ = capture_thread.join();
            return Err(e);
        }
        Err(e) => {
            let _ = capture_thread.join();
            return Err(anyhow::anyhow!("Camera capture thread exited before init: {e}"));
        }
    }

    let inf_stop = Arc::clone(&stop_flag);
    let inf_run = Arc::clone(&running_flag);
    let inf_paused = Arc::clone(&paused_flag);
    let inf_mirror = Arc::clone(&mirror_flag);
    let inf_params = Arc::clone(&params);
    let inf_src = Arc::clone(&source_id);
    let inf_src_idx = Arc::clone(&source_face_index);
    let inf_maps = Arc::clone(&face_mappings);
    let inf_stats = Arc::clone(&latest_stats);
    let inf_mb = Arc::clone(&mailbox);

    let infer_thread = std::thread::Builder::new()
        .name("oswf-cam-infer".to_string())
        .spawn(move || {
            if let Ok(mut eng) = engine.lock() {
                eng.reset_temporal();
                if let Ok(p) = inf_params.lock() {
                    eng.prepare_for_pipeline(&p);
                }
            }

            let mut ema_fps = 0.0f64;
            while !inf_stop.load(Ordering::Acquire) {
                let Some(raw) = inf_mb.pop_latest(&inf_stop, Duration::from_millis(50)) else {
                    continue;
                };
                let t0 = Instant::now();
                let mirror = inf_mirror.load(Ordering::Acquire);
                let Ok(mut bgr) = rgb_to_bgr_image(raw.width, raw.height, &raw.rgb, mirror) else {
                    continue;
                };

                let paused = inf_paused.load(Ordering::Acquire);
                let (faces_detected, faces_swapped, vram_used_mb) = if paused {
                    (0, 0, get_vram_used_mb(0))
                } else {
                    let params_snap = inf_params.lock().map(|g| g.clone()).unwrap_or_default();
                    let sid_snap = inf_src.lock().ok().and_then(|g| g.clone());
                    let sidx_snap = inf_src_idx.load(Ordering::Acquire);
                    let maps_snap = inf_maps.lock().map(|g| g.clone()).unwrap_or_default();

                    if let Ok(mut eng) = engine.lock() {
                        let ctx = FrameProcessContext {
                            source_id: sid_snap.as_deref(),
                            source_face_index: sidx_snap,
                            params: &params_snap,
                            face_mappings: &maps_snap,
                            use_temporal: true,
                            live_fast: true,
                        };
                        match eng.process_frame(&mut bgr, &ctx) {
                            Ok(st) => (st.faces_detected, st.faces_swapped, st.vram_used_mb),
                            Err(e) => {
                                tracing::warn!("Live frame process error: {e}");
                                (0, 0, get_vram_used_mb(0))
                            }
                        }
                    } else {
                        (0, 0, get_vram_used_mb(0))
                    }
                };

                let latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let inst_fps = if latency_ms > 0.0 {
                    1000.0 / latency_ms
                } else {
                    0.0
                };
                ema_fps = if ema_fps == 0.0 {
                    inst_fps
                } else {
                    ema_fps * 0.8 + inst_fps * 0.2
                };

                let stats = LiveStats {
                    fps: ema_fps,
                    latency_ms,
                    faces_detected,
                    faces_swapped,
                    vram_used_mb,
                    dropped_frames: inf_mb.dropped_count(),
                };
                if let Ok(mut st_guard) = inf_stats.lock() {
                    *st_guard = stats.clone();
                }

                let rgba = bgr_to_rgba_vec(&bgr);
                push_drop_stale(
                    &frame_tx,
                    &gui_rx_drain,
                    LiveFrame {
                        width: bgr.width as u32,
                        height: bgr.height as u32,
                        rgba,
                        stats,
                    },
                );
            }
            inf_run.store(false, Ordering::SeqCst);
        })
        .context("Failed to spawn live inference thread")?;

    Ok(LiveSessionHandle {
        stop_flag,
        running_flag,
        paused_flag,
        mirror_flag,
        params,
        source_id,
        source_face_index,
        face_mappings,
        latest_stats,
        frame_rx,
        capture_thread: Some(capture_thread),
        infer_thread: Some(infer_thread),
    })
}
