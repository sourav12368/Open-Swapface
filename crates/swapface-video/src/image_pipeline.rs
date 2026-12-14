use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{Context, Result};
use crossbeam_channel::Sender;
use image::{ImageBuffer, ImageFormat, Rgb};

use swapface_core::{
    get_vram_used_mb, resize_bgr, FaceMappingSlot, FrameProcessContext, GalleryStore, ImageBgr,
    Interpolation, JobKind, SwapEngine, SwapParams,
};

use crate::jobs::{BatchSwapRequest, JobEvent, VideoJobHandle, VideoJobStats};
use crate::mux::stage_temp_path_in_output_dir;

/// Request to swap faces in a single still image.
#[derive(Clone, Debug)]
pub struct ImageSwapRequest {
    pub target_path: PathBuf,
    pub output_path: Option<PathBuf>,
    pub source_id: Option<String>,
    pub source_face_index: usize,
    pub swap_params: SwapParams,
    pub face_mappings: Vec<FaceMappingSlot>,
    pub source_label: Option<String>,
}

/// Output buffers and metadata from `swap_single_image`.
#[derive(Clone, Debug)]
pub struct ImageSwapResult {
    pub width: u32,
    pub height: u32,
    pub before_rgb: Vec<u8>,
    pub after_rgb: Vec<u8>,
    pub output_path: Option<PathBuf>,
    pub faces_detected: usize,
    pub faces_swapped: usize,
    pub elapsed_ms: f64,
}

fn bgr_to_rgb_vec(img: &ImageBgr) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(img.data.len());
    for px in img.data.chunks_exact(3) {
        rgb.push(px[2]);
        rgb.push(px[1]);
        rgb.push(px[0]);
    }
    rgb
}

/// Load an image file from disk into `ImageBgr`.
pub fn load_image_bgr(path: &Path) -> Result<ImageBgr> {
    if !path.is_file() {
        anyhow::bail!("Image file does not exist: {}", path.display());
    }
    let dyn_img = image::open(path)
        .with_context(|| format!("Failed to decode image {}", path.display()))?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let raw_rgb = rgb.into_raw();
    let mut bgr = Vec::with_capacity(raw_rgb.len());
    for px in raw_rgb.chunks_exact(3) {
        bgr.push(px[2]);
        bgr.push(px[1]);
        bgr.push(px[0]);
    }
    Ok(ImageBgr::new(w as usize, h as usize, bgr)?)
}

/// Save an `ImageBgr` atomically to `output_path` via same-directory temp file + `std::fs::rename`.
pub fn save_image_bgr_atomic(img: &ImageBgr, output_path: &Path) -> Result<()> {
    let ext = output_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("png");
    let fmt = ImageFormat::from_extension(ext).unwrap_or(ImageFormat::Png);
    let tmp_path = stage_temp_path_in_output_dir(output_path, "img", ext)?;

    let rgb_vec = bgr_to_rgb_vec(img);
    let rgb_buf: ImageBuffer<Rgb<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width as u32, img.height as u32, rgb_vec)
            .context("Failed to wrap RGB buffer for image save")?;

    let write_res = (|| -> Result<()> {
        let file = fs::File::create(&tmp_path)
            .with_context(|| format!("Failed to create temp image {}", tmp_path.display()))?;
        let mut writer = std::io::BufWriter::new(file);
        rgb_buf
            .write_to(&mut writer, fmt)
            .with_context(|| format!("Failed to encode image as {fmt:?}"))?;
        use std::io::Write;
        writer.flush()?;
        let file = writer
            .into_inner()
            .map_err(|e| anyhow::anyhow!("Flush buffer error: {}", e.error()))?;
        file.sync_all()?;
        drop(file);

        fs::rename(&tmp_path, output_path).with_context(|| {
            format!(
                "Atomic rename failed from {} to {}",
                tmp_path.display(),
                output_path.display()
            )
        })?;
        if !output_path.is_file() || fs::metadata(output_path).map(|m| m.len()).unwrap_or(0) == 0 {
            anyhow::bail!("Saved image verification failed for {}", output_path.display());
        }
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_res
}

/// Perform a high-quality single-image face swap (with optional atomic disk save & `GalleryStore` entry).
pub fn swap_single_image(
    engine: &mut SwapEngine,
    req: ImageSwapRequest,
    gallery: Option<&GalleryStore>,
) -> Result<ImageSwapResult> {
    let t0 = Instant::now();
    let mut frame = load_image_bgr(&req.target_path)?;
    let before_rgb = bgr_to_rgb_vec(&frame);

    engine.prepare_for_pipeline(&req.swap_params);
    let ctx = FrameProcessContext {
        source_id: req.source_id.as_deref(),
        source_face_index: req.source_face_index,
        params: &req.swap_params,
        face_mappings: &req.face_mappings,
        use_temporal: false,
        live_fast: false,
    };
    let stats = engine.process_frame(&mut frame, &ctx)?;
    let after_rgb = bgr_to_rgb_vec(&frame);
    let width = frame.width as u32;
    let height = frame.height as u32;

    if let Some(ref out_path) = req.output_path {
        save_image_bgr_atomic(&frame, out_path)?;
        if let Some(store) = gallery {
            let _ = store.record(
                JobKind::Image,
                out_path.to_string_lossy().into_owned(),
                None,
                Some(stats.faces_swapped as u64),
                Some((t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0),
                Some(width),
                Some(height),
                req.source_label.clone(),
            );
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(ImageSwapResult {
        width,
        height,
        before_rgb,
        after_rgb,
        output_path: req.output_path,
        faces_detected: stats.faces_detected,
        faces_swapped: stats.faces_swapped,
        elapsed_ms,
    })
}

fn is_supported_image_ext(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "bmp"
    )
}

/// Start a cancellable background batch directory face-swap job.
pub fn start_batch_job(
    engine: Arc<Mutex<SwapEngine>>,
    gallery: Option<Arc<GalleryStore>>,
    req: BatchSwapRequest,
    events: Sender<JobEvent>,
) -> Result<VideoJobHandle> {
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let finished_flag = Arc::new(AtomicBool::new(false));
    let cancel_worker = Arc::clone(&cancel_flag);
    let finished_worker = Arc::clone(&finished_flag);

    let _ = events.send(JobEvent::Queued);

    let join_handle = std::thread::Builder::new()
        .name("oswf-batch-job".to_string())
        .spawn(move || {
            let res = run_batch_job_inner(engine, gallery, req, &events, &cancel_worker);
            if let Err(err) = &res {
                if cancel_worker.load(Ordering::SeqCst) {
                    let _ = events.send(JobEvent::Cancelled);
                } else {
                    let _ = events.send(JobEvent::Failed {
                        error: err.to_string(),
                    });
                }
            }
            finished_worker.store(true, Ordering::SeqCst);
            res
        })
        .context("Failed to spawn batch image job thread")?;

    Ok(VideoJobHandle::new(cancel_flag, finished_flag, join_handle))
}

fn run_batch_job_inner(
    engine: Arc<Mutex<SwapEngine>>,
    gallery: Option<Arc<GalleryStore>>,
    req: BatchSwapRequest,
    events: &Sender<JobEvent>,
    cancel_flag: &AtomicBool,
) -> Result<VideoJobStats> {
    let t_start = Instant::now();
    if !req.input_dir.is_dir() {
        anyhow::bail!("Batch input directory does not exist: {}", req.input_dir.display());
    }
    fs::create_dir_all(&req.output_dir)?;

    let mut files: Vec<PathBuf> = fs::read_dir(&req.input_dir)?
        .filter_map(|e| e.ok().map(|ent| ent.path()))
        .filter(|p| p.is_file() && is_supported_image_ext(p))
        .collect();
    files.sort();

    if files.is_empty() {
        anyhow::bail!("No supported images found in {}", req.input_dir.display());
    }

    let total = files.len() as u64;
    let mut processed = 0u64;
    let mut faces_swapped_total = 0u64;
    let mut times_ms = Vec::with_capacity(files.len());
    let mut peak_vram_mb = get_vram_used_mb(0);
    let mut max_running_pct = 0.0f32;
    let mut last_out_w = 0u32;
    let mut last_out_h = 0u32;

    for path in &files {
        if cancel_flag.load(Ordering::SeqCst) {
            anyhow::bail!("Cancelled");
        }
        let fname = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let out_path = req.output_dir.join(&fname);

        let img_req = ImageSwapRequest {
            target_path: path.clone(),
            output_path: Some(out_path),
            source_id: req.source_id.clone(),
            source_face_index: req.source_face_index,
            swap_params: req.swap_params.clone(),
            face_mappings: req.face_mappings.clone(),
            source_label: req.source_label.clone(),
        };

        let res = {
            let mut eng = engine
                .lock()
                .map_err(|_| anyhow::anyhow!("SwapEngine mutex poisoned"))?;
            swap_single_image(&mut eng, img_req, gallery.as_deref())?
        };

        processed += 1;
        faces_swapped_total += res.faces_swapped as u64;
        last_out_w = res.width;
        last_out_h = res.height;
        times_ms.push(res.elapsed_ms);
        peak_vram_mb = peak_vram_mb.max(get_vram_used_mb(0));

        // Build compact RGB preview
        let preview_bgr = ImageBgr::new(
            res.width as usize,
            res.height as usize,
            res.after_rgb
                .chunks_exact(3)
                .flat_map(|px| [px[2], px[1], px[0]])
                .collect(),
        )?;
        let (pw, ph, preview_rgb) = if preview_bgr.width > 480 {
            let nh = ((preview_bgr.height as f64 * 480.0) / preview_bgr.width as f64)
                .round()
                .max(2.0) as usize;
            let resized = resize_bgr(&preview_bgr, 480, nh, Interpolation::Linear);
            (resized.width as u32, resized.height as u32, bgr_to_rgb_vec(&resized))
        } else {
            (res.width, res.height, res.after_rgb)
        };

        let progress_pct = ((processed as f32 / total as f32) * 99.0).min(99.0);
        max_running_pct = max_running_pct.max(progress_pct);
        let running_fps = processed as f64 / t_start.elapsed().as_secs_f64().max(1e-6);

        let _ = events.send(JobEvent::Processing {
            progress_pct,
            processed_frames: processed,
            total_frames: total,
            fps: running_fps,
            preview_rgb: Some(preview_rgb),
            preview_w: pw,
            preview_h: ph,
        });
    }

    let _ = events.send(JobEvent::Finalizing {
        progress_pct: 99.5,
        message: "Finalizing batch output...".to_string(),
    });

    let wall_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let mean_ms = times_ms.iter().sum::<f64>() / times_ms.len().max(1) as f64;
    let stats = VideoJobStats {
        wall_ms,
        first_frame_process_ms: times_ms.first().copied().unwrap_or(0.0),
        steady_fps: if mean_ms > 0.0 { 1000.0 / mean_ms } else { 0.0 },
        mean_frame_ms: mean_ms,
        p95_frame_ms: mean_ms,
        process_only_mean_ms: mean_ms,
        peak_vram_mb,
        decoded_frames: processed,
        output_frames: processed,
        output_duration_s: 0.0,
        has_audio: false,
        max_running_progress_pct: max_running_pct,
        final_progress_pct: 100.0,
        finalizing_gap_ms: 0.0,
        encoder_used: "image".to_string(),
        hw_decode_used: false,
        width: last_out_w,
        height: last_out_h,
        faces_swapped_total,
    };

    let _ = events.send(JobEvent::Completed {
        progress_pct: 100.0,
        output_path: req.output_dir,
        stats: stats.clone(),
    });

    Ok(stats)
}
